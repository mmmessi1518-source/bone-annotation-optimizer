"""Pixel-exact, editable polygon export; no base64 masks or bounding boxes."""
from __future__ import annotations

from copy import deepcopy
from collections import defaultdict
from datetime import datetime, timezone
import heapq
import os
from pathlib import Path
import time

import cv2
import numpy as np

from . import __version__
from .annotation_io import NAMES, LAYERED_FORMAT, region_from_shapes, render_ordered
from .compact_contour import compact_exact, draw_polygon as _draw, draw_polygons

MAX_SHAPES = 6000
MAX_VERTICES = 300000


def _thin_polygons(contour):
    """Give zero-area pixel lines real editable area without adding pixels."""
    x, y, w, h = cv2.boundingRect(contour)
    p = contour.reshape(-1, 2)-[x, y]
    if len(p) < 3:
        p = np.concatenate((p, np.repeat(p[-1:], 3-len(p), axis=0)))
    pixels = _draw(p, (w, h))
    active, output = {}, []
    for row in range(h+1):
        runs = []
        if row < h:
            edges = np.flatnonzero(np.diff(np.pad(pixels[row].astype(np.int8), (1,1))))
            runs = list(zip(edges[::2], edges[1::2]))
        keys = set(runs)
        for span in list(active):
            if span not in keys:
                begin = active.pop(span)
                left, right = span
                output.append([[x+int(left), y+begin], [x+int(right)-0.51, y+begin],
                               [x+int(right)-0.51, y+row-0.51], [x+int(left), y+row-0.51]])
        for span in runs:
            active.setdefault(span, row)
    return output


def _find_contours(pixels):
    return cv2.findContours(pixels.view(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)


def _short_cut(tile, holes):
    """Prefer cuts that open several holes with few, short same-label seams."""
    bounds = np.array([cv2.boundingRect(hole) for hole in holes])
    # Charge extra for each separate run, while avoiding a long cut solely
    # to save one run. Scale the charge with the component, in pixel units.
    run_cost = max(1, min(tile.shape)//16)
    best = None
    for axis, raster in enumerate((tile, tile.T)):
        starts = bounds[:, axis]
        widths = bounds[:, axis + 2]
        ends = starts + widths - 1
        candidates = {int(start + (width - 1)*part//4)
                      for start, width in zip(starts, widths)
                      for part in (1, 2, 3)}
        if len(candidates) > 256:
            ordered = sorted(candidates)
            candidates = set(ordered[::(len(ordered)+255)//256])
        for cut in sorted(candidates):
            if not 0 < cut < raster.shape[1]:
                continue
            hits = np.count_nonzero((starts < cut) & (cut <= ends))
            if not hits:
                continue
            shared = (raster[:, cut - 1] != 0) & (raster[:, cut] != 0)
            runs = int(shared[0]) + int(np.count_nonzero(shared[1:] & ~shared[:-1]))
            length = int(np.count_nonzero(shared))
            score = ((length + run_cost*runs)/hits, runs/hits,
                     abs(2*cut-raster.shape[1]), axis, cut)
            if best is None or score < best:
                best = score
    if best is None:
        x, _, w, _ = cv2.boundingRect(holes[0])
        return 0, x + w//2
    return best[-2:]


def _trace(pixels, *, adaptive):
    stack = [(pixels, np.array([0, 0], dtype=np.int32))]
    output = []
    vertices = 0
    while stack:
        tile, origin = stack.pop()
        contours, hierarchy = _find_contours(tile)
        if hierarchy is None:
            continue
        children = defaultdict(list)
        outer = []
        for index, entry in enumerate(hierarchy[0]):
            parent = int(entry[3])
            if parent >= 0:
                children[parent].append(contours[index])
            else:
                outer.append(index)
        if children and not adaptive:
            holes = [contours[i] for i, entry in enumerate(hierarchy[0]) if entry[3] >= 0]
            x, _, w, _ = cv2.boundingRect(holes[len(holes)//2])
            cut = x + (w-1)//2
            _split(stack, tile, origin, 0, cut)
            continue
        for index in outer:
            contour = contours[index]
            holes = children.get(index)
            if holes:
                x, y, w, h = cv2.boundingRect(contour)
                region = tile[y:y+h, x:x+w]
                if len(outer) > 1:
                    # Cutting this component must not slice other same-label
                    # components whose bounding boxes happen to overlap it.
                    only = region.astype(np.uint8, copy=True)
                    seed = tuple(map(int, contour[0, 0] - [x, y]))
                    cv2.floodFill(only, None, seed, 2, flags=8)
                    region = only == 2
                offset = np.array([x, y], dtype=np.int32)
                axis, cut = _short_cut(region, [hole - offset for hole in holes])
                _split(stack, region, origin + offset, axis, cut)
                continue
            if cv2.contourArea(contour) == 0:
                pieces = (np.asarray(points) for points in _thin_polygons(contour))
            else:
                pieces = (contour.reshape(-1, 2),)
            for points in pieces:
                output.append(points + origin)
                vertices += len(points)
        if len(output) > MAX_SHAPES or vertices > MAX_VERTICES*4:
            raise ValueError('图形碎片过多，超过安全导出上限。请提高小区域阈值或检查原始标注。')
    return output


def _split(stack, tile, origin, axis, cut):
    if not 0 < cut < tile.shape[1-axis]:
        raise ValueError('无法安全分解有孔区域；未写出文件。')
    if axis == 0:
        stack.extend(((tile[:, cut:], origin + [cut, 0]), (tile[:, :cut], origin)))
    else:
        stack.extend(((tile[cut:, :], origin + [0, cut]), (tile[:cut, :], origin)))


def _adjacent_pairs(pieces):
    bounds = [(p.astype(np.int32).min(axis=0), p.astype(np.int32).max(axis=0)) for p in pieces]
    for axis in (0, 1):
        across = 1-axis
        starts = defaultdict(list)
        for index, (low, _) in enumerate(bounds):
            starts[int(low[axis])].append(index)
        for i, (low, high) in enumerate(bounds):
            for j in starts.get(int(high[axis])+1, ()):
                a, b = bounds[j]
                shared = min(high[across], b[across])-max(low[across], a[across])+1
                if shared > 0:
                    yield -int(shared), i, j


def _merge_adjacent(pieces):
    budget = 120_000_000
    for _ in range(3):
        used, merged = set(), []
        pairs = heapq.nsmallest(128, _adjacent_pairs(pieces))
        for _, i, j in pairs:
            if i in used or j in used:
                continue
            a, b = pieces[i], pieces[j]
            low = np.minimum(a.min(axis=0), b.min(axis=0)).astype(np.int32)
            high = np.maximum(a.max(axis=0), b.max(axis=0)).astype(np.int32)
            size = tuple(high-low+1)
            area = size[0]*size[1]
            if area > budget:
                continue
            budget -= area
            target = draw_polygons((a-low, b-low), size)
            contours, _ = _find_contours(target)
            if len(contours) != 1 or not cv2.contourArea(contours[0]):
                continue
            contour = contours[0].reshape(-1, 2)
            if np.array_equal(_draw(contour, size), target):
                used.update((i, j))
                merged.append(contour + low)
        if not merged:
            break
        pieces = [p for i, p in enumerate(pieces) if i not in used] + merged
    return pieces


def editable_polygons(pixels, *, adaptive=True):
    """Trace editable polygons around holes with exact, half-open raster cuts."""
    pieces = _trace(pixels, adaptive=adaptive)
    if adaptive:
        pieces = _merge_adjacent(pieces)
    return [
        compact_exact(np.asarray(points, dtype=np.int32)) if points.dtype.kind in 'iu' else points.tolist()
        for points in pieces
    ]


def outline_polygons(pixels, hints=()):
    """Exterior of every component, including islands inside holes.

    Covered holes are painted later by the ordered exporter. A hint is an
    alternative parameterization only if its entire filled outline is exact.
    """
    by_bounds = defaultdict(list)
    for points in hints:
        coords = np.asarray(points, dtype=np.float64)
        key = cv2.boundingRect(coords.astype(np.int32))
        by_bounds[key].append(coords)
    contours, hierarchy = _find_contours(pixels)
    if hierarchy is None:
        return []
    output = []
    for contour, node in zip(contours, hierarchy[0]):
        if len(output) > MAX_SHAPES:
            raise ValueError('轮廓数量超过安全导出上限，请复核小区域设置。')
        if node[3] >= 0:
            continue
        if cv2.contourArea(contour) == 0:
            output.extend(_thin_polygons(contour))
            continue
        points = compact_exact(contour)
        x, y, w, h = cv2.boundingRect(contour)
        offset = np.array([x, y])
        target = None
        for hint in by_bounds.get((x, y, w, h), ()):
            if len(hint) >= len(points):
                continue
            if target is None:
                target = _draw(contour.reshape(-1, 2) - offset, (w, h))
            # Pillow truncates global floating coordinates before filling.
            if np.array_equal(_draw(hint.astype(np.int32) - offset, (w, h)), target):
                points = hint.tolist()
        output.append(points)
    return output


def _cost(shapes):
    return sum(len(s['points']) for s in shapes), len(shapes)


def _ordered_shapes(result):
    """Try nested exteriors and both choices of specimen underpaint.

    Every candidate is read back using Labelme's painter order. Only verified
    candidates compete on total vertices, with shape count as the tie breaker.
    """
    annotation = result.prepared.annotation
    size = annotation.size
    mask = result.mask
    width, height = size
    frame = make_shape('background', [[0, 0], [width-1, 0], [width-1, height-1], [0, height-1]])
    hints = defaultdict(list)
    for shape in annotation.document['shapes']:
        if (shape.get('shape_type') or 'polygon') == 'polygon':
            hints[shape['label']].append(shape['points'])
    outlines = {
        label: [make_shape(label, p) for p in outline_polygons(mask == value, hints[label])]
        for value, label in NAMES.items()
    }

    def bounds_area(shape):
        points = np.asarray(shape['points'], dtype=np.float32)
        _, _, w, h = cv2.boundingRect(points)
        return w*h, abs(cv2.contourArea(points))

    best = None

    def consider(shapes):
        nonlocal best
        vertices, count = _cost(shapes)
        if vertices > MAX_VERTICES or count > MAX_SHAPES:
            return
        if best is not None and (vertices, count) >= _cost(best):
            return
        if np.array_equal(render_ordered(shapes, size), mask):
            best = shapes

    # In a nested component an island is smaller than its enclosing exterior.
    # Painting the islands preserves holes without cutting the enclosing shape.
    nested = sorted((s for layer in outlines.values() for s in layer), key=bounds_area, reverse=True)
    while nested and nested[0]['label'] == 'background':
        nested.pop(0)
    consider([frame, *nested])
    if (annotation.document.get('bone_optimizer') or {}).get('format') == LAYERED_FORMAT:
        existing = annotation.document['shapes']
        if (existing and existing[0] == frame and all(s.get('shape_type') == 'polygon' for s in existing)):
            consider(existing)

    # A hole in the top ignore layer can contain any training class. Paint
    # the actual pixels inside it back as islands, without slicing the ring.
    top = outlines['ignore'].copy()
    extra = region_from_shapes(top, size) & (mask != 255)
    if extra.any():
        x, y, w, h = cv2.boundingRect(extra.view(np.uint8))
        local = mask[y:y+h, x:x+w]
        excess = extra[y:y+h, x:x+w]
        for value, label in NAMES.items():
            if value == 255:
                continue
            island = excess & (local == value)
            for points in editable_polygons(island):
                top.append(make_shape(label, (np.asarray(points) + [x, y]).tolist()))
    del extra
    specimen = result.prepared.specimen
    silhouette = outline_polygons(specimen, hints['specimen'] + hints['bone'] + hints['none_bone'])
    for base, overlay in (('bone', 'none_bone'), ('none_bone', 'bone')):
        bottom = [frame] + [make_shape(base, p) for p in silhouette]
        # Each choice restores the same upper layers, including nested islands.
        consider(bottom + outlines[overlay] + top)
        # Source geometry may continue underneath the ignore layer. It is
        # accepted only if the final ordered pixels match the reference.
        if hints[overlay]:
            consider(bottom + [make_shape(overlay, p) for p in hints[overlay]] + top)
    if best is not None:
        return best
    # Difficult digital contours may fail both compact compositions. Keep
    # the single background even on this route and verify the final class map.
    shapes = [frame]
    for value in (1, 2, 255):
        shapes.extend(_independent_shapes(mask == value, NAMES[value], size))
    if not np.array_equal(render_ordered(shapes, size), mask):
        raise ValueError('分层多边形逐像素回读失败，已停止导出。')
    return shapes


def _independent_shapes(pixels, label, size):
    for adaptive in (True, False):
        generated = [make_shape(label, p) for p in editable_polygons(pixels, adaptive=adaptive)]
        if np.array_equal(region_from_shapes(generated, size), pixels):
            return generated
    raise ValueError(f'{label} 多边形回读校验失败，已停止导出以保护标注。')


def export_document(result, destination: Path, *, layout='layered'):
    start = time.perf_counter()
    annotation = result.prepared.annotation
    document = deepcopy(annotation.document)
    # Preserve the user-authored specimen helper, but do not retain stale class
    # polygons, masks, or per-shape generated_by filters from earlier tools.
    specimen_shapes = [s for s in document['shapes'] if s['label'] == 'specimen']
    if layout == 'layered':
        shapes = _ordered_shapes(result)
    elif layout == 'independent':
        shapes = specimen_shapes
        if not shapes or any(s.get('shape_type') != 'polygon' for s in shapes):
            shapes = _independent_shapes(result.prepared.specimen, 'specimen', annotation.size)
        for value, label in NAMES.items():
            shapes.extend(_independent_shapes(result.mask == value, label, annotation.size))
    else:
        raise ValueError('未知导出格式。')
    if len(shapes) > MAX_SHAPES or sum(len(s['points']) for s in shapes) > MAX_VERTICES:
        raise ValueError('输出图形复杂度过高，请检查原稿或增大小区域阈值。')
    document['shapes'] = shapes
    document['version'] = '6.3.1'
    if annotation.image_path:
        try:
            document['imagePath'] = os.path.relpath(annotation.image_path, destination.parent).replace('\\', '/')
        except ValueError:  # Cross-drive relative paths are undefined on Windows.
            document['imagePath'] = str(annotation.image_path)
        if not annotation.use_embedded:
            document['imageData'] = None
    elif annotation.use_embedded:
        document['imagePath'] = Path(str(document.get('imagePath') or 'embedded.png')).name
    report = {**result.report, 'output_shapes': len(shapes),
              'output_vertices': sum(len(s['points']) for s in shapes),
              'roundtrip_pixel_differences': 0,
              'vectorize_and_validate_seconds': round(time.perf_counter()-start, 3)}
    report['layout'] = layout
    report['vertices_by_label'] = {
        label: sum(len(s['points']) for s in shapes if s['label'] == label)
        for label in (*NAMES.values(), 'specimen')
    }
    document['bone_optimizer'] = {
        'version': __version__, 'created_at': datetime.now(timezone.utc).isoformat(),
        'source_sha256': annotation.digest, 'source_name': annotation.path.name,
        'format': LAYERED_FORMAT if layout == 'layered' else 'editable-polygons', 'report': report,
    }
    return document, report


def make_shape(label, points):
    return {'label': label, 'points': points, 'group_id': None,
            'description': '', 'shape_type': 'polygon', 'flags': {}, 'mask': None}
