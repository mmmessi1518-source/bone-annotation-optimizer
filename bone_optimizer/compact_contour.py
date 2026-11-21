"""Shorten editable contours without changing their Labelme pixel coverage."""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image, ImageDraw


def draw_polygons(polygons, size):
    image = Image.new('1', size)
    draw = ImageDraw.Draw(image)
    for points in polygons:
        draw.polygon([tuple(p) for p in points], fill=1, outline=1)
    return np.asarray(image)


def draw_polygon(points, size):
    return draw_polygons((points,), size)


def _matches_edge(arc, inside_right):
    """Check a monotone arc with a temporary closure on its interior side."""
    start, end = arc[0], arc[-1]
    axis = int(abs(end[1] - start[1]) > abs(end[0] - start[0]))
    across = 1 - axis
    distance = end[axis] - start[axis]
    steps = np.diff(arc[:, axis])
    if distance == 0 or (steps * np.sign(distance) < 0).any():
        return False
    low, high = arc.min(axis=0), arc.max(axis=0)
    to_high = (distance > 0) == (inside_right == (axis == 1))
    closure = np.array([end, start])
    closure[:, across] = high[across] + 2 if to_high else low[across] - 2
    low[across] = min(low[across], closure[0, across])
    high[across] = max(high[across], closure[0, across])
    size = tuple(high - low + 1)
    if size[0] * size[1] > 250_000:
        return False
    return np.array_equal(
        draw_polygon(np.vstack((arc, closure)) - low, size),
        draw_polygon(np.vstack((start, end, closure)) - low, size),
    )


def _shortcuts(points, coarse, inside_right):
    # Approximation suggests which stretches may share a straight edge. The
    # original contour order, rather than the approximation's output order,
    # preserves winding and handles an occasional repeated contour coordinate.
    anchors = set(map(tuple, coarse))
    indices = [i for i, p in enumerate(points) if tuple(p) in anchors]
    if len(indices) < 3:
        return None
    start = indices[0]
    ordered = np.concatenate((points[start:], points[:start + 1]))
    ends = [i - start for i in indices] + [len(points)]
    keep = [0]
    for left, right in zip(ends, ends[1:]):
        pending = [(left, right)]
        while pending:
            left, right = pending.pop()
            if right == left + 1 or _matches_edge(ordered[left:right + 1], inside_right):
                keep.append(right)
                continue
            middle = (left + right) // 2
            pending.extend(((middle, right), (left, middle)))
    return ordered, keep


def _validate_shortcuts(ordered, keep, original, origin, size):
    candidate = ordered[keep[:-1]]
    diff = original ^ draw_polygon(candidate - origin, size)
    if not diff.any():
        return candidate
    # A junction may fill differently after two neighboring shortcuts. Restore
    # just the candidate arcs near altered pixels before checking again.
    repaired = []
    for left, right in zip(keep, keep[1:]):
        repaired.append(left)
        if right <= left + 1:
            continue
        arc = ordered[left:right + 1] - origin
        x0, y0 = np.maximum(0, arc.min(axis=0) - 2)
        x1, y1 = arc.max(axis=0) + 3
        if diff[y0:y1, x0:x1].any():
            repaired.extend(range(left + 1, right))
    if len(keep)-1 < len(repaired) < len(ordered)-1:
        candidate = ordered[repaired]
        if np.array_equal(original, draw_polygon(candidate - origin, size)):
            return candidate
    return None


def compact_exact(contour):
    points = contour.reshape(-1, 2)
    if len(points) <= 4:
        return points.tolist()
    x, y, w, h = cv2.boundingRect(contour)
    origin = np.array([x, y])
    size = (w, h)
    original = draw_polygon(points - origin, size)
    coarse = cv2.approxPolyDP(contour, 1.0, True).reshape(-1, 2)
    if 3 <= len(coarse) < len(points) and np.array_equal(original, draw_polygon(coarse - origin, size)):
        return coarse.tolist()

    # Check candidate edges separately so that one inaccurate corner does
    # not disqualify the rest of a long contour. Keep the complete fill check
    # because junctions and scanline ties can depend on the neighboring edges.
    if len(coarse) < len(points) and len(points) > 12:
        trial = _shortcuts(points, coarse, cv2.contourArea(contour, oriented=True) < 0)
        if trial is not None and len(trial[1])-1 < len(points):
            local = _validate_shortcuts(*trial, original, origin, size)
            if local is not None:
                return local.tolist()
    for epsilon in (0.75, 0.5, 0.35):
        candidate = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2)
        if 3 <= len(candidate) < len(points) and np.array_equal(original, draw_polygon(candidate - origin, size)):
            return candidate.tolist()
    return points.tolist()
