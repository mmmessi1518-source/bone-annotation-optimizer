from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import time

import cv2
import numpy as np

from .annotation_io import Annotation, LABELS, NAMES, LAYERED_FORMAT, region_from_shapes, render_ordered
from .thin_gaps import DEFAULT_THIN_GAP_WIDTH, MAX_THIN_GAP_WIDTH, thin_gap_roi

cv2.setNumThreads(2)
MODE_NAMES = {'auto': '自动判断', 'bone': '已画 bone，补出 none_bone',
              'none_bone': '已画 none_bone，补出 bone', 'explicit': '两类都已画，冲突和空隙转 ignore'}


@dataclass
class Prepared:
    annotation: Annotation
    base: np.ndarray
    specimen: np.ndarray
    component_region: tuple[slice, slice]
    components: np.ndarray
    areas: np.ndarray
    classes: np.ndarray
    original: np.ndarray
    inferred_class: int | None
    report: dict


@dataclass
class Result:
    prepared: Prepared
    mask: np.ndarray
    report: dict


def prepare(annotation: Annotation, mode='auto') -> Prepared:
    start = time.perf_counter()
    if mode not in MODE_NAMES:
        raise ValueError('未知处理模式。')
    shapes = annotation.document['shapes']
    counts = Counter(s.get('label') for s in shapes)
    unknown = set(counts) - LABELS
    if unknown:
        raise ValueError(f'发现未知标签 {sorted(map(str, unknown))}；请使用 bone、none_bone、specimen、background、ignore。')
    layered = (annotation.document.get('bone_optimizer') or {}).get('format') == LAYERED_FORMAT
    if layered:
        original = render_ordered(shapes, annotation.size)
        regions = {name: original == value for value, name in NAMES.items()}
        regions['specimen'] = original != 0
        if mode == 'auto':
            mode = 'explicit'
    else:
        regions = {label: region_from_shapes([s for s in shapes if s['label'] == label], annotation.size)
                   for label in LABELS}
        original = np.full((annotation.size[1], annotation.size[0]), 254, dtype=np.uint8)
        original[regions['specimen']] = 3
        for value, name in NAMES.items():
            original[regions[name]] = value
    specimen = regions['specimen']
    if not layered and not specimen.any():
        raise ValueError('缺少有效 specimen 外轮廓，请先画出整个样品。')
    bone, nonbone = regions['bone'] & specimen, regions['none_bone'] & specimen
    ignore = regions['ignore'] & specimen
    if np.any(regions['background'] & specimen & ~ignore):
        raise ValueError('background 与 specimen 内部重叠，请检查外轮廓和背景图形。')
    has_bone, has_nonbone = bool(bone.any()), bool(nonbone.any())
    if mode == 'auto':
        if counts['bone'] and counts['none_bone']:
            mode = 'explicit'
        elif has_bone:
            mode = 'bone'
        elif has_nonbone:
            mode = 'none_bone'
        elif np.all(ignore[specimen]):
            mode = 'explicit'
        else:
            raise ValueError('样品内部没有有效 bone 或 none_bone 标注，无法推导类别。')
    checked_existing_complement = False
    if mode in ('bone', 'none_bone'):
        required = has_bone if mode == 'bone' else has_nonbone
        if not required:
            raise ValueError('所选相减模式与标注不符：样品内缺少指定的一类组织。')
        source = bone if mode == 'bone' else nonbone
        existing_complement = nonbone if mode == 'bone' else bone
        if existing_complement.any():
            expected_complement = specimen & ~source & ~ignore
            differences = int(np.count_nonzero((existing_complement & ~ignore) ^ expected_complement))
            if differences:
                raise ValueError(
                    f'现有另一类组织与所选相减结果有 {differences:,} 个像素不一致。'
                    '请使用「自动判断」或「两类都已画」模式复核，'
                    '以免覆盖手动修改。'
                )
            checked_existing_complement = True
    overlap_pixels = gap_pixels = 0
    if mode == 'explicit':
        conflicts = bone & nonbone & ~ignore
        gaps = specimen & ~(bone | nonbone | ignore)
        overlap_pixels = int(np.count_nonzero(conflicts))
        gap_pixels = int(np.count_nonzero(gaps))
        ignore |= conflicts | gaps
        del conflicts, gaps
    elif mode == 'bone':
        nonbone = specimen & ~bone
    else:
        bone = specimen & ~nonbone
    base = np.zeros(specimen.shape, dtype=np.uint8)
    base[bone] = 1
    base[nonbone] = 2
    base[ignore] = 255
    inferred_class = None
    if mode == 'none_bone' and not counts['bone']:
        inferred_class = 1
    elif mode == 'bone' and not counts['none_bone']:
        inferred_class = 2
    else:
        # Legacy inputs include a computed Mask next to hand-drawn polygons.
        # Use its provenance only after verifying it still equals the complement.
        for value, other in ((1, 2), (2, 1)):
            label_shapes = [shape for shape in shapes if shape['label'] == NAMES[value]]
            if (label_shapes and counts[NAMES[other]]
                    and all(shape.get('shape_type') == 'mask'
                            and shape.get('generated_by') == 'specimen-mask-converter' for shape in label_shapes)
                    and np.array_equal(regions[NAMES[value]] & ~ignore,
                                       specimen & ~regions[NAMES[other]] & ~ignore)):
                inferred_class = value
                break
    warnings = list(annotation.warnings)
    if checked_existing_complement:
        warnings.append('现有另一类组织与相减结果逐像素一致，已核对并允许按所选模式重新计算。')
    if overlap_pixels or gap_pixels:
        warnings.append('两类显式标注中存在交叠或未覆盖位置，已转 ignore；请查看改动高亮。')
    report = {'mode': mode, 'mode_description': MODE_NAMES[mode], 'input_shape_counts': dict(counts),
              'checked_existing_complement': checked_existing_complement,
              'clipped_tissue_pixels': int(((regions['bone'] | regions['none_bone']) & ~specimen).sum()),
              'overlap_to_ignore_pixels': overlap_pixels, 'gap_to_ignore_pixels': gap_pixels,
              'outside_ignore_to_background_pixels': int((regions['ignore'] & ~specimen).sum()),
              'warnings': warnings}
    del regions, bone, nonbone, ignore
    # Outside the specimen all pixels are background, so cropping the component
    # calculation does not cut or join any tissue component.
    x, y, width, height = cv2.boundingRect(specimen.view(np.uint8))
    component_region = np.s_[y:y+height, x:x+width]
    local = base[component_region]
    component_ids = np.zeros(local.shape, dtype=np.int32)
    area_parts, class_parts = [np.array([0], dtype=np.int64)], [np.array([0], dtype=np.uint8)]
    offset = 0
    for value in (1, 2):
        positive = local == value
        if not positive.any():
            continue
        count, labels, stats, _ = cv2.connectedComponentsWithStats(positive.view(np.uint8), connectivity=8)
        np.add(labels, offset, out=labels, where=positive)
        np.copyto(component_ids, labels, where=positive)
        area_parts.append(stats[1:, cv2.CC_STAT_AREA].astype(np.int64))
        class_parts.append(np.full(count-1, value, dtype=np.uint8))
        offset += count-1
        del labels, positive
    report['prepare_seconds'] = round(time.perf_counter()-start, 3)
    return Prepared(annotation, base, specimen, component_region, component_ids, np.concatenate(area_parts),
                    np.concatenate(class_parts), original, inferred_class, report)


def optimize(prepared: Prepared, threshold=100, *, thin_gap_width=DEFAULT_THIN_GAP_WIDTH) -> Result:
    start = time.perf_counter()
    if isinstance(threshold, bool) or not isinstance(threshold, int) or threshold < 0:
        raise ValueError('小区域阈值须为非负整数；0 表示关闭。')
    if isinstance(thin_gap_width, bool) or not isinstance(thin_gap_width, int) or not 0 <= thin_gap_width <= MAX_THIN_GAP_WIDTH:
        raise ValueError(f'细缝宽度须为 0 至 {MAX_THIN_GAP_WIDTH} 的整数；0 表示关闭。')
    small = (prepared.areas > 0) & (prepared.areas <= threshold)
    mask = prepared.base.copy()
    mask[prepared.component_region][small[prepared.components]] = 255
    changed = {NAMES[v]: {'components': int(np.count_nonzero(small & (prepared.classes == v))),
                         'pixels': int(prepared.areas[small & (prepared.classes == v)].sum())}
               for v in (1, 2)}
    inferred = prepared.inferred_class
    thin_pixels = 0
    if thin_gap_width and inferred is not None:
        # Detect against the original classes. Already filtered islands are
        # counted once, and their new ignore pixels cannot create new gaps.
        thin = thin_gap_roi(prepared.base, inferred, thin_gap_width)
        if thin is not None:
            region, gaps = thin
            target = mask[region]
            gaps &= target == inferred
            thin_pixels = int(np.count_nonzero(gaps))
            target[gaps] = 255
    report = {**prepared.report, 'threshold_original_pixels': threshold, 'connectivity': 8,
              'small_regions_to_ignore': changed,
              'thin_gap_width_original_pixels': thin_gap_width,
              'thin_gaps_to_ignore': {'label': NAMES.get(inferred), 'pixels': thin_pixels},
              'pixel_counts': {name: int(np.count_nonzero(mask == v)) for v, name in NAMES.items()},
              'filter_seconds': round(time.perf_counter()-start, 3)}
    return Result(prepared, mask, report)
