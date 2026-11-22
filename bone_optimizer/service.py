from __future__ import annotations

from pathlib import Path
import re

import numpy as np
import time
import tempfile

from PIL import Image

from .annotation_io import (LAYERED_FORMAT, NAMES, open_image_header, assert_source_unchanged, load_annotation, publish_new,
                            render_ordered, write_new_json)
from .core import prepare, optimize
from .thin_gaps import DEFAULT_THIN_GAP_WIDTH
from .vectorize import export_document


def export_result(result, destination, *, layout='layered'):
    start = time.perf_counter()
    annotation = result.prepared.annotation
    destination = Path(destination)
    if destination.resolve() == annotation.path.resolve():
        raise ValueError('优化输出不能与手动原稿相同。')
    if annotation.image_path and annotation.image_path.anchor.casefold() != destination.resolve().anchor.casefold():
        raise ValueError(f'当前 Labelme 版本无法跨磁盘保存编辑。请把优化版放在照片所在的 {annotation.image_path.anchor} 磁盘。')
    assert_source_unchanged(annotation)
    document, report = export_document(result, destination, layout=layout)
    assert_source_unchanged(annotation)
    written = write_new_json(document, destination, annotation.path)
    report['export_seconds'] = round(time.perf_counter()-start, 3)
    return written, report


def process_file(source, destination, threshold=100, mode='auto', image_root=None, *,
                 thin_gap_width=DEFAULT_THIN_GAP_WIDTH, layout='layered'):
    start = time.perf_counter()
    annotation = load_annotation(Path(source), Path(image_root) if image_root else None)
    result = optimize(prepare(annotation, mode), threshold, thin_gap_width=thin_gap_width)
    written, report = export_result(result, Path(destination), layout=layout)
    report['total_seconds'] = round(time.perf_counter()-start, 3)
    return written, report


def load_training_mask(source, image_root=None):
    """Read the saved annotation again, so later Labelme edits reach training."""
    annotation = load_annotation(Path(source), Path(image_root) if image_root else None)
    document = annotation.document
    layout = (document.get('bone_optimizer') or {}).get('format')
    if layout == LAYERED_FORMAT:
        mask = render_ordered(document['shapes'], annotation.size)
    elif layout == 'editable-polygons':
        mask = optimize(prepare(annotation), threshold=0, thin_gap_width=0).mask
    else:
        raise ValueError('请选择工具导出的优化 JSON，手动原稿请先完成优化。')
    return annotation, mask


def palette_bytes(colors):
    if set(colors) != set(NAMES):
        raise ValueError('调色板需要包含全部四个类别。')
    palette = bytearray(768)
    for value, rgb in colors.items():
        if len(rgb) != 3 or any(type(c) is not int or not 0 <= c <= 255 for c in rgb):
            raise ValueError(f'{NAMES[value]} 的颜色无效。')
        palette[3*value:3*value+3] = bytes(rgb)
    return bytes(palette)


def save_training_mask(annotation, mask, directory, *, colors=None):
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    image_stem = Path(annotation.document.get('imagePath') or annotation.path.name).stem
    destination = directory / (image_stem + '.png')
    palette = palette_bytes(colors) if colors is not None else None
    if mask.dtype != np.uint8 or mask.shape != annotation.size[::-1]:
        raise ValueError('训练标签的尺寸或像素类型不匹配。')
    assert_source_unchanged(annotation)
    with tempfile.NamedTemporaryFile(dir=directory, suffix='.tmp', delete=False) as handle:
        temporary = Path(handle.name)
    try:
        with Image.fromarray(mask) as png:
            if palette is not None:
                png.putpalette(palette)
            png.save(temporary, format='PNG', compress_level=1)
        with open_image_header(temporary) as check:
            if (check.size != annotation.size or check.mode != ('P' if palette else 'L')
                    or (palette and bytes(check.getpalette()) != palette)):
                raise ValueError('PNG 格式、尺寸或调色板回读不一致。')
            for y in range(0, check.height, 256):
                end = min(y + 256, check.height)
                if not np.array_equal(np.asarray(check.crop((0, y, check.width, end))), mask[y:end]):
                    raise ValueError('PNG 回读的训练标签与优化结果不一致。')
        assert_source_unchanged(annotation)
        return publish_new(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def export_training_mask(source, directory, image_root=None, *, colors=None):
    annotation, mask = load_training_mask(source, image_root)
    return save_training_mask(annotation, mask, directory, colors=colors)


def optimized_name(source):
    stem = re.sub(r'_优化版(?:__\d+)?$', '', source.stem)
    return stem + '_优化版.json'


def plan_files(sources, output_root, input_root=None):
    """Plan safe names in the chosen directory, optionally retaining subdirectories."""
    output_root = Path(output_root).resolve()
    input_root = Path(input_root).resolve() if input_root else None
    jobs, seen = [], set()
    for source in sources:
        source = Path(source).resolve()
        directory = source.parent.relative_to(input_root) if input_root else Path()
        target = output_root / directory / optimized_name(source)
        base = target
        number = 1
        while target == source or target in seen or target.exists():
            number += 1
            target = base.with_name(f'{base.stem}__{number}{base.suffix}')
        seen.add(target)
        jobs.append((source, target))
    return jobs
