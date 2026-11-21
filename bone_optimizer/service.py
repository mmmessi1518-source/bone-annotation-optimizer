from __future__ import annotations

from pathlib import Path
import time
import tempfile

from PIL import Image

from .annotation_io import (LAYERED_FORMAT, assert_source_unchanged, load_annotation, publish_new,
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


def export_training_mask(source, directory, image_root=None):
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
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    image_stem = Path(document.get('imagePath') or annotation.path.name).stem
    destination = directory / (image_stem + '.png')
    with tempfile.NamedTemporaryFile(dir=directory, suffix='.tmp', delete=False) as handle:
        temporary = Path(handle.name)
    try:
        Image.fromarray(mask).save(temporary, format='PNG', compress_level=1)
        assert_source_unchanged(annotation)
        return publish_new(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def plan_files(sources, output_root, input_root=None):
    """Preserve relative directories; reject ambiguous duplicate output names."""
    output_root = Path(output_root).resolve()
    input_root = Path(input_root).resolve() if input_root else None
    jobs, seen = [], set()
    for source in sources:
        source = Path(source).resolve()
        relative = source.relative_to(input_root) if input_root else Path(source.name)
        target = output_root / relative
        if source == target.resolve():
            raise ValueError('输出目录与输入目录相同，请选择优化版文件夹。')
        key = str(target).casefold()
        if key in seen:
            raise ValueError('所选文件有同名路径冲突，请通过「导入文件夹」保留目录层级。')
        seen.add(key)
        jobs.append((source, target))
    return jobs
