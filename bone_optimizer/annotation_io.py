from __future__ import annotations

import base64
import hashlib
import json
import math
import os
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import tempfile
from threading import Lock

import numpy as np
from PIL import Image, ImageDraw, ImageOps

NAMES = {0: 'background', 1: 'bone', 2: 'none_bone', 255: 'ignore'}
COLORS = {0: (0, 0, 0), 1: (0, 255, 0), 2: (255, 0, 0), 255: (255, 255, 255)}
LABELS = set(NAMES.values()) | {'specimen'}
MAX_PIXELS = 250_000_000
MAX_IMAGE_SIDE = 32767
_IMAGE_OPEN_LOCK = Lock()


@dataclass
class Annotation:
    path: Path
    document: dict
    image_path: Path | None
    image: Image.Image
    digest: str
    warnings: list[str]
    use_embedded: bool = False

    @property
    def size(self):
        return self.image.size


def locate_image(source: Path, image_ref: str, image_root: Path | None = None):
    reference = Path(image_ref.replace('\\', '/'))
    exact = (source.parent / reference).resolve()
    if exact.is_file():
        return exact, False
    # A moved annotation directory often introduces one more parent component.
    candidates = set()
    tail = [part for part in reference.parts if part not in ('..', '.', reference.anchor)]
    for parent in source.parents:
        for candidate in (parent / reference, parent.joinpath(*tail)):
            if candidate.is_file():
                candidates.add(candidate.resolve())
    if len(candidates) == 1:
        return candidates.pop(), True
    if not candidates and image_root and image_root.is_dir():
        candidates = {p.resolve() for p in image_root.rglob(reference.name) if p.is_file()}
    if len(candidates) == 1:
        return candidates.pop(), True
    if len(candidates) > 1:
        raise ValueError(f'找到多张同名照片，无法确定对应关系：{reference.name}。请修正 JSON 的 imagePath。')
    return None, False


def _validate_size(width, height):
    if not all(type(n) is int and n > 0 for n in (width, height)):
        raise ValueError('图像宽高必须是正整数。')
    pixels = width * height
    if pixels > MAX_PIXELS or max(width, height) > MAX_IMAGE_SIDE:
        raise ValueError(
            f'图像为 {width} × {height}（{pixels:,} 像素），超过处理上限：'
            f'{MAX_PIXELS:,} 像素，每边最多 {MAX_IMAGE_SIDE:,} 像素。'
        )


def open_image_header(source):
    # Pillow has a process-wide header check. Raise it only for this open and
    # validate the actual header before loading any image pixels.
    with _IMAGE_OPEN_LOCK:
        previous_limit = Image.MAX_IMAGE_PIXELS
        try:
            Image.MAX_IMAGE_PIXELS = MAX_PIXELS
            original = Image.open(source)
        except Image.DecompressionBombError as exc:
            raise ValueError(f'实际照片尺寸超过 {MAX_PIXELS:,} 像素处理上限。') from exc
        finally:
            Image.MAX_IMAGE_PIXELS = previous_limit
    return original


def _load_photo(source, expected_size, *, apply_orientation):
    with open_image_header(source) as original:
        _validate_size(*original.size)
        orientation = original.getexif().get(274, 1) if apply_orientation else 1
        size = original.size[::-1] if orientation in (5, 6, 7, 8) else original.size
        if size != expected_size:
            raise ValueError(f'照片尺寸 {size} 与 JSON 尺寸 {expected_size} 不符。')
        if orientation in (2, 3, 4, 5, 6, 7, 8):
            ImageOps.exif_transpose(original, in_place=True)
        original.load()
        return original if original.mode == 'RGB' else original.convert('RGB')


def load_annotation(path: Path, image_root: Path | None = None):
    path = path.resolve()
    raw = path.read_bytes()
    document = json.loads(raw.decode('utf-8-sig'))
    if not isinstance(document, dict) or not isinstance(document.get('shapes'), list):
        raise ValueError('文件不是 Labelme 标注 JSON（缺少 shapes）。')
    width, height = document.get('imageWidth'), document.get('imageHeight')
    _validate_size(width, height)
    image_path, repaired = locate_image(path, str(document.get('imagePath') or ''), image_root)
    warnings = []
    embedded = bool(document.get('imageData'))
    if embedded:
        # Labelme gives embedded imageData precedence over the external file.
        image = _load_photo(BytesIO(base64.b64decode(document['imageData'], validate=True)),
                            (width, height), apply_orientation=False)
        warnings.append('使用 JSON 内嵌照片；导出会保留内嵌照片。')
    elif image_path:
        image = _load_photo(image_path, (width, height), apply_orientation=True)
        if repaired:
            warnings.append('原照片引用已失效；已唯一定位照片，导出时修正引用，原稿不变。')
    else:
        raise ValueError('找不到对应照片。请设置「照片目录」，或在 Labelme 中重新保存正确的图片引用。')
    if any(s.get('shape_type') == 'mask' for s in document['shapes']):
        warnings.append('输入包含旧版 Mask；导出会转换为可编辑的多边形。')
    if document.get('bone_optimizer'):
        warnings.append('正在处理已优化文件：保留其中的人工修改和 ignore；需要恢复细节时请重新导入手动原稿。')
    return Annotation(path, document, image_path, image, hashlib.sha256(raw).hexdigest(), warnings, embedded)


def region_from_shapes(shapes, size):
    """Match Labelme/Pillow rasterization, including polygon outline pixels."""
    raster = Image.new('1', size)
    draw = ImageDraw.Draw(raster)
    for shape in shapes:
        kind = shape.get('shape_type') or 'polygon'
        points = np.asarray(shape.get('points', []), dtype=float)
        if points.ndim != 2 or points.shape[1:] != (2,) or not np.isfinite(points).all():
            raise ValueError('图形含无效坐标。')
        xy = [tuple(p) for p in points]
        if kind in ('polygon', 'oriented_rectangle'):
            if len(xy) < 3:
                raise ValueError('多边形至少需要 3 个节点。')
            draw.polygon(xy, outline=1, fill=1)
        elif kind == 'rectangle' and len(xy) == 2:
            (x0, y0), (x1, y1) = xy
            draw.rectangle((min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)), outline=1, fill=1)
        elif kind == 'circle' and len(xy) == 2:
            (cx, cy), (px, py) = xy
            radius = math.hypot(px-cx, py-cy)
            draw.ellipse((cx-radius, cy-radius, cx+radius, cy+radius), outline=1, fill=1)
        elif kind == 'mask' and len(xy) == 2:
            (x0, y0), (x1, y1) = points.astype(int)
            if not (0 <= x0 <= x1 < size[0] and 0 <= y0 <= y1 < size[1]):
                raise ValueError('Mask 范围越过图像边界。')
            with Image.open(BytesIO(base64.b64decode(shape['mask'], validate=True))) as image:
                a = np.asarray(image)
                if a.ndim != 2 or a.shape != (y1-y0+1, x1-x0+1):
                    raise ValueError('Mask 尺寸与边框不一致。')
                piece = Image.fromarray((a != 0).astype(np.uint8)*255).convert('1')
            raster.paste(1, (int(x0), int(y0), int(x1)+1, int(y1)+1), piece)
        else:
            raise ValueError(f'不支持区域类型 {kind}。请用闭合多边形标注组织。')
    return np.asarray(raster, dtype=bool)


LAYERED_FORMAT = 'labelme-ordered-polygons'


def render_ordered(shapes, size):
    """Match Labelme shapes_to_label: each later shape overwrites earlier pixels."""
    raster = Image.new('L', size, 0)
    draw = ImageDraw.Draw(raster)
    values = {name: value for value, name in NAMES.items()}
    for shape in shapes:
        label = shape['label']
        if label not in values:
            raise ValueError(f'分层文件中的标签 {label} 没有训练类别编号。')
        value = values[label]
        if (shape.get('shape_type') or 'polygon') == 'polygon':
            xy = [tuple(p) for p in shape['points']]
            if len(xy) < 3:
                raise ValueError('多边形至少需要 3 个节点。')
            draw.polygon(xy, outline=value, fill=value)
        else:
            region = region_from_shapes([shape], size)
            raster.paste(value, (0, 0, *size), Image.fromarray(region))
    return np.asarray(raster)


def assert_source_unchanged(annotation):
    if hashlib.sha256(annotation.path.read_bytes()).hexdigest() != annotation.digest:
        raise ValueError('原 JSON 在处理期间被修改，请重新导入后再导出。')


def write_new_json(document, destination: Path, source: Path):
    destination = destination.resolve()
    if destination == source.resolve():
        raise ValueError('输出不能覆盖输入原稿，请选择优化版目录。')
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=destination.parent,
                                         suffix='.tmp', delete=False) as handle:
            temporary = Path(handle.name)
            json.dump(document, handle, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
            handle.write('\n')
            handle.flush()
            os.fsync(handle.fileno())
        # Syntax validation is additional to the semantic round-trip check.
        json.loads(temporary.read_text('utf-8'))
        # On Windows rename fails when the destination exists. Do not reserve
        # an empty JSON: a crash must never leave a partial annotation behind.
        return publish_new(temporary, destination)
    finally:
        if temporary:
            temporary.unlink(missing_ok=True)


def publish_new(temporary, destination):
    base, number = destination, 1
    while True:
        try:
            if os.name == 'nt':
                os.rename(temporary, destination)
            else:
                os.link(temporary, destination)
            return destination
        except FileExistsError:
            number += 1
            destination = base.with_name(f'{base.stem}__{number}{base.suffix}')
