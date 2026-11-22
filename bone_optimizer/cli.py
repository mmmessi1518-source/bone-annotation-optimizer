"""Stable machine-callable interface, shared with the desktop application."""
import argparse
import json
from pathlib import Path
import sys

from .service import plan_files, process_file
from .thin_gaps import DEFAULT_THIN_GAP_WIDTH, MAX_THIN_GAP_WIDTH


def main():
    # Logs and JSON reports must also work on Windows machines whose system
    # code page cannot represent Chinese (including clean English CI runners).
    for stream in (sys.stdout, sys.stderr):
        if stream is not None and hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8', errors='backslashreplace')
    parser = argparse.ArgumentParser(description='骨样标注优化：输出可编辑 Labelme JSON，保留原稿。')
    parser.add_argument('input', type=Path)
    parser.add_argument('--output', required=True, type=Path, help='输出目录')
    parser.add_argument('--threshold', type=int, default=100, help='原图像素面积，<= 阈值转 ignore；0 关闭')
    parser.add_argument('--thin-gap-width', type=int, default=DEFAULT_THIN_GAP_WIDTH,
                        metavar=f'0–{MAX_THIN_GAP_WIDTH}', help='推导细缝的最大原图像素宽度，默认 4，0 关闭')
    parser.add_argument('--mode', choices=['auto', 'bone', 'none_bone', 'explicit'], default='auto')
    parser.add_argument('--layout', choices=['layered', 'independent'], default='layered',
                        help='分层训练多边形或逐类独立多边形，默认 layered')
    parser.add_argument('--keep-folders', action='store_true', help='批量导出时保留输入子目录')
    parser.add_argument('--image-root', type=Path)
    parser.add_argument('--report', type=Path, help='可选汇总报告（不覆盖已有文件）')
    args = parser.parse_args()
    if args.threshold < 0:
        parser.error('threshold 不能为负数')
    if not 0 <= args.thin_gap_width <= MAX_THIN_GAP_WIDTH:
        parser.error(f'thin-gap-width 须为 0 至 {MAX_THIN_GAP_WIDTH}')
    root = args.input.resolve() if args.input.is_dir() else None
    if root and (args.output.resolve() == root or args.output.resolve().is_relative_to(root)):
        parser.error('批处理输出目录必须放在输入目录以外')
    sources = sorted(root.rglob('*.json')) if root else [args.input]
    if not sources:
        parser.error('输入目录没有 JSON 文件')
    jobs = plan_files(sources, args.output, root if args.keep_folders else None)
    reports, failures = [], 0
    for source, target in jobs:
        try:
            written, details = process_file(source, target, args.threshold, args.mode, args.image_root,
                                            thin_gap_width=args.thin_gap_width, layout=args.layout)
            report = {'input': str(source), 'output': str(written), 'status': 'success', **details}
        except Exception as exc:
            report = {'input': str(source), 'status': 'error', 'error': str(exc)}
            failures += 1
        reports.append(report)
        print(json.dumps(report, ensure_ascii=False), flush=True)
    if args.report:
        with args.report.open('x', encoding='utf-8') as handle:
            json.dump(reports, handle, ensure_ascii=False, indent=2)
    return 1 if failures else 0
