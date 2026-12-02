"""Đồng bộ frontend tĩnh sang docs để triển khai GitHub Pages.

Mặc định chỉ ghi đè/copy các file do frontend quản lý; các tài liệu riêng đã có
trong docs/ (Markdown, DOCX...) được giữ nguyên.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def sync_tree(source: Path, destination: Path) -> int:
    """Copy file trong source sang destination và trả về số file đã đồng bộ."""
    copied = 0
    for source_file in source.rglob("*"):
        if not source_file.is_file():
            continue
        target_file = destination / source_file.relative_to(source)
        target_file.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_file, target_file)
        copied += 1
    return copied


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Copy frontend/ sang docs/ mà không xóa tài liệu riêng của docs/.",
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=PROJECT_ROOT / "frontend",
        help="Thư mục frontend nguồn (mặc định: frontend/).",
    )
    parser.add_argument(
        "--destination",
        type=Path,
        default=PROJECT_ROOT / "docs",
        help="Thư mục triển khai đích (mặc định: docs/).",
    )
    args = parser.parse_args()

    source = args.source.resolve()
    destination = args.destination.resolve()
    if not source.is_dir():
        parser.error(f"Không tìm thấy thư mục nguồn: {source}")
    if source == destination:
        parser.error("Thư mục nguồn và đích phải khác nhau.")

    destination.mkdir(parents=True, exist_ok=True)
    copied = sync_tree(source, destination)
    print(f"Synced {copied} files: {source} -> {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
