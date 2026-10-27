from __future__ import annotations

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a manifest of exported cell MIP images across all mouse folders."
    )
    parser.add_argument("--root-dir", type=Path, required=True, help="Dataset root with mouse folders")
    parser.add_argument("--output", type=Path, required=True, help="Output manifest .txt path")
    parser.add_argument(
        "--patterns",
        nargs="+",
        default=["cell_*_mip.tiff", "cell_*_mip.tif"],
        help="Glob patterns to collect cell image files",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root_dir = args.root_dir.expanduser().resolve()
    output = args.output.expanduser().resolve()

    if not root_dir.exists() or not root_dir.is_dir():
        raise FileNotFoundError(f"Root directory not found: {root_dir}")

    found: set[Path] = set()
    for pattern in args.patterns:
        for path in root_dir.rglob(pattern):
            if path.is_file():
                found.add(path.resolve())

    files = sorted(found)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as f:
        for path in files:
            f.write(str(path))
            f.write("\n")

    print(f"Root: {root_dir}")
    print(f"Manifest: {output}")
    print(f"Images found: {len(files)}")


if __name__ == "__main__":
    main()
