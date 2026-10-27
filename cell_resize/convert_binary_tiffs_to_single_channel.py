from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import numpy as np
import tifffile


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Convert legacy multi-channel/stack binary TIFF masks to compact single-channel "
            "uint8 (0/255) TIFFs with compression."
        )
    )
    parser.add_argument("--root-dir", type=Path, required=True, help="Root folder to scan for TIFF files")
    parser.add_argument(
        "--include-pattern",
        action="append",
        default=["**/cell_*_mip.tif", "**/cell_*_mip.tiff"],
        help=(
            "Glob pattern(s) to include. Repeat flag for multiple patterns. "
            "Default: **/cell_*_mip.tif and **/cell_*_mip.tiff"
        ),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help=(
            "Output root folder. If omitted, use --in-place to overwrite source files. "
            "When set, relative paths from root-dir are preserved."
        ),
    )
    parser.add_argument(
        "--in-place",
        action="store_true",
        help="Overwrite source TIFF files in place",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip files already single-channel uint8 with only values {0,255}",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print actions only; do not write files")
    parser.add_argument(
        "--compression",
        choices=["zlib", "zstd", "lzw", "group4", "none"],
        default="zlib",
        help="TIFF compression method. group4 is best for strict binary bilevel masks.",
    )
    parser.add_argument(
        "--compression-level",
        type=int,
        default=9,
        help="Compression level for zlib/zstd (higher = smaller/slower). Default: 9",
    )
    return parser.parse_args()


def _iter_matches(root_dir: Path, patterns: list[str]) -> Iterable[Path]:
    seen: set[Path] = set()
    for pattern in patterns:
        for path in root_dir.glob(pattern):
            if path.is_file() and path.suffix.lower() in {".tif", ".tiff"}:
                resolved = path.resolve()
                if resolved not in seen:
                    seen.add(resolved)
                    yield resolved


def _to_2d(arr: np.ndarray) -> np.ndarray:
    if arr.ndim == 2:
        return arr
    if arr.ndim == 3:
        # RGB/RGBA stored as HxWxC
        if arr.shape[-1] in (3, 4):
            return np.max(arr[..., :3], axis=-1)
        # RGB/RGBA stored as CxHxW
        if arr.shape[0] in (3, 4):
            return np.max(arr[:3, ...], axis=0)
        # Volume-like array ZxYxX -> MIP
        return np.max(arr, axis=0)
    raise ValueError(f"Unsupported TIFF dimensionality: {arr.ndim}")


def _to_binary_uint8(image_2d: np.ndarray) -> np.ndarray:
    finite = np.isfinite(image_2d)
    if not np.any(finite):
        return np.zeros(image_2d.shape, dtype=np.uint8)
    return (finite & (image_2d > 0)).astype(np.uint8) * 255


def _write_binary_tiff(path: Path, binary_uint8: np.ndarray, compression: str, compression_level: int) -> None:
    if compression == "none":
        tifffile.imwrite(str(path), binary_uint8)
        return

    if compression == "group4":
        # Group4 expects bilevel content; bool ensures a 1-bit semantic mask.
        tifffile.imwrite(str(path), (binary_uint8 > 0), compression="group4")
        return

    if compression in {"zlib", "zstd"}:
        tifffile.imwrite(
            str(path),
            binary_uint8,
            compression=compression,
            compressionargs={"level": int(compression_level)},
        )
        return

    # lzw and other codecs without explicit level support
    tifffile.imwrite(str(path), binary_uint8, compression=compression)


def _is_single_channel_binary_uint8(arr: np.ndarray) -> bool:
    if arr.ndim != 2 or arr.dtype != np.uint8:
        return False
    unique = np.unique(arr)
    return np.all(np.isin(unique, [0, 255]))


def main() -> None:
    args = parse_args()

    root_input = args.root_dir.expanduser()
    root_dir = root_input.resolve()
    # Common user typo on Linux clusters: "network/..." instead of "/network/...".
    if (not root_dir.exists()) and str(root_input).startswith("network/"):
        normalized = Path("/" + str(root_input))
        if normalized.exists():
            root_dir = normalized.resolve()

    if not root_dir.exists() or not root_dir.is_dir():
        raise FileNotFoundError(f"root-dir not found: {root_dir}")

    if args.in_place and args.output_root is not None:
        raise ValueError("Use either --in-place or --output-root, not both")
    if not args.in_place and args.output_root is None:
        raise ValueError("Specify one of --in-place or --output-root")

    output_root = None if args.output_root is None else args.output_root.expanduser().resolve()
    if output_root is not None:
        output_root.mkdir(parents=True, exist_ok=True)

    patterns = list(dict.fromkeys(args.include_pattern))
    candidates = list(_iter_matches(root_dir, patterns))

    if not candidates:
        print("No TIFF files matched include patterns.")
        return

    converted = 0
    skipped_existing = 0
    failed = 0

    print(f"Root dir: {root_dir}")
    print(f"Matched TIFF files: {len(candidates)}")
    print(f"Mode: {'in-place' if args.in_place else f'output-root -> {output_root}'}")
    print(f"Dry run: {args.dry_run}")
    print(f"Compression: {args.compression}")
    if args.compression in {"zlib", "zstd"}:
        print(f"Compression level: {args.compression_level}")

    for src_path in candidates:
        try:
            arr = np.asarray(tifffile.imread(str(src_path)))
            if args.skip_existing and _is_single_channel_binary_uint8(arr):
                skipped_existing += 1
                continue

            image_2d = _to_2d(arr)
            binary = _to_binary_uint8(image_2d)

            if args.in_place:
                dst_path = src_path
            else:
                rel = src_path.relative_to(root_dir)
                dst_path = output_root / rel  # type: ignore[operator]
                dst_path.parent.mkdir(parents=True, exist_ok=True)

            if args.dry_run:
                print(f"DRY_RUN convert: {src_path} -> {dst_path} | shape {arr.shape} -> {binary.shape}")
            else:
                _write_binary_tiff(
                    path=dst_path,
                    binary_uint8=binary,
                    compression=str(args.compression),
                    compression_level=int(args.compression_level),
                )

            converted += 1
        except Exception as exc:
            failed += 1
            print(f"FAILED: {src_path} | {type(exc).__name__}: {exc}")

    print("\nSummary")
    print(f"Converted: {converted}")
    print(f"Skipped existing binary uint8: {skipped_existing}")
    print(f"Failed: {failed}")

    if failed > 0:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
