from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import tifffile


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Crop/pad cell MIPs to global bbox size for a manifest chunk.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--end", type=int, required=True)
    parser.add_argument("--global-bbox-json", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--pad-to-target-size",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Pad with zeros to keep fixed target size when crop extends outside image bounds",
    )
    parser.add_argument(
        "--extra-padding-px",
        type=int,
        default=0,
        help="Extra padding in pixels applied on each side of global target bbox",
    )
    return parser.parse_args()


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
        # Volumetric stack stored as ZxYxX
        return np.max(arr, axis=0)
    raise ValueError(f"Unsupported TIFF dimensionality: {arr.ndim}")


def _binary_foreground_mask(image_2d: np.ndarray) -> np.ndarray:
    """Foreground mask: treat all nonzero pixels as mask foreground."""
    if image_2d.dtype == np.bool_:
        return image_2d

    finite = np.isfinite(image_2d)
    if not np.any(finite):
        return np.zeros_like(image_2d, dtype=bool)
    return finite & (image_2d > 0)


def _bbox_center(mask: np.ndarray) -> tuple[int, int]:
    if mask.size == 0 or not np.any(mask):
        h, w = mask.shape
        return h // 2, w // 2

    rows, cols = np.where(mask)
    min_row = int(rows.min())
    max_row = int(rows.max())
    min_col = int(cols.min())
    max_col = int(cols.max())
    center_row = int((int(min_row) + int(max_row)) // 2)
    center_col = int((int(min_col) + int(max_col)) // 2)
    return center_row, center_col


def _crop_or_pad(image: np.ndarray, center_row: int, center_col: int, target_h: int, target_w: int) -> np.ndarray:
    src_h, src_w = image.shape
    out = np.zeros((target_h, target_w), dtype=image.dtype)

    src_r0 = center_row - (target_h // 2)
    src_c0 = center_col - (target_w // 2)
    src_r1 = src_r0 + target_h
    src_c1 = src_c0 + target_w

    inter_r0 = max(0, src_r0)
    inter_c0 = max(0, src_c0)
    inter_r1 = min(src_h, src_r1)
    inter_c1 = min(src_w, src_c1)

    if inter_r1 <= inter_r0 or inter_c1 <= inter_c0:
        return out

    dst_r0 = inter_r0 - src_r0
    dst_c0 = inter_c0 - src_c0
    dst_r1 = dst_r0 + (inter_r1 - inter_r0)
    dst_c1 = dst_c0 + (inter_c1 - inter_c0)

    out[dst_r0:dst_r1, dst_c0:dst_c1] = image[inter_r0:inter_r1, inter_c0:inter_c1]
    return out


def _crop_without_padding(image: np.ndarray, center_row: int, center_col: int, target_h: int, target_w: int) -> np.ndarray:
    src_h, src_w = image.shape
    src_r0 = center_row - (target_h // 2)
    src_c0 = center_col - (target_w // 2)
    src_r1 = src_r0 + target_h
    src_c1 = src_c0 + target_w

    inter_r0 = max(0, src_r0)
    inter_c0 = max(0, src_c0)
    inter_r1 = min(src_h, src_r1)
    inter_c1 = min(src_w, src_c1)

    if inter_r1 <= inter_r0 or inter_c1 <= inter_c0:
        return image[0:0, 0:0]

    return image[inter_r0:inter_r1, inter_c0:inter_c1]


def _to_binary_uint8(image_2d: np.ndarray) -> np.ndarray:
    """Convert any 2D mask-like image to compact single-channel uint8 binary (0/255)."""
    finite = np.isfinite(image_2d)
    if not np.any(finite):
        return np.zeros(image_2d.shape, dtype=np.uint8)
    return (finite & (image_2d > 0)).astype(np.uint8) * 255


def main() -> None:
    args = parse_args()

    manifest = args.manifest.expanduser().resolve()
    source_root = args.source_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    cfg_path = args.global_bbox_json.expanduser().resolve()

    if not manifest.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest}")
    if not cfg_path.exists():
        raise FileNotFoundError(f"Global bbox json not found: {cfg_path}")

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    base_h = int(cfg.get("global_max_height", 0))
    base_w = int(cfg.get("global_max_width", 0))
    base_square = int(cfg.get("global_square_size", max(base_h, base_w)))
    extra = int(args.extra_padding_px)
    if extra < 0:
        raise ValueError(f"extra_padding_px must be >= 0, got {extra}")

    target_size = base_square + (2 * extra)
    target_h = target_size
    target_w = target_size
    if target_h <= 0 or target_w <= 0:
        raise ValueError(f"Invalid target size in {cfg_path}: h={target_h}, w={target_w}")

    lines = [line.strip() for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    n = len(lines)
    start = min(max(args.start, 0), n)
    end = min(max(args.end, 0), n)

    output_root.mkdir(parents=True, exist_ok=True)

    processed = 0
    for idx in range(start, end):
        src_path = Path(lines[idx]).resolve()
        if not src_path.exists():
            continue

        arr = tifffile.imread(str(src_path))
        image_2d = _to_2d(np.asarray(arr))
        mask = _binary_foreground_mask(image_2d)
        c_row, c_col = _bbox_center(mask)
        if args.pad_to_target_size:
            cropped = _crop_or_pad(image_2d, c_row, c_col, target_h, target_w)
        else:
            cropped = _crop_without_padding(image_2d, c_row, c_col, target_h, target_w)
        cropped_binary = _to_binary_uint8(cropped)

        try:
            rel = src_path.relative_to(source_root)
        except ValueError:
            rel = Path(src_path.name)

        dst_path = output_root / rel
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        tifffile.imwrite(str(dst_path), cropped_binary, compression="zlib", compressionargs={"level": 9})
        processed += 1

    print(f"Manifest: {manifest}")
    print(f"Chunk: [{start}, {end})")
    print(f"Base target size (HxW): {base_h}x{base_w}")
    print(f"Base square size: {base_square}")
    print(f"Extra padding px: {extra}")
    print(f"Effective target size (square): {target_h}x{target_w}")
    print(f"Pad to target size: {args.pad_to_target_size}")
    print(f"Output root: {output_root}")
    print(f"Processed files: {processed}")


if __name__ == "__main__":
    main()
