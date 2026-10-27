from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import tifffile


CSV_FIELDS = [
    "index",
    "path",
    "non_empty",
    "image_height",
    "image_width",
    "bbox_min_row",
    "bbox_max_row",
    "bbox_min_col",
    "bbox_max_col",
    "bbox_height",
    "bbox_width",
    "bbox_area",
    "component_area",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute bounding boxes for a manifest chunk.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--start", type=int, required=True, help="Start index (inclusive)")
    parser.add_argument("--end", type=int, required=True, help="End index (exclusive)")
    parser.add_argument("--output", type=Path, required=True, help="Output CSV for this chunk")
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


def _bbox_all_foreground(mask: np.ndarray) -> tuple[int, int, int, int, int] | None:
    """Return bbox and foreground-pixel count for all mask pixels."""
    if mask.size == 0 or not np.any(mask):
        return None

    rows, cols = np.where(mask)
    if rows.size == 0 or cols.size == 0:
        return None

    min_row = int(rows.min())
    max_row = int(rows.max())
    min_col = int(cols.min())
    max_col = int(cols.max())
    foreground_pixel_count = int(rows.size)
    return min_row, max_row, min_col, max_col, foreground_pixel_count


def main() -> None:
    args = parse_args()

    if args.start < 0 or args.end < 0 or args.end < args.start:
        raise ValueError("Invalid start/end values")

    manifest = args.manifest.expanduser().resolve()
    if not manifest.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest}")

    lines = [line.strip() for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    n = len(lines)
    start = min(args.start, n)
    end = min(args.end, n)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()

        for idx in range(start, end):
            img_path = Path(lines[idx])
            row = {
                "index": idx,
                "path": str(img_path),
                "non_empty": 0,
                "image_height": 0,
                "image_width": 0,
                "bbox_min_row": -1,
                "bbox_max_row": -1,
                "bbox_min_col": -1,
                "bbox_max_col": -1,
                "bbox_height": 0,
                "bbox_width": 0,
                "bbox_area": 0,
                "component_area": 0,
            }

            try:
                arr = tifffile.imread(str(img_path))
                image_2d = _to_2d(np.asarray(arr))
                mask = _binary_foreground_mask(image_2d)
            except Exception:
                writer.writerow(row)
                continue

            h, w = mask.shape
            row["image_height"] = int(h)
            row["image_width"] = int(w)

            bbox = _bbox_all_foreground(mask)
            if bbox is None:
                writer.writerow(row)
                continue

            min_row, max_row, min_col, max_col, foreground_pixel_count = bbox
            bbox_h = int(max_row - min_row + 1)
            bbox_w = int(max_col - min_col + 1)

            row.update(
                {
                    "non_empty": 1,
                    "bbox_min_row": int(min_row),
                    "bbox_max_row": int(max_row),
                    "bbox_min_col": int(min_col),
                    "bbox_max_col": int(max_col),
                    "bbox_height": bbox_h,
                    "bbox_width": bbox_w,
                    "bbox_area": int(bbox_h * bbox_w),
                    "component_area": foreground_pixel_count,
                }
            )
            writer.writerow(row)

    print(f"Manifest: {manifest}")
    print(f"Chunk: [{start}, {end})")
    print(f"Output: {args.output}")


if __name__ == "__main__":
    main()
