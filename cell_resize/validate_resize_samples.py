from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import tifffile


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Validate cell_resize outputs for one run: compare old/new bbox on one image "
            "and verify square output size on random samples."
        )
    )
    parser.add_argument("--run-dir", type=Path, required=True, help="Run directory under cell_bbox_runs/<timestamp>")
    parser.add_argument(
        "--check-image",
        type=Path,
        default=None,
        help="Optional source image path to compare old(all-nonzero) vs binary-foreground bbox",
    )
    parser.add_argument("--sample-count", type=int, default=5, help="How many random output samples to validate")
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible sample selection",
    )
    parser.add_argument(
        "--extra-padding-px",
        type=int,
        default=None,
        help="Override extra padding used for expected target size. Default: read from run_config.env",
    )
    return parser.parse_args()


def _parse_run_config(path: Path) -> dict[str, str]:
    cfg: dict[str, str] = {}
    text = path.read_text(encoding="utf-8")
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if value.startswith('"') and value.endswith('"') and len(value) >= 2:
            value = value[1:-1]
        cfg[key] = value
    return cfg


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


def _bbox_all_nonzero(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    coords = np.argwhere(mask)
    if coords.size == 0:
        return None
    min_row, min_col = coords.min(axis=0)
    max_row, max_col = coords.max(axis=0)
    return int(min_row), int(max_row), int(min_col), int(max_col)


def _binary_foreground_mask(image_2d: np.ndarray) -> np.ndarray:
    if image_2d.dtype == np.bool_:
        return image_2d

    finite = np.isfinite(image_2d)
    if not np.any(finite):
        return np.zeros_like(image_2d, dtype=bool)
    return finite & (image_2d > 0)


def _bbox_all_foreground(mask: np.ndarray) -> tuple[int, int, int, int, int] | None:
    if mask.size == 0 or not np.any(mask):
        return None
    rows, cols = np.where(mask)
    if rows.size == 0 or cols.size == 0:
        return None
    min_row = int(rows.min())
    max_row = int(rows.max())
    min_col = int(cols.min())
    max_col = int(cols.max())
    return min_row, max_row, min_col, max_col, int(rows.size)


def _shape_from_bbox(bbox: tuple[int, int, int, int] | None) -> tuple[int, int] | None:
    if bbox is None:
        return None
    min_row, max_row, min_col, max_col = bbox
    return max_row - min_row + 1, max_col - min_col + 1


def _resolve_output_path(src: Path, source_root: Path, output_root: Path) -> Path:
    try:
        rel = src.resolve().relative_to(source_root.resolve())
    except ValueError:
        rel = Path(src.name)
    return output_root / rel


def _print_bbox_report(image_path: Path) -> None:
    arr = tifffile.imread(str(image_path))
    image_2d = _to_2d(np.asarray(arr))
    old_mask = image_2d > 0
    foreground_mask = _binary_foreground_mask(image_2d)

    old_bbox = _bbox_all_nonzero(old_mask)
    foreground_bbox = _bbox_all_foreground(foreground_mask)

    print("--- Single-image bbox check ---")
    print(f"Image: {image_path}")
    if old_bbox is None:
        print("Old bbox (all nonzero): empty")
    else:
        old_h, old_w = _shape_from_bbox(old_bbox)
        print(f"Old bbox (all nonzero) HxW: {old_h}x{old_w} | {old_bbox}")

    if foreground_bbox is None:
        print("Foreground bbox (all mask pixels > 0): empty")
    else:
        nr0, nr1, nc0, nc1, foreground_count = foreground_bbox
        new_h = nr1 - nr0 + 1
        new_w = nc1 - nc0 + 1
        print(
            f"Foreground bbox (all mask pixels > 0) HxW: {new_h}x{new_w} | "
            f"({nr0}, {nr1}, {nc0}, {nc1}) | foreground_pixels={foreground_count}"
        )


def _find_first_existing_path(manifest_lines: list[str]) -> Path | None:
    for line in manifest_lines:
        p = Path(line)
        if p.exists():
            return p
    return None


def main() -> None:
    args = parse_args()
    run_dir = args.run_dir.expanduser().resolve()

    if not run_dir.exists() or not run_dir.is_dir():
        raise FileNotFoundError(f"Run dir not found: {run_dir}")

    run_config_path = run_dir / "run_config.env"
    manifest_path = run_dir / "cell_tiff_manifest.txt"
    global_bbox_path = run_dir / "global_bbox.json"

    if not run_config_path.exists():
        raise FileNotFoundError(f"Missing run config: {run_config_path}")
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing manifest: {manifest_path}")
    if not global_bbox_path.exists():
        raise FileNotFoundError(f"Missing global bbox json: {global_bbox_path}")

    run_cfg = _parse_run_config(run_config_path)
    source_root = Path(run_cfg.get("ROOT_DIR", "")).expanduser().resolve()
    output_root = Path(run_cfg.get("OUTPUT_ROOT", "")).expanduser().resolve()

    if not str(source_root):
        raise ValueError("ROOT_DIR missing in run_config.env")
    if not str(output_root):
        raise ValueError("OUTPUT_ROOT missing in run_config.env")

    global_bbox = json.loads(global_bbox_path.read_text(encoding="utf-8"))
    base_square = int(
        global_bbox.get(
            "global_square_size",
            max(int(global_bbox.get("global_max_height", 0)), int(global_bbox.get("global_max_width", 0))),
        )
    )

    if args.extra_padding_px is not None:
        extra_padding = int(args.extra_padding_px)
    else:
        extra_padding = int(run_cfg.get("EXTRA_PADDING_PX", 0))

    expected_size = base_square + (2 * extra_padding)
    if expected_size <= 0:
        raise ValueError(f"Invalid expected square size: {expected_size}")

    manifest_lines = [line.strip() for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not manifest_lines:
        raise ValueError(f"Manifest is empty: {manifest_path}")

    print("=== Validation Context ===")
    print(f"Run dir: {run_dir}")
    print(f"Source root: {source_root}")
    print(f"Output root: {output_root}")
    print(f"Manifest entries: {len(manifest_lines)}")
    print(f"Expected square size: {expected_size}x{expected_size} (base_square={base_square}, extra={extra_padding})")

    check_image = args.check_image
    if check_image is None:
        check_image = _find_first_existing_path(manifest_lines)

    if check_image is not None and check_image.exists():
        _print_bbox_report(check_image.resolve())
    else:
        print("--- Single-image bbox check skipped: no existing input image found ---")

    sample_count = max(1, int(args.sample_count))
    rng = random.Random(args.seed)
    sample_paths = [Path(x) for x in manifest_lines]
    chosen = rng.sample(sample_paths, k=min(sample_count, len(sample_paths)))

    print("--- Output sample checks ---")
    ok = 0
    missing = 0
    bad_shape = 0

    for src in chosen:
        dst = _resolve_output_path(src, source_root, output_root)
        if not dst.exists():
            print(f"MISSING: {dst}")
            missing += 1
            continue

        arr = tifffile.imread(str(dst))
        image_2d = _to_2d(np.asarray(arr))
        h, w = image_2d.shape
        is_square = h == w == expected_size
        nz = int(np.count_nonzero(image_2d))

        if is_square:
            print(f"OK: {dst} | shape={h}x{w} | nonzero={nz}")
            ok += 1
        else:
            print(f"BAD_SHAPE: {dst} | shape={h}x{w} | expected={expected_size}x{expected_size} | nonzero={nz}")
            bad_shape += 1

    print("--- Summary ---")
    print(f"Samples checked: {len(chosen)}")
    print(f"OK: {ok}")
    print(f"Missing outputs: {missing}")
    print(f"Bad shape: {bad_shape}")

    if missing > 0 or bad_shape > 0:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
