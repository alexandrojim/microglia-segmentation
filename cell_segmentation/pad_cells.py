#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path
import numpy as np
import tifffile


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Symmetrically pad cropped cell MIP images to the cohort's maximum size + extra margin."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="Path to the directory containing cropped cell TIFF images."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Path to the output directory. Defaults to a sibling folder named '<input_dir_name>_padded'."
    )
    parser.add_argument(
        "--margin",
        type=int,
        default=5,
        help="Extra margin (padding) in pixels to add to the largest height and width (default: 5)."
    )
    return parser


def save_tiff(img: np.ndarray, output_path: Path) -> None:
    """Version-agnostic TIFF writer with compression fallback."""
    try:
        tifffile.imwrite(
            str(output_path),
            img,
            compression="zlib",
            compressionargs={"level": 9},
        )
    except TypeError:
        try:
            # Fallback for older versions using 'compress'
            tifffile.imwrite(
                str(output_path),
                img,
                compress=9,
            )
        except TypeError:
            # Fallback for very old versions (uncompressed)
            tifffile.imwrite(
                str(output_path),
                img,
            )


def main() -> None:
    args = build_parser().parse_args()
    input_dir = args.input_dir.expanduser().resolve()

    if not input_dir.exists():
        print(f"ERROR: Input directory does not exist: {input_dir}", file=sys.stderr)
        sys.exit(1)

    # Output directory setup
    if args.output_dir:
        output_dir = args.output_dir.expanduser().resolve()
    else:
        output_dir = input_dir.parent / f"{input_dir.name}_padded"

    # Find all TIFF files in the input directory
    tiff_files = sorted(list(input_dir.glob("*.tiff")) + list(input_dir.glob("*.tif")))

    if not tiff_files:
        print(f"No TIFF images found in directory: {input_dir}", file=sys.stderr)
        sys.exit(0)

    print(f"Scanning {len(tiff_files)} images to determine dimensions...")

    image_records: list[tuple[Path, int, int]] = []
    max_h = 0
    max_w = 0

    # Step 1: Read all images to find shapes and maximum dimensions
    for path in tiff_files:
        try:
            img = tifffile.imread(str(path))
            if img.ndim != 2:
                print(f"Skipping {path.name}: not a 2D image (shape={img.shape})", file=sys.stderr)
                continue
            h, w = img.shape
            image_records.append((path, h, w))
            if h > max_h:
                max_h = h
            if w > max_w:
                max_w = w
        except Exception as e:
            print(f"ERROR: Failed to read {path.name}: {e}", file=sys.stderr)

    if not image_records:
        print("No valid 2D TIFF images found.", file=sys.stderr)
        sys.exit(0)

    # Step 2: Calculate target uniform size
    target_h = max_h + args.margin
    target_w = max_w + args.margin

    print(f"\nDimensions Summary:")
    print(f"  - Max Height: {max_h} pixels")
    print(f"  - Max Width: {max_w} pixels")
    print(f"  - Target Height (Max + {args.margin} margin): {target_h} pixels")
    print(f"  - Target Width (Max + {args.margin} margin): {target_w} pixels")

    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"\nOutput directory: {output_dir}")

    total_padded = 0

    # Step 3: Pad and save each image
    for path, h, w in image_records:
        try:
            img = tifffile.imread(str(path))
            
            # Calculate symmetric padding sizes
            pad_h = target_h - h
            pad_w = target_w - w
            
            pad_top = pad_h // 2
            pad_bottom = pad_h - pad_top
            
            pad_left = pad_w // 2
            pad_right = pad_w - pad_left

            # Apply zero-padding
            padded_img = np.pad(
                img,
                ((pad_top, pad_bottom), (pad_left, pad_right)),
                mode="constant",
                constant_values=0
            )

            # Save the padded image
            out_path = output_dir / path.name
            save_tiff(padded_img, out_path)
            total_padded += 1

        except Exception as e:
            print(f"ERROR: Failed to pad/save {path.name}: {e}", file=sys.stderr)

    print("\n" + "=" * 80)
    print(f"PADDING COMPLETED:")
    print(f"  - Total images processed: {len(image_records)}")
    print(f"  - Padded images saved in: {output_dir}")
    print("=" * 80)


if __name__ == "__main__":
    main()
