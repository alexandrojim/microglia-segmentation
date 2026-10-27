#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path
import numpy as np
import tifffile


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Crop dark background margins from individual cell MIP images and copy them to a flat folder."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="Input folder. Can be a single validation tiff folder or the root cohort folder (if --recursive is set)."
    )
    parser.add_argument(
        "--padding",
        type=int,
        default=5,
        help="Padding in pixels to add around the cropped bounding box (default: 5)."
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Recursively scan the input directory for 'validation_individual_cells/tiff' subdirectories."
    )
    parser.add_argument(
        "--flat-out-dir",
        type=Path,
        default=None,
        help="Custom path to the flat cohort output directory. Defaults to a sibling folder named '<cohort_name>_cropped_cells'."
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


def crop_and_save(img_path: Path, output_path: Path, padding: int, flat_out_path: Path | None = None) -> bool:
    """Crops the dark border space and saves the image to target path(s)."""
    try:
        img = tifffile.imread(str(img_path))
    except Exception as e:
        print(f"ERROR: Cannot read {img_path.name}: {e}", file=sys.stderr)
        return False

    if img.ndim != 2:
        print(f"Skipping {img_path.name}: image is not 2D (shape={img.shape})", file=sys.stderr)
        return False

    y_indices, x_indices = np.nonzero(img)
    if y_indices.size == 0 or x_indices.size == 0:
        print(f"Skipping {img_path.name}: image is entirely background (empty mask)", file=sys.stderr)
        return False

    ymin, ymax = int(y_indices.min()), int(y_indices.max())
    xmin, xmax = int(x_indices.min()), int(x_indices.max())

    h, w = img.shape
    ymin_crop = max(0, ymin - padding)
    ymax_crop = min(h, ymax + padding + 1)
    xmin_crop = max(0, xmin - padding)
    xmax_crop = min(w, xmax + padding + 1)

    cropped = img[ymin_crop:ymax_crop, xmin_crop:xmax_crop]

    # Save to local directory structure
    save_tiff(cropped, output_path)

    # Save to flat cohort folder
    if flat_out_path:
        save_tiff(cropped, flat_out_path)

    return True


def main() -> None:
    args = build_parser().parse_args()
    input_dir = args.input_dir.expanduser().resolve()

    if not input_dir.exists():
        print(f"ERROR: Input directory does not exist: {input_dir}", file=sys.stderr)
        sys.exit(1)

    # Resolve flat cohort output folder path
    if args.flat_out_dir:
        flat_dir = args.flat_out_dir.expanduser().resolve()
    else:
        flat_dir = input_dir.parent / f"{input_dir.name}_cropped_cells"

    flat_dir.mkdir(parents=True, exist_ok=True)
    print(f"Flat output cohort directory: {flat_dir}")

    # Determine directories to process
    dirs_to_process: list[tuple[Path, str]] = []  # List of (tiff_dir_path, sample_name/stem)

    if args.recursive:
        print(f"Scanning cohort folder recursively: {input_dir}")
        # Look for validation_individual_cells/tiff
        for path in input_dir.rglob("validation_individual_cells/tiff"):
            if path.is_dir():
                # The sample folder is the parent of validation_individual_cells, which is the grandparent of 'tiff'
                sample_name = path.parent.parent.name
                dirs_to_process.append((path, sample_name))
        
        # Fallback to look for backslash paths if rglob is exact-case on Linux vs Windows
        if not dirs_to_process:
            for path in input_dir.rglob("tiff"):
                if path.is_dir() and path.parent.name == "validation_individual_cells":
                    sample_name = path.parent.parent.name
                    dirs_to_process.append((path, sample_name))
    else:
        # Single directory mode
        sample_name = "sample"
        # Try to infer sample name from paths
        if "validation_individual_cells" in input_dir.parts:
            idx = input_dir.parts.index("validation_individual_cells")
            if idx > 0:
                sample_name = input_dir.parts[idx - 1]
        elif input_dir.name == "tiff" and input_dir.parent.name == "validation_individual_cells":
            sample_name = input_dir.parent.parent.name
        else:
            sample_name = input_dir.name
        dirs_to_process.append((input_dir, sample_name))

    if not dirs_to_process:
        print("No validation individual cell 'tiff/' directories found to process.", file=sys.stderr)
        sys.exit(0)

    print(f"Found {len(dirs_to_process)} folder(s) to process.")

    total_files = 0
    total_cropped = 0

    for tiff_dir, sample_name in dirs_to_process:
        print(f"\nProcessing folder: {tiff_dir} (Sample: {sample_name})")
        
        # Local cropped destination
        cropped_dir = tiff_dir.parent / "tiff_cropped"
        cropped_dir.mkdir(parents=True, exist_ok=True)

        tiff_files = sorted(list(tiff_dir.glob("*.tiff")) + list(tiff_dir.glob("*.tif")))
        if not tiff_files:
            print("  No TIFF files found in this folder.")
            continue

        print(f"  Found {len(tiff_files)} TIFF files.")
        for path in tiff_files:
            total_files += 1
            # Flat file name format: <sample_name>_<original_filename>
            # (which contains the cell_xxx_row_yyy details)
            flat_filename = f"{sample_name}_{path.name}"
            flat_out_path = flat_dir / flat_filename
            
            local_out_path = cropped_dir / path.name

            success = crop_and_save(
                img_path=path,
                output_path=local_out_path,
                padding=args.padding,
                flat_out_path=flat_out_path
            )
            if success:
                total_cropped += 1

    print("\n" + "=" * 80)
    print(f"PROCESSING COMPLETED:")
    print(f"  - Total folders processed: {len(dirs_to_process)}")
    print(f"  - Total images found: {total_files}")
    print(f"  - Total images successfully cropped: {total_cropped}")
    print(f"  - Flat output files located in: {flat_dir}")
    print("=" * 80)


if __name__ == "__main__":
    main()
