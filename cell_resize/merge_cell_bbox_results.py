from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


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
    parser = argparse.ArgumentParser(description="Merge per-chunk bbox CSV files and compute global bbox size.")
    parser.add_argument("--partials-dir", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    partials_dir = args.partials_dir.expanduser().resolve()
    if not partials_dir.exists() or not partials_dir.is_dir():
        raise FileNotFoundError(f"Partials directory not found: {partials_dir}")

    partial_files = sorted(partials_dir.glob("bbox_chunk_*.csv"))
    if not partial_files:
        raise FileNotFoundError(f"No partial CSV files found in: {partials_dir}")

    rows: list[dict[str, Any]] = []
    for path in partial_files:
        with path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rows.append(row)

    if not rows:
        raise ValueError("No rows found in partial results")

    rows.sort(key=lambda r: int(r["index"]))

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    non_empty = [r for r in rows if int(r["non_empty"]) == 1]
    global_max_width = max((int(r["bbox_width"]) for r in non_empty), default=0)
    global_max_height = max((int(r["bbox_height"]) for r in non_empty), default=0)
    global_square_size = max(global_max_width, global_max_height)
    largest = max(non_empty, key=lambda r: int(r["bbox_area"]), default=None)

    payload = {
        "total_images": len(rows),
        "non_empty_images": len(non_empty),
        "global_max_width": int(global_max_width),
        "global_max_height": int(global_max_height),
        "global_square_size": int(global_square_size),
        "global_max_area": int(global_square_size * global_square_size),
        "largest_cell": None,
    }

    if largest is not None:
        payload["largest_cell"] = {
            "index": int(largest["index"]),
            "path": largest["path"],
            "bbox_height": int(largest["bbox_height"]),
            "bbox_width": int(largest["bbox_width"]),
            "bbox_area": int(largest["bbox_area"]),
            "component_area": int(largest.get("component_area", 0)),
            "bbox_min_row": int(largest["bbox_min_row"]),
            "bbox_max_row": int(largest["bbox_max_row"]),
            "bbox_min_col": int(largest["bbox_min_col"]),
            "bbox_max_col": int(largest["bbox_max_col"]),
        }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    with args.output_json.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"Partials merged: {len(partial_files)}")
    print(f"Rows merged: {len(rows)}")
    print(f"Output CSV: {args.output_csv}")
    print(f"Output JSON: {args.output_json}")


if __name__ == "__main__":
    main()
