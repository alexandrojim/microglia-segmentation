#!/usr/bin/env bash
set -euo pipefail

# Post-run checker for ims_cell_extractor array jobs.
# It validates expected outputs for every image listed in per-mouse manifests.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MANIFEST_BASE_DIR="${MANIFEST_BASE_DIR:-$SCRIPT_DIR/manifests}"
MANIFEST_RUN_DIR="${MANIFEST_RUN_DIR:-}"
FILAMENT_OBJECT_INDEX="${FILAMENT_OBJECT_INDEX:-0}"

if [[ -n "$MANIFEST_RUN_DIR" ]]; then
  manifest_dir="$MANIFEST_RUN_DIR"
else
  if [[ ! -d "$MANIFEST_BASE_DIR" ]]; then
    echo "ERROR: MANIFEST_BASE_DIR not found: $MANIFEST_BASE_DIR"
    exit 1
  fi
  latest_dir="$(find "$MANIFEST_BASE_DIR" -mindepth 1 -maxdepth 1 -type d | sort | tail -n 1)"
  if [[ -z "$latest_dir" ]]; then
    echo "ERROR: No manifest run directories found in: $MANIFEST_BASE_DIR"
    exit 1
  fi
  manifest_dir="$latest_dir"
fi

if [[ ! -d "$manifest_dir" ]]; then
  echo "ERROR: Manifest run directory not found: $manifest_dir"
  exit 1
fi

shopt -s nullglob
manifest_files=("$manifest_dir"/*.txt)
if (( ${#manifest_files[@]} == 0 )); then
  echo "ERROR: No manifest .txt files found in: $manifest_dir"
  exit 1
fi

echo "Checking outputs for manifest run: $manifest_dir"
echo "Expected summary stem: filament_object_${FILAMENT_OBJECT_INDEX}"

total_images=0
total_ok=0
total_fail=0

for manifest in "${manifest_files[@]}"; do
  mouse_name="$(basename "$manifest" .txt)"
  mouse_total=0
  mouse_ok=0
  mouse_fail=0

  while IFS= read -r ims_file || [[ -n "$ims_file" ]]; do
    [[ -z "$ims_file" ]] && continue
    ((mouse_total += 1))
    ((total_images += 1))

    ims_dir="$(dirname "$ims_file")"
    ims_stem="$(basename "$ims_file")"
    ims_stem="${ims_stem%.*}"
    out_dir="$ims_dir/$ims_stem/cell_shapes"

    summary_json="$out_dir/filament_object_$(printf '%03d' "$FILAMENT_OBJECT_INDEX")_cell_summary.json"
    summary_csv="$out_dir/filament_object_$(printf '%03d' "$FILAMENT_OBJECT_INDEX")_cell_summary.csv"

    if [[ -s "$summary_json" && -s "$summary_csv" ]]; then
      ((mouse_ok += 1))
      ((total_ok += 1))
    else
      ((mouse_fail += 1))
      ((total_fail += 1))
      echo "MISSING: $ims_file"
      [[ ! -s "$summary_json" ]] && echo "  - missing/empty: $summary_json"
      [[ ! -s "$summary_csv" ]] && echo "  - missing/empty: $summary_csv"
    fi
  done < "$manifest"

  echo "Mouse $mouse_name -> total=$mouse_total ok=$mouse_ok fail=$mouse_fail"
done

echo ""
echo "Global summary -> total=$total_images ok=$total_ok fail=$total_fail"
if (( total_fail > 0 )); then
  exit 2
fi

echo "All expected outputs are present."
