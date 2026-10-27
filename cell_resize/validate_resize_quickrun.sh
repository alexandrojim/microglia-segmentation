#!/usr/bin/env bash
set -euo pipefail

# Quick local validation (no Slurm): sample images, run scan->merge->crop, then validate outputs.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUNS_DIR="${RUNS_DIR:-$SCRIPT_DIR/cell_bbox_runs}"
ROOT_DIR="${ROOT_DIR:-/network/iss/pf-quant/pf-quant_teams/haik-potier/Delatour/Full_cohort_ims}"
SOURCE_MANIFEST="${SOURCE_MANIFEST:-}"

PYTHON_BIN="${PYTHON_BIN:-python}"
SAMPLE_COUNT="${SAMPLE_COUNT:-10}"
VALIDATOR_SAMPLE_COUNT="${VALIDATOR_SAMPLE_COUNT:-5}"
SEED="${SEED:-42}"
EXTRA_PADDING_PX="${EXTRA_PADDING_PX:-0}"
PAD_TO_TARGET_SIZE="${PAD_TO_TARGET_SIZE:-1}"
CHECK_IMAGE="${CHECK_IMAGE:-}"

if [[ ! -d "$ROOT_DIR" ]]; then
  echo "ERROR: ROOT_DIR not found: $ROOT_DIR"
  exit 1
fi

if ! [[ "$SAMPLE_COUNT" =~ ^[0-9]+$ ]] || (( SAMPLE_COUNT <= 0 )); then
  echo "ERROR: SAMPLE_COUNT must be a positive integer"
  exit 1
fi

if ! [[ "$VALIDATOR_SAMPLE_COUNT" =~ ^[0-9]+$ ]] || (( VALIDATOR_SAMPLE_COUNT <= 0 )); then
  echo "ERROR: VALIDATOR_SAMPLE_COUNT must be a positive integer"
  exit 1
fi

if ! [[ "$SEED" =~ ^[0-9]+$ ]]; then
  echo "ERROR: SEED must be a non-negative integer"
  exit 1
fi

if ! [[ "$EXTRA_PADDING_PX" =~ ^[0-9]+$ ]]; then
  echo "ERROR: EXTRA_PADDING_PX must be a non-negative integer"
  exit 1
fi

run_id="quick_validate_$(date +%Y%m%d_%H%M%S)"
run_dir="$RUNS_DIR/$run_id"
mkdir -p "$run_dir"

manifest_full="$run_dir/full_manifest.txt"
manifest_file="$run_dir/cell_tiff_manifest.txt"
partials_dir="$run_dir/partials"
mkdir -p "$partials_dir"

if [[ -n "$SOURCE_MANIFEST" ]]; then
  if [[ ! -f "$SOURCE_MANIFEST" ]]; then
    echo "ERROR: SOURCE_MANIFEST not found: $SOURCE_MANIFEST"
    exit 1
  fi
  cp "$SOURCE_MANIFEST" "$manifest_full"
else
  "$PYTHON_BIN" "$SCRIPT_DIR/build_cell_tiff_manifest.py" \
    --root-dir "$ROOT_DIR" \
    --output "$manifest_full"
fi

"$PYTHON_BIN" - "$manifest_full" "$manifest_file" "$SAMPLE_COUNT" "$SEED" <<'PY'
from pathlib import Path
import random
import sys

src = Path(sys.argv[1])
dst = Path(sys.argv[2])
sample_count = int(sys.argv[3])
seed = int(sys.argv[4])

lines = [line.strip() for line in src.read_text(encoding="utf-8").splitlines() if line.strip()]
if not lines:
    raise SystemExit("ERROR: No image paths available to sample")

rng = random.Random(seed)
k = min(sample_count, len(lines))
selected = rng.sample(lines, k=k)
dst.write_text("\n".join(selected) + "\n", encoding="utf-8")
print(f"Sampled {k} / {len(lines)} image paths")
PY

n_images=$(wc -l < "$manifest_file")
if (( n_images == 0 )); then
  echo "ERROR: Sampled manifest is empty: $manifest_file"
  exit 1
fi

if (( VALIDATOR_SAMPLE_COUNT > n_images )); then
  VALIDATOR_SAMPLE_COUNT="$n_images"
fi

OUTPUT_ROOT="${OUTPUT_ROOT:-$run_dir/quick_outputs}"
run_config="$run_dir/run_config.env"

cat > "$run_config" <<EOF
RUN_ID="$run_id"
ROOT_DIR="$ROOT_DIR"
RUN_DIR="$run_dir"
MANIFEST_FILE="$manifest_file"
OUTPUT_ROOT="$OUTPUT_ROOT"
PYTHON_BIN="$PYTHON_BIN"
SAMPLE_COUNT="$SAMPLE_COUNT"
SEED="$SEED"
PAD_TO_TARGET_SIZE="$PAD_TO_TARGET_SIZE"
EXTRA_PADDING_PX="$EXTRA_PADDING_PX"
EOF

echo "Run dir: $run_dir"
echo "Manifest: $manifest_file"
echo "Sampled images: $n_images"
echo "Output root: $OUTPUT_ROOT"

"$PYTHON_BIN" "$SCRIPT_DIR/cell_bbox_scan_worker.py" \
  --manifest "$manifest_file" \
  --start 0 \
  --end "$n_images" \
  --output "$partials_dir/bbox_chunk_00000.csv"

"$PYTHON_BIN" "$SCRIPT_DIR/merge_cell_bbox_results.py" \
  --partials-dir "$partials_dir" \
  --output-csv "$run_dir/all_bboxes.csv" \
  --output-json "$run_dir/global_bbox.json"

crop_cmd=(
  "$PYTHON_BIN" "$SCRIPT_DIR/crop_to_global_bbox_worker.py"
  --manifest "$manifest_file"
  --start 0
  --end "$n_images"
  --global-bbox-json "$run_dir/global_bbox.json"
  --source-root "$ROOT_DIR"
  --output-root "$OUTPUT_ROOT"
  --extra-padding-px "$EXTRA_PADDING_PX"
)

if [[ "$PAD_TO_TARGET_SIZE" == "1" ]]; then
  crop_cmd+=(--pad-to-target-size)
elif [[ "$PAD_TO_TARGET_SIZE" == "0" ]]; then
  crop_cmd+=(--no-pad-to-target-size)
else
  echo "ERROR: PAD_TO_TARGET_SIZE must be 0 or 1"
  exit 1
fi

"${crop_cmd[@]}"

validate_cmd=(
  "$PYTHON_BIN" "$SCRIPT_DIR/validate_resize_samples.py"
  --run-dir "$run_dir"
  --sample-count "$VALIDATOR_SAMPLE_COUNT"
)

if [[ -n "$CHECK_IMAGE" ]]; then
  validate_cmd+=(--check-image "$CHECK_IMAGE")
fi

"${validate_cmd[@]}"

echo "Quick validation completed successfully"
