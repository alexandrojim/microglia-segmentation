#!/usr/bin/env bash
#SBATCH --job-name=bbox_crop
#SBATCH --partition=medium
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --output=bbox_crop_%A_%a.out
#SBATCH --error=bbox_crop_%A_%a.err

set -euo pipefail

if [[ -z "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  echo "ERROR: SLURM_ARRAY_TASK_ID not set"
  exit 1
fi
if [[ -z "${MANIFEST_FILE:-}" || -z "${RUN_DIR:-}" || -z "${CHUNK_SIZE:-}" || -z "${SOURCE_ROOT:-}" ]]; then
  echo "ERROR: MANIFEST_FILE, RUN_DIR, CHUNK_SIZE, SOURCE_ROOT must be exported"
  exit 1
fi

PYTHON_BIN="${PYTHON_BIN:-python}"
SCRIPT_DIR="${SCRIPT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"

START=$((SLURM_ARRAY_TASK_ID * CHUNK_SIZE))
END=$((START + CHUNK_SIZE))
OUTPUT_ROOT="${OUTPUT_ROOT:-$RUN_DIR/cropped_global_bbox}"
PAD_TO_TARGET_SIZE="${PAD_TO_TARGET_SIZE:-}"
if [[ -z "$PAD_TO_TARGET_SIZE" ]]; then
  PAD_TO_TARGET_SIZE="${ZERO_PAD_IF_NEEDED:-1}"
fi
EXTRA_PADDING_PX="${EXTRA_PADDING_PX:-0}"

pad_flag="--pad-to-target-size"
if [[ "$PAD_TO_TARGET_SIZE" == "0" || "$PAD_TO_TARGET_SIZE" == "false" || "$PAD_TO_TARGET_SIZE" == "False" ]]; then
  pad_flag="--no-pad-to-target-size"
fi

THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OMP_NUM_THREADS="$THREADS"
export OPENBLAS_NUM_THREADS="$THREADS"
export MKL_NUM_THREADS="$THREADS"
export NUMEXPR_NUM_THREADS="$THREADS"

"$PYTHON_BIN" "$SCRIPT_DIR/crop_to_global_bbox_worker.py" \
  --manifest "$MANIFEST_FILE" \
  --start "$START" \
  --end "$END" \
  --global-bbox-json "$RUN_DIR/global_bbox.json" \
  --source-root "$SOURCE_ROOT" \
  --output-root "$OUTPUT_ROOT" \
  --extra-padding-px "$EXTRA_PADDING_PX" \
  "$pad_flag"
