#!/usr/bin/env bash
#SBATCH --job-name=bbox_scan
#SBATCH --partition=medium
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --output=bbox_scan_%A_%a.out
#SBATCH --error=bbox_scan_%A_%a.err

set -euo pipefail

if [[ -z "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  echo "ERROR: SLURM_ARRAY_TASK_ID not set"
  exit 1
fi
if [[ -z "${MANIFEST_FILE:-}" || -z "${RUN_DIR:-}" || -z "${CHUNK_SIZE:-}" ]]; then
  echo "ERROR: MANIFEST_FILE, RUN_DIR, CHUNK_SIZE must be exported"
  exit 1
fi

PYTHON_BIN="${PYTHON_BIN:-python}"
SCRIPT_DIR="${SCRIPT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"

START=$((SLURM_ARRAY_TASK_ID * CHUNK_SIZE))
END=$((START + CHUNK_SIZE))
PARTIALS_DIR="$RUN_DIR/partials"
mkdir -p "$PARTIALS_DIR"
OUT_CSV="$PARTIALS_DIR/bbox_chunk_$(printf '%05d' "$SLURM_ARRAY_TASK_ID").csv"

THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OMP_NUM_THREADS="$THREADS"
export OPENBLAS_NUM_THREADS="$THREADS"
export MKL_NUM_THREADS="$THREADS"
export NUMEXPR_NUM_THREADS="$THREADS"

"$PYTHON_BIN" "$SCRIPT_DIR/cell_bbox_scan_worker.py" \
  --manifest "$MANIFEST_FILE" \
  --start "$START" \
  --end "$END" \
  --output "$OUT_CSV"
