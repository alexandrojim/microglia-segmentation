#!/usr/bin/env bash
#SBATCH --job-name=ims_cell_extractor
#SBATCH --partition=medium           # Your cluster partition
#SBATCH --nodes=1                    # One node per array task
#SBATCH --ntasks=1                   # One process per array task (one image)
#SBATCH --cpus-per-task=4            # 4 cores available to this image task
#SBATCH --output=ims_cell_extractor_%A_%a.out
#SBATCH --error=ims_cell_extractor_%A_%a.err

set -euo pipefail

# Array worker logic: one task id -> one line in MANIFEST_FILE -> one .ims image.
# MANIFEST_FILE is injected by the launcher script during sbatch submission.

if [[ -z "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  echo "ERROR: SLURM_ARRAY_TASK_ID is not set. Submit with sbatch --array=..."
  exit 1
fi

if [[ -z "${MANIFEST_FILE:-}" ]]; then
  echo "ERROR: MANIFEST_FILE env var is not set."
  echo "The launcher must pass --export=ALL,MANIFEST_FILE=<path>."
  exit 1
fi

if [[ ! -f "$MANIFEST_FILE" ]]; then
  echo "ERROR: MANIFEST_FILE not found: $MANIFEST_FILE"
  exit 1
fi

# Extractor command configuration.
PYTHON_BIN="${PYTHON_BIN:-python}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXTRACTOR_SCRIPT="${EXTRACTOR_SCRIPT:-$SCRIPT_DIR/ims_cell_extractor.py}"

# Default values matching your one-image command.
FILAMENT_OBJECT_INDEX="${FILAMENT_OBJECT_INDEX:-0}"
SURFACE_OBJECT_INDEX="${SURFACE_OBJECT_INDEX:-0}"
SOMA_SOURCE="${SOMA_SOURCE:-surfaces}"
DEBUG_RANDOM_COUNT="${DEBUG_RANDOM_COUNT:-10}"

# Optional extra args appended as shell words.
EXTRA_ARGS="${EXTRA_ARGS:-}"

TASK_INDEX=$((SLURM_ARRAY_TASK_ID + 1))
IMS_FILE="$(sed -n "${TASK_INDEX}p" "$MANIFEST_FILE")"

if [[ -z "$IMS_FILE" ]]; then
  echo "ERROR: No image at manifest line ${TASK_INDEX} in $MANIFEST_FILE"
  exit 1
fi

if [[ ! -f "$IMS_FILE" ]]; then
  echo "ERROR: Image file not found: $IMS_FILE"
  exit 1
fi

if [[ ! -f "$EXTRACTOR_SCRIPT" ]]; then
  echo "ERROR: EXTRACTOR_SCRIPT not found: $EXTRACTOR_SCRIPT"
  echo "Set EXTRACTOR_SCRIPT to your ims_cell_extractor.py path before submitting."
  exit 1
fi

# Prevent BLAS/OpenMP oversubscription inside one task.
THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OMP_NUM_THREADS="$THREADS"
export OPENBLAS_NUM_THREADS="$THREADS"
export MKL_NUM_THREADS="$THREADS"
export NUMEXPR_NUM_THREADS="$THREADS"

echo "[$(date '+%F %T')] Task ${SLURM_ARRAY_TASK_ID}: processing $IMS_FILE"
echo "Manifest: $MANIFEST_FILE"
echo "Threads: $THREADS"

# shellcheck disable=SC2086
"$PYTHON_BIN" "$EXTRACTOR_SCRIPT" \
  --ims-file "$IMS_FILE" \
  --export-binary-cell-shapes \
  --filament-object-index "$FILAMENT_OBJECT_INDEX" \
  --surface-object-index "$SURFACE_OBJECT_INDEX" \
  --soma-source "$SOMA_SOURCE" \
  --save-mip-mask \
  --debug-plot-random-filaments \
  --debug-random-count "$DEBUG_RANDOM_COUNT" \
  --debug-plot-eliminated-filaments \
  $EXTRA_ARGS
