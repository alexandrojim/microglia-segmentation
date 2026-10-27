#!/usr/bin/env bash
#SBATCH --job-name=validate_pipeline
#SBATCH --partition=compute          # Cluster partition
#SBATCH --nodes=1                    # One node per array task
#SBATCH --ntasks=1                   # One process per array task
#SBATCH --cpus-per-task=4            # Cores available to this task
#SBATCH --output=validate_pipeline_%A_%a.out
#SBATCH --error=validate_pipeline_%A_%a.err

set -euo pipefail

# Array worker: maps SLURM_ARRAY_TASK_ID to a file path inside MANIFEST_FILE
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

# Validation command configuration
PYTHON_BIN="${PYTHON_BIN:-python}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VALIDATION_SCRIPT="${VALIDATION_SCRIPT:-$SCRIPT_DIR/validate_pipeline_batch.py}"

# Default parameters matching extractor defaults
FILAMENT_OBJECT_INDEX="${FILAMENT_OBJECT_INDEX:-0}"
SURFACE_OBJECT_INDEX="${SURFACE_OBJECT_INDEX:-0}"
SOMA_SOURCE="${SOMA_SOURCE:-surfaces}"
BORDER_MARGIN="${BORDER_MARGIN:-2.0}"
MASK_VOXEL_SIZE="${MASK_VOXEL_SIZE:-1.0}"
SOMA_MATCH_RADIUS="${SOMA_MATCH_RADIUS:-8.0}"
CELL_LIMIT="${CELL_LIMIT:-5000}"

# Optional extra args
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

if [[ ! -f "$VALIDATION_SCRIPT" ]]; then
  echo "ERROR: VALIDATION_SCRIPT not found: $VALIDATION_SCRIPT"
  exit 1
fi

# Prevent BLAS/OpenMP oversubscription
THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OMP_NUM_THREADS="$THREADS"
export OPENBLAS_NUM_THREADS="$THREADS"
export MKL_NUM_THREADS="$THREADS"
export NUMEXPR_NUM_THREADS="$THREADS"

echo "[$(date '+%F %T')] Task ${SLURM_ARRAY_TASK_ID}: validating $IMS_FILE"
echo "Manifest: $MANIFEST_FILE"
echo "Threads: $THREADS"

# shellcheck disable=SC2086
"$PYTHON_BIN" "$VALIDATION_SCRIPT" \
  --ims-file "$IMS_FILE" \
  --filament-index "$FILAMENT_OBJECT_INDEX" \
  --surface-index "$SURFACE_OBJECT_INDEX" \
  --soma-source "$SOMA_SOURCE" \
  --border-margin "$BORDER_MARGIN" \
  --mask-voxel-size "$MASK_VOXEL_SIZE" \
  --soma-match-radius "$SOMA_MATCH_RADIUS" \
  --cell-limit "$CELL_LIMIT" \
  $EXTRA_ARGS
