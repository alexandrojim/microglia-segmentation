#!/usr/bin/env bash
set -euo pipefail

# Launcher: discovers M449-2 mouse folders, builds manifests, submits array jobs for validation.

ROOT_DIR="${ROOT_DIR:-/network/iss/pf-quant/pf-quant_teams/haik-potier/Delatour/Full_cohort_ims}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKER_SCRIPT="${WORKER_SCRIPT:-$SCRIPT_DIR/validate_pipeline_batch.slurm}"
MANIFESTS_DIR="${MANIFESTS_DIR:-$SCRIPT_DIR/manifests_validation}"
LOGS_DIR="${LOGS_DIR:-$SCRIPT_DIR/logs_validation}"

# Optional global concurrency cap per mouse array. Empty = no cap.
ARRAY_MAX_CONCURRENT="${ARRAY_MAX_CONCURRENT:-}"

# 1 = print sbatch commands only, 0 = submit.
DRY_RUN="${DRY_RUN:-0}"

# Shared processing parameters passed to validate_pipeline_batch.slurm
PYTHON_BIN="${PYTHON_BIN:-python}"
VALIDATION_SCRIPT="${VALIDATION_SCRIPT:-$SCRIPT_DIR/validate_pipeline_batch.py}"
FILAMENT_OBJECT_INDEX="${FILAMENT_OBJECT_INDEX:-0}"
SURFACE_OBJECT_INDEX="${SURFACE_OBJECT_INDEX:-0}"
SOMA_SOURCE="${SOMA_SOURCE:-surfaces}"
BORDER_MARGIN="${BORDER_MARGIN:-2.0}"
MASK_VOXEL_SIZE="${MASK_VOXEL_SIZE:-0.432}"
SOMA_MATCH_RADIUS="${SOMA_MATCH_RADIUS:-8.0}"
CELL_LIMIT="${CELL_LIMIT:-5000}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

if [[ ! -d "$ROOT_DIR" ]]; then
  echo "ERROR: ROOT_DIR not found: $ROOT_DIR"
  exit 1
fi

if [[ ! -f "$WORKER_SCRIPT" ]]; then
  echo "ERROR: WORKER_SCRIPT not found: $WORKER_SCRIPT"
  exit 1
fi

if [[ ! -f "$VALIDATION_SCRIPT" ]]; then
  echo "ERROR: VALIDATION_SCRIPT not found: $VALIDATION_SCRIPT"
  exit 1
fi

run_id="$(date +%Y%m%d_%H%M%S)"
manifest_root="$MANIFESTS_DIR/$run_id"
log_root="$LOGS_DIR/$run_id"
mkdir -p "$manifest_root"
mkdir -p "$log_root"
run_config="$manifest_root/run_config.env"

cat > "$run_config" <<EOF
RUN_ID="$run_id"
ROOT_DIR="$ROOT_DIR"
WORKER_SCRIPT="$WORKER_SCRIPT"
MANIFEST_ROOT="$manifest_root"
LOG_ROOT="$log_root"
ARRAY_MAX_CONCURRENT="$ARRAY_MAX_CONCURRENT"
PYTHON_BIN="$PYTHON_BIN"
VALIDATION_SCRIPT="$VALIDATION_SCRIPT"
FILAMENT_OBJECT_INDEX="$FILAMENT_OBJECT_INDEX"
SURFACE_OBJECT_INDEX="$SURFACE_OBJECT_INDEX"
SOMA_SOURCE="$SOMA_SOURCE"
BORDER_MARGIN="$BORDER_MARGIN"
MASK_VOXEL_SIZE="$MASK_VOXEL_SIZE"
SOMA_MATCH_RADIUS="$SOMA_MATCH_RADIUS"
CELL_LIMIT="$CELL_LIMIT"
EXTRA_ARGS="$EXTRA_ARGS"
EOF

echo "Root dir: $ROOT_DIR"
echo "Worker script: $WORKER_SCRIPT"
echo "Manifest root: $manifest_root"
echo "Log root: $log_root"
echo "Run config: $run_config"

shopt -s nullglob
# Only select folders starting with M449-2
mouse_dirs=("$ROOT_DIR"/M449-2*/)
if (( ${#mouse_dirs[@]} == 0 )); then
  echo "No mouse folders starting with 'M449-2' found under: $ROOT_DIR"
  exit 0
fi

echo "Found ${#mouse_dirs[@]} M449-2 mouse folders"

submitted=0
for mouse_dir in "${mouse_dirs[@]}"; do
  mouse_name="$(basename "$mouse_dir")"
  safe_mouse_name="$(echo "$mouse_name" | tr ' /' '__')"

  mapfile -t ims_files < <(find "$mouse_dir" -maxdepth 1 -type f -iname "*.ims" | sort)
  image_count=${#ims_files[@]}

  if (( image_count == 0 )); then
    echo "Skipping $mouse_name: no .ims files"
    continue
  fi

  manifest_file="$manifest_root/${safe_mouse_name}.txt"
  printf '%s\n' "${ims_files[@]}" > "$manifest_file"

  # One array task per image
  array_spec="0-$((image_count - 1))"
  if [[ -n "$ARRAY_MAX_CONCURRENT" ]]; then
    array_spec="${array_spec}%${ARRAY_MAX_CONCURRENT}"
  fi

  export_vars="ALL,MANIFEST_FILE=$manifest_file,PYTHON_BIN=$PYTHON_BIN,VALIDATION_SCRIPT=$VALIDATION_SCRIPT,FILAMENT_OBJECT_INDEX=$FILAMENT_OBJECT_INDEX,SURFACE_OBJECT_INDEX=$SURFACE_OBJECT_INDEX,SOMA_SOURCE=$SOMA_SOURCE,BORDER_MARGIN=$BORDER_MARGIN,MASK_VOXEL_SIZE=$MASK_VOXEL_SIZE,SOMA_MATCH_RADIUS=$SOMA_MATCH_RADIUS,CELL_LIMIT=$CELL_LIMIT,EXTRA_ARGS=$EXTRA_ARGS"

  cmd=(
    sbatch
    --array "$array_spec"
    --output "$log_root/validate_cell_${safe_mouse_name}_%A_%a.out"
    --error "$log_root/validate_cell_${safe_mouse_name}_%A_%a.err"
    --export="$export_vars"
    --job-name "val_cell_${safe_mouse_name}"
    "$WORKER_SCRIPT"
  )

  echo "Mouse: $mouse_name | Images: $image_count | Array: $array_spec"
  if [[ "$DRY_RUN" == "1" ]]; then
    printf 'DRY_RUN: '
    printf '%q ' "${cmd[@]}"
    printf '\n'
  else
    "${cmd[@]}"
    ((submitted += 1))
  fi
done

if [[ "$DRY_RUN" == "1" ]]; then
  echo "Dry run complete. No jobs submitted."
else
  echo "Submission complete. Arrays submitted: $submitted"
fi
