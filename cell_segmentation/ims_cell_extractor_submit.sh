#!/usr/bin/env bash
set -euo pipefail

# Launcher: discovers mouse folders, builds one manifest per mouse, submits one array per mouse.

ROOT_DIR="${ROOT_DIR:-/network/iss/pf-quant/pf-quant_teams/haik-potier/Delatour/Full_cohort_ims}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKER_SCRIPT="${WORKER_SCRIPT:-$SCRIPT_DIR/ims_cell_extractor.slurm}"
MANIFESTS_DIR="${MANIFESTS_DIR:-$SCRIPT_DIR/manifests}"
LOGS_DIR="${LOGS_DIR:-$SCRIPT_DIR/logs}"

# Optional global concurrency cap per mouse array (e.g. 20). Empty = no cap.
ARRAY_MAX_CONCURRENT="${ARRAY_MAX_CONCURRENT:-}"

# 1 = print sbatch commands only, 0 = submit.
DRY_RUN="${DRY_RUN:-0}"

# Shared processing parameters passed to each array task.
PYTHON_BIN="${PYTHON_BIN:-python}"
EXTRACTOR_SCRIPT="${EXTRACTOR_SCRIPT:-$SCRIPT_DIR/ims_cell_extractor.py}"
FILAMENT_OBJECT_INDEX="${FILAMENT_OBJECT_INDEX:-0}"
SURFACE_OBJECT_INDEX="${SURFACE_OBJECT_INDEX:-0}"
SOMA_SOURCE="${SOMA_SOURCE:-surfaces}"
DEBUG_RANDOM_COUNT="${DEBUG_RANDOM_COUNT:-10}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

if [[ ! -d "$ROOT_DIR" ]]; then
  echo "ERROR: ROOT_DIR not found: $ROOT_DIR"
  exit 1
fi

if [[ ! -f "$WORKER_SCRIPT" ]]; then
  echo "ERROR: WORKER_SCRIPT not found: $WORKER_SCRIPT"
  exit 1
fi

if [[ ! -f "$EXTRACTOR_SCRIPT" ]]; then
  echo "ERROR: EXTRACTOR_SCRIPT not found: $EXTRACTOR_SCRIPT"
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
EXTRACTOR_SCRIPT="$EXTRACTOR_SCRIPT"
FILAMENT_OBJECT_INDEX="$FILAMENT_OBJECT_INDEX"
SURFACE_OBJECT_INDEX="$SURFACE_OBJECT_INDEX"
SOMA_SOURCE="$SOMA_SOURCE"
DEBUG_RANDOM_COUNT="$DEBUG_RANDOM_COUNT"
EXTRA_ARGS="$EXTRA_ARGS"
EFFECTIVE_EXTRACTOR_FLAGS="--export-binary-cell-shapes --filament-object-index $FILAMENT_OBJECT_INDEX --surface-object-index $SURFACE_OBJECT_INDEX --soma-source $SOMA_SOURCE --save-mip-mask --debug-plot-random-filaments --debug-random-count $DEBUG_RANDOM_COUNT --debug-plot-eliminated-filaments $EXTRA_ARGS"
EOF

echo "Root dir: $ROOT_DIR"
echo "Worker script: $WORKER_SCRIPT"
echo "Manifest root: $manifest_root"
echo "Log root: $log_root"
echo "Run config: $run_config"

shopt -s nullglob
mouse_dirs=("$ROOT_DIR"/*/)
if (( ${#mouse_dirs[@]} == 0 )); then
  echo "No mouse folders found under: $ROOT_DIR"
  exit 0
fi

echo "Found ${#mouse_dirs[@]} mouse folders"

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

  # Use one array task per image.
  array_spec="0-$((image_count - 1))"
  if [[ -n "$ARRAY_MAX_CONCURRENT" ]]; then
    array_spec="${array_spec}%${ARRAY_MAX_CONCURRENT}"
  fi

  export_vars="ALL,MANIFEST_FILE=$manifest_file,PYTHON_BIN=$PYTHON_BIN,EXTRACTOR_SCRIPT=$EXTRACTOR_SCRIPT,FILAMENT_OBJECT_INDEX=$FILAMENT_OBJECT_INDEX,SURFACE_OBJECT_INDEX=$SURFACE_OBJECT_INDEX,SOMA_SOURCE=$SOMA_SOURCE,DEBUG_RANDOM_COUNT=$DEBUG_RANDOM_COUNT,EXTRA_ARGS=$EXTRA_ARGS"

  cmd=(
    sbatch
    --array "$array_spec"
    --output "$log_root/ims_cell_${safe_mouse_name}_%A_%a.out"
    --error "$log_root/ims_cell_${safe_mouse_name}_%A_%a.err"
    --export="$export_vars"
    --job-name "ims_cell_${safe_mouse_name}"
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
