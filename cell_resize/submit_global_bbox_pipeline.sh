#!/usr/bin/env bash
set -euo pipefail

# End-to-end launcher for global bbox normalization across all mice/images/cells.
# Steps: manifest -> bbox scan array -> merge -> crop array.

ROOT_DIR="${ROOT_DIR:-/network/iss/pf-quant/pf-quant_teams/haik-potier/Delatour/Full_cohort_ims}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUNS_DIR="${RUNS_DIR:-$SCRIPT_DIR/cell_bbox_runs}"
LOG_DIR="${LOG_DIR:-$SCRIPT_DIR/log}"

PYTHON_BIN="${PYTHON_BIN:-python}"
CHUNK_SIZE="${CHUNK_SIZE:-500}"
ARRAY_MAX_CONCURRENT="${ARRAY_MAX_CONCURRENT:-}"
DRY_RUN="${DRY_RUN:-0}"
PAD_TO_TARGET_SIZE="${PAD_TO_TARGET_SIZE:-1}"
EXTRA_PADDING_PX="${EXTRA_PADDING_PX:-0}"

SCAN_WORKER="${SCAN_WORKER:-$SCRIPT_DIR/bbox_scan_worker.slurm}"
MERGE_WORKER="${MERGE_WORKER:-$SCRIPT_DIR/merge_bbox_results.slurm}"
CROP_WORKER="${CROP_WORKER:-$SCRIPT_DIR/crop_global_bbox_worker.slurm}"

if [[ ! -d "$ROOT_DIR" ]]; then
  echo "ERROR: ROOT_DIR not found: $ROOT_DIR"
  exit 1
fi
if [[ ! -f "$SCAN_WORKER" ]]; then
  echo "ERROR: SCAN_WORKER not found: $SCAN_WORKER"
  exit 1
fi
if [[ ! -f "$MERGE_WORKER" ]]; then
  echo "ERROR: MERGE_WORKER not found: $MERGE_WORKER"
  exit 1
fi
if [[ ! -f "$CROP_WORKER" ]]; then
  echo "ERROR: CROP_WORKER not found: $CROP_WORKER"
  exit 1
fi

if [[ -z "${OUTPUT_ROOT:-}" ]]; then
  root_parent="$(dirname "$ROOT_DIR")"
  root_name="$(basename "$ROOT_DIR")"
  if [[ "$root_name" == *"_ims" ]]; then
    resized_name="${root_name%_ims}_resized"
  else
    resized_name="${root_name}_resized"
  fi
  OUTPUT_ROOT="$root_parent/$resized_name"
fi

run_id="$(date +%Y%m%d_%H%M%S)"
run_dir="$RUNS_DIR/$run_id"
mkdir -p "$run_dir"
manifest_file="$run_dir/cell_tiff_manifest.txt"
slurm_logs_dir="$LOG_DIR/$run_id"
mkdir -p "$slurm_logs_dir"
run_config="$run_dir/run_config.env"

cat > "$run_config" <<EOF
RUN_ID="$run_id"
ROOT_DIR="$ROOT_DIR"
RUN_DIR="$run_dir"
MANIFEST_FILE="$manifest_file"
LOG_DIR="$LOG_DIR"
SLURM_LOGS_DIR="$slurm_logs_dir"
PYTHON_BIN="$PYTHON_BIN"
CHUNK_SIZE="$CHUNK_SIZE"
ARRAY_MAX_CONCURRENT="$ARRAY_MAX_CONCURRENT"
PAD_TO_TARGET_SIZE="$PAD_TO_TARGET_SIZE"
EXTRA_PADDING_PX="$EXTRA_PADDING_PX"
OUTPUT_ROOT="$OUTPUT_ROOT"
SCAN_WORKER="$SCAN_WORKER"
MERGE_WORKER="$MERGE_WORKER"
CROP_WORKER="$CROP_WORKER"
EOF

"$PYTHON_BIN" "$SCRIPT_DIR/build_cell_tiff_manifest.py" \
  --root-dir "$ROOT_DIR" \
  --output "$manifest_file"

n_images=$(wc -l < "$manifest_file")
if (( n_images == 0 )); then
  echo "No cell TIFF files found. Exiting."
  exit 0
fi

if (( CHUNK_SIZE <= 0 )); then
  echo "ERROR: CHUNK_SIZE must be > 0"
  exit 1
fi

n_tasks=$(((n_images + CHUNK_SIZE - 1) / CHUNK_SIZE))
array_spec="0-$((n_tasks - 1))"
if [[ -n "$ARRAY_MAX_CONCURRENT" ]]; then
  array_spec="${array_spec}%${ARRAY_MAX_CONCURRENT}"
fi

echo "Run dir: $run_dir"
echo "Slurm logs: $slurm_logs_dir"
echo "Run config: $run_config"
echo "Images: $n_images"
echo "Chunk size: $CHUNK_SIZE"
echo "Pad to target size: $PAD_TO_TARGET_SIZE"
echo "Extra padding px: $EXTRA_PADDING_PX"
echo "Output root: $OUTPUT_ROOT"
echo "Array tasks: $n_tasks"
echo "Array spec: $array_spec"

scan_cmd=(
  sbatch
  --array "$array_spec"
  --output "$slurm_logs_dir/bbox_scan_%A_%a.out"
  --error "$slurm_logs_dir/bbox_scan_%A_%a.err"
  --export "ALL,MANIFEST_FILE=$manifest_file,RUN_DIR=$run_dir,CHUNK_SIZE=$CHUNK_SIZE,PYTHON_BIN=$PYTHON_BIN,SCRIPT_DIR=$SCRIPT_DIR"
  "$SCAN_WORKER"
)

merge_cmd_base=(
  sbatch
  --output "$slurm_logs_dir/bbox_merge_%j.out"
  --error "$slurm_logs_dir/bbox_merge_%j.err"
  --export "ALL,RUN_DIR=$run_dir,PYTHON_BIN=$PYTHON_BIN,SCRIPT_DIR=$SCRIPT_DIR"
  "$MERGE_WORKER"
)

crop_cmd_base=(
  sbatch
  --array "$array_spec"
  --output "$slurm_logs_dir/bbox_crop_%A_%a.out"
  --error "$slurm_logs_dir/bbox_crop_%A_%a.err"
  --export "ALL,MANIFEST_FILE=$manifest_file,RUN_DIR=$run_dir,CHUNK_SIZE=$CHUNK_SIZE,SOURCE_ROOT=$ROOT_DIR,OUTPUT_ROOT=$OUTPUT_ROOT,PYTHON_BIN=$PYTHON_BIN,SCRIPT_DIR=$SCRIPT_DIR,PAD_TO_TARGET_SIZE=$PAD_TO_TARGET_SIZE,EXTRA_PADDING_PX=$EXTRA_PADDING_PX"
  "$CROP_WORKER"
)

if [[ "$DRY_RUN" == "1" ]]; then
  echo "DRY_RUN=1: commands that would be executed:"
  printf '  '; printf '%q ' "${scan_cmd[@]}"; printf '\n'
  printf '  '; printf '%q ' "${merge_cmd_base[@]}"; printf '\n'
  printf '  '; printf '%q ' "${crop_cmd_base[@]}"; printf '\n'
  exit 0
fi

scan_out="$("${scan_cmd[@]}")"
scan_jobid="$(echo "$scan_out" | awk '{print $NF}')"
echo "$scan_out"

merge_cmd=(
  sbatch
  --dependency "afterok:${scan_jobid}"
  --output "$slurm_logs_dir/bbox_merge_%j.out"
  --error "$slurm_logs_dir/bbox_merge_%j.err"
  --export "ALL,RUN_DIR=$run_dir,PYTHON_BIN=$PYTHON_BIN,SCRIPT_DIR=$SCRIPT_DIR"
  "$MERGE_WORKER"
)
merge_out="$("${merge_cmd[@]}")"
merge_jobid="$(echo "$merge_out" | awk '{print $NF}')"
echo "$merge_out"

crop_cmd=(
  sbatch
  --dependency "afterok:${merge_jobid}"
  --array "$array_spec"
  --output "$slurm_logs_dir/bbox_crop_%A_%a.out"
  --error "$slurm_logs_dir/bbox_crop_%A_%a.err"
  --export "ALL,MANIFEST_FILE=$manifest_file,RUN_DIR=$run_dir,CHUNK_SIZE=$CHUNK_SIZE,SOURCE_ROOT=$ROOT_DIR,OUTPUT_ROOT=$OUTPUT_ROOT,PYTHON_BIN=$PYTHON_BIN,SCRIPT_DIR=$SCRIPT_DIR,PAD_TO_TARGET_SIZE=$PAD_TO_TARGET_SIZE,EXTRA_PADDING_PX=$EXTRA_PADDING_PX"
  "$CROP_WORKER"
)
crop_out="$("${crop_cmd[@]}")"
crop_jobid="$(echo "$crop_out" | awk '{print $NF}')"
echo "$crop_out"

echo "Pipeline submitted successfully"
echo "  scan job id : $scan_jobid"
echo "  merge job id: $merge_jobid"
echo "  crop job id : $crop_jobid"
echo "  run dir     : $run_dir"
