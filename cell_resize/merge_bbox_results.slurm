#!/usr/bin/env bash
#SBATCH --job-name=bbox_merge
#SBATCH --partition=medium
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --output=bbox_merge_%j.out
#SBATCH --error=bbox_merge_%j.err

set -euo pipefail

if [[ -z "${RUN_DIR:-}" ]]; then
  echo "ERROR: RUN_DIR must be exported"
  exit 1
fi

PYTHON_BIN="${PYTHON_BIN:-python}"
SCRIPT_DIR="${SCRIPT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"

"$PYTHON_BIN" "$SCRIPT_DIR/merge_cell_bbox_results.py" \
  --partials-dir "$RUN_DIR/partials" \
  --output-csv "$RUN_DIR/all_bboxes.csv" \
  --output-json "$RUN_DIR/global_bbox.json"
