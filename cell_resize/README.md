# Cell Resize Pipeline (Global Bounding Box)

A 3-stage Slurm pipeline and local processing framework that normalizes all exported single-cell MIP TIFFs across a cohort to uniform global square dimensions without interpolation distortion.

---

## 1. Overview & Context

This pipeline is the downstream step following [cell_segmentation](../cell_segmentation/README.md). 

Individual cell MIP masks exported from raw microscopy vary in spatial dimensions depending on cell branching extent. To prepare these masks for standardized morphometric analysis, deep learning, or cohort-wide statistics, this pipeline:

1. **Scans Bounding Boxes**: Discovers all exported cell TIFF files (`cell_*_mip.tiff`) and computes each cell's non-zero bounding box in parallel across Slurm array chunks.
2. **Computes Global Cohort Dimensions**: Merges chunk partials to determine the global maximum bounding box height ($H_{\max}$) and width ($W_{\max}$).
3. **Centered Cropping & Zero-Padding**: Center-crops each cell around its non-zero center to a standardized square target dimension ($\max(H_{\max}, W_{\max}) + 2 \times \text{EXTRA\_PADDING\_PX}$), zero-padding when borders exceed image boundaries.

### Foreground Convention
- **Nonzero Pixels**: In all cell masks, all nonzero pixels (`> 0`) are treated as foreground and considered part of the cell object for bounding box calculations and centering (discontinuities do not split object handling).
- **Output Format**: Cropped outputs are exported as compact single-channel binary TIFFs (`uint8`, values `0/255`) with lossless compression (zlib) to minimize storage.

---

## 2. Environment Setup & Prerequisites

### Requirements
- **Python**: $\ge 3.9$
- **Packages**: `numpy>=1.22.0`, `tifffile>=2022.5.4`

### Installation
Activate your environment (or create one using the instructions in the root repository):

```bash
# Using pip directly:
pip install numpy tifffile

# Or from repository requirements:
pip install -r ../requirements.txt
```

---

## 3. Files in this Directory

| File | Purpose |
| :--- | :--- |
| `submit_global_bbox_pipeline.sh` | End-to-end Slurm launcher that builds manifests and submits scan, merge, and crop jobs with dependencies. |
| `build_cell_tiff_manifest.py` | CLI tool that scans `ROOT_DIR` and writes a `.txt` manifest of all cell TIFF paths. |
| `bbox_scan_worker.slurm` | Slurm array worker for Stage 1: processes bbox scan chunks in parallel. |
| `cell_bbox_scan_worker.py` | Computes per-image bounding box metrics for one manifest chunk. |
| `merge_bbox_results.slurm` | Slurm job for Stage 2: merges scan partials into cohort summaries. |
| `merge_cell_bbox_results.py` | Merges chunk CSVs to produce `all_bboxes.csv` and `global_bbox.json`. |
| `crop_global_bbox_worker.slurm` | Slurm array worker for Stage 3: crops/pads chunks to global target size. |
| `crop_to_global_bbox_worker.py` | Crops each cell around its center and applies zero-padding to target size. |
| `validate_resize_samples.py` | Post-run validator: checks bbox sanity and verifies that random output samples are square with matching dimensions. |
| `validate_resize_quickrun.sh` | One-command local quickrun (no Slurm required) for scan -> merge -> crop -> validation on a subset. |
| `convert_binary_tiffs_to_single_channel.py` | One-time migration utility to convert legacy multi-channel/stack TIFFs to compressed single-channel binary TIFFs. |

---

## 4. Running the Pipeline on Slurm

### Quick Run Commands

```bash
# 1. Dry run (verifies paths and prints sbatch commands without executing)
DRY_RUN=1 bash submit_global_bbox_pipeline.sh

# 2. Production submission
bash submit_global_bbox_pipeline.sh
```

### Key Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `ROOT_DIR` | `/network/iss/...` | Root directory containing mouse subfolders with exported cell TIFFs. |
| `OUTPUT_ROOT` | `<ROOT_DIR>_resized` | Output directory where resized TIFFs are written (preserves relative hierarchy). |
| `CHUNK_SIZE` | `500` | Number of cell TIFF paths processed per Slurm array task. |
| `ARRAY_MAX_CONCURRENT` | *(empty)* | Optional Slurm array concurrency cap (e.g., `20`). |
| `PAD_TO_TARGET_SIZE` | `1` | `1`: Keep fixed global square shape (zero-pad when out of bounds). `0`: Disable padding. |
| `EXTRA_PADDING_PX` | `0` | Extra padding in pixels added on each side of the global bounding box. |
| `PYTHON_BIN` | `python` | Python interpreter path. |
| `LOG_DIR` | `./log` | Directory for Slurm stdout/stderr logs. |
| `RUNS_DIR` | `./cell_bbox_runs` | Directory where timestamped run metadata and manifests are stored. |

### Example with Custom Options

```bash
ROOT_DIR="/path/to/Full_cohort_ims" \
OUTPUT_ROOT="/path/to/Full_cohort_resized" \
CHUNK_SIZE=400 \
ARRAY_MAX_CONCURRENT=20 \
PAD_TO_TARGET_SIZE=1 \
EXTRA_PADDING_PX=8 \
bash submit_global_bbox_pipeline.sh
```

### Padding Modes

The crop stage supports two explicit controls:

1. **`PAD_TO_TARGET_SIZE`**:
   - `1` (default): Always return fixed-size outputs by zero-padding when needed.
   - `0`: Do not pad; crops at borders may be smaller than target size.
2. **`EXTRA_PADDING_PX`**:
   - Adds symmetric context around the global bounding box target.
   - Effective target size is square:
     $$\text{target\_size} = \max(H_{\max}, W_{\max}) + 2 \times \text{EXTRA\_PADDING\_PX}$$
     $$\text{target\_h} = \text{target\_w} = \text{target\_size}$$

Common run modes:
```bash
# Fixed-size outputs, tight to max bounding box (no extra context)
PAD_TO_TARGET_SIZE=1 EXTRA_PADDING_PX=0 bash submit_global_bbox_pipeline.sh

# Fixed-size outputs with 8 px context on each side
PAD_TO_TARGET_SIZE=1 EXTRA_PADDING_PX=8 bash submit_global_bbox_pipeline.sh

# No padding (variable-size edge crops)
PAD_TO_TARGET_SIZE=0 EXTRA_PADDING_PX=0 bash submit_global_bbox_pipeline.sh
```

### Output Path Mapping
Relative directory structures from `ROOT_DIR` are preserved under `OUTPUT_ROOT`:
- **Input TIFF**:
  `/path/to/Full_cohort_ims/MouseA/Image001/cell_shapes/cell_0001_row_0005_mip.tiff`
- **Output TIFF**:
  `/path/to/Full_cohort_resized/MouseA/Image001/cell_shapes/cell_0001_row_0005_mip.tiff`

---

## 5. Local Quick Testing (No Slurm Required)

If you are developing locally or want to validate the pipeline on a small subset without Slurm:

```bash
bash validate_resize_quickrun.sh
```

Defaults:
- Samples `10` source TIFFs from `ROOT_DIR` (`SAMPLE_COUNT=10`).
- Executes local sequential scan -> merge -> crop.
- Writes outputs under `cell_bbox_runs/quick_validate_<timestamp>/`.
- Automatically executes `validate_resize_samples.py` at completion.

Useful overrides:
```bash
ROOT_DIR="/path/to/Full_cohort_ims" \
SAMPLE_COUNT=20 \
VALIDATOR_SAMPLE_COUNT=5 \
EXTRA_PADDING_PX=8 \
PAD_TO_TARGET_SIZE=1 \
SEED=42 \
bash validate_resize_quickrun.sh
```

You can also test directly with an existing manifest:
```bash
SOURCE_MANIFEST="/path/to/cell_tiff_manifest.txt" \
SAMPLE_COUNT=20 \
bash validate_resize_quickrun.sh
```

---

## 6. Post-Run Quality Assurance Validation

Run the validator on a completed run to verify that:
1. Nonzero vs binary-foreground bounding box calculations are consistent.
2. Sampled output images exist, are non-empty, and match the expected square target size.

```bash
python validate_resize_samples.py \
  --run-dir cell_bbox_runs/20260323_143149 \
  --sample-count 5
```

Force a check on a specific cell image:
```bash
python validate_resize_samples.py \
  --run-dir cell_bbox_runs/20260323_143149 \
  --check-image "/path/to/source/cell_0001_row_0005_mip.tiff" \
  --sample-count 5
```

Exit codes:
- `0`: All sampled outputs exist, are readable, and match expected square dimensions.
- `2`: At least one sampled output is missing or has incorrect dimensions.

---

## 7. Migration Tool: One-Time TIFF Converter

If legacy data contains 3-channel (RGB) or multi-plane stack mask TIFFs, use `convert_binary_tiffs_to_single_channel.py` to standardize them to compact single-channel binary TIFFs (`uint8`, `0/255`):

```bash
# 1. Dry run
python convert_binary_tiffs_to_single_channel.py \
  --root-dir "/path/to/dataset" \
  --in-place \
  --dry-run

# 2. In-place conversion with zlib compression
python convert_binary_tiffs_to_single_channel.py \
  --root-dir "/path/to/dataset" \
  --in-place \
  --skip-existing

# 3. High-compression bilevel Group4 mode (for strict binary masks)
python convert_binary_tiffs_to_single_channel.py \
  --root-dir "/path/to/dataset" \
  --in-place \
  --skip-existing \
  --compression group4

# 4. Safe mode (write to separate output directory instead of in-place)
python convert_binary_tiffs_to_single_channel.py \
  --root-dir "/path/to/dataset" \
  --output-root "/path/to/converted_dataset" \
  --skip-existing
```

---

## 8. Run Artifacts and Outputs

Each pipeline execution creates a timestamped folder:
```
cell_bbox_runs/<timestamp>/
├── cell_tiff_manifest.txt   # List of all input TIFF paths scanned
├── run_config.env           # Exact environment variables used for reproducibility
├── partials/                # Per-task intermediate bounding box CSVs
│   ├── chunk_0000.csv
│   └── ...
├── all_bboxes.csv           # Merged table of all bounding boxes across the cohort
└── global_bbox.json         # Global max dimensions and largest cell metadata
```

Slurm execution logs are stored separately:
```
log/<timestamp>/
├── bbox_scan_<jobid>_<taskid>.out
├── bbox_scan_<jobid>_<taskid>.err
├── bbox_merge_<jobid>.out
├── bbox_merge_<jobid>.err
├── bbox_crop_<jobid>_<taskid>.out
└── bbox_crop_<jobid>_<taskid>.err
```
Final resized cell images are saved in `OUTPUT_ROOT` preserving cohort hierarchy.
