# Cell Segmentation Pipeline

End-to-end Python and Slurm framework for single-cell morphology extraction, 3D soma-anchored skeleton bridging, 2D Maximum Intensity Projection (MIP) planar discontinuity resolution, and cohort-scale cluster automation from Bitplane Imaris (`.ims`) files.

---

## 1. Overview & Architecture

High-throughput 3D confocal/multiphoton microscopy datasets often suffer from optical attenuation, branch fragmentation, and varying cell orientations. This pipeline processes raw Imaris HDF5 datasets to:

1. **Parse Imaris Scene Content**: Read filament graphs (vertices, edges, radii) and reconstructed surface objects from `/Scene/Content` or `/Scene8/Content`.
2. **Filter Border Truncations**: Identify and exclude truncated cells touching the imaging volume boundaries ($\pm \delta$, default $2.0\,\mu\text{m}$).
3. **Identify & Associate Somas**: Match filament roots to reconstructed soma surfaces via 3D Euclidean distance (or generate root-centered soma spheres).
4. **Rasterize 3D Skeletons**: Convert filament graph edges and soma geometry into continuous 3D voxel masks.
5. **3D Soma-Anchored Bridging**: Resolve optical discontinuity gaps by iteratively connecting fragmented branch arborizations to the nearest soma-connected component.
6. **2D MIP & Planar Continuity**: Project 3D masks to 2D Maximum Intensity Projections (MIP) and resolve projection-induced disjoint components.
7. **Export Binary Masks & Metrics**: Save lossless, compressed, single-channel binary TIFF masks (`uint8`, values `0/255`) and metadata summaries (`.json`, `.csv`).

> [!NOTE]
> For the complete mathematical formulations, algorithmic pseudocode, and manuscript text, refer to [METHODOLOGY.md](file:///c:/Users/gabriel.jimenez/Documents/ICM.Quant/projects/Benoit/scripts/METHODOLOGY.md).
> For cohort-wide bounding box normalization and uniform canvas sizing, see the downstream [cell_resize](../cell_resize/README.md) pipeline.

---

## 2. Environment Setup & Prerequisites

### Requirements
- **Python**: $\ge 3.9$
- **Core Packages**: `numpy`, `scipy`, `tifffile`, `h5py`, `matplotlib`
- **Interactive QA (Optional)**: `napari[all]` (for interactive 3D GUI visualization)

### Virtual Environment Setup

**Using `venv`:**
```bash
# Create virtual environment
python -m venv venv

# Activate (Linux / macOS)
source venv/bin/activate
# Or Windows:
# .\venv\Scripts\Activate.ps1

# Install dependencies
pip install -r ../requirements.txt
```

**Using `conda`:**
```bash
conda create -n cell_pipeline python=3.10 -y
conda activate cell_pipeline
pip install -r ../requirements.txt
```

---

## 3. Folder Contents

| Script / File | Purpose |
| :--- | :--- |
| `ims_cell_extractor.py` | Main CLI entrypoint for processing an individual `.ims` file. |
| `utils.py` | Core algorithmic library (scene parsing, border filtering, soma matching, 3D/2D bridging, TIFF export). |
| `ims_cell_extractor.slurm` | Slurm array task worker: processes one `.ims` file per task with thread management. |
| `ims_cell_extractor_submit.sh` | Cluster launcher: discovers mouse folders, generates manifests, and submits array jobs. |
| `ims_cell_extractor_outputs_check.sh` | Post-run validator: verifies all expected output summaries exist across the cohort. |
| `validate_pipeline.py` | Single-image validation script with interactive **Napari** 3D multi-layer visualizer. |
| `walkthrough.md` | Guide for running interactive visual inspection with Napari. |
| `validate_pipeline_batch.py` | Headless batch validation: evaluates extraction logic and exports validation TIFFs. |
| `validate_pipeline_batch.slurm` | Slurm array worker for headless batch validation. |
| `validate_pipeline_submit.sh` | Slurm launcher for headless validation across cohort mouse folders. |
| `crop_cells.py` | Crops dark background margins from individual cell MIPs down to tight bounding boxes. |
| `pad_cells.py` | Symmetrically zero-pads cropped cell MIPs to cohort maximum dimensions. |
| `validate_cropped_cells.py` | QA auditor for cropped cell outputs (verifies counts, skips, and shapes). |

---

## 4. Single-Image Usage (Local / Desktop)

### 1. Inspect Scene Objects in an `.ims` File
Before running extraction, check available filament and surface object indices:

```bash
python ims_cell_extractor.py --ims-file "/path/to/sample.ims" --list-objects
```

### 2. Run Extraction and Export Single-Cell MIP TIFFs
Extract cells using Surface object 0 as somas and Filament object 0 as branches:

```bash
python ims_cell_extractor.py \
  --ims-file "/path/to/sample.ims" \
  --export-binary-cell-shapes \
  --filament-object-index 0 \
  --surface-object-index 0 \
  --soma-source surfaces \
  --save-mip-mask
```

If somas are not available as Surface objects, use filament root vertices as spherical somas:
```bash
python ims_cell_extractor.py \
  --ims-file "/path/to/sample.ims" \
  --export-binary-cell-shapes \
  --filament-object-index 0 \
  --soma-source filaments \
  --save-mip-mask
```

### 3. Interactive Visual Quality Assurance (Napari)
To visually inspect 3D filament branches, somas, added 3D bridge voxels, and 2D MIP projections:

```bash
python validate_pipeline.py \
  --ims-file "/path/to/sample.ims" \
  --show-napari \
  --cell-limit 5
```
*(See [walkthrough.md](file:///c:/Users/gabriel.jimenez/Documents/ICM.Quant/projects/Benoit/scripts/cell_segmentation/walkthrough.md) for full Napari layer descriptions).*

---

## 5. High-Throughput Cluster Execution (Slurm)

The Slurm orchestration scripts process entire cohorts structured as:
```
ROOT_DIR/
├── Mouse_001/
│   ├── Image001.ims
│   └── Image002.ims
└── Mouse_002/
    ├── Image001.ims
    └── ...
```

### Configuration Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `ROOT_DIR` | `/network/iss/...` | Dataset root containing mouse subfolders with `.ims` files. |
| `ARRAY_MAX_CONCURRENT` | *(empty)* | Optional concurrency cap for Slurm array tasks (e.g., `20`). |
| `FILAMENT_OBJECT_INDEX` | `0` | Index of the Filament scene object. |
| `SURFACE_OBJECT_INDEX` | `0` | Index of the Surface scene object for soma matching. |
| `SOMA_SOURCE` | `surfaces` | Soma mode: `surfaces` (ellipsoids) or `filaments` (root spheres). |
| `DEBUG_RANDOM_COUNT` | `10` | Number of debug inspection plots to generate. |
| `EXTRA_ARGS` | *(empty)* | Additional CLI flags passed to `ims_cell_extractor.py` (e.g. `"--border-margin 0"`). |
| `PYTHON_BIN` | `python` | Python executable path. |
| `DRY_RUN` | `0` | Set `DRY_RUN=1` to print `sbatch` commands without submitting. |

### Step 1: Dry Run
Verify job scripts and manifests without submitting:
```bash
DRY_RUN=1 ROOT_DIR="/path/to/Full_cohort_ims" bash ims_cell_extractor_submit.sh
```

### Step 2: Submit Slurm Arrays
Launch one Slurm array per mouse folder:
```bash
ROOT_DIR="/path/to/Full_cohort_ims" ARRAY_MAX_CONCURRENT=20 bash ims_cell_extractor_submit.sh
```

Monitor your running jobs:
```bash
squeue -u $USER
```

### Step 3: Verify Output Completeness
After array jobs finish, verify that summary JSON/CSV files were generated for every image:
```bash
bash ims_cell_extractor_outputs_check.sh
```
Or check a specific submission timestamp:
```bash
MANIFEST_RUN_DIR="manifests/20260323_120000" bash ims_cell_extractor_outputs_check.sh
```

---

## 6. Batch Validation & Standalone Processing Tools

### Automated Headless Batch Validation
Run comprehensive metrics extraction and export validation cell images across an entire cohort:

```bash
ROOT_DIR="/path/to/Full_cohort_ims" ARRAY_MAX_CONCURRENT=20 bash validate_pipeline_submit.sh
```

Or run headless validation on a single `.ims` file:
```bash
python validate_pipeline_batch.py \
  --ims-file "/path/to/sample.ims" \
  --cell-limit 5000
```

### Standalone Cell Cropping (`crop_cells.py`)
Crops individual cell MIP images generated in `validation_individual_cells/tiff` down to their non-zero bounding boxes with extra padding:

```bash
python crop_cells.py \
  --input-dir "/path/to/cohort" \
  --recursive \
  --padding 5
```
Outputs are written to `<cohort_dir>_cropped_cells/`.

### Standalone Cell Padding (`pad_cells.py`)
Scans a folder of cropped cells to find cohort maximum dimensions and symmetrically zero-pads all cells to uniform dimensions:

```bash
python pad_cells.py \
  --input-dir "/path/to/cohort_cropped_cells" \
  --margin 5
```
Outputs are written to `<input_dir>_padded/`.

### Auditing Cropped Cells (`validate_cropped_cells.py`)
Verifies that all cells were cropped successfully, identifies empty background images, and checks for dimension mismatches:

```bash
python validate_cropped_cells.py \
  --input-dir "/path/to/cohort" \
  --recursive \
  --detailed \
  --check-empty
```

---

## 7. Outputs & File Organization

Each processed `.ims` image creates an output directory adjacent to the input file:

```
<ims_directory>/
└── <ims_stem>/
    └── cell_shapes/
        ├── cell_0000_row_0000_mip.tiff   # Single-channel binary MIP mask (uint8, 0/255)
        ├── cell_0001_row_0001_mip.tiff
        ├── filament_object_000_cell_summary.json  # Comprehensive cell metadata & metrics
        ├── filament_object_000_cell_summary.csv   # Tabular summary (voxel counts, bridges, somas)
        └── ...
```

---

## 8. Next Step: Cohort Dimension Normalization

Once individual cell MIP masks are exported, use the [cell_resize](../cell_resize/README.md) pipeline to:
1. Scan bounding boxes across all cells in parallel.
2. Calculate the global maximum height and width across the entire cohort.
3. Center-crop and symmetrically zero-pad all cells to uniform dimensions for machine learning and standardized morphometric analysis.
