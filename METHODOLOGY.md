# Comprehensive Methodology: Single-Cell Segmentation, 3D Reconstruction, and Cohort Standardization

This document provides the exhaustive mathematical, algorithmic, and operational specification of the cell segmentation and morphology pipeline implemented in `cell_segmentation/`. It is structured to serve both as a complete technical reference and as an authoritative source for the **Methods** section of scientific publications.

---

## Table of Contents

1. [Pipeline Overview & Architecture](#1-pipeline-overview--architecture)
2. [Data Ingestion & Imaris HDF5 Scene Hierarchy](#2-data-ingestion--imaris-hdf5-scene-hierarchy)
3. [Field-of-View (FOV) Border-Truncation Filtering](#3-field-of-view-fov-border-truncation-filtering)
4. [Soma Identification, Association, and Volumetric Reconstruction](#4-soma-identification-association-and-volumetric-reconstruction)
5. [Single-Cell Individualization and 3D Skeleton Rasterization](#5-single-cell-individualization-and-3d-skeleton-rasterization)
6. [Soma-Anchored 3D Discontinuity Resolution (Bridging Algorithm)](#6-soma-anchored-3d-discontinuity-resolution-bridging-algorithm)
7. [2D Maximum Intensity Projection (MIP) and Planar Discontinuity Resolution](#7-2d-maximum-intensity-projection-mip-and-planar-discontinuity-resolution)
8. [Individual Cell Bounding Box Extraction (`crop_cells.py`)](#8-individual-cell-bounding-box-extraction-crop_cellspy)
9. [Cohort-Wide Symmetric Dimension Standardization (`pad_cells.py`)](#9-cohort-wide-symmetric-dimension-standardization-pad_cellspy)
10. [High-Performance Distributed Cluster Orchestration (HPC / Slurm)](#10-high-performance-distributed-cluster-orchestration-hpc--slurm)
11. [Quality Control, Morphometric Auditing, and Diagnostics](#11-quality-control-morphometric-auditing-and-diagnostics)
12. [Summary Table of Methodological Hyperparameters](#12-summary-table-of-methodological-hyperparameters)
13. [Ready-to-Use Manuscript Methods Text](#13-ready-to-use-manuscript-methods-text)

---

## 1. Pipeline Overview & Architecture

The objective of this pipeline is to extract, topologically validate, and normalize individual 3D and 2D cell morphologies (such as microglia or astrocytes) from large-scale volumetric confocal or two-photon microscopy datasets stored in Bitplane Imaris 5.0 (`.ims`) format. 

Automated tracing algorithms often produce fragmented branches and lack topological unity. This pipeline extracts each cell independently, pairs its arbor with its anatomical soma, algorithmically bridges optical and tracing discontinuities via 3D/2D Euclidean Distance Transforms, and standardizes image dimensions across the entire cohort for downstream quantitative morphometrics and deep learning architectures.

```mermaid
flowchart TD
    A["Bitplane Imaris .ims File"] --> B["Scene Parsing & Object Discovery"]
    B --> C["Border Filtering: Eliminate Incomplete Border Cells"]
    C --> D["Soma-Filament Association: Surface Matching or Root Spheres"]
    D --> E["Individualized 3D Graph Rasterization: Continuous Edge Lines"]
    E --> F["3D Discontinuity Resolution: Soma-Anchored EDT Bridging"]
    F --> G["2D Maximum Intensity Projection & Planar EDT Bridging"]
    G --> H["Lossless Binary TIFF Export"]
    H --> I["crop_cells.py: Tight Bounding Box Cropping"]
    I --> J["pad_cells.py: Cohort-Wide Symmetric Dimension Standardization"]
    J --> K["Standardized Morphology Dataset for ML / Morphometry"]
```

---

## 2. Data Ingestion & Imaris HDF5 Scene Hierarchy

Imaris `.ims` files utilize an HDF5 container format. Reconstructed cell structures are organized within a hierarchical scene graph.

### 2.1 Scene Group Discovery
The pipeline dynamically interrogates the root container to locate the scene content group, resolving differences across Imaris versions (`/Scene/Content` or `/Scene8/Content`):
- `find_scene_content_group(h5f)`: Scans top-level and nested HDF5 paths for scene content nodes.
- `iter_scene_objects(content_group)`: Traverses child groups and extracts object metadata, identifying objects by their `Description` XML attribute (extracting human-readable names and type attributes) and internal group names (e.g., `Filament`, `Surface`, `Points`, `LightSource`).
- `select_scene_object_group(content_group, object_type, object_index)`: Enables deterministic selection of target objects using zero-based type-specific indices (e.g., `--filament-object-index 0` and `--surface-object-index 0`).

### 2.2 Dataset Extraction
For each target filament object, three core tabular datasets are ingested:
1. **`Filament` Table**: Metadata per cell trace, specifying root vertex indices and slice pointers for graph components:
   - `BeginningVertex`, `EndingVertex`: Slice indices demarcating the cell's vertices in the global `Vertex` array.
   - `BeginningEdge`, `EndingEdge`: Slice indices demarcating the cell's edges in the global `Edge` array.
2. **`Vertex` Table**: Continuous physical coordinates of all traced nodes:
   - $X, Y, Z$ positions (`PositionX`, `PositionY`, `PositionZ`) in physical space (microns).
   - Local trace radius (`Radius`).
3. **`Edge` Table**: Topological connectivity matrix:
   - Pairs of vertex indices (`VertexA`, `VertexB`) defining linear arbor segments.

### 2.3 Physical Extents
Physical boundaries of the acquisition volume are parsed from the dataset's root attributes:
- Extracted limits: $[X_{\min}, X_{\max}]$, $[Y_{\min}, Y_{\max}]$, $[Z_{\min}, Z_{\max}]$ via attributes `ExtMin0`, `ExtMax0`, etc.
- These boundaries establish the reference frame for border filtering and physical-to-voxel coordinate mapping.

---

## 3. Field-of-View (FOV) Border-Truncation Filtering

Cells contacting the physical boundaries of the image volume are artificially truncated, introducing severe geometric bias into morphological distributions.

### 3.1 Mathematical Criterion
Let $\mathbf{x}_i = (x_i, y_i, z_i)$ represent the physical coordinates of vertex $i$ belonging to a given filament. A cell is flagged as truncated and discarded from analysis if any vertex or bounding limit approaches the volume boundary within a user-defined margin $\delta_{\text{border}}$:

$$\min(x_i) < X_{\min} + \delta_{\text{border}} \quad \text{or} \quad \max(x_i) > X_{\max} - \delta_{\text{border}}$$
$$\min(y_i) < Y_{\min} + \delta_{\text{border}} \quad \text{or} \quad \max(y_i) > Y_{\max} - \delta_{\text{border}}$$
$$\min(z_i) < Z_{\min} + \delta_{\text{border}} \quad \text{or} \quad \max(z_i) > Z_{\max} - \delta_{\text{border}}$$

- **Default parameter**: $\delta_{\text{border}} = 2.0\,\mu\text{m}$ (`--border-margin 2.0`).
- **Implementation**: Evaluated in `is_close_to_border()` and filtered during dictionary assembly in `create_filament_dictionary()`.
- **Diagnostic output**: Diagnostic top-view plots (`*_eliminated_filaments.png` and `*_random_kept_filaments.png`) visualize discarded vs. retained arbors relative to the acquisition borders.

---

## 4. Soma Identification, Association, and Volumetric Reconstruction

Accurate morphological reconstruction requires integrating the soma body with the branching arbor. The pipeline supports two soma reconstruction modes (`--soma-source`):

### 4.1 Mode A: Matched Imaris Surface Objects (`soma_source="surfaces"`)
When somas are reconstructed independently as Imaris Surfaces:
1. **Centroid and Radii Extraction**: For each surface object in the specified Surface group (`--surface-object-index`), the center coordinates $\mathbf{c}_s = (x_s, y_s, z_s)$ and principal semi-axes $\mathbf{r}_s = (R_x, R_y, R_z)$ are extracted from surface statistics or bounding limits.
2. **Euclidean Spatial Association**: For each retained filament with root vertex $\mathbf{p}_{\text{root}} = (x_r, y_r, z_r)$, the Euclidean distance to all surface centroids is computed:
   $$d(\mathbf{p}_{\text{root}}, \mathbf{c}_s) = \sqrt{(x_r - x_s)^2 + (y_r - y_s)^2 + (z_r - z_s)^2}$$
3. **Distance Gating Threshold**: A filament is paired to its nearest surface if $d \le r_{\text{match}}$ (default: $r_{\text{match}} = 8.0\,\mu\text{m}$, `--soma-match-radius 8.0`).
4. **Ellipsoidal Voxelization**: The soma is rasterized onto the discrete grid as a solid 3D ellipsoid:
   $$\frac{(x - x_s)^2}{R_x^2} + \frac{(y - y_s)^2}{R_y^2} + \frac{(z - z_s)^2}{R_z^2} \le 1.0$$
5. **Fallback Behavior**: If no surface satisfies $d \le r_{\text{match}}$, the cell is flagged (`unmatched_flag = True`), and the pipeline defaults to Mode B for that cell to preserve processing integrity.

### 4.2 Mode B: Filament Root Spheres (`soma_source="filaments"`)
When surface objects are absent or matching is disabled:
- The soma is reconstructed as a solid sphere centered at the root vertex $\mathbf{p}_{\text{root}}$ with radius $R_{\text{root}}$ extracted directly from the root vertex record:
  $$(x - x_r)^2 + (y - y_r)^2 + (z - z_r)^2 \le R_{\text{root}}^2$$

---

## 5. Single-Cell Individualization and 3D Skeleton Rasterization

Dense tissue preparations present high degrees of arbor interweaving. To eliminate signal collision, each cell is rasterized into an independent binary volume.

### 5.1 Discrete Grid Construction
The continuous physical domain is discretized into a voxel lattice based on the target resolution $s_{\text{voxel}}$ (`--mask-voxel-size`, default: $1.0\,\mu\text{m}$ or acquisition resolution $0.432\,\mu\text{m}$):

$$N_x = \left\lceil \frac{X_{\max} - X_{\min}}{s_{\text{voxel}}} \right\rceil + 1, \quad N_y = \left\lceil \frac{Y_{\max} - Y_{\min}}{s_{\text{voxel}}} \right\rceil + 1, \quad N_z = \left\lceil \frac{Z_{\max} - Z_{\min}}{s_{\text{voxel}}} \right\rceil + 1$$

Continuous coordinates $(x, y, z)$ are mapped to discrete voxel indices $(i_x, i_y, i_z)$ via floor discretization:
$$i_x = \text{clip}\left(\left\lfloor \frac{x - X_{\min}}{s_{\text{voxel}}} \right\rfloor, 0, N_x - 1\right)$$

### 5.2 Edge-Guided 3D Line Drawing
Rather than rasterizing disconnected vertex points, process continuity is guaranteed by rasterizing the filament graph edges:
- For each edge $e = (V_a, V_b)$ within the cell's edge range $[E_{\text{begin}}, E_{\text{end}})$, endpoint indices $\mathbf{p}_a = (i_{x,a}, i_{y,a}, i_{z,a})$ and $\mathbf{p}_b = (i_{x,b}, i_{y,b}, i_{z,b})$ are resolved.
- Continuous 3D Bresenham/linear voxel traversal is performed:
  $$N_{\text{steps}} = \max(|i_{x,b} - i_{x,a}|, |i_{y,b} - i_{y,a}|, |i_{z,b} - i_{z,a}|)$$
  $$\mathbf{p}(t) = \text{round}\left((1 - t)\mathbf{p}_a + t\mathbf{p}_b\right), \quad t \in \left\{0, \frac{1}{N_{\text{steps}}}, \dots, 1\right\}$$
- All intersected voxels are set to foreground (`True`) in `branch_mask`.

---

## 6. Soma-Anchored 3D Discontinuity Resolution (Bridging Algorithm)

### 6.1 The Discontinuity Problem
Microscopy optical limitations (e.g., thermal drift, photobleaching, local loss of fluorescent signal along thin process necks) frequently cause tracing algorithms to output fragmented arborizations consisting of multiple disjoint subtrees.

### 6.2 Iterative Soma-Anchored Bridging Algorithm
To enforce complete anatomical connectivity, the pipeline applies an exact Euclidean Distance Transform (EDT) bridging routine (`_connect_cell_components_to_soma()`):

1. **Connected Component Analysis**: Evaluates 3D components under 26-connectivity using a $3\times3\times3$ full-connectivity structuring element via `scipy.ndimage.label`.
2. **Anchor Seed Initialization**:
   - If a soma mask exists, $\mathcal{S}_{\text{connected}}$ is initialized as the soma mask.
   - If no soma exists, $\mathcal{S}_{\text{connected}}$ is initialized as the single voxel at the root vertex $\mathbf{p}_{\text{root}}$.
   - All branch components directly touching the anchor are merged into the connected set:
     $$\mathcal{C}_{\text{active}} = \left\{ \mathbf{x} \in \text{Mask}_{\text{cell}} \mid \text{Label}(\mathbf{x}) = \text{Label}(\text{Anchor}) \right\}$$
3. **Remaining Component Evaluation**:
   - Let $\mathcal{R} = \text{Mask}_{\text{branch}} \setminus \mathcal{C}_{\text{active}}$ represent the disconnected branch fragments.
   - If $\mathcal{R} = \emptyset$, the arbor is fully connected; exit.
4. **Euclidean Distance Transform**:
   - Computes the exact 3D distance transform and nearest-neighbor index map from all voxels in the grid to the boundary of $\mathcal{C}_{\text{active}}$:
     $$\mathcal{D}(\mathbf{u}) = \min_{\mathbf{v} \in \mathcal{C}_{\text{active}}} \|\mathbf{u} - \mathbf{v}\|_2, \quad \mathcal{N}(\mathbf{u}) = \arg\min_{\mathbf{v} \in \mathcal{C}_{\text{active}}} \|\mathbf{u} - \mathbf{v}\|_2$$
     using `scipy.ndimage.distance_transform_edt(~C_active, return_indices=True)`.
5. **Global Minimal Bridge Selection**:
   - For each labeled component $L_k \in \mathcal{R}$, find its minimum distance to $\mathcal{C}_{\text{active}}$:
     $$d_k^* = \min_{\mathbf{u} \in L_k} \mathcal{D}(\mathbf{u}), \quad \mathbf{u}_k^* = \arg\min_{\mathbf{u} \in L_k} \mathcal{D}(\mathbf{u})$$
   - Select the globally closest component:
     $$k^* = \arg\min_k d_k^*$$
   - Identify the source voxel $\mathbf{u}^* = \mathbf{u}_{k^*}^*$ and target voxel $\mathbf{v}^* = \mathcal{N}(\mathbf{u}^*)$.
6. **Voxel Interpolation & Union**:
   - Draw a 3D digital line between $\mathbf{u}^*$ and $\mathbf{v}^*$ using 3D line interpolation.
   - Update $\mathcal{C}_{\text{active}} \leftarrow \mathcal{C}_{\text{active}} \cup L_{k^*} \cup \text{Line}(\mathbf{u}^*, \mathbf{v}^*)$.
   - Recalculate $\mathcal{R}$ and repeat until $\mathcal{R} = \emptyset$.
7. **Bridge Isolation**:
   - An isolated bridge mask is computed to quantify artifact correction:
     $$\text{Mask}_{\text{bridge}} = \text{Mask}_{\text{cell}} \setminus (\text{Mask}_{\text{branch}} \cup \text{Mask}_{\text{soma}})$$
   - Output metric: `bridge_voxels` = number of added connection voxels.

---

## 7. 2D Maximum Intensity Projection (MIP) and Planar Discontinuity Resolution

### 7.1 Maximum Intensity Projection
The finalized 3D connected mask is projected along the axial ($Z$) dimension onto the coronal/transverse plane:

$$M_{\text{MIP}}(x, y) = \max_{0 \le z < N_z} M_{\text{cell}}(x, y, z)$$

### 7.2 Secondary Planar Discontinuity Resolution
Under certain branch geometries (e.g., steep axial ascents or perspective occlusion), projection can produce disconnected 2D pixels. A secondary 2D connectivity step (`_connect_mip_components_to_anchor()`) is executed:
- Evaluates 8-connectivity using a $3\times3$ structuring element.
- Resolves the 2D soma projection centroid $\mathbf{c}_{\text{MIP}} = (\bar{x}_{\text{soma}}, \bar{y}_{\text{soma}})$.
- Performs 2D EDT-based nearest-neighbor bridging to guarantee that the 2D projection constitutes exactly one single connected component.

### 7.3 TIFF Export Specification
- Saved as single-channel, 8-bit unsigned integer arrays (`uint8`):
  $$\text{Pixel Value} = \begin{cases} 255 & \text{if foreground (cell)} \\ 0 & \text{if background} \end{cases}$$
- Compressed using lossless Zlib/Deflate (compression level 9) via `tifffile`, eliminating floating-point artifacts and multi-channel overhead.

---

## 8. Individual Cell Bounding Box Extraction (`crop_cells.py`)

Raw MIP images inherit the full lateral dimensions of the microscope acquisition field (often $>2000 \times 2000$ pixels), with the cell occupying a localized subregion.

### 8.1 Cropping Algorithm
1. **Coordinate Bounding**: Nonzero pixel coordinates $(y_i, x_i)$ are indexed:
   $$y_{\min} = \min(y_i), \quad y_{\max} = \max(y_i), \quad x_{\min} = \min(x_i), \quad x_{\max} = \max(x_i)$$
2. **Padding Addition**: A configurable border padding $p$ (default: $p = 5\,\text{px}$, `--padding 5`) is applied while clamping to image boundaries:
   $$y_1 = \max(0, y_{\min} - p), \quad y_2 = \min(H, y_{\max} + p + 1)$$
   $$x_1 = \max(0, x_{\min} - p), \quad x_2 = \min(W, x_{\max} + p + 1)$$
3. **Array Slicing**: The sub-array is sliced:
   $$M_{\text{cropped}} = M_{\text{MIP}}[y_1:y_2, \; x_1:x_2]$$
4. **Validation Check**: Empty masks ($\sum M = 0$) or non-2D images are flagged, skipped, and logged.
5. **Flat Aggregation**: Cropped TIFFs can be recursively discovered across multiple animal/specimen directories and copied into a flat cohort directory for downstream batch operations.

---

## 9. Cohort-Wide Symmetric Dimension Standardization (`pad_cells.py`)

Downstream machine learning models (e.g., convolutional autoencoders, ResNets, Vision Transformers) require uniform canvas dimensions $(H_{\text{target}}, W_{\text{target}})$. Standard resizing/interpolation alters biological scale and introduces interpolation blurring. Instead, the pipeline implements **scale-preserving symmetric zero-padding**.

### 9.1 Two-Pass Normalization Algorithm

#### Pass 1: Global Cohort Dimension Scanning
All cropped cell TIFFs across the cohort are parsed to extract their native height $H_k$ and width $W_k$:
$$H_{\max} = \max_{k \in \text{Cohort}} (H_k), \quad W_{\max} = \max_{k \in \text{Cohort}} (W_k)$$

The standardized canvas size is established by adding an extra margin $m$ (default: $m = 5\,\text{px}$, `--margin 5`):
$$H_{\text{target}} = H_{\max} + 2m, \quad W_{\text{target}} = W_{\max} + 2m$$

#### Pass 2: Centered Symmetric Zero-Padding
For each individual cell image $k$ of size $(H_k, W_k)$, vertical and horizontal offsets are calculated:
$$\Delta y = \left\lfloor \frac{H_{\text{target}} - H_k}{2} \right\rfloor, \quad \Delta x = \left\lfloor \frac{W_{\text{target}} - W_k}{2} \right\rfloor$$

A target zero-filled array $M_{\text{padded}} \in \{0, 255\}^{H_{\text{target}} \times W_{\text{target}}}$ is instantiated, and the cropped cell is placed at the exact center:
$$M_{\text{padded}}[\Delta y : \Delta y + H_k, \; \Delta x : \Delta x + W_k] = M_{\text{cropped}, k}$$

### 9.2 Key Methodological Advantages
- **Preserves Native Spatial Calibration**: Physical pixel pitch ($\mu\text{m/pixel}$) remains identical across all specimens.
- **Zero Morphological Distortion**: No artificial stretching, interpolation artifacts, or edge blurring.
- **Centroid Invariance**: Arbors remain centered within the standardized receptive field.

---

## 10. High-Performance Distributed Cluster Orchestration (HPC / Slurm)

To process massive multi-animal cohorts containing hundreds of gigabytes of volumetric imagery, the pipeline is engineered for parallel execution on Slurm clusters.

```mermaid
flowchart LR
    A["Cohort Root Folder"] --> B["ims_cell_extractor_submit.sh"]
    B --> C["Generate Run Manifests per Mouse"]
    C --> D["Submit Slurm Job Arrays"]
    D --> E["Worker: ims_cell_extractor.slurm"]
    E --> F["Execute ims_cell_extractor.py per image"]
    F --> G["ims_cell_extractor_outputs_check.sh: Validate Completeness"]
```

### 10.1 Manifest Generation & Submission
- `ims_cell_extractor_submit.sh`: Scans the dataset root directory, identifies distinct animal folders, generates deterministic per-mouse manifests (`manifests/<run_id>/manifest_<mouse_id>.txt`), and launches one Slurm array per animal.
- Supports concurrency throttling (`ARRAY_MAX_CONCURRENT`) to manage cluster I/O load.

### 10.2 Slurm Worker Configuration
- `ims_cell_extractor.slurm`: Maps `SLURM_ARRAY_TASK_ID` to manifest line items.
- Thread management: Fixes OpenMP, MKL, and NumExpr worker threads (`OMP_NUM_THREADS=4`) to prevent core oversubscription and memory thrashing.

### 10.3 Automated Output Integrity Auditing
- `ims_cell_extractor_outputs_check.sh`: Traverses the run manifests post-execution to verify that every expected output directory contains valid summary JSON and CSV files. Exits with non-zero error codes if any task failed.

---

## 11. Quality Control, Morphometric Auditing, and Diagnostics

### 11.1 Quantitative Metric Tracking
For every processed cell, an extensive set of morphometric and topological metrics is saved in structured CSV and JSON summaries (`filament_object_XXX_cell_summary.csv` and `.json`):

| Field Name | Type | Description |
| :--- | :--- | :--- |
| `cell_id` | Integer | Local zero-based index of the cell in the acquisition. |
| `filament_id` | Integer | Original row index in the Imaris `Filament` table. |
| `matched_surface_id` | Integer | ID of the matched soma surface ($-1$ if unmatched). |
| `match_distance` | Float | Euclidean distance ($\mu\text{m}$) between filament root and surface center. |
| `filament_voxels` | Integer | Total voxel volume of the raw rasterized branch arbor. |
| `soma_voxels` | Integer | Total voxel volume of the rasterized soma. |
| `cell_voxels` | Integer | Total voxel volume of the final unified cell mask. |
| `border_flag` | Boolean | True if the cell was within border margin $\delta_{\text{border}}$. |
| `unmatched_flag` | Boolean | True if surface matching failed ($d > r_{\text{match}}$). |
| `component_count_before` | Integer | Number of disconnected 3D components prior to bridging. |
| `component_count_after` | Integer | Number of 3D components following bridging (nominal: 1). |
| `largest_component_voxels` | Integer | Voxel count of the primary connected arbor prior to bridging. |
| `bridge_voxels` | Integer | Number of artificial voxels inserted to achieve topological unity. |
| `mip_component_count_before` | Integer | Number of 2D connected components prior to planar bridging. |
| `mip_component_count_after` | Integer | Number of 2D components following planar bridging (nominal: 1). |

### 11.2 Interactive Multi-Layer Visualization in Napari
Interactive validation (`validate_pipeline.py --show-napari` or headless batch export via `validate_pipeline_batch.py`) exports multi-layered visualization arrays:
1. **Somas (3D)**: Label layer displaying rasterized ellipsoidal or spherical somas.
2. **Branches (3D, Raw)**: Label layer depicting raw branch arborizations.
3. **Bridges (3D, Connectors)**: Highlighted in **yellow**, displaying voxels added by the 3D distance transform bridging algorithm.
4. **Full Connected Cells (3D)**: Combined label layer displaying unified single-cell geometries.
5. **Projected 2D MIP Masks**: Planar binary projections verifying 2D topology.
6. **Raw 3D Vertices**: Points layer displaying the original physical coordinate vertices overlaid on the voxel grid.

---

## 12. Summary Table of Methodological Hyperparameters

| Parameter | CLI Flag | Default Value | Physical Units | Methodological Rationale |
| :--- | :--- | :--- | :--- | :--- |
| **Border Margin** | `--border-margin` | `2.0` | Microns ($\mu\text{m}$) | Exclusion buffer to remove truncated cells near acquisition volume boundaries. |
| **Voxel Pitch** | `--mask-voxel-size` | `1.0` (or `0.432`) | Microns ($\mu\text{m}$) | Spatial sampling resolution for discrete boolean lattice rasterization. |
| **Soma Match Radius** | `--soma-match-radius` | `8.0` | Microns ($\mu\text{m}$) | Maximum permissible Euclidean distance pairing a filament root to a surface centroid. |
| **Soma Source** | `--soma-source` | `"surfaces"` | Categorical | Selects between reconstructed surface ellipsoids (`"surfaces"`) or root spheres (`"filaments"`). |
| **Crop Padding** | `--padding` | `5` | Pixels | Background border added around tight cell bounding boxes during cropping. |
| **Pad Margin** | `--margin` | `5` | Pixels | Safety border added to $(H_{\max}, W_{\max})$ during cohort-wide dimension standardization. |
| **3D Connectivity** | Fixed in code | `26-connected` | Structuring Element | Full 3D neighborhood ($3\times3\times3$) for component evaluation and EDT bridging. |
| **2D Connectivity** | Fixed in code | `8-connected` | Structuring Element | Planar neighborhood ($3\times3$) for Maximum Intensity Projection topological continuity. |
| **Compression** | Fixed in code | `Zlib level 9` | Lossless | Compression applied to single-channel 8-bit binary TIFFs (`tifffile`). |

---

## 13. Ready-to-Use Manuscript Methods Text

The text below can be copied directly into the **Methods** section of your research article:

> ### Morphological Reconstruction and Single-Cell Segmentation Pipeline
> Individual cell morphologies were reconstructed from 3D volumetric confocal/multiphoton microscopy datasets stored in Bitplane Imaris 5.0 format (`.ims`, HDF5 container) using an automated, high-throughput computational pipeline developed in Python (leveraging `h5py`, `NumPy`, `SciPy`, and `tifffile`).
>
> #### Field-of-View Border Filtering
> For each acquisition volume, physical spatial extents ($[X_{\min}, X_{\max}], [Y_{\min}, Y_{\max}], [Z_{\min}, Z_{\max}]$) and filament graph tables (vertices, edges, and root coordinates) were extracted. To eliminate boundary-truncation artifacts, cells whose bounding limits or arbor vertices were located within $2.0\,\mu\text{m}$ of the acquisition boundary were excluded from analysis.
>
> #### Soma-Filament Association and Volumetric Reconstruction
> Retained filament trees were associated with their corresponding soma bodies. Filament root coordinates were paired with independently reconstructed Imaris surface centroids using a nearest-neighbor Euclidean distance search with an acceptance threshold of $8.0\,\mu\text{m}$. Matched somas were voxelized as solid 3D ellipsoids parameterized by their principal semi-axes ($R_x, R_y, R_z$). Unmatched filaments were modeled with spherical somas centered at the root vertex with the tracked root radius.
>
> #### Individualized 3D Rasterization and Discontinuity Resolution
> To prevent label collision and morphological cross-talk in dense tissue fields, each cell was individualized and rasterized into an independent discrete volume at an isotropic voxel pitch ($1.0\,\mu\text{m}$ or acquisition resolution $0.432\,\mu\text{m}$). Continuous branch arborizations were rendered by 3D linear line rasterization across all graph edges. Optical and tracing discontinuities were resolved using an iterative soma-anchored 3D Euclidean Distance Transform (EDT) under 26-connectivity: isolated branch fragments were sequentially bridged to their nearest neighbor on the soma-connected arbor via 3D line interpolation until a single topologically unified cell mask (component count = 1) was achieved.
>
> #### Planar Projection, Bounding Box Extraction, and Cohort Standardization
> Unified 3D masks were projected along the Z-axis via Maximum Intensity Projection (MIP), and 2D continuity was validated under 8-connectivity. Individual cell projections were cropped to their tight bounding boxes with a 5-pixel margin. To prepare images for quantitative morphometrics and deep learning architectures without altering native biological scale, the entire cohort was scanned to determine global maximum dimensions ($H_{\max}, W_{\max}$). Each cell was symmetrically zero-padded to uniform dimensions ($H_{\max} + 10\,\text{px}, W_{\max} + 10\,\text{px}$), maintaining centroid centering, native pixel pitch, and zero interpolation distortion. All final masks were exported as single-channel, lossless 8-bit binary TIFF images (values 0 and 255).
