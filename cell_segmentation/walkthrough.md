# Walkthrough: Pipeline Validation Script

A new script [validate_pipeline.py](file:///\\iss/pf-quant/pf-quant_icm/gabriel.jimenez/projects/benoit/scripts/cell_segmentation/validate_pipeline.py) has been created to validate the core logic inside [utils.py](file:///\\iss/pf-quant/pf-quant_icm/gabriel.jimenez/projects/benoit/scripts/cell_segmentation/utils.py) on a single `.ims` image file.

## Features

This script allows you to evaluate the key steps of the pipeline and verify the segmentation results:
1. **Filament Reading Correctness**: Confirms that raw filaments, vertices, and edges are loaded correctly from the HDF5 structure using `h5py`.
2. **Soma Presence Verification**: Checks whether each filament successfully matches a soma surface (with `soma_source="surfaces"`) or generates a soma sphere at the root (with `soma_source="filaments"`).
3. **Independent Rasterization**: Verifies that each filament is processed independently, rasterizing its own branch and soma masks.
4. **3D Connectivity**: Evaluates the number of connected components in the raw cell mask and checks whether the bridging logic in `utils.py` merges them into a single connected component.
5. **2D Projection & Connectivity**: Evaluates Z projection (MIP) and verifies that the 2D connectivity step successfully connects any isolated projected structures in the MIP image.
6. **TIFF File Generation**: Saves the 2D projected mask to a compact, single-channel binary TIFF file and verifies its validity.
7. **Napari Projection**: Integrates with Napari to visualize the 3D structures, raw vertices, soma ellipsoid/sphere, the added bridge voxels, and the 2D MIP projection in interactive layers.

## CLI Usage

Since command execution is restricted in this environment, you can run the script manually with the following command:

```bash
# Navigate to the cell segmentation directory
cd /iss/pf-quant/pf-quant_icm/gabriel.jimenez/projects/benoit/scripts/cell_segmentation

# Run the validation script on a single .ims image
python validate_pipeline.py --ims-file "/path/to/image.ims" --show-napari
```

### Options

- `--ims-file` (Required): Path to your `.ims` file.
- `--filament-index` (Default: `0`): Index of the Filament object in the scene content.
- `--surface-index` (Default: `0`): Index of the Surface object in the scene content (for matching somas).
- `--soma-source` (Default: `"surfaces"`): Select `"surfaces"` to match filament roots to Surface objects, or `"filaments"` to use the root vertex coordinates and radius as the soma.
- `--border-margin` (Default: `2.0`): Margin in units to filter out border-touching cells.
- `--mask-voxel-size` (Default: `1.0`): Size of the voxel in mask units.
- `--soma-match-radius` (Default: `8.0`): Max search radius in units to match filament root to a surface center.
- `--cell-limit` (Default: `5`): Maximum number of kept filaments to process (to avoid excessive processing/visualization overhead).
- `--show-napari`: Enables the interactive Napari visualization.

## Visualizing in Napari

When running with `--show-napari`, the script launches Napari and creates the following layers for the processed cells:

1. **Somas (3D)**: Labels layer showing the rasterized somas.
2. **Branches (3D, Raw)**: Labels layer showing the raw rasterized branch paths of each cell.
3. **Bridges (3D, Connectors)**: Highlighted in **yellow**, showing the voxels added by the 3D connection algorithm to bridge disconnected branches.
4. **Full Connected Cells (3D)**: Combined labels layer showing the fully connected cell mask.
5. **Projected 2D MIP Masks**: 2D labels layer showing the Z projection with 2D bridging applied.
6. **Raw 3D Vertices**: Points layer showing the raw physical vertices from the Imaris dataset overlaid on the grids.
