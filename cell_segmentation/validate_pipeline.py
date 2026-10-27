#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path
import h5py
import numpy as np

# Ensure this script's directory is in python path for imports
script_dir = Path(__file__).resolve().parent
if str(script_dir) not in sys.path:
    sys.path.insert(0, str(script_dir))

import utils
from utils import (
    find_scene_content_group,
    select_scene_object_group,
    get_image_extents,
    _filament_root_records,
    _surface_records_from_group,
    _match_surfaces_to_roots,
    _rasterize_filament_graph,
    _add_ellipsoid_to_mask,
    _add_sphere_to_mask,
    _connect_cell_components_to_soma,
    _connect_mip_components_to_anchor,
    _save_mip_tiff,
    _coords_to_indices,
    _build_grid,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate cell extraction pipeline logic and visualize in Napari."
    )
    parser.add_argument(
        "--ims-file",
        type=Path,
        required=True,
        help="Path to the Imaris .ims image file to use for validation."
    )
    parser.add_argument(
        "--filament-index",
        type=int,
        default=0,
        help="Index of the Filament object in the scene."
    )
    parser.add_argument(
        "--surface-index",
        type=int,
        default=0,
        help="Index of the Surface object in the scene (for soma matching)."
    )
    parser.add_argument(
        "--soma-source",
        choices=("surfaces", "filaments"),
        default="surfaces",
        help="Source of somas (surfaces matched from surface index, or filaments root sphere)."
    )
    parser.add_argument(
        "--border-margin",
        type=float,
        default=2.0,
        help="Margin around boundaries to filter out boundary-touching filaments."
    )
    parser.add_argument(
        "--mask-voxel-size",
        type=float,
        default=1.0,
        help="Size of voxel in mask units."
    )
    parser.add_argument(
        "--soma-match-radius",
        type=float,
        default=8.0,
        help="Maximum distance to match filament root to a surface center."
    )
    parser.add_argument(
        "--show-napari",
        action="store_true",
        help="Launch Napari for interactive 3D and 2D visualization."
    )
    parser.add_argument(
        "--cell-limit",
        type=int,
        default=5,
        help="Limit number of cells processed/displayed in validation to avoid overhead."
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    ims_path = args.ims_file.expanduser().resolve()

    if not ims_path.exists():
        print(f"ERROR: File not found: {ims_path}", file=sys.stderr)
        sys.exit(1)

    print("=" * 80)
    print(f"STARTING VALIDATION ON: {ims_path}")
    print("=" * 80)

    # 1. Using 1 .ims image: check if filaments are being read correctly
    print("\n--- [EVALUATION 1] Filament Reading Correctness ---")
    with h5py.File(ims_path, "r") as h5f:
        try:
            min_x, max_x, min_y, max_y, min_z, max_z = get_image_extents(h5f)
            print(f"Extents loaded: X: [{min_x:.1f}, {max_x:.1f}], Y: [{min_y:.1f}, {max_y:.1f}], Z: [{min_z:.1f}, {max_z:.1f}]")
        except KeyError as e:
            print(f"ERROR reading extents: {e}")
            sys.exit(1)

        try:
            content_group = find_scene_content_group(h5f)
            filament_group_name, filament_name = select_scene_object_group(
                content_group, "Filament", args.filament_index
            )
            print(f"Successfully selected Filament index {args.filament_index}: '{filament_name}' (Group: {filament_group_name})")
            filament_group = content_group[filament_group_name]
            
            filament_table = filament_group["Filament"]
            vertex_table = filament_group["Vertex"]
            edge_table = filament_group["Edge"]
            
            print(f"Number of filaments in dataset table: {len(filament_table)}")
            print(f"Total vertices in vertex dataset: {len(vertex_table)}")
            print(f"Total edges in edge dataset: {len(edge_table)}")
            print("[SUCCESS] Reading filament structures is working correctly.")
        except Exception as e:
            print(f"[FAILED] Error reading filaments: {e}")
            sys.exit(1)

        # 2. Check if all filaments contain a soma
        print("\n--- [EVALUATION 2] Filament-Soma Match Verification ---")
        kept_dict = utils.create_filament_dictionary(
            h5f=h5f,
            ims_path=ims_path,
            filament_index=args.filament_index,
            border_margin=args.border_margin,
            debug_plot_random=False,
            debug_random_count=0,
            debug_plot_eliminated=False,
            skip_plot_creation=True
        )

        root_records = _filament_root_records(filament_group, kept_dict)
        print(f"Total kept filaments (outside border): {len(root_records)}")

        surface_records = []
        assignments = {int(r["row_index"]): (None, None) for r in root_records}
        if args.soma_source == "surfaces":
            try:
                surface_group_name, surface_name = select_scene_object_group(
                    content_group, "Surface", args.surface_index
                )
                print(f"Using Surface index {args.surface_index}: '{surface_name}' (Group: {surface_group_name}) for soma source.")
                surface_group = content_group[surface_group_name]
                surface_records = _surface_records_from_group(surface_group)
                print(f"Loaded {len(surface_records)} surface (soma) candidates.")
                
                assignments = _match_surfaces_to_roots(
                    roots=root_records,
                    surfaces=surface_records,
                    match_radius=args.soma_match_radius
                )
            except Exception as e:
                print(f"WARNING: Surface matching failed: {e}. Switching to filaments root source.")
                args.soma_source = "filaments"

        unmatched_count = 0
        for root in root_records:
            row_idx = int(root["row_index"])
            surface, dist = assignments.get(row_idx, (None, None))
            if args.soma_source == "surfaces":
                if surface is not None:
                    print(f"  - Filament {row_idx:04d}: Matched to soma Surface ID {surface['surface_id']} (Distance: {dist:.2f} units)")
                else:
                    print(f"  - WARNING: Filament {row_idx:04d}: UNMATCHED (No soma within radius {args.soma_match_radius})")
                    unmatched_count += 1
            else:
                print(f"  - Filament {row_idx:04d}: Associated to soma at root vertex (Radius: {root['root_radius']:.2f} units)")

        if args.soma_source == "surfaces" and unmatched_count > 0:
            print(f"[ALERT] {unmatched_count} filaments are missing a matched soma.")
        else:
            print("[SUCCESS] All filaments are correctly associated with a soma.")

        # 3, 4, 5. Independent rasterization, 3D and 2D connectivity checks
        print("\n--- [EVALUATIONS 3, 4, 5] Independization, 3D & 2D Connectivity Check ---")
        min_x_grid, min_y_grid, min_z_grid, nx, ny, nz = _build_grid(
            (min_x, max_x, min_y, max_y, min_z, max_z), args.mask_voxel_size
        )
        print(f"Creating mask grid of dimensions: Z={nz}, Y={ny}, X={nx} (Voxel size={args.mask_voxel_size})")

        cells_to_process = root_records[:args.cell_limit]
        print(f"Processing up to {len(cells_to_process)} cells for evaluation...")

        branch_masks_raw = []
        soma_masks = []
        cell_masks_connected = []
        bridge_masks = []
        mip_masks_connected = []

        for idx, root in enumerate(cells_to_process):
            row_idx = int(root["row_index"])
            vb = int(root["vertex_begin"])
            ve = int(root["vertex_end"])
            eb = int(root["edge_begin"])
            ee = int(root["edge_end"])

            # 3. Rasterize filament independently
            branch_vertices = vertex_table[vb:ve]
            branch_edges = edge_table[eb:ee]
            
            branch_mask = _rasterize_filament_graph(
                vertices=branch_vertices,
                edges=branch_edges,
                vertex_begin=vb,
                vertex_end=ve,
                min_x=min_x_grid,
                min_y=min_y_grid,
                min_z=min_z_grid,
                voxel_size=args.mask_voxel_size,
                nx=nx,
                ny=ny,
                nz=nz
            )
            
            soma_mask = np.zeros_like(branch_mask)
            rx, ry, rz = root["root"]
            root_ix, root_iy, root_iz = _coords_to_indices(
                np.array([float(rx)], dtype=np.float64),
                np.array([float(ry)], dtype=np.float64),
                np.array([float(rz)], dtype=np.float64),
                min_x_grid,
                min_y_grid,
                min_z_grid,
                args.mask_voxel_size,
                nx,
                ny,
                nz
            )
            
            surface, dist = assignments.get(row_idx, (None, None))
            if args.soma_source == "surfaces" and surface is not None:
                _add_ellipsoid_to_mask(
                    mask=soma_mask,
                    center=surface["center"],
                    radii=surface["radii"],
                    min_x=min_x_grid,
                    min_y=min_y_grid,
                    min_z=min_z_grid,
                    voxel_size=args.mask_voxel_size
                )
            else:
                _add_sphere_to_mask(
                    mask=soma_mask,
                    center=root["root"],
                    radius=float(root["root_radius"]),
                    min_x=min_x_grid,
                    min_y=min_y_grid,
                    min_z=min_z_grid,
                    voxel_size=args.mask_voxel_size
                )

            branch_masks_raw.append(branch_mask)
            soma_masks.append(soma_mask)

            print(f"\n[Cell {idx}] Filament Row {row_idx}:")
            print(f"  - Independent: branch voxels={np.count_nonzero(branch_mask)}, soma voxels={np.count_nonzero(soma_mask)}")

            # 4. Check 3D connectivity
            cell_mask, comp_3d_before, comp_3d_after, largest_voxels = _connect_cell_components_to_soma(
                branch_mask=branch_mask,
                soma_mask=soma_mask,
                root_idx_xyz=(int(root_ix[0]), int(root_iy[0]), int(root_iz[0]))
            )
            cell_masks_connected.append(cell_mask)

            bridge_mask = np.logical_and(cell_mask, np.logical_not(np.logical_or(branch_mask, soma_mask)))
            bridge_masks.append(bridge_mask)

            print(f"  - 3D Connected Components: BEFORE bridging = {comp_3d_before}, AFTER bridging = {comp_3d_after}")
            print(f"  - Bridges added: {np.count_nonzero(bridge_mask)} voxels")
            if comp_3d_after == 1:
                print("  - [PASS] Branches in 3D are connected to the soma.")
            else:
                print(f"  - [FAIL] Remaining disconnected 3D components: {comp_3d_after}")

            # 5. Project each branch into 2D and connect MIP
            mip_mask_raw = np.max(cell_mask, axis=0)
            
            soma_xy = np.max(soma_mask, axis=0)
            if np.any(soma_xy):
                syx = np.argwhere(soma_xy)
                anchor_yx = np.rint(syx.mean(axis=0)).astype(np.int64)
                anchor_xy = (int(anchor_yx[1]), int(anchor_yx[0]))
            else:
                anchor_xy = (int(root_ix[0]), int(root_iy[0]))

            mip_mask, mip_comp_before, mip_comp_after = _connect_mip_components_to_anchor(
                mip_mask_raw, anchor_xy
            )
            mip_masks_connected.append(mip_mask)

            print(f"  - 2D MIP: Removing Z component projection.")
            print(f"  - 2D Connected Components: BEFORE bridging = {mip_comp_before}, AFTER bridging = {mip_comp_after}")
            if mip_comp_after <= 1:
                print("  - [PASS] 2D MIP representation is fully connected.")
            else:
                print(f"  - [FAIL] 2D MIP representation has disconnected parts: {mip_comp_after}")

            # 6. Save and verify the tiff file
            print("\n--- [EVALUATION 6] TIFF File Saving Verification ---")
            output_base_dir = ims_path.parent / ims_path.stem
            indiv_cells_dir = output_base_dir / "validation_individual_cells"
            
            tiff_dir = indiv_cells_dir / "tiff"
            npy_dir = indiv_cells_dir / "npy"
            tiff_dir.mkdir(parents=True, exist_ok=True)
            npy_dir.mkdir(parents=True, exist_ok=True)
            
            tiff_path = tiff_dir / f"cell_{idx:04d}_row_{row_idx:04d}_mip.tiff"
            _save_mip_tiff(mip_mask, tiff_path)
            np.save(npy_dir / f"cell_{idx:04d}_row_{row_idx:04d}_mask.npy", cell_mask.astype(np.uint8))
            
            if tiff_path.exists() and tiff_path.stat().st_size > 0:
                print(f"  - Saved individual MIP: {tiff_path} ({tiff_path.stat().st_size} bytes)")
                print("  - [PASS] TIFF file written and verified successfully.")
            else:
                print("  - [FAIL] TIFF file is missing or empty.")

        # 7. Optionally show in Napari
        if args.show_napari:
            try:
                import napari
            except ImportError:
                print("\n[VISUALIZATION] napari is not installed in the current environment. Unable to show visualization.")
                sys.exit(0)

            print("\n--- [EVALUATION 7] Projecting into Napari ---")
            viewer = napari.Viewer()

            # Merge masks to display in a clean way in Napari using single layer label identifiers
            combined_branches = np.zeros((nz, ny, nx), dtype=np.uint16)
            combined_somas = np.zeros((nz, ny, nx), dtype=np.uint16)
            combined_bridges = np.zeros((nz, ny, nx), dtype=np.uint16)
            combined_cells = np.zeros((nz, ny, nx), dtype=np.uint16)
            combined_mips = np.zeros((ny, nx), dtype=np.uint16)

            for i in range(len(cells_to_process)):
                val = i + 1
                combined_branches[branch_masks_raw[i]] = val
                combined_somas[soma_masks[i]] = val
                combined_bridges[bridge_masks[i]] = val
                combined_cells[cell_masks_connected[i]] = val
                combined_mips[mip_masks_connected[i]] = val

            # Add layers to napari
            viewer.add_labels(combined_somas, name="Somas (3D)", opacity=0.7)
            viewer.add_labels(combined_branches, name="Branches (3D, Raw)", opacity=0.5)
            viewer.add_labels(combined_bridges, name="Bridges (3D, Connectors)", opacity=0.8, colormap={None: "transparent", **{i+1: "yellow" for i in range(len(cells_to_process))}})
            viewer.add_labels(combined_cells, name="Full Connected Cells (3D)", opacity=0.6)
            viewer.add_labels(combined_mips, name="Projected 2D MIP Masks", opacity=0.7)

            # Add Raw 3D points
            all_points = []
            for i, root in enumerate(cells_to_process):
                vb = int(root["vertex_begin"])
                ve = int(root["vertex_end"])
                vertices = vertex_table[vb:ve]
                vx = vertices["PositionX"].astype(np.float64)
                vy = vertices["PositionY"].astype(np.float64)
                vz = vertices["PositionZ"].astype(np.float64)
                vix, viy, viz = _coords_to_indices(
                    vx, vy, vz,
                    min_x_grid, min_y_grid, min_z_grid,
                    args.mask_voxel_size, nx, ny, nz
                )
                for z, y, x in zip(viz, viy, vix):
                    all_points.append([z, y, x])

            if all_points:
                viewer.add_points(
                    np.array(all_points),
                    name="Raw 3D Vertices",
                    size=2,
                    face_color="cyan"
                )

            print("[VISUALIZATION] Napari viewer running successfully. Close Napari window to exit.")
            napari.run()


if __name__ == "__main__":
    main()
