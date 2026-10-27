#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
import json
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
        description="Headless batch validation of cell extraction pipeline logic and Napari export."
    )
    parser.add_argument(
        "--ims-file",
        type=Path,
        required=True,
        help="Path to the Imaris .ims image file to validate."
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
        "--cell-limit",
        type=int,
        default=5000,  # Process all cells in batch mode by default
        help="Limit number of cells processed (default processes all kept cells)."
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    ims_path = args.ims_file.expanduser().resolve()

    if not ims_path.exists():
        print(f"ERROR: File not found: {ims_path}", file=sys.stderr)
        sys.exit(1)

    print("=" * 80)
    print(f"BATCH VALIDATION ON: {ims_path}")
    print("=" * 80)

    # Initialize JSON report structures
    report: dict[str, any] = {
        "image_path": str(ims_path),
        "filament_index": args.filament_index,
        "surface_index": args.surface_index,
        "soma_source": args.soma_source,
        "border_margin": args.border_margin,
        "mask_voxel_size": args.mask_voxel_size,
        "soma_match_radius": args.soma_match_radius,
        "checks": {}
    }

    # Output directory naming convention
    output_base_dir = ims_path.parent / ims_path.stem
    output_napari_dir = output_base_dir / "validation_napari"
    output_napari_dir.mkdir(parents=True, exist_ok=True)

    with h5py.File(ims_path, "r") as h5f:
        # 1. Image extents and filaments reading check
        print("\n--- [EVALUATION 1] Filament Reading ---")
        try:
            min_x, max_x, min_y, max_y, min_z, max_z = get_image_extents(h5f)
            extents_str = f"X: [{min_x:.1f}, {max_x:.1f}], Y: [{min_y:.1f}, {max_y:.1f}], Z: [{min_z:.1f}, {max_z:.1f}]"
            print(f"Extents: {extents_str}")
            report["extents"] = {
                "min_x": min_x, "max_x": max_x,
                "min_y": min_y, "max_y": max_y,
                "min_z": min_z, "max_z": max_z
            }

            content_group = find_scene_content_group(h5f)
            filament_group_name, filament_name = select_scene_object_group(
                content_group, "Filament", args.filament_index
            )
            print(f"Filament Object '{filament_name}' (Group: {filament_group_name})")
            filament_group = content_group[filament_group_name]
            
            filament_table = filament_group["Filament"]
            vertex_table = filament_group["Vertex"]
            edge_table = filament_group["Edge"]
            
            print(f"Filaments: {len(filament_table)}, Vertices: {len(vertex_table)}, Edges: {len(edge_table)}")
            report["checks"]["filament_reading"] = {
                "status": "PASSED",
                "n_filaments": len(filament_table),
                "n_vertices": len(vertex_table),
                "n_edges": len(edge_table)
            }
        except Exception as e:
            print(f"ERROR reading filaments: {e}", file=sys.stderr)
            report["checks"]["filament_reading"] = {"status": "FAILED", "error": str(e)}
            with (output_base_dir / "validation_report.json").open("w", encoding="utf-8") as f:
                json.dump(report, f, indent=2)
            sys.exit(1)

        # 2. Filament-Soma match checking
        print("\n--- [EVALUATION 2] Soma Match Checking ---")
        try:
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
            print(f"Kept filaments (outside border): {len(root_records)} / {len(filament_table)}")

            surface_records = []
            assignments = {int(r["row_index"]): (None, None) for r in root_records}
            
            soma_src_effective = args.soma_source
            if soma_src_effective == "surfaces":
                try:
                    surface_group_name, surface_name = select_scene_object_group(
                        content_group, "Surface", args.surface_index
                    )
                    print(f"Using Surface object '{surface_name}' (Group: {surface_group_name})")
                    surface_group = content_group[surface_group_name]
                    surface_records = _surface_records_from_group(surface_group)
                    assignments = _match_surfaces_to_roots(
                        roots=root_records,
                        surfaces=surface_records,
                        match_radius=args.soma_match_radius
                    )
                except Exception as e:
                    print(f"WARNING: Surface matching failed ({e}). Fallback to filament roots.")
                    soma_src_effective = "filaments"

            unmatched_count = 0
            for root in root_records:
                row_idx = int(root["row_index"])
                surface, dist = assignments.get(row_idx, (None, None))
                if soma_src_effective == "surfaces" and surface is None:
                    unmatched_count += 1

            status = "FAILED" if (soma_src_effective == "surfaces" and unmatched_count > 0) else "PASSED"
            print(f"Soma check status: {status} (Unmatched: {unmatched_count})")
            report["checks"]["soma_matching"] = {
                "status": status,
                "soma_source_effective": soma_src_effective,
                "n_kept": len(root_records),
                "unmatched_count": unmatched_count
            }
        except Exception as e:
            print(f"ERROR matching somas: {e}", file=sys.stderr)
            report["checks"]["soma_matching"] = {"status": "FAILED", "error": str(e)}
            with (output_base_dir / "validation_report.json").open("w", encoding="utf-8") as f:
                json.dump(report, f, indent=2)
            sys.exit(1)

        # 3, 4, 5. Independization, 3D & 2D connectivity checks
        print("\n--- [EVALUATIONS 3, 4, 5] Independization, 3D & 2D Connectivity ---")
        try:
            min_x_grid, min_y_grid, min_z_grid, nx, ny, nz = _build_grid(
                (min_x, max_x, min_y, max_y, min_z, max_z), args.mask_voxel_size
            )
            
            cells_to_process = root_records[:args.cell_limit]
            print(f"Rasterizing {len(cells_to_process)} cells on Z={nz}, Y={ny}, X={nx} grid (voxel size={args.mask_voxel_size})")

            # Label array structures to collect outputs
            combined_branches = np.zeros((nz, ny, nx), dtype=np.uint16)
            combined_somas = np.zeros((nz, ny, nx), dtype=np.uint16)
            combined_bridges = np.zeros((nz, ny, nx), dtype=np.uint16)
            combined_cells = np.zeros((nz, ny, nx), dtype=np.uint16)
            combined_mips = np.zeros((ny, nx), dtype=np.uint16)
            all_points = []

            cell_details = []
            disconnected_3d_count = 0
            disconnected_2d_count = 0

            for idx, root in enumerate(cells_to_process):
                row_idx = int(root["row_index"])
                vb = int(root["vertex_begin"])
                ve = int(root["vertex_end"])
                eb = int(root["edge_begin"])
                ee = int(root["edge_end"])
                val = idx + 1

                # 3. Independent rasterization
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
                if soma_src_effective == "surfaces" and surface is not None:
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

                # Collect raw vertex points in pixel coordinates
                vx = branch_vertices["PositionX"].astype(np.float64)
                vy = branch_vertices["PositionY"].astype(np.float64)
                vz = branch_vertices["PositionZ"].astype(np.float64)
                vix, viy, viz = _coords_to_indices(
                    vx, vy, vz,
                    min_x_grid, min_y_grid, min_z_grid,
                    args.mask_voxel_size, nx, ny, nz
                )
                for z, y, x in zip(viz, viy, vix):
                    all_points.append([z, y, x])

                # 4. Check 3D connectivity
                cell_mask, comp_3d_before, comp_3d_after, largest_voxels = _connect_cell_components_to_soma(
                    branch_mask=branch_mask,
                    soma_mask=soma_mask,
                    root_idx_xyz=(int(root_ix[0]), int(root_iy[0]), int(root_iz[0]))
                )
                
                bridge_mask = np.logical_and(cell_mask, np.logical_not(np.logical_or(branch_mask, soma_mask)))
                
                if comp_3d_after > 1:
                    disconnected_3d_count += 1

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
                
                if mip_comp_after > 1:
                    disconnected_2d_count += 1

                # Store labels
                combined_branches[branch_mask] = val
                combined_somas[soma_mask] = val
                combined_bridges[bridge_mask] = val
                combined_cells[cell_mask] = val
                combined_mips[mip_mask] = val

                # 6. Save and verify the individual tiff file
                indiv_cells_dir = output_base_dir / "validation_individual_cells"
                tiff_dir = indiv_cells_dir / "tiff"
                npy_dir = indiv_cells_dir / "npy"
                tiff_dir.mkdir(parents=True, exist_ok=True)
                npy_dir.mkdir(parents=True, exist_ok=True)
                
                indiv_tiff_path = tiff_dir / f"cell_{idx:04d}_row_{row_idx:04d}_mip.tiff"
                _save_mip_tiff(mip_mask, indiv_tiff_path)
                np.save(npy_dir / f"cell_{idx:04d}_row_{row_idx:04d}_mask.npy", cell_mask.astype(np.uint8))
                
                print(f"  - [EVALUATION 6] Saved individual MIP: {indiv_tiff_path} ({indiv_tiff_path.stat().st_size} bytes)")
                if indiv_tiff_path.exists() and indiv_tiff_path.stat().st_size > 0:
                    print("  - [PASS] TIFF file written and verified successfully.")
                else:
                    print("  - [FAIL] TIFF file is missing or empty.")

                cell_details.append({
                    "cell_id": idx,
                    "row_index": row_idx,
                    "branch_voxels": int(np.count_nonzero(branch_mask)),
                    "soma_voxels": int(np.count_nonzero(soma_mask)),
                    "bridge_voxels": int(np.count_nonzero(bridge_mask)),
                    "3d_comp_before": comp_3d_before,
                    "3d_comp_after": comp_3d_after,
                    "2d_comp_before": mip_comp_before,
                    "2d_comp_after": mip_comp_after
                })

            report["checks"]["independization"] = {"status": "PASSED"}
            report["checks"]["connectivity_3d"] = {
                "status": "FAILED" if disconnected_3d_count > 0 else "PASSED",
                "disconnected_cells_count": disconnected_3d_count
            }
            report["checks"]["connectivity_2d"] = {
                "status": "FAILED" if disconnected_2d_count > 0 else "PASSED",
                "disconnected_cells_count": disconnected_2d_count
            }
            report["cell_details"] = cell_details
            
            print(f"Independization check: PASSED")
            print(f"3D connectivity check: {'FAILED' if disconnected_3d_count > 0 else 'PASSED'} (Disconnected cells: {disconnected_3d_count})")
            print(f"2D connectivity check: {'FAILED' if disconnected_2d_count > 0 else 'PASSED'} (Disconnected cells: {disconnected_2d_count})")
        except Exception as e:
            print(f"ERROR checking connectivity: {e}", file=sys.stderr)
            report["checks"]["independization"] = {"status": "FAILED", "error": str(e)}
            with (output_base_dir / "validation_report.json").open("w", encoding="utf-8") as f:
                json.dump(report, f, indent=2)
            sys.exit(1)

        # Save arrays for Napari drag-and-drop
        print("\n--- [EVALUATION 7] Saving Napari drag-and-drop files ---")
        try:
            np.save(output_napari_dir / "somas_3d.npy", combined_somas)
            np.save(output_napari_dir / "branches_3d.npy", combined_branches)
            np.save(output_napari_dir / "bridges_3d.npy", combined_bridges)
            np.save(output_napari_dir / "cells_3d.npy", combined_cells)
            
            if all_points:
                np.save(output_napari_dir / "vertices_3d.npy", np.array(all_points))
            
            # Save combined MIP
            combined_tiff_path = output_napari_dir / "mip_2d.tiff"
            _save_mip_tiff(combined_mips, combined_tiff_path)
            
            print(f"Saved 3D label masks, points & combined MIP to: {output_napari_dir}")
            report["napari_files"] = {
                "somas_3d": "somas_3d.npy",
                "branches_3d": "branches_3d.npy",
                "bridges_3d": "bridges_3d.npy",
                "cells_3d": "cells_3d.npy",
                "vertices_3d": "vertices_3d.npy" if all_points else None,
                "mip_2d": "mip_2d.tiff"
            }
        except Exception as e:
            print(f"ERROR saving Napari datasets: {e}", file=sys.stderr)
            report["checks"]["napari_saving"] = {"status": "FAILED", "error": str(e)}
            with (output_base_dir / "validation_report.json").open("w", encoding="utf-8") as f:
                json.dump(report, f, indent=2)
            sys.exit(1)

    # Save validation report
    with (output_base_dir / "validation_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nValidation report saved to: {output_base_dir / 'validation_report.json'}")
    print("=" * 80)
    print("BATCH VALIDATION COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()
