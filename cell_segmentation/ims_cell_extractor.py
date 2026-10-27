from __future__ import annotations

import argparse
from pathlib import Path

import h5py

from utils import create_filament_dictionary  # type: ignore[import-not-found]
from utils import export_binary_cell_shapes  # type: ignore[import-not-found]
from utils import find_scene_content_group  # type: ignore[import-not-found]
from utils import iter_scene_objects  # type: ignore[import-not-found]
from utils import plot_3d_positions  # type: ignore[import-not-found]
from utils import print_scene_objects  # type: ignore[import-not-found]
from utils import read_filaments  # type: ignore[import-not-found]
from utils import read_surfaces  # type: ignore[import-not-found]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Inspect Imaris .ims files: list scene objects, read filament/surface objects, "
            "build filtered filament dictionaries, and export binary cell shapes."
        )
    )
    parser.add_argument("--ims-file", type=Path, default=None)
    parser.add_argument("--list-objects", action="store_true")
    parser.add_argument("--plot-3d", action="store_true")
    parser.add_argument("--read-filaments", action="store_true")
    parser.add_argument("--filament-object-index", "--filament-index", dest="filament_index", type=int, default=None)
    parser.add_argument("--read-surfaces", action="store_true")
    parser.add_argument("--surface-object-index", "--surface-index", dest="surface_index", type=int, default=None)
    parser.add_argument("--skip-plot-creation", action="store_true")
    parser.add_argument("--build-filament-dictionary", action="store_true")
    parser.add_argument("--border-margin", type=float, default=2.0)
    parser.add_argument("--debug-plot-random-filaments", action="store_true")
    parser.add_argument("--debug-random-count", type=int, default=10)
    parser.add_argument("--debug-plot-eliminated-filaments", action="store_true")
    parser.add_argument("--export-binary-cell-shapes", action="store_true")
    parser.add_argument("--soma-source", choices=("surfaces", "filaments"), default="surfaces")
    parser.add_argument("--soma-match-radius", type=float, default=8.0)
    parser.add_argument("--mask-voxel-size", type=float, default=1.0)
    parser.add_argument("--save-3d-mask", action="store_true")
    parser.add_argument("--save-bridge-mask", action="store_true")
    parser.add_argument("--save-mip-mask", action="store_true")
    parser.add_argument("--debug-plot-matching", action="store_true")
    parser.add_argument("--debug-plot-cell-overlays", action="store_true")
    parser.add_argument("--debug-cell-count", type=int, default=10)
    return parser


def validate_args(args: argparse.Namespace) -> None:
    if args.read_filaments and args.filament_index is None:
        raise ValueError("--read-filaments requires --filament-object-index")
    if args.read_surfaces and args.surface_index is None:
        raise ValueError("--read-surfaces requires --surface-object-index")
    if args.build_filament_dictionary and args.filament_index is None:
        raise ValueError("--build-filament-dictionary requires --filament-object-index")
    if args.export_binary_cell_shapes and args.filament_index is None:
        raise ValueError("--export-binary-cell-shapes requires --filament-object-index")
    if args.export_binary_cell_shapes and args.soma_source == "surfaces" and args.surface_index is None:
        raise ValueError("--soma-source surfaces requires --surface-object-index")


def resolve_ims_path(args: argparse.Namespace) -> Path:
    ims_input = args.ims_file
    if ims_input is None:
        prompt_value = input("Enter full path to .ims image: ").strip()
        if not prompt_value:
            raise ValueError("Full .ims path is required")
        ims_input = Path(prompt_value)

    ims_path = ims_input.expanduser().resolve()
    if ims_path.suffix.lower() != ".ims":
        raise ValueError(f"Expected a .ims file path, got: {ims_path}")
    if not ims_path.exists():
        raise FileNotFoundError(f".ims file not found: {ims_path}")
    return ims_path


def main() -> None:
    args = build_parser().parse_args()
    validate_args(args)

    ims_path = resolve_ims_path(args)
    print(f"Using .ims file: {ims_path}")

    with h5py.File(ims_path, "r") as h5f:
        objects = list(iter_scene_objects(find_scene_content_group(h5f)))

    if args.list_objects:
        print_scene_objects(objects, ims_path=ims_path)

    if args.plot_3d and not args.skip_plot_creation:
        plot_3d_positions(objects, ims_path=ims_path, title=f"Object positions - {ims_path.name}")

    if args.read_filaments and not args.skip_plot_creation:
        with h5py.File(ims_path, "r") as h5f:
            read_filaments(h5f, ims_path=ims_path, filament_index=int(args.filament_index))

    if args.read_surfaces and not args.skip_plot_creation:
        with h5py.File(ims_path, "r") as h5f:
            read_surfaces(h5f, ims_path=ims_path, surface_index=int(args.surface_index))

    if args.build_filament_dictionary:
        with h5py.File(ims_path, "r") as h5f:
            create_filament_dictionary(
                h5f,
                ims_path=ims_path,
                filament_index=int(args.filament_index),
                border_margin=float(args.border_margin),
                debug_plot_random=bool(args.debug_plot_random_filaments),
                debug_random_count=int(args.debug_random_count),
                debug_plot_eliminated=bool(args.debug_plot_eliminated_filaments),
                skip_plot_creation=bool(args.skip_plot_creation),
            )

    if args.export_binary_cell_shapes:
        with h5py.File(ims_path, "r") as h5f:
            export_binary_cell_shapes(
                h5f=h5f,
                ims_path=ims_path,
                filament_index=int(args.filament_index),
                soma_source=str(args.soma_source),
                border_margin=float(args.border_margin),
                mask_voxel_size=float(args.mask_voxel_size),
                soma_match_radius=float(args.soma_match_radius),
                surface_index=None if args.surface_index is None else int(args.surface_index),
                debug_plot_random_filaments=bool(args.debug_plot_random_filaments),
                debug_random_count=int(args.debug_random_count),
                debug_plot_eliminated_filaments=bool(args.debug_plot_eliminated_filaments),
                save_3d_mask=bool(args.save_3d_mask),
                save_bridge_mask=bool(args.save_bridge_mask),
                save_mip_mask=bool(args.save_mip_mask),
                debug_plot_matching=bool(args.debug_plot_matching),
                debug_plot_cell_overlays=bool(args.debug_plot_cell_overlays),
                debug_cell_count=int(args.debug_cell_count),
                skip_plot_creation=bool(args.skip_plot_creation),
            )


if __name__ == "__main__":
    main()
