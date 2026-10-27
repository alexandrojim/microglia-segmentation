from __future__ import annotations

import csv
import json
import random
import re
from pathlib import Path
from typing import Any
from typing import Iterable
from typing import Optional

import h5py
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage
import tifffile


def _as_text(raw: Any, default: str = "") -> str:
	if raw is None:
		return default
	if isinstance(raw, np.ndarray):
		if raw.dtype.kind == "S" and raw.ndim == 1:
			try:
				joined = b"".join(raw.tolist())
				return joined.decode("utf-8", errors="replace")
			except Exception:
				pass
		if raw.shape == ():
			try:
				return _as_text(raw.item(), default=default)
			except Exception:
				return default
		if raw.size > 0:
			return _as_text(raw.flat[0], default=default)
		return default
	if isinstance(raw, str):
		return raw
	if isinstance(raw, bytes):
		return raw.decode("utf-8", errors="replace")
	if isinstance(raw, (list, tuple)):
		if not raw:
			return default
		return _as_text(raw[0], default=default)

	shape = getattr(raw, "shape", None)
	ndim = getattr(raw, "ndim", None)
	if shape == () or ndim == 0:
		try:
			return _as_text(raw.item(), default=default)
		except Exception:
			return default
	try:
		if len(raw) > 0:
			return _as_text(raw[0], default=default)
	except Exception:
		pass
	return default


def _as_float_attr(raw: Any, default: float) -> float:
	text = _as_text(raw, default="").strip()
	if not text:
		return default
	try:
		return float(text)
	except ValueError:
		return default


def _safe_float_field(row: Any, field: str, default: float = 0.0) -> float:
	names = getattr(getattr(row, "dtype", None), "names", ())
	if names is None or field not in names:
		return default
	try:
		return float(row[field])
	except Exception:
		return default


def extract_name_from_description(description: str) -> str | None:
	start_tag = "<Name>"
	end_tag = "</Name>"
	if start_tag in description and end_tag in description:
		try:
			return description.split(start_tag, 1)[1].split(end_tag, 1)[0].strip()
		except Exception:
			return None
	return None


def infer_object_type(attrs: Any, group_name: str) -> str:
	declared_type = _as_text(attrs.get("Type"), default="").strip()
	if declared_type:
		return declared_type

	creation_parameters = _as_text(attrs.get("CreationParameters"), default="")
	if "bpFilament" in creation_parameters:
		return "Filament"
	if "bpSurfaces" in creation_parameters or "bpSurface" in creation_parameters:
		return "Surface"
	if "bpSpots" in creation_parameters or "bpSpot" in creation_parameters:
		return "Spot"

	group_lower = group_name.lower()
	if "filament" in group_lower:
		return "Filament"
	if "surface" in group_lower:
		return "Surface"
	if "spot" in group_lower:
		return "Spot"

	return "Unknown"


def _index_label_for_type(object_type: str) -> str:
	type_lower = object_type.lower()
	if type_lower == "filament":
		return "filament_index"
	if type_lower == "surface":
		return "surface_index"
	if type_lower == "spot":
		return "spot_index"
	return "object_index"


def find_scene_content_group(h5f: h5py.File) -> h5py.Group:
	for scene_name in ("Scene8", "Scene"):
		scene_path = f"{scene_name}/Content"
		if scene_path in h5f:
			return h5f[scene_path]  # type: ignore[return-value]
	raise KeyError("No Scene8/Content or Scene/Content group found in the .ims file")


def iter_scene_objects(content_group: h5py.Group) -> Iterable[dict[str, Any]]:
	def _guess_filament_index(attrs: Any, group_name: str, object_name: str) -> int:
		for key in ("FilamentIndex", "filament_index", "ObjectIndex", "Index"):
			value = attrs.get(key)
			if value is None:
				continue
			text_value = _as_text(value, default="").strip()
			if text_value:
				try:
					return int(float(text_value))
				except ValueError:
					pass

		for candidate in (object_name, group_name):
			match = re.search(r"(\d+)$", candidate)
			if match:
				return int(match.group(1))

		return 0

	type_counters: dict[str, int] = {}
	for scene_index, item_id in enumerate(content_group.keys()):
		item = content_group[item_id]
		attrs = item.attrs

		raw_name = _as_text(attrs.get("Name"), default="No Name")
		object_type = infer_object_type(attrs, group_name=item_id)
		description = _as_text(attrs.get("Description"), default="")
		xml_name = extract_name_from_description(description)

		final_name = raw_name
		if "Unnamed" in raw_name and xml_name:
			final_name = xml_name

		group_name = item_id
		filament_index = _guess_filament_index(attrs, group_name, final_name)
		object_index = int(type_counters.get(object_type, 0))
		type_counters[object_type] = object_index + 1

		position_x = _as_text(attrs.get("PositionX"), default="")
		position_y = _as_text(attrs.get("PositionY"), default="")
		position_z = _as_text(attrs.get("PositionZ"), default="")

		yield {
			"id": item_id,
			"scene_index": scene_index,
			"group": group_name,
			"type": object_type,
			"object_index": object_index,
			"index_label": _index_label_for_type(object_type),
			"name": final_name,
			"filament_index": filament_index,
			"raw_name": raw_name,
			"xml_name": xml_name,
			"pos_x": position_x,
			"pos_y": position_y,
			"pos_z": position_z,
		}


def print_scene_objects(objects: list[dict[str, Any]], ims_path: Path) -> None:
	if not objects:
		print("No objects found in scene content.")
		return

	print(f"Scene objects in {ims_path}:")
	for idx, obj in enumerate(objects):
		scene_index = int(obj.get("scene_index", idx))
		index_label = str(obj.get("index_label", "object_index"))
		object_index = int(obj.get("object_index", 0))
		print(
			f"[{scene_index:03d}] "
			f"type={obj['type']:<8} "
			f"group={obj['group']} "
			f"name={obj['name']} "
			f"{index_label}={object_index}"
		)


def plot_3d_positions(objects: list[dict[str, Any]], ims_path: Path, title: str) -> None:
	xs: list[float] = []
	ys: list[float] = []
	zs: list[float] = []
	labels: list[str] = []

	for obj in objects:
		try:
			x = float(obj["pos_x"])
			y = float(obj["pos_y"])
			z = float(obj["pos_z"])
		except (TypeError, ValueError):
			continue
		xs.append(x)
		ys.append(y)
		zs.append(z)
		labels.append(str(obj["name"]))

	if not xs:
		print("No PositionX/PositionY/PositionZ attributes found to plot in 3D.")
		return

	output_dir = ims_path.parent / ims_path.stem
	output_dir.mkdir(parents=True, exist_ok=True)
	output_file = output_dir / "objects_3d_plot.png"

	fig = plt.figure(figsize=(10, 8))
	ax = fig.add_subplot(111, projection="3d")
	ax.scatter(xs, ys, zs, s=25, alpha=0.85)

	for x, y, z, label in zip(xs, ys, zs, labels):
		ax.text(x, y, z, label, fontsize=7)

	ax.set_title(title)
	ax.set_xlabel("X")
	ax.set_ylabel("Y")
	ax.set_zlabel("Z")
	plt.tight_layout()
	fig.savefig(output_file, dpi=300)
	plt.close(fig)
	print(f"3D plot saved to: {output_file}")


def select_scene_object_group(
	content_group: h5py.Group,
	object_type: str,
	object_index: int,
) -> tuple[str, str]:
	objects = list(iter_scene_objects(content_group))
	matches = [
		obj
		for obj in objects
		if obj["type"] == object_type and int(obj.get("object_index", -1)) == object_index
	]
	if not matches:
		available_type_indexes = [
			int(obj.get("object_index", -1))
			for obj in objects
			if obj["type"] == object_type
		]
		available_scene_indexes = [
			int(obj.get("scene_index", -1))
			for obj in objects
			if obj["type"] == object_type
		]
		index_label = _index_label_for_type(object_type)
		raise ValueError(
			f"No {object_type} object found with {index_label}={object_index}. "
			f"Available {object_type} {index_label} values: {available_type_indexes}. "
			f"Available {object_type} scene indexes: {available_scene_indexes}"
		)
	return str(matches[0]["group"]), str(matches[0]["name"])


def get_image_extents(h5f: h5py.File) -> tuple[float, float, float, float, float, float]:
	if "DataSetInfo/Image" not in h5f:
		raise KeyError("DataSetInfo/Image metadata not found in .ims file")
	image_info = h5f["DataSetInfo/Image"]
	attrs = image_info.attrs
	min_x = _as_float_attr(attrs.get("ExtMin0"), default=float("-inf"))
	max_x = _as_float_attr(attrs.get("ExtMax0"), default=float("inf"))
	min_y = _as_float_attr(attrs.get("ExtMin1"), default=float("-inf"))
	max_y = _as_float_attr(attrs.get("ExtMax1"), default=float("inf"))
	min_z = _as_float_attr(attrs.get("ExtMin2"), default=float("-inf"))
	max_z = _as_float_attr(attrs.get("ExtMax2"), default=float("inf"))
	return min_x, max_x, min_y, max_y, min_z, max_z


def is_close_to_border(
	vertices: np.ndarray,
	image_extents: tuple[float, float, float, float, float, float],
	margin: float,
) -> bool:
	min_x, max_x, min_y, max_y, min_z, max_z = image_extents
	x = vertices["PositionX"].astype(np.float64)
	y = vertices["PositionY"].astype(np.float64)
	z = vertices["PositionZ"].astype(np.float64)
	touch_x = np.any((x <= (min_x + margin)) | (x >= (max_x - margin)))
	touch_y = np.any((y <= (min_y + margin)) | (y >= (max_y - margin)))
	touch_z = np.any((z <= (min_z + margin)) | (z >= (max_z - margin)))
	return bool(touch_x or touch_y or touch_z)


def _plot_filament_rows_top_view(
	vertex_table: h5py.Dataset,
	edge_table: h5py.Dataset,
	filament_table: h5py.Dataset,
	row_indices: list[int],
	title: str,
	output_file: Path,
) -> None:
	fig, ax = plt.subplots(figsize=(10, 10))
	palette = plt.cm.tab20(np.linspace(0, 1, max(1, len(row_indices))))

	for color, row_idx in zip(palette, row_indices):
		row = filament_table[row_idx]
		vb = int(row["IndexVertexBegin"])
		ve = int(row["IndexVertexEnd"])
		eb = int(row["IndexEdgeBegin"])
		ee = int(row["IndexEdgeEnd"])
		if ve <= vb:
			continue
		vertices = vertex_table[vb:ve]
		edges = edge_table[eb:ee]
		x = vertices["PositionX"].astype(np.float64)
		y = vertices["PositionY"].astype(np.float64)
		for edge in edges:
			va = int(edge["VertexA"])
			vb_global = int(edge["VertexB"])
			if not (vb <= va < ve and vb <= vb_global < ve):
				continue
			ia = va - vb
			ib = vb_global - vb
			ax.plot([x[ia], x[ib]], [y[ia], y[ib]], color=color, linewidth=0.7, alpha=0.9)
		ax.scatter(x, y, s=0.7, color=color, alpha=0.7)

	ax.set_title(title)
	ax.axis("off")
	fig.tight_layout()
	fig.savefig(output_file, dpi=300, bbox_inches="tight", pad_inches=0)
	plt.close(fig)


def create_filament_dictionary(
	h5f: h5py.File,
	ims_path: Path,
	filament_index: int,
	border_margin: float,
	debug_plot_random: bool,
	debug_random_count: int,
	debug_plot_eliminated: bool,
	skip_plot_creation: bool,
) -> dict[int, dict[str, Any]]:
	content_group = find_scene_content_group(h5f)
	filament_group_name, filament_name = select_scene_object_group(
		content_group,
		object_type="Filament",
		object_index=filament_index,
	)
	filament_group = content_group[filament_group_name]

	if "Filament" not in filament_group or "Vertex" not in filament_group or "Edge" not in filament_group:
		raise KeyError(
			f"Filament group '{filament_group_name}' is missing Filament/Vertex/Edge datasets"
		)

	filament_table = filament_group["Filament"]
	vertex_table = filament_group["Vertex"]
	edge_table = filament_group["Edge"]
	image_extents = get_image_extents(h5f)

	kept_dict: dict[int, dict[str, Any]] = {}
	eliminated_dict: dict[int, dict[str, Any]] = {}

	for row_idx, row in enumerate(filament_table):
		vertex_begin = int(row["IndexVertexBegin"])
		vertex_end = int(row["IndexVertexEnd"])
		edge_begin = int(row["IndexEdgeBegin"])
		edge_end = int(row["IndexEdgeEnd"])
		if vertex_end <= vertex_begin:
			continue

		vertices = vertex_table[vertex_begin:vertex_end]
		touches_border = is_close_to_border(vertices, image_extents, margin=border_margin)

		entry = {
			"row_index": row_idx,
			"vertex_begin": vertex_begin,
			"vertex_end": vertex_end,
			"edge_begin": edge_begin,
			"edge_end": edge_end,
			"n_vertices": int(vertex_end - vertex_begin),
			"n_edges": int(edge_end - edge_begin),
			"touches_border": bool(touches_border),
		}

		if touches_border:
			eliminated_dict[row_idx] = entry
		else:
			kept_dict[row_idx] = entry

	output_dir = ims_path.parent / ims_path.stem
	output_dir.mkdir(parents=True, exist_ok=True)
	kept_json_path = output_dir / f"filament_object_{filament_index:03d}_dictionary.json"
	eliminated_json_path = output_dir / f"filament_object_{filament_index:03d}_eliminated.json"

	with kept_json_path.open("w", encoding="utf-8") as f_out:
		json.dump(kept_dict, f_out, indent=2)
	with eliminated_json_path.open("w", encoding="utf-8") as f_out:
		json.dump(eliminated_dict, f_out, indent=2)

	print(
		f"Filament dictionary built for object {filament_index} ({filament_name}): "
		f"{len(kept_dict)} kept, {len(eliminated_dict)} eliminated"
	)
	print(f"Kept dictionary saved to: {kept_json_path}")
	print(f"Eliminated dictionary saved to: {eliminated_json_path}")

	if skip_plot_creation:
		if debug_plot_random or debug_plot_eliminated:
			print("Skipping debug filament plots (--skip-plot-creation).")
		return kept_dict

	if debug_plot_random and kept_dict:
		count = max(1, min(int(debug_random_count), len(kept_dict)))
		sampled_rows = sorted(random.sample(list(kept_dict.keys()), count))
		random_plot_path = output_dir / f"filament_object_{filament_index:03d}_random_{count}_top_view.png"
		_plot_filament_rows_top_view(
			vertex_table=vertex_table,
			edge_table=edge_table,
			filament_table=filament_table,
			row_indices=sampled_rows,
			title=f"Random {count} filaments from object {filament_index}",
			output_file=random_plot_path,
		)
		print(f"Random debug plot saved to: {random_plot_path}")

	if debug_plot_eliminated and eliminated_dict:
		elim_rows = sorted(eliminated_dict.keys())
		eliminated_plot_path = output_dir / f"filament_object_{filament_index:03d}_eliminated_top_view.png"
		_plot_filament_rows_top_view(
			vertex_table=vertex_table,
			edge_table=edge_table,
			filament_table=filament_table,
			row_indices=elim_rows,
			title=f"Eliminated border filaments from object {filament_index}",
			output_file=eliminated_plot_path,
		)
		print(f"Eliminated debug plot saved to: {eliminated_plot_path}")

	return kept_dict


def _surface_records_from_group(surface_group: h5py.Group) -> list[dict[str, Any]]:
	if "SurfaceModelInfo" not in surface_group:
		return []
	info = surface_group["SurfaceModelInfo"]
	records: list[dict[str, Any]] = []
	for idx, row in enumerate(info):
		cx = _safe_float_field(row, "PositionX", 0.0)
		cy = _safe_float_field(row, "PositionY", 0.0)
		cz = _safe_float_field(row, "PositionZ", 0.0)
		rx = max(_safe_float_field(row, "EllipsoidAxisLengthX", 1.0), 1e-6)
		ry = max(_safe_float_field(row, "EllipsoidAxisLengthY", 1.0), 1e-6)
		rz = max(_safe_float_field(row, "EllipsoidAxisLengthZ", max(rx, ry)), 1e-6)
		volume = _safe_float_field(row, "Volume", (4.0 / 3.0) * np.pi * rx * ry * rz)
		records.append(
			{
				"surface_id": idx,
				"center": (cx, cy, cz),
				"radii": (rx, ry, rz),
				"volume": volume,
				"claimed": False,
			}
		)
	return records


def _filament_root_records(
	filament_group: h5py.Group,
	kept_dict: dict[int, dict[str, Any]],
) -> list[dict[str, Any]]:
	vertex_table = filament_group["Vertex"]
	records: list[dict[str, Any]] = []
	for row_idx, entry in sorted(kept_dict.items()):
		vb = int(entry["vertex_begin"])
		ve = int(entry["vertex_end"])
		eb = int(entry["edge_begin"])
		ee = int(entry["edge_end"])
		if ve <= vb:
			continue
		root = vertex_table[vb]
		radius = _safe_float_field(root, "Radius", 1.0)
		records.append(
			{
				"row_index": int(row_idx),
				"vertex_begin": vb,
				"vertex_end": ve,
				"edge_begin": eb,
				"edge_end": ee,
				"root": (
					float(root["PositionX"]),
					float(root["PositionY"]),
					float(root["PositionZ"]),
				),
				"root_radius": float(max(radius, 1e-6)),
				"border_flag": bool(entry.get("touches_border", False)),
			}
		)
	return records


def _build_grid(
	image_extents: tuple[float, float, float, float, float, float],
	voxel_size: float,
) -> tuple[float, float, float, int, int, int]:
	min_x, max_x, min_y, max_y, min_z, max_z = image_extents
	nx = max(1, int(np.ceil((max_x - min_x) / voxel_size)) + 1)
	ny = max(1, int(np.ceil((max_y - min_y) / voxel_size)) + 1)
	nz = max(1, int(np.ceil((max_z - min_z) / voxel_size)) + 1)
	return min_x, min_y, min_z, nx, ny, nz


def _coords_to_indices(
	x: np.ndarray,
	y: np.ndarray,
	z: np.ndarray,
	min_x: float,
	min_y: float,
	min_z: float,
	voxel_size: float,
	nx: int,
	ny: int,
	nz: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
	ix = np.clip(np.rint((x - min_x) / voxel_size).astype(np.int64), 0, nx - 1)
	iy = np.clip(np.rint((y - min_y) / voxel_size).astype(np.int64), 0, ny - 1)
	iz = np.clip(np.rint((z - min_z) / voxel_size).astype(np.int64), 0, nz - 1)
	return ix, iy, iz


def _draw_line_3d(
	mask: np.ndarray,
	p0: tuple[int, int, int],
	p1: tuple[int, int, int],
) -> None:
	"""Draw a 3D Bresenham-like line using interpolation in index space."""
	x0, y0, z0 = p0
	x1, y1, z1 = p1
	steps = int(max(abs(x1 - x0), abs(y1 - y0), abs(z1 - z0)))
	if steps == 0:
		nz, ny, nx = mask.shape
		if 0 <= z0 < nz and 0 <= y0 < ny and 0 <= x0 < nx:
			mask[z0, y0, x0] = True
		return

	t = np.linspace(0.0, 1.0, steps + 1)
	x = np.rint(x0 + (x1 - x0) * t).astype(np.int64)
	y = np.rint(y0 + (y1 - y0) * t).astype(np.int64)
	z = np.rint(z0 + (z1 - z0) * t).astype(np.int64)

	nz, ny, nx = mask.shape
	valid = (x >= 0) & (x < nx) & (y >= 0) & (y < ny) & (z >= 0) & (z < nz)
	mask[z[valid], y[valid], x[valid]] = True


def _draw_line_2d(
	mask: np.ndarray,
	p0: tuple[int, int],
	p1: tuple[int, int],
) -> None:
	"""Draw a 2D line using interpolation in index space."""
	x0, y0 = p0
	x1, y1 = p1
	steps = int(max(abs(x1 - x0), abs(y1 - y0)))
	if steps == 0:
		ny, nx = mask.shape
		if 0 <= y0 < ny and 0 <= x0 < nx:
			mask[y0, x0] = True
		return

	t = np.linspace(0.0, 1.0, steps + 1)
	x = np.rint(x0 + (x1 - x0) * t).astype(np.int64)
	y = np.rint(y0 + (y1 - y0) * t).astype(np.int64)

	ny, nx = mask.shape
	valid = (x >= 0) & (x < nx) & (y >= 0) & (y < ny)
	mask[y[valid], x[valid]] = True


def _rasterize_filament_graph(
	vertices: np.ndarray,
	edges: np.ndarray,
	vertex_begin: int,
	vertex_end: int,
	min_x: float,
	min_y: float,
	min_z: float,
	voxel_size: float,
	nx: int,
	ny: int,
	nz: int,
) -> np.ndarray:
	mask = np.zeros((nz, ny, nx), dtype=bool)
	if len(vertices) == 0:
		return mask
	x = vertices["PositionX"].astype(np.float64)
	y = vertices["PositionY"].astype(np.float64)
	z = vertices["PositionZ"].astype(np.float64)
	ix, iy, iz = _coords_to_indices(x, y, z, min_x, min_y, min_z, voxel_size, nx, ny, nz)
	mask[iz, iy, ix] = True

	for edge in edges:
		va = int(edge["VertexA"])
		vb = int(edge["VertexB"])
		if not (vertex_begin <= va < vertex_end and vertex_begin <= vb < vertex_end):
			continue
		ia = va - vertex_begin
		ib = vb - vertex_begin
		_draw_line_3d(
			mask,
			(int(ix[ia]), int(iy[ia]), int(iz[ia])),
			(int(ix[ib]), int(iy[ib]), int(iz[ib])),
		)
	return mask


def _connect_cell_components_to_soma(
	branch_mask: np.ndarray,
	soma_mask: np.ndarray,
	root_idx_xyz: tuple[int, int, int],
) -> tuple[np.ndarray, int, int, int]:
	"""Ensure every branch component has a path to soma via nearest connected filament path."""
	cell_mask = np.logical_or(branch_mask, soma_mask)
	if not np.any(cell_mask):
		return cell_mask, 0, 0, 0

	structure = np.ones((3, 3, 3), dtype=np.uint8)
	labels_before, n_before = ndimage.label(cell_mask, structure=structure)
	if n_before <= 1:
		largest = int(np.count_nonzero(cell_mask))
		return cell_mask, int(n_before), int(n_before), largest

	nz, ny, nx = branch_mask.shape
	if np.any(soma_mask):
		soma_vox = np.argwhere(soma_mask)
		anchor_zyx = np.rint(soma_vox.mean(axis=0)).astype(np.int64)
		connected_seed = soma_mask.copy()
	else:
		rx, ry, rz = root_idx_xyz
		anchor_zyx = np.array([rz, ry, rx], dtype=np.int64)
		connected_seed = np.zeros_like(branch_mask, dtype=bool)
		az = int(np.clip(anchor_zyx[0], 0, nz - 1))
		ay = int(np.clip(anchor_zyx[1], 0, ny - 1))
		ax = int(np.clip(anchor_zyx[2], 0, nx - 1))
		connected_seed[az, ay, ax] = True

	# Initialize connected set as everything already linked to soma/root.
	seed_union = np.logical_or(branch_mask, connected_seed)
	seed_labels, n_seed = ndimage.label(seed_union, structure=structure)
	if n_seed > 0:
		anchor_label = int(seed_labels[int(anchor_zyx[0]), int(anchor_zyx[1]), int(anchor_zyx[2])])
		if anchor_label > 0:
			connected = seed_labels == anchor_label
		else:
			connected = connected_seed.copy()
	else:
		connected = connected_seed.copy()

	remaining = np.logical_and(branch_mask, np.logical_not(connected))
	while np.any(remaining):
		remaining_labels, n_remaining = ndimage.label(remaining, structure=structure)
		if n_remaining <= 0:
			break

		# For each voxel, get nearest connected voxel.
		dist, nearest = ndimage.distance_transform_edt(
			np.logical_not(connected),
			return_indices=True,
		)

		best_label = -1
		best_distance = float("inf")
		best_from = (0, 0, 0)
		best_to = (0, 0, 0)

		for label in range(1, int(n_remaining) + 1):
			coords = np.argwhere(remaining_labels == label)
			if coords.size == 0:
				continue

			z = coords[:, 0]
			y = coords[:, 1]
			x = coords[:, 2]
			d = dist[z, y, x]
			min_idx = int(np.argmin(d))
			min_d = float(d[min_idx])
			if min_d >= best_distance:
				continue

			z0 = int(z[min_idx])
			y0 = int(y[min_idx])
			x0 = int(x[min_idx])
			zt = int(nearest[0, z0, y0, x0])
			yt = int(nearest[1, z0, y0, x0])
			xt = int(nearest[2, z0, y0, x0])

			best_label = int(label)
			best_distance = min_d
			best_from = (x0, y0, z0)
			best_to = (xt, yt, zt)

		if best_label <= 0:
			break

		# Connect closest disconnected component to currently connected set.
		_draw_line_3d(connected, best_from, best_to)
		connected |= (remaining_labels == best_label)

		remaining = np.logical_and(branch_mask, np.logical_not(connected))

	connected = np.logical_or(connected, soma_mask)

	labels_after, n_after = ndimage.label(connected, structure=structure)
	if n_after > 0:
		sizes_after = np.bincount(labels_after.ravel())
		largest_after = int(np.max(sizes_after[1:])) if sizes_after.size > 1 else int(np.count_nonzero(connected))
	else:
		largest_after = 0

	return connected, int(n_before), int(n_after), int(largest_after)


def _connect_mip_components_to_anchor(
	mip_mask: np.ndarray,
	anchor_xy: tuple[int, int],
) -> tuple[np.ndarray, int, int]:
	"""Ensure 2D MIP is connected to anchor by linking nearest components."""
	if not np.any(mip_mask):
		return mip_mask, 0, 0

	structure2d = np.ones((3, 3), dtype=np.uint8)
	labels_before, n_before = ndimage.label(mip_mask, structure=structure2d)
	if n_before <= 1:
		return mip_mask, int(n_before), int(n_before)

	ny, nx = mip_mask.shape
	ax, ay = anchor_xy
	ax = int(np.clip(ax, 0, nx - 1))
	ay = int(np.clip(ay, 0, ny - 1))

	connected = mip_mask.copy()
	if not connected[ay, ax]:
		connected[ay, ax] = True

	while True:
		labels, n_labels = ndimage.label(connected, structure=structure2d)
		if n_labels <= 1:
			break

		anchor_label = int(labels[ay, ax])
		if anchor_label <= 0:
			break

		connected_region = labels == anchor_label
		remaining = np.logical_and(connected, np.logical_not(connected_region))
		if not np.any(remaining):
			break

		dist, nearest = ndimage.distance_transform_edt(
			np.logical_not(connected_region),
			return_indices=True,
		)
		remaining_labels, n_remaining = ndimage.label(remaining, structure=structure2d)
		if n_remaining <= 0:
			break

		best_label = -1
		best_distance = float("inf")
		best_from = (0, 0)
		best_to = (0, 0)

		for label in range(1, int(n_remaining) + 1):
			coords = np.argwhere(remaining_labels == label)
			if coords.size == 0:
				continue
			y = coords[:, 0]
			x = coords[:, 1]
			d = dist[y, x]
			min_idx = int(np.argmin(d))
			min_d = float(d[min_idx])
			if min_d >= best_distance:
				continue

			y0 = int(y[min_idx])
			x0 = int(x[min_idx])
			yt = int(nearest[0, y0, x0])
			xt = int(nearest[1, y0, x0])

			best_label = int(label)
			best_distance = min_d
			best_from = (x0, y0)
			best_to = (xt, yt)

		if best_label <= 0:
			break

		_draw_line_2d(connected, best_from, best_to)

	labels_after, n_after = ndimage.label(connected, structure=structure2d)
	return connected, int(n_before), int(n_after)


def _add_sphere_to_mask(
	mask: np.ndarray,
	center: tuple[float, float, float],
	radius: float,
	min_x: float,
	min_y: float,
	min_z: float,
	voxel_size: float,
) -> None:
	if radius <= 0:
		return
	nz, ny, nx = mask.shape
	cx, cy, cz = center
	cx_i = int(np.rint((cx - min_x) / voxel_size))
	cy_i = int(np.rint((cy - min_y) / voxel_size))
	cz_i = int(np.rint((cz - min_z) / voxel_size))
	r = max(radius, voxel_size)
	r_i = int(np.ceil(r / voxel_size))
	x0 = max(0, cx_i - r_i)
	x1 = min(nx - 1, cx_i + r_i)
	y0 = max(0, cy_i - r_i)
	y1 = min(ny - 1, cy_i + r_i)
	z0 = max(0, cz_i - r_i)
	z1 = min(nz - 1, cz_i + r_i)
	if x1 < x0 or y1 < y0 or z1 < z0:
		return
	x_idx = np.arange(x0, x1 + 1)
	y_idx = np.arange(y0, y1 + 1)
	z_idx = np.arange(z0, z1 + 1)
	x_world = min_x + x_idx * voxel_size
	y_world = min_y + y_idx * voxel_size
	z_world = min_z + z_idx * voxel_size
	zz, yy, xx = np.meshgrid(z_world, y_world, x_world, indexing="ij")
	inside = ((xx - cx) ** 2 + (yy - cy) ** 2 + (zz - cz) ** 2) <= (r ** 2)
	mask[z0 : z1 + 1, y0 : y1 + 1, x0 : x1 + 1] |= inside


def _add_ellipsoid_to_mask(
	mask: np.ndarray,
	center: tuple[float, float, float],
	radii: tuple[float, float, float],
	min_x: float,
	min_y: float,
	min_z: float,
	voxel_size: float,
) -> None:
	rx, ry, rz = radii
	if rx <= 0 or ry <= 0 or rz <= 0:
		return
	nz, ny, nx = mask.shape
	cx, cy, cz = center
	cx_i = int(np.rint((cx - min_x) / voxel_size))
	cy_i = int(np.rint((cy - min_y) / voxel_size))
	cz_i = int(np.rint((cz - min_z) / voxel_size))
	rx_i = int(np.ceil(rx / voxel_size))
	ry_i = int(np.ceil(ry / voxel_size))
	rz_i = int(np.ceil(rz / voxel_size))
	x0 = max(0, cx_i - rx_i)
	x1 = min(nx - 1, cx_i + rx_i)
	y0 = max(0, cy_i - ry_i)
	y1 = min(ny - 1, cy_i + ry_i)
	z0 = max(0, cz_i - rz_i)
	z1 = min(nz - 1, cz_i + rz_i)
	if x1 < x0 or y1 < y0 or z1 < z0:
		return
	x_idx = np.arange(x0, x1 + 1)
	y_idx = np.arange(y0, y1 + 1)
	z_idx = np.arange(z0, z1 + 1)
	x_world = min_x + x_idx * voxel_size
	y_world = min_y + y_idx * voxel_size
	z_world = min_z + z_idx * voxel_size
	zz, yy, xx = np.meshgrid(z_world, y_world, x_world, indexing="ij")
	inside = (((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 + ((zz - cz) / rz) ** 2) <= 1.0
	mask[z0 : z1 + 1, y0 : y1 + 1, x0 : x1 + 1] |= inside


def _match_surfaces_to_roots(
	roots: list[dict[str, Any]],
	surfaces: list[dict[str, Any]],
	match_radius: float,
) -> dict[int, tuple[Optional[dict[str, Any]], Optional[float]]]:
	assignments: dict[int, tuple[Optional[dict[str, Any]], Optional[float]]] = {}
	for root in roots:
		root_idx = int(root["row_index"])
		rx, ry, rz = root["root"]
		best_surface: Optional[dict[str, Any]] = None
		best_dist: Optional[float] = None
		for surf in surfaces:
			if surf.get("claimed", False):
				continue
			sx, sy, sz = surf["center"]
			d = float(np.sqrt((rx - sx) ** 2 + (ry - sy) ** 2 + (rz - sz) ** 2))
			if d <= match_radius and (best_dist is None or d < best_dist):
				best_dist = d
				best_surface = surf
		if best_surface is not None:
			best_surface["claimed"] = True
			assignments[root_idx] = (best_surface, best_dist)
		else:
			assignments[root_idx] = (None, None)
	return assignments


def _save_mip_tiff(mask: np.ndarray, output_file: Path) -> None:
	# Save as compact single-channel binary TIFF to reduce storage.
	try:
		tifffile.imwrite(
			str(output_file),
			(mask.astype(np.uint8) * 255),
			compression="zlib",
			compressionargs={"level": 9},
		)
	except TypeError:
		try:
			# Fallback for older tifffile versions using 'compress'
			tifffile.imwrite(
				str(output_file),
				(mask.astype(np.uint8) * 255),
				compress=9,
			)
		except TypeError:
			# Fallback for even older versions / no compression
			tifffile.imwrite(
				str(output_file),
				(mask.astype(np.uint8) * 255),
			)


def _plot_matching_debug(
	roots: list[dict[str, Any]],
	assignments: dict[int, tuple[Optional[dict[str, Any]], Optional[float]]],
	output_file: Path,
) -> None:
	fig, ax = plt.subplots(figsize=(8, 8))
	for root in roots:
		row_idx = int(root["row_index"])
		rx, ry, _ = root["root"]
		surface, _dist = assignments.get(row_idx, (None, None))
		if surface is None:
			ax.scatter([rx], [ry], s=10, c="red", alpha=0.8)
			continue
		sx, sy, _ = surface["center"]
		ax.scatter([rx], [ry], s=10, c="black", alpha=0.8)
		ax.scatter([sx], [sy], s=10, c="green", alpha=0.8)
		ax.plot([rx, sx], [ry, sy], color="blue", linewidth=0.5, alpha=0.7)
	ax.set_title("Filament root to surface matching (XY)")
	ax.axis("off")
	fig.tight_layout()
	fig.savefig(output_file, dpi=300, bbox_inches="tight", pad_inches=0)
	plt.close(fig)


def _plot_cell_overlay_debug(
	cell_mips: list[tuple[int, np.ndarray]],
	debug_count: int,
	output_file: Path,
) -> None:
	if not cell_mips:
		return
	count = max(1, min(debug_count, len(cell_mips)))
	sampled = random.sample(cell_mips, count) if len(cell_mips) > count else cell_mips
	ncols = min(5, count)
	nrows = int(np.ceil(count / ncols))
	fig, axes = plt.subplots(nrows, ncols, figsize=(3.5 * ncols, 3.5 * nrows))
	if not isinstance(axes, np.ndarray):
		axes = np.array([axes])
	axes = axes.flatten()
	for i, ax in enumerate(axes):
		if i >= count:
			ax.axis("off")
			continue
		cell_id, mip = sampled[i]
		ax.imshow(mip.astype(np.uint8) * 255, cmap="gray", origin="lower")
		ax.set_title(f"Cell {cell_id}")
		ax.axis("off")
	fig.tight_layout()
	fig.savefig(output_file, dpi=300, bbox_inches="tight", pad_inches=0)
	plt.close(fig)


def export_binary_cell_shapes(
	h5f: h5py.File,
	ims_path: Path,
	filament_index: int,
	soma_source: str,
	border_margin: float,
	mask_voxel_size: float,
	soma_match_radius: float,
	surface_index: Optional[int],
	debug_plot_random_filaments: bool,
	debug_random_count: int,
	debug_plot_eliminated_filaments: bool,
	save_3d_mask: bool,
	save_bridge_mask: bool,
	save_mip_mask: bool,
	debug_plot_matching: bool,
	debug_plot_cell_overlays: bool,
	debug_cell_count: int,
	skip_plot_creation: bool,
) -> None:
	content_group = find_scene_content_group(h5f)
	filament_group_name, filament_name = select_scene_object_group(
		content_group,
		object_type="Filament",
		object_index=filament_index,
	)
	filament_group = content_group[filament_group_name]

	if "Filament" not in filament_group or "Vertex" not in filament_group or "Edge" not in filament_group:
		raise KeyError(
			f"Filament group '{filament_group_name}' is missing Filament/Vertex/Edge datasets"
		)

	kept_dict = create_filament_dictionary(
		h5f=h5f,
		ims_path=ims_path,
		filament_index=filament_index,
		border_margin=border_margin,
		debug_plot_random=debug_plot_random_filaments,
		debug_random_count=debug_random_count,
		debug_plot_eliminated=debug_plot_eliminated_filaments,
		skip_plot_creation=skip_plot_creation,
	)
	if not kept_dict:
		print("No kept filaments after border filtering; nothing to export.")
		return

	vertex_table = filament_group["Vertex"]
	image_extents = get_image_extents(h5f)
	min_x, min_y, min_z, nx, ny, nz = _build_grid(image_extents, mask_voxel_size)

	root_records = _filament_root_records(filament_group=filament_group, kept_dict=kept_dict)

	surface_records: list[dict[str, Any]] = []
	assignments: dict[int, tuple[Optional[dict[str, Any]], Optional[float]]] = {
		int(r["row_index"]): (None, None) for r in root_records
	}
	if soma_source == "surfaces":
		if surface_index is None:
			raise ValueError("surface_index is required when soma_source='surfaces'")
		surface_group_name, _surface_name = select_scene_object_group(
			content_group,
			object_type="Surface",
			object_index=surface_index,
		)
		surface_group = content_group[surface_group_name]
		surface_records = _surface_records_from_group(surface_group)
		assignments = _match_surfaces_to_roots(
			roots=root_records,
			surfaces=surface_records,
			match_radius=float(soma_match_radius),
		)

	output_dir = ims_path.parent / ims_path.stem / "cell_shapes"
	output_dir.mkdir(parents=True, exist_ok=True)

	if skip_plot_creation and (save_mip_mask or debug_plot_matching or debug_plot_cell_overlays):
		print("Skipping MIP/debug plot creation (--skip-plot-creation).")

	summary_rows: list[dict[str, Any]] = []
	cell_mips: list[tuple[int, np.ndarray]] = []
	disconnected_before_count = 0
	disconnected_mip_before_count = 0

	for cell_id, root in enumerate(root_records):
		row_idx = int(root["row_index"])
		vb = int(root["vertex_begin"])
		ve = int(root["vertex_end"])
		eb = int(root["edge_begin"])
		ee = int(root["edge_end"])
		branch_vertices = vertex_table[vb:ve]
		branch_edges = filament_group["Edge"][eb:ee]

		branch_mask = _rasterize_filament_graph(
			vertices=branch_vertices,
			edges=branch_edges,
			vertex_begin=vb,
			vertex_end=ve,
			min_x=min_x,
			min_y=min_y,
			min_z=min_z,
			voxel_size=mask_voxel_size,
			nx=nx,
			ny=ny,
			nz=nz,
		)
		soma_mask = np.zeros_like(branch_mask)

		rx, ry, rz = root["root"]
		root_ix, root_iy, root_iz = _coords_to_indices(
			np.array([float(rx)], dtype=np.float64),
			np.array([float(ry)], dtype=np.float64),
			np.array([float(rz)], dtype=np.float64),
			min_x,
			min_y,
			min_z,
			mask_voxel_size,
			nx,
			ny,
			nz,
		)

		surface, dist = assignments.get(row_idx, (None, None))
		if soma_source == "surfaces":
			if surface is not None:
				_add_ellipsoid_to_mask(
					mask=soma_mask,
					center=surface["center"],
					radii=surface["radii"],
					min_x=min_x,
					min_y=min_y,
					min_z=min_z,
					voxel_size=mask_voxel_size,
				)
		else:
			_add_sphere_to_mask(
				mask=soma_mask,
				center=root["root"],
				radius=float(root["root_radius"]),
				min_x=min_x,
				min_y=min_y,
				min_z=min_z,
				voxel_size=mask_voxel_size,
			)

		cell_mask, component_count_before, component_count_after, largest_component_voxels = _connect_cell_components_to_soma(
			branch_mask=branch_mask,
			soma_mask=soma_mask,
			root_idx_xyz=(int(root_ix[0]), int(root_iy[0]), int(root_iz[0])),
		)
		bridge_mask = np.logical_and(cell_mask, np.logical_not(np.logical_or(branch_mask, soma_mask)))
		bridge_voxels = int(np.count_nonzero(bridge_mask))
		if component_count_before > 1:
			disconnected_before_count += 1
		mip_mask = np.max(cell_mask, axis=0)
		soma_xy = np.max(soma_mask, axis=0)
		if np.any(soma_xy):
			syx = np.argwhere(soma_xy)
			anchor_yx = np.rint(syx.mean(axis=0)).astype(np.int64)
			anchor_xy = (int(anchor_yx[1]), int(anchor_yx[0]))
		else:
			anchor_xy = (int(root_ix[0]), int(root_iy[0]))
		mip_mask, mip_components_before, mip_components_after = _connect_mip_components_to_anchor(mip_mask, anchor_xy)
		if mip_components_before > 1:
			disconnected_mip_before_count += 1

		filament_voxels = int(np.count_nonzero(branch_mask))
		soma_voxels = int(np.count_nonzero(soma_mask))
		cell_voxels = int(np.count_nonzero(cell_mask))
		matched_surface_id = int(surface["surface_id"]) if surface is not None else -1
		unmatched_flag = bool(soma_source == "surfaces" and surface is None)

		if save_3d_mask:
			mask_file = output_dir / f"cell_{cell_id:04d}_row_{row_idx:04d}_mask.npy"
			np.save(mask_file, cell_mask.astype(np.uint8))

		if save_bridge_mask:
			bridge_file = output_dir / f"cell_{cell_id:04d}_row_{row_idx:04d}_bridge_mask.npy"
			np.save(bridge_file, bridge_mask.astype(np.uint8))

		if save_mip_mask and not skip_plot_creation:
			mip_file = output_dir / f"cell_{cell_id:04d}_row_{row_idx:04d}_mip.tiff"
			_save_mip_tiff(mip_mask, mip_file)

		cell_mips.append((cell_id, mip_mask))
		summary_rows.append(
			{
				"cell_id": cell_id,
				"filament_id": row_idx,
				"matched_surface_id": matched_surface_id,
				"match_distance": None if dist is None else float(dist),
				"filament_voxels": filament_voxels,
				"soma_voxels": soma_voxels,
				"cell_voxels": cell_voxels,
				"border_flag": bool(root["border_flag"]),
				"unmatched_flag": unmatched_flag,
				"soma_source": soma_source,
				"filament_object_index": filament_index,
				"surface_object_index": -1 if surface_index is None else int(surface_index),
				"filament_object_name": filament_name,
				"component_count_before": int(component_count_before),
				"component_count_after": int(component_count_after),
				"largest_component_voxels": int(largest_component_voxels),
				"bridge_voxels": int(bridge_voxels),
				"mip_component_count_before": int(mip_components_before),
				"mip_component_count_after": int(mip_components_after),
			}
		)

	json_path = output_dir / f"filament_object_{filament_index:03d}_cell_summary.json"
	with json_path.open("w", encoding="utf-8") as f_out:
		json.dump(summary_rows, f_out, indent=2)

	csv_path = output_dir / f"filament_object_{filament_index:03d}_cell_summary.csv"
	fields = [
		"cell_id",
		"filament_id",
		"matched_surface_id",
		"match_distance",
		"filament_voxels",
		"soma_voxels",
		"cell_voxels",
		"border_flag",
		"unmatched_flag",
		"soma_source",
		"filament_object_index",
		"surface_object_index",
		"filament_object_name",
		"component_count_before",
		"component_count_after",
		"largest_component_voxels",
		"bridge_voxels",
		"mip_component_count_before",
		"mip_component_count_after",
	]
	with csv_path.open("w", encoding="utf-8", newline="") as f_out:
		writer = csv.DictWriter(f_out, fieldnames=fields)
		writer.writeheader()
		for row in summary_rows:
			writer.writerow(row)

	print(f"Cell-shape summary JSON saved to: {json_path}")
	print(f"Cell-shape summary CSV saved to: {csv_path}")
	print(f"Exported {len(summary_rows)} independent cells in: {output_dir}")
	print(
		"Connectivity check: "
		f"{disconnected_before_count} / {len(summary_rows)} cells had >1 component before bridging"
	)
	print(
		"MIP connectivity check: "
		f"{disconnected_mip_before_count} / {len(summary_rows)} cells had >1 2D component before MIP bridging"
	)

	if debug_plot_matching and soma_source == "surfaces" and not skip_plot_creation:
		matching_plot = output_dir / f"filament_object_{filament_index:03d}_matching_debug.png"
		_plot_matching_debug(root_records, assignments, matching_plot)
		print(f"Matching debug plot saved to: {matching_plot}")

	if debug_plot_cell_overlays and not skip_plot_creation:
		overlay_plot = output_dir / f"filament_object_{filament_index:03d}_cell_overlays_debug.png"
		_plot_cell_overlay_debug(cell_mips, debug_cell_count, overlay_plot)
		print(f"Cell overlay debug plot saved to: {overlay_plot}")


def read_filaments(h5f: h5py.File, ims_path: Path, filament_index: int) -> None:
	content_group = find_scene_content_group(h5f)
	filament_group_name, filament_name = select_scene_object_group(
		content_group,
		object_type="Filament",
		object_index=filament_index,
	)
	filament_group = content_group[filament_group_name]

	if "Vertex" not in filament_group or "Edge" not in filament_group:
		raise KeyError(
			f"Filament group '{filament_group_name}' is missing Vertex/Edge datasets"
		)

	vertex_table = filament_group["Vertex"]
	edge_table = filament_group["Edge"]
	vertices = vertex_table[:]
	edges = edge_table[:]

	if len(vertices) == 0:
		raise ValueError(f"Filament object '{filament_group_name}' has no vertices")

	vertex_x = vertices["PositionX"]
	vertex_y = vertices["PositionY"]
	vertex_z = vertices["PositionZ"]
	vertex_count = len(vertices)

	output_dir = ims_path.parent / ims_path.stem
	output_dir.mkdir(parents=True, exist_ok=True)
	output_file = output_dir / f"filament_object_{filament_index:03d}_top_view_3d.png"

	fig = plt.figure(figsize=(9, 9))
	ax = fig.add_subplot(111, projection="3d")

	for edge in edges:
		vertex_a = int(edge["VertexA"])
		vertex_b = int(edge["VertexB"])
		if not (0 <= vertex_a < vertex_count and 0 <= vertex_b < vertex_count):
			continue
		ax.plot(
			[float(vertex_x[vertex_a]), float(vertex_x[vertex_b])],
			[float(vertex_y[vertex_a]), float(vertex_y[vertex_b])],
			[float(vertex_z[vertex_a]), float(vertex_z[vertex_b])],
			color="black",
			linewidth=0.8,
		)

	ax.scatter(vertex_x, vertex_y, vertex_z, s=1, c="black", alpha=0.9)
	ax.view_init(elev=90, azim=-90)
	ax.set_xticks([])
	ax.set_yticks([])
	ax.set_zticks([])
	ax.grid(False)
	ax.set_xlabel("")
	ax.set_ylabel("")
	ax.set_zlabel("")
	ax.set_title(f"Filament object {filament_index}: {filament_name} (top view)")

	x_range = float(vertex_x.max() - vertex_x.min())
	y_range = float(vertex_y.max() - vertex_y.min())
	z_range = float(vertex_z.max() - vertex_z.min())
	ax.set_box_aspect((max(x_range, 1e-6), max(y_range, 1e-6), max(z_range, 1e-6)))

	plt.tight_layout()
	fig.savefig(output_file, dpi=300)
	plt.close(fig)
	print(f"Filament plot saved to: {output_file}")


def read_surfaces(h5f: h5py.File, ims_path: Path, surface_index: int) -> None:
	content_group = find_scene_content_group(h5f)
	surface_group_name, surface_name = select_scene_object_group(
		content_group,
		object_type="Surface",
		object_index=surface_index,
	)
	surface_group = content_group[surface_group_name]

	if "SurfaceModel" not in surface_group or "SurfaceModelInfo" not in surface_group:
		raise KeyError(
			f"Surface group '{surface_group_name}' is missing SurfaceModel/SurfaceModelInfo datasets"
		)

	surface_table = surface_group["SurfaceModel"]
	surface_info = surface_group["SurfaceModelInfo"]
	total_surfaces = min(len(surface_table), len(surface_info))

	if total_surfaces == 0:
		raise ValueError(f"Surface group '{surface_group_name}' contains no surfaces")

	centers_x = surface_info["PositionX"].astype(np.float64)
	centers_y = surface_info["PositionY"].astype(np.float64)
	radii_x = np.maximum(surface_info["EllipsoidAxisLengthX"].astype(np.float64), 1e-6)
	radii_y = np.maximum(surface_info["EllipsoidAxisLengthY"].astype(np.float64), 1e-6)

	min_x = float(np.min(centers_x - radii_x))
	max_x = float(np.max(centers_x + radii_x))
	min_y = float(np.min(centers_y - radii_y))
	max_y = float(np.max(centers_y + radii_y))

	x_range = max(max_x - min_x, 1e-6)
	y_range = max(max_y - min_y, 1e-6)
	canvas_width = 1024
	canvas_height = max(256, min(1024, int(round(canvas_width * y_range / x_range))))

	xs = np.linspace(min_x, max_x, canvas_width, dtype=np.float64)
	ys = np.linspace(min_y, max_y, canvas_height, dtype=np.float64)
	xx, yy = np.meshgrid(xs, ys)
	mip = np.zeros((canvas_height, canvas_width), dtype=np.uint8)

	for cx, cy, rx, ry in zip(centers_x, centers_y, radii_x, radii_y):
		mask = (((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2) <= 1.0
		mip[mask] = 255

	output_dir = ims_path.parent / ims_path.stem
	output_dir.mkdir(parents=True, exist_ok=True)
	output_file = output_dir / f"surface_object_{surface_index:03d}_mip.png"

	fig, ax = plt.subplots(figsize=(8, 8))
	ax.imshow(mip, cmap="gray", origin="lower")
	ax.set_title(f"Surface object {surface_index}: {surface_name} MIP")
	ax.axis("off")
	plt.tight_layout()
	fig.savefig(output_file, dpi=300, bbox_inches="tight", pad_inches=0)
	plt.close(fig)
	print(f"Surface MIP saved to: {output_file}")
