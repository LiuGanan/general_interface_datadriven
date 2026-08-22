from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence, TextIO

import numpy as np


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


@dataclass
class MeshWriter:
    next_node: int = 1
    next_elem: int = 1
    nodes: list[tuple[int, float, float]] = field(default_factory=list)
    elements: list[tuple[int, str, tuple[int, int, int, int]]] = field(default_factory=list)

    def add_node(self, x: float, y: float) -> int:
        node_id = self.next_node
        self.next_node += 1
        self.nodes.append((node_id, float(x), float(y)))
        return node_id

    def add_element(self, set_name: str, node_ids: tuple[int, int, int, int]) -> int:
        element_id = self.next_elem
        self.next_elem += 1
        self.elements.append((element_id, set_name, tuple(int(node) for node in node_ids)))
        return element_id


def _unique_sorted(values: list[int]) -> list[int]:
    return sorted(set(int(value) for value in values))


def _write_id_set(handle: TextIO, keyword: str, name: str, values: list[int]) -> None:
    handle.write(f"*{keyword}, {keyword.lower()}={name}\n")
    for start in range(0, len(values), 16):
        handle.write(", ".join(str(value) for value in values[start : start + 16]) + "\n")


def _pattern_bonded(
    x_left: float,
    x_right: float,
    *,
    precrack_length: float,
    pattern: str,
    period: float,
    duty: float,
) -> bool:
    """Retained source helper, deliberately restricted to uniform bonding."""

    del x_left, period, duty
    if pattern != "uniform":
        raise ValueError("The public paper package contains only uniform bonding.")
    return x_right > precrack_length + 1.0e-12


def _as_peak_array(
    values: Sequence[float] | float,
    *,
    count: int,
    name: str,
) -> np.ndarray:
    if np.isscalar(values):
        array = np.full(count, float(values), dtype=np.float64)
    else:
        array = np.asarray(list(values), dtype=np.float64)
    if array.size != count or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain {count} finite values.")
    return array


def evaluate_rough_profile(
    x: np.ndarray | Sequence[float] | float,
    *,
    length: float = 60.0,
    peak_centers: Sequence[float] = (15.0, 45.0),
    peak_heights: Sequence[float] | float = 5.0,
    peak_widths: Sequence[float] | float = 5.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    centers = np.asarray(list(peak_centers), dtype=np.float64)
    heights = _as_peak_array(peak_heights, count=centers.size, name="peak_heights")
    widths = _as_peak_array(peak_widths, count=centers.size, name="peak_widths")
    if length <= 0.0 or centers.size != 2:
        raise ValueError("The adopted case requires positive length and exactly two peaks.")
    if np.any(centers <= 0.0) or np.any(centers >= length):
        raise ValueError("Both peak centers must lie inside the specimen.")
    if np.any(heights <= 0.0) or np.any(widths <= 0.0):
        raise ValueError("Peak heights and widths must be positive.")

    x_array = np.asarray(x, dtype=np.float64)
    delta = np.expand_dims(x_array, axis=-1) - centers
    gaussian = np.exp(-0.5 * (delta / widths) ** 2)
    raw = np.sum(heights * gaussian, axis=-1)
    raw_d1 = np.sum(-heights * delta / widths**2 * gaussian, axis=-1)
    raw_d2 = np.sum(
        heights * ((delta**2 / widths**4) - (1.0 / widths**2)) * gaussian,
        axis=-1,
    )
    end_delta = np.asarray([[0.0], [length]], dtype=np.float64) - centers
    end_values = np.sum(heights * np.exp(-0.5 * (end_delta / widths) ** 2), axis=1)
    baseline_slope = float((end_values[1] - end_values[0]) / length)
    baseline = float(end_values[0]) + baseline_slope * x_array
    return raw - baseline, raw_d1 - baseline_slope, raw_d2


def _interface_arc_length(x_end: float) -> float:
    x_end = min(max(float(x_end), 0.0), 60.0)
    if x_end == 0.0:
        return 0.0
    sample_count = max(513, int(np.ceil(4096.0 * x_end / 60.0)) + 1)
    x = np.linspace(0.0, x_end, sample_count, dtype=np.float64)
    _, slope, _ = evaluate_rough_profile(x)
    return float(np.trapezoid(np.sqrt(1.0 + slope**2), x))


def _signed_quad_area(coordinates: np.ndarray) -> float:
    x = coordinates[:, 0]
    y = coordinates[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - y * np.roll(x, -1)))


def build_rough_peel_mesh(
    *,
    nx: int,
    ny_substrate: int = 5,
    ny_peel: int = 2,
) -> dict[str, object]:
    if nx < 8 or ny_substrate < 1 or ny_peel < 1:
        raise ValueError("nx >= 8 and positive through-thickness counts are required.")
    length = 60.0
    substrate_height = 10.0
    peel_thickness = 0.8
    precrack_length = 6.0
    peaks = (15.0, 45.0)

    xs = np.unique(
        np.concatenate(
            [
                np.linspace(0.0, length, nx + 1, dtype=np.float64),
                np.asarray([precrack_length, *peaks], dtype=np.float64),
            ]
        )
    )
    interface_y, slope, d2 = evaluate_rough_profile(xs)
    normal_scale = np.sqrt(1.0 + slope**2)
    normal_x = -slope / normal_scale
    normal_y = 1.0 / normal_scale
    curvature = d2 / np.power(1.0 + slope**2, 1.5)
    if peel_thickness * float(np.max(np.abs(curvature))) >= 0.8:
        raise ValueError("Normal-offset peel elements would fold at the selected resolution.")

    writer = MeshWriter()
    substrate_nodes: list[list[int]] = []
    for eta in np.linspace(0.0, 1.0, ny_substrate + 1, dtype=np.float64):
        y_row = -substrate_height + float(eta) * (interface_y + substrate_height)
        substrate_nodes.append(
            [writer.add_node(float(x), float(y)) for x, y in zip(xs, y_row, strict=True)]
        )
    peel_nodes: list[list[int]] = []
    for offset in np.linspace(0.0, peel_thickness, ny_peel + 1, dtype=np.float64):
        x_row = xs + float(offset) * normal_x
        y_row = interface_y + float(offset) * normal_y
        peel_nodes.append(
            [writer.add_node(float(x), float(y)) for x, y in zip(x_row, y_row, strict=True)]
        )

    bulk_left: list[int] = []
    bulk_right: list[int] = []
    interface: list[int] = []
    bonded_interface_nodes: list[int] = []
    for row in range(ny_substrate):
        for column in range(xs.size - 1):
            bulk_left.append(
                writer.add_element(
                    "bulk_left",
                    (
                        substrate_nodes[row][column],
                        substrate_nodes[row][column + 1],
                        substrate_nodes[row + 1][column + 1],
                        substrate_nodes[row + 1][column],
                    ),
                )
            )
    for row in range(ny_peel):
        for column in range(xs.size - 1):
            bulk_right.append(
                writer.add_element(
                    "bulk_right",
                    (
                        peel_nodes[row][column],
                        peel_nodes[row][column + 1],
                        peel_nodes[row + 1][column + 1],
                        peel_nodes[row + 1][column],
                    ),
                )
            )

    substrate_interface = substrate_nodes[-1]
    peel_interface = peel_nodes[0]
    for column in range(xs.size - 1):
        if not _pattern_bonded(
            float(xs[column]),
            float(xs[column + 1]),
            precrack_length=precrack_length,
            pattern="uniform",
            period=6.0,
            duty=1.0,
        ):
            continue
        connectivity = (
            substrate_interface[column],
            substrate_interface[column + 1],
            peel_interface[column + 1],
            peel_interface[column],
        )
        interface.append(writer.add_element("interface", connectivity))
        bonded_interface_nodes.extend(connectivity)

    substrate_fixed = list(substrate_nodes[0])
    peel_grip = [row[0] for row in peel_nodes]
    node_sets = {
        "left": _unique_sorted([row[0] for row in substrate_nodes] + [row[0] for row in peel_nodes]),
        "right": _unique_sorted([row[-1] for row in substrate_nodes] + [row[-1] for row in peel_nodes]),
        "bottom": substrate_fixed,
        "top": list(peel_nodes[-1]),
        "substrate_fixed": substrate_fixed,
        "peel_grip": peel_grip,
        "top_grip": peel_grip,
        "substrate_interface": list(substrate_interface),
        "peel_interface": list(peel_interface),
        "interface": _unique_sorted(bonded_interface_nodes),
    }
    element_sets = {
        "bulk_left": bulk_left,
        "bulk_right": bulk_right,
        "interface": interface,
        "coh": interface,
        "CohesiveSeam-1-Elements": interface,
    }

    coordinates = {
        int(node_id): np.asarray([x, y], dtype=np.float64)
        for node_id, x, y in writer.nodes
    }
    min_area = float("inf")
    for element_id, set_name, connectivity in writer.elements:
        xy = np.vstack([coordinates[int(node)] for node in connectivity])
        if set_name.startswith("bulk_"):
            area = _signed_quad_area(xy)
            min_area = min(min_area, area)
            if area <= 1.0e-12:
                raise ValueError(f"Inverted bulk element {element_id}: signed area {area}")
        elif not (np.allclose(xy[0], xy[3]) and np.allclose(xy[1], xy[2])):
            raise ValueError(f"Interface element {element_id} is not zero thickness.")

    interface_arc_length = _interface_arc_length(length)
    precrack_arc_length = _interface_arc_length(precrack_length)
    return {
        "nodes": writer.nodes,
        "elements": writer.elements,
        "node_sets": node_sets,
        "element_sets": element_sets,
        "geometry": "rough_gaussian",
        "profile_equation": "sum(A_i*exp(-0.5*((x-c_i)/w_i)^2)) - endpoint_linear_baseline",
        "length": length,
        "substrate_height": substrate_height,
        "peel_thickness": peel_thickness,
        "precrack_length": precrack_length,
        "precrack_arc_length": precrack_arc_length,
        "interface_arc_length": interface_arc_length,
        "bonded_arc_length": interface_arc_length - precrack_arc_length,
        "peak_centers": [15.0, 45.0],
        "peak_heights": [5.0, 5.0],
        "peak_widths": [5.0, 5.0],
        "interface_y_min": float(np.min(interface_y)),
        "interface_y_max": float(np.max(interface_y)),
        "max_abs_slope": float(np.max(np.abs(slope))),
        "max_abs_curvature": float(np.max(np.abs(curvature))),
        "min_signed_bulk_area": min_area,
        "pattern": "uniform",
        "period": 6.0,
        "duty": 1.0,
        "nx_requested": int(nx),
        "nx_effective": int(xs.size - 1),
        "ny_substrate": int(ny_substrate),
        "ny_peel": int(ny_peel),
        "n_interface_elements": int(len(interface)),
    }


def write_inp(mesh: dict[str, object], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    elements = list(mesh["elements"])
    with path.open("w", encoding="utf-8") as handle:
        handle.write("** Generated smooth rough-interface 90-degree peel benchmark mesh\n")
        handle.write(
            f"** geometry={mesh['geometry']}, length={mesh['length']}, "
            f"substrate_height={mesh['substrate_height']}, peel_thickness={mesh['peel_thickness']}\n"
        )
        handle.write(
            f"** peaks={mesh['peak_centers']}, heights={mesh['peak_heights']}, "
            f"widths={mesh['peak_widths']}, precrack_length={mesh['precrack_length']}\n"
        )
        handle.write(
            f"** interface_arc_length={mesh['interface_arc_length']}, "
            f"precrack_arc_length={mesh['precrack_arc_length']}, "
            f"pattern={mesh['pattern']}, period={mesh['period']}, duty={mesh['duty']}\n"
        )
        handle.write("*Node\n")
        for node_id, x, y in mesh["nodes"]:
            handle.write(f"{node_id}, {x:.12g}, {y:.12g}\n")
        for element_type, set_name in (
            ("CPE4", "bulk_left"),
            ("CPE4", "bulk_right"),
            ("COH2D4", "interface"),
        ):
            selected = [(eid, conn) for eid, name, conn in elements if name == set_name]
            if not selected:
                continue
            handle.write(f"*Element, type={element_type}\n")
            for element_id, connectivity in selected:
                handle.write(
                    f"{element_id}, {', '.join(str(node) for node in connectivity)}\n"
                )
        for name, values in mesh["node_sets"].items():
            _write_id_set(handle, "Nset", name, list(values))
        for name, values in mesh["element_sets"].items():
            _write_id_set(handle, "Elset", name, list(values))


def generate_mesh(profile: str, output_dir: Path, force: bool = False) -> tuple[Path, dict[str, object]]:
    nx = 160 if profile == "full" else 8
    name = (
        "rough2g_c15-45_A5_W5_uniform_L60_a6_tp0p8_nx160"
        if profile == "full"
        else "rough2g_c15-45_A5_W5_uniform_L60_a6_tp0p8_nx8_smoke"
    )
    path = output_dir / f"{name}.inp"
    metadata_path = path.with_suffix(".json")
    if path.exists() and not force:
        if not metadata_path.exists():
            raise FileNotFoundError(f"Missing mesh metadata: {metadata_path}")
        return path, json.loads(metadata_path.read_text(encoding="utf-8"))
    mesh = build_rough_peel_mesh(nx=nx)
    write_inp(mesh, path)
    metadata = {
        key: value
        for key, value in mesh.items()
        if key not in {"nodes", "elements", "node_sets", "element_sets"}
    }
    metadata.update({"inp_path": path.name, "mesh_name": name, "profile": profile})
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return path, metadata


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate only the adopted double-Gaussian, uniformly bonded peel mesh."
    )
    parser.add_argument("--profile", choices=("full", "smoke"), required=True)
    parser.add_argument("--output-dir", type=Path, default=PACKAGE_ROOT / "mesh")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    path, metadata = generate_mesh(str(args.profile), args.output_dir, bool(args.force))
    print(json.dumps({"path": str(path), "metadata": metadata}, indent=2))


if __name__ == "__main__":
    main()
