from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = ROOT / "ABAQUS_FILE" / "generated_meshes"


def interface_x(y: np.ndarray, shape: str = "curved") -> np.ndarray:
    shape = shape.lower()
    if shape == "flat":
        return np.zeros_like(y, dtype=np.float64)
    if shape != "curved":
        raise ValueError(f"Unsupported interface shape: {shape}")
    length = 0.05
    y_norm = y / length
    return -0.0125 * np.cos(4.0 * np.pi * (y_norm + 0.5))


class MeshWriter:
    def __init__(self) -> None:
        self.nodes: list[tuple[int, float, float]] = []
        self.elements: list[tuple[int, str, tuple[int, int, int, int]]] = []
        self.next_node = 1
        self.next_element = 1

    def add_node(self, x: float, y: float) -> int:
        node_id = self.next_node
        self.next_node += 1
        self.nodes.append((node_id, float(x), float(y)))
        return node_id

    def add_element(self, set_name: str, node_ids: tuple[int, int, int, int]) -> int:
        element_id = self.next_element
        self.next_element += 1
        self.elements.append((element_id, set_name, node_ids))
        return element_id


def build_mesh(
    n_interface: int,
    nx_left: int,
    nx_right: int,
    width: float = 0.05,
    interface_shape: str = "curved",
) -> dict[str, object]:
    half = width / 2.0
    y_values = np.linspace(half, -half, n_interface + 1)
    x_int = interface_x(y_values, interface_shape)

    writer = MeshWriter()
    left_nodes: list[list[int]] = []
    right_nodes: list[list[int]] = []

    for y, xi in zip(y_values, x_int):
        left_row = []
        for j in range(nx_left + 1):
            t = j / nx_left
            left_row.append(writer.add_node(-half + t * (xi + half), y))
        left_nodes.append(left_row)

        right_row = []
        for j in range(nx_right + 1):
            t = j / nx_right
            right_row.append(writer.add_node(xi + t * (half - xi), y))
        right_nodes.append(right_row)

    bulk_left: list[int] = []
    bulk_right: list[int] = []
    interface: list[int] = []

    for i in range(n_interface):
        for j in range(nx_left):
            elem = (
                left_nodes[i + 1][j],
                left_nodes[i + 1][j + 1],
                left_nodes[i][j + 1],
                left_nodes[i][j],
            )
            bulk_left.append(writer.add_element("bulk_left", elem))
        for j in range(nx_right):
            elem = (
                right_nodes[i + 1][j],
                right_nodes[i + 1][j + 1],
                right_nodes[i][j + 1],
                right_nodes[i][j],
            )
            bulk_right.append(writer.add_element("bulk_right", elem))

        coh_elem = (
            left_nodes[i][nx_left],
            left_nodes[i + 1][nx_left],
            right_nodes[i + 1][0],
            right_nodes[i][0],
        )
        interface.append(writer.add_element("interface", coh_elem))

    node_sets = {
        "left": [row[0] for row in left_nodes],
        "right": [row[-1] for row in right_nodes],
        "top": left_nodes[0] + right_nodes[0],
        "bottom": left_nodes[-1] + right_nodes[-1],
        "interface": [row[-1] for row in left_nodes] + [row[0] for row in right_nodes],
        "CohesiveSeam-1-BottomNodes": [row[-1] for row in left_nodes],
        "CohesiveSeam-1-TopNodes": [row[0] for row in right_nodes],
    }
    element_sets = {
        "bulk_left": bulk_left,
        "bulk_right": bulk_right,
        "interface": interface,
        "CohesiveSeam-1-Elements": interface,
    }
    return {
        "nodes": writer.nodes,
        "elements": writer.elements,
        "node_sets": node_sets,
        "element_sets": element_sets,
        "n_interface": n_interface,
        "nx_left": nx_left,
        "nx_right": nx_right,
        "interface_shape": interface_shape,
    }


def write_id_set(fp, keyword: str, name: str, values: list[int]) -> None:
    fp.write(f"*{keyword}, {keyword.lower()}={name}\n")
    for i in range(0, len(values), 16):
        fp.write(", ".join(str(v) for v in values[i : i + 16]) + "\n")


def write_mesh(mesh: dict[str, object], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    nodes = mesh["nodes"]
    elements = mesh["elements"]
    node_sets = mesh["node_sets"]
    element_sets = mesh["element_sets"]

    with path.open("w", encoding="utf-8") as fp:
        fp.write("** Generated structured skeleton mesh for MEDD interface efficiency sweep\n")
        fp.write(f"** interface_shape={mesh.get('interface_shape', 'curved')}\n")
        fp.write("*Node\n")
        for node_id, x, y in nodes:
            fp.write(f"{node_id}, {x:.12g}, {y:.12g}\n")

        for elem_type, set_name in (("CPS4", "bulk_left"), ("CPS4", "bulk_right"), ("COH2D4", "interface")):
            fp.write(f"*Element, type={elem_type}\n")
            for elem_id, elem_set, node_ids in elements:
                if elem_set != set_name:
                    continue
                fp.write(f"{elem_id}, {node_ids[0]}, {node_ids[1]}, {node_ids[2]}, {node_ids[3]}\n")

        for name, values in node_sets.items():
            write_id_set(fp, "Nset", name, list(values))
        for name, values in element_sets.items():
            write_id_set(fp, "Elset", name, list(values))


def default_lateral_counts(n_interface: int) -> tuple[int, int]:
    nx_left = max(4, int(round(n_interface / 5)))
    nx_right = max(6, int(round(n_interface / 2.5)))
    return nx_left, nx_right


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--n-interface", type=int, nargs="+", default=[20, 40, 60])
    parser.add_argument("--shape", choices=("curved", "flat"), default="curved")
    args = parser.parse_args()

    rows = []
    for n_interface in args.n_interface:
        nx_left, nx_right = default_lateral_counts(n_interface)
        mesh = build_mesh(n_interface, nx_left, nx_right, interface_shape=args.shape)
        prefix = "skeleton" if args.shape == "curved" else "flat"
        name = f"{prefix}_int{n_interface:03d}_l{nx_left:02d}_r{nx_right:02d}"
        path = args.out_dir / f"{name}.inp"
        write_mesh(mesh, path)
        n_nodes = len(mesh["nodes"])
        n_elements = len(mesh["elements"])
        rows.append((name, path, n_nodes, n_elements, n_interface, nx_left, nx_right))
        print(f"{name}: nodes={n_nodes}, elements={n_elements}, path={path}")

    summary = args.out_dir / "skeleton_mesh_summary.csv"
    with summary.open("w", encoding="utf-8") as fp:
        fp.write("mesh_name,inp_path,n_nodes,n_elements,n_interface,nx_left,nx_right,interface_shape\n")
        for name, path, n_nodes, n_elements, n_interface, nx_left, nx_right in rows:
            fp.write(f"{name},{path},{n_nodes},{n_elements},{n_interface},{nx_left},{nx_right},{args.shape}\n")
    print(summary)


if __name__ == "__main__":
    main()
