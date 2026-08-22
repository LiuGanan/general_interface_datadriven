from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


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
        elem_id = self.next_elem
        self.next_elem += 1
        self.elements.append((elem_id, set_name, tuple(int(n) for n in node_ids)))
        return elem_id


def _unique_sorted(values: list[int]) -> list[int]:
    return sorted(set(int(v) for v in values))


def _write_id_set(fp, keyword: str, name: str, values: list[int]) -> None:
    fp.write(f"*{keyword}, {keyword.lower()}={name}\n")
    vals = list(values)
    for i in range(0, len(vals), 16):
        fp.write(", ".join(str(v) for v in vals[i : i + 16]) + "\n")


def build_tast_mesh(
    *,
    length: float,
    adherend_height: float,
    nx: int,
    ny_adherend: int,
    precrack_length: float,
) -> dict[str, object]:
    if length <= 0.0 or adherend_height <= 0.0:
        raise ValueError("length and adherend_height must be positive.")
    if nx < 4 or ny_adherend < 1:
        raise ValueError("nx >= 4 and ny_adherend >= 1 are required.")
    if precrack_length < 0.0 or precrack_length >= length:
        raise ValueError("precrack_length must satisfy 0 <= a0 < length.")

    xs = np.linspace(0.0, length, nx + 1, dtype=np.float64)
    if 0.0 < precrack_length < length:
        xs = np.unique(np.concatenate([xs, np.asarray([precrack_length], dtype=np.float64)]))
    writer = MeshWriter()

    bottom_ys = np.linspace(-adherend_height, 0.0, ny_adherend + 1, dtype=np.float64)
    top_ys = np.linspace(0.0, adherend_height, ny_adherend + 1, dtype=np.float64)
    bottom_nodes = [[writer.add_node(float(x), float(y)) for x in xs] for y in bottom_ys]
    top_nodes = [[writer.add_node(float(x), float(y)) for x in xs] for y in top_ys]

    bulk_left: list[int] = []
    bulk_right: list[int] = []
    interface: list[int] = []
    for j in range(ny_adherend):
        for i in range(xs.size - 1):
            elem = (
                bottom_nodes[j][i],
                bottom_nodes[j][i + 1],
                bottom_nodes[j + 1][i + 1],
                bottom_nodes[j + 1][i],
            )
            bulk_left.append(writer.add_element("bulk_left", elem))
    for j in range(ny_adherend):
        for i in range(xs.size - 1):
            elem = (
                top_nodes[j][i],
                top_nodes[j][i + 1],
                top_nodes[j + 1][i + 1],
                top_nodes[j + 1][i],
            )
            bulk_right.append(writer.add_element("bulk_right", elem))

    bottom_interface = bottom_nodes[-1]
    top_interface = top_nodes[0]
    for i in range(xs.size - 1):
        if float(xs[i + 1]) <= precrack_length + 1.0e-12:
            continue
        elem = (bottom_interface[i], bottom_interface[i + 1], top_interface[i + 1], top_interface[i])
        interface.append(writer.add_element("interface", elem))

    node_sets = {
        "left": _unique_sorted([row[0] for row in bottom_nodes] + [row[0] for row in top_nodes]),
        "right": _unique_sorted([row[-1] for row in bottom_nodes] + [row[-1] for row in top_nodes]),
        "bottom": list(bottom_nodes[0]),
        "top": list(top_nodes[-1]),
        "bottom_grip": list(bottom_nodes[0]),
        "top_grip": list(top_nodes[-1]),
        "interface": _unique_sorted(bottom_interface + top_interface),
    }
    element_sets = {
        "bulk_left": bulk_left,
        "bulk_right": bulk_right,
        "interface": interface,
        "coh": interface,
        "CohesiveSeam-1-Elements": interface,
    }
    return {
        "nodes": writer.nodes,
        "elements": writer.elements,
        "node_sets": node_sets,
        "element_sets": element_sets,
        "length": float(length),
        "adherend_height": float(adherend_height),
        "precrack_length": float(precrack_length),
        "nx_requested": int(nx),
        "nx_effective": int(xs.size - 1),
        "ny_adherend": int(ny_adherend),
    }


def write_inp(mesh: dict[str, object], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    elements = list(mesh["elements"])
    with path.open("w", encoding="utf-8") as fp:
        fp.write("** Generated TAST zero-thickness equivalent-interface mesh\n")
        fp.write(
            f"** length={mesh['length']}, adherend_height={mesh['adherend_height']}, "
            f"precrack_length={mesh['precrack_length']}\n"
        )
        fp.write("*Node\n")
        for node_id, x, y in mesh["nodes"]:
            fp.write(f"{node_id}, {x:.12g}, {y:.12g}\n")

        for elem_type, set_name in (("CPE4", "bulk_left"), ("CPE4", "bulk_right"), ("COH2D4", "interface")):
            selected = [(eid, conn) for eid, name, conn in elements if name == set_name]
            if not selected:
                continue
            fp.write(f"*Element, type={elem_type}\n")
            for elem_id, conn in selected:
                fp.write(f"{elem_id}, {', '.join(str(n) for n in conn)}\n")

        for name, values in mesh["node_sets"].items():
            _write_id_set(fp, "Nset", name, list(values))
        for name, values in mesh["element_sets"].items():
            _write_id_set(fp, "Elset", name, list(values))


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a 2D TAST shear-debonding equivalent-interface mesh.")
    parser.add_argument("--length", type=float, default=100.0)
    parser.add_argument("--adherend-height", type=float, default=10.0)
    parser.add_argument("--nx", type=int, default=80)
    parser.add_argument("--ny-adherend", type=int, default=4)
    parser.add_argument("--precrack-length", type=float, default=10.0)
    parser.add_argument("--name", type=str, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("ABAQUS_FILE") / "generated_meshes")
    args = parser.parse_args()

    name = args.name
    if not name:
        h = f"H{args.adherend_height:g}".replace(".", "p")
        a = f"a{args.precrack_length:g}".replace(".", "p")
        name = f"tast_L{args.length:g}_{h}_{a}_nx{args.nx}".replace(".", "p")
    mesh = build_tast_mesh(
        length=float(args.length),
        adherend_height=float(args.adherend_height),
        nx=int(args.nx),
        ny_adherend=int(args.ny_adherend),
        precrack_length=float(args.precrack_length),
    )
    inp_path = args.out_dir / f"{name}.inp"
    write_inp(mesh, inp_path)
    meta = {key: value for key, value in mesh.items() if key not in {"nodes", "elements", "node_sets", "element_sets"}}
    meta.update({"inp_path": str(inp_path), "mesh_name": name})
    inp_path.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"wrote {inp_path}")
    print(f"nodes={len(mesh['nodes'])}, elements={len(mesh['elements'])}, interface={len(mesh['element_sets']['interface'])}")


if __name__ == "__main__":
    main()
