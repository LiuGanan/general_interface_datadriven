from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from KDdd.mesh import read_inp_mesh  # noqa: E402


def _write_id_set(fp, keyword: str, name: str, values: list[int]) -> None:
    fp.write(f"*{keyword}, {keyword.lower()}={name}\n")
    for i in range(0, len(values), 16):
        fp.write(", ".join(str(v) for v in values[i : i + 16]) + "\n")


def build_flat_rect_mesh(
    *,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    n_interface: int,
    nx_left: int,
    nx_right: int,
) -> dict[str, object]:
    if n_interface < 1 or nx_left < 1 or nx_right < 1:
        raise ValueError("n_interface, nx_left and nx_right must be positive.")
    if not (x_min < 0.0 < x_max and y_min < y_max):
        raise ValueError("expected x_min < 0 < x_max and y_min < y_max.")

    nodes: list[tuple[int, float, float]] = []
    elements: list[tuple[int, str, tuple[int, int, int, int]]] = []
    next_node = 1
    next_element = 1

    def add_node(x: float, y: float) -> int:
        nonlocal next_node
        node_id = next_node
        next_node += 1
        nodes.append((node_id, float(x), float(y)))
        return node_id

    def add_element(set_name: str, conn: tuple[int, int, int, int]) -> int:
        nonlocal next_element
        elem_id = next_element
        next_element += 1
        elements.append((elem_id, set_name, conn))
        return elem_id

    y_values = np.linspace(y_max, y_min, n_interface + 1)
    left_rows: list[list[int]] = []
    right_rows: list[list[int]] = []
    for y in y_values:
        left_rows.append([add_node(x, y) for x in np.linspace(x_min, 0.0, nx_left + 1)])
        right_rows.append([add_node(x, y) for x in np.linspace(0.0, x_max, nx_right + 1)])

    bulk_left: list[int] = []
    bulk_right: list[int] = []
    interface: list[int] = []
    for i in range(n_interface):
        for j in range(nx_left):
            bulk_left.append(
                add_element(
                    "bulk_left",
                    (
                        left_rows[i + 1][j],
                        left_rows[i + 1][j + 1],
                        left_rows[i][j + 1],
                        left_rows[i][j],
                    ),
                )
            )
        for j in range(nx_right):
            bulk_right.append(
                add_element(
                    "bulk_right",
                    (
                        right_rows[i + 1][j],
                        right_rows[i + 1][j + 1],
                        right_rows[i][j + 1],
                        right_rows[i][j],
                    ),
                )
            )
        interface.append(
            add_element(
                "interface",
                (
                    left_rows[i][nx_left],
                    left_rows[i + 1][nx_left],
                    right_rows[i + 1][0],
                    right_rows[i][0],
                ),
            )
        )

    node_sets = {
        "left": [row[0] for row in left_rows],
        "right": [row[-1] for row in right_rows],
        "top": left_rows[0] + right_rows[0],
        "bottom": left_rows[-1] + right_rows[-1],
        "interface": [row[-1] for row in left_rows] + [row[0] for row in right_rows],
        "CohesiveSeam-1-BottomNodes": [row[-1] for row in left_rows],
        "CohesiveSeam-1-TopNodes": [row[0] for row in right_rows],
    }
    element_sets = {
        "bulk_left": bulk_left,
        "bulk_right": bulk_right,
        "interface": interface,
        "CohesiveSeam-1-Elements": interface,
        "coh": interface,
    }
    return {
        "nodes": nodes,
        "elements": elements,
        "node_sets": node_sets,
        "element_sets": element_sets,
        "x_min": float(x_min),
        "x_max": float(x_max),
        "y_min": float(y_min),
        "y_max": float(y_max),
        "n_interface": int(n_interface),
        "nx_left": int(nx_left),
        "nx_right": int(nx_right),
    }


def write_mesh(mesh: dict[str, object], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fp:
        fp.write("** Generated flat mesh matching the Scoh model size\n")
        fp.write(
            f"** x=[{mesh['x_min']}, {mesh['x_max']}], "
            f"y=[{mesh['y_min']}, {mesh['y_max']}]\n"
        )
        fp.write("*Node\n")
        for node_id, x, y in mesh["nodes"]:  # type: ignore[index]
            fp.write(f"{node_id}, {x:.12g}, {y:.12g}\n")

        for elem_type, set_name in (("CPS4", "bulk_left"), ("CPS4", "bulk_right"), ("COH2D4", "interface")):
            fp.write(f"*Element, type={elem_type}\n")
            for elem_id, elem_set, conn in mesh["elements"]:  # type: ignore[index]
                if elem_set == set_name:
                    fp.write(f"{elem_id}, {conn[0]}, {conn[1]}, {conn[2]}, {conn[3]}\n")

        for name, values in mesh["node_sets"].items():  # type: ignore[union-attr]
            _write_id_set(fp, "Nset", str(name), list(values))
        for name, values in mesh["element_sets"].items():  # type: ignore[union-attr]
            _write_id_set(fp, "Elset", str(name), list(values))


def infer_counts(
    reference_name: str,
    *,
    n_interface_override: int | None = None,
    nx_left_override: int | None = None,
    nx_right_override: int | None = None,
) -> tuple[dict[str, float | int | str], tuple[int, int, int]]:
    ref = read_inp_mesh(PROJECT_ROOT, reference_name)
    count_source = "cohesive/interface elements"
    n_interface = int(ref.ele_int.size)
    if n_interface_override is not None:
        n_interface = int(n_interface_override)
        count_source = "explicit --n-interface"
    elif n_interface <= 0 and "mid" in ref.element_sets:
        n_interface = int(ref.element_sets["mid"].size)
        count_source = "reference mid element set"
    if n_interface <= 0:
        raise ValueError(
            f"reference mesh {reference_name!r} has no cohesive/interface elements. "
            "Pass --n-interface/--nx-left/--nx-right or provide a reference with a mid element set."
        )

    if nx_left_override is not None:
        nx_left = int(nx_left_override)
    elif ref.ele_left.size % n_interface == 0:
        nx_left = int(ref.ele_left.size // n_interface)
    else:
        nx_left = max(1, int(round(ref.ele_left.size / n_interface)))

    if nx_right_override is not None:
        nx_right = int(nx_right_override)
    elif ref.ele_right.size % n_interface == 0:
        nx_right = int(ref.ele_right.size // n_interface)
    else:
        nx_right = max(1, int(round(ref.ele_right.size / n_interface)))

    bounds = {
        "x_min": float(ref.xy[:, 0].min()),
        "x_max": float(ref.xy[:, 0].max()),
        "y_min": float(ref.xy[:, 1].min()),
        "y_max": float(ref.xy[:, 1].max()),
        "reference_nodes": int(ref.tnn),
        "reference_elements": int(ref.tne),
        "reference_interface_elements": int(ref.ele_int.size),
        "reference_bulk_left_elements": int(ref.ele_left.size),
        "reference_bulk_right_elements": int(ref.ele_right.size),
        "count_source": count_source,
    }
    return bounds, (n_interface, nx_left, nx_right)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a flat interface mesh with the same outer size/counts as a reference model.")
    parser.add_argument("--reference", default="Scoh", help="Reference mesh name understood by read_inp_mesh.")
    parser.add_argument("--name", default="flat_scoh_size_int056_l13_r13")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "ABAQUS_FILE" / "generated_meshes")
    parser.add_argument("--n-interface", type=int, default=None, help="Override number of generated COH2D4 interface elements.")
    parser.add_argument("--nx-left", type=int, default=None, help="Override number of bulk element columns on the left side.")
    parser.add_argument("--nx-right", type=int, default=None, help="Override number of bulk element columns on the right side.")
    args = parser.parse_args()

    bounds, counts = infer_counts(
        args.reference,
        n_interface_override=args.n_interface,
        nx_left_override=args.nx_left,
        nx_right_override=args.nx_right,
    )
    n_interface, nx_left, nx_right = counts
    mesh = build_flat_rect_mesh(
        x_min=float(bounds["x_min"]),
        x_max=float(bounds["x_max"]),
        y_min=float(bounds["y_min"]),
        y_max=float(bounds["y_max"]),
        n_interface=n_interface,
        nx_left=nx_left,
        nx_right=nx_right,
    )
    out_path = args.out_dir / f"{args.name}.inp"
    write_mesh(mesh, out_path)

    parsed = read_inp_mesh(PROJECT_ROOT, f"generated_meshes/{args.name}")
    summary = {
        "mesh_name": args.name,
        "filename": f"generated_meshes/{args.name}",
        "inp_path": str(out_path),
        "reference": args.reference,
        **bounds,
        "n_nodes": int(parsed.tnn),
        "n_elements": int(parsed.tne),
        "n_interface_elements": int(parsed.ele_int.size),
        "n_bulk_left_elements": int(parsed.ele_left.size),
        "n_bulk_right_elements": int(parsed.ele_right.size),
        "x_min": float(parsed.xy[:, 0].min()),
        "x_max": float(parsed.xy[:, 0].max()),
        "y_min": float(parsed.xy[:, 1].min()),
        "y_max": float(parsed.xy[:, 1].max()),
        "nx_left": nx_left,
        "nx_right": nx_right,
    }
    summary_path = args.out_dir / f"{args.name}.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
