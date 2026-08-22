from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BENCHMARK_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from generate_interface_skeleton_meshes import build_mesh, default_lateral_counts


def write_id_set(fp, keyword: str, name: str, values: list[int]) -> None:
    fp.write(f"*{keyword}, {keyword.lower()}={name}\n")
    for i in range(0, len(values), 16):
        fp.write(", ".join(str(v) for v in values[i : i + 16]) + "\n")


def write_matlab_legacy_mesh(mesh: dict[str, Any], path: Path) -> None:
    """Write the same structured mesh in the legacy MATLAB reader format."""
    path.parent.mkdir(parents=True, exist_ok=True)
    nodes = list(mesh["nodes"])
    elements = list(mesh["elements"])
    left_rows = _rows_from_side(mesh, "left")
    right_rows = _rows_from_side(mesh, "right")

    v1 = left_rows[-1][0]
    v2 = right_rows[-1][-1]
    v3 = right_rows[0][-1]
    v4 = left_rows[0][0]

    node_sets = {
        "V1": [v1],
        "V2": [v2],
        "V3": [v3],
        "V4": [v4],
        "Left": [row[0] for row in left_rows],
        "Right": [row[-1] for row in right_rows],
        "Top": left_rows[0] + right_rows[0],
        "Bottom": left_rows[-1] + right_rows[-1],
    }
    element_sets = {
        "Bulk_left": [elem_id for elem_id, set_name, _ in elements if set_name == "bulk_left"],
        "interface": [elem_id for elem_id, set_name, _ in elements if set_name == "interface"],
        "Bulk_right": [elem_id for elem_id, set_name, _ in elements if set_name == "bulk_right"],
    }

    with path.open("w", encoding="utf-8", newline="\n") as fp:
        fp.write("*Heading\n")
        fp.write("** MATLAB legacy-reader mesh for pure brute-force timing\n")
        fp.write("*Node\n")
        for node_id, x, y in nodes:
            fp.write(f"{node_id}, {x:.12g}, {y:.12g}\n")
        fp.write("*Element\n")
        for elem_id, _, node_ids in elements:
            fp.write(f"{elem_id}, {node_ids[0]}, {node_ids[1]}, {node_ids[2]}, {node_ids[3]}\n")
        for name, values in node_sets.items():
            write_id_set(fp, "Nset", name, list(values))
        for name, values in element_sets.items():
            write_id_set(fp, "Elset", name, list(values))
        fp.write("*End Part\n")


def _rows_from_side(mesh: dict[str, Any], side: str) -> list[list[int]]:
    n_interface = int(mesh["n_interface"])
    nx_left = int(mesh["nx_left"])
    nx_right = int(mesh["nx_right"])
    nx = nx_left if side == "left" else nx_right
    rows: list[list[int]] = []
    node_id = 1 if side == "left" else nx_left + 2
    stride = nx_left + nx_right + 2
    for _ in range(n_interface + 1):
        rows.append(list(range(node_id, node_id + nx + 1)))
        node_id += stride
    return rows


def matlab_quote(value: str | Path) -> str:
    return str(value).replace("'", "''")


def write_driver(
    path: Path,
    *,
    project_root: Path,
    filename_no_ext: Path,
    summary_file: Path,
    n_ts: int,
    bd: float,
    max_iter: int,
    alpha_m: float,
    tol: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(
            [
                f"cd('{matlab_quote(project_root)}');",
                f"addpath('{matlab_quote(project_root / 'matlab')}');",
                "run_cfg = struct();",
                f"run_cfg.filename = '{matlab_quote(filename_no_ext)}';",
                f"run_cfg.summary_file = '{matlab_quote(summary_file)}';",
                f"run_cfg.nTs = {int(n_ts)};",
                f"run_cfg.BD = {float(bd):.17g};",
                f"run_cfg.maxIter = {int(max_iter)};",
                f"run_cfg.alpha_m = {float(alpha_m):.17g};",
                f"run_cfg.tol = {tol};",
                "run_cfg.enable_plots = false;",
                "run_cfg.quiet = true;",
                "run_transient_mechanics_interface_timing(run_cfg);",
            ]
        )
        + "\n",
        encoding="utf-8",
    )


def run_case(args: argparse.Namespace, mesh_row: dict[str, Any]) -> dict[str, Any]:
    mesh_name = str(mesh_row["mesh_name"])
    case_dir = args.out_dir / "matlab_pure_bruteforce" / mesh_name
    case_dir.mkdir(parents=True, exist_ok=True)
    summary_file = case_dir / "summary.csv"
    driver = case_dir / "run_case.m"
    log_file = case_dir / "matlab.log"
    write_driver(
        driver,
        project_root=BENCHMARK_ROOT,
        filename_no_ext=Path(str(mesh_row["matlab_inp_no_ext"])),
        summary_file=summary_file,
        n_ts=args.nTs,
        bd=args.bd,
        max_iter=args.max_iter,
        alpha_m=args.alpha_m,
        tol=args.tol,
    )

    cmd = [str(args.matlab), "-batch", f"run('{matlab_quote(driver)}')"]
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=BENCHMARK_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=args.timeout_s,
    )
    process_wall_s = time.perf_counter() - t0
    log_file.write_text(proc.stdout or "", encoding="utf-8")
    if proc.returncode != 0:
        raise RuntimeError(f"MATLAB failed for {mesh_name} with return code {proc.returncode}. See {log_file}")
    if not summary_file.exists():
        raise RuntimeError(f"MATLAB completed for {mesh_name}, but summary CSV was not written: {summary_file}")

    summary = pd.read_csv(summary_file).iloc[0].to_dict()
    return {
        **summary,
        **mesh_row,
        "method": "matlab_pure_bruteforce",
        "converged": False,
        "iteration_status": "99 capped iterations; non-converged",
        "claim_boundary": "Engineering timing only; physical parameters differ from KDDD and Abaqus.",
        "matlab_process_wall_s": float(process_wall_s),
        "matlab_log": str(log_file),
        "matlab_summary": str(summary_file),
    }


def build_meshes(args: argparse.Namespace) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    args.mesh_dir.mkdir(parents=True, exist_ok=True)
    for n_interface in args.n_interface:
        nx_left, nx_right = default_lateral_counts(n_interface)
        mesh = build_mesh(n_interface, nx_left, nx_right)
        mesh_name = f"skeleton_int{n_interface:03d}_l{nx_left:02d}_r{nx_right:02d}"
        matlab_inp = args.mesh_dir / f"{mesh_name}_matlab.inp"
        write_matlab_legacy_mesh(mesh, matlab_inp)
        rows.append(
            {
                "mesh_name": mesh_name,
                "matlab_mesh_name": f"{mesh_name}_matlab",
                "matlab_inp": str(matlab_inp),
                "matlab_inp_no_ext": str(matlab_inp.with_suffix("")),
                "n_nodes": len(mesh["nodes"]),
                "n_elements": len(mesh["elements"]),
                "n_interface_elements": int(n_interface),
                "nx_left": int(nx_left),
                "nx_right": int(nx_right),
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(args.out_dir / "matlab_legacy_mesh_summary.csv", index=False)
    return df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--matlab", type=Path, default=Path("matlab"))
    parser.add_argument("--mesh-dir", type=Path, default=BENCHMARK_ROOT / "matlab" / "meshes")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "outputs" / "benchmarks" / "mesh_efficiency")
    parser.add_argument("--n-interface", type=int, nargs="+", default=[20, 40, 60])
    parser.add_argument("--nTs", type=int, default=1)
    parser.add_argument("--bd", type=float, default=0.05)
    parser.add_argument("--max-iter", type=int, default=100)
    parser.add_argument("--alpha-m", type=float, default=0.8)
    parser.add_argument("--tol", default="eps")
    parser.add_argument("--timeout-s", type=int, default=7200)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    mesh_df = build_meshes(args)
    summary_csv = args.out_dir / "matlab_pure_bruteforce_summary.csv"
    rows: list[dict[str, Any]] = []
    done_meshes: set[str] = set()
    if args.resume and summary_csv.exists():
        existing = pd.read_csv(summary_csv)
        rows = existing.to_dict("records")
        if "matlab_mesh_name" in existing.columns:
            done_meshes = {str(v) for v in existing["matlab_mesh_name"].dropna().tolist()}
        elif "mesh_name" in existing.columns:
            done_meshes = {str(v) for v in existing["mesh_name"].dropna().tolist()}
    for mesh_row in mesh_df.to_dict("records"):
        if str(mesh_row["matlab_mesh_name"]) in done_meshes or str(mesh_row["mesh_name"]) in done_meshes:
            print(f"{mesh_row['mesh_name']}: already present, skipping")
            continue
        row = run_case(args, mesh_row)
        rows.append(row)
        pd.DataFrame(rows).to_csv(summary_csv, index=False)
        print(
            f"{row['mesh_name']}: solver_inner_wall_s={float(row['solver_inner_wall_s']):.6g}, "
            f"iterations={int(row['total_iterations'])}, process_wall_s={float(row['matlab_process_wall_s']):.6g}"
        )


if __name__ == "__main__":
    main()
