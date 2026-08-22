#!/usr/bin/env python3
"""Re-run the three KDDD mesh-efficiency cases used for the Figure 6 timing line."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

BENCHMARK_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = BENCHMARK_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from KDdd import load_run_config, read_inp_mesh, solve_transient_medd  # noqa: E402
from postprocess import convergence_frame  # noqa: E402

NAMES = (
    "skeleton_int020_l04_r08",
    "skeleton_int040_l08_r16",
    "skeleton_int060_l12_r24",
)


def smoke_overrides() -> dict[str, object]:
    return {
        "source_root": str(PROJECT_ROOT), "bulk_db_points_per_axis": 2,
        "coh_damage_grid_n": 3, "coh_db_dt_points": 4, "coh_db_dn_points": 4,
        "coh_db_dn_refine_enabled": False, "coh_db_d0_refine_enabled": False,
        "coh_history_query_k": 1, "coh_history_max_query_k": 1,
        "maxIter": 30, "tol": 1.0e-4, "write_outputs": False,
        "save_plots": False, "enable_plots": False, "show_progress": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "outputs" / "benchmarks" / "mesh_efficiency")
    parser.add_argument("--only", nargs="*", choices=NAMES, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    names = tuple(args.only) if args.only else NAMES
    rows = []
    for name in names:
        config_path = BENCHMARK_ROOT / "configs" / "mesh_efficiency" / f"{name}_kddd.json"
        overrides: dict[str, object] = {"source_root": str(PROJECT_ROOT), "write_outputs": False}
        if args.smoke:
            overrides.update(smoke_overrides())
        cfg = load_run_config(config_path, overrides=overrides, default_source_root=PROJECT_ROOT)
        mesh = read_inp_mesh(cfg.source_root, cfg.filename, cfg.sc)
        base = {
            "mesh_name": name, "n_nodes": int(mesh.tnn), "n_elements": int(mesh.tne),
            "n_interface_elements": int(mesh.ele_int.size),
            "config": str(config_path.relative_to(PROJECT_ROOT)),
        }
        if args.dry_run:
            rows.append(base)
            continue
        tic = time.perf_counter()
        result = solve_transient_medd(cfg)
        total = time.perf_counter() - tic
        conv = convergence_frame(result)
        rows.append(base | {
            "solver_loop_s": float(result.solver_wall_time),
            "solve_call_wall_s": float(total),
            "total_iterations": int(conv["Iteration"].sum()),
            "converged": bool(conv["Converged"].all()),
            "timing_scope": "Inner nonlinear-iteration loop; setup/database/index construction excluded.",
        })
    frame = pd.DataFrame(rows)
    if args.dry_run:
        print(frame.to_string(index=False))
        return 0
    args.out_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.out_dir / "python_mesh_efficiency_summary.csv", index=False)
    manifest = {
        "scope": "KDDD line only; exact archived one-step configs for three S-interface meshes.",
        "warning": "The MATLAB and Abaqus timing lines use different physical parameters; see README.md.",
        "meshes": list(names), "smoke": bool(args.smoke),
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(frame.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
