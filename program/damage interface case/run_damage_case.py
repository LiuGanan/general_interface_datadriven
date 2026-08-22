#!/usr/bin/env python3
"""Run one of the ten manuscript damage-interface configurations."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from KDdd import load_run_config, read_inp_mesh, solve_transient_medd  # noqa: E402
from postprocess import write_standard_outputs  # noqa: E402


def available_configs() -> dict[str, Path]:
    return {path.stem: path for path in sorted((ROOT / "configs").glob("*.json"))}


def resolve_config(value: str) -> Path:
    candidate = Path(value).expanduser()
    if candidate.exists():
        return candidate.resolve()
    configs = available_configs()
    key = candidate.stem
    if key not in configs:
        raise SystemExit(f"Unknown config {value!r}. Use --list to see the ten public cases.")
    return configs[key]


def smoke_overrides() -> dict[str, object]:
    """Small databases and one load increment; keeps every active KD branch."""
    return {
        "source_root": str(ROOT),
        "load_path": "monotonic",
        "load_path_factors": [0.0, 0.001],
        "nTs": 1,
        "maxIter": 30,
        "tol": 1.0e-4,
        "engineering_convergence": True,
        "bulk_db_points_per_axis": 2,
        "memb_db_f11_points": 2,
        "memb_db_f21_points": 2,
        "coh_damage_grid_n": 3,
        "coh_db_dt_points": 4,
        "coh_db_dn_points": 4,
        "coh_db_dn_refine_enabled": False,
        "coh_db_d0_refine_enabled": False,
        "coh_history_query_k": 1,
        "coh_history_max_query_k": 1,
        "coh_damage_query_k": 1,
        "bulk_query_k": 1,
        "memb_query_k": 1,
        "enable_plots": False,
        "save_plots": False,
        "write_outputs": False,
        "write_query_clouds": False,
        "show_progress": False,
        "coh_history_data_path": None,
        "coh_history_database_source": "generated",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", nargs="?", default="flat_general", help="Config stem or JSON path.")
    parser.add_argument("--list", action="store_true", help="List the ten public manuscript configs.")
    parser.add_argument("--dry-run", action="store_true", help="Resolve config and mesh without building databases.")
    parser.add_argument("--smoke", action="store_true", help="Use a one-step, tiny-database validation override.")
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    if args.list:
        for name in available_configs():
            print(name)
        return 0

    path = resolve_config(args.config)
    overrides: dict[str, object] = {"source_root": str(ROOT), "write_outputs": False}
    if args.smoke:
        overrides.update(smoke_overrides())
    cfg = load_run_config(path, overrides=overrides, default_source_root=ROOT)
    mesh = read_inp_mesh(cfg.source_root, cfg.filename, cfg.sc)
    out = (args.output_dir or (ROOT / "outputs" / path.stem)).expanduser().resolve()
    resolved = cfg.to_dict()
    resolved["source_root"] = str(ROOT)

    report = {
        "config": path.stem,
        "config_path": str(path),
        "mesh": str(cfg.filename),
        "n_nodes": int(mesh.tnn),
        "n_elements": int(mesh.tne),
        "n_interface_elements": int(mesh.ele_int.size),
        "smoke": bool(args.smoke),
        "output_dir": str(out),
    }
    if args.dry_run:
        print(json.dumps(report | {"resolved_config": resolved}, indent=2))
        return 0

    out.mkdir(parents=True, exist_ok=True)
    (out / "resolved_config.json").write_text(json.dumps(resolved, indent=2), encoding="utf-8")
    tic = time.perf_counter()
    result = solve_transient_medd(cfg)
    elapsed = time.perf_counter() - tic
    summary = write_standard_outputs(result, out, elapsed)
    print(json.dumps(report | {"summary": summary}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
