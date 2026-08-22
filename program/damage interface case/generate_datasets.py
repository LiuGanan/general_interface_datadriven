#!/usr/bin/env python3
"""Generate/audit the bulk, membrane and cohesive databases used by a case."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from KDdd import load_run_config  # noqa: E402
from KDdd.projectors import ProjectorManager  # noqa: E402
from run_damage_case import resolve_config, smoke_overrides  # noqa: E402


def component_overrides(component: str) -> dict[str, object]:
    common = {
        "source_root": str(ROOT),
        "coh_history_data_path": None,
        "coh_history_database_source": "generated",
        "write_outputs": False,
    }
    if component == "bulk":
        return common | {
            "case": "nodamage_no_memb", "memb_mode": "off",
            "bulk_projection_mode": "kdtree", "coh_projection_mode": "analytic",
        }
    if component == "membrane":
        return common | {
            "case": "nodamage_memb", "memb_mode": "kdtree",
            "bulk_projection_mode": "analytic", "coh_projection_mode": "analytic",
        }
    if component == "cohesive":
        return common | {
            "case": "damage_no_memb", "memb_mode": "off",
            "bulk_projection_mode": "analytic", "coh_projection_mode": "kdtree",
        }
    raise ValueError(component)


def nominal_counts(cfg) -> dict[str, int]:
    n_bulk = int(cfg.bulk_db_points_per_axis) + 1
    n_m11 = int(cfg.memb_db_f11_points) + 1
    n_m21 = int(cfg.memb_db_f21_points) + 1
    n_dt = int(cfg.coh_db_dt_points) + 1
    n_dn = int(cfg.coh_db_dn_points) + 1
    return {
        "bulk_cartesian_before_det_filter": n_bulk**4,
        "membrane_cartesian_before_zero_filter": n_m11 * n_m21,
        "cohesive_base_rows_per_damage_slice_before_refinement": n_dt * n_dn,
        "cohesive_damage_slices": int(cfg.coh_damage_grid_n),
    }


def build_component(config_path: Path, component: str, output_dir: Path, smoke: bool) -> dict[str, object]:
    overrides = component_overrides(component)
    if smoke:
        overrides.update(smoke_overrides())
        overrides.update(component_overrides(component))
    cfg = load_run_config(config_path, overrides=overrides, default_source_root=ROOT)
    manager = ProjectorManager(cfg)
    output_dir.mkdir(parents=True, exist_ok=True)
    if component == "bulk":
        if manager.bulk_db_strong is None:
            raise RuntimeError("bulk database was not built")
        states = manager.bulk_db_strong.states
        np.savez_compressed(output_dir / "bulk_states.npz", states=states)
        return {"component": component, "rows": int(states.shape[0]), "columns": int(states.shape[1])}
    if component == "membrane":
        if manager.memb_db is None:
            raise RuntimeError("membrane database was not built")
        states = manager.memb_db.states
        np.savez_compressed(output_dir / "membrane_states.npz", states=states)
        return {"component": component, "rows": int(states.shape[0]), "columns": int(states.shape[1])}

    slice_dir = output_dir / "cohesive_slices"
    slice_dir.mkdir(parents=True, exist_ok=True)
    rows = 0
    for index, (damage, tree) in enumerate(zip(manager.coh_slice_damage_grid, manager.coh_databases)):
        np.savez_compressed(slice_dir / f"slice_{index:04d}.npz", damage=float(damage), states=tree.states)
        rows += int(tree.states.shape[0])
    return {
        "component": component, "rows": rows,
        "slices": len(manager.coh_databases),
        "format": "one compressed NPZ per incoming-damage slice",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="alpha_05_general")
    parser.add_argument("--component", choices=("bulk", "membrane", "cohesive", "all"), default="all")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "datasets")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Audit requested grids without allocating databases.")
    args = parser.parse_args()

    path = resolve_config(args.config)
    base = load_run_config(path, overrides={"source_root": str(ROOT)}, default_source_root=ROOT)
    components = ["bulk", "membrane", "cohesive"] if args.component == "all" else [args.component]
    report: dict[str, object] = {
        "config": path.stem, "source": "generated", "nominal_counts": nominal_counts(base),
        "legacy_membrane_contract": "(80+1)*(80+1)=6561 states; no appended identity row",
    }
    if args.dry_run:
        print(json.dumps(report | {"requested_components": components}, indent=2))
        return 0

    results = []
    for component in components:
        results.append(build_component(path, component, args.output_dir / component, args.smoke))
    report["generated"] = results
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "dataset_generation_manifest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
