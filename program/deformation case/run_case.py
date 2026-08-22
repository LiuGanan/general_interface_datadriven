from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd


PACKAGE_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PACKAGE_ROOT))

from KDdd import load_run_config, read_inp_mesh, solve_transient_medd  # noqa: E402
from KDdd.projectors import (  # noqa: E402
    ProjectorManager,
    _cohesive_delta_grid_points,
)


DEFAULT_CONFIG = PACKAGE_ROOT / "configs" / "smoke.json"
CASES_MANIFEST = PACKAGE_ROOT / "configs" / "cases.json"
DEFAULT_OUTPUT_DIR = PACKAGE_ROOT / "outputs" / "runs"


def _resolve_config(path: str | Path) -> Path:
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        candidate = PACKAGE_ROOT / candidate
    resolved = candidate.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    return resolved


def _input_card_counts(path: Path) -> dict[str, object]:
    """Count Abaqus node cards and elements without changing the source deck."""
    mode: str | None = None
    element_type = ""
    node_ids: list[int] = []
    element_counts: dict[str, int] = {}
    for raw_line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("**"):
            continue
        if line.startswith("*"):
            lower = line.lower()
            if lower.startswith("*node"):
                mode = "node"
            elif lower.startswith("*element"):
                mode = "element"
                match = re.search(r"type\s*=\s*([^,\s]+)", line, re.IGNORECASE)
                element_type = match.group(1).upper() if match else "UNKNOWN"
            else:
                mode = None
            continue
        if mode == "node":
            try:
                node_ids.append(int(float(line.split(",", 1)[0].strip())))
            except ValueError:
                continue
        elif mode == "element":
            try:
                int(line.split(",", 1)[0].strip())
            except ValueError:
                continue
            element_counts[element_type] = element_counts.get(element_type, 0) + 1
    return {
        "node_cards": len(node_ids),
        "unique_node_cards": len(set(node_ids)),
        "element_cards": int(sum(element_counts.values())),
        "element_types": element_counts,
    }


def _expected_database_counts(cfg) -> dict[str, int]:
    """Mirror the grids created by KDdd.projectors without building KD-trees."""
    n = int(cfg.bulk_db_points_per_axis) + 1
    diagonal = np.linspace(cfg.bulk_db_diag_min, cfg.bulk_db_diag_max, n)
    shear = np.linspace(cfg.bulk_db_shear_min, cfg.bulk_db_shear_max, n)
    bulk_count = 0
    for f11 in diagonal:
        for f12 in shear:
            determinant = f11 * diagonal[None, :] - f12 * shear[:, None]
            bulk_count += int(np.count_nonzero(determinant > 0.0))

    cohesive_count = int(
        _cohesive_delta_grid_points(cfg, old_damage=0.0).shape[0]
    )

    f11 = np.linspace(
        cfg.memb_db_f11_min,
        cfg.memb_db_f11_max,
        int(cfg.memb_db_f11_points) + 1,
    )
    f21 = np.linspace(
        cfg.memb_db_f21_min,
        cfg.memb_db_f21_max,
        int(cfg.memb_db_f21_points) + 1,
    )
    membrane_states = int(f11.size * f21.size)
    identity_is_present = bool(
        np.any(np.isclose(f11, 1.0, rtol=0.0, atol=1.0e-14))
        and np.any(np.isclose(f21, 0.0, rtol=0.0, atol=1.0e-14))
    )
    if not identity_is_present:
        membrane_states += 1

    return {
        "bulk": bulk_count,
        "membrane": membrane_states if cfg.membrane_enabled else 0,
        "cohesive": cohesive_count,
    }


def _built_database_counts(cfg) -> dict[str, int]:
    """Actually generate the offline databases through ProjectorManager."""
    manager = ProjectorManager(cfg)
    return {
        "bulk": int(manager.bulk_db.states.shape[0])
        if manager.bulk_db is not None
        else 0,
        "membrane": int(manager.memb_db.states.shape[0])
        if manager.memb_db is not None
        else 0,
        "cohesive": int(manager.coh_eff_db.states.shape[0])
        if manager.coh_eff_db is not None
        else 0,
    }


def inspect_case(config_path: Path, build_databases: bool = False) -> tuple[object, dict[str, object]]:
    cfg = load_run_config(config_path, default_source_root=PACKAGE_ROOT)
    if Path(cfg.source_root).resolve() != PACKAGE_ROOT:
        raise ValueError(
            f"portable config must resolve source_root to {PACKAGE_ROOT}, got {cfg.source_root}"
        )
    mesh = read_inp_mesh(cfg.source_root, cfg.filename, scale=cfg.sc)
    expected = _expected_database_counts(cfg)
    audit: dict[str, object] = {
        "config": str(config_path),
        "tag": cfg.output_prefix,
        "alpha": cfg.alpha,
        "alpha_m": cfg.alpha_m,
        "input": str(mesh.inp_path),
        "input_cards": _input_card_counts(mesh.inp_path),
        "solver_displacement_nodes": mesh.tnn,
        "solver_elements": mesh.tne,
        "solver_bulk_elements": int(mesh.ele_left.size + mesh.ele_right.size),
        "solver_interface_elements": int(mesh.ele_int.size),
        "database_generation": "KDdd.projectors.ProjectorManager",
        "expected_database_records": expected,
    }
    if build_databases:
        started = time.perf_counter()
        built = _built_database_counts(cfg)
        audit["built_database_records"] = built
        audit["database_build_wall_time_s"] = time.perf_counter() - started
        audit["database_counts_match"] = built == expected
        if built != expected:
            raise RuntimeError(f"database count mismatch: expected={expected}, built={built}")
    return cfg, audit


def _list_cases() -> None:
    payload = json.loads(CASES_MANIFEST.read_text(encoding="utf-8"))
    for case in payload["cases"]:
        print(
            f"{case['config']}: {case['tag']} "
            f"({case['figure']}, alpha={case['alpha']})"
        )
    print(f"{payload['smoke']}: smoke")


def _write_raw_outputs(result, output_root: Path) -> dict[str, str]:
    """Write the two raw tables consumed by the public plotting scripts."""
    tag = str(result.config.output_prefix)
    case_dir = output_root / tag
    case_dir.mkdir(parents=True, exist_ok=True)

    u_final = result.U[:, -1]
    x_deformed = result.mesh.xy[:, 0] + u_final[0::2]
    y_deformed = result.mesh.xy[:, 1] + u_final[1::2]
    coordinate_lookup = {}
    for index, node_id in enumerate(result.mesh.node_ids.tolist()):
        coordinate_lookup[(round(float(x_deformed[index]), 12), round(float(y_deformed[index]), 12))] = (
            int(node_id),
            float(result.mesh.xy[index, 0]),
            float(result.mesh.xy[index, 1]),
            float(u_final[2 * index]),
            float(u_final[2 * index + 1]),
        )

    interface_rows: list[dict[str, object]] = []
    for side, x_values, y_values in (
        ("Left", result.x_int_bot, result.y_int_bot),
        ("Right", result.x_int_top, result.y_int_top),
    ):
        for x_value, y_value in zip(x_values.tolist(), y_values.tolist(), strict=True):
            key = (round(float(x_value), 12), round(float(y_value), 12))
            if key not in coordinate_lookup:
                raise RuntimeError(f"could not map {side} interface coordinate to a mesh node: {key}")
            node_id, initial_x, initial_y, u1, u2 = coordinate_lookup[key]
            interface_rows.append(
                {
                    "Side": side,
                    "NodeID": node_id,
                    "Initial_Y": initial_y,
                    "Initial_X": initial_x,
                    "Deformed_X": float(x_value),
                    "Deformed_Y": float(y_value),
                    "U1": u1,
                    "U2": u2,
                }
            )
    interface = pd.DataFrame(interface_rows)
    interface.sort_values(["Side", "Initial_Y", "Initial_X"], inplace=True, kind="stable")
    interface_path = case_dir / "final_interface_raw.csv"
    interface.to_csv(interface_path, index=False)

    convergence_rows: list[dict[str, object]] = []
    convergence = result.step_converged_history or []
    for offset, load_factor in enumerate(result.load_factors[1:]):
        step_metrics = {
            name: history[offset] if offset < len(history) else []
            for name, history in result.step_metric_history.items()
        }
        convergence_rows.append(
            {
                "Step": offset + 1,
                "LoadFactor": float(load_factor),
                "Converged": bool(convergence[offset]) if offset < len(convergence) else False,
                "Iterations": len(step_metrics.get("DisTotal", [])),
                "FinalMaxErr": float(step_metrics["MaxErr"][-1]) if step_metrics.get("MaxErr") else float("nan"),
                "FinalDisTotal": float(step_metrics["DisTotal"][-1]) if step_metrics.get("DisTotal") else float("nan"),
                "FinalNumUnconv": int(step_metrics["NumUnconv"][-1]) if step_metrics.get("NumUnconv") else -1,
            }
        )
    convergence_path = case_dir / "convergence_raw.csv"
    pd.DataFrame(convergence_rows).to_csv(convergence_path, index=False)

    summary = {
        "tag": tag,
        "alpha": float(result.config.alpha),
        "alpha_m": float(result.config.alpha_m),
        "coordinate_track": "raw solver coordinates",
        "numerical_regression_allowed": True,
        "interface_row_count": int(len(interface)),
        "all_steps_converged": bool(convergence and all(convergence)),
        "final_step_converged": bool(convergence[-1]) if convergence else False,
        "converged_step_count": int(np.count_nonzero(convergence)),
        "step_count": int(len(convergence)),
        "solver_wall_time_s": float(result.solver_wall_time),
        "files": {
            "final_interface_raw": interface_path.name,
            "convergence_raw": convergence_path.name,
        },
    }
    summary_path = case_dir / "run_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {
        "result_directory": str(case_dir),
        "final_interface_raw": str(interface_path),
        "convergence_raw": str(convergence_path),
        "run_summary": str(summary_path),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run or audit the portable Fig. 4/Fig. 5 zero-thickness "
            "generalized-interface deformation cases. Material databases "
            "are generated offline in memory by KDdd.projectors."
        )
    )
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG),
        help="portable full JSON config (default: configs/smoke.json)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="resolve the config, parse the mesh, and audit expected database sizes without solving",
    )
    parser.add_argument(
        "--build-databases",
        action="store_true",
        help="actually generate the offline KD-tree databases and compare their sizes with the audit",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="directory for compact raw interface/convergence outputs",
    )
    parser.add_argument(
        "--no-write-results",
        action="store_true",
        help="run the solver without writing the compact raw result tables",
    )
    parser.add_argument("--list", action="store_true", help="list the six paper configs and smoke config")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.list:
        _list_cases()
        return

    config_path = _resolve_config(args.config)
    cfg, audit = inspect_case(config_path, build_databases=bool(args.build_databases))
    print(json.dumps(audit, ensure_ascii=False, indent=2))
    if args.dry_run or args.build_databases:
        return

    started = time.perf_counter()
    result = solve_transient_medd(cfg)
    elapsed = time.perf_counter() - started
    outputs = (
        {}
        if args.no_write_results
        else _write_raw_outputs(result, args.output_dir.expanduser().resolve())
    )
    print(
        json.dumps(
            {
                "tag": cfg.output_prefix,
                "solver_wall_time_s": float(result.solver_wall_time),
                "elapsed_wall_time_s": elapsed,
                "final_max_displacement": float(np.max(np.abs(result.U))),
                "final_max_damage": float(np.max(result.states.d_int)),
                "converged_step_count": int(
                    np.count_nonzero(result.step_converged_history or [])
                ),
                "step_count": int(len(result.step_converged_history or [])),
                "raw_outputs": outputs,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
