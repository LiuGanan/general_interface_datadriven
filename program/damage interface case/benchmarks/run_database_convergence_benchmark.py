from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from dataclasses import fields
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BENCHMARK_ROOT = Path(__file__).resolve().parent
for path in (PROJECT_ROOT, BENCHMARK_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from generate_tast_shear_mesh import build_tast_mesh, write_inp  # noqa: E402
from KDdd import RunConfig, load_run_config, solve_transient_medd  # noqa: E402
from KDdd.mesh import read_inp_mesh  # noqa: E402
from postprocess import (  # noqa: E402
    convergence_frame,
    interface_history_frame,
    interface_state_frame,
)
from postprocess import reaction_frame  # noqa: E402


CONFIG_KEYS = {field.name for field in fields(RunConfig)}
DEFAULT_OUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "benchmarks"
    / "database_convergence_benchmark"
)


def _tag_number(value: float) -> str:
    return f"{float(value):g}".replace("-", "m").replace(".", "p")


def ensure_mesh(args: argparse.Namespace) -> dict[str, Any]:
    name = (
        f"dbconv_normal_L{_tag_number(args.length)}"
        f"_H{_tag_number(args.adherend_height)}"
        f"_nx{int(args.nx)}_ny{int(args.ny_adherend)}"
    )
    mesh = build_tast_mesh(
        length=float(args.length),
        adherend_height=float(args.adherend_height),
        nx=int(args.nx),
        ny_adherend=int(args.ny_adherend),
        precrack_length=0.0,
    )
    path = args.mesh_dir / f"{name}.inp"
    write_inp(mesh, path)
    # Parse the file that was actually written.  ``--mesh-dir`` is intentionally
    # allowed to point outside the package so smoke/CI runs leave the checkout
    # clean; an absolute filename is also accepted by the legacy mesh reader.
    parsed = read_inp_mesh(PROJECT_ROOT, str(path.resolve()))
    return {
        "mesh_name": name,
        "filename": str(path.resolve()),
        "path": str(path.resolve()),
        "n_nodes": int(parsed.tnn),
        "n_elements": int(parsed.tne),
        "n_interface_elements": int(parsed.ele_int.size),
    }


def admissible_bulk_database_size(points_per_axis: int) -> int:
    """Count nominal F-grid states retained by det(F)>0 without building states."""
    n = int(points_per_axis)
    diag = np.linspace(1.0e-4, 2.0, n, dtype=np.float64)
    shear = np.linspace(-1.0, 1.0, n, dtype=np.float64)
    diagonal_products = np.multiply.outer(diag, diag).reshape(-1)
    shear_products = np.multiply.outer(shear, shear).reshape(-1)
    return int(np.count_nonzero(diagonal_products[:, None] > shear_products[None, :]))


def base_overrides(args: argparse.Namespace, mesh_info: dict[str, Any]) -> dict[str, Any]:
    load_factors = np.linspace(0.0, 1.0, int(args.steps) + 1, dtype=np.float64)
    values: dict[str, Any] = {
        "source_root": str(PROJECT_ROOT),
        "filename": str(mesh_info["filename"]),
        "case": "damage_no_memb",
        "memb_mode": "off",
        "loading_mode": "y_top",
        "y_coupling_mode": "exact",
        "load_path_factors": load_factors.tolist(),
        "BD": float(args.uy),
        "E_mod": float(args.bulk_E),
        "nu": float(args.nu),
        "bulk_kdtree_law": "neo_hookean_abaqus",
        "coh_damage_law": "bilinear",
        "coh_damage_mode": "data_driven",
        "coh_damage_quantize": False,
        "coh_damage_grid_n": int(args.damage_slices),
        "coh_history_slice_mode": "linear",
        "coh_history_query_use_actual_old_damage": False,
        "coh_damage_query_k": 1,
        "coh_damage_use_projected_delta": True,
        "cohesive_kt_override": float(args.cohesive_stiffness),
        "cohesive_kn_override": float(args.cohesive_stiffness),
        "cohesive_kp_override": float(args.cohesive_stiffness),
        "coh_bilinear_tmax": float(args.tmax),
        "coh_bilinear_Gc": float(args.gc),
        "Safe_Modulus_bulk": float(args.bulk_E),
        "Safe_Modulus_Coh": float(args.cohesive_stiffness),
        "Safe_Modulus_Coh_t": float(args.cohesive_stiffness),
        "Safe_Modulus_Coh_n": float(args.cohesive_stiffness),
        "bulk_db_diag_min": 1.0e-4,
        "bulk_db_diag_max": 2.0,
        "bulk_db_shear_min": -1.0,
        "bulk_db_shear_max": 1.0,
        "coh_db_dt_min": float(args.coh_dt_min),
        "coh_db_dt_max": float(args.coh_dt_max),
        "coh_db_dn_min": float(args.coh_dn_min),
        "coh_db_dn_max": float(args.coh_dn_max),
        "coh_db_dn_refine_enabled": False,
        "coh_db_dn_extra_refine_enabled": False,
        "coh_db_d0_refine_enabled": False,
        "coh_db_local_refine_enabled": False,
        "kdtree_leafsize": int(args.leafsize),
        "kdtree_workers": 1,
        "ngp": 4,
        "ngp_int": 2,
        "maxIter": int(args.max_iter),
        "tol": float(args.tol),
        "engineering_convergence": True,
        # A mixed analytic/KD-tree backend has an irreducible positive database
        # distance in its discrete half.  Therefore the all-analytic distance
        # gate is not a valid stopping condition here; index stability and the
        # local compatibility error remain active and are reported per step.
        "analytic_distance_convergence_tol": 1.0e30,
        "enable_plots": False,
        "save_plots": False,
        "write_outputs": False,
        "show_progress": bool(args.show_progress),
    }
    return {key: value for key, value in values.items() if key in CONFIG_KEYS}


def _prepend_zero_reaction(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty or float(frame["U_load"].iloc[0]) <= 1.0e-15:
        return frame
    zero = {column: 0.0 for column in frame.columns}
    zero["Step"] = 0
    zero["LoadFactor"] = 0.0
    return pd.concat([pd.DataFrame([zero]), frame], ignore_index=True)


def damage_curve(history: pd.DataFrame) -> pd.DataFrame:
    if history.empty:
        return pd.DataFrame(
            columns=["Step", "LoadFactor", "U_load", "max_damage", "mean_damage"]
        )
    curve = (
        history.groupby("Step", as_index=False)
        .agg(
            LoadFactor=("LoadFraction", "first"),
            U_load=("PrescribedDisplacement", "first"),
            max_damage=("Damage", "max"),
            mean_damage=("Damage", "mean"),
        )
        .sort_values("Step", kind="stable")
    )
    if float(curve["U_load"].iloc[0]) > 1.0e-15:
        curve = pd.concat(
            [
                pd.DataFrame(
                    [
                        {
                            "Step": 0,
                            "LoadFactor": 0.0,
                            "U_load": 0.0,
                            "max_damage": 0.0,
                            "mean_damage": 0.0,
                        }
                    ]
                ),
                curve,
            ],
            ignore_index=True,
        )
    return curve


def final_damage_profile(history: pd.DataFrame) -> pd.DataFrame:
    if history.empty:
        return pd.DataFrame(columns=["InterfaceIndex", "s", "damage"])
    final = history[history["Step"] == int(history["Step"].max())]
    profile = (
        final.groupby("InterfaceIndex", as_index=False)["Damage"]
        .mean()
        .rename(columns={"Damage": "damage"})
        .sort_values("InterfaceIndex", kind="stable")
        .reset_index(drop=True)
    )
    profile["s"] = (
        np.arange(profile.shape[0], dtype=np.float64) + 0.5
    ) / max(profile.shape[0], 1)
    return profile


def case_complete(case_dir: Path) -> bool:
    return all(
        (case_dir / name).exists()
        for name in (
            "summary.json",
            "reaction.csv",
            "damage_history.csv",
            "damage_profile.csv",
            "convergence.csv",
        )
    )


def run_case(
    args: argparse.Namespace,
    mesh_info: dict[str, Any],
    *,
    case_id: str,
    family: str,
    label: str,
    bulk_points: int | None,
    n_delta: int | None,
) -> dict[str, Any]:
    case_dir = args.out_dir / case_id
    if case_complete(case_dir) and not args.force:
        print(f"[reuse] {case_id}", flush=True)
        return json.loads((case_dir / "summary.json").read_text(encoding="utf-8"))

    case_dir.mkdir(parents=True, exist_ok=True)
    overrides = base_overrides(args, mesh_info)
    if family == "reference":
        overrides.update(
            {
                "bulk_projection_mode": "analytic",
                "coh_projection_mode": "analytic",
            }
        )
    elif family == "bulk":
        if bulk_points is None:
            raise ValueError("bulk convergence case requires bulk_points")
        overrides.update(
            {
                "bulk_projection_mode": "kdtree",
                "bulk_db_points_per_axis": int(bulk_points) - 1,
                "coh_projection_mode": "analytic",
            }
        )
    elif family == "cohesive":
        if n_delta is None:
            raise ValueError("cohesive convergence case requires n_delta")
        overrides.update(
            {
                "bulk_projection_mode": "analytic",
                "coh_projection_mode": "kdtree",
                "coh_kdtree_mode": "history_slice",
                "coh_history_database_source": "generated",
                "coh_db_dt_points": int(n_delta) - 1,
                "coh_db_dn_points": int(n_delta) - 1,
            }
        )
    else:
        raise ValueError(f"unknown family {family!r}")

    cfg = load_run_config(
        None,
        overrides=overrides,
        default_source_root=PROJECT_ROOT,
    )
    (case_dir / "resolved_config.json").write_text(
        json.dumps(cfg.to_dict(), indent=2),
        encoding="utf-8",
    )
    print(f"[run] {case_id}: {label}", flush=True)
    tic = time.perf_counter()
    result = solve_transient_medd(cfg)
    elapsed = time.perf_counter() - tic

    reaction = _prepend_zero_reaction(reaction_frame(result))
    history = interface_history_frame(result)
    damage = damage_curve(history)
    profile = final_damage_profile(history)
    convergence = convergence_frame(result)
    state = interface_state_frame(result)

    reaction.to_csv(case_dir / "reaction.csv", index=False)
    damage.to_csv(case_dir / "damage_history.csv", index=False)
    profile.to_csv(case_dir / "damage_profile.csv", index=False)
    convergence.to_csv(case_dir / "convergence.csv", index=False)

    force_col = "CohesiveOpeningForce_Y"
    total_iterations = int(convergence["Iteration"].sum())
    bulk_nominal = int(bulk_points**4) if bulk_points is not None else 0
    bulk_admissible = (
        admissible_bulk_database_size(int(bulk_points))
        if bulk_points is not None
        else 0
    )
    active_slice_points = int(n_delta**2) if n_delta is not None else 0
    total_cohesive_rows = active_slice_points * int(args.damage_slices)
    summary: dict[str, Any] = {
        "case_id": case_id,
        "family": family,
        "label": label,
        "bulk_points_per_axis": bulk_points,
        "bulk_nominal_database_size": bulk_nominal,
        "bulk_admissible_database_size": bulk_admissible,
        "n_delta": n_delta,
        "cohesive_active_slice_size": active_slice_points,
        "cohesive_damage_slices": int(args.damage_slices) if n_delta is not None else 0,
        "cohesive_total_database_rows": total_cohesive_rows,
        "n_elements": int(mesh_info["n_elements"]),
        "n_interface_elements": int(mesh_info["n_interface_elements"]),
        "elapsed_s": float(elapsed),
        "solver_iteration_wall_s": float(result.solver_wall_time),
        "setup_and_database_wall_s": float(max(elapsed - result.solver_wall_time, 0.0)),
        "total_iterations": total_iterations,
        "all_steps_converged": bool(all(result.step_converged_history or [])),
        "peak_force": float(reaction[force_col].max()),
        "final_force": float(reaction[force_col].iloc[-1]),
        "final_max_damage": float(state["Damage"].max()),
        "final_mean_damage": float(state["Damage"].mean()),
        "case_dir": str(case_dir.resolve()),
    }
    (case_dir / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    del result
    gc.collect()
    return summary


def normalized_rmse(x: np.ndarray, y: np.ndarray, xr: np.ndarray, yr: np.ndarray) -> float:
    y_ref = np.interp(x, xr, yr)
    scale = max(float(np.max(np.abs(yr))), 1.0e-12)
    return float(np.sqrt(np.mean((y - y_ref) ** 2)) / scale)


def attach_reference_errors(rows: list[dict[str, Any]], out_dir: Path) -> pd.DataFrame:
    ref_row = next(row for row in rows if row["family"] == "reference")
    ref_dir = Path(str(ref_row["case_dir"]))
    ref_force = pd.read_csv(ref_dir / "reaction.csv")
    ref_damage = pd.read_csv(ref_dir / "damage_history.csv")
    ref_profile = pd.read_csv(ref_dir / "damage_profile.csv")
    force_col = "CohesiveOpeningForce_Y"

    output: list[dict[str, Any]] = []
    for row in rows:
        case_dir = Path(str(row["case_dir"]))
        force = pd.read_csv(case_dir / "reaction.csv")
        damage = pd.read_csv(case_dir / "damage_history.csv")
        profile = pd.read_csv(case_dir / "damage_profile.csv")
        enriched = dict(row)
        enriched["force_curve_nrmse"] = normalized_rmse(
            force["U_load"].to_numpy(float),
            force[force_col].to_numpy(float),
            ref_force["U_load"].to_numpy(float),
            ref_force[force_col].to_numpy(float),
        )
        enriched["max_damage_curve_rmse"] = normalized_rmse(
            damage["U_load"].to_numpy(float),
            damage["max_damage"].to_numpy(float),
            ref_damage["U_load"].to_numpy(float),
            ref_damage["max_damage"].to_numpy(float),
        )
        enriched["final_damage_profile_rmse"] = normalized_rmse(
            profile["s"].to_numpy(float),
            profile["damage"].to_numpy(float),
            ref_profile["s"].to_numpy(float),
            ref_profile["damage"].to_numpy(float),
        )
        enriched["peak_force_relative_error"] = abs(
            float(row["peak_force"]) - float(ref_row["peak_force"])
        ) / max(abs(float(ref_row["peak_force"])), 1.0e-12)
        enriched["final_max_damage_absolute_error"] = abs(
            float(row["final_max_damage"]) - float(ref_row["final_max_damage"])
        )
        output.append(enriched)
    frame = pd.DataFrame(output)
    frame.to_csv(out_dir / "database_convergence_summary.csv", index=False)
    return frame


def collect_long_curves(summary: pd.DataFrame, out_dir: Path) -> None:
    force_frames: list[pd.DataFrame] = []
    damage_frames: list[pd.DataFrame] = []
    profile_frames: list[pd.DataFrame] = []
    for row in summary.to_dict("records"):
        case_dir = Path(str(row["case_dir"]))
        identity = {
            "case_id": row["case_id"],
            "family": row["family"],
            "label": row["label"],
        }
        force_frames.append(pd.read_csv(case_dir / "reaction.csv").assign(**identity))
        damage_frames.append(pd.read_csv(case_dir / "damage_history.csv").assign(**identity))
        profile_frames.append(pd.read_csv(case_dir / "damage_profile.csv").assign(**identity))
    pd.concat(force_frames, ignore_index=True).to_csv(
        out_dir / "database_convergence_force_curves.csv", index=False
    )
    pd.concat(damage_frames, ignore_index=True).to_csv(
        out_dir / "database_convergence_damage_curves.csv", index=False
    )
    pd.concat(profile_frames, ignore_index=True).to_csv(
        out_dir / "database_convergence_damage_profiles.csv", index=False
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Database convergence of MEDD force and damage at fixed mesh."
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--mesh-dir",
        type=Path,
        default=PROJECT_ROOT / "ABAQUS_FILE" / "generated_meshes",
    )
    parser.add_argument("--bulk-points", type=int, nargs="+", default=[21, 31, 41])
    parser.add_argument("--n-delta", type=int, nargs="+", default=[21, 41, 81])
    parser.add_argument("--damage-slices", type=int, default=301)
    parser.add_argument("--length", type=float, default=20.0)
    parser.add_argument("--adherend-height", type=float, default=4.0)
    parser.add_argument("--nx", type=int, default=80)
    parser.add_argument("--ny-adherend", type=int, default=4)
    parser.add_argument("--uy", type=float, default=0.2)
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--bulk-E", type=float, default=10000.0)
    parser.add_argument("--nu", type=float, default=0.3)
    parser.add_argument("--cohesive-stiffness", type=float, default=50.0)
    parser.add_argument("--tmax", type=float, default=1.0)
    parser.add_argument("--gc", type=float, default=0.4)
    parser.add_argument("--coh-dt-min", type=float, default=-0.02)
    parser.add_argument("--coh-dt-max", type=float, default=0.02)
    parser.add_argument("--coh-dn-min", type=float, default=-0.02)
    parser.add_argument("--coh-dn-max", type=float, default=0.22)
    parser.add_argument("--leafsize", type=int, default=32)
    parser.add_argument("--max-iter", type=int, default=500)
    parser.add_argument("--tol", type=float, default=1.0e-6)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--show-progress", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.smoke:
        args.bulk_points = [11]
        args.n_delta = [11]
        args.damage_slices = 21
        args.nx = 12
        args.ny_adherend = 2
        args.steps = 4
        args.out_dir = args.out_dir / "smoke"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.mesh_dir.mkdir(parents=True, exist_ok=True)
    mesh_info = ensure_mesh(args)
    pd.DataFrame([mesh_info]).to_csv(args.out_dir / "mesh_summary.csv", index=False)

    rows: list[dict[str, Any]] = []
    rows.append(
        run_case(
            args,
            mesh_info,
            case_id="analytic_reference",
            family="reference",
            label="Analytic reference",
            bulk_points=None,
            n_delta=None,
        )
    )
    for points in args.bulk_points:
        rows.append(
            run_case(
                args,
                mesh_info,
                case_id=f"bulk_n{int(points)}",
                family="bulk",
                label=rf"Bulk ${int(points)}^4$",
                bulk_points=int(points),
                n_delta=None,
            )
        )
    for n_delta in args.n_delta:
        rows.append(
            run_case(
                args,
                mesh_info,
                case_id=f"cohesive_ndelta{int(n_delta)}",
                family="cohesive",
                label=rf"Cohesive $N_\Delta={int(n_delta)}$",
                bulk_points=None,
                n_delta=int(n_delta),
            )
        )

    summary = attach_reference_errors(rows, args.out_dir)
    collect_long_curves(summary, args.out_dir)
    manifest = {
        "design": "one-factor-at-a-time against fully analytic projection",
        "fixed_solver_chain": "5-18 KDdd normal-opening cohesive benchmark",
        "load_steps": int(args.steps),
        "bulk_cases": [int(value) for value in args.bulk_points],
        "cohesive_n_delta_cases": [int(value) for value in args.n_delta],
        "damage_slices_fixed": int(args.damage_slices),
        "mixed_backend_stopping_rule": (
            "nearest-neighbour index stability plus local compatibility error; "
            "the all-analytic zero-distance gate is disabled"
        ),
        "force_error_definition": "RMSE divided by maximum absolute analytic force",
        "damage_error_definition": "absolute RMSE against analytic maximum-damage history",
        "force_curve": str(args.out_dir / "database_convergence_force_curves.csv"),
        "damage_curve": str(args.out_dir / "database_convergence_damage_curves.csv"),
        "damage_profiles": str(args.out_dir / "database_convergence_damage_profiles.csv"),
        "summary": str(args.out_dir / "database_convergence_summary.csv"),
    }
    (args.out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(
        summary[
            [
                "case_id",
                "bulk_admissible_database_size",
                "cohesive_active_slice_size",
                "peak_force",
                "final_max_damage",
                "force_curve_nrmse",
                "max_damage_curve_rmse",
                "all_steps_converged",
                "elapsed_s",
            ]
        ].to_string(index=False),
        flush=True,
    )
    print(args.out_dir / "database_convergence_summary.csv", flush=True)


if __name__ == "__main__":
    main()
