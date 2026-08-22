"""Small, public post-processing closure for the damage-interface examples."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def convergence_frame(result) -> pd.DataFrame:
    rows: list[dict[str, float | int | bool]] = []
    metrics = result.step_metric_history
    n_steps = len(metrics["MaxErr"])
    converged = result.step_converged_history or [False] * n_steps
    for i in range(n_steps):
        max_err = metrics["MaxErr"][i]
        unconv = metrics.get("NumUnconv", [[] for _ in range(n_steps)])[i]
        row: dict[str, float | int | bool] = {
            "Step": i + 1,
            "LoadFactor": float(result.load_factors[i + 1]),
            "PrescribedDisplacement": float(result.load_factors[i + 1] * result.config.BD),
            "Iteration": len(max_err),
            "FinalMaxErr": float(max_err[-1]) if max_err else np.nan,
            "MinMaxErr": float(np.min(max_err)) if max_err else np.nan,
            "FinalUnconv": int(unconv[-1]) if unconv else -1,
            "Converged": bool(converged[i]) if i < len(converged) else False,
        }
        for key in ("DisTotal", "DisBulkF", "DisBulkP", "DisInterface", "DisMembrane"):
            vals = metrics.get(key, [[] for _ in range(n_steps)])[i]
            row[key] = float(vals[-1]) if vals else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def interface_state_frame(result) -> pd.DataFrame:
    rows: list[dict[str, float | int]] = []
    elem_ids = np.asarray(result.mesh.ele_int, dtype=int)
    for i in range(result.states.delta.shape[0]):
        for gp in range(result.states.delta.shape[1]):
            rows.append({
                "ElementID": int(elem_ids[i]), "GPID": gp + 1,
                "Delta_t": float(result.states.delta[i, gp, 0]),
                "Delta_n": float(result.states.delta[i, gp, 1]),
                "Traction_t": float(result.states.trac[i, gp, 0]),
                "Traction_n": float(result.states.trac[i, gp, 1]),
                "Damage": float(result.states.d_int[i, gp]),
            })
    return pd.DataFrame(rows)


def interface_history_frame(result) -> pd.DataFrame:
    rows: list[dict[str, float | int]] = []
    states = result.state_history or []
    elem_ids = np.asarray(result.mesh.ele_int, dtype=int)
    for step_idx, state in enumerate(states, start=1):
        delta = np.mean(state.delta, axis=1)
        trac = np.mean(state.trac, axis=1)
        damage = np.mean(state.d_int, axis=1)
        load = float(result.load_factors[step_idx])
        for i, eid in enumerate(elem_ids):
            rows.append({
                "Step": step_idx, "PathPosition": step_idx / max(len(states), 1),
                "LoadFraction": load,
                "PrescribedDisplacement": float(load * result.config.BD),
                "ElementID": int(eid), "InterfaceIndex": i,
                "Delta_t": float(delta[i, 0]), "Delta_n": float(delta[i, 1]),
                "Traction_t": float(trac[i, 0]), "Traction_n": float(trac[i, 1]),
                "Damage": float(damage[i]),
            })
    return pd.DataFrame(rows)


def final_nodal_state_frame(result) -> pd.DataFrame:
    ids = np.asarray(result.mesh.node_ids, dtype=int)
    xy0 = np.asarray(result.mesh.xy, dtype=np.float64)
    ux = np.asarray(result.U[0::2, -1], dtype=np.float64)
    uy = np.asarray(result.U[1::2, -1], dtype=np.float64)
    return pd.DataFrame({
        "NodeID": ids, "X0": xy0[:, 0], "Y0": xy0[:, 1],
        "Ux": ux, "Uy": uy, "U_mag": np.hypot(ux, uy),
        "X": xy0[:, 0] + ux, "Y": xy0[:, 1] + uy,
    })


def reaction_frame(result) -> pd.DataFrame:
    """Reconstruct the prescribed-boundary reaction used in Sec. 4.2.2."""
    from KDdd.fe import (
        assemble_initial_force_vectors, build_fe_precomp, prepare_coupling,
        reduce_full_vector,
    )

    pre = build_fe_precomp(result.mesh, result.config, result.materials, result.ele_type, result.ele_local_idx)
    coupling, _ = prepare_coupling(result.mesh, result.config, pre.barK_M)
    elem_lookup = {int(eid): idx for idx, eid in enumerate(result.mesh.element_ids.tolist())}
    lengths = []
    for eid in result.mesh.ele_int.tolist():
        nodes = result.mesh.element_node_pos[elem_lookup[int(eid)]]
        lengths.append(float(np.linalg.norm(result.mesh.xy[int(nodes[1])] - result.mesh.xy[int(nodes[0])])))
    lengths_arr = np.asarray(lengths, dtype=np.float64)
    rows = []
    for step_idx, state in enumerate(result.state_history or [], start=1):
        bar_fu, bar_ff = assemble_initial_force_vectors(state, pre, result.materials)
        bar_fu_red = reduce_full_vector(bar_fu, coupling.rep_eff, coupling.ndof_eff)
        bar_ff_red = reduce_full_vector(bar_ff, coupling.rep_eff, coupling.ndof_eff)
        u_red = np.zeros(coupling.ndof_eff, dtype=np.float64)
        u_red[coupling.rep_eff] = result.U[:, step_idx]
        residual = coupling.barK_eff @ u_red - bar_fu_red
        raw = float(np.sum(residual[coupling.prescribed_right_dofs_eff]))
        physical = float(np.sum(bar_ff_red[coupling.prescribed_right_dofs_eff]))
        trac_n = np.mean(state.trac[:, :, 1], axis=1) if state.trac.size else np.zeros(0)
        n = min(lengths_arr.size, trac_n.size)
        cohesive = float(np.sum(trac_n[:n] * lengths_arr[:n])) if n else 0.0
        load = float(result.load_factors[step_idx])
        rows.append({
            "Step": step_idx, "LoadFactor": load, "U_load": load * result.config.BD,
            "ReactionResidual_Y": raw, "OpeningForce_Y": abs(raw),
            "PhysicalInternalForce_Y": physical, "PhysicalOpeningForce_Y": abs(physical),
            "CohesiveIntegratedForce_Y": cohesive, "CohesiveOpeningForce_Y": abs(cohesive),
        })
    return pd.DataFrame(rows)


def summarize_result(case: str, cfg, result, elapsed: float) -> dict[str, Any]:
    conv = convergence_frame(result)
    iface = interface_state_frame(result)
    disp = np.hypot(result.U[0::2, -1], result.U[1::2, -1])
    return {
        "case": case,
        "mesh": str(cfg.filename),
        "alpha": float(cfg.alpha), "alpha_m": float(cfg.alpha_m),
        "damage_enabled": bool(cfg.damage_enabled),
        "membrane_enabled": bool(cfg.membrane_enabled),
        "steps": int(len(conv)),
        "total_iterations": int(conv["Iteration"].sum()),
        "converged_all_steps": bool(conv["Converged"].all()),
        "max_u": float(np.max(disp)),
        "mean_damage": float(iface["Damage"].mean()),
        "max_damage": float(iface["Damage"].max()),
        "solver_iteration_wall_s": float(result.solver_wall_time),
        "solve_call_wall_s": float(elapsed),
    }


def write_standard_outputs(result, output_dir, elapsed: float) -> dict[str, Any]:
    import json
    from pathlib import Path

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    convergence_frame(result).to_csv(out / "convergence.csv", index=False)
    interface_state_frame(result).to_csv(out / "interface_state.csv", index=False)
    interface_history_frame(result).to_csv(out / "interface_history.csv", index=False)
    final_nodal_state_frame(result).to_csv(out / "final_nodal_state.csv", index=False)
    summary = summarize_result(out.name, result.config, result, elapsed)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


__all__ = [
    "convergence_frame", "interface_state_frame", "interface_history_frame",
    "final_nodal_state_frame", "reaction_frame", "summarize_result",
    "write_standard_outputs",
]
