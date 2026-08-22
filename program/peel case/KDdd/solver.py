from __future__ import annotations

import math
import time
import os
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .config import RunConfig
from .fe import (
    FEPrecomp,
    MaterialParams,
    SparseLinearSolver,
    StateBundle,
    CouplingInfo,
    add_element_forces,
    assemble_initial_force_vectors,
    build_bulk_bm,
    build_fe_precomp,
    build_material_params,
    classify_elements,
    extract_interface_profiles,
    factorize_free_block,
    gauss_quadrature,
    initialize_states,
    prepare_coupling,
    shape_functions,
    vector_norm_last,
    edof_from_node_pos,
)
from .mesh import MeshData, read_inp_mesh
from .rebalance import rebalance_fixed_damage_analytic
from .projectors import (
    BulkProjectionOutput,
    ProjectorManager,
    _cohesive_failure_plane_diagnostics,
    _cohesive_series_response_batch,
    _cohesive_series_split_from_damage,
    _cohesive_uses_series_failure_plane,
)


def _windows_extended_path(path: Path | str) -> str:
    """Return an absolute path that is safe beyond the legacy MAX_PATH limit."""

    resolved = os.path.abspath(os.fspath(path))
    if os.name != "nt" or resolved.startswith("\\\\?\\"):
        return resolved
    if resolved.startswith("\\\\"):
        return "\\\\?\\UNC\\" + resolved[2:]
    return "\\\\?\\" + resolved


def _write_dataframe_csv(
    frame: pd.DataFrame,
    path: Path | str,
    *,
    index: bool = False,
) -> None:
    """Write a CSV through the Windows extended-length path namespace."""

    output_path = Path(path)
    os.makedirs(_windows_extended_path(output_path.parent), exist_ok=True)
    frame.to_csv(_windows_extended_path(output_path), index=index)


def _resolved_solver_progress_path(cfg: RunConfig) -> Path | None:
    raw = getattr(cfg, "solver_progress_path", None)
    if raw is None or not str(raw).strip():
        return None
    path = Path(str(raw)).expanduser()
    if not path.is_absolute():
        path = Path(__file__).resolve().parents[1] / path
    return path


def _append_solver_progress(
    path: Path | None,
    payload: dict[str, float | int | str | bool],
    *,
    reset: bool = False,
) -> None:
    if path is None:
        return
    os.makedirs(_windows_extended_path(path.parent), exist_ok=True)
    mode = "w" if reset else "a"
    with open(
        _windows_extended_path(path),
        mode,
        encoding="utf-8",
        newline="\n",
    ) as stream:
        stream.write(json.dumps(payload, ensure_ascii=False) + "\n")
        stream.flush()


# =============================================================================
# Data Structures
# =============================================================================

class MatrixProduct(Protocol):
    def __matmul__(self, other: np.ndarray) -> np.ndarray:
        ...


@dataclass(slots=True)
class QueryCloudBundle:
    step_idx: int
    iter_idx: int
    load_factor: float
    bulk_strong_query: np.ndarray | None = None
    bulk_weak_query: np.ndarray | None = None
    bulk_strong_projected: np.ndarray | None = None
    bulk_weak_projected: np.ndarray | None = None
    bulk_strong_idx: np.ndarray | None = None
    bulk_weak_idx: np.ndarray | None = None
    cohesive_delta_trial: np.ndarray | None = None
    cohesive_trac_trial: np.ndarray | None = None
    cohesive_damage_old: np.ndarray | None = None
    cohesive_history_delta: np.ndarray | None = None
    cohesive_delta_star: np.ndarray | None = None
    cohesive_trac_star: np.ndarray | None = None
    cohesive_damage_new: np.ndarray | None = None
    cohesive_idx: np.ndarray | None = None
    membrane_query: np.ndarray | None = None
    membrane_projected: np.ndarray | None = None
    membrane_idx: np.ndarray | None = None


@dataclass(slots=True)
class SolverResult:
    config: RunConfig
    mesh: MeshData
    materials: MaterialParams
    ele_type: np.ndarray
    ele_local_idx: np.ndarray
    U: np.ndarray
    Lamu: np.ndarray
    states: StateBundle
    xy_deformed: np.ndarray
    x_int_bot: np.ndarray
    y_int_bot: np.ndarray
    x_int_top: np.ndarray
    y_int_top: np.ndarray
    step_error_history: list[list[float]]
    step_distance_history: list[list[float]]
    step_metric_history: dict[str, list[list[float]]]
    solver_wall_time: float
    load_factors: np.ndarray
    damage_history: list[np.ndarray] | None = None
    state_history: list[StateBundle] | None = None
    query_cloud_history: list[QueryCloudBundle] | None = None
    release_history: list[dict[str, float | int]] | None = None
    cohesive_reference_weight_history: list[np.ndarray] | None = None
    step_converged_history: list[bool] | None = None
    rebalance_history: list[dict[str, float | int | bool]] | None = None
    adaptive_cutback_history: list[dict[str, float | int | str]] | None = None
    adaptive_total_wall_time: float | None = None


class LoadStepRejectedError(RuntimeError):
    """Raised before a mechanically inadmissible load step is committed."""

    def __init__(
        self,
        *,
        step: int,
        load_factor: float,
        reason: str,
    ) -> None:
        self.step = int(step)
        self.load_factor = float(load_factor)
        self.reason = str(reason)
        super().__init__(
            "Load step "
            f"{self.step} at load factor {self.load_factor:.8g} was not "
            f"committed: {self.reason}."
        )


@dataclass(slots=True)
class LinearSystemContext:
    barFu_full: np.ndarray
    barFf_full: np.ndarray
    barFu_red: np.ndarray
    barFf_red: np.ndarray
    coupling: CouplingInfo
    lu_free: SparseLinearSolver
    k_fp: MatrixProduct

    def copy(self) -> "LinearSystemContext":
        return LinearSystemContext(
            barFu_full=self.barFu_full.copy(),
            barFf_full=self.barFf_full.copy(),
            barFu_red=self.barFu_red.copy(),
            barFf_red=self.barFf_red.copy(),
            coupling=self.coupling,
            lu_free=self.lu_free,
            k_fp=self.k_fp,
        )


def _interface_current_normal_gap(
    mesh: MeshData,
    pre: FEPrecomp,
    U_full: np.ndarray,
    alpha_m: float,
) -> list[dict[str, float | int]]:
    if pre.interface.edof.shape[0] == 0:
        return []

    gp, _ = np.polynomial.legendre.leggauss(pre.interface.vol.shape[1])
    rows: list[dict[str, float | int]] = []
    for local, en in enumerate(pre.interface.en_pos.tolist()):
        gnn_pos = mesh.element_node_pos[int(en)]
        xy0 = mesh.xy[gnn_pos]
        xy = xy0 + U_full[pre.interface.edof[local]].reshape(4, 2)

        ref_t = (1.0 - alpha_m) * (xy0[1] - xy0[0]) + alpha_m * (xy0[2] - xy0[3])
        ref_len = float(np.linalg.norm(ref_t))
        cur_t = (1.0 - alpha_m) * (xy[1] - xy[0]) + alpha_m * (xy[2] - xy[3])
        cur_len = float(np.linalg.norm(cur_t))
        if ref_len <= 1.0e-14 or cur_len <= 1.0e-14:
            continue
        t_ref = ref_t / ref_len
        n_ref = np.asarray([-ref_t[1], ref_t[0]], dtype=np.float64) / ref_len
        n_cur = np.asarray([-cur_t[1], cur_t[0]], dtype=np.float64) / cur_len
        if float(np.dot(n_cur, n_ref)) < 0.0:
            n_cur = -n_cur

        for gp_id, z in enumerate(gp.tolist()):
            n1 = 0.5 * (1.0 - float(z))
            n2 = 0.5 * (1.0 + float(z))
            left0 = n1 * xy0[0] + n2 * xy0[1]
            right0 = n1 * xy0[3] + n2 * xy0[2]
            left = n1 * xy[0] + n2 * xy[1]
            right = n1 * xy[3] + n2 * xy[2]
            center0 = (1.0 - alpha_m) * left0 + alpha_m * right0
            center = (1.0 - alpha_m) * left + alpha_m * right
            gap = right - left
            rows.append(
                {
                    "ElementID": int(mesh.element_ids[int(en)]),
                    "GPID": int(gp_id + 1),
                    "Initial_X": float(center0[0]),
                    "Initial_Y": float(center0[1]),
                    "Center_X": float(center[0]),
                    "Center_Y": float(center[1]),
                    "Gap_X": float(gap[0]),
                    "Gap_Y": float(gap[1]),
                    "Normal_ref_X": float(n_ref[0]),
                    "Normal_ref_Y": float(n_ref[1]),
                    "Normal_cur_X": float(n_cur[0]),
                    "Normal_cur_Y": float(n_cur[1]),
                    "Gap_reference_n": float(np.dot(gap, n_ref)),
                    "Gap_current_n": float(np.dot(gap, n_cur)),
                    "Integration_Weight": float(pre.interface.vol[local, gp_id]),
                }
            )
    return rows


def _cohesive_kinematics_mode(cfg: RunConfig) -> str:
    return str(getattr(cfg, "cohesive_kinematics", "reference")).strip().lower()


def _bulk_stiffness_kinematics_mode(cfg: RunConfig) -> str:
    mode = str(getattr(cfg, "bulk_stiffness_kinematics", "reference")).strip().lower()
    if mode in {"current", "current_secant", "updated", "updated_secant"}:
        return "current_secant"
    return "reference"


def _reference_stiffness_from_arrays(
    edof: np.ndarray,
    bm: np.ndarray,
    vol: np.ndarray,
    kref: np.ndarray,
    shape: tuple[int, int],
) -> sp.csc_matrix:
    if edof.shape[0] == 0 or bm.size == 0:
        return sp.csc_matrix(shape, dtype=np.float64)

    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    vals: list[np.ndarray] = []
    for local in range(edof.shape[0]):
        dofs = edof[int(local)]
        ke = np.zeros((dofs.size, dofs.size), dtype=np.float64)
        for gp_id in range(bm.shape[1]):
            ke += bm[int(local), int(gp_id)] @ kref @ bm[int(local), int(gp_id)].T * float(vol[int(local), int(gp_id)])
        rows.append(np.repeat(dofs, dofs.size))
        cols.append(np.tile(dofs, dofs.size))
        vals.append(ke.reshape(-1))

    if not vals:
        return sp.csc_matrix(shape, dtype=np.float64)
    return sp.csc_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=shape,
    )


def _bulk_reference_stiffness_from_pre(pre: FEPrecomp, mats: MaterialParams) -> sp.csc_matrix:
    shape = pre.barK_M.shape
    return (
        _reference_stiffness_from_arrays(pre.bulk_strong.edof, pre.bulk_strong.Bm, pre.bulk_strong.vol, mats.Kref_s, shape)
        + _reference_stiffness_from_arrays(pre.bulk_weak.edof, pre.bulk_weak.Bm, pre.bulk_weak.vol, mats.Kref_w, shape)
    ).tocsc()


def _current_bulk_arrays(mesh: MeshData, pre_bulk, U_full: np.ndarray, cfg: RunConfig) -> tuple[np.ndarray, np.ndarray]:
    bm = np.zeros_like(pre_bulk.Bm)
    vol = np.zeros_like(pre_bulk.vol)
    if pre_bulk.edof.shape[0] == 0:
        return bm, vol

    glz, glw, gp, _ = gauss_quadrature(cfg.ngp, cfg.ngp_int)
    _, dphi = shape_functions(glz, gp)
    for local, en in enumerate(pre_bulk.en_pos.tolist()):
        node_pos = mesh.element_node_pos[int(en)]
        xy0 = mesh.xy[node_pos]
        u_elem = U_full[pre_bulk.edof[int(local)]].reshape(4, 2)
        xy = xy0 + u_elem
        for gp_id in range(pre_bulk.Bm.shape[1]):
            jcbn = xy.T @ dphi[int(gp_id)]
            det_j = float(np.linalg.det(jcbn))
            if (not np.isfinite(det_j)) or det_j <= 1.0e-14:
                bm[int(local), int(gp_id)] = pre_bulk.Bm[int(local), int(gp_id)]
                vol[int(local), int(gp_id)] = pre_bulk.vol[int(local), int(gp_id)]
                continue
            bc = dphi[int(gp_id)] @ np.linalg.inv(jcbn)
            bm[int(local), int(gp_id)] = build_bulk_bm(bc)
            vol[int(local), int(gp_id)] = float(glw[int(gp_id)]) * det_j
    return bm, vol


def _current_bulk_reference_stiffness(
    mesh: MeshData,
    pre: FEPrecomp,
    mats: MaterialParams,
    U_full: np.ndarray,
    cfg: RunConfig,
) -> sp.csc_matrix:
    strong_bm, strong_vol = _current_bulk_arrays(mesh, pre.bulk_strong, U_full, cfg)
    weak_bm, weak_vol = _current_bulk_arrays(mesh, pre.bulk_weak, U_full, cfg)
    shape = pre.barK_M.shape
    return (
        _reference_stiffness_from_arrays(pre.bulk_strong.edof, strong_bm, strong_vol, mats.Kref_s, shape)
        + _reference_stiffness_from_arrays(pre.bulk_weak.edof, weak_bm, weak_vol, mats.Kref_w, shape)
    ).tocsc()


def _barK_with_current_bulk_reference(
    mesh: MeshData,
    pre: FEPrecomp,
    mats: MaterialParams,
    U_full: np.ndarray,
    cfg: RunConfig,
    initial_bulk_reference: sp.csc_matrix | None = None,
    base_barK: sp.csc_matrix | None = None,
) -> sp.csc_matrix:
    base = pre.barK_M if base_barK is None else base_barK
    initial = _bulk_reference_stiffness_from_pre(pre, mats) if initial_bulk_reference is None else initial_bulk_reference
    current = _current_bulk_reference_stiffness(mesh, pre, mats, U_full, cfg)
    blend = min(max(float(getattr(cfg, "bulk_stiffness_current_blend", 1.0)), 0.0), 1.0)
    return (base - blend * initial + blend * current).tocsc()


def _current_corotational_cohesive_kinematics(
    mesh: MeshData,
    pre: FEPrecomp,
    U_full: np.ndarray,
    alpha_m: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return local gap, current co-rotational B, and reference line weights.

    The tangent/normal basis is updated from the current cohesive midline. The
    tangent derivative is intentionally ignored, so this is a co-rotational
    secant kinematics rather than a full consistent geometric tangent.
    """
    shape = pre.interface.vol.shape
    delta = np.zeros((shape[0], shape[1], 2), dtype=np.float64)
    bm = np.zeros((shape[0], shape[1], 8, 2), dtype=np.float64)
    vol = pre.interface.vol.copy()
    if pre.interface.edof.shape[0] == 0:
        return delta, bm, vol

    gp, _ = np.polynomial.legendre.leggauss(shape[1])
    ll = np.asarray(
        [
            [-1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    for local, en in enumerate(pre.interface.en_pos.tolist()):
        node_pos = mesh.element_node_pos[int(en)]
        xy0 = mesh.xy[node_pos]
        u_elem = U_full[pre.interface.edof[int(local)]]
        xy = xy0 + u_elem.reshape(4, 2)

        ref_t = (1.0 - alpha_m) * (xy0[1] - xy0[0]) + alpha_m * (xy0[2] - xy0[3])
        cur_t = (1.0 - alpha_m) * (xy[1] - xy[0]) + alpha_m * (xy[2] - xy[3])
        ref_len = float(np.linalg.norm(ref_t))
        cur_len = float(np.linalg.norm(cur_t))
        if ref_len <= 1.0e-14 or cur_len <= 1.0e-14:
            bm[int(local)] = pre.interface.Bm_coh[int(local)]
            vol[int(local)] = pre.interface.vol[int(local)]
            delta[int(local)] = np.einsum("gki,i->gk", pre.interface.Bm_coh_t[int(local)], u_elem)
            continue

        t_cur = cur_t / cur_len
        n_cur = np.asarray([-t_cur[1], t_cur[0]], dtype=np.float64)
        n_ref = np.asarray([-ref_t[1], ref_t[0]], dtype=np.float64) / ref_len
        if float(np.dot(n_cur, n_ref)) < 0.0:
            t_cur = -t_cur
            n_cur = -n_cur
        r2 = np.asarray([[t_cur[0], t_cur[1]], [n_cur[0], n_cur[1]]], dtype=np.float64)
        rr = np.zeros((8, 8), dtype=np.float64)
        for i_node in range(4):
            rr[2 * i_node : 2 * i_node + 2, 2 * i_node : 2 * i_node + 2] = r2

        for gp_id, z in enumerate(gp.tolist()):
            n1 = 0.5 * (1.0 - float(z))
            n2 = 0.5 * (1.0 + float(z))
            nn = np.asarray([[n1, 0.0, n2, 0.0], [0.0, n1, 0.0, n2]], dtype=np.float64)
            b_cur = (nn @ ll @ rr).T
            bm[int(local), int(gp_id)] = b_cur
            delta[int(local), int(gp_id)] = b_cur.T @ u_elem
    return delta, bm, vol


def _cohesive_reference_stiffness_from_bm(
    pre: FEPrecomp,
    mats: MaterialParams,
    bm_coh: np.ndarray,
    vol: np.ndarray,
    weights: np.ndarray | None = None,
) -> sp.csc_matrix:
    if bm_coh.size == 0:
        return sp.csc_matrix(pre.barK_M.shape, dtype=np.float64)
    if weights is None:
        w = np.ones(vol.shape, dtype=np.float64)
    else:
        w = np.clip(np.asarray(weights, dtype=np.float64), 0.0, 1.0)
        if w.shape != vol.shape:
            w = np.ones(vol.shape, dtype=np.float64)

    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    vals: list[np.ndarray] = []
    for local in range(bm_coh.shape[0]):
        if not np.any(w[int(local)] > 1.0e-14):
            continue
        edof = pre.interface.edof[int(local)]
        ke = np.zeros((edof.size, edof.size), dtype=np.float64)
        for gp_id in range(bm_coh.shape[1]):
            if w[int(local), int(gp_id)] <= 1.0e-14:
                continue
            b_coh = bm_coh[int(local), int(gp_id)]
            ke += (
                float(w[int(local), int(gp_id)])
                * b_coh
                @ mats.Kref_int
                @ b_coh.T
                * float(vol[int(local), int(gp_id)])
            )
        rows.append(np.repeat(edof, edof.size))
        cols.append(np.tile(edof, edof.size))
        vals.append(ke.reshape(-1))

    if not vals:
        return sp.csc_matrix(pre.barK_M.shape, dtype=np.float64)
    return sp.csc_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=pre.barK_M.shape,
    )


def _barK_with_current_cohesive_reference(
    pre: FEPrecomp,
    mats: MaterialParams,
    bm_coh: np.ndarray,
    vol: np.ndarray,
    weights: np.ndarray | None,
    base_barK: sp.csc_matrix | None = None,
    degrade_membrane: bool = False,
) -> sp.csc_matrix:
    base = pre.barK_M if base_barK is None else base_barK
    initial = _cohesive_reference_stiffness_for_weights(pre, mats, np.ones_like(pre.interface.vol))
    current = _cohesive_reference_stiffness_from_bm(pre, mats, bm_coh, vol, weights)
    updated = base - initial + current
    if degrade_membrane and weights is not None:
        release_weights = 1.0 - np.clip(np.asarray(weights, dtype=np.float64), 0.0, 1.0)
        updated = updated - _membrane_reference_stiffness_for_weights(
            pre,
            mats,
            release_weights,
        )
    return updated.tocsc()


def _current_cohesive_reference_weights(
    pre: FEPrecomp,
    cfg: RunConfig,
    cohesive_reference_weight: np.ndarray | None,
    released_interface_mask: np.ndarray | None,
    released_reference_factor: float,
) -> np.ndarray:
    shape = pre.interface.vol.shape
    if shape[0] == 0:
        return np.ones(shape, dtype=np.float64)
    if _coh_front_release_mode(cfg) == "continuous" and cohesive_reference_weight is not None:
        weights = np.clip(np.asarray(cohesive_reference_weight, dtype=np.float64), 0.0, 1.0)
        if weights.shape == shape:
            return weights
    if released_interface_mask is not None and np.asarray(released_interface_mask).shape == shape:
        factor = min(max(float(released_reference_factor), 0.0), 1.0)
        return np.where(np.asarray(released_interface_mask, dtype=bool), factor, 1.0)
    return np.ones(shape, dtype=np.float64)


def _cohesive_projection_reference_weights(
    cfg: RunConfig,
    reference_weights: np.ndarray,
    released_interface_mask: np.ndarray | None,
) -> np.ndarray:
    """Return the weights that must enter the cohesive material projection.

    In threshold-release mode, an already released integration point is
    projected only as a temporary bookkeeping state: immediately after the
    projection, ``_apply_cohesive_front_release`` replaces its opening target
    by the compatible opening and its tensile/shear traction by zero.  A
    non-unit KDTree metric is therefore both unnecessary and mathematically
    irrelevant for those rows.  Restoring unit query weights keeps the
    standard KDTree index valid without changing any accepted released state.

    Continuous release is different: its non-unit weights act on unreleased
    material projections and require a genuinely weight-dependent KDTree
    metric.  That branch remains explicit rather than silently approximated.
    """
    weights = np.asarray(reference_weights, dtype=np.float64)
    if (
        str(getattr(cfg, "coh_projection_mode", "analytic")).strip().lower()
        != "kdtree"
        or _coh_front_release_mode(cfg) != "threshold"
        or released_interface_mask is None
    ):
        return weights
    released = np.asarray(released_interface_mask, dtype=bool)
    if released.shape != weights.shape or not np.any(released):
        return weights
    query_weights = weights.copy()
    query_weights[released] = 1.0
    return query_weights


def _trace_interface_locals(cfg: RunConfig, pre: FEPrecomp) -> list[int]:
    target = getattr(cfg, "trace_interface_elements", None)
    if not target:
        return []
    target_ids = {int(eid) for eid in target}
    return [
        int(local)
        for local, eid in enumerate(pre.interface.elem_ids.tolist())
        if int(eid) in target_ids
    ]


def _interface_gp_geometry(
    mesh: MeshData,
    pre: FEPrecomp,
    U_full: np.ndarray,
    alpha_m: float,
    local: int,
    z: float,
) -> dict[str, float | int]:
    en = int(pre.interface.en_pos[int(local)])
    node_pos = mesh.element_node_pos[en]
    node_ids = mesh.node_ids[node_pos]
    xy0 = mesh.xy[node_pos]
    xy = xy0 + U_full[pre.interface.edof[int(local)]].reshape(4, 2)

    ref_t = (1.0 - alpha_m) * (xy0[1] - xy0[0]) + alpha_m * (xy0[2] - xy0[3])
    cur_t = (1.0 - alpha_m) * (xy[1] - xy[0]) + alpha_m * (xy[2] - xy[3])
    ref_len = float(np.linalg.norm(ref_t))
    cur_len = float(np.linalg.norm(cur_t))
    if ref_len <= 1.0e-14 or cur_len <= 1.0e-14:
        n_ref = np.asarray([np.nan, np.nan], dtype=np.float64)
        n_cur = np.asarray([np.nan, np.nan], dtype=np.float64)
    else:
        n_ref = np.asarray([-ref_t[1], ref_t[0]], dtype=np.float64) / ref_len
        n_cur = np.asarray([-cur_t[1], cur_t[0]], dtype=np.float64) / cur_len
        if float(np.dot(n_cur, n_ref)) < 0.0:
            n_cur = -n_cur

    n1 = 0.5 * (1.0 - float(z))
    n2 = 0.5 * (1.0 + float(z))
    left0 = n1 * xy0[0] + n2 * xy0[1]
    right0 = n1 * xy0[3] + n2 * xy0[2]
    left = n1 * xy[0] + n2 * xy[1]
    right = n1 * xy[3] + n2 * xy[2]
    center0 = (1.0 - alpha_m) * left0 + alpha_m * right0
    center = (1.0 - alpha_m) * left + alpha_m * right
    gap = right - left

    row: dict[str, float | int] = {
        "ElementID": int(mesh.element_ids[en]),
        "NodeID0": int(node_ids[0]),
        "NodeID1": int(node_ids[1]),
        "NodeID2": int(node_ids[2]),
        "NodeID3": int(node_ids[3]),
        "Initial_X": float(center0[0]),
        "Initial_Y": float(center0[1]),
        "Center_X": float(center[0]),
        "Center_Y": float(center[1]),
        "Left_X": float(left[0]),
        "Left_Y": float(left[1]),
        "Right_X": float(right[0]),
        "Right_Y": float(right[1]),
        "Gap_X": float(gap[0]),
        "Gap_Y": float(gap[1]),
        "Normal_ref_X": float(n_ref[0]),
        "Normal_ref_Y": float(n_ref[1]),
        "Normal_cur_X": float(n_cur[0]),
        "Normal_cur_Y": float(n_cur[1]),
        "Gap_reference_n": float(np.dot(gap, n_ref)),
        "Gap_current_n": float(np.dot(gap, n_cur)),
        "Current_tangent_X": float(cur_t[0]),
        "Current_tangent_Y": float(cur_t[1]),
    }
    for node_i in range(4):
        row[f"Node{node_i}_X0"] = float(xy0[node_i, 0])
        row[f"Node{node_i}_Y0"] = float(xy0[node_i, 1])
        row[f"Node{node_i}_X"] = float(xy[node_i, 0])
        row[f"Node{node_i}_Y"] = float(xy[node_i, 1])
        row[f"Node{node_i}_U1"] = float(xy[node_i, 0] - xy0[node_i, 0])
        row[f"Node{node_i}_U2"] = float(xy[node_i, 1] - xy0[node_i, 1])
    return row


def _interface_initial_gp_coordinates(mesh: MeshData, pre: FEPrecomp, alpha_m: float) -> tuple[np.ndarray, np.ndarray]:
    gp, _ = np.polynomial.legendre.leggauss(pre.interface.vol.shape[1])
    x_vals = np.zeros(pre.interface.vol.shape, dtype=np.float64)
    y_vals = np.zeros(pre.interface.vol.shape, dtype=np.float64)
    for local, en in enumerate(pre.interface.en_pos.tolist()):
        node_pos = mesh.element_node_pos[int(en)]
        xy0 = mesh.xy[node_pos]
        for gp_id, z in enumerate(gp.tolist()):
            n1 = 0.5 * (1.0 - float(z))
            n2 = 0.5 * (1.0 + float(z))
            left0 = n1 * xy0[0] + n2 * xy0[1]
            right0 = n1 * xy0[3] + n2 * xy0[2]
            center0 = (1.0 - alpha_m) * left0 + alpha_m * right0
            x_vals[local, gp_id] = float(center0[0])
            y_vals[local, gp_id] = float(center0[1])
    return x_vals, y_vals


def _apply_cohesive_front_release(
    mesh: MeshData,
    pre: FEPrecomp,
    cfg: RunConfig,
    delta_mech: np.ndarray,
    d_star: np.ndarray,
    trac_star: np.ndarray,
    d_new: np.ndarray,
    previous_release_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, int]:
    if not bool(getattr(cfg, "coh_front_release_enabled", False)):
        return d_star, trac_star, d_new, None, 0
    if _coh_front_release_mode(cfg) == "continuous":
        return d_star, trac_star, d_new, None, 0
    if pre.interface.edof.shape[0] == 0:
        return d_star, trac_star, d_new, None, 0

    mode = str(getattr(cfg, "crack_front_mode", "left")).lower()
    if mode not in {"tast", "left", "right", "both"}:
        return d_star, trac_star, d_new, None, 0

    damage_threshold = float(getattr(cfg, "coh_front_release_damage_threshold", 0.99))
    trigger = np.asarray(d_new >= damage_threshold, dtype=bool)
    traction_ratio_raw = getattr(cfg, "coh_front_release_traction_ratio", None)
    if traction_ratio_raw is not None:
        ratio = float(traction_ratio_raw)
        if ratio > 0.0:
            ref = float(getattr(cfg, "crack_traction_reference", None) or getattr(cfg, "coh_bilinear_tmax", 0.0) or 0.0)
            if ref <= 0.0:
                ref = float(getattr(cfg, "cohesive_kt_override", 1.0) or 1.0)
            trigger &= np.abs(trac_star[..., 0]) <= ratio * max(ref, 1.0e-12)

    alpha_m = float(cfg.alpha_m if cfg.alpha_m is not None else cfg.alpha)
    x_gp, y_gp = _interface_initial_gp_coordinates(mesh, pre, alpha_m)
    release = np.zeros_like(trigger, dtype=bool)
    if previous_release_mask is not None:
        prev = np.asarray(previous_release_mask, dtype=bool)
        if prev.shape == release.shape:
            release |= prev
    buffer = float(getattr(cfg, "coh_front_release_buffer", 0.0) or 0.0)

    if np.any(trigger):
        if mode == "tast":
            a0 = max(float(getattr(cfg, "initial_crack_length", 0.0)), 0.0)
            overlap_length_raw = getattr(cfg, "tast_overlap_length", None)
            overlap_length = float(overlap_length_raw) if overlap_length_raw is not None else float(np.max(x_gp) - np.min(x_gp))
            y_split = float(np.median(y_gp))
            lower = y_gp <= y_split
            upper = y_gp > y_split
            lower_trigger = trigger & lower
            upper_trigger = trigger & upper
            if np.any(lower_trigger):
                front = max(float(np.max(x_gp[lower_trigger])), a0)
                release |= lower & (x_gp <= front + buffer)
            if np.any(upper_trigger):
                front = min(float(np.min(x_gp[upper_trigger])), overlap_length - a0)
                release |= upper & (x_gp >= front - buffer)
        else:
            s_coord = _crack_coordinate(
                pd.DataFrame({"Initial_X": x_gp.reshape(-1), "Initial_Y": y_gp.reshape(-1)}),
                str(getattr(cfg, "crack_axis", "x")),
            ).reshape(x_gp.shape)
            s_min = float(np.min(s_coord))
            s_max = float(np.max(s_coord))
            if mode in {"left", "both"}:
                front_left = float(np.max(s_coord[trigger]))
                release |= s_coord <= front_left + buffer
            if mode in {"right", "both"}:
                front_right = float(np.min(s_coord[trigger]))
                release |= s_coord >= front_right - buffer
            if mode == "both":
                release &= (s_coord >= s_min - buffer) & (s_coord <= s_max + buffer)

    if not np.any(release):
        return d_star, trac_star, d_new, None, 0

    d_star_out = np.array(d_star, dtype=np.float64, copy=True)
    trac_out = np.array(trac_star, dtype=np.float64, copy=True)
    d_new_out = np.array(d_new, dtype=np.float64, copy=True)
    d_star_out[release] = delta_mech[release]
    d_new_out[release] = 1.0
    trac_out[release, 0] = 0.0
    if bool(getattr(cfg, "coh_front_release_keep_compression", True)):
        trac_out[release, 1] = np.minimum(trac_out[release, 1], 0.0)
    else:
        trac_out[release, 1] = 0.0
    previous_count = 0
    if previous_release_mask is not None:
        prev = np.asarray(previous_release_mask, dtype=bool)
        if prev.shape == release.shape:
            previous_count = int(np.count_nonzero(prev))
    return d_star_out, trac_out, d_new_out, release, int(np.count_nonzero(release) - previous_count)


def _add_current_normal_penalty(
    mesh: MeshData,
    pre: FEPrecomp,
    U_full: np.ndarray,
    barFu: np.ndarray,
    alpha_m: float,
    penalty_k: float,
    gap_tol: float,
) -> tuple[int, float]:
    if penalty_k <= 0.0 or pre.interface.edof.shape[0] == 0:
        return 0, 0.0

    gp, _ = np.polynomial.legendre.leggauss(pre.interface.vol.shape[1])
    elem_pen = np.zeros((pre.interface.edof.shape[0], 8), dtype=np.float64)
    n_viol = 0
    energy = 0.0

    for local, en in enumerate(pre.interface.en_pos.tolist()):
        gnn_pos = mesh.element_node_pos[int(en)]
        xy0 = mesh.xy[gnn_pos]
        xy = xy0 + U_full[pre.interface.edof[local]].reshape(4, 2)

        ref_t = (1.0 - alpha_m) * (xy0[1] - xy0[0]) + alpha_m * (xy0[2] - xy0[3])
        ref_len = float(np.linalg.norm(ref_t))
        cur_t = (1.0 - alpha_m) * (xy[1] - xy[0]) + alpha_m * (xy[2] - xy[3])
        cur_len = float(np.linalg.norm(cur_t))
        if ref_len <= 1.0e-14 or cur_len <= 1.0e-14:
            continue
        t_ref = ref_t / ref_len
        n_ref = np.asarray([-ref_t[1], ref_t[0]], dtype=np.float64) / ref_len
        n_cur = np.asarray([-cur_t[1], cur_t[0]], dtype=np.float64) / cur_len
        if float(np.dot(n_cur, n_ref)) < 0.0:
            n_cur = -n_cur

        for gp_id, z in enumerate(gp.tolist()):
            n1 = 0.5 * (1.0 - float(z))
            n2 = 0.5 * (1.0 + float(z))
            left = n1 * xy[0] + n2 * xy[1]
            right = n1 * xy[3] + n2 * xy[2]
            gap_n = float(np.dot(right - left, n_cur))
            if gap_n >= -gap_tol:
                continue

            vol = float(pre.interface.vol[local, gp_id])
            open_global = (-gap_n) * n_cur
            open_local = np.asarray(
                [float(np.dot(open_global, t_ref)), float(np.dot(open_global, n_ref))],
                dtype=np.float64,
            )
            elem_pen[local] += (
                pre.interface.Bm_coh[local, gp_id]
                @ (float(penalty_k) * open_local)
                * vol
            )
            n_viol += 1
            energy += 0.5 * float(penalty_k) * gap_n * gap_n * vol

    if n_viol:
        add_element_forces(barFu, pre.interface.edof, elem_pen)
    return n_viol, energy


def _apply_current_gap_delta_target(
    mesh: MeshData,
    pre: FEPrecomp,
    U_full: np.ndarray,
    d_star: np.ndarray,
    alpha_m: float,
    gain: float,
    gap_tol: float,
) -> tuple[np.ndarray, int, float]:
    if abs(float(gain)) <= 1.0e-14 or pre.interface.edof.shape[0] == 0:
        return d_star, 0, 0.0

    corrected = d_star.copy()
    gp, _ = np.polynomial.legendre.leggauss(pre.interface.vol.shape[1])
    n_viol = 0
    max_correction = 0.0

    for local, en in enumerate(pre.interface.en_pos.tolist()):
        node_pos = mesh.element_node_pos[int(en)]
        xy0 = mesh.xy[node_pos]
        xy = xy0 + U_full[pre.interface.edof[local]].reshape(4, 2)

        ref_t = (1.0 - alpha_m) * (xy0[1] - xy0[0]) + alpha_m * (xy0[2] - xy0[3])
        cur_t = (1.0 - alpha_m) * (xy[1] - xy[0]) + alpha_m * (xy[2] - xy[3])
        ref_len = float(np.linalg.norm(ref_t))
        cur_len = float(np.linalg.norm(cur_t))
        if ref_len <= 1.0e-14 or cur_len <= 1.0e-14:
            continue
        t_ref = ref_t / ref_len
        n_ref = np.asarray([-ref_t[1], ref_t[0]], dtype=np.float64) / ref_len
        n_cur = np.asarray([-cur_t[1], cur_t[0]], dtype=np.float64) / cur_len
        if float(np.dot(n_cur, n_ref)) < 0.0:
            n_cur = -n_cur

        for gp_id, z in enumerate(gp.tolist()):
            n1 = 0.5 * (1.0 - float(z))
            n2 = 0.5 * (1.0 + float(z))
            left = n1 * xy[0] + n2 * xy[1]
            right = n1 * xy[3] + n2 * xy[2]
            gap_n = float(np.dot(right - left, n_cur))
            if gap_n >= -gap_tol:
                continue

            open_global = float(gain) * (-gap_n + gap_tol) * n_cur
            correction = np.asarray(
                [float(np.dot(open_global, t_ref)), float(np.dot(open_global, n_ref))],
                dtype=np.float64,
            )
            corrected[local, gp_id] += correction
            n_viol += 1
            max_correction = max(max_correction, float(np.linalg.norm(correction)))

    return corrected, n_viol, max_correction


def _add_current_normal_nodal_penalty(
    mesh: MeshData,
    pre: FEPrecomp,
    U_full: np.ndarray,
    barFu: np.ndarray,
    alpha_m: float,
    penalty_k: float,
    gap_tol: float,
    endpoint_weight: float,
) -> tuple[int, float, float]:
    if penalty_k <= 0.0 or pre.interface.edof.shape[0] == 0:
        return 0, 0.0, 0.0

    gp, _ = np.polynomial.legendre.leggauss(pre.interface.vol.shape[1])
    endpoint_weight = max(float(endpoint_weight), 0.0)
    elem_pen = np.zeros((pre.interface.edof.shape[0], 8), dtype=np.float64)
    n_viol = 0
    energy = 0.0
    max_gp_force = 0.0

    for local, en in enumerate(pre.interface.en_pos.tolist()):
        node_pos = mesh.element_node_pos[int(en)]
        xy0 = mesh.xy[node_pos]
        xy = xy0 + U_full[pre.interface.edof[local]].reshape(4, 2)

        ref_t = (1.0 - alpha_m) * (xy0[1] - xy0[0]) + alpha_m * (xy0[2] - xy0[3])
        cur_t = (1.0 - alpha_m) * (xy[1] - xy[0]) + alpha_m * (xy[2] - xy[3])
        ref_len = float(np.linalg.norm(ref_t))
        cur_len = float(np.linalg.norm(cur_t))
        if ref_len <= 1.0e-14 or cur_len <= 1.0e-14:
            continue
        n_ref = np.asarray([-ref_t[1], ref_t[0]], dtype=np.float64) / ref_len
        n_cur = np.asarray([-cur_t[1], cur_t[0]], dtype=np.float64) / cur_len
        if float(np.dot(n_cur, n_ref)) < 0.0:
            n_cur = -n_cur

        contact_points: list[tuple[float, float]] = [
            (float(z), float(pre.interface.vol[local, gp_id]))
            for gp_id, z in enumerate(gp.tolist())
        ]
        if endpoint_weight > 0.0:
            endpoint_vol = endpoint_weight * float(np.mean(pre.interface.vol[local]))
            contact_points.extend([(-1.0, endpoint_vol), (1.0, endpoint_vol)])

        for z, vol in contact_points:
            n1 = 0.5 * (1.0 - float(z))
            n2 = 0.5 * (1.0 + float(z))
            left = n1 * xy[0] + n2 * xy[1]
            right = n1 * xy[3] + n2 * xy[2]
            gap_n = float(np.dot(right - left, n_cur))
            if gap_n >= -gap_tol:
                continue

            penetration = -gap_n + gap_tol
            gp_force = float(penalty_k) * penetration * n_cur * vol
            elem_pen[local, 0:2] -= n1 * gp_force
            elem_pen[local, 2:4] -= n2 * gp_force
            elem_pen[local, 6:8] += n1 * gp_force
            elem_pen[local, 4:6] += n2 * gp_force
            n_viol += 1
            energy += 0.5 * float(penalty_k) * penetration * penetration * vol
            max_gp_force = max(max_gp_force, float(np.linalg.norm(gp_force)))

    if n_viol:
        add_element_forces(barFu, pre.interface.edof, elem_pen)
    return n_viol, energy, max_gp_force


@dataclass(slots=True)
class IterationDiagnostics:
    barFu_full: np.ndarray
    barFf_full: np.ndarray
    dis_total: float
    dis_bulk_F: float
    dis_bulk_P: float
    dis_interface: float
    dis_membrane: float
    num_unconv: int
    max_local_error: float
    n_bulk: int = 0
    n_int: int = 0
    n_memb: int = 0
    trace_rows: list[dict[str, float | int]] | None = None
    query_cloud: QueryCloudBundle | None = None
    released_interface_mask: np.ndarray | None = None
    cohesive_damage_new: np.ndarray | None = None
    cohesive_bm: np.ndarray | None = None
    cohesive_vol: np.ndarray | None = None


def _reduce_with_coupling(coupling: CouplingInfo, vec_full: np.ndarray) -> np.ndarray:
    """Project a full vector onto the effective DOFs."""
    return np.asarray(coupling.T_cpl.T @ vec_full, dtype=np.float64).reshape(-1)


def _expand_with_coupling(coupling: CouplingInfo, vec_eff: np.ndarray) -> np.ndarray:
    """Expand effective DOFs to the full nodal DOF vector."""
    return np.asarray(coupling.T_cpl @ vec_eff, dtype=np.float64).reshape(-1)


def _positions_from_named_sets(mesh: MeshData, names: tuple[str, ...], fallback: np.ndarray) -> np.ndarray:
    node_lookup = {int(node_id): idx for idx, node_id in enumerate(mesh.node_ids.tolist())}
    positions: list[int] = []
    for name in names:
        values = mesh.node_sets.get(name, np.zeros(0, dtype=np.int64))
        for node in values.tolist():
            pos = node_lookup.get(int(node))
            if pos is not None:
                positions.append(pos)
    if not positions:
        return np.asarray(fallback, dtype=np.int64)
    return np.unique(np.asarray(positions, dtype=np.int64))


def _reaction_probe_dofs(mesh: MeshData, cfg: RunConfig) -> tuple[str, np.ndarray, np.ndarray]:
    """Return axis label, loading-end DOFs, and support-end DOFs for reaction diagnostics."""
    node_lookup = {int(node_id): idx for idx, node_id in enumerate(mesh.node_ids.tolist())}
    top_pos = np.asarray([node_lookup[int(node)] for node in mesh.top_nodes.tolist()], dtype=np.int64)
    bottom_pos = np.asarray([node_lookup[int(node)] for node in mesh.bottom_nodes.tolist()], dtype=np.int64)
    left_pos = np.asarray([node_lookup[int(node)] for node in mesh.left_nodes.tolist()], dtype=np.int64)
    right_pos = np.asarray([node_lookup[int(node)] for node in mesh.right_nodes.tolist()], dtype=np.int64)

    loading_mode = str(getattr(cfg, "loading_mode", "x_right")).lower()
    if loading_mode == "x_tangent_pull":
        axis = "X"
        axis_idx = 0
        load_pos = _positions_from_named_sets(mesh, ("load_grip", "peel_grip"), right_pos)
        support_pos = _positions_from_named_sets(mesh, ("substrate_fixed",), bottom_pos)
    elif loading_mode == "y_peel":
        axis = "Y"
        axis_idx = 1
        load_pos = _positions_from_named_sets(mesh, ("peel_grip", "top_grip"), top_pos)
        support_pos = _positions_from_named_sets(mesh, ("substrate_fixed",), bottom_pos)
    elif loading_mode == "y_top":
        axis = "Y"
        axis_idx = 1
        load_pos = top_pos
        support_pos = bottom_pos
    elif loading_mode == "x_tast_shear":
        axis = "X"
        axis_idx = 0
        load_pos = _positions_from_named_sets(mesh, ("top_grip",), right_pos)
        support_pos = _positions_from_named_sets(mesh, ("bottom_grip",), left_pos)
    else:
        axis = "X"
        axis_idx = 0
        load_pos = right_pos
        support_pos = left_pos

    load_dofs = np.unique(2 * load_pos + axis_idx)
    support_dofs = np.unique(2 * support_pos + axis_idx)
    return axis, load_dofs.astype(np.int64), support_dofs.astype(np.int64)


def _cohesive_reference_stiffness_for_mask(
    pre: FEPrecomp,
    mats: MaterialParams,
    release_mask: np.ndarray,
) -> sp.csc_matrix:
    """Assemble the cohesive reference stiffness associated with released GPs."""
    mask = np.asarray(release_mask, dtype=bool)
    if mask.size == 0 or not np.any(mask):
        return sp.csc_matrix(pre.barK_M.shape, dtype=np.float64)

    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    vals: list[np.ndarray] = []
    for local in np.flatnonzero(np.any(mask, axis=1)).tolist():
        edof = pre.interface.edof[int(local)]
        ke = np.zeros((edof.size, edof.size), dtype=np.float64)
        for gp_id in np.flatnonzero(mask[int(local)]).tolist():
            b_coh = pre.interface.Bm_coh[int(local), int(gp_id)]
            ke += b_coh @ mats.Kref_int @ b_coh.T * float(pre.interface.vol[int(local), int(gp_id)])
        rows.append(np.repeat(edof, edof.size))
        cols.append(np.tile(edof, edof.size))
        vals.append(ke.reshape(-1))

    if not vals:
        return sp.csc_matrix(pre.barK_M.shape, dtype=np.float64)
    return sp.csc_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=pre.barK_M.shape,
    )


def _cohesive_reference_stiffness_for_weights(
    pre: FEPrecomp,
    mats: MaterialParams,
    release_weights: np.ndarray,
) -> sp.csc_matrix:
    """Assemble weighted cohesive reference stiffness to remove from barK."""
    weights = np.clip(np.asarray(release_weights, dtype=np.float64), 0.0, 1.0)
    if weights.size == 0 or not np.any(weights > 0.0):
        return sp.csc_matrix(pre.barK_M.shape, dtype=np.float64)

    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    vals: list[np.ndarray] = []
    active = np.flatnonzero(np.any(weights > 0.0, axis=1))
    for local in active.tolist():
        edof = pre.interface.edof[int(local)]
        ke = np.zeros((edof.size, edof.size), dtype=np.float64)
        for gp_id in np.flatnonzero(weights[int(local)] > 0.0).tolist():
            b_coh = pre.interface.Bm_coh[int(local), int(gp_id)]
            ke += (
                float(weights[int(local), int(gp_id)])
                * b_coh
                @ mats.Kref_int
                @ b_coh.T
                * float(pre.interface.vol[int(local), int(gp_id)])
            )
        rows.append(np.repeat(edof, edof.size))
        cols.append(np.tile(edof, edof.size))
        vals.append(ke.reshape(-1))

    if not vals:
        return sp.csc_matrix(pre.barK_M.shape, dtype=np.float64)
    return sp.csc_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=pre.barK_M.shape,
    )


def _membrane_reference_stiffness_for_weights(
    pre: FEPrecomp,
    mats: MaterialParams,
    release_weights: np.ndarray,
) -> sp.csc_matrix:
    """Assemble the membrane reference stiffness associated with released GPs."""
    weights = np.clip(np.asarray(release_weights, dtype=np.float64), 0.0, 1.0)
    if weights.size == 0 or not np.any(weights > 0.0):
        return sp.csc_matrix(pre.barK_M.shape, dtype=np.float64)

    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    vals: list[np.ndarray] = []
    active = np.flatnonzero(np.any(weights > 0.0, axis=1))
    for local in active.tolist():
        edof = pre.interface.edof[int(local)]
        ke = np.zeros((edof.size, edof.size), dtype=np.float64)
        for gp_id in np.flatnonzero(weights[int(local)] > 0.0).tolist():
            b_mem = pre.interface.Bm_m[int(local), int(gp_id)]
            rot = pre.interface.mat_gtol[int(local), int(gp_id)]
            ke += (
                float(weights[int(local), int(gp_id)])
                * b_mem
                @ rot.T
                @ mats.K_mem
                @ rot
                @ b_mem.T
                * float(pre.interface.vol[int(local), int(gp_id)])
            )
        rows.append(np.repeat(edof, edof.size))
        cols.append(np.tile(edof, edof.size))
        vals.append(ke.reshape(-1))

    if not vals:
        return sp.csc_matrix(pre.barK_M.shape, dtype=np.float64)
    return sp.csc_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=pre.barK_M.shape,
    )


def _barK_with_released_cohesive_reference(
    pre: FEPrecomp,
    mats: MaterialParams,
    release_mask: np.ndarray,
    residual_factor: float,
    base_barK: sp.csc_matrix | None = None,
) -> sp.csc_matrix:
    base = pre.barK_M if base_barK is None else base_barK
    factor = min(max(float(residual_factor), 0.0), 1.0)
    if release_mask.size == 0 or not np.any(release_mask) or factor >= 1.0:
        return base
    k_release = _cohesive_reference_stiffness_for_mask(pre, mats, release_mask)
    return (base - (1.0 - factor) * k_release).tocsc()


def _barK_with_weighted_cohesive_reference(
    pre: FEPrecomp,
    mats: MaterialParams,
    cohesive_reference_weight: np.ndarray,
    base_barK: sp.csc_matrix | None = None,
    degrade_membrane: bool = False,
) -> sp.csc_matrix:
    base = pre.barK_M if base_barK is None else base_barK
    weights = np.clip(np.asarray(cohesive_reference_weight, dtype=np.float64), 0.0, 1.0)
    if weights.size == 0:
        return base
    release_weights = 1.0 - weights
    if not np.any(release_weights > 1.0e-14):
        return base
    k_release = _cohesive_reference_stiffness_for_weights(pre, mats, release_weights)
    if degrade_membrane:
        k_release = k_release + _membrane_reference_stiffness_for_weights(
            pre,
            mats,
            release_weights,
        )
    return (base - k_release).tocsc()


def _coh_front_release_mode(cfg: RunConfig) -> str:
    return str(getattr(cfg, "coh_front_release_mode", "threshold")).strip().lower()


def _cohesive_damage_reference_weight(
    damage: np.ndarray,
    cfg: RunConfig,
    residual_factor: float,
) -> np.ndarray:
    """Return the constitutive secant degradation used by continuous release.

    The bilinear law has ``g(D)=1-D`` whereas the energy law has
    ``g(D)=(1-D)**b``.  Keeping this weight law-aware prevents the MEDD
    reference metric from silently using a bilinear secant for energy damage.
    """
    d = np.clip(np.asarray(damage, dtype=np.float64), 0.0, 1.0)
    law = str(getattr(cfg, "coh_damage_law", "energy")).strip().lower()
    if law in {"bilinear", "gilormini", "gilormini_diani", "gilormini_diani_2015"}:
        weight = 1.0 - d
    elif law in {"power", "energy", "legacy", "data_driven"}:
        exponent = float(getattr(cfg, "coh_damage_b", 1.0))
        weight = np.power(1.0 - d, exponent)
    else:
        raise ValueError(f"Unsupported coh_damage_law={law!r} for continuous release.")
    return np.maximum(weight, min(max(float(residual_factor), 0.0), 1.0))


def _cohesive_frame_update_mode(cfg: RunConfig) -> str:
    return str(getattr(cfg, "cohesive_frame_update", "load_step")).strip().lower()


def _aitken_relaxation_factor(
    previous_residual: np.ndarray,
    current_residual: np.ndarray,
    previous_omega: float,
    omega_min: float,
    omega_max: float,
) -> float:
    delta = np.asarray(current_residual, dtype=np.float64) - np.asarray(previous_residual, dtype=np.float64)
    denominator = float(np.dot(delta, delta))
    if denominator <= 1.0e-30:
        return float(np.clip(previous_omega, omega_min, omega_max))
    candidate = -float(previous_omega) * float(np.dot(previous_residual, delta)) / denominator
    if not np.isfinite(candidate):
        candidate = float(previous_omega)
    return float(np.clip(candidate, omega_min, omega_max))


def _anderson_mixed_update(
    current: np.ndarray,
    mapped: np.ndarray,
    iterate_history: list[np.ndarray],
    residual_history: list[np.ndarray],
    *,
    history: int,
    regularization: float,
    damping: float,
    safeguard: float,
) -> np.ndarray:
    """Return a safeguarded type-II Anderson update for a fixed-point map."""
    x = np.asarray(current, dtype=np.float64)
    g = np.asarray(mapped, dtype=np.float64)
    residual = g - x
    iterate_history.append(x.copy())
    residual_history.append(residual.copy())
    keep = max(int(history) + 1, 2)
    if len(iterate_history) > keep:
        del iterate_history[: len(iterate_history) - keep]
        del residual_history[: len(residual_history) - keep]
    if len(iterate_history) < 2:
        return g

    dx = np.column_stack(
        [
            iterate_history[idx + 1] - iterate_history[idx]
            for idx in range(len(iterate_history) - 1)
        ]
    )
    dr = np.column_stack(
        [
            residual_history[idx + 1] - residual_history[idx]
            for idx in range(len(residual_history) - 1)
        ]
    )
    normal = dr.T @ dr
    scale = max(float(np.trace(normal)) / max(normal.shape[0], 1), 1.0e-30)
    normal = normal + max(float(regularization), 0.0) * scale * np.eye(normal.shape[0])
    try:
        gamma = np.linalg.solve(normal, dr.T @ residual)
    except np.linalg.LinAlgError:
        gamma = np.linalg.lstsq(normal, dr.T @ residual, rcond=None)[0]
    accelerated = g - (dx + dr) @ gamma
    candidate = g + float(damping) * (accelerated - g)
    correction_norm = float(np.linalg.norm(candidate - g))
    residual_norm = float(np.linalg.norm(residual))
    if (
        not np.all(np.isfinite(candidate))
        or correction_norm > float(safeguard) * max(residual_norm, 1.0e-30)
    ):
        return g
    return candidate


def _continuous_state_vector(states: StateBundle) -> np.ndarray:
    arrays = (
        states.F_s,
        states.P_s,
        states.F_w,
        states.P_w,
        states.delta,
        states.trac,
        states.F_m,
        states.P_m,
    )
    return np.concatenate([np.asarray(array, dtype=np.float64).reshape(-1) for array in arrays])


def _set_continuous_state_vector(states: StateBundle, values: np.ndarray) -> None:
    arrays = (
        states.F_s,
        states.P_s,
        states.F_w,
        states.P_w,
        states.delta,
        states.trac,
        states.F_m,
        states.P_m,
    )
    flat = np.asarray(values, dtype=np.float64).reshape(-1)
    offset = 0
    for array in arrays:
        size = int(array.size)
        array[...] = flat[offset : offset + size].reshape(array.shape)
        offset += size
    if offset != flat.size:
        raise ValueError("Continuous state vector has an unexpected length.")


# =============================================================================
# Main Solver Entry Point
# =============================================================================

def _rebalance_candidate_is_acceptable(
    *,
    candidate_available: bool,
    damage_outer_limit: int,
    damage_outer_converged: bool,
    require_damage_outer_convergence: bool,
) -> bool:
    """Return whether a rebalanced state is mechanically and historically valid."""

    if not bool(candidate_available):
        return False
    if (
        bool(require_damage_outer_convergence)
        and int(damage_outer_limit) > 0
        and not bool(damage_outer_converged)
    ):
        return False
    return True


@dataclass(frozen=True, slots=True)
class LoadStepBranchDiagnostics:
    max_damage_increment: float
    new_damaged_points: int
    new_failed_points: int


def _cohesive_damage_increment_cap_for_step(
    cfg: RunConfig,
    applied_displacement_increment: float,
) -> float | None:
    """Return the active damage-path bound for one imposed load increment.

    ``coh_damage_increment_cap`` is the legacy absolute per-step bound.
    ``coh_damage_increment_rate_per_displacement`` instead bounds
    ``Delta D / |Delta U_load|``.  When both are present the stricter bound
    is used.  The rate form is a numerical path regularization, not a
    cohesive material parameter.
    """

    candidates: list[float] = []
    fixed_cap = getattr(cfg, "coh_damage_increment_cap", None)
    if fixed_cap is not None:
        fixed_value = float(fixed_cap)
        if np.isfinite(fixed_value) and fixed_value > 0.0:
            candidates.append(min(fixed_value, 1.0))

    rate = getattr(
        cfg,
        "coh_damage_increment_rate_per_displacement",
        None,
    )
    if rate is not None:
        increment = abs(float(applied_displacement_increment))
        if not np.isfinite(increment) or increment <= 0.0:
            raise ValueError(
                "A non-zero finite imposed displacement increment is "
                "required when "
                "coh_damage_increment_rate_per_displacement is enabled."
            )
        candidates.append(min(float(rate) * increment, 1.0))

    return min(candidates) if candidates else None


def _load_step_branch_diagnostics(
    candidate_damage: np.ndarray,
    committed_damage: np.ndarray,
    *,
    damage_threshold: float = 0.5,
    failure_threshold: float = 0.95,
) -> LoadStepBranchDiagnostics:
    """Summarize irreversible cohesive changes proposed by one load step."""

    candidate = np.asarray(candidate_damage, dtype=np.float64)
    committed = np.asarray(committed_damage, dtype=np.float64)
    if candidate.shape != committed.shape:
        raise ValueError(
            "candidate and committed damage arrays must have identical shapes."
        )
    increment = candidate - committed
    return LoadStepBranchDiagnostics(
        max_damage_increment=float(np.max(increment, initial=0.0)),
        new_damaged_points=int(
            np.count_nonzero(
                (committed < float(damage_threshold))
                & (candidate >= float(damage_threshold))
            )
        ),
        new_failed_points=int(
            np.count_nonzero(
                (committed < float(failure_threshold))
                & (candidate >= float(failure_threshold))
            )
        ),
    )


def _load_step_branch_is_acceptable(
    diagnostics: LoadStepBranchDiagnostics,
    *,
    rebalance_applied: bool,
    rebalance_accepted: bool,
    reject_failed_rebalance: bool,
    max_damage_increment: float | None,
    max_new_damaged_points: int | None,
) -> bool:
    """Return whether the proposed state may be committed to load history."""

    if (
        bool(reject_failed_rebalance)
        and bool(rebalance_applied)
        and not bool(rebalance_accepted)
    ):
        return False
    if max_damage_increment is not None:
        limit = float(max_damage_increment)
        tolerance = max(1.0e-12, 1.0e-10 * abs(limit))
        if diagnostics.max_damage_increment > limit + tolerance:
            return False
    if (
        max_new_damaged_points is not None
        and diagnostics.new_damaged_points > int(max_new_damaged_points)
    ):
        return False
    return True


def _damage_outer_fixed_point_update(
    projected_damage: np.ndarray,
    current_damage: np.ndarray,
    committed_damage: np.ndarray,
    *,
    relaxation: float,
    update_mode: str,
) -> tuple[np.ndarray, float]:
    """Update damage without confusing nonlinear iterates with load history.

    ``committed_damage`` is the irreversible lower bound from the previously
    accepted load step.  A fixed-point iterate may decrease relative to the
    current tentative iterate, whereas ``monotone_active_set`` deliberately
    retains tentative activations.
    """

    projected = np.asarray(projected_damage, dtype=np.float64)
    current = np.asarray(current_damage, dtype=np.float64)
    committed = np.asarray(committed_damage, dtype=np.float64)
    if projected.shape != current.shape or committed.shape != current.shape:
        raise ValueError(
            "projected, current, and committed damage arrays must have "
            "identical shapes."
        )
    omega = float(relaxation)
    if not 0.0 < omega <= 1.0:
        raise ValueError("damage outer relaxation must lie in (0, 1].")
    mode = str(update_mode).strip().lower()
    if mode not in {"fixed_point", "monotone_active_set"}:
        raise ValueError(
            "damage outer update mode must be fixed_point or "
            "monotone_active_set."
        )

    updated = current + omega * (projected - current)
    if mode == "monotone_active_set":
        updated = np.maximum(updated, current)
    updated = np.maximum(updated, committed)
    change = float(
        np.max(np.abs(updated - current), initial=0.0)
    )
    return updated, change


def _damage_outer_backtrack_update(
    failed_candidate: np.ndarray,
    accepted_damage: np.ndarray,
    committed_damage: np.ndarray,
    *,
    factor: float,
) -> tuple[np.ndarray, float]:
    """Shorten a failed damage-continuation increment.

    The update starts from the latest damage state with an accepted
    fixed-damage equilibrium.  The previously committed load-step history is
    retained as an irreversible lower bound.
    """

    failed = np.asarray(failed_candidate, dtype=np.float64)
    accepted = np.asarray(accepted_damage, dtype=np.float64)
    committed = np.asarray(committed_damage, dtype=np.float64)
    if failed.shape != accepted.shape or committed.shape != accepted.shape:
        raise ValueError(
            "failed_candidate, accepted_damage, and committed_damage must "
            "have identical shapes."
        )
    eta = float(factor)
    if not 0.0 < eta < 1.0:
        raise ValueError("damage backtrack factor must lie in (0, 1).")
    updated = accepted + eta * (failed - accepted)
    updated = np.maximum(updated, committed)
    increment = float(
        np.max(np.abs(updated - accepted), initial=0.0)
    )
    return updated, increment


def solve_transient_medd(config: RunConfig) -> SolverResult:
    cfg = config.resolved()
    solve_start_wall = time.perf_counter()
    progress_path = _resolved_solver_progress_path(cfg)
    _append_solver_progress(
        progress_path,
        {
            "Stage": "solve_start",
            "ElapsedSeconds": 0.0,
            "ConfiguredSteps": int(cfg.nTs),
        },
        reset=True,
    )
    
    # --- Stage 1: Preparation ---
    mesh = read_inp_mesh(cfg.source_root, cfg.filename, scale=cfg.sc)
    projectors = ProjectorManager(cfg)
    _append_solver_progress(
        progress_path,
        {
            "Stage": "material_databases_ready",
            "ElapsedSeconds": float(time.perf_counter() - solve_start_wall),
        },
    )
    mats = build_material_params(cfg, projectors.physics)
    ele_type, ele_local_idx = classify_elements(mesh)
    
    # --- Stage 2: Precomputation ---
    pre = build_fe_precomp(mesh, cfg, mats, ele_type, ele_local_idx)
    states = initialize_states(
        pre.bulk_strong.edof.shape[0], pre.bulk_weak.edof.shape[0], pre.interface.edof.shape[0], cfg.ngp, cfg.ngp_int
    )
    barFu_str, barFf_str = assemble_initial_force_vectors(states, pre, mats)
    coupling, _ = prepare_coupling(mesh, cfg, pre.barK_M)
    barFu_red = _reduce_with_coupling(coupling, barFu_str)
    barFf_red = _reduce_with_coupling(coupling, barFf_str)
    lu_free, k_fp = factorize_free_block(coupling)
    linear_ctx = LinearSystemContext(
        barFu_full=barFu_str, barFf_full=barFf_str, barFu_red=barFu_red, barFf_red=barFf_red,
        coupling=coupling, lu_free=lu_free, k_fp=k_fp,
    )
    released_interface_mask = np.zeros((pre.interface.edof.shape[0], cfg.ngp_int), dtype=bool)
    released_reference_factor = float(getattr(cfg, "coh_front_release_reference_stiffness_factor", 1.0e-6))
    front_release_mode = _coh_front_release_mode(cfg)
    cohesive_reference_weight = np.ones((pre.interface.edof.shape[0], cfg.ngp_int), dtype=np.float64)
    bulk_current_stiffness_enabled = _bulk_stiffness_kinematics_mode(cfg) == "current_secant"
    initial_bulk_reference_stiffness = (
        _bulk_reference_stiffness_from_pre(pre, mats)
        if bulk_current_stiffness_enabled
        else None
    )

    # --- Stage 3: Load Path ---
    load_factors = _build_load_factors(cfg)
    time_grid = np.linspace(0.0, cfg.T, load_factors.size, dtype=np.float64)
    adaptive_cutback_enabled = bool(
        getattr(cfg, "adaptive_load_cutback_enabled", False)
    )
    adaptive_cutback_history: list[
        dict[str, float | int | str]
    ] = []
    load_path_capacity = int(load_factors.size)
    if adaptive_cutback_enabled:
        load_path_capacity += int(
            getattr(cfg, "adaptive_load_cutback_max_events", 20)
        )
    U = np.zeros((coupling.ndof_full, load_path_capacity), dtype=np.float64)
    Lamu = np.zeros_like(U)
    U_red = np.zeros((coupling.ndof_eff, load_path_capacity), dtype=np.float64)
    Lamu_red = np.zeros_like(U_red)
    for step in range(load_factors.size):
        U_red[coupling.prescribed_right_dofs_eff, step] = load_factors[step] * cfg.BD
        U[:, step] = _expand_with_coupling(coupling, U_red[:, step])

    step_error_history: list[list[float]] = []
    step_converged_history: list[bool] = []
    step_metric_history: dict[str, list[list[float]]] = {
        "MaxErr": [], "DisTotal": [], "DisBulkF": [], "DisBulkP": [], "DisInterface": [], "DisMembrane": [],
        "NumUnconv": [], "AnalyticAvgDistance": [],
    }
    damage_history: list[np.ndarray] = []
    state_history: list[StateBundle] = []
    cohesive_reference_weight_history: list[np.ndarray] = []
    query_cloud_history: list[QueryCloudBundle] = []
    trace_rows_all: list[dict[str, float | int]] = []
    release_history: list[dict[str, float | int]] = [
        {
            "Step": 0,
            "LoadFactor": float(load_factors[0]) if load_factors.size else 0.0,
            "ReleasedGPCount": 0,
            "NewReleasedGPCount": 0,
            "ReleasedElementCount": 0,
            "ReleasedStiffnessFroNorm": 0.0,
            "ReleasedStiffnessRatio": 0.0,
        }
    ]
    rebalance_history: list[dict[str, float | int | bool]] = [
        {
            "Step": 0,
            "Applied": False,
            "Accepted": False,
            "Iterations": 0,
            "ResidualL2": 0.0,
            "Converged": True,
            "AllAttemptsConverged": True,
            "DamageOuterIterations": 0,
            "DamageOuterConverged": True,
            "FinalDamageChange": 0.0,
            "DamageBacktracks": 0,
        }
    ]
    baseline_stiffness_norm = float(sp.linalg.norm(pre.barK_M, ord="fro")) if pre.barK_M.nnz else 0.0
    current_released_stiffness_norm = 0.0
    plot_dir = _mode_result_dir(Path(__file__).resolve().parents[1], "figures", cfg) if cfg.save_plots else None
    
    tic = time.perf_counter()
    n = 1
    while n < load_factors.size:
        step_start_wall = time.perf_counter()
        _append_solver_progress(
            progress_path,
            {
                "Stage": "step_start",
                "Step": int(n),
                "CurrentTotalSteps": int(load_factors.size - 1),
                "LoadFactor": float(load_factors[n]),
                "LoadDisplacement": float(load_factors[n] * cfg.BD),
                "ElapsedSeconds": float(
                    time.perf_counter() - solve_start_wall
                ),
            },
        )
        if cfg.show_progress:
            print(
                f"\n========== Time Step: {n + 1} / "
                f"{load_factors.size} =========="
            )

        checkpoint_states = states.copy()
        checkpoint_linear_ctx = linear_ctx.copy()
        checkpoint_released_interface_mask = (
            released_interface_mask.copy()
        )
        checkpoint_cohesive_reference_weight = (
            cohesive_reference_weight.copy()
        )
        checkpoint_released_stiffness_norm = float(
            current_released_stiffness_norm
        )
        checkpoint_trace_length = len(trace_rows_all)

        U_red[:, n] = 0.0
        Lamu_red[:, n] = 0.0
        U_red[coupling.fmu, n] = U_red[coupling.fmu, n - 1]
        Lamu_red[coupling.flu, n] = Lamu_red[coupling.flu, n - 1]
        U_red[coupling.prescribed_right_dofs_eff, n] = (
            float(load_factors[n]) * float(cfg.BD)
        )
        U[:, n] = _expand_with_coupling(coupling, U_red[:, n])
        Lamu[:, n] = _expand_with_coupling(coupling, Lamu_red[:, n])

        applied_displacement_increment = float(cfg.BD) * float(
            load_factors[n] - load_factors[n - 1]
        )
        effective_damage_increment_cap = (
            _cohesive_damage_increment_cap_for_step(
                cfg,
                applied_displacement_increment,
            )
        )
        # ProjectorManager owns a resolved configuration copy.  Updating only
        # that copy keeps the user configuration immutable while ensuring
        # every cohesive projection within this load step (including the
        # fixed-damage outer loop) sees one consistent path bound.
        projectors.cfg.coh_damage_increment_cap = (
            effective_damage_increment_cap
        )
        configured_high_cap = getattr(
            cfg,
            "coh_damage_increment_cap_high_damage",
            None,
        )
        if (
            effective_damage_increment_cap is not None
            and getattr(
                cfg,
                "coh_damage_increment_rate_per_displacement",
                None,
            )
            is not None
            and configured_high_cap is not None
        ):
            projectors.cfg.coh_damage_increment_cap_high_damage = min(
                float(configured_high_cap),
                float(effective_damage_increment_cap),
            )
        else:
            projectors.cfg.coh_damage_increment_cap_high_damage = (
                configured_high_cap
            )

        step_cohesive_bm: np.ndarray | None = None
        step_cohesive_vol: np.ndarray | None = None
        if (
            _cohesive_kinematics_mode(cfg) == "current_corotational"
            and _cohesive_frame_update_mode(cfg) == "load_step"
            and pre.interface.edof.shape[0] > 0
        ):
            alpha_m = float(cfg.alpha if cfg.alpha_m is None else cfg.alpha_m)
            _, step_cohesive_bm, step_cohesive_vol = _current_corotational_cohesive_kinematics(
                mesh,
                pre,
                U[:, n - 1],
                alpha_m,
            )
            dynamic_barK = pre.barK_M
            if bulk_current_stiffness_enabled:
                dynamic_barK = _barK_with_current_bulk_reference(
                    mesh,
                    pre,
                    mats,
                    U[:, n - 1],
                    cfg,
                    initial_bulk_reference_stiffness,
                    dynamic_barK,
                )
            current_weights = _current_cohesive_reference_weights(
                pre,
                cfg,
                cohesive_reference_weight,
                released_interface_mask,
                released_reference_factor,
            )
            dynamic_barK = _barK_with_current_cohesive_reference(
                pre,
                mats,
                step_cohesive_bm,
                step_cohesive_vol,
                current_weights,
                dynamic_barK,
                degrade_membrane=bool(
                    getattr(cfg, "general_interface_damage_degrades_membrane", False)
                ),
            )
            coupling, _ = prepare_coupling(mesh, cfg, dynamic_barK)
            lu_free, k_fp = factorize_free_block(coupling)
            linear_ctx.coupling = coupling
            linear_ctx.lu_free = lu_free
            linear_ctx.k_fp = k_fp
            linear_ctx.barFu_red = _reduce_with_coupling(coupling, linear_ctx.barFu_full)
            linear_ctx.barFf_red = _reduce_with_coupling(coupling, linear_ctx.barFf_full)

        committed_d_int = states.d_int.copy()
        committed_delta_int = states.delta.copy()
        prv_dis = 1.0e10
        min_unconv = 10**9
        best_dis = float("inf")
        best_err = float("inf")
        best_step = 0
        best_state = states.copy()
        best_U = U[:, n].copy()
        best_Lamu = Lamu[:, n].copy()
        best_U_red = U_red[:, n].copy()
        best_Lamu_red = Lamu_red[:, n].copy()
        best_linear_ctx = linear_ctx.copy()
        best_cohesive_reference_weight = cohesive_reference_weight.copy()
        best_query_cloud: QueryCloudBundle | None = None
        chosen_query_cloud: QueryCloudBundle | None = None
        iter_err_history: list[float] = []
        step_new_released = 0
        step_converged = False
        iter_metric_histories: dict[str, list[float]] = {
            "MaxErr": [], "DisTotal": [], "DisBulkF": [], "DisBulkP": [], "DisInterface": [], "DisMembrane": [],
            "NumUnconv": [], "AnalyticAvgDistance": [],
        }

        total_ips = (
            (pre.bulk_strong.edof.shape[0] + pre.bulk_weak.edof.shape[0]) * cfg.ngp
            + pre.interface.edof.shape[0] * cfg.ngp_int
        )
        total_idx_checks = total_ips + (
            pre.interface.edof.shape[0] * cfg.ngp_int if cfg.membrane_enabled else 0
        )
        idx_unconv_tol = int(
            math.floor(max(0.0, float(cfg.idx_change_fraction_tol)) * max(total_idx_checks, 1))
        )
        local_error_tol = (
            float(cfg.max_local_error_convergence_tol)
            if cfg.max_local_error_convergence_tol is not None
            else (1.0e-3 if bool(cfg.engineering_convergence) else float(cfg.tol))
        )
        bulk_analytic = str(getattr(cfg, "bulk_projection_mode", "")).strip().lower() == "analytic"
        cohesive_analytic = (
            pre.interface.edof.shape[0] > 0
            and str(getattr(cfg, "coh_projection_mode", "")).strip().lower() == "analytic"
        )
        membrane_analytic = (
            cfg.membrane_enabled
            and str(getattr(cfg, "memb_mode", "")).strip().lower() == "analytic"
        )
        analytic_projection_active = bulk_analytic or cohesive_analytic or membrane_analytic
        analytic_distance_tol = max(
            float(getattr(cfg, "analytic_distance_convergence_tol", 1.0e-10)),
            0.0,
        )
        acceleration_mode = str(getattr(cfg, "analytic_global_acceleration", "off")).strip().lower()
        aitken_enabled = analytic_projection_active and acceleration_mode == "aitken"
        anderson_enabled = analytic_projection_active and acceleration_mode == "anderson"
        state_anderson_enabled = analytic_projection_active and acceleration_mode == "anderson_state"
        aitken_omega = float(getattr(cfg, "analytic_aitken_omega_initial", 1.0))
        aitken_omega_min = float(getattr(cfg, "analytic_aitken_omega_min", 0.1))
        aitken_omega_max = float(getattr(cfg, "analytic_aitken_omega_max", 1.8))
        aitken_previous_residual: np.ndarray | None = None
        anderson_iterate_history: list[np.ndarray] = []
        anderson_residual_history: list[np.ndarray] = []
        state_anderson_iterate_history: list[np.ndarray] = []
        state_anderson_residual_history: list[np.ndarray] = []

        for k in range(1, cfg.maxIter + 1):
            previous_bar_fu = linear_ctx.barFu_full.copy()
            previous_bar_ff = linear_ctx.barFf_full.copy()
            previous_states = states.copy()
            rhs_u = linear_ctx.barFu_red[coupling.fmu] - linear_ctx.k_fp @ U_red[coupling.pmu, n]
            rhs_lam = linear_ctx.barFf_red[coupling.flu] - linear_ctx.k_fp @ Lamu_red[coupling.pmu, n]
            U_red[coupling.fmu, n] = linear_ctx.lu_free.solve(rhs_u)
            Lamu_red[coupling.flu, n] = linear_ctx.lu_free.solve(rhs_lam)
            U[:, n] = _expand_with_coupling(coupling, U_red[:, n])
            Lamu[:, n] = _expand_with_coupling(coupling, Lamu_red[:, n])

            diag = _run_iteration_kdtree(
                cfg,
                mesh,
                pre,
                mats,
                projectors,
                states,
                U[:, n],
                Lamu[:, n],
                step_idx=n,
                iter_idx=k,
                load_factor=float(load_factors[n]),
                committed_damage_int=committed_d_int,
                committed_delta_int=committed_delta_int,
                released_interface_mask=released_interface_mask,
                cohesive_reference_weight=cohesive_reference_weight,
                cohesive_bm_override=step_cohesive_bm,
                cohesive_vol_override=step_cohesive_vol,
            )
            
            release_changed = False
            if (
                bool(getattr(cfg, "coh_front_release_enabled", False))
                and front_release_mode == "continuous"
                and diag.cohesive_damage_new is not None
            ):
                residual_factor = min(max(float(released_reference_factor), 0.0), 1.0)
                new_weight = _cohesive_damage_reference_weight(
                    np.asarray(diag.cohesive_damage_new, dtype=np.float64),
                    cfg,
                    residual_factor,
                )
                weight_update_tol = max(
                    float(getattr(cfg, "coh_front_release_weight_update_tol", 1.0e-10)),
                    0.0,
                )
                if (
                    new_weight.shape == cohesive_reference_weight.shape
                    and np.max(
                        np.abs(new_weight - cohesive_reference_weight),
                        initial=0.0,
                    )
                    > weight_update_tol
                ):
                    release_changed = True
                    old_degraded_count = int(np.count_nonzero(cohesive_reference_weight < 1.0 - 1.0e-10))
                    cohesive_reference_weight = new_weight
                    new_degraded_count = int(np.count_nonzero(cohesive_reference_weight < 1.0 - 1.0e-10))
                    step_new_released += max(new_degraded_count - old_degraded_count, 0)
                    release_weights = 1.0 - cohesive_reference_weight
                    released_k = _cohesive_reference_stiffness_for_weights(pre, mats, release_weights)
                    if bool(getattr(cfg, "general_interface_damage_degrades_membrane", False)):
                        released_k = released_k + _membrane_reference_stiffness_for_weights(
                            pre,
                            mats,
                            release_weights,
                        )
                    current_released_stiffness_norm = float(sp.linalg.norm(released_k, ord="fro")) if released_k.nnz else 0.0
                    dynamic_barK = _barK_with_weighted_cohesive_reference(
                        pre,
                        mats,
                        cohesive_reference_weight,
                        degrade_membrane=bool(
                            getattr(cfg, "general_interface_damage_degrades_membrane", False)
                        ),
                    )
                    new_coupling, _ = prepare_coupling(mesh, cfg, dynamic_barK)
                    if new_coupling.ndof_eff != coupling.ndof_eff or new_coupling.ndof_full != coupling.ndof_full:
                        raise RuntimeError("Dynamic cohesive degradation changed coupling dimensions unexpectedly.")
                    coupling = new_coupling
                    lu_free, k_fp = factorize_free_block(coupling)
                    linear_ctx.coupling = coupling
                    linear_ctx.lu_free = lu_free
                    linear_ctx.k_fp = k_fp
            elif diag.released_interface_mask is not None and np.any(diag.released_interface_mask):
                new_release_mask = released_interface_mask | np.asarray(diag.released_interface_mask, dtype=bool)
                if not np.array_equal(new_release_mask, released_interface_mask):
                    release_changed = True
                    old_release_count = int(np.count_nonzero(released_interface_mask))
                    released_interface_mask = new_release_mask
                    step_new_released += int(np.count_nonzero(released_interface_mask)) - old_release_count
                    released_k = _cohesive_reference_stiffness_for_mask(pre, mats, released_interface_mask)
                    current_released_stiffness_norm = float(sp.linalg.norm(released_k, ord="fro")) if released_k.nnz else 0.0
                    dynamic_barK = _barK_with_released_cohesive_reference(
                        pre,
                        mats,
                        released_interface_mask,
                        released_reference_factor,
                    )
                    new_coupling, _ = prepare_coupling(mesh, cfg, dynamic_barK)
                    if new_coupling.ndof_eff != coupling.ndof_eff or new_coupling.ndof_full != coupling.ndof_full:
                        raise RuntimeError("Dynamic TAST release changed coupling dimensions unexpectedly.")
                    coupling = new_coupling
                    lu_free, k_fp = factorize_free_block(coupling)
                    linear_ctx.coupling = coupling
                    linear_ctx.lu_free = lu_free
                    linear_ctx.k_fp = k_fp

            current_cohesive_iteration = (
                _cohesive_kinematics_mode(cfg) == "current_corotational"
                and _cohesive_frame_update_mode(cfg) == "iteration"
                and diag.cohesive_bm is not None
                and diag.cohesive_vol is not None
            )
            current_cohesive_step = step_cohesive_bm is not None and step_cohesive_vol is not None
            if bulk_current_stiffness_enabled or current_cohesive_iteration or (current_cohesive_step and release_changed):
                dynamic_barK = pre.barK_M
                if bulk_current_stiffness_enabled:
                    dynamic_barK = _barK_with_current_bulk_reference(
                        mesh,
                        pre,
                        mats,
                        U[:, n],
                        cfg,
                        initial_bulk_reference_stiffness,
                        dynamic_barK,
                    )
                if current_cohesive_iteration or current_cohesive_step:
                    current_weights = _current_cohesive_reference_weights(
                        pre,
                        cfg,
                        cohesive_reference_weight,
                        released_interface_mask,
                        released_reference_factor,
                    )
                    dynamic_barK = _barK_with_current_cohesive_reference(
                        pre,
                        mats,
                        diag.cohesive_bm if current_cohesive_iteration else step_cohesive_bm,
                        diag.cohesive_vol if current_cohesive_iteration else step_cohesive_vol,
                        current_weights,
                        dynamic_barK,
                        degrade_membrane=bool(
                            getattr(cfg, "general_interface_damage_degrades_membrane", False)
                        ),
                    )
                elif front_release_mode == "continuous":
                    dynamic_barK = _barK_with_weighted_cohesive_reference(
                        pre,
                        mats,
                        cohesive_reference_weight,
                        dynamic_barK,
                        degrade_membrane=bool(
                            getattr(cfg, "general_interface_damage_degrades_membrane", False)
                        ),
                    )
                elif np.any(released_interface_mask):
                    dynamic_barK = _barK_with_released_cohesive_reference(
                        pre,
                        mats,
                        released_interface_mask,
                        released_reference_factor,
                        dynamic_barK,
                    )
                new_coupling, _ = prepare_coupling(mesh, cfg, dynamic_barK)
                if new_coupling.ndof_eff != coupling.ndof_eff or new_coupling.ndof_full != coupling.ndof_full:
                    raise RuntimeError("Dynamic current-configuration stiffness update changed coupling dimensions unexpectedly.")
                coupling = new_coupling
                lu_free, k_fp = factorize_free_block(coupling)
                linear_ctx.coupling = coupling
                linear_ctx.lu_free = lu_free
                linear_ctx.k_fp = k_fp

            if state_anderson_enabled and not release_changed:
                mixed_state = _anderson_mixed_update(
                    _continuous_state_vector(previous_states),
                    _continuous_state_vector(states),
                    state_anderson_iterate_history,
                    state_anderson_residual_history,
                    history=int(getattr(cfg, "analytic_anderson_history", 6)),
                    regularization=float(
                        getattr(cfg, "analytic_anderson_regularization", 1.0e-10)
                    ),
                    damping=float(getattr(cfg, "analytic_anderson_damping", 1.0)),
                    safeguard=float(getattr(cfg, "analytic_anderson_safeguard", 10.0)),
                )
                _set_continuous_state_vector(states, mixed_state)
                mixed_components = _assemble_force_components(
                    states,
                    pre,
                    mats,
                    cohesive_reference_weight=_current_cohesive_reference_weights(
                        pre,
                        cfg,
                        cohesive_reference_weight,
                        released_interface_mask,
                        released_reference_factor,
                    ),
                    cohesive_bm=diag.cohesive_bm,
                    cohesive_vol=diag.cohesive_vol,
                    use_admissible_forces=False,
                    degrade_membrane=bool(
                        getattr(cfg, "general_interface_damage_degrades_membrane", False)
                    ),
                )
                linear_ctx.barFu_full = np.zeros_like(diag.barFu_full)
                linear_ctx.barFf_full = np.zeros_like(diag.barFf_full)
                for mixed_u, mixed_f in mixed_components.values():
                    linear_ctx.barFu_full += mixed_u
                    linear_ctx.barFf_full += mixed_f
            elif anderson_enabled and not release_changed:
                current_fields = np.concatenate([previous_bar_fu, previous_bar_ff])
                mapped_fields = np.concatenate([diag.barFu_full, diag.barFf_full])
                mixed_fields = _anderson_mixed_update(
                    current_fields,
                    mapped_fields,
                    anderson_iterate_history,
                    anderson_residual_history,
                    history=int(getattr(cfg, "analytic_anderson_history", 6)),
                    regularization=float(
                        getattr(cfg, "analytic_anderson_regularization", 1.0e-10)
                    ),
                    damping=float(getattr(cfg, "analytic_anderson_damping", 1.0)),
                    safeguard=float(getattr(cfg, "analytic_anderson_safeguard", 10.0)),
                )
                split = previous_bar_fu.size
                linear_ctx.barFu_full = mixed_fields[:split]
                linear_ctx.barFf_full = mixed_fields[split:]
            elif aitken_enabled and not release_changed:
                fixed_point_residual = np.concatenate(
                    [diag.barFu_full - previous_bar_fu, diag.barFf_full - previous_bar_ff]
                )
                if aitken_previous_residual is not None:
                    aitken_omega = _aitken_relaxation_factor(
                        aitken_previous_residual,
                        fixed_point_residual,
                        aitken_omega,
                        aitken_omega_min,
                        aitken_omega_max,
                    )
                aitken_previous_residual = fixed_point_residual
                linear_ctx.barFu_full = previous_bar_fu + aitken_omega * (diag.barFu_full - previous_bar_fu)
                linear_ctx.barFf_full = previous_bar_ff + aitken_omega * (diag.barFf_full - previous_bar_ff)
            else:
                linear_ctx.barFu_full = diag.barFu_full
                linear_ctx.barFf_full = diag.barFf_full
                if release_changed:
                    aitken_previous_residual = None
                    aitken_omega = float(getattr(cfg, "analytic_aitken_omega_initial", 1.0))
                    anderson_iterate_history.clear()
                    anderson_residual_history.clear()
                    state_anderson_iterate_history.clear()
                    state_anderson_residual_history.clear()
            linear_ctx.barFu_red = _reduce_with_coupling(coupling, linear_ctx.barFu_full)
            linear_ctx.barFf_red = _reduce_with_coupling(coupling, linear_ctx.barFf_full)
            if diag.trace_rows:
                trace_rows_all.extend(diag.trace_rows)

            # Only analytic material-graph projections are expected to drive
            # their phase-space distance to zero.  A discrete KDTree branch
            # (notably the membrane branch in hybrid runs) retains a finite
            # quantization distance even after its neighbor indices stabilize.
            analytic_distance_sum = 0.0
            analytic_ip_count = 0
            if bulk_analytic:
                analytic_distance_sum += float(diag.dis_bulk_F + diag.dis_bulk_P)
                analytic_ip_count += int(diag.n_bulk)
            if cohesive_analytic:
                analytic_distance_sum += float(diag.dis_interface)
                analytic_ip_count += int(diag.n_int)
            if membrane_analytic:
                analytic_distance_sum += float(diag.dis_membrane)
                analytic_ip_count += int(diag.n_memb)
            analytic_average_distance = analytic_distance_sum / max(analytic_ip_count, 1)

            iter_err_history.append(float(diag.max_local_error))
            iter_metric_histories["MaxErr"].append(float(diag.max_local_error))
            iter_metric_histories["DisTotal"].append(float(diag.dis_total))
            iter_metric_histories["DisBulkF"].append(float(diag.dis_bulk_F))
            iter_metric_histories["DisBulkP"].append(float(diag.dis_bulk_P))
            iter_metric_histories["DisInterface"].append(float(diag.dis_interface))
            iter_metric_histories["DisMembrane"].append(float(diag.dis_membrane))
            iter_metric_histories["NumUnconv"].append(float(diag.num_unconv))
            iter_metric_histories["AnalyticAvgDistance"].append(float(analytic_average_distance))

            if cfg.enable_plots:
                _update_live_convergence(iter_metric_histories, step_idx=n, dpi=cfg.figure_dpi)

            if analytic_projection_active:
                better_iteration = (
                    diag.num_unconv < min_unconv
                    or (
                        diag.num_unconv == min_unconv
                        and (
                            diag.dis_total < best_dis
                            or (math.isclose(diag.dis_total, best_dis) and diag.max_local_error < best_err)
                        )
                    )
                )
            else:
                better_iteration = (
                    diag.num_unconv < min_unconv
                    or (
                        diag.num_unconv == min_unconv
                        and (
                            diag.max_local_error < best_err
                            or (math.isclose(diag.max_local_error, best_err) and diag.dis_total < best_dis)
                        )
                    )
                )
            if (not release_changed) and better_iteration:
                min_unconv = diag.num_unconv
                best_dis = diag.dis_total
                best_err = diag.max_local_error
                best_step = k
                best_state = states.copy()
                best_U = U[:, n].copy()
                best_Lamu = Lamu[:, n].copy()
                best_U_red = U_red[:, n].copy()
                best_Lamu_red = Lamu_red[:, n].copy()
                best_linear_ctx = linear_ctx.copy()
                best_cohesive_reference_weight = cohesive_reference_weight.copy()
                best_query_cloud = diag.query_cloud

            if cfg.show_progress and (k == 1 or k % 10 == 0 or diag.num_unconv == 0 or release_changed):
                best_tag = " [BEST]" if k == best_step else ""
                avg_bulk = (diag.dis_bulk_F + diag.dis_bulk_P) / max(diag.n_bulk, 1)
                avg_int = diag.dis_interface / max(diag.n_int, 1)
                avg_memb = diag.dis_membrane / max(diag.n_memb, 1)
                print(
                    f"  Iter {k:4d} | Dis: {diag.dis_total:.4e} | "
                    f"AvgBulk: {avg_bulk:.4e} | AvgInt: {avg_int:.4e} | AvgMemb: {avg_memb:.4e} | "
                    f"MaxErr: {diag.max_local_error:.4e} | Unconv: {diag.num_unconv}/{total_idx_checks}{best_tag}"
                    + (f" | Aitken: {aitken_omega:.3f}" if aitken_enabled else "")
                )

            if release_changed:
                prv_dis = diag.dis_total
                continue

            average_distance = analytic_average_distance
            distance_converged = (
                (not analytic_projection_active)
                or average_distance <= analytic_distance_tol
            )
            if (
                diag.num_unconv <= idx_unconv_tol
                and diag.max_local_error <= local_error_tol
                and distance_converged
            ):
                chosen_query_cloud = diag.query_cloud
                if cfg.show_progress:
                    print(f"  >> CONVERGED at Iter {k}")
                step_converged = True
                break
            if diag.num_unconv <= idx_unconv_tol and cfg.show_progress and (k == 1 or k % 10 == 0):
                print(
                    f"  .. KDTree index changes within tolerance ({diag.num_unconv}<={idx_unconv_tol}), "
                    f"waiting for MaxErr <= {local_error_tol:.4e} (current {diag.max_local_error:.4e})"
                    + (
                        f" and AvgDis <= {analytic_distance_tol:.4e} (current {average_distance:.4e})"
                        if analytic_projection_active
                        else ""
                    )
                )
                
            if k >= cfg.maxIter:
                if cfg.show_progress:
                    print(f"  !! Max Iter reached. Restoring BEST from Iter {best_step}")
                states = best_state.copy()
                U[:, n] = best_U
                Lamu[:, n] = best_Lamu
                U_red[:, n] = best_U_red
                Lamu_red[:, n] = best_Lamu_red
                linear_ctx = best_linear_ctx.copy()
                cohesive_reference_weight = best_cohesive_reference_weight.copy()
                chosen_query_cloud = best_query_cloud
                break
            prv_dis = diag.dis_total

        analytic_rebalance_applied = bool(
            getattr(cfg, "analytic_fixed_damage_rebalance", False)
        )
        kdtree_rebalance_applied = bool(
            getattr(cfg, "kdtree_fixed_damage_rebalance", False)
        )
        rebalance_applied = analytic_rebalance_applied or kdtree_rebalance_applied
        rebalance_accepted = False
        rebalance_all_attempts_converged = True
        damage_outer_iterations = 0
        damage_outer_converged = True
        final_damage_change = 0.0
        damage_backtracks = 0
        if rebalance_applied:
            data_bulk_rebalance = bool(
                kdtree_rebalance_applied
                and str(cfg.bulk_projection_mode).strip().lower() == "kdtree"
            )
            data_cohesive_rebalance = bool(
                kdtree_rebalance_applied
                and str(cfg.coh_projection_mode).strip().lower() == "kdtree"
            )
            damage_outer_limit = (
                int(getattr(cfg, "kdtree_rebalance_damage_outer_iters", 0))
                if data_cohesive_rebalance and bool(cfg.damage_enabled)
                else 0
            )
            damage_outer_tolerance = float(
                getattr(cfg, "kdtree_rebalance_damage_outer_tol", 1.0e-12)
            )
            damage_outer_update = str(
                getattr(
                    cfg,
                    "kdtree_rebalance_damage_outer_update",
                    "fixed_point",
                )
            ).strip().lower()
            damage_outer_relaxation = float(
                getattr(
                    cfg,
                    "kdtree_rebalance_damage_outer_relaxation",
                    1.0,
                )
            )
            damage_outer_converged = damage_outer_limit == 0
            damage_candidate = states.d_int.copy()
            damage_candidate_idx = states.idx_int.copy()
            accepted_damage = damage_candidate.copy()
            accepted_damage_idx = damage_candidate_idx.copy()
            accepted_rebalance = None
            last_rebalance_attempt = None
            rebalance_displacement_seed = U[:, n].copy()

            def project_damage_after_rebalance(
                rebalance_state,
                current_damage: np.ndarray,
            ) -> tuple[np.ndarray, np.ndarray, float]:
                _, _, projected_damage, projected_idx = (
                    projectors.predict_cohesive_batch(
                        rebalance_state.cohesive_delta,
                        committed_d_int,
                        committed_delta_int,
                        traction_trial=rebalance_state.cohesive_traction,
                    )
                )
                projected_damage = np.asarray(
                    projected_damage, dtype=np.float64
                ).reshape(states.d_int.shape)
                projected_damage, change = (
                    _damage_outer_fixed_point_update(
                        projected_damage,
                        current_damage,
                        committed_d_int,
                        relaxation=damage_outer_relaxation,
                        update_mode=damage_outer_update,
                    )
                )
                projected_idx = np.asarray(
                    projected_idx, dtype=np.int64
                ).reshape(states.idx_int.shape)
                return projected_damage, projected_idx, change

            for outer_iteration in range(damage_outer_limit + 1):
                rebalance_attempt = rebalance_fixed_damage_analytic(
                    mesh,
                    pre,
                    mats,
                    cfg,
                    rebalance_displacement_seed,
                    damage_candidate,
                    released_interface_mask,
                    max_iterations=int(
                        getattr(cfg, "analytic_rebalance_max_iter", 20)
                    ),
                    residual_tolerance=float(
                        getattr(cfg, "analytic_rebalance_residual_tol", 1.0e-8)
                    ),
                    tangent_fd_epsilon=float(
                        getattr(cfg, "analytic_rebalance_tangent_fd_eps", 1.0e-7)
                    ),
                    line_search_steps=int(
                        getattr(
                            cfg,
                            "analytic_rebalance_line_search_steps",
                            10,
                        )
                    ),
                    bulk_data_projector=(
                        projectors if data_bulk_rebalance else None
                    ),
                    bulk_data_neighbors=int(
                        getattr(cfg, "kdtree_rebalance_neighbors", 32)
                    ),
                    cohesive_data_projector=(
                        projectors if data_cohesive_rebalance else None
                    ),
                    cohesive_data_neighbors=int(
                        getattr(cfg, "kdtree_rebalance_neighbors", 32)
                    ),
                    cohesive_data_damage_weight=float(
                        getattr(cfg, "kdtree_rebalance_damage_weight", 1000.0)
                    ),
                )
                last_rebalance_attempt = rebalance_attempt
                strict_rebalance_converged = bool(rebalance_attempt.converged)
                relaxed_acceptance_tolerance = getattr(
                    cfg,
                    "kdtree_rebalance_accept_residual_tol",
                    None,
                )
                relaxed_rebalance_accepted = bool(
                    kdtree_rebalance_applied
                    and relaxed_acceptance_tolerance is not None
                    and float(rebalance_attempt.residual_l2)
                    <= float(relaxed_acceptance_tolerance)
                )
                if not strict_rebalance_converged:
                    rebalance_all_attempts_converged = False
                if (
                    not strict_rebalance_converged
                    and not relaxed_rebalance_accepted
                ):
                    damage_backtracking_enabled = bool(
                        getattr(
                            cfg,
                            "kdtree_rebalance_damage_backtracking",
                            False,
                        )
                    )
                    failed_damage_increment = float(
                        np.max(
                            np.abs(damage_candidate - accepted_damage),
                            initial=0.0,
                        )
                    )
                    minimum_backtrack_increment = float(
                        getattr(
                            cfg,
                            "kdtree_rebalance_damage_backtrack_min_increment",
                            1.0e-6,
                        )
                    )
                    if (
                        damage_backtracking_enabled
                        and accepted_rebalance is not None
                        and failed_damage_increment
                        > minimum_backtrack_increment
                        and outer_iteration < damage_outer_limit
                    ):
                        (
                            damage_candidate,
                            final_damage_change,
                        ) = _damage_outer_backtrack_update(
                            damage_candidate,
                            accepted_damage,
                            committed_d_int,
                            factor=float(
                                getattr(
                                    cfg,
                                    "kdtree_rebalance_damage_backtrack_factor",
                                    0.5,
                                )
                            ),
                        )
                        rebalance_displacement_seed = (
                            accepted_rebalance.displacement.copy()
                        )
                        damage_outer_iterations = outer_iteration + 1
                        damage_backtracks += 1
                        continue
                    if damage_outer_limit > 0:
                        (
                            damage_next,
                            damage_next_idx,
                            final_damage_change,
                        ) = project_damage_after_rebalance(
                            rebalance_attempt,
                            damage_candidate,
                        )
                        damage_outer_iterations = outer_iteration + 1
                        if (
                            final_damage_change > damage_outer_tolerance
                            and outer_iteration < damage_outer_limit
                        ):
                            damage_candidate = damage_next
                            damage_candidate_idx = damage_next_idx
                            rebalance_displacement_seed = (
                                rebalance_attempt.displacement
                            )
                            continue
                    break

                accepted_rebalance = rebalance_attempt
                rebalance_displacement_seed = rebalance_attempt.displacement
                accepted_damage = damage_candidate.copy()
                accepted_damage_idx = damage_candidate_idx.copy()
                if damage_outer_limit == 0:
                    break

                # Re-query damage on the compatible equilibrium gap.  The
                # optional monotone active-set mode retains tentative
                # activations; fixed-point mode permits deactivation down to
                # the committed-history lower bound.
                (
                    damage_next,
                    damage_next_idx,
                    final_damage_change,
                ) = project_damage_after_rebalance(
                    rebalance_attempt,
                    damage_candidate,
                )
                damage_outer_iterations = outer_iteration + 1
                if final_damage_change <= damage_outer_tolerance:
                    damage_outer_converged = True
                    accepted_damage_idx = damage_next_idx
                    break
                if outer_iteration >= damage_outer_limit:
                    break
                damage_candidate = damage_next
                damage_candidate_idx = damage_next_idx

            rebalance_accepted = _rebalance_candidate_is_acceptable(
                candidate_available=accepted_rebalance is not None,
                damage_outer_limit=damage_outer_limit,
                damage_outer_converged=damage_outer_converged,
                require_damage_outer_convergence=bool(
                    getattr(
                        cfg,
                        "kdtree_rebalance_require_damage_outer_convergence",
                        False,
                    )
                ),
            )
            if not rebalance_accepted:
                accepted_rebalance = None
            if rebalance_accepted:
                rebalance = accepted_rebalance
                U[:, n] = rebalance.displacement
                U_red[:, n] = 0.0
                U_red[coupling.rep_eff, n] = U[:, n]
                Lamu[:, n] = 0.0
                Lamu_red[:, n] = 0.0
                states.F_s = rebalance.bulk_strong_F.copy()
                states.P_s = rebalance.bulk_strong_P.copy()
                states.F_w = rebalance.bulk_weak_F.copy()
                states.P_w = rebalance.bulk_weak_P.copy()
                states.delta = rebalance.cohesive_delta.copy()
                states.trac = rebalance.cohesive_traction.copy()
                states.d_int = accepted_damage.copy()
                states.idx_int = accepted_damage_idx.copy()
                if cfg.membrane_enabled:
                    states.F_m = rebalance.membrane_F.copy()
                    states.P_m = rebalance.membrane_P.copy()
                rebalanced_components = _assemble_force_components(
                    states,
                    pre,
                    mats,
                    cohesive_reference_weight=_current_cohesive_reference_weights(
                        pre,
                        cfg,
                        cohesive_reference_weight,
                        released_interface_mask,
                        released_reference_factor,
                    ),
                    use_admissible_forces=False,
                    degrade_membrane=bool(
                        getattr(
                            cfg,
                            "general_interface_damage_degrades_membrane",
                            False,
                        )
                    ),
                )
                linear_ctx.barFu_full = np.zeros_like(linear_ctx.barFu_full)
                linear_ctx.barFf_full = np.zeros_like(linear_ctx.barFf_full)
                for rebalanced_u, rebalanced_f in rebalanced_components.values():
                    linear_ctx.barFu_full += rebalanced_u
                    linear_ctx.barFf_full += rebalanced_f
                linear_ctx.barFu_red = _reduce_with_coupling(
                    coupling, linear_ctx.barFu_full
                )
                linear_ctx.barFf_red = _reduce_with_coupling(
                    coupling, linear_ctx.barFf_full
                )
            rebalance_history.append(
                {
                    "Step": int(n),
                    "AppliedDisplacementIncrement": float(
                        applied_displacement_increment
                    ),
                    "EffectiveDamageIncrementCap": (
                        float(effective_damage_increment_cap)
                        if effective_damage_increment_cap is not None
                        else float("nan")
                    ),
                    "Applied": True,
                    "Accepted": bool(rebalance_accepted),
                    "Iterations": int(
                        accepted_rebalance.iterations
                        if accepted_rebalance is not None
                        else last_rebalance_attempt.iterations
                    ),
                    "ResidualL2": float(
                        accepted_rebalance.residual_l2
                        if accepted_rebalance is not None
                        else last_rebalance_attempt.residual_l2
                    ),
                    "Converged": bool(
                        accepted_rebalance is not None
                        and accepted_rebalance.converged
                    ),
                    "AllAttemptsConverged": bool(
                        rebalance_all_attempts_converged
                    ),
                    "DamageOuterIterations": int(damage_outer_iterations),
                    "DamageOuterConverged": bool(damage_outer_converged),
                    "FinalDamageChange": float(final_damage_change),
                    "DamageBacktracks": int(damage_backtracks),
                }
            )
        else:
            rebalance_history.append(
                {
                    "Step": int(n),
                    "AppliedDisplacementIncrement": float(
                        applied_displacement_increment
                    ),
                    "EffectiveDamageIncrementCap": (
                        float(effective_damage_increment_cap)
                        if effective_damage_increment_cap is not None
                        else float("nan")
                    ),
                    "Applied": False,
                    "Accepted": False,
                    "Iterations": 0,
                    "ResidualL2": float("nan"),
                    "Converged": True,
                    "AllAttemptsConverged": True,
                    "DamageOuterIterations": 0,
                    "DamageOuterConverged": True,
                    "FinalDamageChange": 0.0,
                    "DamageBacktracks": 0,
                }
            )

        branch_diagnostics = _load_step_branch_diagnostics(
            states.d_int,
            committed_d_int,
            damage_threshold=float(
                getattr(cfg, "load_step_damage_threshold", 0.5)
            ),
            failure_threshold=float(
                getattr(cfg, "load_step_failure_threshold", 0.95)
            ),
        )
        branch_increment_limit = getattr(
            cfg,
            "load_step_max_damage_increment",
            None,
        )
        if effective_damage_increment_cap is not None:
            rate_limit = float(effective_damage_increment_cap)
            if branch_increment_limit is None:
                branch_increment_limit = rate_limit
            else:
                branch_increment_limit = min(
                    float(branch_increment_limit),
                    rate_limit,
                )
        branch_accepted = _load_step_branch_is_acceptable(
            branch_diagnostics,
            rebalance_applied=rebalance_applied,
            rebalance_accepted=rebalance_accepted,
            reject_failed_rebalance=bool(
                getattr(cfg, "load_step_reject_failed_rebalance", False)
            ),
            max_damage_increment=branch_increment_limit,
            max_new_damaged_points=getattr(
                cfg, "load_step_max_new_damaged_points", None
            ),
        )
        rebalance_history[-1].update(
            {
                "MaxDamageIncrement": float(
                    branch_diagnostics.max_damage_increment
                ),
                "NewDamagedPoints": int(
                    branch_diagnostics.new_damaged_points
                ),
                "NewFailedPoints": int(
                    branch_diagnostics.new_failed_points
                ),
                "BranchAccepted": bool(branch_accepted),
            }
        )
        if (
            not branch_accepted
            and (
                adaptive_cutback_enabled
                or str(
                    getattr(cfg, "load_step_reject_action", "continue")
                ).strip().lower()
                == "raise"
            )
        ):
            reasons: list[str] = []
            if (
                bool(
                    getattr(
                        cfg,
                        "load_step_reject_failed_rebalance",
                        False,
                    )
                )
                and rebalance_applied
                and not rebalance_accepted
            ):
                rebalance_record = rebalance_history[-1]
                reasons.append(
                    "fixed-damage rebalance was rejected "
                    "("
                    f"residual={float(rebalance_record['ResidualL2']):.6g}, "
                    "inner_iterations="
                    f"{int(rebalance_record['Iterations'])}, "
                    "inner_converged="
                    f"{bool(rebalance_record['Converged'])}, "
                    "damage_outer="
                    f"{int(rebalance_record['DamageOuterIterations'])}/"
                    f"{int(getattr(cfg, 'kdtree_rebalance_damage_outer_iters', 0))}, "
                    "damage_outer_converged="
                    f"{bool(rebalance_record['DamageOuterConverged'])}, "
                    "final_damage_change="
                    f"{float(rebalance_record['FinalDamageChange']):.6g}, "
                    "damage_backtracks="
                    f"{int(rebalance_record['DamageBacktracks'])}"
                    ")"
                )
            increment_limit = branch_increment_limit
            if (
                increment_limit is not None
                and branch_diagnostics.max_damage_increment
                > float(increment_limit)
                + max(1.0e-12, 1.0e-10 * abs(float(increment_limit)))
            ):
                reasons.append(
                    "max damage increment "
                    f"{branch_diagnostics.max_damage_increment:.6g} exceeds "
                    f"{float(increment_limit):.6g}"
                )
            crossing_limit = getattr(
                cfg, "load_step_max_new_damaged_points", None
            )
            if (
                crossing_limit is not None
                and branch_diagnostics.new_damaged_points
                > int(crossing_limit)
            ):
                reasons.append(
                    f"{branch_diagnostics.new_damaged_points} integration "
                    f"points crossed D={float(getattr(cfg, 'load_step_damage_threshold', 0.5)):.3g}; "
                    f"limit is {int(crossing_limit)}"
                )
            reason_text = "; ".join(reasons) or "branch guard rejected state"
            if adaptive_cutback_enabled:
                maximum_events = int(
                    getattr(cfg, "adaptive_load_cutback_max_events", 20)
                )
                if len(adaptive_cutback_history) >= maximum_events:
                    _append_solver_progress(
                        progress_path,
                        {
                            "Stage": "load_step_rejected",
                            "Step": int(n),
                            "LoadFactor": float(load_factors[n]),
                            "LoadDisplacement": float(
                                cfg.BD * load_factors[n]
                            ),
                            "AdaptiveEvents": int(
                                len(adaptive_cutback_history)
                            ),
                            "Reason": (
                                f"adaptive cutback exhausted "
                                f"{maximum_events} events; last rejection: "
                                f"{reason_text}"
                            ),
                        },
                    )
                    raise LoadStepRejectedError(
                        step=n,
                        load_factor=float(load_factors[n]),
                        reason=(
                            f"adaptive cutback exhausted {maximum_events} "
                            f"events; last rejection: {reason_text}"
                        ),
                    )
                previous_factor = float(load_factors[n - 1])
                rejected_factor = float(load_factors[n])
                previous_time = float(time_grid[n - 1])
                rejected_time = float(time_grid[n])
                cutback_factor = float(
                    getattr(cfg, "adaptive_load_cutback_factor", 0.5)
                )
                try:
                    refined_factors, inserted_factor = (
                        _insert_adaptive_cutback_factor(
                            load_factors,
                            failed_step=n,
                            cutback_factor=cutback_factor,
                            prescribed_displacement=float(cfg.BD),
                            minimum_displacement_increment=float(
                                getattr(
                                    cfg,
                                    "adaptive_load_cutback_min_displacement",
                                    1.0e-4,
                                )
                            ),
                        )
                    )
                except RuntimeError as cutback_error:
                    _append_solver_progress(
                        progress_path,
                        {
                            "Stage": "load_step_rejected",
                            "Step": int(n),
                            "LoadFactor": rejected_factor,
                            "LoadDisplacement": float(
                                cfg.BD * rejected_factor
                            ),
                            "AdaptiveEvents": int(
                                len(adaptive_cutback_history)
                            ),
                            "Reason": (
                                f"{cutback_error} Last rejection: "
                                f"{reason_text}"
                            ),
                        },
                    )
                    raise LoadStepRejectedError(
                        step=n,
                        load_factor=rejected_factor,
                        reason=f"{cutback_error} Last rejection: {reason_text}",
                    ) from cutback_error
                if refined_factors.size > U.shape[1]:
                    raise RuntimeError(
                        "Adaptive cutback exceeded the preallocated load-path "
                        f"capacity {U.shape[1]}."
                    )
                inserted_time = previous_time + cutback_factor * (
                    rejected_time - previous_time
                )
                load_factors = refined_factors
                time_grid = np.insert(time_grid, n, inserted_time)
                adaptive_cutback_history.append(
                    {
                        "Event": int(len(adaptive_cutback_history) + 1),
                        "RejectedStep": int(n),
                        "PreviousLoadFactor": previous_factor,
                        "RejectedLoadFactor": rejected_factor,
                        "InsertedLoadFactor": float(inserted_factor),
                        "RejectedDisplacementIncrement": abs(
                            float(cfg.BD)
                            * (rejected_factor - previous_factor)
                        ),
                        "InsertedDisplacementIncrement": abs(
                            float(cfg.BD)
                            * (float(inserted_factor) - previous_factor)
                        ),
                        "RejectedMaxDamageIncrement": float(
                            branch_diagnostics.max_damage_increment
                        ),
                        "RejectedNewD05Points": int(
                            branch_diagnostics.new_damaged_points
                        ),
                        "RejectedNewD095Points": int(
                            branch_diagnostics.new_failed_points
                        ),
                        "RejectedRebalanceAccepted": bool(
                            rebalance_accepted
                        ),
                        "Reason": reason_text,
                    }
                )
                _append_solver_progress(
                    progress_path,
                    {
                        "Stage": "adaptive_cutback",
                        "Event": int(len(adaptive_cutback_history)),
                        "Step": int(n),
                        "RejectedLoadFactor": rejected_factor,
                        "InsertedLoadFactor": float(inserted_factor),
                        "RejectedDisplacementIncrement": abs(
                            float(cfg.BD)
                            * (rejected_factor - previous_factor)
                        ),
                        "InsertedDisplacementIncrement": abs(
                            float(cfg.BD)
                            * (float(inserted_factor) - previous_factor)
                        ),
                        "RejectedMaxDamageIncrement": float(
                            branch_diagnostics.max_damage_increment
                        ),
                        "RejectedNewD05Points": int(
                            branch_diagnostics.new_damaged_points
                        ),
                        "RejectedNewD095Points": int(
                            branch_diagnostics.new_failed_points
                        ),
                        "RejectedRebalanceAccepted": bool(
                            rebalance_accepted
                        ),
                        "StepWallSeconds": float(
                            time.perf_counter() - step_start_wall
                        ),
                        "Reason": reason_text,
                    },
                )

                # Restore every mutable quantity that may have changed during
                # the rejected trial.  Histories below this point have not yet
                # been appended, except for the current rebalance diagnostic.
                states = checkpoint_states
                linear_ctx = checkpoint_linear_ctx
                coupling = linear_ctx.coupling
                lu_free = linear_ctx.lu_free
                k_fp = linear_ctx.k_fp
                released_interface_mask = (
                    checkpoint_released_interface_mask
                )
                cohesive_reference_weight = (
                    checkpoint_cohesive_reference_weight
                )
                current_released_stiffness_norm = (
                    checkpoint_released_stiffness_norm
                )
                del trace_rows_all[checkpoint_trace_length:]
                rebalance_history.pop()
                U[:, n:] = 0.0
                Lamu[:, n:] = 0.0
                U_red[:, n:] = 0.0
                Lamu_red[:, n:] = 0.0
                if cfg.show_progress:
                    print(
                        "[adaptive-cutback] "
                        f"event={len(adaptive_cutback_history)}, "
                        f"rejected_factor={rejected_factor:.8g}, "
                        f"inserted_factor={float(inserted_factor):.8g}, "
                        f"new_steps={load_factors.size - 1}"
                    )
                continue
            _append_solver_progress(
                progress_path,
                {
                    "Stage": "load_step_rejected",
                    "Step": int(n),
                    "LoadFactor": float(load_factors[n]),
                    "LoadDisplacement": float(cfg.BD * load_factors[n]),
                    "AdaptiveEvents": int(len(adaptive_cutback_history)),
                    "Reason": reason_text,
                },
            )
            raise LoadStepRejectedError(
                step=n,
                load_factor=float(load_factors[n]),
                reason=reason_text,
            )

        if cfg.write_query_clouds and chosen_query_cloud is not None:
            if rebalance_accepted:
                # The Newton rebalance changes the compatible deformation and
                # material stresses after the last DD projection.  Export the
                # accepted, rebalanced material-graph states so trajectory
                # enrichment does not learn the discarded pre-rebalance branch.
                bulk_strong_state = np.concatenate(
                    [states.F_s, states.P_s], axis=-1
                ).reshape(-1, 8)
                bulk_weak_state = np.concatenate(
                    [states.F_w, states.P_w], axis=-1
                ).reshape(-1, 8)
                chosen_query_cloud.bulk_strong_query = bulk_strong_state.copy()
                chosen_query_cloud.bulk_weak_query = bulk_weak_state.copy()
                chosen_query_cloud.bulk_strong_projected = bulk_strong_state.copy()
                chosen_query_cloud.bulk_weak_projected = bulk_weak_state.copy()
                chosen_query_cloud.bulk_strong_idx = np.zeros(
                    bulk_strong_state.shape[0], dtype=np.int64
                )
                chosen_query_cloud.bulk_weak_idx = np.zeros(
                    bulk_weak_state.shape[0], dtype=np.int64
                )
                chosen_query_cloud.cohesive_delta_trial = states.delta.copy()
                chosen_query_cloud.cohesive_delta_star = states.delta.copy()
                chosen_query_cloud.cohesive_trac_trial = states.trac.copy()
                chosen_query_cloud.cohesive_trac_star = states.trac.copy()
                chosen_query_cloud.cohesive_damage_new = states.d_int.copy()
                if cfg.membrane_enabled:
                    membrane_state = np.concatenate(
                        [states.F_m[..., [0, 2]], states.P_m[..., [0, 2]]],
                        axis=-1,
                    ).reshape(-1, 4)
                    chosen_query_cloud.membrane_query = membrane_state.copy()
                    chosen_query_cloud.membrane_projected = membrane_state.copy()
                    chosen_query_cloud.membrane_idx = np.zeros(
                        membrane_state.shape[0], dtype=np.int64
                    )
            query_cloud_history.append(chosen_query_cloud)

        xy_c = mesh.xy + np.column_stack((U[0::2, n], U[1::2, n]))
        x_int_bot, y_int_bot, x_int_top, y_int_top = extract_interface_profiles(mesh, xy_c)
        step_error_history.append(iter_err_history)
        step_converged_history.append(step_converged)
        for key in step_metric_history:
            step_metric_history[key].append(iter_metric_histories[key])
        
        damage_history.append(states.d_int.copy())
        state_history.append(states.copy())
        cohesive_reference_weight_history.append(cohesive_reference_weight.copy())
        release_count = (
            int(np.count_nonzero(cohesive_reference_weight < 1.0 - 1.0e-10))
            if front_release_mode == "continuous"
            else int(np.count_nonzero(released_interface_mask))
        )
        release_element_count = (
            int(np.count_nonzero(np.any(cohesive_reference_weight < 1.0 - 1.0e-10, axis=1)))
            if front_release_mode == "continuous" and cohesive_reference_weight.size
            else (
                int(np.count_nonzero(np.any(released_interface_mask, axis=1)))
                if released_interface_mask.size
                else 0
            )
        )
        release_history.append(
            {
                "Step": int(n),
                "LoadFactor": float(load_factors[n]),
                "ReleasedGPCount": release_count,
                "NewReleasedGPCount": int(step_new_released),
                "ReleasedElementCount": release_element_count,
                "ReleasedStiffnessFroNorm": float(current_released_stiffness_norm),
                "ReleasedStiffnessRatio": (
                    float(current_released_stiffness_norm / baseline_stiffness_norm)
                    if baseline_stiffness_norm > 0.0
                    else 0.0
                ),
            }
        )
        
        if cfg.enable_plots:
            _update_live_state(mesh, xy_c, x_int_bot, y_int_bot, x_int_top, y_int_top, U[:, n], states.d_int, n, float(time_grid[n]), cfg.figure_dpi)

        if cfg.save_plots and (n % cfg.plot_every == 0 or n == time_grid.size - 1):
            save_path = plot_dir / f"step_{n:03d}.png"
            _save_plot_snapshot(
                mesh, xy_c, x_int_bot, y_int_bot, x_int_top, y_int_top,
                U[:, n], states.d_int, iter_metric_histories, step_idx=n,
                time_val=float(time_grid[n]), save_path=save_path, dpi=cfg.figure_dpi,
            )
        _append_solver_progress(
            progress_path,
            {
                "Stage": "step_accepted",
                "Step": int(n),
                "CurrentTotalSteps": int(load_factors.size - 1),
                "LoadFactor": float(load_factors[n]),
                "LoadDisplacement": float(load_factors[n] * cfg.BD),
                "MainIterations": int(len(iter_err_history)),
                "MainConverged": bool(step_converged),
                "RebalanceApplied": bool(rebalance_applied),
                "RebalanceAccepted": bool(rebalance_accepted),
                "MaxDamageIncrement": float(
                    branch_diagnostics.max_damage_increment
                ),
                "NewDamagedPoints": int(
                    branch_diagnostics.new_damaged_points
                ),
                "StepWallSeconds": float(
                    time.perf_counter() - step_start_wall
                ),
                "ElapsedSeconds": float(
                    time.perf_counter() - solve_start_wall
                ),
            },
        )
        n += 1

    accepted_step_count = int(load_factors.size)
    U = U[:, :accepted_step_count]
    Lamu = Lamu[:, :accepted_step_count]
    U_red = U_red[:, :accepted_step_count]
    Lamu_red = Lamu_red[:, :accepted_step_count]
    solver_wall_time = time.perf_counter() - tic
    cfg.load_path_factors = load_factors.tolist()
    cfg.nTs = int(load_factors.size - 1)
    _append_solver_progress(
        progress_path,
        {
            "Stage": "solve_complete",
            "AcceptedSteps": int(cfg.nTs),
            "AdaptiveCutbackEvents": int(len(adaptive_cutback_history)),
            "SolverWallSeconds": float(solver_wall_time),
        },
    )
    xy_deformed = mesh.xy + np.column_stack((U[0::2, -1], U[1::2, -1]))
    x_int_bot, y_int_bot, x_int_top, y_int_top = extract_interface_profiles(mesh, xy_deformed)
    if trace_rows_all and cfg.trace_output_path:
        trace_path = Path(str(cfg.trace_output_path))
        if not trace_path.is_absolute():
            trace_path = Path(__file__).resolve().parents[1] / trace_path
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        _write_dataframe_csv(pd.DataFrame(trace_rows_all), trace_path)
    
    if cfg.save_plots and plot_dir is not None:
        final_metric_histories = {key: _flatten_step_history(history) for key, history in step_metric_history.items()}
        _save_plot_snapshot(
            mesh, xy_deformed, x_int_bot, y_int_bot, x_int_top, y_int_top,
            U[:, -1], states.d_int, final_metric_histories, step_idx=time_grid.size - 1,
            time_val=float(time_grid[-1]), save_path=plot_dir / "final_state.png", dpi=cfg.figure_dpi,
            history_tag="All Steps",
        )

    result = SolverResult(
        config=cfg, mesh=mesh, materials=mats, ele_type=ele_type, ele_local_idx=ele_local_idx,
        U=U, Lamu=Lamu, states=states, xy_deformed=xy_deformed,
        x_int_bot=x_int_bot, y_int_bot=y_int_bot, x_int_top=x_int_top, y_int_top=y_int_top,
        step_error_history=step_error_history, step_distance_history=step_metric_history["DisTotal"],
        step_metric_history=step_metric_history, solver_wall_time=solver_wall_time, load_factors=load_factors,
        damage_history=damage_history, state_history=state_history,
        query_cloud_history=query_cloud_history if cfg.write_query_clouds else None,
        release_history=release_history,
        cohesive_reference_weight_history=cohesive_reference_weight_history,
        step_converged_history=step_converged_history,
        rebalance_history=rebalance_history,
        adaptive_cutback_history=adaptive_cutback_history,
        adaptive_total_wall_time=float(solver_wall_time),
    )

    project_root = Path(__file__).resolve().parents[1]
    if cfg.write_outputs:
        _export_results(result, pre, project_root)
    if cfg.save_plots:
        _save_analysis_plots(result, project_root)
    return result


def _insert_adaptive_cutback_factor(
    load_factors: np.ndarray,
    *,
    failed_step: int,
    cutback_factor: float,
    prescribed_displacement: float,
    minimum_displacement_increment: float,
) -> tuple[np.ndarray, float]:
    """Insert one retry factor before a rejected load factor.

    The failed state is never committed.  The new target lies on the same
    piecewise-linear loading segment and therefore changes only the numerical
    continuation resolution, not the prescribed loading path.
    """

    factors = np.asarray(load_factors, dtype=np.float64).reshape(-1)
    step = int(failed_step)
    if factors.size < 2 or step <= 0 or step >= factors.size:
        raise ValueError("failed_step must index a non-initial load factor.")
    eta = float(cutback_factor)
    if not 0.0 < eta < 1.0:
        raise ValueError("cutback_factor must lie in (0, 1).")
    minimum = float(minimum_displacement_increment)
    if not math.isfinite(minimum) or minimum <= 0.0:
        raise ValueError(
            "minimum_displacement_increment must be finite and positive."
        )

    left = float(factors[step - 1])
    right = float(factors[step])
    inserted = left + eta * (right - left)
    left_increment = abs(float(prescribed_displacement) * (inserted - left))
    right_increment = abs(float(prescribed_displacement) * (right - inserted))
    minimum_tolerance = max(1.0e-14, 1.0e-10 * minimum)
    if (
        min(left_increment, right_increment)
        < minimum - minimum_tolerance
    ):
        raise RuntimeError(
            "Adaptive load cutback reached its minimum displacement "
            f"increment: attempted subincrements {left_increment:.6g} and "
            f"{right_increment:.6g}, minimum {minimum:.6g}."
        )
    if np.any(np.isclose(factors, inserted, rtol=0.0, atol=1.0e-14)):
        raise RuntimeError(
            "Adaptive load cutback produced a duplicate load factor "
            f"{inserted:.16g}."
        )
    refined = np.insert(factors, step, inserted)
    return np.ascontiguousarray(refined, dtype=np.float64), float(inserted)


def solve_transient_medd_adaptive(config: RunConfig) -> SolverResult:
    """Compatibility entry point for the checkpointed adaptive solver."""

    return solve_transient_medd(config)


def _run_iteration_kdtree(
    cfg: RunConfig,
    mesh: MeshData,
    pre: FEPrecomp,
    mats: MaterialParams,
    projectors: ProjectorManager,
    states: StateBundle,
    U_full: np.ndarray,
    Lamu_full: np.ndarray,
    step_idx: int = 0,
    iter_idx: int = 0,
    load_factor: float = 0.0,
    committed_damage_int: np.ndarray | None = None,
    committed_delta_int: np.ndarray | None = None,
    released_interface_mask: np.ndarray | None = None,
    cohesive_reference_weight: np.ndarray | None = None,
    cohesive_bm_override: np.ndarray | None = None,
    cohesive_vol_override: np.ndarray | None = None,
) -> IterationDiagnostics:
    from .fe import compute_bulk_kinematics, compute_cohesive_kinematics, compute_membrane_kinematics

    ndof = int(pre.barK_M.get_shape()[0])
    barFu = np.zeros(ndof, dtype=np.float64)
    barFf = np.zeros(ndof, dtype=np.float64)
    
    dis_bulk_F, dis_bulk_P, dis_int, dis_memb = 0.0, 0.0, 0.0, 0.0
    num_unconv = 0
    max_err = 0.0
    trace_locals = _trace_interface_locals(cfg, pre)
    trace_rows: list[dict[str, float | int]] = []
    if trace_locals:
        trace_edofs = np.unique(pre.interface.edof[np.asarray(trace_locals, dtype=np.int64)].reshape(-1))
    else:
        trace_edofs = np.zeros(0, dtype=np.int64)
    trace_bulk_u = np.zeros(0, dtype=np.float64)
    trace_bulk_f = np.zeros(0, dtype=np.float64)
    trace_coh_u = np.zeros(0, dtype=np.float64)
    trace_coh_f = np.zeros(0, dtype=np.float64)
    trace_mem_u = np.zeros(0, dtype=np.float64)
    trace_mem_f = np.zeros(0, dtype=np.float64)
    barFu_after_bulk = None
    barFf_after_bulk = None
    barFu_after_coh = None
    barFf_after_coh = None

    # --- Bulk Strong ---
    if pre.bulk_strong.edof.shape[0]:
        F_mech = compute_bulk_kinematics(U_full[pre.bulk_strong.edof] + pre.bulk_strong.xy_elem, pre.bulk_strong)
        P_trial = states.P_s + np.einsum("ij,egj->egi", mats.Kref_s, np.einsum("egki,ei->egk", pre.bulk_strong.Bm_t, Lamu_full[pre.bulk_strong.edof]))
        query_s = np.concatenate([F_mech, P_trial], axis=2).reshape(-1, 8)
    else:
        query_s = np.zeros((0, 8))

    # --- Bulk Weak ---
    if pre.bulk_weak.edof.shape[0]:
        F_mech_w = compute_bulk_kinematics(U_full[pre.bulk_weak.edof] + pre.bulk_weak.xy_elem, pre.bulk_weak)
        P_trial_w = states.P_w + np.einsum("ij,egj->egi", mats.Kref_w, np.einsum("egki,ei->egk", pre.bulk_weak.Bm_t, Lamu_full[pre.bulk_weak.edof]))
        query_w = np.concatenate([F_mech_w, P_trial_w], axis=2).reshape(-1, 8)
    else:
        query_w = np.zeros((0, 8))

    res_s, res_w, idx_s_new, idx_w_new = projectors.predict_bulk_pair(
        query_s,
        query_w,
    )
    bulk_chart_is_continuous = (
        str(
            getattr(
                cfg,
                "bulk_kdtree_graph_projection",
                "nearest",
            )
        ).strip().lower()
        == "local_affine"
    )

    # Apply Bulk Strong
    if pre.bulk_strong.edof.shape[0]:
        F_star, P_star = res_s[:, :4].reshape(states.F_s.shape), res_s[:, 4:].reshape(states.P_s.shape)
        diff_F, diff_P = (F_mech - F_star), (P_trial - P_star)
        dis_bulk_F += float(np.sum(0.5 * np.einsum("egi,ij,egj->eg", diff_F, mats.Kref_s, diff_F) * pre.bulk_strong.vol))
        dis_bulk_P += float(np.sum(0.5 * np.einsum("egi,ij,egj->eg", diff_P, mats.Kref_s_inv, diff_P) * pre.bulk_strong.vol))
        # Convergence judge: compare KDTree nearest-neighbour idx (bit-exact when stable).
        idx_changed = idx_s_new != states.idx_s
        if bulk_chart_is_continuous:
            fallback_mask_s = np.asarray(
                getattr(
                    projectors,
                    "bulk_local_fallback_mask_strong",
                    np.zeros_like(idx_changed, dtype=bool),
                ),
                dtype=bool,
            )
            num_unconv += int(
                np.count_nonzero(idx_changed & fallback_mask_s)
            )
        else:
            num_unconv += int(np.count_nonzero(idx_changed))
        # Track residual in P only for diagnostics / max_err display.
        err_f = vector_norm_last(F_star - states.F_s) / np.maximum(vector_norm_last(F_star), 1.0)
        err_p = vector_norm_last(P_star - states.P_s) / np.maximum(vector_norm_last(P_star), 10.0)
        max_err = max(max_err, float(np.max(np.maximum(err_f, err_p), initial=0.0)))
        states.F_s, states.P_s, states.idx_s = F_star, P_star, idx_s_new
        elem_u = np.sum(np.einsum("egik,kl,egl->egi", pre.bulk_strong.Bm, mats.Kref_s, F_star - pre.bulk_strong.F_ref) * pre.bulk_strong.vol[..., None], axis=1)
        elem_f = np.sum(-np.einsum("egik,egk->egi", pre.bulk_strong.Bm, P_star) * pre.bulk_strong.vol[..., None], axis=1)
        add_element_forces(barFu, pre.bulk_strong.edof, elem_u)
        add_element_forces(barFf, pre.bulk_strong.edof, elem_f)

    # Apply Bulk Weak
    if pre.bulk_weak.edof.shape[0]:
        F_star_w, P_star_w = res_w[:, :4].reshape(states.F_w.shape), res_w[:, 4:].reshape(states.P_w.shape)
        diff_F_w, diff_P_w = (F_mech_w - F_star_w), (P_trial_w - P_star_w)
        dis_bulk_F += float(np.sum(0.5 * np.einsum("egi,ij,egj->eg", diff_F_w, mats.Kref_w, diff_F_w) * pre.bulk_weak.vol))
        dis_bulk_P += float(np.sum(0.5 * np.einsum("egi,ij,egj->eg", diff_P_w, mats.Kref_w_inv, diff_P_w) * pre.bulk_weak.vol))
        idx_changed_w = idx_w_new != states.idx_w
        if bulk_chart_is_continuous:
            fallback_mask_w = np.asarray(
                getattr(
                    projectors,
                    "bulk_local_fallback_mask_weak",
                    np.zeros_like(idx_changed_w, dtype=bool),
                ),
                dtype=bool,
            )
            num_unconv += int(
                np.count_nonzero(idx_changed_w & fallback_mask_w)
            )
        else:
            num_unconv += int(np.count_nonzero(idx_changed_w))
        err_f_w = vector_norm_last(F_star_w - states.F_w) / np.maximum(vector_norm_last(F_star_w), 1.0)
        err_p_w = vector_norm_last(P_star_w - states.P_w) / np.maximum(vector_norm_last(P_star_w), 10.0)
        max_err = max(max_err, float(np.max(np.maximum(err_f_w, err_p_w), initial=0.0)))
        states.F_w, states.P_w, states.idx_w = F_star_w, P_star_w, idx_w_new
        elem_u_w = np.sum(np.einsum("egik,kl,egl->egi", pre.bulk_weak.Bm, mats.Kref_w, F_star_w - pre.bulk_weak.F_ref) * pre.bulk_weak.vol[..., None], axis=1)
        elem_f_w = np.sum(-np.einsum("egik,egk->egi", pre.bulk_weak.Bm, P_star_w) * pre.bulk_weak.vol[..., None], axis=1)
        add_element_forces(barFu, pre.bulk_weak.edof, elem_u_w)
        add_element_forces(barFf, pre.bulk_weak.edof, elem_f_w)

    if trace_edofs.size:
        trace_bulk_u = barFu[trace_edofs].copy()
        trace_bulk_f = barFf[trace_edofs].copy()
        barFu_after_bulk = barFu.copy()
        barFf_after_bulk = barFf.copy()

    # --- Cohesive ---
    delta_old_int = None
    trac_old_int = None
    d_old_int = None
    idx_old_int = None
    delta_mech = None
    trac_trial = None
    damage_base_int = None
    history_delta_int = None
    d_star = None
    trac_star = None
    d_new = None
    idx_int_new = None
    release_mask_iter = None
    diff_d = None
    diff_t = None
    elem_u_coh = None
    elem_f_coh = None
    # ``coh_metric_weight`` changes only the cohesive phase-space metric and
    # its associated reference matrix.  The projected cohesive traction is
    # already the physical, damage-degraded traction and must therefore not be
    # multiplied by this weight a second time.
    coh_metric_weight = np.ones_like(pre.interface.vol, dtype=np.float64)
    contact_delta_count = 0
    contact_delta_max = 0.0
    contact_penalty_count = 0
    contact_penalty_energy = 0.0
    contact_penalty_max_force = 0.0
    front_release_count = 0
    cohesive_bm_iter = None
    cohesive_vol_iter = None
    if pre.interface.edof.shape[0]:
        coh_metric_weight = _current_cohesive_reference_weights(
            pre,
            cfg,
            cohesive_reference_weight,
            released_interface_mask,
            float(getattr(cfg, "coh_front_release_reference_stiffness_factor", 1.0e-6)),
        )
        coh_metric_weight = np.maximum(
            np.clip(np.asarray(coh_metric_weight, dtype=np.float64), 0.0, 1.0),
            np.finfo(np.float64).eps,
        )
        if _cohesive_kinematics_mode(cfg) == "current_corotational":
            if cohesive_bm_override is not None and cohesive_vol_override is not None:
                cohesive_bm_iter = np.asarray(cohesive_bm_override, dtype=np.float64)
                cohesive_vol_iter = np.asarray(cohesive_vol_override, dtype=np.float64)
                cohesive_bm_t = np.transpose(cohesive_bm_iter, (0, 1, 3, 2))
                delta_mech = np.einsum(
                    "egki,ei->egk",
                    cohesive_bm_t,
                    U_full[pre.interface.edof],
                )
            else:
                alpha_m = float(cfg.alpha if cfg.alpha_m is None else cfg.alpha_m)
                delta_mech, cohesive_bm_iter, cohesive_vol_iter = _current_corotational_cohesive_kinematics(
                    mesh,
                    pre,
                    U_full,
                    alpha_m,
                )
                cohesive_bm_t = np.transpose(cohesive_bm_iter, (0, 1, 3, 2))
        else:
            delta_mech = compute_cohesive_kinematics(U_full[pre.interface.edof], pre.interface)
            cohesive_bm_iter = pre.interface.Bm_coh
            cohesive_vol_iter = pre.interface.vol
            cohesive_bm_t = pre.interface.Bm_coh_t
        traction_correction = np.einsum(
            "ij,egj->egi",
            mats.Kref_int,
            np.einsum(
                "egki,ei->egk",
                cohesive_bm_t,
                Lamu_full[pre.interface.edof],
            ),
        )
        trac_trial = states.trac + coh_metric_weight[..., None] * traction_correction
        damage_base_int = states.d_int if committed_damage_int is None else committed_damage_int
        if trace_locals:
            delta_old_int = states.delta.copy()
            trac_old_int = states.trac.copy()
            d_old_int = damage_base_int.copy()
            idx_old_int = states.idx_int.copy()

        history_delta_int = states.delta if committed_delta_int is None else committed_delta_int
        projection_metric_weight = _cohesive_projection_reference_weights(
            cfg,
            coh_metric_weight,
            released_interface_mask,
        )
        d_star, trac_star, d_new, idx_int_new = projectors.predict_cohesive_batch(
            delta_mech,
            damage_base_int,
            history_delta_int,
            traction_trial=trac_trial,
            reference_metric_weight=projection_metric_weight,
        )
        d_star = d_star.reshape(states.delta.shape)
        trac_star = trac_star.reshape(states.trac.shape)
        d_new = d_new.reshape(states.d_int.shape)
        d_star, trac_star, d_new, release_mask_iter, front_release_count = _apply_cohesive_front_release(
            mesh,
            pre,
            cfg,
            delta_mech,
            d_star,
            trac_star,
            d_new,
            previous_release_mask=released_interface_mask,
        )
        if str(getattr(cfg, "current_normal_contact_mode", "off")).lower() == "delta_target":
            d_star, contact_delta_count, contact_delta_max = _apply_current_gap_delta_target(
                mesh,
                pre,
                U_full,
                d_star,
                float(cfg.alpha_m if cfg.alpha_m is not None else cfg.alpha),
                float(getattr(cfg, "current_normal_contact_gain", 1.0)),
                float(getattr(cfg, "current_normal_gap_tol", 1.0e-8)),
            )

        diff_d = delta_mech - d_star
        diff_t = trac_trial - trac_star
        if release_mask_iter is not None and np.any(release_mask_iter):
            residual_factor = float(getattr(cfg, "coh_front_release_reference_stiffness_factor", 1.0e-6))
            coh_metric_weight = np.where(
                np.asarray(release_mask_iter, dtype=bool),
                residual_factor,
                1.0,
            )
        coh_metric_weight = np.maximum(
            np.clip(np.asarray(coh_metric_weight, dtype=np.float64), 0.0, 1.0),
            np.finfo(np.float64).eps,
        )

        dis_delta = 0.5 * np.einsum(
            "egi,ij,egj->eg",
            diff_d,
            mats.Kref_int,
            diff_d,
        )
        dis_traction = 0.5 * np.einsum(
            "egi,ij,egj->eg",
            diff_t,
            mats.Kref_int_inv,
            diff_t,
        )
        dis_int += float(
            np.sum(
                (
                    dis_delta * coh_metric_weight
                    + dis_traction / coh_metric_weight
                )
                * cohesive_vol_iter
            )
        )

        idx_changed_int = idx_int_new != states.idx_int
        if release_mask_iter is not None and np.any(release_mask_iter):
            idx_changed_int = idx_changed_int & (~np.asarray(release_mask_iter, dtype=bool).reshape(-1))
        # A nearest-row projector is discrete and must stabilize its material
        # index.  In local-affine mode the returned indices identify only the
        # moving interpolation stencil; adjacent chart sets may change while
        # the reconstructed material state converges continuously.  Counting
        # those stencil changes as physical non-convergence creates a false
        # two-cycle, so this branch is governed by the state-increment error
        # while the remaining discrete bulk/membrane indices are still checked.
        cohesive_chart_is_continuous = str(
            getattr(
                cfg,
                "coh_kdtree_graph_projection",
                "nearest",
            )
        ).strip().lower() in {"local_affine", "local_regression"}
        if (
            bool(getattr(cfg, "coh_damage_use_projected_delta", True))
            and not cohesive_chart_is_continuous
        ):
            num_unconv += int(np.count_nonzero(idx_changed_int))
        err_delta = vector_norm_last(d_star - states.delta) / np.maximum(vector_norm_last(d_star), 1.0)
        err_trac = vector_norm_last(trac_star - states.trac) / np.maximum(vector_norm_last(trac_star), 1.0)
        max_err = max(max_err, float(np.max(np.maximum(err_delta, err_trac), initial=0.0)))

        states.delta, states.trac, states.d_int, states.idx_int = d_star, trac_star, d_new, idx_int_new
        if _cohesive_uses_series_failure_plane(cfg):
            _, _, fp_drive, _, _, _ = _cohesive_series_response_batch(
                d_star.reshape(-1, 2),
                np.asarray(damage_base_int, dtype=np.float64).reshape(-1),
                cfg,
                projectors.coh_damage_grid,
            )
            fp_drive = fp_drive.reshape(states.d_int.shape)
            states.kappa_int = np.maximum(states.kappa_int, fp_drive)
            states.damage_driver_int = fp_drive

        elem_u_coh = np.sum(
            np.einsum(
                "egik,kl,egl->egi",
                cohesive_bm_iter,
                mats.Kref_int,
                d_star,
            )
            * cohesive_vol_iter[..., None]
            * coh_metric_weight[..., None],
            axis=1,
        )
        elem_f_coh = np.sum(
            -np.einsum("egik,egk->egi", cohesive_bm_iter, trac_star)
            * cohesive_vol_iter[..., None],
            axis=1,
        )
        add_element_forces(barFu, pre.interface.edof, elem_u_coh)
        add_element_forces(barFf, pre.interface.edof, elem_f_coh)

    if trace_edofs.size:
        trace_coh_u = barFu[trace_edofs] - trace_bulk_u
        trace_coh_f = barFf[trace_edofs] - trace_bulk_f
        barFu_after_coh = barFu.copy()
        barFf_after_coh = barFf.copy()

    # --- Membrane ---
    F_mech_m = None
    P_trial_m = None
    F_star_m = None
    P_star_m = None
    query_m = None
    res_m_states = None
    idx_old_m = None
    idx_m_new = None
    elem_u_mem = None
    elem_f_mem = None
    if cfg.membrane_enabled and pre.interface.edof.shape[0]:
        if bool(getattr(cfg, "general_interface_damage_degrades_membrane", False)):
            # The membrane database stores an undamaged effective response, so
            # the damage/reference weight is applied exactly once to its
            # metric and physical force contributions.
            membrane_weight = np.clip(
                np.asarray(coh_metric_weight, dtype=np.float64),
                0.0,
                1.0,
            )
        else:
            membrane_weight = np.ones_like(pre.interface.vol, dtype=np.float64)
        _, F_mech_m = compute_membrane_kinematics(U_full[pre.interface.edof] + pre.interface.xy_elem, pre.interface)
        F_mech_m[..., [1, 3]] = 0.0
        P_trial_m = states.P_m + np.einsum("ij,egj->egi", mats.K_mem, np.einsum("egab,egb->ega", pre.interface.mat_gtol, np.einsum("egki,ei->egk", pre.interface.Bm_m_t, Lamu_full[pre.interface.edof])))
        P_trial_m[..., [1, 3]] = 0.0

        query_m = np.concatenate([F_mech_m[..., [0, 2]], P_trial_m[..., [0, 2]]], axis=2).reshape(-1, 4)
        if trace_locals:
            idx_old_m = states.idx_m.copy()
        res_m_states, idx_m_new = projectors.predict_membrane(query_m)
        res_m = res_m_states.reshape(states.F_m.shape[0], cfg.ngp_int, 4)

        F_star_m, P_star_m = np.zeros_like(F_mech_m), np.zeros_like(F_mech_m)
        F_star_m[..., [0, 2]], P_star_m[..., [0, 2]] = res_m[..., :2], res_m[..., 2:]

        diff_F_m, diff_P_m = (F_mech_m - F_star_m), (P_trial_m - P_star_m)
        dis_memb += float(
            np.sum(
                (
                    0.5 * np.einsum("egi,ij,egj->eg", diff_F_m, mats.K_mem, diff_F_m)
                    + 0.5 * np.einsum("egi,ij,egj->eg", diff_P_m, mats.K_mem_inv, diff_P_m)
                )
                * pre.interface.vol
                * membrane_weight
            )
        )

        idx_changed_m = idx_m_new != states.idx_m
        idx_changed_m = idx_changed_m & (membrane_weight.reshape(-1) > 1.0e-8)
        num_unconv += int(np.count_nonzero(idx_changed_m))
        err_m = vector_norm_last(P_star_m - states.P_m) / np.maximum(vector_norm_last(P_star_m), 1.0)
        max_err = max(
            max_err,
            float(np.max(err_m * membrane_weight, initial=0.0)),
        )

        states.F_m, states.P_m, states.idx_m = F_star_m, P_star_m, idx_m_new
        rot_t = np.transpose(pre.interface.mat_gtol, (0, 1, 3, 2))
        sig_stiff_global = np.einsum("egab,egb->ega", rot_t, np.einsum("ij,egj->egi", mats.K_mem, F_star_m))
        sig_ref_global = np.einsum("egab,egb->ega", rot_t, np.einsum("ij,egj->egi", mats.K_mem, pre.interface.F_ref_local))
        p_global = np.einsum("egab,egb->ega", rot_t, P_star_m + mats.P_res_memb[None, None, :])
        elem_u_mem = np.sum(
            (
                np.einsum("egik,egk->egi", pre.interface.Bm_m, sig_stiff_global)
                - np.einsum("egik,egk->egi", pre.interface.Bm_m, sig_ref_global)
            )
            * pre.interface.vol[..., None]
            * membrane_weight[..., None],
            axis=1,
        )
        elem_f_mem = np.sum(
            -np.einsum("egik,egk->egi", pre.interface.Bm_m, p_global)
            * pre.interface.vol[..., None]
            * membrane_weight[..., None],
            axis=1,
        )
        add_element_forces(barFu, pre.interface.edof, elem_u_mem)
        add_element_forces(barFf, pre.interface.edof, elem_f_mem)

    if trace_edofs.size:
        trace_mem_u = barFu[trace_edofs] - trace_bulk_u - trace_coh_u
        trace_mem_f = barFf[trace_edofs] - trace_bulk_f - trace_coh_f

    mode = str(getattr(cfg, "current_normal_contact_mode", "off")).lower()
    penalty_k = float(getattr(cfg, "current_normal_penalty_k", 0.0))
    if penalty_k <= 0.0 and mode == "nodal_penalty":
        penalty_k = (
            float(getattr(cfg, "current_normal_contact_gain", 1.0))
            * float(getattr(cfg, "cohesive_kp_override", 0.0))
        )
    if mode == "nodal_penalty" and penalty_k > 0.0:
        contact_penalty_count, contact_penalty_energy, contact_penalty_max_force = _add_current_normal_nodal_penalty(
            mesh,
            pre,
            U_full,
            barFu,
            float(cfg.alpha_m if cfg.alpha_m is not None else cfg.alpha),
            penalty_k,
            float(getattr(cfg, "current_normal_gap_tol", 1.0e-8)),
            float(getattr(cfg, "current_normal_contact_endpoint_weight", 0.5)),
        )
        dis_int += float(contact_penalty_energy)

    if trace_locals and delta_mech is not None and d_star is not None and trac_star is not None:
        gp, _ = np.polynomial.legendre.leggauss(cfg.ngp_int)
        alpha_m = float(cfg.alpha_m if cfg.alpha_m is not None else cfg.alpha)
        for local in trace_locals:
            edofs = pre.interface.edof[int(local)]
            if barFu_after_bulk is not None:
                bulk_u_vec = barFu_after_bulk[edofs]
                bulk_f_vec = barFf_after_bulk[edofs]
            else:
                bulk_u_vec = np.zeros(edofs.size, dtype=np.float64)
                bulk_f_vec = np.zeros(edofs.size, dtype=np.float64)
            if barFu_after_coh is not None and barFu_after_bulk is not None:
                coh_u_vec = barFu_after_coh[edofs] - barFu_after_bulk[edofs]
                coh_f_vec = barFf_after_coh[edofs] - barFf_after_bulk[edofs]
            else:
                coh_u_vec = np.zeros(edofs.size, dtype=np.float64)
                coh_f_vec = np.zeros(edofs.size, dtype=np.float64)
            if barFu_after_coh is not None:
                mem_u_vec = barFu[edofs] - barFu_after_coh[edofs]
                mem_f_vec = barFf[edofs] - barFf_after_coh[edofs]
            else:
                mem_u_vec = np.zeros(edofs.size, dtype=np.float64)
                mem_f_vec = np.zeros(edofs.size, dtype=np.float64)

            for gp_id, z in enumerate(gp.tolist()):
                flat = int(local) * int(cfg.ngp_int) + int(gp_id)
                row = _interface_gp_geometry(mesh, pre, U_full, alpha_m, int(local), float(z))
                row.update(
                    {
                        "Step": int(step_idx),
                        "Iter": int(iter_idx),
                        "LoadFactor": float(load_factor),
                        "LocalElement": int(local),
                        "GPID": int(gp_id + 1),
                        "DeltaMech_t": float(delta_mech[local, gp_id, 0]),
                        "DeltaMech_n": float(delta_mech[local, gp_id, 1]),
                        "DeltaStar_t": float(d_star[local, gp_id, 0]),
                        "DeltaStar_n": float(d_star[local, gp_id, 1]),
                        "DeltaDiff_t": float(diff_d[local, gp_id, 0]) if diff_d is not None else float("nan"),
                        "DeltaDiff_n": float(diff_d[local, gp_id, 1]) if diff_d is not None else float("nan"),
                        "TracTrial_t": float(trac_trial[local, gp_id, 0]) if trac_trial is not None else float("nan"),
                        "TracTrial_n": float(trac_trial[local, gp_id, 1]) if trac_trial is not None else float("nan"),
                        "TracStar_t": float(trac_star[local, gp_id, 0]),
                        "TracStar_n": float(trac_star[local, gp_id, 1]),
                        "TracDiff_t": float(diff_t[local, gp_id, 0]) if diff_t is not None else float("nan"),
                        "TracDiff_n": float(diff_t[local, gp_id, 1]) if diff_t is not None else float("nan"),
                        "DeltaOld_t": float(delta_old_int[local, gp_id, 0]) if delta_old_int is not None else float("nan"),
                        "DeltaOld_n": float(delta_old_int[local, gp_id, 1]) if delta_old_int is not None else float("nan"),
                        "TracOld_t": float(trac_old_int[local, gp_id, 0]) if trac_old_int is not None else float("nan"),
                        "TracOld_n": float(trac_old_int[local, gp_id, 1]) if trac_old_int is not None else float("nan"),
                        "DamageOld": float(d_old_int[local, gp_id]) if d_old_int is not None else float("nan"),
                        "DamageNew": float(d_new[local, gp_id]) if d_new is not None else float("nan"),
                        "IdxIntOld": int(idx_old_int[flat]) if idx_old_int is not None else -1,
                        "IdxIntNew": int(idx_int_new[flat]) if idx_int_new is not None else -1,
                        "IdxIntChanged": int(idx_int_new[flat] != idx_old_int[flat]) if idx_int_new is not None and idx_old_int is not None else -1,
                        "ContactDeltaCount": int(contact_delta_count),
                        "ContactDeltaMax": float(contact_delta_max),
                        "ContactPenaltyCount": int(contact_penalty_count),
                        "ContactPenaltyEnergy": float(contact_penalty_energy),
                        "ContactPenaltyMaxForce": float(contact_penalty_max_force),
                        "FrontReleaseCount": int(front_release_count),
                        "ForceBulkU_norm": float(np.linalg.norm(bulk_u_vec)),
                        "ForceBulkF_norm": float(np.linalg.norm(bulk_f_vec)),
                        "ForceCohU_norm": float(np.linalg.norm(coh_u_vec)),
                        "ForceCohF_norm": float(np.linalg.norm(coh_f_vec)),
                        "ForceMemU_norm": float(np.linalg.norm(mem_u_vec)),
                        "ForceMemF_norm": float(np.linalg.norm(mem_f_vec)),
                        "ForceTotalU_norm": float(np.linalg.norm(barFu[edofs])),
                        "ForceTotalF_norm": float(np.linalg.norm(barFf[edofs])),
                    }
                )
                if F_mech_m is not None and F_star_m is not None and P_trial_m is not None and P_star_m is not None:
                    row.update(
                        {
                            "MemFMech_11": float(F_mech_m[local, gp_id, 0]),
                            "MemFMech_21": float(F_mech_m[local, gp_id, 2]),
                            "MemFStar_11": float(F_star_m[local, gp_id, 0]),
                            "MemFStar_21": float(F_star_m[local, gp_id, 2]),
                            "MemPTrial_11": float(P_trial_m[local, gp_id, 0]),
                            "MemPTrial_21": float(P_trial_m[local, gp_id, 2]),
                            "MemPStar_11": float(P_star_m[local, gp_id, 0]),
                            "MemPStar_21": float(P_star_m[local, gp_id, 2]),
                            "IdxMemOld": int(idx_old_m[flat]) if idx_old_m is not None else -1,
                            "IdxMemNew": int(idx_m_new[flat]) if idx_m_new is not None else -1,
                            "IdxMemChanged": int(idx_m_new[flat] != idx_old_m[flat]) if idx_m_new is not None and idx_old_m is not None else -1,
                        }
                    )
                trace_rows.append(row)

    if mode in {"reference_penalty", "legacy_penalty"} and penalty_k > 0.0:
        gap_count, gap_energy = _add_current_normal_penalty(
            mesh,
            pre,
            U_full,
            barFu,
            float(cfg.alpha_m if cfg.alpha_m is not None else cfg.alpha),
            penalty_k,
            float(getattr(cfg, "current_normal_gap_tol", 1.0e-8)),
        )
        if gap_count:
            num_unconv += int(gap_count)
            dis_int += float(gap_energy)

    query_cloud = None
    if cfg.write_query_clouds:
        query_cloud = QueryCloudBundle(
            step_idx=int(step_idx),
            iter_idx=int(iter_idx),
            load_factor=float(load_factor),
            bulk_strong_query=query_s.copy(),
            bulk_weak_query=query_w.copy(),
            bulk_strong_projected=res_s.copy(),
            bulk_weak_projected=res_w.copy(),
            bulk_strong_idx=idx_s_new.copy(),
            bulk_weak_idx=idx_w_new.copy(),
            cohesive_delta_trial=delta_mech.copy() if delta_mech is not None else None,
            cohesive_trac_trial=trac_trial.copy() if trac_trial is not None else None,
            cohesive_damage_old=damage_base_int.copy() if damage_base_int is not None else None,
            cohesive_history_delta=history_delta_int.copy() if history_delta_int is not None else None,
            cohesive_delta_star=d_star.copy() if d_star is not None else None,
            cohesive_trac_star=trac_star.copy() if trac_star is not None else None,
            cohesive_damage_new=d_new.copy() if d_new is not None else None,
            cohesive_idx=idx_int_new.copy() if idx_int_new is not None else None,
            membrane_query=query_m.copy() if query_m is not None else None,
            membrane_projected=res_m_states.copy() if res_m_states is not None else None,
            membrane_idx=idx_m_new.copy() if idx_m_new is not None else None,
        )

    return IterationDiagnostics(
        barFu_full=barFu, barFf_full=barFf, dis_total=dis_bulk_F + dis_bulk_P + dis_int + dis_memb,
        dis_bulk_F=dis_bulk_F, dis_bulk_P=dis_bulk_P, dis_interface=dis_int, dis_membrane=dis_memb,
        num_unconv=num_unconv, max_local_error=max_err, n_bulk=query_s.shape[0] + query_w.shape[0],
        n_int=pre.interface.edof.shape[0] * cfg.ngp_int, n_memb=pre.interface.edof.shape[0] * cfg.ngp_int if cfg.membrane_enabled else 0,
        trace_rows=trace_rows or None,
        query_cloud=query_cloud,
        released_interface_mask=release_mask_iter.copy() if release_mask_iter is not None else None,
        cohesive_damage_new=d_new.copy() if d_new is not None else None,
        cohesive_bm=cohesive_bm_iter.copy() if cohesive_bm_iter is not None else None,
        cohesive_vol=cohesive_vol_iter.copy() if cohesive_vol_iter is not None else None,
    )


# =============================================================================
# Helper Functions (Plotting & Exports)
# =============================================================================

def _sanitize_result_case_name(name: str) -> str:
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in str(name).strip())
    return safe.strip("._") or "case"


def _result_tag(cfg: RunConfig) -> str:
    tag = f"alpha_{cfg.alpha:.2f}"
    calib = getattr(cfg, "calibration_tag", "") or ""
    if calib:
        tag = f"{calib}_{tag}"
    return tag


def _mode_result_dir(root: Path, subdir: str, cfg: RunConfig) -> Path:
    case_name = _sanitize_result_case_name(cfg.output_prefix or cfg.filename)
    p = root / "result_compare" / subdir / case_name / cfg.bulk_update_mode
    p.mkdir(parents=True, exist_ok=True)
    return p

def _stack_query_cloud_field(history: list[QueryCloudBundle], name: str) -> np.ndarray | None:
    vals = [getattr(item, name) for item in history]
    if not vals or any(val is None for val in vals):
        return None
    try:
        return np.stack([np.asarray(val) for val in vals], axis=0)
    except ValueError:
        obj = np.empty(len(vals), dtype=object)
        for i, val in enumerate(vals):
            obj[i] = np.asarray(val)
        return obj

def _export_query_clouds(result: SolverResult, pre: FEPrecomp, output_root: Path) -> None:
    history = result.query_cloud_history or []
    if not history:
        return

    query_dir = _mode_result_dir(output_root, "query_clouds", result.config)
    query_dir.mkdir(parents=True, exist_ok=True)
    step = np.asarray([item.step_idx for item in history], dtype=np.int32)
    iteration = np.asarray([item.iter_idx for item in history], dtype=np.int32)
    load_factor = np.asarray([item.load_factor for item in history], dtype=np.float64)

    payload: dict[str, np.ndarray] = {
        "step": step,
        "iteration": iteration,
        "load_factor": load_factor,
    }
    for name in (
        "bulk_strong_query",
        "bulk_weak_query",
        "bulk_strong_projected",
        "bulk_weak_projected",
        "bulk_strong_idx",
        "bulk_weak_idx",
        "cohesive_delta_trial",
        "cohesive_trac_trial",
        "cohesive_damage_old",
        "cohesive_history_delta",
        "cohesive_delta_star",
        "cohesive_trac_star",
        "cohesive_damage_new",
        "cohesive_idx",
        "membrane_query",
        "membrane_projected",
        "membrane_idx",
    ):
        arr = _stack_query_cloud_field(history, name)
        if arr is not None:
            payload[name] = arr
    np.savez_compressed(query_dir / "query_clouds.npz", **payload)

    rows: list[pd.DataFrame] = []
    n_int = int(pre.interface.elem_ids.size)
    ngp = int(result.config.ngp_int)
    if n_int > 0 and ngp > 0:
        local_element = np.repeat(np.arange(n_int, dtype=np.int32), ngp)
        elem_id = np.repeat(pre.interface.elem_ids.astype(np.int64), ngp)
        gp_id = np.tile(np.arange(1, ngp + 1, dtype=np.int32), n_int)
        n_flat = n_int * ngp
        for item in history:
            if item.cohesive_delta_trial is None:
                continue
            delta_trial = np.asarray(item.cohesive_delta_trial, dtype=np.float64).reshape(n_flat, 2)
            delta_star = (
                np.asarray(item.cohesive_delta_star, dtype=np.float64).reshape(n_flat, 2)
                if item.cohesive_delta_star is not None
                else np.full((n_flat, 2), np.nan, dtype=np.float64)
            )
            trac_trial = (
                np.asarray(item.cohesive_trac_trial, dtype=np.float64).reshape(n_flat, 2)
                if item.cohesive_trac_trial is not None
                else np.full((n_flat, 2), np.nan, dtype=np.float64)
            )
            trac_star = (
                np.asarray(item.cohesive_trac_star, dtype=np.float64).reshape(n_flat, 2)
                if item.cohesive_trac_star is not None
                else np.full((n_flat, 2), np.nan, dtype=np.float64)
            )
            hist_delta = (
                np.asarray(item.cohesive_history_delta, dtype=np.float64).reshape(n_flat, 2)
                if item.cohesive_history_delta is not None
                else np.full((n_flat, 2), np.nan, dtype=np.float64)
            )
            damage_old = (
                np.asarray(item.cohesive_damage_old, dtype=np.float64).reshape(n_flat)
                if item.cohesive_damage_old is not None
                else np.full(n_flat, np.nan, dtype=np.float64)
            )
            damage_new = (
                np.asarray(item.cohesive_damage_new, dtype=np.float64).reshape(n_flat)
                if item.cohesive_damage_new is not None
                else np.full(n_flat, np.nan, dtype=np.float64)
            )
            idx = (
                np.asarray(item.cohesive_idx, dtype=np.int64).reshape(n_flat)
                if item.cohesive_idx is not None
                else np.full(n_flat, -1, dtype=np.int64)
            )
            rows.append(
                pd.DataFrame(
                    {
                        "Step": int(item.step_idx),
                        "Iter": int(item.iter_idx),
                        "LoadFactor": float(item.load_factor),
                        "LocalElement": local_element,
                        "ElementID": elem_id,
                        "GPID": gp_id,
                        "DeltaTrial_t": delta_trial[:, 0],
                        "DeltaTrial_n": delta_trial[:, 1],
                        "DeltaHistory_t": hist_delta[:, 0],
                        "DeltaHistory_n": hist_delta[:, 1],
                        "DeltaStar_t": delta_star[:, 0],
                        "DeltaStar_n": delta_star[:, 1],
                        "TracTrial_t": trac_trial[:, 0],
                        "TracTrial_n": trac_trial[:, 1],
                        "TracStar_t": trac_star[:, 0],
                        "TracStar_n": trac_star[:, 1],
                        "DamageOld": damage_old,
                        "DamageNew": damage_new,
                        "IdxIntNew": idx,
                    }
                )
            )
    if rows:
        _write_dataframe_csv(
            pd.concat(rows, ignore_index=True),
            query_dir / "cohesive_query_cloud.csv",
        )


def _result_step_current_cohesive_basis(
    result: SolverResult,
    pre: FEPrecomp,
    step_idx: int,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, CouplingInfo | None]:
    if _cohesive_kinematics_mode(result.config) != "current_corotational":
        return None, None, None, None
    if step_idx >= result.U.shape[1] or pre.interface.edof.shape[0] == 0:
        return None, None, None, None

    alpha_m = float(result.config.alpha if result.config.alpha_m is None else result.config.alpha_m)
    _, cohesive_bm, cohesive_vol = _current_corotational_cohesive_kinematics(
        result.mesh,
        pre,
        result.U[:, step_idx],
        alpha_m,
    )
    hist_weight = None
    if result.cohesive_reference_weight_history and step_idx - 1 < len(result.cohesive_reference_weight_history):
        hist_weight = result.cohesive_reference_weight_history[step_idx - 1]
    weights = _current_cohesive_reference_weights(
        pre,
        result.config,
        hist_weight,
        None,
        float(getattr(result.config, "coh_front_release_reference_stiffness_factor", 1.0e-6)),
    )
    barK = _barK_with_current_cohesive_reference(
        pre,
        result.materials,
        cohesive_bm,
        cohesive_vol,
        weights,
        degrade_membrane=bool(
            getattr(result.config, "general_interface_damage_degrades_membrane", False)
        ),
    )
    coupling, _ = prepare_coupling(result.mesh, result.config, barK)
    return cohesive_bm, cohesive_vol, weights, coupling


def _export_reaction_curve(result: SolverResult, pre: FEPrecomp, stress_dir: Path, tag: str) -> None:
    history = result.state_history or []
    if not history:
        return

    stress_dir.mkdir(parents=True, exist_ok=True)
    coupling, _ = prepare_coupling(result.mesh, result.config, pre.barK_M)
    axis, load_dofs_full, support_dofs_full = _reaction_probe_dofs(result.mesh, result.config)
    h = getattr(result.config, "tast_adhesive_thickness", None)
    width = getattr(result.config, "tast_width", None)
    thickness = float(getattr(result.config, "tast_out_of_plane_thickness", 1.0))
    force_divisor = float(getattr(result.config, "tast_force_divisor", 2.0))
    area_denom = None
    if h is not None and width is not None:
        h_val = float(h)
        width_val = float(width)
        if h_val > 0.0 and width_val > 0.0 and thickness > 0.0 and force_divisor > 0.0:
            area_denom = force_divisor * width_val * thickness

    rows: list[dict[str, float | int]] = [
        {
            "Step": 0,
            "LoadFactor": float(result.load_factors[0]) if result.load_factors.size else 0.0,
            "U_load": 0.0,
            "ReactionResidual": 0.0,
            f"ReactionProxy_{axis}": 0.0,
            f"Reaction_{axis}": 0.0,
            f"AbsReaction_{axis}": 0.0,
            f"ReactionLoad_{axis}": 0.0,
            f"PeelForce_{axis}": 0.0,
            f"ReactionLoadGeneralized_{axis}": 0.0,
            f"ReactionSupport_{axis}": 0.0,
            f"ReactionTotal_{axis}": 0.0,
            f"EquilibriumResidual_{axis}": 0.0,
            f"ReactionLoadProjected_{axis}": 0.0,
            f"ReactionSupportProjected_{axis}": 0.0,
            f"ReactionTotalProjected_{axis}": 0.0,
            f"ReactionLoadDualCorrection_{axis}": 0.0,
            "AbsReactionAllPrescribed": 0.0,
            "PhysicalInternalForce": 0.0,
            f"PhysicalReaction_{axis}": 0.0,
            "tau_bar": 0.0 if area_denom is not None else float("nan"),
            "gamma_bar": 0.0 if h is not None and float(h) > 0.0 else float("nan"),
        }
    ]

    for step_idx, state in enumerate(history, start=1):
        if step_idx >= result.U.shape[1] or step_idx >= result.load_factors.size:
            break
        coh_weight = None
        if result.cohesive_reference_weight_history and step_idx - 1 < len(result.cohesive_reference_weight_history):
            coh_weight = result.cohesive_reference_weight_history[step_idx - 1]
        step_coupling = coupling
        coh_bm = None
        coh_vol = None
        current_bm, current_vol, current_weight, current_coupling = _result_step_current_cohesive_basis(result, pre, step_idx)
        if current_bm is not None and current_vol is not None:
            coh_bm = current_bm
            coh_vol = current_vol
            coh_weight = current_weight
        if current_coupling is not None:
            step_coupling = current_coupling
        components = _assemble_force_components(
            state,
            pre,
            result.materials,
            cohesive_reference_weight=coh_weight,
            cohesive_bm=coh_bm,
            cohesive_vol=coh_vol,
            lambda_full=result.Lamu[:, step_idx],
            use_admissible_forces=True,
            degrade_membrane=bool(
                getattr(result.config, "general_interface_damage_degrades_membrane", False)
            ),
        )
        projected_components = _assemble_force_components(
            state,
            pre,
            result.materials,
            cohesive_reference_weight=coh_weight,
            cohesive_bm=coh_bm,
            cohesive_vol=coh_vol,
            use_admissible_forces=False,
            degrade_membrane=bool(
                getattr(result.config, "general_interface_damage_degrades_membrane", False)
            ),
        )
        bar_fu = np.zeros(coupling.ndof_full, dtype=np.float64)
        bar_ff = np.zeros(coupling.ndof_full, dtype=np.float64)
        for comp_u, comp_f in components.values():
            bar_fu += comp_u
            bar_ff += comp_f
        bar_fu_red = _reduce_with_coupling(step_coupling, bar_fu)
        bar_ff_red = _reduce_with_coupling(step_coupling, bar_ff)
        u_red = np.zeros(step_coupling.ndof_eff, dtype=np.float64)
        u_red[step_coupling.rep_eff] = result.U[:, step_idx]
        residual = np.asarray(step_coupling.barK_eff @ u_red, dtype=np.float64).reshape(-1) - bar_fu_red
        raw = float(np.sum(residual[step_coupling.prescribed_right_dofs_eff]))
        physical_force = float(np.sum(bar_ff_red[step_coupling.prescribed_right_dofs_eff]))
        reaction_proxy = -raw
        generalized_load_reaction = -physical_force
        reaction_full = -np.asarray(bar_ff, dtype=np.float64).reshape(-1)
        reaction_red = -np.asarray(bar_ff_red, dtype=np.float64).reshape(-1)
        reaction_load = float(np.sum(reaction_full[load_dofs_full])) if load_dofs_full.size else generalized_load_reaction
        reaction_support = float(np.sum(reaction_full[support_dofs_full])) if support_dofs_full.size else 0.0
        reaction_total = reaction_load + reaction_support
        projected_bar_ff = np.zeros(coupling.ndof_full, dtype=np.float64)
        for _, projected_comp_f in projected_components.values():
            projected_bar_ff += projected_comp_f
        projected_reaction_full = -np.asarray(projected_bar_ff, dtype=np.float64).reshape(-1)
        projected_reaction_load = (
            float(np.sum(projected_reaction_full[load_dofs_full]))
            if load_dofs_full.size
            else 0.0
        )
        projected_reaction_support = (
            float(np.sum(projected_reaction_full[support_dofs_full]))
            if support_dofs_full.size
            else 0.0
        )
        projected_reaction_total = projected_reaction_load + projected_reaction_support
        abs_all_prescribed = float(np.sum(np.abs(reaction_red[step_coupling.pmu]))) if step_coupling.pmu.size else 0.0
        reaction = reaction_load
        u_load = float(np.mean(u_red[step_coupling.prescribed_right_dofs_eff]))
        tau_bar = reaction / area_denom if area_denom is not None else float("nan")
        gamma_bar = u_load / float(h) if h is not None and float(h) > 0.0 else float("nan")
        rows.append(
            {
                "Step": int(step_idx),
                "LoadFactor": float(result.load_factors[step_idx]),
                "U_load": u_load,
                "ReactionResidual": raw,
                f"ReactionProxy_{axis}": reaction_proxy,
                f"Reaction_{axis}": reaction,
                f"AbsReaction_{axis}": abs(reaction),
                f"ReactionLoad_{axis}": reaction_load,
                f"PeelForce_{axis}": abs(reaction_load),
                f"ReactionLoadGeneralized_{axis}": generalized_load_reaction,
                f"ReactionSupport_{axis}": reaction_support,
                f"ReactionTotal_{axis}": reaction_total,
                f"EquilibriumResidual_{axis}": reaction_total,
                f"ReactionLoadProjected_{axis}": projected_reaction_load,
                f"ReactionSupportProjected_{axis}": projected_reaction_support,
                f"ReactionTotalProjected_{axis}": projected_reaction_total,
                f"ReactionLoadDualCorrection_{axis}": reaction_load - projected_reaction_load,
                "AbsReactionAllPrescribed": abs_all_prescribed,
                "PhysicalInternalForce": physical_force,
                f"PhysicalReaction_{axis}": generalized_load_reaction,
                "tau_bar": tau_bar,
                "gamma_bar": gamma_bar,
            }
        )

    _write_dataframe_csv(
        pd.DataFrame(rows),
        stress_dir / f"python_reaction_curve_{tag}.csv",
    )


def _assemble_force_components(
    states: StateBundle,
    pre: FEPrecomp,
    mats: MaterialParams,
    cohesive_reference_weight: np.ndarray | None = None,
    cohesive_bm: np.ndarray | None = None,
    cohesive_vol: np.ndarray | None = None,
    lambda_full: np.ndarray | None = None,
    use_admissible_forces: bool = False,
    degrade_membrane: bool = False,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    ndof = int(pre.barK_M.get_shape()[0])
    components: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def empty_pair() -> tuple[np.ndarray, np.ndarray]:
        return np.zeros(ndof, dtype=np.float64), np.zeros(ndof, dtype=np.float64)

    if states.F_s.shape[0]:
        bar_u, bar_f = empty_pair()
        p_force = states.P_s
        if use_admissible_forces and lambda_full is not None:
            p_force = states.P_s + np.einsum(
                "ij,egj->egi",
                mats.Kref_s,
                np.einsum("egki,ei->egk", pre.bulk_strong.Bm_t, lambda_full[pre.bulk_strong.edof]),
            )
        elem_u = np.sum(
            np.einsum("egik,kl,egl->egi", pre.bulk_strong.Bm, mats.Kref_s, states.F_s - pre.bulk_strong.F_ref)
            * pre.bulk_strong.vol[..., None],
            axis=1,
        )
        elem_f = np.sum(-np.einsum("egik,egk->egi", pre.bulk_strong.Bm, p_force) * pre.bulk_strong.vol[..., None], axis=1)
        add_element_forces(bar_u, pre.bulk_strong.edof, elem_u)
        add_element_forces(bar_f, pre.bulk_strong.edof, elem_f)
        components["bulk_strong"] = (bar_u, bar_f)

    if states.F_w.shape[0]:
        bar_u, bar_f = empty_pair()
        p_force_w = states.P_w
        if use_admissible_forces and lambda_full is not None:
            p_force_w = states.P_w + np.einsum(
                "ij,egj->egi",
                mats.Kref_w,
                np.einsum("egki,ei->egk", pre.bulk_weak.Bm_t, lambda_full[pre.bulk_weak.edof]),
            )
        elem_u = np.sum(
            np.einsum("egik,kl,egl->egi", pre.bulk_weak.Bm, mats.Kref_w, states.F_w - pre.bulk_weak.F_ref)
            * pre.bulk_weak.vol[..., None],
            axis=1,
        )
        elem_f = np.sum(-np.einsum("egik,egk->egi", pre.bulk_weak.Bm, p_force_w) * pre.bulk_weak.vol[..., None], axis=1)
        add_element_forces(bar_u, pre.bulk_weak.edof, elem_u)
        add_element_forces(bar_f, pre.bulk_weak.edof, elem_f)
        components["bulk_weak"] = (bar_u, bar_f)

    if states.delta.shape[0]:
        bar_u, bar_f = empty_pair()
        if cohesive_reference_weight is not None and np.asarray(cohesive_reference_weight).shape == states.d_int.shape:
            coh_metric_weight = np.clip(
                np.asarray(cohesive_reference_weight, dtype=np.float64),
                0.0,
                1.0,
            )
        else:
            coh_metric_weight = np.ones_like(states.d_int, dtype=np.float64)
        if cohesive_bm is not None and np.asarray(cohesive_bm).shape == pre.interface.Bm_coh.shape:
            b_coh = np.asarray(cohesive_bm, dtype=np.float64)
        else:
            b_coh = pre.interface.Bm_coh
        if cohesive_vol is not None and np.asarray(cohesive_vol).shape == pre.interface.vol.shape:
            vol_coh = np.asarray(cohesive_vol, dtype=np.float64)
        else:
            vol_coh = pre.interface.vol
        traction_force = states.trac
        if use_admissible_forces and lambda_full is not None:
            traction_correction = np.einsum(
                "ij,egj->egi",
                mats.Kref_int,
                np.einsum(
                    "egki,ei->egk",
                    np.transpose(b_coh, (0, 1, 3, 2)),
                    lambda_full[pre.interface.edof],
                ),
            )
            traction_force = (
                states.trac
                + coh_metric_weight[..., None] * traction_correction
            )
        elem_u = np.sum(
            np.einsum("egik,kl,egl->egi", b_coh, mats.Kref_int, states.delta)
            * vol_coh[..., None]
            * coh_metric_weight[..., None],
            axis=1,
        )
        elem_f = np.sum(
            -np.einsum("egik,egk->egi", b_coh, traction_force)
            * vol_coh[..., None],
            axis=1,
        )
        add_element_forces(bar_u, pre.interface.edof, elem_u)
        add_element_forces(bar_f, pre.interface.edof, elem_f)
        components["cohesive"] = (bar_u, bar_f)

        bar_u, bar_f = empty_pair()
        sig_stiff_global = np.einsum(
            "egab,egb->ega",
            np.transpose(pre.interface.mat_gtol, (0, 1, 3, 2)),
            np.einsum("ab,egb->ega", mats.K_mem, states.F_m),
        )
        sig_ref_global = np.einsum(
            "egab,egb->ega",
            np.transpose(pre.interface.mat_gtol, (0, 1, 3, 2)),
            np.einsum("ab,egb->ega", mats.K_mem, pre.interface.F_ref_local),
        )
        p_force_m = states.P_m
        if use_admissible_forces and lambda_full is not None:
            p_force_m = states.P_m + np.einsum(
                "ij,egj->egi",
                mats.K_mem,
                np.einsum(
                    "egab,egb->ega",
                    pre.interface.mat_gtol,
                    np.einsum("egki,ei->egk", pre.interface.Bm_m_t, lambda_full[pre.interface.edof]),
                ),
            )
            p_force_m[..., [1, 3]] = 0.0
        p_global = np.einsum(
            "egab,egb->ega",
            np.transpose(pre.interface.mat_gtol, (0, 1, 3, 2)),
            p_force_m + mats.P_res_memb[None, None, :],
        )
        elem_u = np.sum(
            (
                np.einsum("egik,egk->egi", pre.interface.Bm_m, sig_stiff_global)
                - np.einsum("egik,egk->egi", pre.interface.Bm_m, sig_ref_global)
            )
            * pre.interface.vol[..., None]
            * (coh_metric_weight[..., None] if degrade_membrane else 1.0),
            axis=1,
        )
        elem_f = np.sum(
            -np.einsum("egik,egk->egi", pre.interface.Bm_m, p_global)
            * pre.interface.vol[..., None]
            * (coh_metric_weight[..., None] if degrade_membrane else 1.0),
            axis=1,
        )
        add_element_forces(bar_u, pre.interface.edof, elem_u)
        add_element_forces(bar_f, pre.interface.edof, elem_f)
        components["membrane"] = (bar_u, bar_f)

    return components


def _export_reaction_decomposition(result: SolverResult, pre: FEPrecomp, stress_dir: Path, tag: str) -> None:
    history = result.state_history or []
    if not history:
        return

    stress_dir.mkdir(parents=True, exist_ok=True)
    coupling, _ = prepare_coupling(result.mesh, result.config, pre.barK_M)
    axis, load_dofs_full, support_dofs_full = _reaction_probe_dofs(result.mesh, result.config)
    h = getattr(result.config, "tast_adhesive_thickness", None)
    width = getattr(result.config, "tast_width", None)
    thickness = float(getattr(result.config, "tast_out_of_plane_thickness", 1.0))
    force_divisor = float(getattr(result.config, "tast_force_divisor", 2.0))
    area_denom = None
    if h is not None and width is not None:
        h_val = float(h)
        width_val = float(width)
        if h_val > 0.0 and width_val > 0.0 and thickness > 0.0 and force_divisor > 0.0:
            area_denom = force_divisor * width_val * thickness

    names = ("bulk_strong", "bulk_weak", "cohesive", "membrane")
    zero_row: dict[str, float | int] = {
        "Step": 0,
        "LoadFactor": float(result.load_factors[0]) if result.load_factors.size else 0.0,
        "U_load": 0.0,
        "gamma_bar": 0.0 if h is not None and float(h) > 0.0 else float("nan"),
        f"ReactionPhysicalTotal_{axis}": 0.0,
        f"ReactionLoad_{axis}": 0.0,
        f"PeelForce_{axis}": 0.0,
        f"ReactionSupport_{axis}": 0.0,
        f"ReactionTotal_{axis}": 0.0,
        f"EquilibriumResidual_{axis}": 0.0,
        "AbsReactionAllPrescribed": 0.0,
        "tau_bar_total": 0.0 if area_denom is not None else float("nan"),
    }
    for name in names:
        zero_row[f"ReactionPhysical_{name}_{axis}"] = 0.0
        zero_row[f"ReactionLoad_{name}_{axis}"] = 0.0
        zero_row[f"ReactionSupport_{name}_{axis}"] = 0.0
        zero_row[f"ReactionTotal_{name}_{axis}"] = 0.0
        zero_row[f"tau_bar_{name}"] = 0.0 if area_denom is not None else float("nan")
    rows: list[dict[str, float | int]] = [zero_row]

    for step_idx, state in enumerate(history, start=1):
        if step_idx >= result.U.shape[1] or step_idx >= result.load_factors.size:
            break
        step_coupling = coupling
        coh_bm = None
        coh_vol = None
        coh_weight = None
        if result.cohesive_reference_weight_history and step_idx - 1 < len(result.cohesive_reference_weight_history):
            coh_weight = result.cohesive_reference_weight_history[step_idx - 1]
        current_bm, current_vol, current_weight, current_coupling = _result_step_current_cohesive_basis(result, pre, step_idx)
        if current_bm is not None and current_vol is not None:
            coh_bm = current_bm
            coh_vol = current_vol
            coh_weight = current_weight
        if current_coupling is not None:
            step_coupling = current_coupling
        u_red = np.zeros(step_coupling.ndof_eff, dtype=np.float64)
        u_red[step_coupling.rep_eff] = result.U[:, step_idx]
        u_load = float(np.mean(u_red[step_coupling.prescribed_right_dofs_eff]))
        row: dict[str, float | int] = {
            "Step": int(step_idx),
            "LoadFactor": float(result.load_factors[step_idx]),
            "U_load": u_load,
            "gamma_bar": u_load / float(h) if h is not None and float(h) > 0.0 else float("nan"),
        }
        components = _assemble_force_components(
            state,
            pre,
            result.materials,
            cohesive_reference_weight=coh_weight,
            cohesive_bm=coh_bm,
            cohesive_vol=coh_vol,
            lambda_full=result.Lamu[:, step_idx],
            use_admissible_forces=True,
            degrade_membrane=bool(
                getattr(result.config, "general_interface_damage_degrades_membrane", False)
            ),
        )
        total_load = 0.0
        total_support = 0.0
        total_bar_f = np.zeros(step_coupling.ndof_full, dtype=np.float64)
        for name in names:
            _, bar_f = components.get(
                name,
                (
                    np.zeros(step_coupling.ndof_full, dtype=np.float64),
                    np.zeros(step_coupling.ndof_full, dtype=np.float64),
                ),
            )
            total_bar_f += bar_f
            reaction_full = -np.asarray(bar_f, dtype=np.float64).reshape(-1)
            reaction_load = float(np.sum(reaction_full[load_dofs_full])) if load_dofs_full.size else 0.0
            reaction_support = float(np.sum(reaction_full[support_dofs_full])) if support_dofs_full.size else 0.0
            reaction_total = reaction_load + reaction_support
            total_load += reaction_load
            total_support += reaction_support
            row[f"ReactionPhysical_{name}_{axis}"] = reaction_load
            row[f"ReactionLoad_{name}_{axis}"] = reaction_load
            row[f"ReactionSupport_{name}_{axis}"] = reaction_support
            row[f"ReactionTotal_{name}_{axis}"] = reaction_total
            row[f"tau_bar_{name}"] = reaction_load / area_denom if area_denom is not None else float("nan")
        total_reaction = total_load + total_support
        total_reaction_red = -_reduce_with_coupling(step_coupling, total_bar_f)
        abs_all_prescribed = float(np.sum(np.abs(total_reaction_red[step_coupling.pmu]))) if step_coupling.pmu.size else 0.0
        row[f"ReactionPhysicalTotal_{axis}"] = total_load
        row[f"ReactionLoad_{axis}"] = total_load
        row[f"PeelForce_{axis}"] = abs(total_load)
        row[f"ReactionSupport_{axis}"] = total_support
        row[f"ReactionTotal_{axis}"] = total_reaction
        row[f"EquilibriumResidual_{axis}"] = total_reaction
        row["AbsReactionAllPrescribed"] = abs_all_prescribed
        row["tau_bar_total"] = total_load / area_denom if area_denom is not None else float("nan")
        rows.append(row)

    _write_dataframe_csv(
        pd.DataFrame(rows),
        stress_dir / f"python_reaction_decomposition_{tag}.csv",
    )


def _export_front_release_history(result: SolverResult, stress_dir: Path, tag: str) -> None:
    rows = result.release_history or []
    if not rows:
        return
    stress_dir.mkdir(parents=True, exist_ok=True)
    _write_dataframe_csv(
        pd.DataFrame(rows),
        stress_dir / f"python_front_release_history_{tag}.csv",
    )


def _export_rebalance_history(result: SolverResult, stress_dir: Path, tag: str) -> None:
    rows = result.rebalance_history or []
    if not rows:
        return
    stress_dir.mkdir(parents=True, exist_ok=True)
    _write_dataframe_csv(
        pd.DataFrame(rows),
        stress_dir / f"python_fixed_damage_rebalance_{tag}.csv",
    )


def _export_adaptive_cutback_history(
    result: SolverResult,
    stress_dir: Path,
    tag: str,
) -> None:
    rows = result.adaptive_cutback_history or []
    if not rows:
        return
    stress_dir.mkdir(parents=True, exist_ok=True)
    _write_dataframe_csv(
        pd.DataFrame(rows),
        stress_dir / f"python_adaptive_cutback_{tag}.csv",
    )


def _export_convergence_history(result: SolverResult, pre: FEPrecomp, stress_dir: Path, tag: str) -> None:
    total_ips = (
        (pre.bulk_strong.edof.shape[0] + pre.bulk_weak.edof.shape[0]) * int(result.config.ngp)
        + pre.interface.edof.shape[0] * int(result.config.ngp_int)
    )
    converged_history = result.step_converged_history or []
    rows: list[dict[str, float | int | bool]] = []
    distance_history = result.step_metric_history.get("DisTotal", [])
    analytic_distance_history = result.step_metric_history.get("AnalyticAvgDistance", [])
    error_history = result.step_metric_history.get("MaxErr", [])
    num_unconv_history = result.step_metric_history.get("NumUnconv", [])
    total_idx_checks = total_ips + (
        pre.interface.edof.shape[0] * result.config.ngp_int
        if result.config.membrane_enabled
        else 0
    )
    idx_unconv_tol = int(
        math.floor(
            max(0.0, float(result.config.idx_change_fraction_tol))
            * max(total_idx_checks, 1)
        )
    )
    local_error_tol = (
        float(result.config.max_local_error_convergence_tol)
        if result.config.max_local_error_convergence_tol is not None
        else (
            1.0e-3
            if bool(result.config.engineering_convergence)
            else float(result.config.tol)
        )
    )
    analytic_distance_tol = max(
        float(getattr(result.config, "analytic_distance_convergence_tol", 1.0e-10)),
        0.0,
    )
    for step_offset, distances in enumerate(distance_history):
        step_idx = step_offset + 1
        errors = error_history[step_offset] if step_offset < len(error_history) else []
        final_distance = float(distances[-1]) if distances else float("nan")
        analytic_distances = (
            analytic_distance_history[step_offset]
            if step_offset < len(analytic_distance_history)
            else []
        )
        final_analytic_distance = (
            float(analytic_distances[-1])
            if analytic_distances
            else final_distance / max(total_ips, 1)
        )
        final_error = float(errors[-1]) if errors else float("nan")
        num_unconv = (
            num_unconv_history[step_offset]
            if step_offset < len(num_unconv_history)
            else []
        )
        final_num_unconv = int(round(float(num_unconv[-1]))) if num_unconv else -1
        min_num_unconv = int(round(float(np.min(num_unconv)))) if num_unconv else -1
        rows.append(
            {
                "Step": int(step_idx),
                "LoadFactor": (
                    float(result.load_factors[step_idx])
                    if step_idx < result.load_factors.size
                    else float("nan")
                ),
                "Iterations": int(len(distances)),
                "Converged": bool(converged_history[step_offset]) if step_offset < len(converged_history) else False,
                "FinalMaxErr": final_error,
                "FinalDisTotal": final_distance,
                "FinalAvgDistance": final_analytic_distance,
                "FinalAvgDistanceAll": final_distance / max(total_ips, 1),
                "MinDisTotal": float(np.min(distances)) if distances else float("nan"),
                "FinalNumUnconv": final_num_unconv,
                "MinNumUnconv": min_num_unconv,
                "IndexChangeTolerance": idx_unconv_tol,
                "LocalErrorTolerance": local_error_tol,
                "AnalyticDistanceTolerance": analytic_distance_tol,
                "IndexCriterionPassed": (
                    final_num_unconv >= 0 and final_num_unconv <= idx_unconv_tol
                ),
                "LocalErrorCriterionPassed": (
                    np.isfinite(final_error) and final_error <= local_error_tol
                ),
                "DistanceCriterionPassed": (
                    np.isfinite(final_analytic_distance)
                    and final_analytic_distance <= analytic_distance_tol
                ),
            }
        )
    stress_dir.mkdir(parents=True, exist_ok=True)
    _write_dataframe_csv(
        pd.DataFrame(rows),
        stress_dir / f"python_convergence_{tag}.csv",
    )


def _export_named_node_coordinates(
    mesh: MeshData,
    stress_dir: Path,
    tag: str,
    output_name: str,
    set_names: tuple[str, ...],
) -> None:
    node_lookup = {int(node_id): idx for idx, node_id in enumerate(mesh.node_ids.tolist())}
    node_ids: list[int] = []
    for set_name in set_names:
        values = mesh.node_sets.get(set_name, np.zeros(0, dtype=np.int64))
        node_ids.extend(int(node_id) for node_id in values.tolist() if int(node_id) in node_lookup)
    if not node_ids:
        return
    unique_ids = sorted(set(node_ids))
    rows = []
    for node_id in unique_ids:
        pos = int(node_lookup[int(node_id)])
        rows.append({"NodeID": int(node_id), "X": float(mesh.xy[pos, 0]), "Y": float(mesh.xy[pos, 1])})
    stress_dir.mkdir(parents=True, exist_ok=True)
    _write_dataframe_csv(
        pd.DataFrame(rows),
        stress_dir / f"python_{output_name}_nodes_{tag}.csv",
    )


def _export_reaction_node_sets(result: SolverResult, stress_dir: Path, tag: str) -> None:
    loading_mode = str(getattr(result.config, "loading_mode", "x_right")).lower()
    if loading_mode == "x_tangent_pull":
        _export_named_node_coordinates(result.mesh, stress_dir, tag, "load_grip", ("load_grip", "peel_grip"))
        _export_named_node_coordinates(result.mesh, stress_dir, tag, "substrate_fixed", ("substrate_fixed",))
        return
    if loading_mode != "y_peel":
        return
    _export_named_node_coordinates(result.mesh, stress_dir, tag, "peel_grip", ("peel_grip", "top_grip"))
    _export_named_node_coordinates(result.mesh, stress_dir, tag, "substrate_fixed", ("substrate_fixed",))


def _interface_gp_initial_table(mesh: MeshData, pre: FEPrecomp, alpha_m: float) -> pd.DataFrame:
    rows = _interface_current_normal_gap(mesh, pre, np.zeros(2 * mesh.tnn, dtype=np.float64), alpha_m)
    if not rows:
        return pd.DataFrame()
    frame = pd.DataFrame(rows)
    axis = "x"
    return frame[["ElementID", "GPID", "Initial_X", "Initial_Y", "Integration_Weight"]].assign(Axis=axis)


def _crack_coordinate(frame: pd.DataFrame, axis: str) -> np.ndarray:
    axis = axis.lower()
    if axis == "x":
        return frame["Initial_X"].to_numpy(dtype=float)
    if axis == "y":
        return frame["Initial_Y"].to_numpy(dtype=float)

    points = frame[["Initial_X", "Initial_Y"]].to_numpy(dtype=float)
    order = np.lexsort((points[:, 1], points[:, 0]))
    s_sorted = np.zeros(points.shape[0], dtype=np.float64)
    if points.shape[0] > 1:
        diffs = np.linalg.norm(np.diff(points[order], axis=0), axis=1)
        s_sorted[1:] = np.cumsum(diffs)
    s = np.zeros_like(s_sorted)
    s[order] = s_sorted
    return s


def _localization_metrics(
    values: np.ndarray,
    coordinate: np.ndarray,
    *,
    threshold: float,
) -> dict[str, float | int]:
    """Return reproducible one-dimensional localization diagnostics.

    The maximum location describes the most critical integration point.  The
    weighted centroid is less mesh-sensitive once a finite process zone has
    formed.  NaN locations are returned when the field is identically zero so
    that an undamaged state is not accidentally plotted at the free end.
    """

    field = np.asarray(values, dtype=np.float64).reshape(-1)
    coord = np.asarray(coordinate, dtype=np.float64).reshape(-1)
    if field.size != coord.size:
        raise ValueError("values and coordinate must contain the same number of entries.")
    if field.size == 0:
        return {
            "max": 0.0,
            "mean": 0.0,
            "max_coordinate": float("nan"),
            "weighted_centroid_coordinate": float("nan"),
            "count_above_threshold": 0,
        }
    finite = np.isfinite(field) & np.isfinite(coord)
    if not np.any(finite):
        return {
            "max": float("nan"),
            "mean": float("nan"),
            "max_coordinate": float("nan"),
            "weighted_centroid_coordinate": float("nan"),
            "count_above_threshold": 0,
        }
    safe_field = np.where(finite, field, -np.inf)
    max_index = int(np.argmax(safe_field))
    finite_values = field[finite]
    nonnegative = np.maximum(finite_values, 0.0)
    weight_sum = float(np.sum(nonnegative))
    active = finite & (field > float(threshold))
    has_signal = bool(np.any(active)) or float(np.max(nonnegative, initial=0.0)) > 0.0
    return {
        "max": float(np.max(finite_values)),
        "mean": float(np.mean(finite_values)),
        "max_coordinate": float(coord[max_index]) if has_signal else float("nan"),
        "weighted_centroid_coordinate": (
            float(np.sum(coord[finite] * nonnegative) / weight_sum)
            if weight_sum > 0.0
            else float("nan")
        ),
        "count_above_threshold": int(np.count_nonzero(active)),
    }


def _export_crack_length_history(result: SolverResult, pre: FEPrecomp, stress_dir: Path, tag: str) -> None:
    history = result.state_history or []
    if not history or pre.interface.elem_ids.size == 0:
        return

    alpha_m = float(result.config.alpha_m if result.config.alpha_m is not None else result.config.alpha)
    gp_frame = _interface_gp_initial_table(result.mesh, pre, alpha_m)
    if gp_frame.empty:
        return
    crack_axis = str(getattr(result.config, "crack_axis", "x")).lower()
    if crack_axis in {"x", "y"}:
        coordinate_column = "Initial_X" if crack_axis == "x" else "Initial_Y"
        # Abaqus cohesive exports report one coordinate per element. Use the
        # same element-center convention while retaining GP-level damage.
        s_coord = (
            gp_frame.groupby("ElementID")[coordinate_column]
            .transform("mean")
            .to_numpy(dtype=float)
        )
    else:
        s_coord = _crack_coordinate(gp_frame, crack_axis)
    threshold = float(getattr(result.config, "crack_damage_threshold", 0.5))
    initiation_tol = float(
        getattr(result.config, "crack_damage_initiation_tolerance", 1.0e-8)
    )
    traction_ratio_raw = getattr(result.config, "crack_traction_threshold_ratio", None)
    traction_ratio = None if traction_ratio_raw is None else float(traction_ratio_raw)
    if traction_ratio is not None and traction_ratio <= 0.0:
        traction_ratio = None
    traction_ref_raw = getattr(result.config, "crack_traction_reference", None)
    if traction_ref_raw is not None:
        traction_ref = float(traction_ref_raw)
    else:
        traction_ref = float(getattr(result.config, "coh_bilinear_tmax", 0.0) or 0.0)
    if traction_ref <= 0.0:
        traction_ref = float(getattr(result.config, "cohesive_kt_override", 1.0) or 1.0)
    criterion = "damage"
    if traction_ratio is not None:
        criterion = "damage_and_low_shear_traction"
    a0 = max(float(getattr(result.config, "initial_crack_length", 0.0)), 0.0)
    front_mode = str(getattr(result.config, "crack_front_mode", "left")).lower()
    if front_mode in {"both_ends", "two_sided", "double", "symmetric"}:
        front_mode = "both"
    if front_mode in {"tast_two_interface", "tast_interfaces"}:
        front_mode = "tast"
    s_min = float(np.min(s_coord)) if s_coord.size else 0.0
    s_max = float(np.max(s_coord)) if s_coord.size else 0.0
    x_raw = gp_frame["Initial_X"].to_numpy(dtype=float)
    y_raw = gp_frame["Initial_Y"].to_numpy(dtype=float)
    overlap_length_raw = getattr(result.config, "tast_overlap_length", None)
    if overlap_length_raw is None:
        width_raw = getattr(result.config, "tast_width", None)
        overlap_length = 2.0 * float(width_raw) if width_raw is not None else float(np.max(x_raw) - np.min(x_raw))
    else:
        overlap_length = float(overlap_length_raw)

    def _front_extensions(cracked_mask: np.ndarray) -> tuple[float, float, float]:
        if not np.any(cracked_mask):
            return 0.0, 0.0, 0.0
        if front_mode == "tast":
            y_split = float(np.median(y_raw))
            lower = y_raw <= y_split
            upper = y_raw > y_split
            left_mask = cracked_mask & lower
            right_mask = cracked_mask & upper
            left = max(float(np.max(x_raw[left_mask]) - a0), 0.0) if np.any(left_mask) else 0.0
            right_front = overlap_length - a0
            right = max(float(right_front - np.min(x_raw[right_mask])), 0.0) if np.any(right_mask) else 0.0
            return max(left, right), left, right
        cracked_s = s_coord[cracked_mask]
        left_origin = a0 if crack_axis in {"x", "y"} else s_min
        left = max(float(np.max(cracked_s) - left_origin), 0.0)
        right = max(float(s_max - np.min(cracked_s)), 0.0)
        if front_mode == "right":
            primary = right
            left = 0.0
        elif front_mode == "both":
            primary = max(left, right)
        else:
            primary = left
            right = 0.0
        return primary, left, right

    rows: list[dict[str, float | int]] = [
        {
            "Step": 0,
            "LoadFactor": float(result.load_factors[0]) if result.load_factors.size else 0.0,
            "DamageThreshold": threshold,
            "TractionThresholdRatio": float(traction_ratio) if traction_ratio is not None else float("nan"),
            "TractionReference": traction_ref,
            "CrackCriterion": criterion,
            "InitialCrackLength": a0,
            "CrackFrontMode": front_mode,
            "BondedCoordinateMin": s_min,
            "BondedCoordinateMax": s_max,
            "CrackExtension": 0.0,
            "CrackExtensionLeft": 0.0,
            "CrackExtensionRight": 0.0,
            "CrackExtensionSum": 0.0,
            "CrackLength": a0,
            "DamagedGPCount": 0,
            "LowTractionGPCount": 0,
            "CrackedGPCount": 0,
            "DamageMax": 0.0,
            "DamageMean": 0.0,
            "DamageMaxCoordinate": float("nan"),
            "DamageWeightedCentroidCoordinate": float("nan"),
            "DamageStiffnessLossMax": 0.0,
            "DamageStiffnessLossMean": 0.0,
            "DamageStiffnessLossMaxCoordinate": float("nan"),
            "DamageStiffnessLossWeightedCentroidCoordinate": float("nan"),
            "DamageInitiatedGPCount": 0,
            "QUADSIndexMax": 0.0,
            "QUADSIndexMaxCoordinate": float("nan"),
            "QUADSInitiatedGPCount": 0,
        }
    ]
    expected = int(pre.interface.elem_ids.size) * int(result.config.ngp_int)
    for step_idx, state in enumerate(history, start=1):
        if step_idx >= result.load_factors.size:
            break
        damage = np.asarray(state.d_int, dtype=np.float64).reshape(-1)
        if damage.size != expected or damage.size != s_coord.size:
            continue
        damaged = damage > threshold
        if traction_ratio is None:
            low_traction = np.ones_like(damaged, dtype=bool)
        else:
            traction_t = np.asarray(state.trac, dtype=np.float64).reshape(-1, 2)[:, 0]
            low_traction = np.abs(traction_t) <= traction_ratio * max(traction_ref, 1.0e-12)
        cracked = damaged & low_traction
        extension, extension_left, extension_right = _front_extensions(cracked)
        damage_metrics = _localization_metrics(
            damage,
            s_coord,
            threshold=initiation_tol,
        )
        delta_total = np.asarray(state.delta, dtype=np.float64).reshape(-1, 2)
        traction = np.asarray(state.trac, dtype=np.float64).reshape(-1, 2)
        if _cohesive_uses_series_failure_plane(result.config):
            _, _, delta_failure = _cohesive_series_split_from_damage(
                delta_total,
                damage,
                result.config,
            )
            stiffness_loss, quads_index = _cohesive_failure_plane_diagnostics(
                delta_failure,
                traction,
                result.config,
            )
        else:
            delta_failure = delta_total
            stiffness_loss = np.clip(damage, 0.0, 1.0)
            kt = float(
                getattr(result.config, "cohesive_kt_override", None)
                or getattr(result.config, "Safe_Modulus_Coh_t", 1.0)
            )
            kn = float(
                getattr(result.config, "cohesive_kn_override", None)
                or getattr(result.config, "Safe_Modulus_Coh_n", 1.0)
            )
            elastic_trial = delta_failure.copy()
            elastic_trial[:, 0] *= kt
            elastic_trial[:, 1] = np.maximum(elastic_trial[:, 1], 0.0) * kn
            tmax = max(
                float(getattr(result.config, "coh_bilinear_tmax", 0.0)),
                1.0e-12,
            )
            quads_index = np.sum((elastic_trial / tmax) ** 2, axis=1)
        stiffness_metrics = _localization_metrics(
            stiffness_loss,
            s_coord,
            threshold=initiation_tol,
        )
        quads_metrics = _localization_metrics(
            quads_index,
            s_coord,
            threshold=1.0,
        )
        rows.append(
            {
                "Step": int(step_idx),
                "LoadFactor": float(result.load_factors[step_idx]),
                "DamageThreshold": threshold,
                "TractionThresholdRatio": float(traction_ratio) if traction_ratio is not None else float("nan"),
                "TractionReference": traction_ref,
                "CrackCriterion": criterion,
                "InitialCrackLength": a0,
                "CrackFrontMode": front_mode,
                "BondedCoordinateMin": s_min,
                "BondedCoordinateMax": s_max,
                "CrackExtension": max(extension, 0.0),
                "CrackExtensionLeft": max(extension_left, 0.0),
                "CrackExtensionRight": max(extension_right, 0.0),
                "CrackExtensionSum": max(extension_left, 0.0) + max(extension_right, 0.0),
                "CrackLength": a0 + max(extension, 0.0),
                "DamagedGPCount": int(np.count_nonzero(damaged)),
                "LowTractionGPCount": int(np.count_nonzero(low_traction)),
                "CrackedGPCount": int(np.count_nonzero(cracked)),
                "DamageMax": float(np.max(damage, initial=0.0)),
                "DamageMean": float(np.mean(damage)) if damage.size else 0.0,
                "DamageMaxCoordinate": damage_metrics["max_coordinate"],
                "DamageWeightedCentroidCoordinate": damage_metrics[
                    "weighted_centroid_coordinate"
                ],
                "DamageStiffnessLossMax": stiffness_metrics["max"],
                "DamageStiffnessLossMean": stiffness_metrics["mean"],
                "DamageStiffnessLossMaxCoordinate": stiffness_metrics[
                    "max_coordinate"
                ],
                "DamageStiffnessLossWeightedCentroidCoordinate": stiffness_metrics[
                    "weighted_centroid_coordinate"
                ],
                "DamageInitiatedGPCount": stiffness_metrics[
                    "count_above_threshold"
                ],
                "QUADSIndexMax": quads_metrics["max"],
                "QUADSIndexMaxCoordinate": quads_metrics["max_coordinate"],
                "QUADSInitiatedGPCount": quads_metrics["count_above_threshold"],
            }
        )

    _write_dataframe_csv(
        pd.DataFrame(rows),
        stress_dir / f"python_crack_length_{tag}.csv",
    )


def _export_interface_history(
    result: SolverResult,
    pre: FEPrecomp,
    stress_dir: Path,
    tag: str,
) -> None:
    """Export common local interface fields at every converged load state."""

    history = result.state_history or []
    if not history or pre.interface.elem_ids.size == 0:
        return
    alpha_m = float(
        result.config.alpha_m
        if result.config.alpha_m is not None
        else result.config.alpha
    )
    gp_frame = _interface_gp_initial_table(result.mesh, pre, alpha_m)
    if gp_frame.empty:
        return
    coordinate = _crack_coordinate(gp_frame, "arclength")
    coordinate_max = float(np.max(coordinate, initial=0.0))
    expected = int(pre.interface.elem_ids.size) * int(result.config.ngp_int)
    if len(gp_frame) != expected:
        raise RuntimeError("Interface GP metadata and state arrays use different sizes.")

    element_id = gp_frame["ElementID"].to_numpy(dtype=np.int64)
    gp_id = gp_frame["GPID"].to_numpy(dtype=np.int64)
    initial_x = gp_frame["Initial_X"].to_numpy(dtype=float)
    initial_y = gp_frame["Initial_Y"].to_numpy(dtype=float)
    frames: list[pd.DataFrame] = []
    for step_idx, state in enumerate(history, start=1):
        if step_idx >= result.load_factors.size:
            break
        delta_total = np.asarray(state.delta, dtype=np.float64).reshape(-1, 2)
        traction = np.asarray(state.trac, dtype=np.float64).reshape(-1, 2)
        damage = np.asarray(state.d_int, dtype=np.float64).reshape(-1)
        if delta_total.shape[0] != expected:
            continue
        if _cohesive_uses_series_failure_plane(result.config):
            _, delta_interphase, delta_failure = _cohesive_series_split_from_damage(
                delta_total,
                damage,
                result.config,
            )
            stiffness_loss, quads_index = _cohesive_failure_plane_diagnostics(
                delta_failure,
                traction,
                result.config,
            )
        else:
            delta_interphase = np.zeros_like(delta_total)
            delta_failure = delta_total.copy()
            stiffness_loss = np.clip(damage, 0.0, 1.0)
            kt = float(
                getattr(result.config, "cohesive_kt_override", None)
                or getattr(result.config, "Safe_Modulus_Coh_t", 1.0)
            )
            kn = float(
                getattr(result.config, "cohesive_kn_override", None)
                or getattr(result.config, "Safe_Modulus_Coh_n", 1.0)
            )
            elastic_trial = delta_failure.copy()
            elastic_trial[:, 0] *= kt
            elastic_trial[:, 1] = np.maximum(elastic_trial[:, 1], 0.0) * kn
            tmax = max(
                float(getattr(result.config, "coh_bilinear_tmax", 0.0)),
                1.0e-12,
            )
            quads_index = np.sum((elastic_trial / tmax) ** 2, axis=1)

        f_m = np.asarray(state.F_m, dtype=np.float64).reshape(-1, 4)
        p_m = np.asarray(state.P_m, dtype=np.float64).reshape(-1, 4)
        if f_m.shape[0] != expected:
            f_m = np.full((expected, 4), np.nan, dtype=float)
        if p_m.shape[0] != expected:
            p_m = np.full((expected, 4), np.nan, dtype=float)
        load_factor = float(result.load_factors[step_idx])
        frames.append(
            pd.DataFrame(
                {
                    "Step": int(step_idx),
                    "LoadFactor": load_factor,
                    "AppliedDisplacement_mm": load_factor * float(result.config.BD),
                    "ElementID": element_id,
                    "GPID": gp_id,
                    "Initial_X": initial_x,
                    "Initial_Y": initial_y,
                    "ArcLengthFromFreeEnd_mm": coordinate,
                    "DistanceFromLoadedEnd_mm": coordinate_max - coordinate,
                    "Delta_t": delta_total[:, 0],
                    "Delta_n": delta_total[:, 1],
                    "Traction_t": traction[:, 0],
                    "Traction_n": traction[:, 1],
                    "DeltaInterphase_t": delta_interphase[:, 0],
                    "DeltaInterphase_n": delta_interphase[:, 1],
                    "DeltaFailurePlane_t": delta_failure[:, 0],
                    "DeltaFailurePlane_n": delta_failure[:, 1],
                    "DamageFailurePlane": damage,
                    "DamageStiffnessLoss": stiffness_loss,
                    "QUADSIndex": quads_index,
                    "MembraneF11": f_m[:, 0],
                    "MembraneF21": f_m[:, 2],
                    "MembraneP11_N_per_mm": p_m[:, 0],
                    "MembraneP21_N_per_mm": p_m[:, 2],
                }
            )
        )
    if frames:
        _write_dataframe_csv(
            pd.concat(frames, ignore_index=True),
            stress_dir / f"python_interface_history_{tag}.csv",
        )


def _export_interface_trace_history(
    result: SolverResult,
    stress_dir: Path,
    tag: str,
) -> None:
    """Export both interface-side nodal traces at every load state."""

    id_to_position = {
        int(node_id): int(index)
        for index, node_id in enumerate(result.mesh.node_ids.tolist())
    }
    side_sets = (
        ("substrate", "interface_substrate"),
        ("pbo", "interface_strip"),
    )
    frames: list[pd.DataFrame] = []
    for side, set_name in side_sets:
        node_ids_raw = result.mesh.node_sets.get(
            set_name,
            np.zeros(0, dtype=np.int64),
        )
        node_ids = np.asarray(node_ids_raw, dtype=np.int64).reshape(-1)
        positions = np.asarray(
            [id_to_position[int(node_id)] for node_id in node_ids if int(node_id) in id_to_position],
            dtype=np.int64,
        )
        if positions.size == 0:
            continue
        xy0 = result.mesh.xy[positions]
        order = np.lexsort((xy0[:, 1], xy0[:, 0]))
        positions = positions[order]
        xy0 = xy0[order]
        s = np.zeros(positions.size, dtype=float)
        if positions.size > 1:
            s[1:] = np.cumsum(np.linalg.norm(np.diff(xy0, axis=0), axis=1))
        for step_idx in range(1, min(result.U.shape[1], result.load_factors.size)):
            displacement = np.column_stack(
                (
                    result.U[2 * positions, step_idx],
                    result.U[2 * positions + 1, step_idx],
                )
            )
            load_factor = float(result.load_factors[step_idx])
            frames.append(
                pd.DataFrame(
                    {
                        "Step": int(step_idx),
                        "LoadFactor": load_factor,
                        "AppliedDisplacement_mm": load_factor * float(result.config.BD),
                        "Side": side,
                        "NodeID": result.mesh.node_ids[positions],
                        "Initial_X": xy0[:, 0],
                        "Initial_Y": xy0[:, 1],
                        "ArcLengthFromFreeEnd_mm": s,
                        "DistanceFromLoadedEnd_mm": float(s[-1]) - s,
                        "U1": displacement[:, 0],
                        "U2": displacement[:, 1],
                        "Deformed_X": xy0[:, 0] + displacement[:, 0],
                        "Deformed_Y": xy0[:, 1] + displacement[:, 1],
                    }
                )
            )
    if frames:
        _write_dataframe_csv(
            pd.concat(frames, ignore_index=True),
            stress_dir / f"python_interface_trace_history_{tag}.csv",
        )


def _build_load_factors(cfg: RunConfig) -> np.ndarray:
    if cfg.load_path_factors is not None:
        factors = np.asarray(cfg.load_path_factors, dtype=np.float64)
    elif getattr(cfg, "load_path_keypoints", None) is not None:
        # Keypoints + per-leg refinement: insert nTs (or load_path_leg_steps) sub-steps
        # between every consecutive keypoint, e.g. keypoints=[0,1,0,1] with nTs=10 gives
        # 30 sub-steps (10 per leg) plus the final endpoint.
        kps = np.asarray(cfg.load_path_keypoints, dtype=np.float64)
        if kps.ndim != 1 or kps.size < 2:
            raise ValueError("load_path_keypoints must contain at least two values.")
        leg_steps = int(cfg.load_path_leg_steps or cfg.nTs)
        if leg_steps <= 0:
            raise ValueError("load_path_leg_steps (or nTs) must be positive.")
        legs = []
        for i in range(kps.size - 1):
            seg = np.linspace(kps[i], kps[i + 1], leg_steps + 1, dtype=np.float64)
            if i == 0:
                legs.append(seg)
            else:
                legs.append(seg[1:])  # skip duplicated endpoint
        factors = np.concatenate(legs)
    elif str(cfg.load_path).lower() in {"load_unload_reload", "cyclic", "reload"}:
        leg_steps = int(cfg.load_path_leg_steps or cfg.nTs)
        up = np.linspace(0.0, 1.0, leg_steps + 1, dtype=np.float64)
        down = np.linspace(1.0, 0.0, leg_steps + 1, dtype=np.float64)[1:]
        reload = np.linspace(0.0, 1.0, leg_steps + 1, dtype=np.float64)[1:]
        factors = np.concatenate([up, down, reload])
    else:
        factors = np.linspace(0.0, 1.0, int(cfg.nTs) + 1, dtype=np.float64)

    if factors.ndim != 1 or factors.size < 2:
        raise ValueError("Load path must contain at least two load factors.")
    if abs(float(factors[0])) > 1.0e-14:
        raise ValueError("Load path must start from 0.0.")
    if not np.all(np.isfinite(factors)):
        raise ValueError("Load path contains non-finite values.")
    return factors

def _flatten_step_history(history: list[list[float]]) -> list[float]:
    return [val for step in history for val in step]

def _update_live_convergence(metric_histories, step_idx, dpi):
    import matplotlib.pyplot as plt
    plt.ion()
    fig = plt.figure(num=102, figsize=(7, 10), dpi=dpi); fig.clf()
    axs = [fig.add_subplot(4, 1, i) for i in range(1, 5)]
    _plot_history_series(axs[0], metric_histories["MaxErr"], f"MaxErr | Step {step_idx}", "Max Error", "-or")
    _plot_history_series(axs[1], metric_histories["DisTotal"], f"DisTotal | Step {step_idx}", "Distance", "-ob")
    _plot_history_series(axs[2], metric_histories["DisBulkF"], f"DisBulkF | Step {step_idx}", "Bulk Distance", "-og")
    if metric_histories["DisInterface"]: axs[3].semilogy(metric_histories["DisInterface"], "-oc", label="DisInterface")
    axs[3].legend(); fig.tight_layout(); plt.pause(0.01)

def _update_live_state(mesh, xy_c, x_bot, y_bot, x_top, y_top, u, d_int, step_idx, time_val, dpi):
    import matplotlib.pyplot as plt
    plt.ion()
    fig = plt.figure(num=1, figsize=(14, 6), dpi=dpi); fig.clf()
    ax1, ax2 = fig.add_subplot(1, 2, 1), fig.add_subplot(1, 2, 2)
    _plot_deformed_state(mesh, xy_c, x_bot, y_bot, x_top, y_top, u, ax1, step_idx, time_val)
    _plot_damage_state(mesh, xy_c, x_bot, y_bot, x_top, y_top, d_int, ax2, step_idx, time_val)
    fig.tight_layout(); plt.pause(0.01)

def _save_plot_snapshot(mesh, xy_c, x_bot, y_bot, x_top, y_top, u, d_int, metrics, step_idx, time_val, save_path, dpi, history_tag=None):
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(18, 12), dpi=dpi)
    ax1, ax2, ax3, ax4, ax5 = fig.add_subplot(2, 3, 1), fig.add_subplot(2, 3, 4), fig.add_subplot(2, 3, 2), fig.add_subplot(2, 3, 5), fig.add_subplot(2, 3, 3)
    _plot_deformed_state(mesh, xy_c, x_bot, y_bot, x_top, y_top, u, ax1, step_idx, time_val)
    _plot_damage_state(mesh, xy_c, x_bot, y_bot, x_top, y_top, d_int, ax2, step_idx, time_val)
    _plot_history_series(ax3, metrics["MaxErr"], "MaxErr", "Max Error", "-or")
    _plot_history_series(ax4, metrics["DisTotal"], "DisTotal", "Distance", "-ob")
    ax5.semilogy(metrics["DisInterface"], "-oc", label="DisInterface")
    ax5.legend(); fig.tight_layout(); save_path.parent.mkdir(parents=True, exist_ok=True); fig.savefig(save_path, dpi=dpi); plt.close(fig)

def _plot_deformed_state(mesh, xy_c, x_bot, y_bot, x_top, y_top, u, ax, step, t):
    from matplotlib import cm, colors
    ux = u[0::2]; norm = colors.Normalize(vmin=float(np.min(ux)), vmax=float(np.max(ux)) + 1e-15); cmap = cm.get_cmap("viridis")
    for en in range(mesh.tne): ax.fill(xy_c[mesh.element_node_pos[en], 0], xy_c[mesh.element_node_pos[en], 1], facecolor=cmap(norm(np.mean(ux[mesh.element_node_pos[en]]))), edgecolor="none")
    if x_bot.size: ax.plot(x_bot, y_bot, "-r", x_top, y_top, "-b", linewidth=1.8)
    ax.set_title(f"Step {step} | t={t:.4f}"); ax.set_aspect("equal")

def _plot_damage_state(mesh, xy_c, x_bot, y_bot, x_top, y_top, d, ax, step, t):
    from matplotlib import cm, colors
    for en in range(mesh.tne): ax.fill(xy_c[mesh.element_node_pos[en], 0], xy_c[mesh.element_node_pos[en], 1], facecolor="#F0F0F0", edgecolor="none")
    lookup = {int(eid): i for i, eid in enumerate(mesh.element_ids)}
    norm = colors.Normalize(0, 1); cmap = cm.get_cmap("Reds")
    for i, eid in enumerate(mesh.ele_int): ax.fill(xy_c[mesh.element_node_pos[lookup[int(eid)]], 0], xy_c[mesh.element_node_pos[lookup[int(eid)]], 1], facecolor=cmap(norm(np.mean(d[i]))))
    ax.set_title(f"Damage | t={t:.4f}"); ax.set_aspect("equal")

def _plot_history_series(ax, vals, title, ylabel, style):
    if vals: ax.semilogy(np.arange(1, len(vals) + 1), np.maximum(vals, 1e-16), style)
    ax.set_title(title); ax.grid(True, alpha=0.3)

def _export_results(result, pre, output_root):
    output_root.mkdir(parents=True, exist_ok=True)
    displacement_dir = _mode_result_dir(output_root, "displacement", result.config)
    stress_dir = _mode_result_dir(output_root, "stress", result.config)
    fig_dir = _mode_result_dir(output_root, "figures", result.config)
    deformation_dir = _mode_result_dir(output_root, "deformation", result.config)
    for out_dir in (displacement_dir, stress_dir, fig_dir, deformation_dir):
        out_dir.mkdir(parents=True, exist_ok=True)

    u_final = result.U[:, -1]
    tag = _result_tag(result.config)
    x_def = result.mesh.xy[:, 0] + u_final[0::2]
    y_def = result.mesh.xy[:, 1] + u_final[1::2]
    _export_convergence_history(result, pre, stress_dir, tag)
    _export_reaction_curve(result, pre, stress_dir, tag)
    _export_reaction_decomposition(result, pre, stress_dir, tag)
    _export_front_release_history(result, stress_dir, tag)
    _export_rebalance_history(result, stress_dir, tag)
    _export_adaptive_cutback_history(result, stress_dir, tag)
    _export_reaction_node_sets(result, stress_dir, tag)
    _export_crack_length_history(result, pre, stress_dir, tag)
    if bool(getattr(result.config, "write_interface_history", False)):
        _export_interface_history(result, pre, stress_dir, tag)
        _export_interface_trace_history(result, stress_dir, tag)

    displacement_csv = displacement_dir / f"python_displacement_{tag}.csv"
    displacement_csv.parent.mkdir(parents=True, exist_ok=True)
    _write_dataframe_csv(
        pd.DataFrame({
            "NodeID": result.mesh.node_ids, "X": result.mesh.xy[:, 0], "Y": result.mesh.xy[:, 1],
            "U1": u_final[0::2], "U2": u_final[1::2],
        }),
        displacement_csv,
    )

    _write_dataframe_csv(
        pd.DataFrame({
            "NodeID": result.mesh.node_ids, "Initial_X": result.mesh.xy[:, 0], "Initial_Y": result.mesh.xy[:, 1],
            "U1": u_final[0::2], "U2": u_final[1::2], "Deformed_X": x_def, "Deformed_Y": y_def,
        }),
        deformation_dir / f"python_nodes_{tag}.csv",
    )

    if result.x_int_bot.size:
        coord_to_initial = {}
        for idx, node_id in enumerate(result.mesh.node_ids.tolist()):
            key = (round(float(x_def[idx]), 12), round(float(y_def[idx]), 12))
            coord_to_initial[key] = (
                float(result.mesh.xy[idx, 0]), float(result.mesh.xy[idx, 1]),
                int(node_id), float(u_final[2 * idx]), float(u_final[2 * idx + 1]),
            )

        rows = []
        for side, x_vals, y_vals in (
            ("Left", result.x_int_bot, result.y_int_bot),
            ("Right", result.x_int_top, result.y_int_top),
        ):
            for station, (x_cur, y_cur) in enumerate(zip(x_vals.tolist(), y_vals.tolist())):
                key = (round(float(x_cur), 12), round(float(y_cur), 12))
                if key in coord_to_initial:
                    x0, y0, nid, u1, u2 = coord_to_initial[key]
                    rows.append([side, nid, y0, x0, float(x_cur), float(y_cur), u1, u2])

        interface_df = pd.DataFrame(
            rows,
            columns=["Side", "NodeID", "Initial_Y", "Initial_X", "Deformed_X", "Deformed_Y", "U1", "U2"],
        )
        interface_df.sort_values(["Side", "Initial_Y", "Initial_X"], inplace=True, kind="stable")
        _write_dataframe_csv(
            interface_df,
            deformation_dir / f"python_interface_{tag}.csv",
        )
        _write_dataframe_csv(
            interface_df[["Side", "Initial_Y", "Initial_X", "Deformed_X", "Deformed_Y"]],
            deformation_dir / f"python_interface_abaqus_{tag}.csv",
        )

    strong_lookup = {int(en): idx for idx, en in enumerate(pre.bulk_strong.en_pos.tolist())}
    weak_lookup = {int(en): idx for idx, en in enumerate(pre.bulk_weak.en_pos.tolist())}
    stress_ip_rows, stress_avg_rows = [], []

    for en in range(result.mesh.tne):
        if result.ele_type[en] not in {1, 2}:
            continue
        gnn_pos = result.mesh.element_node_pos[en]
        edof = edof_from_node_pos(gnn_pos)
        u_ele = result.U[edof, -1]
        xy_vec = np.reshape(result.mesh.xy[gnn_pos].T, -1, order="F")

        if result.ele_type[en] == 1:
            local_idx, Bm_set, P_set = strong_lookup[en], pre.bulk_strong.Bm, result.states.P_s
        else:
            local_idx, Bm_set, P_set = weak_lookup[en], pre.bulk_weak.Bm, result.states.P_w

        mises_sum = 0.0
        for gp_id in range(result.config.ngp):
            p_mat = np.reshape(P_set[local_idx, gp_id], (2, 2), order="F").T
            f_mat = np.reshape(Bm_set[local_idx, gp_id].T @ (u_ele + xy_vec), (2, 2), order="F").T
            j_val = max(np.linalg.det(f_mat), 1.0e-6)
            sigma = (1.0 / j_val) * p_mat @ f_mat.T
            b_mat = f_mat @ f_mat.T
            scale = j_val ** (-2.0 / 3.0)
            s33 = (
                (2.0 * result.materials.C10 / j_val)
                * (scale - (scale * (b_mat[0, 0] + b_mat[1, 1] + 1.0)) / 3.0)
                + (2.0 / result.materials.D1) * (j_val - 1.0)
            )
            mises = math.sqrt(
                0.5 * (
                    (sigma[0, 0] - sigma[1, 1]) ** 2
                    + (sigma[1, 1] - s33) ** 2
                    + (s33 - sigma[0, 0]) ** 2
                    + 6.0 * sigma[0, 1] ** 2
                )
            )
            xy_gp = pre.PHI[gp_id] @ result.mesh.xy[gnn_pos]
            stress_ip_rows.append([
                int(result.mesh.element_ids[en]), gp_id + 1, xy_gp[0], xy_gp[1],
                sigma[0, 0], sigma[1, 1], sigma[0, 1], s33, mises,
            ])
            mises_sum += mises
        stress_avg_rows.append([
            int(result.mesh.element_ids[en]),
            float(np.mean(result.mesh.xy[gnn_pos], axis=0)[0]),
            float(np.mean(result.mesh.xy[gnn_pos], axis=0)[1]),
            mises_sum / result.config.ngp,
        ])

    if result.states.delta.shape[0]:
        int_rows = []
        int_lookup = {int(en): idx for idx, en in enumerate(pre.interface.en_pos.tolist())}
        for en in range(result.mesh.tne):
            if result.ele_type[en] != 3:
                continue
            local = int_lookup[en]
            for gp in range(result.config.ngp_int):
                delta_total = np.asarray(result.states.delta[local, gp], dtype=np.float64)
                traction = np.asarray(result.states.trac[local, gp], dtype=np.float64)
                damage_fp = float(result.states.d_int[local, gp])
                if _cohesive_uses_series_failure_plane(result.config):
                    _, delta_interphase_batch, delta_failure_batch = _cohesive_series_split_from_damage(
                        delta_total[None, :],
                        np.asarray([damage_fp], dtype=np.float64),
                        result.config,
                    )
                    delta_interphase = delta_interphase_batch[0]
                    delta_failure = delta_failure_batch[0]
                    stiffness_loss, quads_index = _cohesive_failure_plane_diagnostics(
                        delta_failure[None, :],
                        traction[None, :],
                        result.config,
                    )
                    damage_stiffness = float(stiffness_loss[0])
                    quads = float(quads_index[0])
                else:
                    delta_interphase = np.zeros(2, dtype=np.float64)
                    delta_failure = delta_total.copy()
                    damage_stiffness = damage_fp
                    quads = float("nan")
                int_rows.append([
                    int(result.mesh.element_ids[en]), gp + 1,
                    *delta_total,
                    *traction,
                    *delta_interphase,
                    *delta_failure,
                    damage_fp,
                    damage_fp,
                    damage_stiffness,
                    1.0 - damage_stiffness,
                    quads,
                    float(result.states.kappa_int[local, gp]),
                    float(result.states.damage_driver_int[local, gp]),
                ])
        _write_dataframe_csv(
            pd.DataFrame(
                int_rows,
                columns=[
                    "ElementID", "GPID",
                    "Delta_t", "Delta_n", "Traction_t", "Traction_n",
                    "DeltaInterphase_t", "DeltaInterphase_n",
                    "DeltaFailurePlane_t", "DeltaFailurePlane_n",
                    "Damage", "DamageFailurePlane", "DamageStiffnessLoss",
                    "ResidualStiffness", "QUADSIndex", "Psi_Peak", "F_dam",
                ],
            ),
            stress_dir / f"python_interface_state_{tag}.csv",
        )

    if result.config.write_query_clouds:
        _export_query_clouds(result, pre, output_root)

    gap_rows = _interface_current_normal_gap(
        result.mesh,
        pre,
        u_final,
        float(result.config.alpha_m if result.config.alpha_m is not None else result.config.alpha),
    )
    if gap_rows:
        _write_dataframe_csv(
            pd.DataFrame(gap_rows),
            stress_dir / f"python_interface_current_gap_{tag}.csv",
        )

    _write_dataframe_csv(
        pd.DataFrame(
            stress_ip_rows,
            columns=["ElementID", "IntPoint", "X", "Y", "S11", "S22", "S12", "S33", "Mises"],
        ),
        stress_dir / f"python_stress_ip_{tag}.csv",
    )
    _write_dataframe_csv(
        pd.DataFrame(
            stress_avg_rows, columns=["ElementID", "X", "Y", "Mises_Avg"],
        ),
        stress_dir / f"python_stress_avg_{tag}.csv",
    )

    pd.DataFrame([result.config.to_dict()]).to_json(
        fig_dir / "resolved_run_config.json", orient="records", indent=2
    )

def _save_analysis_plots(result, output_root):
    # Simplified analysis plots
    pass
