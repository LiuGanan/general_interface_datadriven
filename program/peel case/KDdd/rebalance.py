from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .config import RunConfig
from .fe import (
    FEPrecomp,
    MaterialParams,
    add_element_forces,
    compute_bulk_kinematics,
    compute_cohesive_kinematics,
    compute_current_corotational_cohesive_kinematics,
    compute_membrane_kinematics,
    membrane_oracle,
    prepare_coupling,
)
from .mesh import MeshData
from .projectors import (
    ProjectorManager,
    _bulk_pk_response_batch,
    _cohesive_damage_scales_cfg,
)


@dataclass(slots=True)
class FixedDamageRebalanceResult:
    displacement: np.ndarray
    internal_force: np.ndarray
    iterations: int
    residual_l2: float
    converged: bool
    bulk_strong_F: np.ndarray
    bulk_strong_P: np.ndarray
    bulk_weak_F: np.ndarray
    bulk_weak_P: np.ndarray
    cohesive_delta: np.ndarray
    cohesive_traction: np.ndarray
    membrane_F: np.ndarray
    membrane_P: np.ndarray


def _append_element_stiffness(
    row_parts: list[np.ndarray],
    col_parts: list[np.ndarray],
    value_parts: list[np.ndarray],
    edof: np.ndarray,
    element_stiffness: np.ndarray,
) -> None:
    width = int(edof.shape[1])
    row_parts.append(np.repeat(edof, width, axis=1).reshape(-1))
    col_parts.append(np.tile(edof, (1, width)).reshape(-1))
    value_parts.append(np.asarray(element_stiffness, dtype=np.float64).reshape(-1))


def _cohesive_traction_frozen_damage(
    delta: np.ndarray,
    damage: np.ndarray,
    released_mask: np.ndarray,
    cfg: RunConfig,
) -> np.ndarray:
    values = np.asarray(delta, dtype=np.float64).reshape(-1, 2)
    d = np.clip(np.asarray(damage, dtype=np.float64).reshape(-1), 0.0, 1.0)
    released = np.asarray(released_mask, dtype=bool).reshape(-1)
    kt = float(cfg.cohesive_kt_override)
    kn = float(cfg.cohesive_kn_override)
    kp = float(cfg.cohesive_kp_override)
    effective = np.column_stack(
        [
            kt * values[:, 0],
            np.where(values[:, 1] >= 0.0, kn * values[:, 1], kp * values[:, 1]),
        ]
    )
    traction = effective * _cohesive_damage_scales_cfg(values, d, cfg)
    if np.any(released):
        traction[released, 0] = 0.0
        if bool(getattr(cfg, "coh_front_release_keep_compression", True)):
            traction[released, 1] = np.minimum(traction[released, 1], 0.0)
        else:
            traction[released, 1] = 0.0
    return traction.reshape(np.asarray(delta).shape)


def _current_corotational_cohesive_consistent_stiffness(
    mesh: MeshData,
    pre: FEPrecomp,
    displacement: np.ndarray,
    cohesive_bm: np.ndarray,
    cohesive_traction: np.ndarray,
    cohesive_tangent: np.ndarray,
    alpha_m: float,
) -> np.ndarray:
    """Return the material-plus-frame tangent of current cohesive forces."""

    element_count = int(pre.interface.edof.shape[0])
    stiffness = np.zeros((element_count, 8, 8), dtype=np.float64)
    if element_count == 0:
        return stiffness
    u_full = np.asarray(displacement, dtype=np.float64).reshape(-1)
    interpolation_points, _ = np.polynomial.legendre.leggauss(
        pre.interface.vol.shape[1]
    )
    jump_operator = np.asarray(
        [
            [-1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    node_coefficients = np.asarray(
        [
            -(1.0 - float(alpha_m)),
            +(1.0 - float(alpha_m)),
            +float(alpha_m),
            -float(alpha_m),
        ],
        dtype=np.float64,
    )
    rotation_90 = np.asarray(
        [[0.0, -1.0], [1.0, 0.0]],
        dtype=np.float64,
    )

    for local, element_position in enumerate(
        pre.interface.en_pos.tolist()
    ):
        node_positions = mesh.element_node_pos[int(element_position)]
        reference_xy = mesh.xy[node_positions]
        u_element = u_full[pre.interface.edof[int(local)]]
        current_xy = reference_xy + u_element.reshape(4, 2)
        reference_tangent = (
            (1.0 - float(alpha_m)) * (reference_xy[1] - reference_xy[0])
            + float(alpha_m) * (reference_xy[2] - reference_xy[3])
        )
        current_tangent = (
            (1.0 - float(alpha_m)) * (current_xy[1] - current_xy[0])
            + float(alpha_m) * (current_xy[2] - current_xy[3])
        )
        reference_length = float(np.linalg.norm(reference_tangent))
        current_length = float(np.linalg.norm(current_tangent))
        if reference_length <= 1.0e-14 or current_length <= 1.0e-14:
            stiffness[int(local)] = np.einsum(
                "gia,gab,gjb,g->ij",
                cohesive_bm[int(local)],
                cohesive_tangent[int(local)],
                cohesive_bm[int(local)],
                pre.interface.vol[int(local)],
                optimize=True,
            )
            continue

        unit_tangent = current_tangent / current_length
        reference_normal = (
            rotation_90 @ reference_tangent
        ) / reference_length
        orientation = 1.0
        if float(np.dot(rotation_90 @ unit_tangent, reference_normal)) < 0.0:
            orientation = -1.0
        frame_projector = (
            np.eye(2, dtype=np.float64)
            - np.outer(unit_tangent, unit_tangent)
        ) / current_length

        for gp_id, coordinate in enumerate(interpolation_points.tolist()):
            shape_1 = 0.5 * (1.0 - float(coordinate))
            shape_2 = 0.5 * (1.0 + float(coordinate))
            interpolation = np.asarray(
                [
                    [shape_1, 0.0, shape_2, 0.0],
                    [0.0, shape_1, 0.0, shape_2],
                ],
                dtype=np.float64,
            )
            b_value = cohesive_bm[int(local), int(gp_id)]
            traction = cohesive_traction[int(local), int(gp_id)]
            tangent = cohesive_tangent[int(local), int(gp_id)]
            volume = float(pre.interface.vol[int(local), int(gp_id)])
            for local_dof in range(8):
                node = local_dof // 2
                component = local_dof % 2
                direction = np.zeros(2, dtype=np.float64)
                direction[component] = node_coefficients[node]
                tangent_derivative = (
                    orientation * frame_projector @ direction
                )
                normal_derivative = rotation_90 @ tangent_derivative
                rotation_derivative_2d = np.asarray(
                    [
                        tangent_derivative,
                        normal_derivative,
                    ],
                    dtype=np.float64,
                )
                rotation_derivative = np.zeros((8, 8), dtype=np.float64)
                for node_id in range(4):
                    start = 2 * node_id
                    rotation_derivative[
                        start : start + 2,
                        start : start + 2,
                    ] = rotation_derivative_2d
                b_derivative = (
                    interpolation @ jump_operator @ rotation_derivative
                ).T
                opening_derivative = (
                    b_value[local_dof]
                    + b_derivative.T @ u_element
                )
                traction_derivative = tangent @ opening_derivative
                stiffness[int(local), :, local_dof] += volume * (
                    b_derivative @ traction
                    + b_value @ traction_derivative
                )
    return stiffness


def rebalance_fixed_damage_analytic(
    mesh: MeshData,
    pre: FEPrecomp,
    materials: MaterialParams,
    cfg: RunConfig,
    displacement: np.ndarray,
    damage: np.ndarray,
    released_mask: np.ndarray | None = None,
    *,
    max_iterations: int = 20,
    residual_tolerance: float = 1.0e-8,
    tangent_fd_epsilon: float = 1.0e-7,
    line_search_steps: int = 10,
    bulk_data_projector: ProjectorManager | None = None,
    bulk_data_neighbors: int = 32,
    cohesive_data_projector: ProjectorManager | None = None,
    cohesive_data_neighbors: int = 32,
    cohesive_data_damage_weight: float = 1000.0,
) -> FixedDamageRebalanceResult:
    """Re-equilibrate a material-graph state at fixed cohesive damage.

    With no data projectors, the bulk and cohesive stresses come from the
    configured analytic laws.  With KDTree projectors, stresses and local
    tangents are reconstructed from trajectory-centered material-data
    stencils.  Damage is intentionally frozen inside this Newton solve; the
    caller may wrap it in a data-projection/damage outer iteration.
    """
    bulk_projection_mode = str(cfg.bulk_projection_mode).strip().lower()
    if bulk_data_projector is None and bulk_projection_mode != "analytic":
        raise ValueError("Fixed-damage rebalancing requires analytic bulk projection.")
    if bulk_data_projector is not None and bulk_projection_mode != "kdtree":
        raise ValueError(
            "Data-reconstructed fixed-damage rebalancing requires KDTree bulk projection."
        )
    cohesive_projection_mode = str(cfg.coh_projection_mode).strip().lower()
    if (
        cohesive_data_projector is None
        and cohesive_projection_mode != "analytic"
    ):
        raise ValueError(
            "Fixed-damage rebalancing requires analytic cohesive projection."
        )
    if (
        cohesive_data_projector is not None
        and cohesive_projection_mode != "kdtree"
    ):
        raise ValueError(
            "Data-reconstructed fixed-damage rebalancing requires KDTree "
            "cohesive projection."
        )
    cohesive_kinematics = str(cfg.cohesive_kinematics).strip().lower()
    if cohesive_kinematics not in {"reference", "current_corotational"}:
        raise ValueError(
            "Fixed-damage rebalancing supports reference or "
            "current_corotational cohesive kinematics."
        )
    if str(cfg.current_normal_contact_mode).strip().lower() != "off":
        raise ValueError("Fixed-damage rebalancing currently requires contact mode off.")
    if str(getattr(cfg, "cohesive_damage_kinematics", "total_jump")).strip().lower() != "total_jump":
        raise ValueError("Fixed-damage rebalancing currently supports total-jump cohesive damage only.")

    damage_arr = np.asarray(damage, dtype=np.float64)
    if damage_arr.shape != pre.interface.vol.shape:
        raise ValueError("damage must have the interface [element, integration-point] shape.")
    if released_mask is None:
        released_arr = np.zeros_like(damage_arr, dtype=bool)
    else:
        released_arr = np.asarray(released_mask, dtype=bool)
        if released_arr.shape != damage_arr.shape:
            raise ValueError("released_mask must match the damage shape.")

    coupling, _ = prepare_coupling(mesh, cfg, pre.barK_M)
    u_full = np.asarray(displacement, dtype=np.float64).reshape(-1)
    if u_full.size != coupling.ndof_full:
        raise ValueError("displacement has an unexpected number of degrees of freedom.")
    u_reduced = np.zeros(coupling.ndof_eff, dtype=np.float64)
    u_reduced[coupling.rep_eff] = u_full
    ndof = int(coupling.ndof_full)
    eps = max(float(tangent_fd_epsilon), 1.0e-10)
    law = str(cfg.bulk_kdtree_law)
    memb_e = float(cfg.memb_E_mod)
    memb_nu = float(cfg.memb_nu)
    memb_mu = memb_e / (2.0 * (1.0 + memb_nu))
    memb_lam = memb_e * memb_nu / ((1.0 + memb_nu) * (1.0 - 2.0 * memb_nu))
    freeze_local_charts = bool(
        getattr(cfg, "kdtree_rebalance_freeze_local_charts", True)
    )
    bulk_chart_indices: dict[str, np.ndarray | None] = {}
    cohesive_chart_indices: np.ndarray | None = None

    def evaluate(
        current_reduced: np.ndarray,
        with_tangent: bool,
    ) -> tuple[np.ndarray, np.ndarray, sp.csc_matrix | None, tuple[np.ndarray, ...]]:
        nonlocal cohesive_chart_indices
        current_full = np.asarray(coupling.T_cpl @ current_reduced, dtype=np.float64).reshape(-1)
        internal = np.zeros(ndof, dtype=np.float64)
        row_parts: list[np.ndarray] = []
        col_parts: list[np.ndarray] = []
        value_parts: list[np.ndarray] = []
        bulk_fields: list[np.ndarray] = []

        bulk_specs = (
            (
                "strong",
                pre.bulk_strong,
                float(cfg.E_mod if cfg.E_mod_strong is None else cfg.E_mod_strong),
                float(cfg.nu if cfg.nu_strong is None else cfg.nu_strong),
            ),
            (
                "weak",
                pre.bulk_weak,
                float(cfg.E_mod if cfg.E_mod_weak is None else cfg.E_mod_weak),
                float(cfg.nu if cfg.nu_weak is None else cfg.nu_weak),
            ),
        )
        for side, bulk, e_mod, nu in bulk_specs:
            f_value = compute_bulk_kinematics(
                current_full[bulk.edof] + bulk.xy_elem,
                bulk,
            )
            flat_f = f_value.reshape(-1, 4)
            data_tangent = None
            if bulk_data_projector is None:
                p_value = _bulk_pk_response_batch(
                    flat_f,
                    e_mod,
                    nu,
                    law,
                ).reshape(f_value.shape)
            else:
                if freeze_local_charts and side not in bulk_chart_indices:
                    bulk_chart_indices[side] = (
                        bulk_data_projector.select_bulk_local_chart_indices(
                            flat_f,
                            side,
                        )
                    )
                flat_p, data_tangent = (
                    bulk_data_projector.predict_bulk_local_affine(
                        flat_f,
                        side,
                        neighbors=int(bulk_data_neighbors),
                        chart_indices=(
                            bulk_chart_indices.get(side)
                            if freeze_local_charts
                            else None
                        ),
                    )
                )
                p_value = flat_p.reshape(f_value.shape)
            bulk_fields.extend([f_value, p_value])
            element_force = np.sum(
                np.einsum("egik,egk->egi", bulk.Bm, p_value)
                * bulk.vol[..., None],
                axis=1,
            )
            add_element_forces(internal, bulk.edof, element_force)
            if with_tangent:
                if data_tangent is None:
                    tangent = np.empty(f_value.shape + (4,), dtype=np.float64)
                    for component in range(4):
                        plus = flat_f.copy()
                        minus = flat_f.copy()
                        plus[:, component] += eps
                        minus[:, component] -= eps
                        tangent[..., :, component] = (
                            (
                                _bulk_pk_response_batch(plus, e_mod, nu, law)
                                - _bulk_pk_response_batch(minus, e_mod, nu, law)
                            )
                            / (2.0 * eps)
                        ).reshape(f_value.shape)
                else:
                    tangent = data_tangent.reshape(f_value.shape + (4,))
                element_stiffness = np.einsum(
                    "egia,egab,egjb,eg->eij",
                    bulk.Bm,
                    tangent,
                    bulk.Bm,
                    bulk.vol,
                    optimize=True,
                )
                _append_element_stiffness(
                    row_parts,
                    col_parts,
                    value_parts,
                    bulk.edof,
                    element_stiffness,
                )

        if cohesive_kinematics == "current_corotational":
            delta, cohesive_bm, cohesive_vol = (
                compute_current_corotational_cohesive_kinematics(
                    mesh,
                    pre.interface,
                    current_full,
                    float(cfg.alpha_m),
                )
            )
        else:
            delta = compute_cohesive_kinematics(
                current_full[pre.interface.edof],
                pre.interface,
            )
            cohesive_bm = pre.interface.Bm_coh
            cohesive_vol = pre.interface.vol
        data_cohesive_tangent = None
        if cohesive_data_projector is None:
            traction = _cohesive_traction_frozen_damage(
                delta,
                damage_arr,
                released_arr,
                cfg,
            )
        else:
            cohesive_response_mode = str(
                getattr(
                    cfg,
                    "kdtree_rebalance_cohesive_response_mode",
                    "local_regression",
                )
            ).strip().lower()
            if cohesive_response_mode == "frozen_secant_data":
                flat_traction, data_cohesive_tangent = (
                    cohesive_data_projector
                    .predict_cohesive_frozen_secant_from_data(
                        delta.reshape(-1, 2),
                        damage_arr.reshape(-1),
                    )
                )
            elif cohesive_response_mode == "local_regression":
                if freeze_local_charts and cohesive_chart_indices is None:
                    cohesive_chart_indices = (
                        cohesive_data_projector
                        .select_cohesive_local_chart_indices(
                            delta.reshape(-1, 2),
                            damage_arr.reshape(-1),
                            damage_weight=float(cohesive_data_damage_weight),
                        )
                    )
                flat_traction, data_cohesive_tangent = (
                    cohesive_data_projector.predict_cohesive_local_affine(
                        delta.reshape(-1, 2),
                        damage_arr.reshape(-1),
                        neighbors=int(cohesive_data_neighbors),
                        damage_weight=float(cohesive_data_damage_weight),
                        chart_indices=(
                            cohesive_chart_indices
                            if freeze_local_charts
                            else None
                        ),
                    )
                )
            else:
                raise ValueError(
                    "Unsupported kdtree_rebalance_cohesive_response_mode="
                    f"{cohesive_response_mode!r}."
                )
            traction = flat_traction.reshape(delta.shape)
            if np.any(released_arr):
                traction[released_arr, 0] = 0.0
                if bool(
                    getattr(cfg, "coh_front_release_keep_compression", True)
                ):
                    traction[released_arr, 1] = np.minimum(
                        traction[released_arr, 1], 0.0
                    )
                else:
                    traction[released_arr, 1] = 0.0
        cohesive_force = np.sum(
            np.einsum("egik,egk->egi", cohesive_bm, traction)
            * cohesive_vol[..., None],
            axis=1,
        )
        add_element_forces(internal, pre.interface.edof, cohesive_force)
        if with_tangent:
            if data_cohesive_tangent is None:
                cohesive_tangent = np.empty(delta.shape + (2,), dtype=np.float64)
                flat_delta = delta.reshape(-1, 2)
                for component in range(2):
                    plus = flat_delta.copy()
                    minus = flat_delta.copy()
                    plus[:, component] += eps
                    minus[:, component] -= eps
                    plus_traction = _cohesive_traction_frozen_damage(
                        plus.reshape(delta.shape), damage_arr, released_arr, cfg
                    )
                    minus_traction = _cohesive_traction_frozen_damage(
                        minus.reshape(delta.shape), damage_arr, released_arr, cfg
                    )
                    cohesive_tangent[..., :, component] = (
                        plus_traction - minus_traction
                    ) / (2.0 * eps)
            else:
                cohesive_tangent = data_cohesive_tangent.reshape(
                    delta.shape + (2,)
                )
                if np.any(released_arr):
                    cohesive_tangent[released_arr] = 0.0
            if cohesive_kinematics == "current_corotational":
                cohesive_stiffness = (
                    _current_corotational_cohesive_consistent_stiffness(
                        mesh,
                        pre,
                        current_full,
                        cohesive_bm,
                        traction,
                        cohesive_tangent,
                        float(cfg.alpha_m),
                    )
                )
            else:
                cohesive_stiffness = np.einsum(
                    "egia,egab,egjb,eg->eij",
                    cohesive_bm,
                    cohesive_tangent,
                    cohesive_bm,
                    cohesive_vol,
                    optimize=True,
                )
            _append_element_stiffness(
                row_parts,
                col_parts,
                value_parts,
                pre.interface.edof,
                cohesive_stiffness,
            )

        membrane_f = np.asarray(pre.interface.F_ref_local, dtype=np.float64).copy()
        membrane_p = np.zeros_like(membrane_f)
        if bool(cfg.membrane_enabled) and pre.interface.edof.shape[0]:
            _, membrane_f = compute_membrane_kinematics(
                current_full[pre.interface.edof] + pre.interface.xy_elem,
                pre.interface,
            )
            membrane_f[..., [1, 3]] = 0.0
            active_f = membrane_f[..., [0, 2]]
            active_p = membrane_oracle(active_f, memb_mu, memb_lam)
            membrane_p[..., [0, 2]] = active_p

            p_local_total = membrane_p + materials.P_res_memb[None, None, :]
            p_global = np.einsum(
                "egab,egb->ega",
                np.transpose(pre.interface.mat_gtol, (0, 1, 3, 2)),
                p_local_total,
            )
            membrane_force = np.sum(
                np.einsum("egik,egk->egi", pre.interface.Bm_m, p_global)
                * pre.interface.vol[..., None],
                axis=1,
            )
            add_element_forces(internal, pre.interface.edof, membrane_force)

            if with_tangent:
                tangent_local = np.zeros(membrane_f.shape + (4,), dtype=np.float64)
                flat_active_f = active_f.reshape(-1, 2)
                for component, full_component in enumerate((0, 2)):
                    plus = flat_active_f.copy()
                    minus = flat_active_f.copy()
                    plus[:, component] += eps
                    minus[:, component] -= eps
                    derivative = (
                        membrane_oracle(plus, memb_mu, memb_lam)
                        - membrane_oracle(minus, memb_mu, memb_lam)
                    ) / (2.0 * eps)
                    derivative = derivative.reshape(active_f.shape)
                    tangent_local[..., 0, full_component] = derivative[..., 0]
                    tangent_local[..., 2, full_component] = derivative[..., 1]

                tangent_global = np.einsum(
                    "egia,egij,egjb->egab",
                    pre.interface.mat_gtol,
                    tangent_local,
                    pre.interface.mat_gtol,
                    optimize=True,
                )
                membrane_stiffness = np.einsum(
                    "egia,egab,egjb,eg->eij",
                    pre.interface.Bm_m,
                    tangent_global,
                    pre.interface.Bm_m,
                    pre.interface.vol,
                    optimize=True,
                )
                _append_element_stiffness(
                    row_parts,
                    col_parts,
                    value_parts,
                    pre.interface.edof,
                    membrane_stiffness,
                )

        reduced_internal = np.asarray(
            coupling.T_cpl.T @ internal,
            dtype=np.float64,
        ).reshape(-1)
        stiffness = None
        if with_tangent:
            full_stiffness = sp.coo_matrix(
                (
                    np.concatenate(value_parts),
                    (np.concatenate(row_parts), np.concatenate(col_parts)),
                ),
                shape=(ndof, ndof),
            ).tocsc()
            stiffness = (coupling.T_cpl.T @ full_stiffness @ coupling.T_cpl).tocsc()
        return (
            reduced_internal,
            internal,
            stiffness,
            (*bulk_fields, delta, traction, membrane_f, membrane_p),
        )

    converged = False
    iterations = 0
    residual_norm = float("inf")
    for iteration in range(1, max(int(max_iterations), 1) + 1):
        reduced_internal, _, stiffness, _ = evaluate(u_reduced, True)
        residual = reduced_internal[coupling.fmu]
        residual_norm = float(np.linalg.norm(residual))
        iterations = iteration - 1
        if residual_norm <= float(residual_tolerance):
            converged = True
            break
        if stiffness is None:
            break
        free_stiffness = stiffness[coupling.fmu][:, coupling.fmu]
        increment = spla.spsolve(free_stiffness, -residual)
        accepted = False
        step_length = 1.0
        for _ in range(max(int(line_search_steps), 1)):
            trial = u_reduced.copy()
            trial[coupling.fmu] += step_length * increment
            trial_residual, _, _, _ = evaluate(trial, False)
            trial_norm = float(np.linalg.norm(trial_residual[coupling.fmu]))
            if np.isfinite(trial_norm) and trial_norm < residual_norm:
                u_reduced = trial
                accepted = True
                iterations = iteration
                break
            step_length *= 0.5
        if not accepted:
            break

    reduced_internal, internal, _, fields = evaluate(u_reduced, False)
    residual_norm = float(np.linalg.norm(reduced_internal[coupling.fmu]))
    converged = bool(residual_norm <= float(residual_tolerance))
    final_full = np.asarray(coupling.T_cpl @ u_reduced, dtype=np.float64).reshape(-1)
    f_s, p_s, f_w, p_w, delta, traction, membrane_f, membrane_p = fields
    return FixedDamageRebalanceResult(
        displacement=final_full,
        internal_force=internal,
        iterations=int(iterations),
        residual_l2=residual_norm,
        converged=converged,
        bulk_strong_F=f_s,
        bulk_strong_P=p_s,
        bulk_weak_F=f_w,
        bulk_weak_P=p_w,
        cohesive_delta=delta,
        cohesive_traction=traction,
        membrane_F=membrane_f,
        membrane_P=membrane_p,
    )
