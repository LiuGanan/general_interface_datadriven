from __future__ import annotations

import json
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class RunConfig:
    """Runtime configuration for the MEDD solver (KDTree Clean Version)."""

    # Files and mesh
    source_root: Path
    filename: str = "Square_interface"
    sc: float = 1.0

    # Case Selection
    # Case: damage_memb | damage_no_memb | nodamage_memb | nodamage_no_memb
    case: str = "damage_memb"

    # Material and time stepping
    E_mod: float = 1000.0
    nu: float = 0.3
    E_mod_strong: float | None = None
    nu_strong: float | None = None
    E_mod_weak: float | None = None
    nu_weak: float | None = None
    memb_E_mod: float = 166.0
    memb_nu: float = 0.3
    memb_prestretch: float = 1.0
    T: float = 1.0
    nTs: int = 10
    BD: float = 0.05
    load_path: str = "monotonic"
    load_path_leg_steps: int | None = None
    load_path_factors: list[float] | str | None = None
    load_path_keypoints: list[float] | str | None = None
    ngp: int = 4
    ngp_int: int = 2

    # MEDD weights
    alpha: float = 0.8
    alpha_m: float | None = None
    beta_c: float = 0.8

    # Reference moduli and iteration control
    Safe_Modulus_bulk: float = 3500.0
    Safe_Modulus_bulk_strong: float | None = None
    Safe_Modulus_bulk_weak: float | None = None
    bulk_metric_mode: str = "full_f"
    bulk_metric_skew_factor: float = 1.0
    Safe_Modulus_memb: float = 15.0
    Safe_Modulus_Coh: float = 1.2e5
    Safe_Modulus_Coh_t: float | None = 1.2e5
    Safe_Modulus_Coh_n: float | None = 1.2e5
    cohesive_kref_mode: str = "scalar"
    interface_bending_modulus_t: float = 0.0
    interface_bending_modulus_n: float = 0.0
    maxIter: int = 300
    tol: float = 1.0e-6
    engineering_convergence: bool = True
    max_local_error_convergence_tol: float | None = None
    analytic_projection_max_iter: int = 12
    analytic_projection_tol: float = 1.0e-10
    analytic_projection_fd_eps: float = 1.0e-6
    analytic_projection_line_search_steps: int = 8
    analytic_distance_convergence_tol: float = 1.0e-10
    analytic_global_acceleration: str = "off"
    analytic_aitken_omega_initial: float = 1.0
    analytic_aitken_omega_min: float = 0.1
    analytic_aitken_omega_max: float = 1.8
    memb_mode: str = "kdtree"
    membrane_tangent_projector_enabled: bool = False
    y_coupling_mode: str = "exact"
    coupling_rp_x: float | None = None
    loading_mode: str = "x_right"
    peel_grip_ux_mode: str = "fixed"
    bulk_stiffness_kinematics: str = "reference"
    bulk_stiffness_current_blend: float = 1.0

    # Cohesive damage
    coh_damage_mode: str = "data_driven"
    coh_damage_law: str = "energy"
    coh_damage_Y0: float = 5.0e5
    coh_damage_b: float = 1.6
    coh_bilinear_tmax: float = 10.0
    coh_bilinear_Gc: float = 0.125
    coh_damage_quantize: bool = True
    coh_damage_grid_n: int = 301
    coh_damage_use_projected_delta: bool = True
    coh_projected_state_consistency_mode: str = "off"
    coh_damage_increment_cap: float | None = None
    coh_damage_increment_cap_high_damage: float | None = None
    coh_damage_increment_cap_high_damage_min: float = 1.0
    damage_eps: float = 1.0e-12
    damage_in_compression: bool = False
    coh_history_data_path: str | None = None
    coh_history_database_source: str = "generated"
    coh_history_query_traction_mode: str = "dd_trial"
    coh_history_slice_mode: str = "ceil"
    coh_history_slice_window_radius: int = 1
    coh_history_slice_window_damage_weight: float | None = None
    coh_history_query_use_actual_old_damage: bool = False
    coh_history_query_k: int = 128
    coh_damage_query_k: int = 1
    coh_damage_query_k_high_damage: int | None = None
    coh_damage_query_k_high_damage_min: float = 1.0
    coh_knn_damage_aggregation: str = "weighted"
    coh_knn_damage_aggregation_high_damage: str | None = None
    coh_knn_damage_aggregation_high_damage_min: float = 1.0
    coh_history_max_query_k: int = 4096
    coh_history_damage_weight: float = 0.02
    coh_projected_damage_metric_weight: float = 0.0
    coh_projected_drive_metric_weight: float = 0.0
    coh_projected_history_delta_metric_weight: float = 0.0
    coh_knn_damage_gate_threshold: float = 0.55
    coh_knn_damage_gate_width: float = 0.05
    cohesive_kt_override: float = 21000.0
    cohesive_kn_override: float = 273500.0
    cohesive_kp_override: float = 273500.0
    current_normal_penalty_k: float = 0.0
    current_normal_gap_tol: float = 1.0e-8
    current_normal_contact_mode: str = "off"
    current_normal_contact_gain: float = 1.0
    current_normal_contact_endpoint_weight: float = 0.5
    cohesive_kinematics: str = "reference"
    cohesive_frame_update: str = "load_step"
    cohesive_damage_metric_mode: str = "fixed"
    cohesive_damage_metric_update: str = "load_step"
    cohesive_damage_metric_floor: float = 1.0e-6
    coh_front_release_enabled: bool = False
    coh_front_release_mode: str = "threshold"
    coh_front_release_criterion: str = "damage"
    coh_front_release_damage_threshold: float = 0.99
    coh_front_release_remaining_energy_ratio: float = 0.05
    coh_front_release_traction_ratio: float | None = None
    coh_front_release_buffer: float = 0.0
    coh_front_release_keep_compression: bool = True
    coh_front_release_reference_stiffness_factor: float = 1.0e-6
    coh_front_release_continuous_update: str = "iteration"
    coh_front_release_max_new_gp_per_step: int | None = None

    # TAST / engineering post-processing
    tast_adhesive_thickness: float | None = None
    tast_width: float | None = None
    tast_out_of_plane_thickness: float = 1.0
    tast_force_divisor: float = 2.0
    tast_overlap_length: float | None = None
    tast_rigid_adherends: bool = False
    initial_crack_length: float = 0.0
    crack_damage_threshold: float = 0.5
    crack_traction_threshold_ratio: float | None = None
    crack_traction_reference: float | None = None
    crack_axis: str = "x"
    crack_front_mode: str = "left"

    # KDTree database sampling
    bulk_update_mode: str = "projected_pair"
    bulk_projection_mode: str = "kdtree"
    coh_projection_mode: str = "kdtree"
    coh_kdtree_mode: str = "history_slice"
    bulk_kdtree_state_policy: str = "full_state"
    bulk_kdtree_f_relaxation: float = 1.0
    bulk_query_k: int = 1
    memb_query_k: int = 1
    bulk_kdtree_law: str = "neo_hookean"
    bulk_db_points_per_axis: int = 30
    bulk_db_diag_min: float = 1.0e-4
    bulk_db_diag_max: float = 2.0
    bulk_db_shear_min: float = -1.0
    bulk_db_shear_max: float = 1.0
    bulk_data_path: str | None = None
    bulk_data_path_strong: str | None = None
    bulk_data_path_weak: str | None = None
    kdtree_query_eps: float = 0.0
    kdtree_cache_tol: float = 0.0
    idx_change_fraction_tol: float = 0.0

    coh_db_dt_points: int = 120
    coh_db_dn_points: int = 100
    coh_db_dt_min: float = -0.03
    coh_db_dt_max: float = 0.03
    coh_db_dn_min: float = -0.01
    coh_db_dn_max: float = 0.05
    coh_db_dn_refine_enabled: bool = True
    coh_db_dn_refine_half_width: float = 0.003
    coh_db_dn_refine_points: int = 121
    coh_db_dn_extra_refine_enabled: bool = False
    coh_db_dn_extra_refine_min: float = 0.04
    coh_db_dn_extra_refine_max: float = 0.10
    coh_db_dn_extra_refine_points: int = 81
    coh_db_d0_refine_enabled: bool = False
    coh_db_d0_dt_min: float = -0.006
    coh_db_d0_dt_max: float = 0.006
    coh_db_d0_dt_points: int = 241
    coh_db_d0_dn_min: float = 0.0
    coh_db_d0_dn_max: float = 0.006
    coh_db_d0_dn_points: int = 241
    coh_db_local_refine_enabled: bool = False
    coh_db_local_refine_dt_min: float = -0.03
    coh_db_local_refine_dt_max: float = 0.03
    coh_db_local_refine_dt_points: int = 61
    coh_db_local_refine_dn_min: float = 0.04
    coh_db_local_refine_dn_max: float = 0.08
    coh_db_local_refine_dn_points: int = 61
    coh_db_local_refine_old_damage_min: float = 0.0
    coh_db_local_refine_old_damage_max: float = 1.0

    memb_db_f11_points: int = 30
    memb_db_f21_points: int = 30
    memb_db_f11_min: float = 1.0e-4
    memb_db_f11_max: float = 2.0
    memb_db_f21_min: float = -1.0
    memb_db_f21_max: float = 1.0
    kdtree_leafsize: int = 32
    kdtree_workers: int = 1

    # Output and plots
    enable_plots: bool = True
    save_plots: bool = True
    plot_every: int = 1
    figure_dpi: int = 140
    write_outputs: bool = True
    write_query_clouds: bool = False
    show_progress: bool = True
    output_prefix: str = ""
    reference_inp: str | None = None
    reference_odb: str | None = None
    abaqus_thickness_mode: str = "remove_initial"
    calibration_tag: str = ""
    projector_merge_bulk: bool = True
    trace_interface_elements: list[int] | str | None = None
    trace_output_path: str | None = None

    # Internal resolved flags (derived from 'case')
    damage_enabled: bool = True
    membrane_enabled: bool = True

    # Bulk Strong/Weak (Keep distinction)
    bulk_model_name: str | None = None
    bulk_model_name_strong: str | None = None
    bulk_model_name_weak: str | None = None
    int_model_name: str | None = None
    membrane_model_name: str | None = None

    def resolved(self) -> "RunConfig":
        """Return a normalized and validated configuration copy."""
        resolved = RunConfig(**self.to_dict())

        resolved.source_root = Path(resolved.source_root).expanduser().resolve()
        resolved.case = str(resolved.case).lower()

        if resolved.Safe_Modulus_Coh_t is None:
            resolved.Safe_Modulus_Coh_t = resolved.Safe_Modulus_Coh
        if resolved.Safe_Modulus_Coh_n is None:
            resolved.Safe_Modulus_Coh_n = resolved.Safe_Modulus_Coh

        if resolved.load_path_factors is not None:
            factors_raw = resolved.load_path_factors
            if isinstance(factors_raw, str):
                factors = [
                    float(token)
                    for token in factors_raw.replace(";", ",").replace(" ", ",").split(",")
                    if token
                ]
            else:
                factors = [float(value) for value in factors_raw]
            if len(factors) < 2:
                raise ValueError("load_path_factors must contain at least two values.")
            if abs(factors[0]) > 1.0e-14:
                raise ValueError("load_path_factors must start from 0.0.")
            resolved.load_path_factors = factors
            resolved.nTs = len(factors) - 1

        if resolved.load_path_keypoints is not None and resolved.load_path_factors is None:
            kp_raw = resolved.load_path_keypoints
            if isinstance(kp_raw, str):
                kps = [
                    float(token)
                    for token in kp_raw.replace(";", ",").replace(" ", ",").split(",")
                    if token
                ]
            else:
                kps = [float(value) for value in kp_raw]
            if len(kps) < 2:
                raise ValueError("load_path_keypoints must contain at least two values.")
            if abs(kps[0]) > 1.0e-14:
                raise ValueError("load_path_keypoints must start from 0.0.")
            resolved.load_path_keypoints = kps
            # Pin leg_steps to nTs (or explicit override) BEFORE we update nTs to total steps,
            # so _build_load_factors sees the right per-leg count.
            leg_steps = int(resolved.load_path_leg_steps or resolved.nTs)
            resolved.load_path_leg_steps = leg_steps
            resolved.nTs = (len(kps) - 1) * leg_steps

        if resolved.trace_interface_elements is not None:
            trace_raw = resolved.trace_interface_elements
            if isinstance(trace_raw, str):
                trace_values = [
                    int(token)
                    for token in trace_raw.replace(";", ",").replace(" ", ",").split(",")
                    if token
                ]
            else:
                trace_values = [int(value) for value in trace_raw]
            resolved.trace_interface_elements = trace_values

        resolved.load_path = str(resolved.load_path).lower()
        resolved.current_normal_contact_mode = str(resolved.current_normal_contact_mode).lower()
        resolved.coh_history_query_traction_mode = str(
            resolved.coh_history_query_traction_mode
        ).strip().lower()
        if resolved.coh_history_query_traction_mode in {
            "legacy",
            "constitutive",
            "legacy_physical",
        }:
            resolved.coh_history_query_traction_mode = "legacy_constitutive"
        elif resolved.coh_history_query_traction_mode in {"dd", "trial", "dual_trial"}:
            resolved.coh_history_query_traction_mode = "dd_trial"
        if resolved.coh_history_query_traction_mode not in {"dd_trial", "legacy_constitutive"}:
            raise ValueError(
                "coh_history_query_traction_mode must be one of: dd_trial, legacy_constitutive."
            )
        resolved.cohesive_kinematics = str(resolved.cohesive_kinematics).strip().lower()
        if resolved.cohesive_kinematics in {"ref", "initial", "reference_frame"}:
            resolved.cohesive_kinematics = "reference"
        elif resolved.cohesive_kinematics in {
            "current",
            "corotational",
            "co_rotational",
            "current_corotational",
            "updated",
        }:
            resolved.cohesive_kinematics = "current_corotational"
        if resolved.cohesive_kinematics not in {"reference", "current_corotational"}:
            raise ValueError("cohesive_kinematics must be one of: reference, current_corotational.")
        resolved.cohesive_frame_update = str(resolved.cohesive_frame_update).strip().lower()
        if resolved.cohesive_frame_update in {"step", "load", "lagged", "loadstep"}:
            resolved.cohesive_frame_update = "load_step"
        elif resolved.cohesive_frame_update in {"iter", "updated", "fully_updated"}:
            resolved.cohesive_frame_update = "iteration"
        if resolved.cohesive_frame_update not in {"load_step", "iteration"}:
            raise ValueError("cohesive_frame_update must be one of: load_step, iteration.")
        resolved.cohesive_damage_metric_mode = str(
            resolved.cohesive_damage_metric_mode
        ).strip().lower()
        if resolved.cohesive_damage_metric_mode in {"off", "none", "constant"}:
            resolved.cohesive_damage_metric_mode = "fixed"
        elif resolved.cohesive_damage_metric_mode in {
            "damage",
            "degraded",
            "damage_weighted",
            "secant",
        }:
            resolved.cohesive_damage_metric_mode = "damage_secant"
        elif resolved.cohesive_damage_metric_mode in {
            "tangent",
            "softening_tangent",
            "bilinear_tangent",
        }:
            resolved.cohesive_damage_metric_mode = "bilinear_tangent"
        if resolved.cohesive_damage_metric_mode not in {
            "fixed",
            "damage_secant",
            "bilinear_tangent",
        }:
            raise ValueError(
                "cohesive_damage_metric_mode must be one of: fixed, damage_secant, bilinear_tangent."
            )
        resolved.cohesive_damage_metric_update = str(
            resolved.cohesive_damage_metric_update
        ).strip().lower()
        if resolved.cohesive_damage_metric_update in {"step", "load", "loadstep"}:
            resolved.cohesive_damage_metric_update = "load_step"
        elif resolved.cohesive_damage_metric_update in {"iter", "updated"}:
            resolved.cohesive_damage_metric_update = "iteration"
        if resolved.cohesive_damage_metric_update not in {"load_step", "iteration"}:
            raise ValueError(
                "cohesive_damage_metric_update must be one of: load_step, iteration."
            )
        resolved.cohesive_damage_metric_floor = float(
            resolved.cohesive_damage_metric_floor
        )
        if not (0.0 < resolved.cohesive_damage_metric_floor <= 1.0):
            raise ValueError("cohesive_damage_metric_floor must be in (0, 1].")
        resolved.y_coupling_mode = str(resolved.y_coupling_mode).lower()
        resolved.loading_mode = str(resolved.loading_mode).lower()
        resolved.peel_grip_ux_mode = str(resolved.peel_grip_ux_mode).lower()
        if resolved.alpha_m is None:
            resolved.alpha_m = float(resolved.alpha)
        if resolved.y_coupling_mode in {"none", "free", "off"}:
            resolved.y_coupling_mode = "off"
        elif resolved.y_coupling_mode in {"off_center_pins", "off_stable"}:
            resolved.y_coupling_mode = "off_center_pins"
        elif resolved.y_coupling_mode in {"sides_y_fixed", "sides_y_pin", "lateral_y_fixed"}:
            resolved.y_coupling_mode = "sides_y_fixed"
        elif resolved.y_coupling_mode in {"left_y_fixed", "left_y_pin", "left_y"}:
            resolved.y_coupling_mode = "left_y_fixed"
        elif resolved.y_coupling_mode in {"both_y_fixed", "top_bottom_y_fixed", "horiz_edges_y_fixed"}:
            resolved.y_coupling_mode = "both_y_fixed"
        elif resolved.y_coupling_mode in {"abaqus_top_only", "top_kc_bottom_pin", "top_only"}:
            resolved.y_coupling_mode = "abaqus_top_only"
        elif resolved.y_coupling_mode in {"abaqus_rp", "rp_kinematic", "abaqus_far_rp"}:
            resolved.y_coupling_mode = "abaqus_rp"
        elif resolved.y_coupling_mode in {"bottom_clamped", "bottom_fixed", "paper_bottom_fixed", "paper_clamped"}:
            resolved.y_coupling_mode = "bottom_clamped"
        elif resolved.y_coupling_mode != "exact":
            raise ValueError("y_coupling_mode must be one of: exact, off, off_center_pins, sides_y_fixed, left_y_fixed, both_y_fixed, abaqus_top_only, abaqus_rp, bottom_clamped.")
        resolved.crack_axis = str(resolved.crack_axis).lower()
        if resolved.crack_axis not in {"x", "y", "arclength", "s"}:
            raise ValueError("crack_axis must be one of: x, y, arclength.")
        if resolved.crack_axis == "s":
            resolved.crack_axis = "arclength"
        resolved.crack_front_mode = str(resolved.crack_front_mode).lower()
        if resolved.crack_front_mode in {"both_ends", "two_sided", "double", "symmetric"}:
            resolved.crack_front_mode = "both"
        if resolved.crack_front_mode in {"tast", "tast_two_interface", "tast_interfaces"}:
            resolved.crack_front_mode = "tast"
        if resolved.crack_front_mode not in {"left", "right", "both", "tast"}:
            raise ValueError("crack_front_mode must be one of: left, right, both, tast.")
        resolved.coh_front_release_damage_threshold = float(resolved.coh_front_release_damage_threshold)
        resolved.coh_front_release_criterion = str(resolved.coh_front_release_criterion).strip().lower()
        if resolved.coh_front_release_criterion in {"d", "damage_threshold"}:
            resolved.coh_front_release_criterion = "damage"
        elif resolved.coh_front_release_criterion in {"energy", "remaining_energy", "energy_remaining"}:
            resolved.coh_front_release_criterion = "remaining_energy"
        if resolved.coh_front_release_criterion not in {"damage", "remaining_energy"}:
            raise ValueError(
                "coh_front_release_criterion must be one of: damage, remaining_energy."
            )
        resolved.coh_front_release_remaining_energy_ratio = float(
            resolved.coh_front_release_remaining_energy_ratio
        )
        if not (0.0 <= resolved.coh_front_release_remaining_energy_ratio <= 1.0):
            raise ValueError("coh_front_release_remaining_energy_ratio must be in [0, 1].")
        resolved.coh_front_release_mode = str(resolved.coh_front_release_mode).strip().lower()
        if resolved.coh_front_release_mode in {"hard", "cut", "binary"}:
            resolved.coh_front_release_mode = "threshold"
        elif resolved.coh_front_release_mode in {"smooth", "damage", "degrade", "degradation"}:
            resolved.coh_front_release_mode = "continuous"
        if resolved.coh_front_release_mode not in {"threshold", "continuous"}:
            raise ValueError("coh_front_release_mode must be one of: threshold, continuous.")
        resolved.coh_front_release_continuous_update = str(
            resolved.coh_front_release_continuous_update
        ).strip().lower()
        if resolved.coh_front_release_continuous_update in {"step", "load", "loadstep"}:
            resolved.coh_front_release_continuous_update = "load_step"
        if resolved.coh_front_release_continuous_update not in {"iteration", "load_step"}:
            raise ValueError(
                "coh_front_release_continuous_update must be one of: iteration, load_step."
            )
        if not (0.0 <= resolved.coh_front_release_damage_threshold <= 1.0):
            raise ValueError("coh_front_release_damage_threshold must be in [0, 1].")
        if resolved.coh_front_release_max_new_gp_per_step is not None:
            resolved.coh_front_release_max_new_gp_per_step = int(
                resolved.coh_front_release_max_new_gp_per_step
            )
            if resolved.coh_front_release_max_new_gp_per_step <= 0:
                raise ValueError("coh_front_release_max_new_gp_per_step must be positive.")
        if resolved.coh_front_release_traction_ratio is not None:
            resolved.coh_front_release_traction_ratio = float(resolved.coh_front_release_traction_ratio)
            if resolved.coh_front_release_traction_ratio < 0.0:
                raise ValueError("coh_front_release_traction_ratio must be non-negative when provided.")
        resolved.coh_front_release_buffer = float(resolved.coh_front_release_buffer)
        if resolved.coh_front_release_buffer < 0.0:
            raise ValueError("coh_front_release_buffer must be non-negative.")
        resolved.coh_front_release_reference_stiffness_factor = float(
            resolved.coh_front_release_reference_stiffness_factor
        )
        if not (0.0 <= resolved.coh_front_release_reference_stiffness_factor <= 1.0):
            raise ValueError("coh_front_release_reference_stiffness_factor must be in [0, 1].")
        if resolved.crack_traction_threshold_ratio is not None:
            resolved.crack_traction_threshold_ratio = float(resolved.crack_traction_threshold_ratio)
            if resolved.crack_traction_threshold_ratio < 0.0:
                raise ValueError("crack_traction_threshold_ratio must be non-negative when provided.")
        if resolved.crack_traction_reference is not None:
            resolved.crack_traction_reference = float(resolved.crack_traction_reference)
            if resolved.crack_traction_reference <= 0.0:
                raise ValueError("crack_traction_reference must be positive when provided.")
        if resolved.loading_mode in {"x", "x_right", "right_x", "horizontal"}:
            resolved.loading_mode = "x_right"
        elif resolved.loading_mode in {"y", "y_top", "top_y", "vertical", "paper"}:
            resolved.loading_mode = "y_top"
        elif resolved.loading_mode in {"x_tast_shear", "tast", "tast_shear", "grip_shear"}:
            resolved.loading_mode = "x_tast_shear"
        elif resolved.loading_mode in {"y_peel", "peel", "peel_y", "ninety_peel", "90_peel", "90deg_peel"}:
            resolved.loading_mode = "y_peel"
        else:
            raise ValueError("loading_mode must be one of: x_right, y_top, x_tast_shear, y_peel.")
        if resolved.peel_grip_ux_mode in {"fixed", "clamped", "fixed_x"}:
            resolved.peel_grip_ux_mode = "fixed"
        elif resolved.peel_grip_ux_mode in {"free_master", "master", "master_pin", "coupled_y"}:
            resolved.peel_grip_ux_mode = "free_master"
        elif resolved.peel_grip_ux_mode in {"roller", "free", "free_x"}:
            resolved.peel_grip_ux_mode = "roller"
        else:
            raise ValueError("peel_grip_ux_mode must be one of: fixed, free_master, roller.")
        if resolved.load_path_leg_steps is not None and int(resolved.load_path_leg_steps) <= 0:
            raise ValueError("load_path_leg_steps must be positive when provided.")
        if float(resolved.memb_prestretch) <= 0.0:
            raise ValueError("memb_prestretch must be positive.")
        resolved.kdtree_workers = int(resolved.kdtree_workers)
        if resolved.kdtree_workers == 0 or resolved.kdtree_workers < -1:
            raise ValueError("kdtree_workers must be -1 or a positive integer.")
        resolved.bulk_metric_mode = str(resolved.bulk_metric_mode).strip().lower()
        if resolved.bulk_metric_mode not in {"full_f", "symmetric_strain"}:
            raise ValueError("bulk_metric_mode must be one of: full_f, symmetric_strain.")
        resolved.bulk_metric_skew_factor = float(resolved.bulk_metric_skew_factor)
        if resolved.bulk_metric_skew_factor <= 0.0:
            raise ValueError("bulk_metric_skew_factor must be positive.")
        resolved.analytic_projection_max_iter = int(resolved.analytic_projection_max_iter)
        resolved.analytic_projection_line_search_steps = int(resolved.analytic_projection_line_search_steps)
        if resolved.analytic_projection_max_iter <= 0:
            raise ValueError("analytic_projection_max_iter must be positive.")
        if resolved.analytic_projection_line_search_steps <= 0:
            raise ValueError("analytic_projection_line_search_steps must be positive.")
        for name in (
            "analytic_projection_tol",
            "analytic_projection_fd_eps",
            "analytic_distance_convergence_tol",
        ):
            value = float(getattr(resolved, name))
            if value <= 0.0:
                raise ValueError(f"{name} must be positive.")
            setattr(resolved, name, value)
        resolved.analytic_global_acceleration = str(resolved.analytic_global_acceleration).strip().lower()
        if resolved.analytic_global_acceleration not in {"off", "aitken"}:
            raise ValueError("analytic_global_acceleration must be one of: off, aitken.")
        resolved.analytic_aitken_omega_initial = float(resolved.analytic_aitken_omega_initial)
        resolved.analytic_aitken_omega_min = float(resolved.analytic_aitken_omega_min)
        resolved.analytic_aitken_omega_max = float(resolved.analytic_aitken_omega_max)
        if not (0.0 < resolved.analytic_aitken_omega_min <= resolved.analytic_aitken_omega_max):
            raise ValueError("analytic Aitken omega bounds must satisfy 0 < min <= max.")
        if not (
            resolved.analytic_aitken_omega_min
            <= resolved.analytic_aitken_omega_initial
            <= resolved.analytic_aitken_omega_max
        ):
            raise ValueError("analytic_aitken_omega_initial must lie within the configured bounds.")

        # Set default flags based on case, then let explicit low-level modes win.
        if resolved.case == "damage_memb":
            resolved.damage_enabled = True
            resolved.membrane_enabled = True
        elif resolved.case == "damage_no_memb":
            resolved.damage_enabled = True
            resolved.membrane_enabled = False
        elif resolved.case == "nodamage_memb":
            resolved.damage_enabled = False
            resolved.membrane_enabled = True
        elif resolved.case == "nodamage_no_memb":
            resolved.damage_enabled = False
            resolved.membrane_enabled = False
        else:
            raise ValueError(f"Unknown case: {resolved.case}")

        if str(resolved.coh_damage_mode).lower() == "off":
            resolved.damage_enabled = False
        elif str(resolved.coh_damage_mode).lower() in {"data_driven", "matlab"}:
            resolved.damage_enabled = True

        if str(resolved.memb_mode).lower() == "off" or resolved.Safe_Modulus_memb <= 0.0:
            resolved.membrane_enabled = False
            resolved.Safe_Modulus_memb = 0.0
            resolved.memb_mode = "off"
        else:
            resolved.membrane_enabled = True

        return resolved

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {}
        for field in fields(self):
            value = getattr(self, field.name)
            if isinstance(value, Path):
                data[field.name] = str(value)
            else:
                data[field.name] = value
        return data


def load_run_config(
    config_path: str | Path | None = None,
    overrides: dict[str, Any] | None = None,
    default_source_root: str | Path | None = None,
) -> RunConfig:
    """Build the final config with dataclass defaults < overrides."""
    default_root = Path(default_source_root).resolve() if default_source_root is not None else None
    payload: dict[str, Any] = {}

    if config_path is not None:
        cfg_path = Path(config_path).expanduser().resolve()
        config_dir = cfg_path.parent
        payload = json.loads(cfg_path.read_text(encoding="utf-8"))

        if "source_root" in payload:
            sr = Path(payload["source_root"])
            if not sr.is_absolute():
                payload["source_root"] = str((config_dir / sr).resolve())

    if "source_root" not in payload and default_root:
        payload["source_root"] = str(default_root)

    if overrides:
        payload.update(overrides)

    return RunConfig(**payload).resolved()
