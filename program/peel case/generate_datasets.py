from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np


PACKAGE_ROOT = Path(__file__).resolve().parent
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from KDdd.projectors import _bulk_pk_response_batch


SEED = 20260727

FULL_BULK = {
    "stretches": [0.60, 0.75, 0.85, 0.92, 0.96, 1.0, 1.04, 1.08, 1.15, 1.25, 1.40, 1.60],
    "shears": [-0.40, -0.30, -0.20, -0.12, -0.06, 0.0, 0.06, 0.12, 0.20, 0.30, 0.40],
    "angle_min": -120.0,
    "angle_max": 120.0,
    "angle_count": 121,
    "refine_stretches": [0.94, 0.96, 0.98, 0.99, 1.0, 1.01, 1.02, 1.04, 1.06, 1.08, 1.10],
    "refine_shears": [-0.06, -0.04, -0.03, -0.02, -0.01, 0.0, 0.01, 0.02, 0.03, 0.04, 0.06],
    "refine_angle_min": -50.0,
    "refine_angle_max": 5.0,
    "refine_angle_count": 221,
}

SMOKE_BULK = {
    "stretches": [0.85, 0.95, 1.0, 1.05, 1.15],
    "shears": [-0.10, -0.05, 0.0, 0.05, 0.10],
    "angle_min": -30.0,
    "angle_max": 30.0,
    "angle_count": 13,
    "refine_stretches": None,
    "refine_shears": None,
    "refine_angle_min": None,
    "refine_angle_max": None,
    "refine_angle_count": 0,
}

FULL_COHESIVE = {
    "dt_min": -0.05,
    "dt_max": 0.5,
    "dt_base_points": 81,
    "dt_refine_min": -0.05,
    "dt_refine_max": 0.02,
    "dt_refine_points": 71,
    "dn_min": -0.02,
    "dn_max": 1.0,
    "dn_base_points": 101,
    "dn_refine_half_width": 0.02,
    "dn_refine_points": 201,
    "dn_extra_refine_min": 0.0,
    "dn_extra_refine_max": 0.25,
    "dn_extra_refine_points": 251,
    "damage_levels": 61,
}

SMOKE_COHESIVE = {
    "dt_min": -0.05,
    "dt_max": 0.08,
    "dt_base_points": 17,
    "dt_refine_min": -0.05,
    "dt_refine_max": 0.02,
    "dt_refine_points": 13,
    "dn_min": -0.02,
    "dn_max": 0.12,
    "dn_base_points": 21,
    "dn_refine_half_width": 0.02,
    "dn_refine_points": 21,
    "dn_extra_refine_min": 0.0,
    "dn_extra_refine_max": 0.08,
    "dn_extra_refine_points": 21,
    "damage_levels": 5,
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def _relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(PACKAGE_ROOT).as_posix()
    except ValueError:
        return str(path.resolve())


def build_deformation_states(
    stretches: np.ndarray,
    shears: np.ndarray,
    angles_deg: np.ndarray,
) -> np.ndarray:
    u11, u22, u12 = np.meshgrid(stretches, stretches, shears, indexing="ij")
    base = np.column_stack(
        [u11.reshape(-1), u12.reshape(-1), u12.reshape(-1), u22.reshape(-1)]
    )
    determinant = base[:, 0] * base[:, 3] - base[:, 1] * base[:, 2]
    base = base[determinant > 1.0e-6]

    angles = np.deg2rad(np.asarray(angles_deg, dtype=np.float64))
    rotations = np.stack(
        [np.cos(angles), -np.sin(angles), np.sin(angles), np.cos(angles)],
        axis=1,
    ).reshape(-1, 2, 2)
    rotated = np.einsum(
        "aij,bjk->abik", rotations, base.reshape(-1, 2, 2), optimize=True
    )
    states = rotated.reshape(-1, 4)
    identity = np.asarray([[1.0, 0.0, 0.0, 1.0]], dtype=np.float64)
    if not np.any(np.all(np.isclose(states, identity, rtol=0.0, atol=1.0e-14), axis=1)):
        states = np.vstack([states, identity])
    return states


def merge_deformation_states(*collections: np.ndarray) -> np.ndarray:
    nonempty = [
        np.asarray(collection, dtype=np.float64).reshape(-1, 4)
        for collection in collections
        if np.asarray(collection).size
    ]
    if not nonempty:
        return np.zeros((0, 4), dtype=np.float64)
    return np.unique(np.round(np.vstack(nonempty), decimals=14), axis=0)


def _write_bulk_database(
    path: Path,
    deformation_states: np.ndarray,
    youngs_modulus: float,
) -> None:
    stress_states = _bulk_pk_response_batch(
        deformation_states,
        float(youngs_modulus),
        0.3,
        "neo_hookean_abaqus",
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, states=np.column_stack([deformation_states, stress_states]))


def generate_bulk(profile: str, output_root: Path, force: bool = False) -> dict[str, Any]:
    spec = FULL_BULK if profile == "full" else SMOKE_BULK
    output_dir = output_root / profile / "bulk"
    strong_path = output_dir / "rough_peel_bulk_strong_objective.npz"
    weak_path = output_dir / "rough_peel_bulk_weak_objective.npz"
    metadata_path = output_dir / "rough_peel_bulk_objective_metadata.json"
    if not force and strong_path.is_file() and weak_path.is_file() and metadata_path.is_file():
        return json.loads(metadata_path.read_text(encoding="utf-8"))

    angles = np.linspace(
        float(spec["angle_min"]),
        float(spec["angle_max"]),
        int(spec["angle_count"]),
        dtype=np.float64,
    )
    base_states = build_deformation_states(
        np.asarray(spec["stretches"], dtype=np.float64),
        np.asarray(spec["shears"], dtype=np.float64),
        angles,
    )
    refined_states = np.zeros((0, 4), dtype=np.float64)
    if spec["refine_stretches"] is not None:
        refined_states = build_deformation_states(
            np.asarray(spec["refine_stretches"], dtype=np.float64),
            np.asarray(spec["refine_shears"], dtype=np.float64),
            np.linspace(
                float(spec["refine_angle_min"]),
                float(spec["refine_angle_max"]),
                int(spec["refine_angle_count"]),
                dtype=np.float64,
            ),
        )
    deformation_states = merge_deformation_states(base_states, refined_states)
    _write_bulk_database(strong_path, deformation_states, 10000.0)
    _write_bulk_database(weak_path, deformation_states, 2000.0)
    metadata = {
        "database_type": "generic_objective_tensor_grid_union",
        "trajectory_enriched": False,
        "profile": profile,
        "seed": SEED,
        "state_count": int(deformation_states.shape[0]),
        "base_state_count_before_union": int(base_states.shape[0]),
        "stretches": spec["stretches"],
        "shears": spec["shears"],
        "angle_min_deg": spec["angle_min"],
        "angle_max_deg": spec["angle_max"],
        "angle_count": spec["angle_count"],
        "refined_state_count_before_union": int(refined_states.shape[0]),
        "refine_stretches": spec["refine_stretches"],
        "refine_shears": spec["refine_shears"],
        "refine_angle_min_deg": spec["refine_angle_min"],
        "refine_angle_max_deg": spec["refine_angle_max"],
        "refine_angle_count": spec["refine_angle_count"],
        "strong_E": 10000.0,
        "weak_E": 2000.0,
        "nu": 0.3,
        "law": "neo_hookean_abaqus",
        "strong_path": _relative(strong_path),
        "weak_path": _relative(weak_path),
        "strong_sha256": _sha256(strong_path),
        "weak_sha256": _sha256(weak_path),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def _bilinear_parameters(kt: float, kn: float, tmax: float, gc: float) -> tuple[float, float, float]:
    delta_f_n = 2.0 * gc / tmax
    delta_f_t = delta_f_n * np.sqrt(kn / kt)
    lambda_crit = tmax / (kn * delta_f_n)
    if not 0.0 < lambda_crit < 1.0:
        raise ValueError("Invalid bilinear parameters: 0 < Tmax^2/(2*Kn*Gc) < 1 is required.")
    return float(delta_f_n), float(delta_f_t), float(lambda_crit)


def bilinear_damage(
    delta_t: np.ndarray,
    delta_n: np.ndarray,
    old_damage: float,
    kt: float = 200.0,
    kn: float = 200.0,
    tmax: float = 5.0,
    gc: float = 0.4,
) -> np.ndarray:
    delta_f_n, delta_f_t, lambda_crit = _bilinear_parameters(kt, kn, tmax, gc)
    effective_normal = np.maximum(delta_n, 0.0)
    lam = np.sqrt((delta_t / delta_f_t) ** 2 + (effective_normal / delta_f_n) ** 2)
    old_d = float(np.clip(old_damage, 0.0, 1.0))
    denominator = max(1.0 - old_d * (1.0 - lambda_crit), 1.0e-14)
    old_lambda = 1.0 if old_d >= 1.0 - 1.0e-14 else lambda_crit / denominator
    history_lambda = np.maximum(lam, old_lambda)
    demand = np.zeros_like(history_lambda, dtype=np.float64)
    active = history_lambda > lambda_crit
    demand[active] = (
        (history_lambda[active] - lambda_crit)
        / (history_lambda[active] * (1.0 - lambda_crit))
    )
    demand = np.where(history_lambda >= 1.0, 1.0, demand)
    return np.maximum(old_d, np.clip(demand, 0.0, 1.0))


def bilinear_traction(
    delta_t: np.ndarray,
    delta_n: np.ndarray,
    damage: np.ndarray,
    kt: float = 200.0,
    kn: float = 200.0,
    kp: float = 200.0,
) -> tuple[np.ndarray, np.ndarray]:
    scale = np.maximum(1.0 - damage, 0.0)
    traction_t = scale * kt * delta_t
    traction_n = np.where(delta_n > 0.0, scale * kn * delta_n, kp * delta_n)
    return traction_t, traction_n


def _cohesive_grids(spec: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    dt_parts = [
        np.linspace(spec["dt_min"], spec["dt_max"], spec["dt_base_points"], dtype=np.float64),
        np.linspace(
            spec["dt_refine_min"],
            spec["dt_refine_max"],
            spec["dt_refine_points"],
            dtype=np.float64,
        ),
        np.asarray([0.0], dtype=np.float64),
    ]
    dn_parts = [
        np.linspace(spec["dn_min"], spec["dn_max"], spec["dn_base_points"], dtype=np.float64),
        np.linspace(
            max(spec["dn_min"], -spec["dn_refine_half_width"]),
            min(spec["dn_max"], spec["dn_refine_half_width"]),
            spec["dn_refine_points"],
            dtype=np.float64,
        ),
        np.asarray([0.0], dtype=np.float64),
        np.linspace(
            max(spec["dn_min"], spec["dn_extra_refine_min"]),
            min(spec["dn_max"], spec["dn_extra_refine_max"]),
            spec["dn_extra_refine_points"],
            dtype=np.float64,
        ),
    ]
    return np.unique(np.concatenate(dt_parts)), np.unique(np.concatenate(dn_parts))


def _fingerprint(payload: dict[str, Any]) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return hashlib.sha1(encoded).hexdigest()[:12]


def generate_cohesive(profile: str, output_root: Path, force: bool = False) -> dict[str, Any]:
    spec = FULL_COHESIVE if profile == "full" else SMOKE_COHESIVE
    output_dir = output_root / profile / "cohesive"
    data_path = output_dir / "rough_peel_bilinear_generic_refined_v1.npz"
    metadata_path = output_dir / "rough_peel_bilinear_generic_refined_v1.json"
    if not force and data_path.is_file() and metadata_path.is_file():
        return json.loads(metadata_path.read_text(encoding="utf-8"))

    dt_values, dn_values = _cohesive_grids(spec)
    dt_mesh, dn_mesh = np.meshgrid(dt_values, dn_values, indexing="ij")
    dt_flat = dt_mesh.reshape(-1)
    dn_flat = dn_mesh.reshape(-1)
    damage_grid = np.linspace(0.0, 1.0, 301, dtype=np.float64)
    old_indices = np.unique(
        np.rint(np.linspace(0, 300, int(spec["damage_levels"]))).astype(np.int64)
    )
    rows: list[np.ndarray] = []
    for old_index in old_indices:
        old_damage = float(damage_grid[int(old_index)])
        damage = bilinear_damage(dt_flat, dn_flat, old_damage)
        traction_t, traction_n = bilinear_traction(dt_flat, dn_flat, damage)
        rows.append(
            np.column_stack(
                [
                    np.full_like(dt_flat, int(old_index), dtype=np.float64),
                    np.full_like(dt_flat, old_damage, dtype=np.float64),
                    dt_flat,
                    dn_flat,
                    traction_t,
                    traction_n,
                    damage,
                ]
            ).astype(np.float32)
        )

    data = np.vstack(rows)
    mirrored = data.copy()
    mirrored[:, 2] *= -1.0
    mirrored[:, 4] *= -1.0
    data = np.vstack([data, mirrored])
    np.random.default_rng(SEED).shuffle(data)
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez(data_path, rows=data.astype(np.float32))

    metadata = {
        "database_type": "generic_history_slice_tensor_grid",
        "trajectory_enriched": False,
        "damage_enabled": True,
        "logic": "matlab_Data_generation_int_old_damage_slices",
        "kt": 200.0,
        "kn": 200.0,
        "kp": 200.0,
        "y0": 0.4,
        "b": 1.0,
        "damage_law": "bilinear",
        "bilinear_tmax": 5.0,
        "bilinear_gc": 0.4,
        "dt_min": spec["dt_min"],
        "dt_max": spec["dt_max"],
        "dn_min": spec["dn_min"],
        "dn_max": spec["dn_max"],
        "grid_dt_requested": spec["dt_base_points"],
        "grid_dt": int(dt_values.size),
        "dt_refine_enabled": True,
        "dt_refine_min": spec["dt_refine_min"],
        "dt_refine_max": spec["dt_refine_max"],
        "dt_refine_points": spec["dt_refine_points"],
        "grid_dn_requested": spec["dn_base_points"],
        "grid_dn": int(dn_values.size),
        "dn_refine_enabled": True,
        "dn_refine_half_width": spec["dn_refine_half_width"],
        "dn_refine_points": spec["dn_refine_points"],
        "dn_extra_refine_enabled": True,
        "dn_extra_refine_min": spec["dn_extra_refine_min"],
        "dn_extra_refine_max": spec["dn_extra_refine_max"],
        "dn_extra_refine_points": spec["dn_extra_refine_points"],
        "seed": SEED,
        "damage_levels": int(old_indices.size),
        "damage_grid_n": 301,
        "damage_quantize": False,
        "damage_increment_cap": None,
        "damage_increment_cap_high_damage": None,
        "damage_increment_cap_high_damage_min": 1.0,
        "paths": 0,
        "steps_per_path": 2,
        "noise": 0.0,
        "include_history_features": False,
        "columns": [
            "old_damage_index",
            "old_damage",
            "delta_t",
            "delta_n",
            "traction_t",
            "traction_n",
            "damage",
        ],
        "cohesive_equivalent": None,
        "rows": int(data.shape[0]),
    }
    metadata["fingerprint"] = _fingerprint(metadata)
    metadata["profile"] = profile
    metadata["path"] = _relative(data_path)
    metadata["sha256"] = _sha256(data_path)
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def generate_profile(profile: str, output_root: Path, force: bool = False) -> dict[str, Any]:
    output_root = output_root.resolve()
    bulk = generate_bulk(profile, output_root, force=force)
    cohesive = generate_cohesive(profile, output_root, force=force)
    files = []
    for path in (
        output_root / profile / "bulk" / "rough_peel_bulk_strong_objective.npz",
        output_root / profile / "bulk" / "rough_peel_bulk_weak_objective.npz",
        output_root / profile / "cohesive" / "rough_peel_bilinear_generic_refined_v1.npz",
    ):
        files.append(
            {
                "path": _relative(path),
                "bytes": path.stat().st_size,
                "sha256": _sha256(path),
            }
        )
    manifest = {
        "profile": profile,
        "seed": SEED,
        "bulk": bulk,
        "cohesive": cohesive,
        "files": files,
    }
    manifest_path = output_root / profile / "generated_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate the adopted rough-peel bulk and cohesive databases."
    )
    parser.add_argument("--profile", choices=("full", "smoke"), required=True)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=PACKAGE_ROOT / "data",
        help="Base directory containing the full/ and smoke/ subdirectories.",
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    manifest = generate_profile(str(args.profile), args.output_root, force=bool(args.force))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
