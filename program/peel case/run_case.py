from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any


PACKAGE_ROOT = Path(__file__).resolve().parent
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from KDdd import load_run_config, solve_transient_medd_adaptive


CONFIG_PATHS = {
    "full": PACKAGE_ROOT / "configs" / "full_u7.json",
    "smoke": PACKAGE_ROOT / "configs" / "smoke.json",
}

STRICT_U7_EXPECTED: dict[str, Any] = {
    "case": "damage_no_memb",
    "BD": 7.0,
    "nTs": 70,
    "maxIter": 80,
    "loading_mode": "y_peel",
    "peel_grip_ux_mode": "free_master",
    "bulk_kdtree_graph_projection": "local_regression",
    "bulk_kdtree_graph_regression_neighbors": 64,
    "bulk_local_regression_fit_mode": "anchored_nearest",
    "bulk_kdtree_graph_trust_radius": 0.02,
    "coh_kdtree_graph_projection": "local_regression",
    "coh_kdtree_graph_regression_neighbors": 16,
    "coh_local_regression_damage_mode": "kinematic_nearest",
    "coh_history_slice_mode": "linear",
    "coh_history_slice_window_radius": 1,
    "kdtree_rebalance_neighbors": 64,
    "kdtree_rebalance_damage_outer_iters": 60,
    "kdtree_rebalance_damage_outer_tol": 0.00334,
    "kdtree_rebalance_damage_outer_relaxation": 0.5,
    "initial_crack_length": 6.098045106903265,
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def _package_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = PACKAGE_ROOT / path
    resolved = path.resolve()
    if not resolved.is_relative_to(PACKAGE_ROOT):
        raise ValueError(f"Runtime path escapes the public package: {value}")
    return resolved


def _validate_strict_closure(cfg: Any, profile: str) -> None:
    required = {
        "strict_model_free": True,
        "bulk_projection_mode": "kdtree",
        "coh_projection_mode": "kdtree",
        "coh_history_database_source": "file",
        "coh_history_feature_traction_mode": "stored",
        "coh_history_query_traction_mode": "dd_trial",
        "coh_damage_use_projected_delta": True,
        "coh_projected_state_consistency_mode": "off",
        "analytic_fixed_damage_rebalance": False,
        "kdtree_fixed_damage_rebalance": True,
        "kdtree_rebalance_require_damage_outer_convergence": True,
        "coh_front_release_enabled": False,
        "membrane_enabled": False,
        "memb_mode": "off",
        "kdtree_query_eps": 0.0,
    }
    violations: list[str] = []
    for name, expected in required.items():
        actual = getattr(cfg, name)
        if actual != expected:
            violations.append(f"{name}={actual!r}, expected {expected!r}")

    if profile == "full":
        for name, expected in STRICT_U7_EXPECTED.items():
            actual = getattr(cfg, name)
            if isinstance(expected, float):
                matches = abs(float(actual) - expected) <= 1.0e-12
            else:
                matches = actual == expected
            if not matches:
                violations.append(f"{name}={actual!r}, expected {expected!r}")

    for name in (
        "filename",
        "bulk_data_path_strong",
        "bulk_data_path_weak",
        "coh_history_data_path",
    ):
        value = getattr(cfg, name)
        if value is None:
            violations.append(f"{name} is missing")
        else:
            try:
                _package_path(value)
            except ValueError as exc:
                violations.append(str(exc))

    if violations:
        raise ValueError("Invalid public peel configuration: " + "; ".join(violations))


def load_profile(profile: str):
    config_path = CONFIG_PATHS[profile]
    cfg = load_run_config(config_path=config_path)
    _validate_strict_closure(cfg, profile)
    return cfg


def _required_files(cfg: Any) -> list[Path]:
    return [
        _package_path(cfg.filename),
        _package_path(cfg.bulk_data_path_strong),
        _package_path(cfg.bulk_data_path_weak),
        _package_path(cfg.coh_history_data_path),
    ]


def _check_files(cfg: Any, profile: str, verify_hashes: bool) -> None:
    paths = _required_files(cfg)
    missing = [path for path in paths if not path.is_file()]
    if missing:
        rendered = "\n".join(f"  - {path.relative_to(PACKAGE_ROOT)}" for path in missing)
        raise FileNotFoundError(
            "Required files are missing:\n"
            + rendered
            + f"\nRun: python generate_datasets.py --profile {profile}"
        )

    if not verify_hashes:
        return
    manifest_path = PACKAGE_ROOT / "data" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    records = manifest["profiles"][profile]["files"]
    expected = {
        _package_path(record["path"]): str(record["sha256"]).upper()
        for record in records
        if record.get("sha256")
    }
    failures = []
    for path in paths:
        if path in expected:
            actual = _sha256(path)
            if actual != expected[path]:
                failures.append(f"{path.name}: {actual} != {expected[path]}")
    if failures:
        raise ValueError("SHA256 verification failed: " + "; ".join(failures))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the adopted strict model-free double-Gaussian peel case."
    )
    parser.add_argument("--profile", choices=tuple(CONFIG_PATHS), default="full")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Resolve and validate the configuration without loading datasets.",
    )
    parser.add_argument(
        "--check-data",
        action="store_true",
        help="Check that the mesh and three material databases exist.",
    )
    parser.add_argument(
        "--verify-hashes",
        action="store_true",
        help="Verify hashes recorded in data/manifest.json.",
    )
    parser.add_argument("--quiet", action="store_true")
    return parser


def main() -> None:
    args = _parser().parse_args()
    cfg = load_profile(str(args.profile))
    if args.quiet:
        cfg.show_progress = False

    if args.check_data or args.verify_hashes or not args.dry_run:
        _check_files(cfg, str(args.profile), bool(args.verify_hashes))

    if args.dry_run:
        payload = cfg.to_dict()
        payload["config_file"] = str(CONFIG_PATHS[str(args.profile)].relative_to(PACKAGE_ROOT))
        payload["profile"] = str(args.profile)
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return

    result = solve_transient_medd_adaptive(cfg)
    damage = getattr(result.states, "d_int", None)
    rebalance = list(result.rebalance_history or [])
    applied_rebalance = [row for row in rebalance if bool(row.get("Applied", False))]
    accepted_rebalance = [row for row in applied_rebalance if bool(row.get("Accepted", False))]
    summary = {
        "profile": str(args.profile),
        "accepted_steps": int(result.config.nTs),
        "final_displacement_mm": float(result.config.BD),
        "solver_wall_seconds": float(result.solver_wall_time),
        "maximum_interface_damage": None if damage is None else float(damage.max(initial=0.0)),
        "rebalance_applied_steps": len(applied_rebalance),
        "rebalance_accepted_steps": len(accepted_rebalance),
        "maximum_rebalance_residual_N": max(
            (float(row.get("ResidualL2", 0.0)) for row in accepted_rebalance),
            default=0.0,
        ),
        "outputs_written": bool(result.config.write_outputs),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
