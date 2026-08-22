#!/usr/bin/env python3
"""Materialize exact publication slices from generated databases and plot them.

No database file is bundled. Running this program creates compact NPZ slices
under the selected output directory; those generated files are intentionally
excluded from the public source package.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from KDdd import load_run_config  # noqa: E402
from KDdd.projectors import (  # noqa: E402
    PhysicsParams,
    _bulk_pk_response_batch,
    _cohesive_damage_update_batch,
    _cohesive_delta_grid_points,
    _cohesive_elastic_effective,
    _cohesive_physical_from_effective_cfg,
    _membrane_oracle_batch,
)


def physics(cfg) -> PhysicsParams:
    mu = cfg.memb_E_mod / (2.0 * (1.0 + cfg.memb_nu))
    lam = cfg.memb_E_mod * cfg.memb_nu / ((1.0 + cfg.memb_nu) * (1.0 - 2.0 * cfg.memb_nu))
    return PhysicsParams(
        cohesive_kt=float(cfg.cohesive_kt_override),
        cohesive_kn=float(cfg.cohesive_kn_override),
        cohesive_kp=float(cfg.cohesive_kp_override),
        membrane_ref_stiffness=float(cfg.memb_E_mod), membrane_nu=float(cfg.memb_nu),
        membrane_mu=float(mu), membrane_lambda=float(lam),
    )


def materialize_bulk(cfg) -> tuple[np.ndarray, int]:
    n = int(cfg.bulk_db_points_per_axis) + 1
    diag = np.linspace(cfg.bulk_db_diag_min, cfg.bulk_db_diag_max, n)
    shear = np.linspace(cfg.bulk_db_shear_min, cfg.bulk_db_shear_max, n)
    f11, f22 = np.meshgrid(diag, diag, indexing="ij")
    F = np.column_stack([f11.ravel(), np.zeros(f11.size), np.zeros(f11.size), f22.ravel()])
    P = _bulk_pk_response_batch(F, cfg.E_mod, cfg.nu, str(cfg.bulk_kdtree_law))
    grid = np.meshgrid(diag, shear, shear, diag, indexing="ij")
    count = int(np.count_nonzero(grid[0] * grid[3] - grid[1] * grid[2] > 0.0))
    return np.column_stack([F, P]), count


def materialize_membrane(cfg, phys: PhysicsParams) -> np.ndarray:
    f11 = np.linspace(cfg.memb_db_f11_min, cfg.memb_db_f11_max, int(cfg.memb_db_f11_points) + 1)
    f21 = np.linspace(cfg.memb_db_f21_min, cfg.memb_db_f21_max, int(cfg.memb_db_f21_points) + 1)
    a, b = np.meshgrid(f11, f21, indexing="ij")
    F = np.column_stack([a.ravel(), b.ravel()])
    P = _membrane_oracle_batch(F, phys.membrane_mu, phys.membrane_lambda)
    return np.column_stack([F, P])


def mode_i(delta: np.ndarray, window=(0.0, 0.08)) -> np.ndarray:
    mask = np.isclose(delta[:, 0], 0.0, rtol=0.0, atol=1.0e-14)
    mask &= delta[:, 1] >= window[0] - 1.0e-14
    mask &= delta[:, 1] <= window[1] + 1.0e-14
    return delta[mask]


def materialize_cohesive(cfg, phys: PhysicsParams) -> tuple[np.ndarray, int, int, int]:
    damage_grid = np.linspace(0.0, 1.0, int(cfg.coh_damage_grid_n))
    base = _cohesive_delta_grid_points(cfg, old_damage=None)
    zero = _cohesive_delta_grid_points(cfg, old_damage=0.0)
    blocks = []
    for index, old_damage in enumerate(damage_grid):
        delta = mode_i(zero if index == 0 else base)
        old = np.full(delta.shape[0], old_damage)
        updated, _, _ = _cohesive_damage_update_batch(delta, old, cfg, phys, damage_grid)
        effective = _cohesive_elastic_effective(delta, phys)
        traction = _cohesive_physical_from_effective_cfg(effective, updated, delta, cfg)
        blocks.append(np.column_stack([
            np.full(delta.shape[0], index), old, delta[:, 0], delta[:, 1],
            traction[:, 0], traction[:, 1], updated,
        ]))
    total = int(zero.shape[0] + (damage_grid.size - 1) * base.shape[0])
    return np.vstack(blocks), total, int(base.shape[0]), int(zero.shape[0])


def plot_slices(bulk: np.ndarray, membrane: np.ndarray, cohesive: np.ndarray, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "serif", "font.size": 10})
    fig = plt.figure(figsize=(12.0, 3.8), constrained_layout=True)
    ax1 = fig.add_subplot(131, projection="3d")
    n1 = int(round(np.sqrt(bulk.shape[0])))
    ax1.plot_surface(bulk[:, 0].reshape(n1, n1), bulk[:, 3].reshape(n1, n1), bulk[:, 4].reshape(n1, n1), cmap="viridis")
    ax1.set(xlabel=r"$F_{11}$", ylabel=r"$F_{22}$", zlabel=r"$P_{11}$")
    ax1.set_title("(a) Bulk, exact zero-shear slice")

    ax2 = fig.add_subplot(132, projection="3d")
    n2 = int(round(np.sqrt(membrane.shape[0])))
    ax2.plot_surface(membrane[:, 0].reshape(n2, n2), membrane[:, 1].reshape(n2, n2), membrane[:, 2].reshape(n2, n2), cmap="plasma")
    ax2.set(xlabel=r"$F^m_{11}$", ylabel=r"$F^m_{21}$", zlabel=r"$P^m_{11}$")
    ax2.set_title("(b) Membrane, complete database")

    ax3 = fig.add_subplot(133)
    for target in (0.0, 0.25, 0.5, 0.75):
        old = cohesive[:, 1]
        selected = np.isclose(old, old[np.argmin(np.abs(old - target))])
        curve = cohesive[selected]
        order = np.argsort(curve[:, 3])
        ax3.plot(curve[order, 3], curve[order, 5], label=rf"$d^n\approx{target:g}$")
    ax3.set(xlabel=r"$\delta_n$", ylabel=r"$t_n$", title="(c) Cohesive, exact Mode-I slice")
    ax3.legend(frameon=False)
    for suffix in ("png", "pdf"):
        fig.savefig(out / f"material_database_slices.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "alpha_05_general.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "materialized_databases")
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()

    cfg = load_run_config(args.config, overrides={"source_root": str(ROOT)}, default_source_root=ROOT)
    phys = physics(cfg)
    bulk, bulk_count = materialize_bulk(cfg)
    membrane = materialize_membrane(cfg, phys)
    cohesive, cohesive_count, base_rows, zero_rows = materialize_cohesive(cfg, phys)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output_dir / "bulk_zero_shear_slice.npz", states=bulk)
    np.savez_compressed(args.output_dir / "membrane_full_database.npz", states=membrane)
    np.savez_compressed(args.output_dir / "cohesive_mode_I_window.npz", rows=cohesive)
    manifest = {
        "database_files_bundled": False,
        "bulk_full_shape": [bulk_count, 8], "bulk_slice_shape": list(bulk.shape),
        "membrane_full_shape": list(membrane.shape),
        "cohesive_full_shape": [cohesive_count, 5],
        "cohesive_slice_shape": list(cohesive.shape),
        "cohesive_base_points_per_slice": base_rows,
        "cohesive_zero_damage_points": zero_rows,
        "cohesive_history_slices": int(cfg.coh_damage_grid_n),
    }
    (args.output_dir / "materialized_database_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if not args.no_plot:
        plot_slices(bulk, membrane, cohesive, args.output_dir)
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
