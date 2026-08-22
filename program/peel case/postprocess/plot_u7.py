from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
REFERENCE = PACKAGE_ROOT / "reference" / "u7"
EXPECTED = PACKAGE_ROOT / "expected" / "metrics_u7.json"
ABAQUS = "Abaqus"
KDDD = "KDDD (KD-tree accelerated)"


def _read(name: str) -> pd.DataFrame:
    return pd.read_csv(REFERENCE / name)


def force_metrics(frame: pd.DataFrame) -> dict[str, float]:
    displacement = frame["U_mm"].to_numpy(dtype=float)
    abaqus = frame["AbaqusForce_N"].to_numpy(dtype=float)
    kddd = frame["KDDDForce_N"].to_numpy(dtype=float)
    active = displacement > 0.0
    scale = max(float(np.ptp(abaqus[active])), 1.0e-12)
    nrmse = 100.0 * float(np.sqrt(np.mean((kddd[active] - abaqus[active]) ** 2))) / scale
    abaqus_work = float(np.trapezoid(abaqus, displacement))
    kddd_work = float(np.trapezoid(kddd, displacement))
    return {
        "Force_NRMSE_percent": nrmse,
        "Final_force_error_percent": 100.0
        * float(kddd[-1] - abaqus[-1])
        / max(abs(float(abaqus[-1])), 1.0e-12),
        "Force_displacement_work_error_percent": 100.0
        * (kddd_work - abaqus_work)
        / max(abs(abaqus_work), 1.0e-12),
        "Abaqus_peak_force_N": float(np.max(abaqus)),
        "KDDD_peak_force_N": float(np.max(kddd)),
        "Abaqus_final_force_N": float(abaqus[-1]),
        "KDDD_final_force_N": float(kddd[-1]),
        "Final_load_displacement_mm": float(displacement[-1]),
    }


def verify_reference(tolerance: float = 1.0e-10) -> dict[str, float]:
    expected = json.loads(EXPECTED.read_text(encoding="utf-8"))
    reaction = _read("reaction_comparison_u7.csv")
    actual = force_metrics(reaction)
    failures = []
    for name, value in actual.items():
        limit = tolerance * max(1.0, abs(float(expected[name])))
        if abs(value - float(expected[name])) > limit:
            failures.append(f"{name}: {value} != {expected[name]}")

    fronts = _read("damage_front_history_u7.csv")
    final_fronts = fronts.groupby("Method", sort=False).tail(1).set_index("Method")
    front_checks = {
        "Abaqus_final_D05_front_mm": float(final_fronts.loc[ABAQUS, "FrontX_mm"]),
        "KDDD_final_D05_front_mm": float(final_fronts.loc[KDDD, "FrontX_mm"]),
    }
    for name, value in front_checks.items():
        if abs(value - float(expected[name])) > tolerance:
            failures.append(f"{name}: {value} != {expected[name]}")

    rebalance = _read("rebalance_residual_u7.csv")
    applied = rebalance[rebalance["Applied"].astype(str).str.lower() == "true"]
    accepted = applied[applied["Accepted"].astype(str).str.lower() == "true"]
    rebalance_checks = {
        "KDDD_rebalance_total_steps": float(len(applied)),
        "KDDD_rebalance_accepted_steps": float(len(accepted)),
        "KDDD_max_rebalance_residual_N": float(accepted["ResidualL2"].max()),
    }
    for name, value in rebalance_checks.items():
        limit = tolerance * max(1.0, abs(float(expected[name])))
        if abs(value - float(expected[name])) > limit:
            failures.append(f"{name}: {value} != {expected[name]}")

    if failures:
        raise AssertionError("Reference artifact verification failed: " + "; ".join(failures))
    return actual | front_checks | rebalance_checks


def plot_reference(output: Path) -> None:
    verify_reference()
    reaction = _read("reaction_comparison_u7.csv")
    fronts = _read("damage_front_history_u7.csv")
    damage = _read("final_damage_profiles_u7.csv")
    rebalance = _read("rebalance_residual_u7.csv")
    centerlines = _read("final_centerlines_u7.csv")

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "font.size": 10,
            "axes.linewidth": 0.8,
        }
    )
    fig, axes = plt.subplots(2, 3, figsize=(10.8, 6.6), constrained_layout=True)
    colors = {ABAQUS: "#202020", KDDD: "#0072B2"}

    axes[0, 0].plot(reaction["U_mm"], reaction["AbaqusForce_N"], color=colors[ABAQUS], label=ABAQUS)
    axes[0, 0].plot(reaction["U_mm"], reaction["KDDDForce_N"], "--", color=colors[KDDD], label=KDDD)
    axes[0, 0].set(xlabel=r"$U_y$ (mm)", ylabel="Peel force (N)")
    axes[0, 0].legend(frameon=False, fontsize=8)

    for method, group in fronts.groupby("Method", sort=False):
        axes[0, 1].plot(group["U_mm"], group["FrontX_mm"], label=method, color=colors[method], linestyle="-" if method == ABAQUS else "--")
    axes[0, 1].set(xlabel=r"$U_y$ (mm)", ylabel=r"$d\geq0.5$ front (mm)")

    for method, group in damage.groupby("Method", sort=False):
        axes[0, 2].plot(group["InitialX_mm"], group["D"], label=method, color=colors[method], linestyle="-" if method == ABAQUS else "--")
    axes[0, 2].set(xlabel="Initial interface x (mm)", ylabel="Damage")

    applied = rebalance[rebalance["Applied"].astype(str).str.lower() == "true"]
    axes[1, 0].semilogy(applied["U_mm"], applied["ResidualL2"], color=colors[KDDD])
    axes[1, 0].axhline(0.01, color="0.4", linestyle=":", linewidth=0.9)
    axes[1, 0].set(xlabel=r"$U_y$ (mm)", ylabel="Rebalance residual (N)")

    for method, group in centerlines.groupby("Method", sort=False):
        local = group[group["InitialX_mm"] <= 35.0]
        axes[1, 1].plot(local["DeformedX_mm"], local["DeformedY_mm"], label=method, color=colors[method], linestyle="-" if method == ABAQUS else "--")
    axes[1, 1].set(xlabel="Deformed x (mm)", ylabel="Deformed y (mm)")
    axes[1, 1].set_aspect("equal", adjustable="box")

    metrics = json.loads(EXPECTED.read_text(encoding="utf-8"))
    axes[1, 2].axis("off")
    axes[1, 2].text(
        0.02,
        0.98,
        "Stable validation window: 0 < Uy <= 7 mm\n\n"
        f"Force NRMSE: {metrics['Force_NRMSE_percent']:.3f}%\n"
        f"Work error: {metrics['Force_displacement_work_error_percent']:.3f}%\n"
        f"Damage RMSE: {metrics['Final_Dx_RMSE']:.4f}\n"
        f"Front RMSE: {metrics['Damage_front_history_RMSE_mm']:.3f} mm\n"
        f"Centreline RMSE: {metrics['Centreline_RMSE_mm']:.4f} mm",
        va="top",
    )

    for label, axis in zip("abcdef", axes.flat, strict=True):
        axis.text(0.02, 0.96, f"({label})", transform=axis.transAxes, va="top", fontweight="bold")
        if axis.axison:
            axis.tick_params(direction="in")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify and plot the frozen U7 reference tables.")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "strict_kddd_stable_u7_public.png",
    )
    args = parser.parse_args()
    metrics = verify_reference()
    if not args.verify_only:
        plot_reference(args.output)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
