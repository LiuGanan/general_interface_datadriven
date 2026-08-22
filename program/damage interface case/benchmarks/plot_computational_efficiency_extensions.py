from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BENCHMARK_ROOT = Path(__file__).resolve().parent
DEFAULT_CONVERGENCE_DIR = (
    BENCHMARK_ROOT
    / "reference"
    / "database_convergence"
)
DEFAULT_QUERY_DIR = (
    BENCHMARK_ROOT
    / "reference"
    / "kdtree_query"
)
DEFAULT_OUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "figures"
    / "computational_efficiency_extensions"
)


MM_TO_INCH = 1.0 / 25.4
COLORS = {
    "reference": "#111111",
    "bulk_21": "#56B4E9",
    "bulk_31": "#0072B2",
    "bulk_41": "#003B5C",
    "cohesive_21": "#E69F00",
    "cohesive_41": "#D55E00",
    "cohesive_81": "#8C2D04",
    "kdtree": "#D55E00",
    "exhaustive": "#4D4D4D",
    "production": "#0072B2",
}
MARKERS = {
    "reference": None,
    "bulk_21": "o",
    "bulk_31": "s",
    "bulk_41": "^",
    "cohesive_21": "D",
    "cohesive_41": "v",
    "cohesive_81": "P",
}


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "font.size": 7.5,
            "axes.titlesize": 8.5,
            "axes.labelsize": 8.0,
            "xtick.labelsize": 7.0,
            "ytick.labelsize": 7.0,
            "legend.fontsize": 6.7,
            "axes.linewidth": 0.7,
            "lines.linewidth": 1.25,
            "lines.markersize": 3.7,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def save_all(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for suffix, kwargs in (
        ("svg", {}),
        ("pdf", {}),
        ("png", {"dpi": 600}),
        ("tiff", {"dpi": 600, "pil_kwargs": {"compression": "tiff_lzw"}}),
    ):
        fig.savefig(
            out_dir / f"{stem}.{suffix}",
            bbox_inches="tight",
            pad_inches=0.03,
            **kwargs,
        )


def panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        -0.17,
        1.08,
        label,
        transform=ax.transAxes,
        fontsize=9.0,
        fontweight="bold",
        va="top",
        ha="left",
    )


def case_style(case_id: str) -> tuple[str, str | None, str]:
    if case_id == "analytic_reference":
        return COLORS["reference"], MARKERS["reference"], "Analytic reference"
    if case_id.startswith("bulk_n"):
        n = int(case_id.split("bulk_n", maxsplit=1)[1])
        return COLORS[f"bulk_{n}"], MARKERS[f"bulk_{n}"], rf"Bulk ${n}^4$"
    if case_id.startswith("cohesive_ndelta"):
        n = int(case_id.split("cohesive_ndelta", maxsplit=1)[1])
        return (
            COLORS[f"cohesive_{n}"],
            MARKERS[f"cohesive_{n}"],
            rf"Cohesive $N_\Delta={n}$",
        )
    raise KeyError(case_id)


def ordered_case_ids(frame: pd.DataFrame) -> list[str]:
    preferred = [
        "analytic_reference",
        "bulk_n21",
        "bulk_n31",
        "bulk_n41",
        "cohesive_ndelta21",
        "cohesive_ndelta41",
        "cohesive_ndelta81",
    ]
    present = set(frame["case_id"].unique())
    return [case_id for case_id in preferred if case_id in present]


def plot_database_convergence(convergence_dir: Path, out_dir: Path) -> dict[str, float]:
    force = pd.read_csv(convergence_dir / "database_convergence_force_curves.csv")
    damage = pd.read_csv(convergence_dir / "database_convergence_damage_curves.csv")
    summary = pd.read_csv(convergence_dir / "database_convergence_summary.csv")
    case_ids = ordered_case_ids(force)
    if len(case_ids) != 7:
        raise ValueError(f"Expected seven database-convergence cases, got {case_ids}")

    source = force[
        ["case_id", "family", "label", "Step", "LoadFactor", "U_load", "CohesiveOpeningForce_Y"]
    ].merge(
        damage[["case_id", "Step", "max_damage", "mean_damage"]],
        on=["case_id", "Step"],
        how="inner",
        validate="one_to_one",
    )
    source.to_csv(out_dir / "figure_database_convergence_source_data.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(180 * MM_TO_INCH, 59 * MM_TO_INCH))
    ax_force, ax_damage, ax_error = axes
    for case_id in case_ids:
        color, marker, label = case_style(case_id)
        force_case = force[force["case_id"] == case_id].sort_values("U_load")
        damage_case = damage[damage["case_id"] == case_id].sort_values("U_load")
        common = {
            "color": color,
            "label": label,
            "marker": marker,
            "markevery": max(1, force_case.shape[0] // 8),
            "markerfacecolor": "white" if marker else color,
            "markeredgewidth": 0.7,
            "zorder": 4 if case_id == "analytic_reference" else 2,
        }
        if case_id == "analytic_reference":
            common.update({"linestyle": "--", "linewidth": 1.7})
        ax_force.plot(
            force_case["U_load"],
            force_case["CohesiveOpeningForce_Y"],
            **common,
        )
        damage_common = dict(common)
        damage_common["markevery"] = max(1, damage_case.shape[0] // 8)
        ax_damage.plot(
            damage_case["U_load"],
            damage_case["max_damage"],
            **damage_common,
        )

    error_rows = summary[summary["family"].isin(["bulk", "cohesive"])].copy()
    bulk = error_rows[error_rows["family"] == "bulk"].sort_values("bulk_nominal_database_size")
    cohesive = error_rows[error_rows["family"] == "cohesive"].sort_values("cohesive_active_slice_size")
    ax_error.loglog(
        bulk["bulk_nominal_database_size"],
        bulk["force_curve_nrmse"],
        color=COLORS["bulk_31"],
        marker="o",
        markerfacecolor="white",
        label="Bulk: force NRMSE",
    )
    ax_error.loglog(
        bulk["bulk_nominal_database_size"],
        bulk["max_damage_curve_rmse"],
        color=COLORS["bulk_31"],
        marker="s",
        linestyle="--",
        markerfacecolor="white",
        label="Bulk: damage RMSE",
    )
    ax_error.loglog(
        cohesive["cohesive_active_slice_size"],
        cohesive["force_curve_nrmse"],
        color=COLORS["cohesive_41"],
        marker="D",
        markerfacecolor="white",
        label="Cohesive: force NRMSE",
    )
    ax_error.loglog(
        cohesive["cohesive_active_slice_size"],
        cohesive["max_damage_curve_rmse"],
        color=COLORS["cohesive_41"],
        marker="v",
        linestyle="--",
        markerfacecolor="white",
        label="Cohesive: damage RMSE",
    )

    ax_force.set_xlabel("Prescribed opening displacement")
    ax_force.set_ylabel("Cohesive opening force")
    ax_damage.set_xlabel("Prescribed opening displacement")
    ax_damage.set_ylabel(r"Maximum damage $D_{\max}$")
    ax_damage.set_ylim(-0.02, 1.02)
    ax_error.set_xlabel(r"Active database size $N_D$")
    ax_error.set_ylabel("Error against analytic reference")
    for ax, label in zip(axes, ("a", "b", "c"), strict=True):
        panel_label(ax, label)
        ax.grid(True, which="major", color="#D9D9D9", linewidth=0.5, alpha=0.8)
        ax.spines[["top", "right"]].set_visible(False)
    ax_force.legend(loc="best", frameon=False, handlelength=2.3)
    ax_error.legend(loc="best", frameon=False, handlelength=2.3)
    fig.subplots_adjust(left=0.072, right=0.995, bottom=0.23, top=0.92, wspace=0.34)
    save_all(fig, out_dir, "database_convergence_force_damage")
    plt.close(fig)

    metrics = {
        "bulk_finest_force_nrmse": float(bulk.iloc[-1]["force_curve_nrmse"]),
        "bulk_finest_damage_rmse": float(bulk.iloc[-1]["max_damage_curve_rmse"]),
        "cohesive_finest_force_nrmse": float(cohesive.iloc[-1]["force_curve_nrmse"]),
        "cohesive_finest_damage_rmse": float(cohesive.iloc[-1]["max_damage_curve_rmse"]),
    }
    return metrics


def loglog_slope(x: Iterable[float], y: Iterable[float]) -> float:
    x_values = np.asarray(list(x), dtype=np.float64)
    y_values = np.asarray(list(y), dtype=np.float64)
    return float(np.polyfit(np.log(x_values), np.log(y_values), deg=1)[0])


def plot_query_benchmark(query_dir: Path, out_dir: Path) -> dict[str, float]:
    summary = pd.read_csv(query_dir / "kdtree_query_summary.csv")
    correctness = pd.read_csv(query_dir / "kdtree_query_correctness.csv")
    fair_n_query = int(summary["n_query"].min())
    fair = summary[summary["n_query"] == fair_n_query].copy()

    fair.to_csv(out_dir / "figure_kdtree_query_source_data.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(180 * MM_TO_INCH, 64 * MM_TO_INCH))
    ax_time, ax_speedup, ax_per_query = axes
    method_styles = {
        "cKDTree": (COLORS["kdtree"], "o"),
        "Exhaustive NumPy": (COLORS["exhaustive"], "s"),
    }
    for method, frame in fair.groupby("method", sort=False):
        frame = frame.sort_values("database_size")
        color, marker = method_styles[method]
        lower = frame["median_query_time_s"] - frame["q1_query_time_s"]
        upper = frame["q3_query_time_s"] - frame["median_query_time_s"]
        ax_time.errorbar(
            frame["database_size"],
            frame["median_query_time_s"],
            yerr=np.vstack([lower, upper]),
            color=color,
            marker=marker,
            markerfacecolor="white",
            capsize=2.0,
            label=method,
        )
    speed = (
        fair.pivot(index="database_size", columns="method", values="median_query_time_s")
        .sort_index()
    )
    speedup = speed["Exhaustive NumPy"] / speed["cKDTree"]
    ax_speedup.semilogx(
        speedup.index,
        speedup.values,
        color=COLORS["kdtree"],
        marker="o",
        markerfacecolor="white",
    )
    ax_speedup.axhline(1.0, color="#777777", linestyle="--", linewidth=0.8)

    kd_fair = fair[fair["method"] == "cKDTree"].sort_values("database_size")
    lower = kd_fair["median_query_time_s"] - kd_fair["q1_query_time_s"]
    upper = kd_fair["q3_query_time_s"] - kd_fair["median_query_time_s"]
    ax_per_query.errorbar(
        kd_fair["database_size"],
        1.0e6 * kd_fair["median_query_time_s"] / fair_n_query,
        yerr=np.vstack(
            [
                1.0e6 * lower / fair_n_query,
                1.0e6 * upper / fair_n_query,
            ]
        ),
        color=COLORS["production"],
        marker="^",
        markerfacecolor="white",
        capsize=2.0,
    )

    ax_time.set_xscale("log")
    ax_time.set_yscale("log")
    ax_time.set_xlabel(r"Bulk database size $N_D^{b}$")
    ax_time.set_ylabel(r"Batch query time $T_{query}$ (s)")
    ax_time.legend(frameon=False, loc="best")
    ax_time.set_title("Exact query cost", pad=3.0)
    ax_speedup.set_xlabel(r"Bulk database size $N_D^{b}$")
    ax_speedup.set_ylabel("Exhaustive / cKDTree speed-up")
    ax_speedup.set_yscale("log")
    ax_speedup.set_title("Exact-search speed-up", pad=3.0)
    ax_per_query.set_xscale("log")
    ax_per_query.set_yscale("log")
    ax_per_query.set_xlabel(r"Bulk database size $N_D^{b}$")
    ax_per_query.set_ylabel(r"cKDTree time per bulk query ($\mu$s)")
    ax_per_query.set_title("cKDTree cost per query", pad=3.0)
    fig.suptitle(
        rf"Fixed bulk batch $N_q^{{b}}={fair_n_query}$; median and IQR",
        fontsize=8.5,
        y=0.995,
    )
    for ax, label in zip(axes, ("a", "b", "c"), strict=True):
        panel_label(ax, label)
        ax.grid(True, which="major", color="#D9D9D9", linewidth=0.5, alpha=0.8)
        ax.spines[["top", "right"]].set_visible(False)
    fig.subplots_adjust(left=0.073, right=0.995, bottom=0.21, top=0.85, wspace=0.34)
    save_all(fig, out_dir, "kdtree_strict_same_python_query")
    plt.close(fig)

    kd = fair[fair["method"] == "cKDTree"].sort_values("database_size")
    exhaustive = fair[fair["method"] == "Exhaustive NumPy"].sort_values("database_size")
    return {
        "fair_n_query": fair_n_query,
        "kdtree_empirical_slope": loglog_slope(
            kd["database_size"], kd["median_query_time_s"]
        ),
        "exhaustive_empirical_slope": loglog_slope(
            exhaustive["database_size"], exhaustive["median_query_time_s"]
        ),
        "maximum_measured_speedup": float(speedup.max()),
        "largest_database_size": int(fair["database_size"].max()),
        "bulk_batch_size": fair_n_query,
        "bulk_kdtree_time_per_query_min_us": float(
            1.0e6 * kd["median_query_time_s"].min() / fair_n_query
        ),
        "bulk_kdtree_time_per_query_max_us": float(
            1.0e6 * kd["median_query_time_s"].max() / fair_n_query
        ),
        "all_nearest_indices_identical": bool(correctness["same_indices"].all()),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--convergence-dir", type=Path, default=DEFAULT_CONVERGENCE_DIR)
    parser.add_argument("--query-dir", type=Path, default=DEFAULT_QUERY_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    configure_style()
    database_metrics = plot_database_convergence(args.convergence_dir, args.out_dir)
    query_metrics = plot_query_benchmark(args.query_dir, args.out_dir)
    metrics = {"database_convergence": database_metrics, "query_benchmark": query_metrics}
    (args.out_dir / "figure_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    print(json.dumps(metrics, indent=2), flush=True)
    print(args.out_dir, flush=True)


if __name__ == "__main__":
    main()
