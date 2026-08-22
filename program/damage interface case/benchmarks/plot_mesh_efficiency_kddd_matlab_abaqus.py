from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FixedLocator, LogFormatterMathtext, NullLocator


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BENCHMARK_ROOT = Path(__file__).resolve().parent
DEFAULT_EXP_ROOT = BENCHMARK_ROOT / "reference" / "mesh_efficiency"
DEFAULT_OUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "figures"
    / "mesh_efficiency_kddd_matlab_abaqus"
)

COLORS = {
    "kddd": "#E64B35",
    "matlab": "#3F454B",
    "abaqus": "#0072B2",
    "note": "#4D5963",
}


def _configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": [
                "Times New Roman",
                "Times",
                "Nimbus Roman No9 L",
                "Liberation Serif",
                "DejaVu Serif",
                "serif",
            ],
            "mathtext.fontset": "custom",
            "mathtext.rm": "Times New Roman",
            "mathtext.it": "Times New Roman:italic",
            "mathtext.bf": "Times New Roman:bold",
            "mathtext.cal": "Times New Roman",
            "mathtext.sf": "Times New Roman",
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.size": 12.0,
            "axes.titlesize": 12.0,
            "axes.labelsize": 12.0,
            "xtick.labelsize": 11.0,
            "ytick.labelsize": 11.0,
            "legend.fontsize": 10.5,
            "axes.linewidth": 0.9,
            "axes.spines.top": True,
            "axes.spines.right": True,
            "axes.grid": False,
            "legend.frameon": False,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.major.width": 0.9,
            "ytick.major.width": 0.9,
            "xtick.minor.width": 0.7,
            "ytick.minor.width": 0.7,
        }
    )


def _require_columns(
    frame: pd.DataFrame,
    required: set[str],
    path: Path,
) -> None:
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")


def _numeric(frame: pd.DataFrame, column: str) -> pd.Series:
    values = pd.to_numeric(frame[column], errors="coerce")
    if values.isna().any():
        raise ValueError(f"Column {column!r} contains non-numeric values.")
    return values.astype(float)


def _assert_unique_mesh_sizes(frame: pd.DataFrame, path: Path) -> None:
    duplicated = frame["n_elements"].duplicated(keep=False)
    if duplicated.any():
        values = sorted(frame.loc[duplicated, "n_elements"].astype(int).tolist())
        raise ValueError(f"{path} has duplicate element counts: {values}")


def load_kddd(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    _require_columns(
        frame,
        {
            "case",
            "mesh_name",
            "n_nodes",
            "n_elements",
            "n_interface_elements",
            "solver_iteration_wall_s",
            "total_iterations",
            "converged_all_steps",
        },
        path,
    )
    frame = frame.loc[frame["case"].eq("damage_no_memb")].copy()
    if frame.empty:
        raise ValueError(f"{path} contains no damage_no_memb rows.")
    rows = pd.DataFrame(
        {
            "method": "KDDD",
            "label": "KDDD (KD-tree accelerated)",
            "mesh_name": frame["mesh_name"].astype(str),
            "n_nodes": _numeric(frame, "n_nodes"),
            "n_elements": _numeric(frame, "n_elements"),
            "n_interface_elements": _numeric(
                frame,
                "n_interface_elements",
            ),
            "solver_loop_s": _numeric(
                frame,
                "solver_iteration_wall_s",
            ),
            "total_iterations": _numeric(
                frame,
                "total_iterations",
            ),
            "converged": frame["converged_all_steps"].astype(bool),
            "timing_scope": (
                "Inner nonlinear-iteration loop; mesh/setup, preprocessing, "
                "material-database generation and KD-tree construction excluded."
            ),
            "source_file": str(path.resolve()),
        }
    )
    rows["per_iteration_s"] = (
        rows["solver_loop_s"] / rows["total_iterations"]
    )
    rows["iteration_status"] = "converged"
    _assert_unique_mesh_sizes(rows, path)
    if not rows["converged"].all():
        raise ValueError("At least one KDDD mesh timing did not converge.")
    return rows.sort_values("n_elements").reset_index(drop=True)


def load_matlab(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    _require_columns(
        frame,
        {
            "mesh_name",
            "n_nodes",
            "n_elements",
            "n_interface_elements",
            "solver_inner_wall_s",
            "total_iterations",
            "mean_s_per_iteration",
        },
        path,
    )
    rows = pd.DataFrame(
        {
            "method": "Traditional DD",
            "label": "Traditional DD (MATLAB)",
            "mesh_name": frame["mesh_name"].astype(str),
            "n_nodes": _numeric(frame, "n_nodes"),
            "n_elements": _numeric(frame, "n_elements"),
            "n_interface_elements": _numeric(
                frame,
                "n_interface_elements",
            ),
            "solver_loop_s": _numeric(frame, "solver_inner_wall_s"),
            "total_iterations": _numeric(
                frame,
                "total_iterations",
            ),
            "per_iteration_s": _numeric(
                frame,
                "mean_s_per_iteration",
            ),
            "converged": False,
            "timing_scope": (
                "Legacy MATLAB brute-force inner iteration loop; setup and "
                "database generation excluded. Each run reached the 99-iteration "
                "recording cap without convergence."
            ),
            "source_file": str(path.resolve()),
        }
    )
    rows["iteration_status"] = "99 capped iterations; non-converged"
    _assert_unique_mesh_sizes(rows, path)
    if not rows["total_iterations"].eq(99).all():
        raise ValueError(
            "The archived MATLAB benchmark is expected to contain exactly "
            "99 capped iterations per mesh."
        )
    return rows.sort_values("n_elements").reset_index(drop=True)


def load_abaqus(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    _require_columns(
        frame,
        {
            "mesh_name",
            "n_nodes",
            "n_elements",
            "abaqus_solver_time_s",
            "abaqus_solver_time_source",
            "status",
        },
        path,
    )
    rows = pd.DataFrame(
        {
            "method": "Abaqus",
            "label": "Abaqus analysis CPU time",
            "mesh_name": frame["mesh_name"].astype(str),
            "n_nodes": _numeric(frame, "n_nodes"),
            "n_elements": _numeric(frame, "n_elements"),
            "n_interface_elements": np.nan,
            "solver_loop_s": _numeric(
                frame,
                "abaqus_solver_time_s",
            ),
            "total_iterations": pd.to_numeric(
                frame.get("abaqus_total_iterations"),
                errors="coerce",
            ),
            "per_iteration_s": np.nan,
            "converged": frame["status"].astype(str).eq("completed"),
            "timing_scope": (
                "Abaqus .dat analysis CPU time; shown only as an engineering "
                "context line and excluded from KDDD/MATLAB speedup ratios."
            ),
            "source_file": str(path.resolve()),
        }
    )
    rows["iteration_status"] = "completed Abaqus analysis"
    _assert_unique_mesh_sizes(rows, path)
    if not rows["converged"].all():
        raise ValueError("At least one Abaqus benchmark did not complete.")
    return rows.sort_values("n_elements").reset_index(drop=True)


def validate_pairing(
    kddd: pd.DataFrame,
    matlab: pd.DataFrame,
    abaqus: pd.DataFrame,
) -> pd.DataFrame:
    kddd_sizes = kddd["n_elements"].astype(int).tolist()
    matlab_sizes = matlab["n_elements"].astype(int).tolist()
    abaqus_sizes = abaqus["n_elements"].astype(int).tolist()
    if not (kddd_sizes == matlab_sizes == abaqus_sizes):
        raise ValueError(
            "KDDD, MATLAB and Abaqus element-count sequences do not match: "
            f"{kddd_sizes}, {matlab_sizes}, {abaqus_sizes}"
        )

    paired = kddd.merge(
        matlab,
        on="n_elements",
        suffixes=("_kddd", "_matlab"),
        validate="one_to_one",
    )
    for field in ("n_nodes", "n_interface_elements"):
        left = paired[f"{field}_kddd"].to_numpy(dtype=float)
        right = paired[f"{field}_matlab"].to_numpy(dtype=float)
        if not np.array_equal(left, right):
            raise ValueError(
                f"KDDD and MATLAB do not share the same {field} values."
            )
    paired["total_speedup"] = (
        paired["solver_loop_s_matlab"]
        / paired["solver_loop_s_kddd"]
    )
    paired["per_iteration_speedup"] = (
        paired["per_iteration_s_matlab"]
        / paired["per_iteration_s_kddd"]
    )
    return paired


def _draw_series(
    ax: plt.Axes,
    frame: pd.DataFrame,
    *,
    y: str,
    color: str,
    marker: str,
    linestyle: str,
) -> None:
    data = frame.dropna(subset=[y]).sort_values("n_elements")
    if data.empty:
        return
    ax.plot(
        data["n_elements"],
        data[y],
        color=color,
        marker=marker,
        linestyle=linestyle,
        linewidth=1.65,
        markersize=5.6,
        markeredgewidth=0.55,
        markeredgecolor="white",
        label=str(data["label"].iloc[0]),
        zorder=3,
    )


def _style_axis(ax: plt.Axes) -> None:
    ax.set_yscale("log")
    ax.grid(False, which="both")
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(mpl.rcParams["axes.linewidth"])
    ax.tick_params(
        axis="both",
        which="both",
        direction="in",
        top=True,
        right=True,
        labeltop=False,
        labelright=False,
        width=0.9,
        length=4.0,
    )


def _add_panel_labels(
    fig: plt.Figure,
    axes: np.ndarray,
) -> None:
    """Place panel labels above the axes without touching titles or ticks."""
    for ax, label in zip(axes, ("a", "b"), strict=True):
        fig.text(
            ax.get_position().x0 - 0.042,
            1.025,
            f"({label})",
            fontsize=13.0,
            fontweight="bold",
            va="top",
            ha="left",
        )


def _set_five_log_ticks(
    ax: plt.Axes,
    values: np.ndarray,
) -> None:
    positive = np.asarray(values, dtype=float)
    positive = positive[np.isfinite(positive) & (positive > 0.0)]
    if positive.size == 0:
        raise ValueError("Log-scale tick generation requires positive values.")
    minimum_exponent = int(np.floor(np.log10(positive.min())))
    maximum_exponent = int(np.ceil(np.log10(positive.max())))
    exponents = np.ceil(
        np.linspace(minimum_exponent, maximum_exponent, 5)
    ).astype(int)
    if np.unique(exponents).size != 5:
        raise ValueError(
            "The plotted range is too narrow for five distinct decade ticks."
        )
    ticks = np.power(10.0, exponents)
    ax.set_ylim(float(ticks[0]), float(ticks[-1]))
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_major_formatter(LogFormatterMathtext(base=10.0))
    ax.yaxis.set_minor_locator(NullLocator())


def make_figure(
    kddd: pd.DataFrame,
    matlab: pd.DataFrame,
    abaqus: pd.DataFrame,
) -> plt.Figure:
    width_in = 183.0 / 25.4
    height_in = 90.0 / 25.4
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(width_in, height_in),
    )

    _draw_series(
        axes[0],
        kddd,
        y="solver_loop_s",
        color=COLORS["kddd"],
        marker="o",
        linestyle="-",
    )
    _draw_series(
        axes[0],
        matlab,
        y="solver_loop_s",
        color=COLORS["matlab"],
        marker="s",
        linestyle="-",
    )
    _draw_series(
        axes[0],
        abaqus,
        y="solver_loop_s",
        color=COLORS["abaqus"],
        marker="^",
        linestyle="-.",
    )
    axes[0].set_title(
        "Recorded solver-loop time",
        loc="center",
        pad=5.0,
        fontweight="normal",
    )
    axes[0].set_xlabel("Element count")
    axes[0].set_ylabel("Time (s)")

    _draw_series(
        axes[1],
        kddd,
        y="per_iteration_s",
        color=COLORS["kddd"],
        marker="o",
        linestyle="-",
    )
    _draw_series(
        axes[1],
        matlab,
        y="per_iteration_s",
        color=COLORS["matlab"],
        marker="s",
        linestyle="-",
    )
    axes[1].set_title(
        "Per-iteration solver-loop cost",
        loc="center",
        pad=5.0,
        fontweight="normal",
    )
    axes[1].set_xlabel("Element count")
    axes[1].set_ylabel("Time per iteration (s)")

    sizes = kddd["n_elements"].to_numpy(dtype=float)
    x_tick_min = float(np.floor(sizes.min() / 50.0) * 50.0)
    x_tick_max = float(np.ceil(sizes.max() / 50.0) * 50.0)
    x_ticks = np.linspace(x_tick_min, x_tick_max, 5)
    x_padding = 0.05 * float(x_tick_max - x_tick_min)
    for ax in axes:
        _style_axis(ax)
        ax.set_xticks(x_ticks)
        ax.set_xticklabels([f"{value:.0f}" for value in x_ticks])
        ax.set_xlim(
            x_tick_min - x_padding,
            x_tick_max + x_padding,
        )

    all_total = np.concatenate(
        [
            kddd["solver_loop_s"].to_numpy(dtype=float),
            matlab["solver_loop_s"].to_numpy(dtype=float),
            abaqus["solver_loop_s"].to_numpy(dtype=float),
        ]
    )
    _set_five_log_ticks(axes[0], all_total)
    all_per_iteration = np.concatenate(
        [
            kddd["per_iteration_s"].to_numpy(dtype=float),
            matlab["per_iteration_s"].to_numpy(dtype=float),
        ]
    )
    _set_five_log_ticks(axes[1], all_per_iteration)

    legend_handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(
        legend_handles,
        legend_labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.018),
        ncol=3,
        fontsize=10.0,
        handlelength=2.0,
        columnspacing=1.4,
        frameon=False,
    )
    fig.subplots_adjust(
        left=0.085,
        right=0.995,
        top=0.88,
        bottom=0.27,
        wspace=0.34,
    )
    _add_panel_labels(fig, axes)
    return fig


def build_source_data(
    kddd: pd.DataFrame,
    matlab: pd.DataFrame,
    abaqus: pd.DataFrame,
    paired: pd.DataFrame,
) -> pd.DataFrame:
    lookup = paired.set_index("n_elements")[
        ["total_speedup", "per_iteration_speedup"]
    ]
    rows = pd.concat([kddd, matlab, abaqus], ignore_index=True)
    rows["total_speedup_matlab_over_kddd"] = rows["n_elements"].map(
        lookup["total_speedup"]
    )
    rows["per_iteration_speedup_matlab_over_kddd"] = rows[
        "n_elements"
    ].map(lookup["per_iteration_speedup"])
    rows["plotted_panel_a"] = True
    rows["plotted_panel_b"] = rows["method"].ne("Abaqus")
    return rows


def save_figure(
    fig: plt.Figure,
    output_dir: Path,
    stem: str,
) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "svg": output_dir / f"{stem}.svg",
        "pdf": output_dir / f"{stem}.pdf",
        "png": output_dir / f"{stem}.png",
        "tiff": output_dir / f"{stem}.tiff",
    }
    fig.savefig(outputs["svg"], bbox_inches="tight")
    fig.savefig(outputs["pdf"], bbox_inches="tight")
    fig.savefig(outputs["png"], dpi=600, bbox_inches="tight")
    fig.savefig(
        outputs["tiff"],
        dpi=600,
        bbox_inches="tight",
        pil_kwargs={"compression": "tiff_lzw"},
    )
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Plot archived mesh-efficiency timings for KDDD, the legacy "
            "MATLAB brute-force data-driven solver, and Abaqus."
        )
    )
    parser.add_argument("--exp-root", type=Path, default=DEFAULT_EXP_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--stem",
        default="mesh_efficiency_kddd_matlab_abaqus",
    )
    args = parser.parse_args()

    _configure_style()
    exp_root = args.exp_root.expanduser().resolve()
    paths = {
        "kddd": exp_root / "python_mesh_efficiency_summary.csv",
        "matlab": exp_root / "matlab_pure_bruteforce_summary.csv",
        "abaqus": exp_root / "abaqus_cyclic_solver_observed.csv",
    }
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Required archived timing files are missing:\n"
            + "\n".join(missing)
        )

    kddd = load_kddd(paths["kddd"])
    matlab = load_matlab(paths["matlab"])
    abaqus = load_abaqus(paths["abaqus"])
    paired = validate_pairing(kddd, matlab, abaqus)
    fig = make_figure(kddd, matlab, abaqus)

    output_dir = args.output_dir.expanduser().resolve()
    source = build_source_data(kddd, matlab, abaqus, paired)
    source_path = output_dir / f"{args.stem}_source.csv"
    speedup_path = output_dir / f"{args.stem}_speedup.csv"
    manifest_path = output_dir / f"{args.stem}_manifest.json"
    output_dir.mkdir(parents=True, exist_ok=True)
    source.to_csv(source_path, index=False)
    paired[
        [
            "n_elements",
            "n_nodes_kddd",
            "n_interface_elements_kddd",
            "solver_loop_s_kddd",
            "solver_loop_s_matlab",
            "total_iterations_kddd",
            "total_iterations_matlab",
            "per_iteration_s_kddd",
            "per_iteration_s_matlab",
            "total_speedup",
            "per_iteration_speedup",
        ]
    ].to_csv(speedup_path, index=False)
    outputs = save_figure(fig, output_dir, args.stem)
    plt.close(fig)

    manifest: dict[str, Any] = {
        "core_conclusion": (
            "Across the same three controlled S-interface meshes, KDDD "
            "reduces per-iteration solver-loop cost by approximately "
            "5.7e3-6.7e3 relative to the archived legacy MATLAB brute-force "
            "implementation."
        ),
        "claim_boundary": (
            "The MATLAB runs reached the 99-iteration recording cap without "
            "convergence, so total solver-loop speedups combine iteration-cost "
            "and iteration-count differences. Per-iteration speedup is the "
            "primary algorithmic evidence. This mesh family is not the full "
            "Job-2/Job-3 physical-validation model."
        ),
        "sources": {key: str(path) for key, path in paths.items()},
        "outputs": {
            key: str(path)
            for key, path in {
                **outputs,
                "source_csv": source_path,
                "speedup_csv": speedup_path,
            }.items()
        },
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    for key, path in {
        **outputs,
        "source_csv": source_path,
        "speedup_csv": speedup_path,
        "manifest": manifest_path,
    }.items():
        print(f"{key}={path}")


if __name__ == "__main__":
    main()
