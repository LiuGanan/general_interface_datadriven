from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path
from types import ModuleType
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BENCHMARK_ROOT = Path(__file__).resolve().parent
DEFAULT_SOURCE_ROOT = BENCHMARK_ROOT
DEFAULT_OUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "figures"
    / "computational_efficiency_extensions_times_new_roman"
)
PANEL_WSPACE = 0.50
PANEL_LABEL_Y = 1.16
PANEL_LABEL_FIGURE_Y = 1.035


def _load_original_plot_module(source_root: Path) -> ModuleType:
    script = source_root / "plot_computational_efficiency_extensions.py"
    if not script.is_file():
        raise FileNotFoundError(f"Original plotting script not found: {script}")
    spec = importlib.util.spec_from_file_location(
        "_computational_efficiency_original",
        script,
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load plotting script: {script}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _configure_times_new_roman() -> None:
    """Use Times New Roman for both ordinary text and mathtext glyphs."""
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman"],
            "mathtext.fontset": "custom",
            "mathtext.rm": "Times New Roman",
            "mathtext.it": "Times New Roman:italic",
            "mathtext.bf": "Times New Roman:bold",
            "mathtext.sf": "Times New Roman",
            "mathtext.tt": "Times New Roman",
            "mathtext.cal": "Times New Roman:italic",
            "mathtext.fallback": "stix",
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _format_database_tick(value: float, _position: int) -> str:
    magnitude = abs(float(value))
    if magnitude >= 1.0e6:
        scaled = value / 1.0e6
        return f"{scaled:.1f}M" if abs(scaled) < 10.0 else f"{scaled:.0f}M"
    if magnitude >= 1.0e3:
        scaled = value / 1.0e3
        return f"{scaled:.1f}k" if abs(scaled) < 10.0 else f"{scaled:.0f}k"
    return f"{value:.0f}"


def _format_scientific_tick(value: float, _position: int) -> str:
    if not np.isfinite(value) or value <= 0.0:
        return ""
    exponent = int(math.floor(math.log10(value)))
    mantissa = value / (10.0**exponent)
    if np.isclose(mantissa, 1.0, rtol=0.04):
        return rf"$10^{{{exponent}}}$"
    return rf"${mantissa:.2g}\times10^{{{exponent}}}$"


def _format_plain_scaled_tick(
    value: float,
    _position: int,
    *,
    scale: float = 1.0,
) -> str:
    """Show a scaled tick as an ordinary number; the multiplier lives in the label."""
    scaled = float(value) / float(scale)
    if not np.isfinite(scaled):
        return ""
    nearest_integer = round(scaled)
    if np.isclose(scaled, nearest_integer, rtol=0.0, atol=1.0e-10):
        return f"{int(nearest_integer)}"
    magnitude = abs(scaled)
    if magnitude >= 100.0:
        decimals = 0
    elif magnitude >= 10.0:
        decimals = 1
    elif magnitude >= 1.0:
        decimals = 2
    elif magnitude >= 0.1:
        decimals = 3
    else:
        decimals = 4
    formatted = f"{scaled:.{decimals}f}"
    if decimals == 0:
        return formatted
    return formatted.rstrip("0").rstrip(".")


def _copy_error_curve(
    target: plt.Axes,
    source: mpl.lines.Line2D,
    *,
    label: str,
) -> mpl.lines.Line2D:
    (line,) = target.plot(
        source.get_xdata(),
        source.get_ydata(),
        color=source.get_color(),
        linestyle=source.get_linestyle(),
        linewidth=source.get_linewidth(),
        marker=source.get_marker(),
        markersize=source.get_markersize(),
        markerfacecolor=source.get_markerfacecolor(),
        markeredgecolor=source.get_markeredgecolor(),
        markeredgewidth=source.get_markeredgewidth(),
        label=label,
    )
    return line


def _plot_database_convergence_family(
    plot_module: ModuleType,
    *,
    force: pd.DataFrame,
    damage: pd.DataFrame,
    summary: pd.DataFrame,
    family: str,
    out_dir: Path,
) -> None:
    """Plot one self-contained convergence triptych for a database family."""
    if family not in {"bulk", "cohesive"}:
        raise ValueError(f"Unsupported database family: {family}")

    family_case_ids = (
        ["bulk_n21", "bulk_n31", "bulk_n41"]
        if family == "bulk"
        else ["cohesive_ndelta21", "cohesive_ndelta41", "cohesive_ndelta81"]
    )
    case_ids = ["analytic_reference", *family_case_ids]
    present = set(force["case_id"].astype(str).unique())
    missing = [case_id for case_id in case_ids if case_id not in present]
    if missing:
        raise ValueError(f"Missing {family} convergence cases: {missing}")

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(180 * plot_module.MM_TO_INCH, 59 * plot_module.MM_TO_INCH),
    )
    ax_force, ax_damage, ax_error = axes

    for case_id in case_ids:
        color, marker, label = plot_module.case_style(case_id)
        force_case = force[force["case_id"] == case_id].sort_values("U_load")
        damage_case = damage[damage["case_id"] == case_id].sort_values("U_load")
        common: dict[str, Any] = {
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

    error_rows = summary[summary["family"] == family].copy()
    if family == "bulk":
        error_rows = error_rows.sort_values("bulk_nominal_database_size")
        x_values = error_rows["bulk_nominal_database_size"]
        x_label = r"Bulk database states $N_D^b$ ($\times 10^3$)"
        color = plot_module.COLORS["bulk_31"]
        force_marker, damage_marker = "o", "s"
        legend_location = "upper left"
        y_values = np.r_[
            error_rows["force_curve_nrmse"].to_numpy(),
            error_rows["max_damage_curve_rmse"].to_numpy(),
        ]
        ax_error.set_ylim(0.70 * y_values.min(), 4.00 * y_values.max())
        stem = "database_convergence_bulk"
    else:
        error_rows = error_rows.sort_values("cohesive_active_slice_size")
        x_values = error_rows["cohesive_active_slice_size"]
        x_label = r"Cohesive active-slice states $N_D^c$ ($\times 10^3$)"
        color = plot_module.COLORS["cohesive_41"]
        force_marker, damage_marker = "D", "v"
        legend_location = "lower left"
        y_values = np.r_[
            error_rows["force_curve_nrmse"].to_numpy(),
            error_rows["max_damage_curve_rmse"].to_numpy(),
        ]
        ax_error.set_ylim(0.25 * y_values.min(), 1.20 * y_values.max())
        stem = "database_convergence_cohesive"

    ax_error.loglog(
        x_values,
        error_rows["force_curve_nrmse"],
        color=color,
        marker=force_marker,
        markerfacecolor="white",
        label="Force NRMSE",
    )
    ax_error.loglog(
        x_values,
        error_rows["max_damage_curve_rmse"],
        color=color,
        marker=damage_marker,
        linestyle="--",
        markerfacecolor="white",
        label=r"$d_{\max}$ RMSE",
    )

    ax_force.set_xlabel("Prescribed opening displacement")
    ax_force.set_ylabel("Cohesive opening force")
    ax_damage.set_xlabel("Prescribed opening displacement")
    ax_damage.set_ylabel(r"Maximum damage $d_{\max}$")
    ax_damage.set_ylim(-0.02, 1.02)
    ax_error.set_xlabel(x_label)
    ax_error.set_ylabel(
        r"Error against analytic reference ($\times 10^{-3}$)"
    )
    ax_force.legend(
        loc="lower right",
        frameon=False,
        handlelength=2.1,
        borderaxespad=0.35,
    )
    ax_error.legend(
        loc=legend_location,
        frameon=False,
        handlelength=1.8,
        borderaxespad=0.35,
    )

    panel_labels = ("a", "b", "c") if family == "bulk" else ("d", "e", "f")
    for ax, label in zip(axes, panel_labels, strict=True):
        plot_module.panel_label(ax, label)
        ax.grid(False, which="both")

    fig.subplots_adjust(
        left=0.072,
        right=0.995,
        bottom=0.23,
        top=0.92,
        wspace=PANEL_WSPACE,
    )
    plot_module.save_all(fig, out_dir, stem)
    plt.close(fig)


def _plot_database_convergence_split(
    plot_module: ModuleType,
    convergence_dir: Path,
    out_dir: Path,
) -> dict[str, float]:
    """Create separate three-panel Bulk and Cohesive convergence figures."""
    force = pd.read_csv(
        convergence_dir / "database_convergence_force_curves.csv"
    )
    damage = pd.read_csv(
        convergence_dir / "database_convergence_damage_curves.csv"
    )
    summary = pd.read_csv(convergence_dir / "database_convergence_summary.csv")

    source = force[
        [
            "case_id",
            "family",
            "label",
            "Step",
            "LoadFactor",
            "U_load",
            "CohesiveOpeningForce_Y",
        ]
    ].merge(
        damage[["case_id", "Step", "max_damage", "mean_damage"]],
        on=["case_id", "Step"],
        how="inner",
        validate="one_to_one",
    )
    source.to_csv(
        out_dir / "figure_database_convergence_source_data.csv",
        index=False,
    )

    for family in ("bulk", "cohesive"):
        _plot_database_convergence_family(
            plot_module,
            force=force,
            damage=damage,
            summary=summary,
            family=family,
            out_dir=out_dir,
        )

    bulk = summary[summary["family"] == "bulk"].sort_values(
        "bulk_nominal_database_size"
    )
    cohesive = summary[summary["family"] == "cohesive"].sort_values(
        "cohesive_active_slice_size"
    )
    return {
        "bulk_finest_force_nrmse": float(
            bulk.iloc[-1]["force_curve_nrmse"]
        ),
        "bulk_finest_damage_rmse": float(
            bulk.iloc[-1]["max_damage_curve_rmse"]
        ),
        "cohesive_finest_force_nrmse": float(
            cohesive.iloc[-1]["force_curve_nrmse"]
        ),
        "cohesive_finest_damage_rmse": float(
            cohesive.iloc[-1]["max_damage_curve_rmse"]
        ),
    }


def _configure_database_convergence_panel_c(fig: plt.Figure) -> None:
    """Use independent top/bottom x-axes with one shared error y-axis."""
    if len(fig.axes) != 3:
        return
    ax_cohesive = fig.axes[2]
    original_ylim = ax_cohesive.get_ylim()
    original_lines = list(ax_cohesive.get_lines())
    ax_cohesive.clear()
    ax_bulk = ax_cohesive.twiny()

    legend_handles: list[mpl.lines.Line2D] = []
    legend_labels: list[str] = []
    for source in original_lines:
        source_label = str(source.get_label())
        if source_label.startswith("Bulk:"):
            metric = source_label.split(":", maxsplit=1)[1].strip()
            legend_handles.append(
                _copy_error_curve(
                    ax_bulk,
                    source,
                    label=f"Bulk, {metric}",
                )
            )
            legend_labels.append(f"Bulk, {metric}")
        elif source_label.startswith("Cohesive:"):
            metric = source_label.split(":", maxsplit=1)[1].strip()
            legend_handles.append(
                _copy_error_curve(
                    ax_cohesive,
                    source,
                    label=f"Cohesive, {metric}",
                )
            )
            legend_labels.append(f"Cohesive, {metric}")

    for ax in (ax_cohesive, ax_bulk):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylim(original_ylim)
        ax.grid(False, which="both")
        ax.spines["right"].set_visible(False)

    ax_cohesive.set_xlabel(
        r"Cohesive active-slice states $N_D^c$ ($\times 10^3$)"
    )
    ax_cohesive.set_ylabel(
        r"Error against analytic reference ($\times 10^{-3}$)"
    )
    ax_cohesive.spines["top"].set_visible(False)
    ax_cohesive.spines["bottom"].set_visible(True)

    ax_bulk.set_xlabel(
        r"Bulk database states $N_D^b$ ($\times 10^3$)",
        labelpad=4.0,
    )
    ax_bulk.xaxis.set_label_position("top")
    ax_bulk.tick_params(
        axis="x",
        top=True,
        labeltop=True,
        bottom=False,
        labelbottom=False,
    )
    ax_bulk.yaxis.set_visible(False)
    ax_bulk.spines["bottom"].set_visible(False)
    ax_bulk.spines["top"].set_visible(True)
    ax_bulk.spines["left"].set_visible(False)

    ax_cohesive.legend(
        legend_handles,
        legend_labels,
        loc="center",
        ncol=2,
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=0.96,
        handlelength=1.7,
        columnspacing=0.9,
        handletextpad=0.5,
        borderaxespad=0.2,
        fontsize=6.2,
    )


def _align_panel_labels(fig: plt.Figure, stem: str) -> None:
    """Place the requested panel sequence above all axes and titles."""
    if len(fig.axes) < 3:
        return
    labels = (
        ("(d)", "(e)", "(f)")
        if stem == "database_convergence_cohesive"
        else ("(a)", "(b)", "(c)")
    )
    removable_labels = {"(a)", "(b)", "(c)", "(d)", "(e)", "(f)"}
    for ax in fig.axes:
        for artist in list(ax.texts):
            if artist.get_text() in removable_labels:
                artist.remove()

    for ax, label in zip(fig.axes[:3], labels, strict=True):
        fig.text(
            ax.get_position().x0 - 0.040,
            PANEL_LABEL_FIGURE_Y,
            label,
            fontsize=9.0,
            fontweight="bold",
            va="top",
            ha="left",
        )


def _show_box_spines(ax: plt.Axes) -> None:
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(mpl.rcParams["axes.linewidth"])


def _apply_boxed_axes_style(fig: plt.Figure, stem: str) -> None:
    """Close each panel; draw ticks inward while keeping labels outside."""
    if stem == "database_convergence_force_damage" and len(fig.axes) == 4:
        ax_a, ax_b, ax_cohesive, ax_bulk = fig.axes
        for ax in (ax_a, ax_b):
            _show_box_spines(ax)
            ax.tick_params(
                axis="both",
                which="both",
                direction="in",
                top=True,
                right=True,
                labeltop=False,
                labelright=False,
            )

        # The cohesive host supplies left/right/bottom; the bulk twin supplies top.
        _show_box_spines(ax_cohesive)
        ax_cohesive.spines["top"].set_visible(False)
        ax_cohesive.tick_params(
            axis="x",
            which="both",
            direction="in",
            top=False,
            bottom=True,
            labeltop=False,
            labelbottom=True,
        )
        ax_cohesive.tick_params(
            axis="y",
            which="both",
            direction="in",
            left=True,
            right=True,
            labelleft=True,
            labelright=False,
        )

        _show_box_spines(ax_bulk)
        ax_bulk.spines["left"].set_visible(False)
        ax_bulk.spines["right"].set_visible(False)
        ax_bulk.spines["bottom"].set_visible(False)
        ax_bulk.tick_params(
            axis="x",
            which="both",
            direction="in",
            top=True,
            bottom=False,
            labeltop=True,
            labelbottom=False,
        )
        ax_bulk.tick_params(
            axis="y",
            which="both",
            left=False,
            right=False,
            labelleft=False,
            labelright=False,
        )
        return

    for ax in fig.axes:
        _show_box_spines(ax)
        ax.tick_params(
            axis="both",
            which="both",
            direction="in",
            top=True,
            right=True,
            labeltop=False,
            labelright=False,
        )


def _apply_plain_axis_notation(fig: plt.Figure, stem: str) -> None:
    """Move common powers of ten into axis labels and keep tick text numeric."""
    if stem in {
        "database_convergence_bulk",
        "database_convergence_cohesive",
    }:
        if len(fig.axes) != 3:
            return
        ax_error = fig.axes[2]
        ax_error.xaxis.set_major_formatter(
            mticker.FuncFormatter(
                lambda value, position: _format_plain_scaled_tick(
                    value,
                    position,
                    scale=1.0e3,
                )
            )
        )
        ax_error.yaxis.set_major_formatter(
            mticker.FuncFormatter(
                lambda value, position: _format_plain_scaled_tick(
                    value,
                    position,
                    scale=1.0e-3,
                )
            )
        )
    elif stem == "database_convergence_force_damage":
        if len(fig.axes) != 4:
            return
        _, _, ax_cohesive, ax_bulk = fig.axes
        for ax in (ax_cohesive, ax_bulk):
            ax.xaxis.set_major_formatter(
                mticker.FuncFormatter(
                    lambda value, position: _format_plain_scaled_tick(
                        value,
                        position,
                        scale=1.0e3,
                    )
                )
            )
            ax.yaxis.set_major_formatter(
                mticker.FuncFormatter(
                    lambda value, position: _format_plain_scaled_tick(
                        value,
                        position,
                        scale=1.0e-3,
                    )
                )
            )
    elif stem == "kdtree_strict_same_python_query":
        if len(fig.axes) != 3:
            return
        ax_a, ax_b, ax_c = fig.axes
        for ax in (ax_a, ax_b, ax_c):
            ax.set_xlabel(
                r"Bulk database states $N_D^b$ ($\times 10^3$)"
            )
            ax.xaxis.set_major_formatter(
                mticker.FuncFormatter(
                    lambda value, position: _format_plain_scaled_tick(
                        value,
                        position,
                        scale=1.0e3,
                    )
                )
            )
        ax_a.set_title(r"$N_q^b=64$; median and IQR", pad=3.0)
        ax_c.set_title(r"$N_q^b=2048$; median and IQR", pad=3.0)
        ax_a.set_ylabel(
            r"Bulk batch query time $T_{\mathrm{query}}^b$ "
            r"($\times 10^{-3}\,\mathrm{s}$)"
        )
        ax_b.set_ylabel("Exhaustive / cKDTree speed-up")
        ax_c.set_ylabel(r"cKDTree time per bulk query ($\mu$s)")
        ax_a.yaxis.set_major_formatter(
            mticker.FuncFormatter(
                lambda value, position: _format_plain_scaled_tick(
                    value,
                    position,
                    scale=1.0e-3,
                )
            )
        )
        for ax in (ax_b, ax_c):
            ax.yaxis.set_major_formatter(
                mticker.FuncFormatter(_format_plain_scaled_tick)
            )


def _visible_major_tick_count(axis: mpl.axis.Axis, limits: tuple[float, float]) -> int:
    lower, upper = sorted(float(value) for value in limits)
    tolerance = 1.0e-10 * max(1.0, abs(lower), abs(upper))
    return sum(
        lower - tolerance <= float(value) <= upper + tolerance
        for value in axis.get_majorticklocs()
        if np.isfinite(value)
    )


def _linear_five_ticks(lower: float, upper: float) -> np.ndarray:
    if not np.isfinite(lower) or not np.isfinite(upper) or upper <= lower:
        return np.linspace(0.0, 1.0, 5)
    span = upper - lower
    rounding_unit = 10.0 ** math.floor(math.log10(span))
    rounded_lower = math.floor(lower / rounding_unit) * rounding_unit
    rounded_upper = math.ceil(upper / rounding_unit) * rounding_unit
    if np.isclose(rounded_lower, rounded_upper):
        rounded_upper = rounded_lower + rounding_unit
    return np.linspace(rounded_lower, rounded_upper, 5)


def _nice_log_five_ticks(limits: tuple[float, float]) -> np.ndarray:
    lower, upper = sorted(float(value) for value in limits)
    if lower <= 0.0 or not np.isfinite(lower) or not np.isfinite(upper):
        return np.geomspace(1.0, 1.0e4, 5)
    candidates: list[float] = []
    minimum_exponent = int(math.floor(math.log10(lower))) - 1
    maximum_exponent = int(math.ceil(math.log10(upper))) + 1
    for exponent in range(minimum_exponent, maximum_exponent + 1):
        for mantissa in (1.0, 2.0, 5.0):
            value = mantissa * (10.0**exponent)
            if lower <= value <= upper:
                candidates.append(value)
    candidates = sorted(set(candidates))
    if len(candidates) < 5:
        return np.geomspace(lower, upper, 5)
    indices = np.rint(np.linspace(0, len(candidates) - 1, 5)).astype(int)
    return np.asarray([candidates[index] for index in indices], dtype=float)


def _set_axis_to_five_ticks(
    ax: plt.Axes,
    *,
    direction: str,
) -> None:
    axis = ax.xaxis if direction == "x" else ax.yaxis
    limits = ax.get_xlim() if direction == "x" else ax.get_ylim()
    axis.set_minor_locator(mticker.NullLocator())
    if _visible_major_tick_count(axis, limits) == 5:
        return

    data_limits = (
        ax.dataLim.intervalx if direction == "x" else ax.dataLim.intervaly
    )
    lower, upper = sorted(float(value) for value in data_limits)
    scale = ax.get_xscale() if direction == "x" else ax.get_yscale()
    if scale == "log":
        if lower <= 0.0 or not np.isfinite(lower) or not np.isfinite(upper):
            lower, upper = sorted(float(value) for value in limits)
        label = axis.get_label().get_text().lower()
        if "database size" in label:
            ticks = np.geomspace(lower, upper, 5)
            axis.set_major_formatter(mticker.FuncFormatter(_format_database_tick))
        else:
            ticks = _nice_log_five_ticks(limits)
            axis.set_major_formatter(mticker.FuncFormatter(_format_scientific_tick))
        axis.set_major_locator(mticker.FixedLocator(ticks))
    else:
        ticks = _linear_five_ticks(lower, upper)
        axis.set_major_locator(mticker.FixedLocator(ticks))
        view_lower, view_upper = sorted(float(value) for value in limits)
        expanded = (min(view_lower, ticks[0]), max(view_upper, ticks[-1]))
        if direction == "x":
            ax.set_xlim(*expanded)
        else:
            ax.set_ylim(*expanded)


def _install_five_tick_export(plot_module: ModuleType) -> None:
    original_save_all = plot_module.save_all

    def panel_label_with_parentheses(ax: plt.Axes, label: str) -> None:
        ax.text(
            -0.17,
            PANEL_LABEL_Y,
            f"({label})",
            transform=ax.transAxes,
            fontsize=9.0,
            fontweight="bold",
            va="top",
            ha="left",
        )

    def save_all_with_five_ticks(
        fig: plt.Figure,
        out_dir: Path,
        stem: str,
    ) -> None:
        fig.canvas.draw()
        if stem == "database_convergence_force_damage":
            _configure_database_convergence_panel_c(fig)
        for ax in fig.axes:
            _set_axis_to_five_ticks(ax, direction="x")
            _set_axis_to_five_ticks(ax, direction="y")
            ax.grid(False, which="both")
        _apply_plain_axis_notation(fig, stem)
        _apply_boxed_axes_style(fig, stem)
        # Use one shared GridSpec spacing value so the a-b and b-c gaps match.
        fig.subplots_adjust(wspace=PANEL_WSPACE)
        _align_panel_labels(fig, stem)
        fig.canvas.draw()
        original_save_all(fig, out_dir, stem)

    plot_module.panel_label = panel_label_with_parentheses
    plot_module.save_all = save_all_with_five_ticks


def _plot_query_benchmark_legacy(
    plot_module: ModuleType,
    query_dir: Path,
    out_dir: Path,
) -> dict[str, float | int | bool]:
    """Reproduce the supplied three-panel query figure without changing its data."""
    summary = pd.read_csv(query_dir / "kdtree_query_summary.csv")
    correctness = pd.read_csv(query_dir / "kdtree_query_correctness.csv")
    fair_n_query = int(summary["n_query"].min())
    fair = summary[summary["n_query"] == fair_n_query].copy()
    production = summary[
        summary["method"].astype(str).str.contains("large batch", case=False)
    ].copy()
    if production.empty:
        raise ValueError("The 2048-query cKDTree large-batch rows are missing.")

    fair.to_csv(out_dir / "figure_kdtree_query_source_data.csv", index=False)
    production.to_csv(
        out_dir / "figure_kdtree_production_source_data.csv",
        index=False,
    )

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(180 * plot_module.MM_TO_INCH, 59 * plot_module.MM_TO_INCH),
    )
    ax_time, ax_speedup, ax_production = axes
    method_styles = {
        "cKDTree": (plot_module.COLORS["kdtree"], "o"),
        "Exhaustive NumPy": (plot_module.COLORS["exhaustive"], "s"),
    }
    for method, frame in fair.groupby("method", sort=False):
        frame = frame.sort_values("database_size")
        color, marker = method_styles[str(method)]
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
            label=str(method),
        )

    speed = fair.pivot(
        index="database_size",
        columns="method",
        values="median_query_time_s",
    ).sort_index()
    speedup = speed["Exhaustive NumPy"] / speed["cKDTree"]
    ax_speedup.semilogx(
        speedup.index,
        speedup.values,
        color=plot_module.COLORS["kdtree"],
        marker="o",
        markerfacecolor="white",
    )
    ax_speedup.axhline(
        1.0,
        color="#777777",
        linestyle="--",
        linewidth=0.8,
    )

    production = production.sort_values("database_size")
    lower = production["median_query_time_s"] - production["q1_query_time_s"]
    upper = production["q3_query_time_s"] - production["median_query_time_s"]
    ax_production.errorbar(
        production["database_size"],
        1.0e6 * production["median_query_time_s"] / production["n_query"],
        yerr=np.vstack(
            [
                1.0e6 * lower / production["n_query"],
                1.0e6 * upper / production["n_query"],
            ]
        ),
        color=plot_module.COLORS["production"],
        marker="^",
        markerfacecolor="white",
        capsize=2.0,
    )

    ax_time.set_xscale("log")
    ax_time.set_yscale("log")
    ax_time.set_xlabel(r"Database size $N_D$")
    ax_time.set_ylabel(r"Batch query time $T_{query}$ (s)")
    ax_time.legend(frameon=False, loc="center right")
    ax_time.set_title(rf"$N_q={fair_n_query}$; median and IQR", pad=3.0)
    ax_speedup.set_xlabel(r"Database size $N_D$")
    ax_speedup.set_ylabel("Exhaustive / cKDTree speed-up")
    ax_speedup.set_yscale("log")
    ax_production.set_xscale("log")
    ax_production.set_yscale("log")
    ax_production.set_xlabel(r"Database size $N_D$")
    ax_production.set_ylabel(r"cKDTree time per query ($\mu$s)")
    ax_production.set_title(
        rf"$N_q={int(production['n_query'].iloc[0])}$; median and IQR",
        pad=3.0,
    )
    for ax, label in zip(axes, ("d", "e", "f"), strict=True):
        plot_module.panel_label(ax, label)
        ax.grid(
            True,
            which="major",
            color="#D9D9D9",
            linewidth=0.5,
            alpha=0.8,
        )
        ax.spines[["top", "right"]].set_visible(False)
    fig.subplots_adjust(
        left=0.073,
        right=0.995,
        bottom=0.23,
        top=0.92,
        wspace=0.34,
    )
    plot_module.save_all(fig, out_dir, "kdtree_strict_same_python_query")
    plt.close(fig)

    kd = fair[fair["method"] == "cKDTree"].sort_values("database_size")
    exhaustive = fair[fair["method"] == "Exhaustive NumPy"].sort_values(
        "database_size"
    )
    return {
        "fair_n_query": fair_n_query,
        "production_n_query": int(production["n_query"].iloc[0]),
        "kdtree_empirical_slope": plot_module.loglog_slope(
            kd["database_size"],
            kd["median_query_time_s"],
        ),
        "exhaustive_empirical_slope": plot_module.loglog_slope(
            exhaustive["database_size"],
            exhaustive["median_query_time_s"],
        ),
        "maximum_measured_speedup": float(speedup.max()),
        "largest_database_size": int(fair["database_size"].max()),
        "all_nearest_indices_identical": bool(correctness["same_indices"].all()),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Replot the supplied database-convergence and KD-tree benchmark "
            "figures using Times New Roman throughout."
        )
    )
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument("--convergence-dir", type=Path)
    parser.add_argument("--query-dir", type=Path)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source_root = args.source_root.resolve()
    convergence_dir = (
        args.convergence_dir.resolve()
        if args.convergence_dir
        else BENCHMARK_ROOT / "reference" / "database_convergence"
    )
    query_dir = (
        args.query_dir.resolve()
        if args.query_dir
        else BENCHMARK_ROOT / "reference" / "kdtree_query"
    )
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    plot_module = _load_original_plot_module(source_root)
    plot_module.configure_style()
    _configure_times_new_roman()
    _install_five_tick_export(plot_module)

    database_metrics: dict[str, Any] = _plot_database_convergence_split(
        plot_module,
        convergence_dir,
        out_dir,
    )
    query_metrics = _plot_query_benchmark_legacy(
        plot_module,
        query_dir,
        out_dir,
    )
    metrics = {
        "database_convergence": database_metrics,
        "query_benchmark": query_metrics,
    }
    (out_dir / "figure_metrics.json").write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(metrics, indent=2), flush=True)
    print(out_dir, flush=True)


if __name__ == "__main__":
    main()
