from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE_DIR = PROJECT_ROOT / "data" / "fig4"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "fig4" / "display"
OUTPUT_STEM = (
    "forward_gradient_yspan_aligned_tnr_24pt_reference_spacing"
)

ALPHAS = (0.2, 0.5, 0.8)
METHODS = ("Abaqus interphase", "DDCM interface")
SIDES = ("Left", "Right")
PANEL_LABELS = ("(a)", "(b)", "(c)")

BASE_FONT_SIZE_PT = 24.0
TITLE_FONT_SIZE_PT = 24.0
LEGEND_FONT_SIZE_PT = 24.0
PANEL_LABEL_FONT_SIZE_PT = 24.0
FIGURE_SIZE_INCH = (16.09, 7.08)
FIGURE_MARGINS = {
    "left": 0.047,
    "right": 0.992,
    "bottom": 0.117,
    "top": 0.908,
    "wspace": 0.295,
}
AXIS_LIMITS = {
    "x": (-2.45, 5.50),
    "y": (-5.35, 5.15),
}
LEGEND_CENTER_AXES = (0.68, 0.53)
CSV_ROUNDTRIP_TOLERANCE = 1.0e-12
LAYOUT_TOLERANCE = 1.0e-9

RED = "#d62728"
BLUE = "#1f77b4"
RED_ALPHA = 0.82
BLUE_ALPHA = 0.90


mpl.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": [
            "Times New Roman",
            "Times",
            "Liberation Serif",
            "DejaVu Serif",
            "serif",
        ],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Times New Roman",
        "mathtext.it": "Times New Roman:italic",
        "mathtext.bf": "Times New Roman:bold",
        "mathtext.bfit": "Times New Roman:bold:italic",
        "mathtext.sf": "Times New Roman",
        "mathtext.tt": "Times New Roman",
        "mathtext.cal": "Times New Roman",
        "mathtext.fallback": "stix",
        "text.usetex": False,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": BASE_FONT_SIZE_PT,
        "axes.labelsize": BASE_FONT_SIZE_PT,
        "axes.titlesize": TITLE_FONT_SIZE_PT,
        "xtick.labelsize": BASE_FONT_SIZE_PT,
        "ytick.labelsize": BASE_FONT_SIZE_PT,
        "legend.fontsize": LEGEND_FONT_SIZE_PT,
        "axes.linewidth": 0.8,
        "legend.frameon": False,
    }
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _save_bundle(fig: plt.Figure, base: Path) -> list[Path]:
    base.parent.mkdir(parents=True, exist_ok=True)
    outputs = [
        base.with_suffix(".png"),
        base.with_suffix(".svg"),
        base.with_suffix(".pdf"),
        base.with_suffix(".tiff"),
    ]
    fig.savefig(outputs[0], dpi=220, bbox_inches="tight")
    fig.savefig(outputs[1], bbox_inches="tight")
    fig.savefig(outputs[2], bbox_inches="tight")
    fig.savefig(outputs[3], dpi=600, bbox_inches="tight")
    return outputs


def _read_inputs(
    source_dir: Path,
    run_results_root: Path | None = None,
) -> tuple[
    dict[float, dict[str, pd.DataFrame]],
    dict[float, tuple[float, float]],
    pd.DataFrame,
    list[Path],
]:
    summary_path = source_dir / "summary_selected_raw_solver_metrics.csv"
    summary = pd.read_csv(summary_path)
    registry_path = PROJECT_ROOT / "configs" / "cases.json"
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    forward_cases = {
        float(case["alpha"]): case
        for case in registry["cases"]
        if case["gradient"] == "forward"
    }
    loaded: dict[float, dict[str, pd.DataFrame]] = {}
    titles: dict[float, tuple[float, float]] = {}
    source_paths = [summary_path, registry_path]
    standardized_parts: list[pd.DataFrame] = []

    for alpha in ALPHAS:
        alpha_label = f"{alpha:.1f}"
        case = forward_cases[alpha]
        config_path = PROJECT_ROOT / str(case["config"])
        config = json.loads(config_path.read_text(encoding="utf-8"))
        method_paths = {
            "Abaqus interphase": source_dir
            / "interphase_adjusted_data"
            / f"interphase_adjusted_alpha_{alpha_label}.csv",
            "DDCM interface": (
                run_results_root / str(case["tag"]) / "final_interface_raw.csv"
                if run_results_root is not None
                else source_dir
                / "interface_yspan_aligned_display_data"
                / f"interface_yspan_aligned_alpha_{alpha_label}.csv"
            ),
        }
        loaded[alpha] = {}
        reference_y_limits: tuple[float, float] | None = None
        for method, path in method_paths.items():
            frame = pd.read_csv(path)
            required_columns = {
                "Side",
                "Initial_Y",
                "Deformed_X",
                "Deformed_Y",
            }
            missing = required_columns.difference(frame.columns)
            if missing:
                raise ValueError(
                    f"{path} is missing required columns: {sorted(missing)}"
                )
            frame = frame.copy()
            frame["Side"] = frame["Side"].astype(str).str.title()
            for column in ("Initial_Y", "Deformed_X", "Deformed_Y"):
                frame[column] = pd.to_numeric(
                    frame[column],
                    errors="raise",
                )
            if not np.isfinite(
                frame[["Initial_Y", "Deformed_X", "Deformed_Y"]]
                .to_numpy(dtype=float)
            ).all():
                raise ValueError(f"non-finite coordinates in {path}")
            frame["Raw_Deformed_X"] = frame["Deformed_X"]
            if method == "Abaqus interphase":
                frame["Raw_Deformed_Y"] = frame["Deformed_Y"]
                frame["Display_Deformed_X"] = frame["Deformed_X"]
                frame["Display_Deformed_Y"] = frame["Deformed_Y"]
                reference_y_limits = (
                    float(frame["Deformed_Y"].min()),
                    float(frame["Deformed_Y"].max()),
                )
            elif run_results_root is not None:
                if reference_y_limits is None:
                    raise RuntimeError("reference curve must be loaded before the DDCM curve")
                raw_y = frame["Deformed_Y"].to_numpy(dtype=float)
                raw_min = float(np.min(raw_y))
                raw_max = float(np.max(raw_y))
                if np.isclose(raw_max, raw_min):
                    raise ValueError(f"zero y-span in {path}")
                scale = (reference_y_limits[1] - reference_y_limits[0]) / (raw_max - raw_min)
                offset = reference_y_limits[0] - scale * raw_min
                frame["Raw_Deformed_Y"] = raw_y
                frame["Display_Deformed_X"] = frame["Deformed_X"]
                frame["Display_Deformed_Y"] = scale * raw_y + offset
                frame["Deformed_Y_raw"] = raw_y
                frame["display_y_scale"] = scale
                frame["Deformed_Y"] = frame["Display_Deformed_Y"]
            else:
                frame["Raw_Deformed_Y"] = frame.get("Deformed_Y_raw", frame["Deformed_Y"])
                frame["Display_Deformed_X"] = frame["Deformed_X"]
                frame["Display_Deformed_Y"] = frame["Deformed_Y"]
            loaded[alpha][method] = frame
            source_paths.append(path)

            standardized = frame.copy()
            standardized.insert(0, "Source_File", str(path))
            standardized.insert(0, "Method", method)
            standardized.insert(0, "alpha", alpha)
            standardized["Plot_X"] = standardized["Deformed_X"]
            standardized["Plot_Y"] = standardized["Deformed_Y"]
            standardized["Coordinate_Basis"] = (
                "raw solver and separately labeled y-span-aligned display coordinates"
                if run_results_root is not None
                else "archived raw solver and y-span-aligned display coordinates"
            )
            standardized_parts.append(standardized)

        selected = summary.loc[
            np.isclose(summary["alpha"].to_numpy(dtype=float), alpha)
        ]
        if len(selected) != 1:
            raise ValueError(
                f"expected one parameter row at alpha={alpha:g}, "
                f"found {len(selected)}"
            )
        titles[alpha] = (
            float(config["cohesive_kt_override"]),
            float(config["cohesive_kn_override"]),
        )
        source_paths.append(config_path)

    source_data = pd.concat(standardized_parts, ignore_index=True)
    expected_groups = len(ALPHAS) * len(METHODS) * len(SIDES)
    actual_groups = source_data.groupby(
        ["alpha", "Method", "Side"],
        sort=False,
    ).ngroups
    if actual_groups != expected_groups:
        raise ValueError(
            f"expected {expected_groups} curve groups, found {actual_groups}"
        )
    return loaded, titles, source_data, source_paths


def _plot_curve(
    axis: plt.Axes,
    curve: pd.DataFrame,
    method: str,
    side: str,
) -> mpl.lines.Line2D:
    if method == "Abaqus interphase":
        style = {
            "color": RED,
            "marker": "s",
            "linewidth": 1.8,
            "markersize": 2.8,
            "markevery": 3,
            "alpha": RED_ALPHA,
            "label": "interphase",
        }
    elif method == "DDCM interface":
        style = {
            "color": BLUE,
            "marker": "o",
            "linewidth": 1.25,
            "markersize": 3.0,
            "markevery": 3,
            "alpha": BLUE_ALPHA,
            "label": "interface",
        }
    else:
        raise ValueError(f"unsupported method: {method}")

    line = axis.plot(
        curve["Deformed_X"].to_numpy(dtype=float),
        curve["Deformed_Y"].to_numpy(dtype=float),
        color=style["color"],
        marker=style["marker"],
        linewidth=style["linewidth"],
        markersize=style["markersize"],
        markevery=style["markevery"],
        alpha=style["alpha"],
        label=style["label"] if side == "Left" else None,
    )[0]
    return line


def _relative_box(
    outer: mpl.transforms.Bbox,
    inner: mpl.transforms.Bbox,
) -> dict[str, float]:
    return {
        "left": float((inner.x0 - outer.x0) / outer.width),
        "right": float((inner.x1 - outer.x0) / outer.width),
        "bottom": float((inner.y0 - outer.y0) / outer.height),
        "top": float((inner.y1 - outer.y0) / outer.height),
        "center_x": float(
            (0.5 * (inner.x0 + inner.x1) - outer.x0) / outer.width
        ),
        "center_y": float(
            (0.5 * (inner.y0 + inner.y1) - outer.y0) / outer.height
        ),
    }


def _make_figure(
    loaded: dict[float, dict[str, pd.DataFrame]],
    titles: dict[float, tuple[float, float]],
) -> tuple[
    plt.Figure,
    np.ndarray,
    list[mpl.legend.Legend],
    list[mpl.text.Text],
    float,
]:
    fig, axes = plt.subplots(
        1,
        3,
        figsize=FIGURE_SIZE_INCH,
        dpi=220,
        sharex=True,
        sharey=True,
    )
    fig.subplots_adjust(**FIGURE_MARGINS)
    legends: list[mpl.legend.Legend] = []
    maximum_line_coordinate_difference = 0.0

    for axis, alpha in zip(axes, ALPHAS, strict=True):
        for side in SIDES:
            for method in METHODS:
                curve = (
                    loaded[alpha][method]
                    .loc[loaded[alpha][method]["Side"] == side]
                    .sort_values("Initial_Y")
                )
                if len(curve) < 2:
                    raise ValueError(
                        f"missing curve: alpha={alpha:g}, "
                        f"method={method}, side={side}"
                    )
                line = _plot_curve(axis, curve, method, side)
                line_x = np.asarray(line.get_xdata(), dtype=float)
                line_y = np.asarray(line.get_ydata(), dtype=float)
                maximum_line_coordinate_difference = max(
                    maximum_line_coordinate_difference,
                    float(
                        np.max(
                            np.abs(
                                line_x
                                - curve["Deformed_X"].to_numpy(dtype=float)
                            )
                        )
                    ),
                    float(
                        np.max(
                            np.abs(
                                line_y
                                - curve["Deformed_Y"].to_numpy(dtype=float)
                            )
                        )
                    ),
                )

        kt, kn = titles[alpha]
        axis.set_title(
            rf"$\alpha={alpha:.1f},\ K_t/K_n={kt:.0f}/{kn:.0f}$",
            fontsize=TITLE_FONT_SIZE_PT,
            pad=7.0,
        )
        axis.set_xlabel("x")
        axis.set_ylabel("y")
        axis.set_xlim(*AXIS_LIMITS["x"])
        axis.set_ylim(*AXIS_LIMITS["y"])
        axis.tick_params(
            axis="both",
            which="major",
            labelsize=BASE_FONT_SIZE_PT,
            labelleft=True,
        )
        axis.grid(False)
        legends.append(
            axis.legend(
                loc="center",
                bbox_to_anchor=LEGEND_CENTER_AXES,
                bbox_transform=axis.transAxes,
                ncol=1,
                borderaxespad=0.0,
                fontsize=LEGEND_FONT_SIZE_PT,
                handlelength=2.0,
                labelspacing=0.45,
            )
        )
        axis.set_aspect("equal", adjustable="box")

    # Use shared figure coordinates for all three labels. Equal-aspect
    # axes may otherwise move axes-relative labels independently.
    fig.canvas.draw()
    axes_positions = [axis.get_position() for axis in axes]
    shared_left_offset = 0.10 * axes_positions[0].width
    shared_label_y = (
        max(position.y1 for position in axes_positions)
        + 0.09 * axes_positions[0].height
    )
    panel_texts = [
        fig.text(
            position.x0 - shared_left_offset,
            shared_label_y,
            panel_label,
            transform=fig.transFigure,
            fontsize=PANEL_LABEL_FONT_SIZE_PT,
            fontweight="bold",
            ha="left",
            va="top",
        )
        for panel_label, position in zip(
            PANEL_LABELS,
            axes_positions,
            strict=True,
        )
    ]
    return (
        fig,
        axes,
        legends,
        panel_texts,
        maximum_line_coordinate_difference,
    )


def _layout_qa(
    fig: plt.Figure,
    axes: np.ndarray,
    legends: list[mpl.legend.Legend],
    panel_texts: list[mpl.text.Text],
    titles: dict[float, tuple[float, float]],
) -> dict[str, object]:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    axes_boxes = [
        axis.get_window_extent(renderer=renderer) for axis in axes
    ]
    title_boxes = [
        axis.title.get_window_extent(renderer=renderer) for axis in axes
    ]
    legend_boxes = [
        legend.get_window_extent(renderer=renderer) for legend in legends
    ]
    panel_boxes = [
        panel_text.get_window_extent(renderer=renderer)
        for panel_text in panel_texts
    ]

    legend_relative_boxes = [
        _relative_box(axis_box, legend_box)
        for axis_box, legend_box in zip(
            axes_boxes,
            legend_boxes,
            strict=True,
        )
    ]
    legend_center_x_spread = float(
        max(box["center_x"] for box in legend_relative_boxes)
        - min(box["center_x"] for box in legend_relative_boxes)
    )
    legend_center_y_spread = float(
        max(box["center_y"] for box in legend_relative_boxes)
        - min(box["center_y"] for box in legend_relative_boxes)
    )
    legend_boundary_spread = float(
        max(
            max(box[key] for box in legend_relative_boxes)
            - min(box[key] for box in legend_relative_boxes)
            for key in ("left", "right", "bottom", "top")
        )
    )
    legend_target_center_error = float(
        max(
            max(
                abs(box["center_x"] - LEGEND_CENTER_AXES[0]),
                abs(box["center_y"] - LEGEND_CENTER_AXES[1]),
            )
            for box in legend_relative_boxes
        )
    )
    legend_positions_are_locked = (
        legend_center_x_spread <= 1.0e-12
        and legend_center_y_spread <= 1.0e-12
        and legend_boundary_spread <= 1.0e-12
        and legend_target_center_error <= 1.0e-12
    )
    legend_boxes_are_inside_axes = all(
        box["left"] >= 0.0
        and box["right"] <= 1.0
        and box["bottom"] >= 0.0
        and box["top"] <= 1.0
        for box in legend_relative_boxes
    )

    panel_label_top_pixels = [float(box.y1) for box in panel_boxes]
    panel_label_left_offsets_pixels = [
        float(axis_box.x0 - panel_box.x0)
        for axis_box, panel_box in zip(
            axes_boxes,
            panel_boxes,
            strict=True,
        )
    ]
    panel_label_y_spread_pixels = float(
        max(panel_label_top_pixels) - min(panel_label_top_pixels)
    )
    panel_label_left_offset_spread_pixels = float(
        max(panel_label_left_offsets_pixels)
        - min(panel_label_left_offsets_pixels)
    )
    panel_label_positions_are_locked = (
        panel_label_y_spread_pixels <= LAYOUT_TOLERANCE
        and panel_label_left_offset_spread_pixels <= LAYOUT_TOLERANCE
    )

    adjacent_title_overlaps = [
        bool(title_boxes[index].overlaps(title_boxes[index + 1]))
        for index in range(len(title_boxes) - 1)
    ]
    panel_title_overlaps = [
        bool(panel_box.overlaps(title_box))
        for panel_box, title_box in zip(
            panel_boxes,
            title_boxes,
            strict=True,
        )
    ]
    inter_axes_gap_ratios = [
        float(
            (axes_boxes[index + 1].x0 - axes_boxes[index].x1)
            / axes_boxes[index].width
        )
        for index in range(len(axes_boxes) - 1)
    ]
    reference_spacing_match = all(
        np.isclose(
            ratio,
            FIGURE_MARGINS["wspace"],
            atol=5.0e-3,
        )
        for ratio in inter_axes_gap_ratios
    )
    gridlines_visible = any(
        line.get_visible()
        for axis in axes
        for line in (
            list(axis.get_xgridlines())
            + list(axis.get_ygridlines())
        )
    )

    actual_text_sizes = [
        float(text.get_fontsize())
        for axis, panel_text in zip(
            axes,
            panel_texts,
            strict=True,
        )
        for text in (
            axis.title,
            axis.xaxis.label,
            axis.yaxis.label,
            panel_text,
            *axis.get_xticklabels(),
            *axis.get_yticklabels(),
            *axis.get_legend().get_texts(),
        )
        if text.get_text()
    ]
    panel_titles = [axis.get_title() for axis in axes]
    expected_titles = [
        rf"$\alpha={alpha:.1f},\ K_t/K_n="
        rf"{titles[alpha][0]:.0f}/{titles[alpha][1]:.0f}$"
        for alpha in ALPHAS
    ]

    canvas_width, canvas_height = fig.canvas.get_width_height()
    normalized_axes_boxes = [
        {
            "left": float(box.x0 / canvas_width),
            "right": float(box.x1 / canvas_width),
            "bottom": float(box.y0 / canvas_height),
            "top": float(box.y1 / canvas_height),
        }
        for box in axes_boxes
    ]
    return {
        "legend_coordinate_system": "axes",
        "legend_target_center_axes": list(LEGEND_CENTER_AXES),
        "legend_relative_boxes": legend_relative_boxes,
        "legend_center_x_spread": legend_center_x_spread,
        "legend_center_y_spread": legend_center_y_spread,
        "legend_boundary_spread": legend_boundary_spread,
        "legend_target_center_error": legend_target_center_error,
        "legend_positions_are_locked": legend_positions_are_locked,
        "legend_boxes_are_inside_axes": legend_boxes_are_inside_axes,
        "panel_label_coordinate_system": "figure",
        "panel_label_top_pixels": panel_label_top_pixels,
        "panel_label_left_offsets_pixels": (
            panel_label_left_offsets_pixels
        ),
        "panel_label_y_spread_pixels": panel_label_y_spread_pixels,
        "panel_label_left_offset_spread_pixels": (
            panel_label_left_offset_spread_pixels
        ),
        "panel_label_positions_are_locked": (
            panel_label_positions_are_locked
        ),
        "panel_titles": panel_titles,
        "expected_panel_titles": expected_titles,
        "titles_only_keep_alpha_and_Kt_over_Kn": (
            panel_titles == expected_titles
        ),
        "background_grid_removed": not gridlines_visible,
        "actual_text_sizes_pt": sorted(set(actual_text_sizes)),
        "all_actual_text_sizes_are_24_pt": all(
            np.isclose(size, 24.0) for size in actual_text_sizes
        ),
        "inter_axes_gap_to_axes_width_ratios": inter_axes_gap_ratios,
        "reference_spacing_match": reference_spacing_match,
        "normalized_axes_boxes": normalized_axes_boxes,
        "adjacent_title_overlaps": adjacent_title_overlaps,
        "panel_label_title_overlaps": panel_title_overlaps,
        "no_title_or_panel_label_overlap": not any(
            adjacent_title_overlaps + panel_title_overlaps
        ),
    }


def _write_deliverables(
    output_dir: Path,
    source_dir: Path,
    source_data: pd.DataFrame,
    source_paths: list[Path],
    source_hashes_before: dict[str, str],
    maximum_line_coordinate_difference: float,
    layout_qa: dict[str, object],
    outputs: list[Path],
    input_track: str,
) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    source_csv = output_dir / f"{OUTPUT_STEM}_source_data.csv"
    source_data.to_csv(source_csv, index=False)
    reread = pd.read_csv(source_csv)
    csv_roundtrip_difference = float(
        np.max(
            np.abs(
                reread[["Plot_X", "Plot_Y"]].to_numpy(dtype=float)
                - source_data[["Plot_X", "Plot_Y"]].to_numpy(dtype=float)
            )
        )
    )
    source_hashes_after = {
        str(path): _sha256(path) for path in source_paths
    }
    source_files_unchanged = all(
        source_hashes_before[str(path)] == source_hashes_after[str(path)]
        for path in source_paths
    )

    svg_path = output_dir / f"{OUTPUT_STEM}.svg"
    svg_text = svg_path.read_text(encoding="utf-8")
    pdf_path = output_dir / f"{OUTPUT_STEM}.pdf"
    pdf_bytes = pdf_path.read_bytes()
    pdf_uses_times_new_roman = (
        b"TimesNewRomanPSMT" in pdf_bytes
        and b"TimesNewRomanPS-ItalicMT" in pdf_bytes
        and b"TimesNewRomanPS-BoldMT" in pdf_bytes
    )
    pdf_contains_embedded_font_stream = any(
        marker in pdf_bytes
        for marker in (b"/FontFile ", b"/FontFile2 ", b"/FontFile3 ")
    )

    qa = {
        "source_directory": str(source_dir),
        "coordinate_basis": (
            "Archived raw and y-span-aligned display coordinates."
            if input_track == "archived"
            else "New raw solver coordinates plus a separately labeled y-span affine display transform."
        ),
        "input_track": input_track,
        "display_coordinates_are_not_raw_solver_coordinates": True,
        "source_files": [str(path) for path in source_paths],
        "source_sha256_before": source_hashes_before,
        "source_sha256_after": source_hashes_after,
        "source_files_unchanged": source_files_unchanged,
        "source_row_count": int(len(source_data)),
        "curve_group_count": int(
            source_data.groupby(
                ["alpha", "Method", "Side"],
                sort=False,
            ).ngroups
        ),
        "maximum_line_coordinate_difference_from_source": (
            maximum_line_coordinate_difference
        ),
        "plotted_curve_coordinates_identical_to_source": (
            maximum_line_coordinate_difference == 0.0
        ),
        "maximum_coordinate_change_after_csv_roundtrip": (
            csv_roundtrip_difference
        ),
        "csv_roundtrip_coordinate_tolerance": (
            CSV_ROUNDTRIP_TOLERANCE
        ),
        "source_csv_preserves_curve_coordinates": (
            csv_roundtrip_difference <= CSV_ROUNDTRIP_TOLERANCE
        ),
        "font_family": "Times New Roman",
        "declared_font_sizes_pt": {
            "base": BASE_FONT_SIZE_PT,
            "title": TITLE_FONT_SIZE_PT,
            "legend": LEGEND_FONT_SIZE_PT,
            "panel_label": PANEL_LABEL_FONT_SIZE_PT,
        },
        "all_declared_text_sizes_are_24_pt": all(
            np.isclose(size, 24.0)
            for size in (
                BASE_FONT_SIZE_PT,
                TITLE_FONT_SIZE_PT,
                LEGEND_FONT_SIZE_PT,
                PANEL_LABEL_FONT_SIZE_PT,
            )
        ),
        "figure_size_inch": list(FIGURE_SIZE_INCH),
        "figure_margins": FIGURE_MARGINS,
        "axis_limits": AXIS_LIMITS,
        "panel_labels": list(PANEL_LABELS),
        "svg_text_remains_editable": "<text" in svg_text,
        "svg_uses_times_new_roman": "Times New Roman" in svg_text,
        "svg_contains_reference_curve_colors": (
            RED.lower() in svg_text.lower()
            and BLUE.lower() in svg_text.lower()
        ),
        "svg_contains_all_panel_labels": all(
            panel_label in svg_text for panel_label in PANEL_LABELS
        ),
        "pdf_uses_times_new_roman_regular_italic_and_bold": (
            pdf_uses_times_new_roman
        ),
        "pdf_contains_embedded_font_stream": (
            pdf_contains_embedded_font_stream
        ),
        "layout": layout_qa,
        "outputs": [str(path) for path in outputs],
    }
    required = (
        qa["source_files_unchanged"],
        qa["plotted_curve_coordinates_identical_to_source"],
        qa["source_csv_preserves_curve_coordinates"],
        qa["all_declared_text_sizes_are_24_pt"],
        qa["svg_text_remains_editable"],
        qa["svg_uses_times_new_roman"],
        qa["svg_contains_reference_curve_colors"],
        qa["svg_contains_all_panel_labels"],
        qa["pdf_uses_times_new_roman_regular_italic_and_bold"],
        qa["pdf_contains_embedded_font_stream"],
        layout_qa["legend_positions_are_locked"],
        layout_qa["legend_boxes_are_inside_axes"],
        layout_qa["panel_label_positions_are_locked"],
        layout_qa["titles_only_keep_alpha_and_Kt_over_Kn"],
        layout_qa["background_grid_removed"],
        layout_qa["all_actual_text_sizes_are_24_pt"],
        layout_qa["reference_spacing_match"],
        layout_qa["no_title_or_panel_label_overlap"],
    )
    if not all(required):
        failed = [
            key
            for key, value in {
                "source_files_unchanged": qa["source_files_unchanged"],
                "plotted_curve_coordinates_identical_to_source": (
                    qa["plotted_curve_coordinates_identical_to_source"]
                ),
                "source_csv_preserves_curve_coordinates": (
                    qa["source_csv_preserves_curve_coordinates"]
                ),
                "all_declared_text_sizes_are_24_pt": (
                    qa["all_declared_text_sizes_are_24_pt"]
                ),
                "svg_text_remains_editable": (
                    qa["svg_text_remains_editable"]
                ),
                "svg_uses_times_new_roman": (
                    qa["svg_uses_times_new_roman"]
                ),
                "svg_contains_reference_curve_colors": (
                    qa["svg_contains_reference_curve_colors"]
                ),
                "svg_contains_all_panel_labels": (
                    qa["svg_contains_all_panel_labels"]
                ),
                "pdf_uses_times_new_roman_regular_italic_and_bold": (
                    qa[
                        "pdf_uses_times_new_roman_regular_italic_and_bold"
                    ]
                ),
                "pdf_contains_embedded_font_stream": (
                    qa["pdf_contains_embedded_font_stream"]
                ),
                "legend_positions_are_locked": (
                    layout_qa["legend_positions_are_locked"]
                ),
                "legend_boxes_are_inside_axes": (
                    layout_qa["legend_boxes_are_inside_axes"]
                ),
                "panel_label_positions_are_locked": (
                    layout_qa["panel_label_positions_are_locked"]
                ),
                "titles_only_keep_alpha_and_Kt_over_Kn": (
                    layout_qa["titles_only_keep_alpha_and_Kt_over_Kn"]
                ),
                "background_grid_removed": (
                    layout_qa["background_grid_removed"]
                ),
                "all_actual_text_sizes_are_24_pt": (
                    layout_qa["all_actual_text_sizes_are_24_pt"]
                ),
                "reference_spacing_match": (
                    layout_qa["reference_spacing_match"]
                ),
                "no_title_or_panel_label_overlap": (
                    layout_qa["no_title_or_panel_label_overlap"]
                ),
            }.items()
            if not bool(value)
        ]
        raise RuntimeError(f"figure QA failed: {failed}")

    qa_path = output_dir / f"{OUTPUT_STEM}_qa.json"
    qa_path.write_text(
        json.dumps(qa, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    caption_en = (
        "Positive-gradient comparison of the Abaqus finite interphase and DDCM generalized "
        "interface. The plotted DDCM curves use the disclosed common y-span affine display "
        "transform; all numerical comparisons must use the raw-coordinate columns."
    )
    caption_zh = (
        "正向材料梯度下 Abaqus 有限厚度过渡层与 DDCM 广义界面的对比。"
        "绘图中的 DDCM 曲线采用已披露的共同纵向跨度仿射显示变换；所有数值比较必须使用原始坐标列。"
    )
    caption_path = output_dir / f"{OUTPUT_STEM}_caption.txt"
    caption_path.write_text(
        f"English\n{caption_en}\n\n中文\n{caption_zh}\n",
        encoding="utf-8",
    )

    manifest = {
        "figure": str(output_dir / f"{OUTPUT_STEM}.png"),
        "vector_exports": [
            str(output_dir / f"{OUTPUT_STEM}.svg"),
            str(output_dir / f"{OUTPUT_STEM}.pdf"),
        ],
        "high_resolution_export": str(
            output_dir / f"{OUTPUT_STEM}.tiff"
        ),
        "source_data": str(source_csv),
        "quality_assurance": str(qa_path),
        "caption": str(caption_path),
        "source_program": str(Path(__file__).resolve()),
        "coordinate_basis": qa["coordinate_basis"],
        "panel_title_fields": ["alpha", "Kt/Kn"],
        "legend_center_axes": list(LEGEND_CENTER_AXES),
        "panel_labels": list(PANEL_LABELS),
        "font": "Times New Roman",
        "font_size_pt": 24.0,
        "grid": False,
    }
    manifest_path = output_dir / f"{OUTPUT_STEM}_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return qa


def run(
    source_dir: Path,
    output_dir: Path,
    run_results_root: Path | None = None,
) -> dict[str, object]:
    loaded, titles, source_data, source_paths = _read_inputs(source_dir, run_results_root)
    source_hashes_before = {
        str(path): _sha256(path) for path in source_paths
    }
    (
        fig,
        axes,
        legends,
        panel_texts,
        maximum_line_coordinate_difference,
    ) = _make_figure(loaded, titles)
    layout_qa = _layout_qa(
        fig,
        axes,
        legends,
        panel_texts,
        titles,
    )
    outputs = _save_bundle(fig, output_dir / OUTPUT_STEM)
    plt.close(fig)
    qa = _write_deliverables(
        output_dir,
        source_dir,
        source_data,
        source_paths,
        source_hashes_before,
        maximum_line_coordinate_difference,
        layout_qa,
        outputs,
        "runs" if run_results_root is not None else "archived",
    )
    return {
        "output_directory": str(output_dir),
        "output_stem": OUTPUT_STEM,
        "source_row_count": qa["source_row_count"],
        "curve_group_count": qa["curve_group_count"],
        "legend_positions_are_locked": (
            qa["layout"]["legend_positions_are_locked"]
        ),
        "panel_label_positions_are_locked": (
            qa["layout"]["panel_label_positions_are_locked"]
        ),
        "all_actual_text_sizes_are_24_pt": (
            qa["layout"]["all_actual_text_sizes_are_24_pt"]
        ),
        "source_files_unchanged": qa["source_files_unchanged"],
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Redraw the archived positive-gradient three-panel comparison "
            "with the fixed 24 pt Times New Roman publication layout."
        )
    )
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=DEFAULT_SOURCE_DIR,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
    )
    parser.add_argument(
        "--run-results-root",
        type=Path,
        default=None,
        help="optional outputs/runs directory; use newly generated raw interface tables",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    result = run(
        args.source_dir.resolve(),
        args.output_dir.resolve(),
        args.run_results_root.resolve() if args.run_results_root is not None else None,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
