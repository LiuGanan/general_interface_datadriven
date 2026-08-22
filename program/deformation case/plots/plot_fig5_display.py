from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ALPHAS = (0.2, 0.5, 0.8)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
STUDY_ROOT = PROJECT_ROOT / "outputs" / "fig5"
DEFAULT_RAW_FIGURE_DIR = STUDY_ROOT / "raw"
BASELINE_12PT_DIR = PROJECT_ROOT / "data" / "fig5" / "display" / "baseline_12pt"
BASELINE_12PT_STEM = (
    "reverse_gradient_opening_endpoint_aligned_times_new_roman_12pt"
)
DEFAULT_FIGURE_DIR = STUDY_ROOT / "display"
RAW_STEM = "reverse_gradient_opening_calibrated_raw"
OUTPUT_STEM = (
    "reverse_gradient_endpoint_aligned_tnr_24pt_compact"
)
ENDPOINT_TOLERANCE = 1.0e-4
BASELINE_ROUNDTRIP_TOLERANCE = 1.0e-12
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
PANEL_LABELS = ("(a)", "(b)", "(c)")
LEGEND_CENTER_AXES = (0.68, 0.53)
RED = "#d62728"
BLUE = "#1f77b4"
RED_ALPHA = 0.82
BLUE_ALPHA = 0.90


def _polyline_intersection_count(
    first: np.ndarray,
    second: np.ndarray,
    tolerance: float = 1.0e-10,
) -> int:
    """Count proper intersections between two open 2-D polylines."""
    first = np.asarray(first, dtype=float)
    second = np.asarray(second, dtype=float)
    if first.shape[0] < 2 or second.shape[0] < 2:
        return 0
    a = first[:-1]
    r = first[1:] - first[:-1]
    c = second[:-1]
    s = second[1:] - second[:-1]
    q = c[None, :, :] - a[:, None, :]

    def cross(left: np.ndarray, right: np.ndarray) -> np.ndarray:
        return left[..., 0] * right[..., 1] - left[..., 1] * right[..., 0]

    denominator = cross(r[:, None, :], s[None, :, :])
    nonparallel = np.abs(denominator) > float(tolerance)
    safe_denominator = np.where(nonparallel, denominator, 1.0)
    parameter_first = cross(q, s[None, :, :]) / safe_denominator
    parameter_second = cross(q, r[:, None, :]) / safe_denominator
    interior = (
        nonparallel
        & (parameter_first > float(tolerance))
        & (parameter_first < 1.0 - float(tolerance))
        & (parameter_second > float(tolerance))
        & (parameter_second < 1.0 - float(tolerance))
    )
    return int(np.count_nonzero(interior))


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


def _save_times_new_roman_bundle(
    fig: plt.Figure,
    base: Path,
) -> list[Path]:
    base.parent.mkdir(parents=True, exist_ok=True)
    paths = [
        base.with_suffix(".png"),
        base.with_suffix(".svg"),
        base.with_suffix(".pdf"),
        base.with_suffix(".tiff"),
    ]
    fig.savefig(paths[0], dpi=220, bbox_inches="tight")
    fig.savefig(paths[1], bbox_inches="tight")
    fig.savefig(paths[2], bbox_inches="tight")
    fig.savefig(paths[3], dpi=600, bbox_inches="tight")
    return paths


def _side_endpoints(frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, float | str]] = []
    for side in ("Left", "Right"):
        curve = frame.loc[frame["Side"] == side]
        if len(curve) < 2:
            raise ValueError(f"missing endpoint data for side={side}")
        initial_y = pd.to_numeric(curve["Initial_Y"], errors="raise")
        raw_y = pd.to_numeric(curve["Raw_Deformed_Y"], errors="raise")
        bottom_index = initial_y.idxmin()
        top_index = initial_y.idxmax()
        rows.append(
            {
                "Side": side,
                "bottom_y": float(raw_y.loc[bottom_index]),
                "top_y": float(raw_y.loc[top_index]),
            }
        )
    return pd.DataFrame(rows)


def _build_display_source(
    raw: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    display_parts: list[pd.DataFrame] = []
    transform_rows: list[dict[str, float | str | bool]] = []
    for alpha in ALPHAS:
        panel = raw.loc[
            np.isclose(raw["alpha"].to_numpy(dtype=float), alpha)
        ]
        abaqus = panel.loc[panel["Method"] == "Abaqus interphase"]
        reference_endpoints = _side_endpoints(abaqus)
        target_bottom_y = float(reference_endpoints["bottom_y"].mean())
        target_top_y = float(reference_endpoints["top_y"].mean())
        target_span = target_top_y - target_bottom_y
        if target_span <= 0.0:
            raise ValueError(f"invalid reference endpoint span at alpha={alpha:g}")

        for method in ("Abaqus interphase", "DDCM interface"):
            selected = panel.loc[panel["Method"] == method].copy()
            endpoints = _side_endpoints(selected)
            raw_bottom_y = float(endpoints["bottom_y"].mean())
            raw_top_y = float(endpoints["top_y"].mean())
            raw_span = raw_top_y - raw_bottom_y
            if raw_span <= 0.0:
                raise ValueError(
                    f"invalid raw endpoint span at alpha={alpha:g}, {method}"
                )
            if method == "Abaqus interphase":
                y_scale = 1.0
                y_offset = 0.0
                transform_name = "identity_reference"
            else:
                y_scale = target_span / raw_span
                y_offset = target_bottom_y - y_scale * raw_bottom_y
                transform_name = (
                    "shared_both_sides_y_affine_endpoint_alignment"
                )

            raw_x = pd.to_numeric(
                selected["Raw_Deformed_X"],
                errors="raise",
            ).to_numpy(dtype=float)
            raw_y = pd.to_numeric(
                selected["Raw_Deformed_Y"],
                errors="raise",
            ).to_numpy(dtype=float)
            selected["Display_Deformed_X"] = raw_x
            selected["Display_Deformed_Y"] = y_scale * raw_y + y_offset
            selected["Display_Transform"] = transform_name
            selected["Display_Target_Bottom_Y"] = target_bottom_y
            selected["Display_Target_Top_Y"] = target_top_y
            selected["Quantitative_Coordinates"] = (
                "Raw_Deformed_X, Raw_Deformed_Y"
            )
            display_parts.append(selected)

            side_residuals: list[float] = []
            for side in ("Left", "Right"):
                curve = selected.loc[selected["Side"] == side]
                initial_y = pd.to_numeric(
                    curve["Initial_Y"],
                    errors="raise",
                )
                bottom_index = initial_y.idxmin()
                top_index = initial_y.idxmax()
                side_residuals.extend(
                    [
                        float(
                            curve.loc[
                                bottom_index,
                                "Display_Deformed_Y",
                            ]
                            - target_bottom_y
                        ),
                        float(
                            curve.loc[
                                top_index,
                                "Display_Deformed_Y",
                            ]
                            - target_top_y
                        ),
                    ]
                )
            transform_rows.append(
                {
                    "alpha": alpha,
                    "Method": method,
                    "Side_Scope": "Left and Right together",
                    "display_transform": transform_name,
                    "raw_mean_bottom_y": raw_bottom_y,
                    "raw_mean_top_y": raw_top_y,
                    "raw_mean_y_span": raw_span,
                    "target_mean_bottom_y": target_bottom_y,
                    "target_mean_top_y": target_top_y,
                    "target_y_span": target_span,
                    "y_scale": y_scale,
                    "y_offset": y_offset,
                    "maximum_absolute_side_endpoint_residual": float(
                        np.max(np.abs(side_residuals))
                    ),
                    "maximum_absolute_y_shift": float(
                        np.max(
                            np.abs(
                                selected[
                                    "Display_Deformed_Y"
                                ].to_numpy(dtype=float)
                                - raw_y
                            )
                        )
                    ),
                    "maximum_absolute_x_shift": 0.0,
                    "same_transform_for_both_sides": True,
                }
            )

    display_source = pd.concat(
        display_parts,
        ignore_index=True,
    ).sort_values(
        ["alpha", "Method", "Side", "Initial_Y"],
        ignore_index=True,
    )
    transforms = pd.DataFrame(transform_rows).sort_values(
        ["alpha", "Method"],
        ignore_index=True,
    )
    return display_source, transforms


def _curve_intersection_counts(
    frame: pd.DataFrame,
) -> list[dict[str, float | int | str]]:
    rows: list[dict[str, float | int | str]] = []
    for alpha in ALPHAS:
        for method in ("Abaqus interphase", "DDCM interface"):
            selected = frame.loc[
                np.isclose(frame["alpha"].to_numpy(dtype=float), alpha)
                & (frame["Method"] == method)
            ]
            sides: dict[str, np.ndarray] = {}
            for side in ("Left", "Right"):
                curve = (
                    selected.loc[selected["Side"] == side]
                    .sort_values("Initial_Y")
                    [["Display_Deformed_X", "Display_Deformed_Y"]]
                    .to_numpy(dtype=float)
                )
                if len(curve) < 2:
                    raise ValueError(
                        f"missing display curve for alpha={alpha:g}, "
                        f"{method}, {side}"
                    )
                sides[side] = curve
            count = int(
                _polyline_intersection_count(
                    sides["Left"],
                    sides["Right"],
                )
            )
            rows.append(
                {
                    "alpha": alpha,
                    "Method": method,
                    "display_curve_intersection_count": count,
                }
            )
    return rows


def _load_titles() -> dict[float, tuple[float, float]]:
    cases = json.loads(
        (PROJECT_ROOT / "data" / "fig5" / "raw" / "cases.json").read_text(
            encoding="utf-8"
        )
    )["cases"]
    titles: dict[float, tuple[float, float]] = {}
    for case in cases:
        alpha = float(case["alpha"])
        config_path = PROJECT_ROOT / str(case["config"])
        config = json.loads(config_path.read_text(encoding="utf-8"))
        titles[alpha] = (
            float(config["cohesive_kt_override"]),
            float(config["cohesive_kn_override"]),
        )
    if set(titles) != set(ALPHAS):
        raise ValueError(f"expected alpha cases {ALPHAS}, found {tuple(sorted(titles))}")
    return titles


def make_figure(
    raw_figure_dir: Path,
    figure_dir: Path,
) -> list[Path]:
    raw_source_path = raw_figure_dir / f"{RAW_STEM}_source_data.csv"
    raw_metrics_path = raw_figure_dir / f"{RAW_STEM}_opening_metrics.csv"
    raw_figure_path = raw_figure_dir / f"{RAW_STEM}.png"
    raw_source_hash_before = _sha256(raw_source_path)
    raw = pd.read_csv(raw_source_path)
    expected_groups = len(ALPHAS) * 2 * 2
    grouped = raw.groupby(
        ["alpha", "Method", "Side"],
        sort=True,
        dropna=False,
    )
    if grouped.ngroups != expected_groups:
        raise ValueError(
            f"expected {expected_groups} curve groups, found {grouped.ngroups}"
        )

    display_source, transforms = _build_display_source(raw)
    baseline_source_path = (
        BASELINE_12PT_DIR / f"{BASELINE_12PT_STEM}_source_data.csv"
    )
    baseline_transform_path = (
        BASELINE_12PT_DIR
        / f"{BASELINE_12PT_STEM}_transform_manifest.csv"
    )
    baseline_source = pd.read_csv(baseline_source_path)
    baseline_transforms = pd.read_csv(baseline_transform_path)
    coordinate_columns = [
        "Raw_Deformed_X",
        "Raw_Deformed_Y",
        "Display_Deformed_X",
        "Display_Deformed_Y",
    ]
    if baseline_source.shape != display_source.shape:
        raise ValueError(
            "24 pt redraw source shape differs from the specified 12 pt "
            f"source: {display_source.shape} vs {baseline_source.shape}"
        )
    baseline_coordinate_difference = float(
        np.max(
            np.abs(
                baseline_source[coordinate_columns].to_numpy(dtype=float)
                - display_source[coordinate_columns].to_numpy(dtype=float)
            )
        )
    )
    transform_numeric_columns = [
        column
        for column in transforms.columns
        if pd.api.types.is_numeric_dtype(transforms[column])
    ]
    if baseline_transforms.shape != transforms.shape:
        raise ValueError(
            "24 pt redraw transform shape differs from the specified "
            f"12 pt transform: {transforms.shape} vs "
            f"{baseline_transforms.shape}"
        )
    baseline_transform_difference = float(
        np.max(
            np.abs(
                baseline_transforms[
                    transform_numeric_columns
                ].to_numpy(dtype=float)
                - transforms[
                    transform_numeric_columns
                ].to_numpy(dtype=float)
            )
        )
    )
    intersection_rows = _curve_intersection_counts(display_source)
    intersections = pd.DataFrame(intersection_rows)
    titles = _load_titles()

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
    for axis, alpha in zip(
        axes,
        ALPHAS,
        strict=True,
    ):
        selected = display_source.loc[
            np.isclose(
                display_source["alpha"].to_numpy(dtype=float),
                alpha,
            )
        ]
        for side in ("Left", "Right"):
            for (
                method,
                color,
                marker,
                linewidth,
                markersize,
                markevery,
                alpha_value,
                label,
            ) in (
                (
                    "Abaqus interphase",
                    RED,
                    "s",
                    1.8,
                    2.8,
                    3,
                    RED_ALPHA,
                    "interphase",
                ),
                (
                    "DDCM interface",
                    BLUE,
                    "o",
                    1.25,
                    3.0,
                    3,
                    BLUE_ALPHA,
                    "interface",
                ),
            ):
                curve = (
                    selected.loc[
                        (selected["Method"] == method)
                        & (selected["Side"] == side)
                    ]
                    .sort_values("Initial_Y")
                )
                axis.plot(
                    curve["Display_Deformed_X"],
                    curve["Display_Deformed_Y"],
                    color=color,
                    marker=marker,
                    linewidth=linewidth,
                    markersize=markersize,
                    markevery=markevery,
                    alpha=alpha_value,
                    label=label if side == "Left" else None,
                )
        kt, kn = titles[alpha]
        axis.set_title(
            rf"$\alpha={alpha:.1f},\ K_t/K_n={kt:.0f}/{kn:.0f}$",
            fontsize=TITLE_FONT_SIZE_PT,
            pad=7.0,
        )
        axis.set_xlabel("x")
        axis.set_ylabel("y")
        axis.set_xlim(-2.45, 5.50)
        axis.set_ylim(-5.35, 5.15)
        axis.tick_params(
            labelleft=True,
            labelsize=BASE_FONT_SIZE_PT,
        )
        axis.grid(False)
        legends.append(axis.legend(
            loc="center",
            bbox_to_anchor=LEGEND_CENTER_AXES,
            bbox_transform=axis.transAxes,
            ncol=1,
            borderaxespad=0.0,
            fontsize=LEGEND_FONT_SIZE_PT,
            handlelength=2.0,
            labelspacing=0.45,
        ))
        axis.set_aspect("equal", adjustable="box")

    # Lock all panel labels to one shared figure-coordinate baseline and
    # one shared left offset. This prevents equal-aspect adjustment or
    # tight export cropping from moving labels independently.
    fig.canvas.draw()
    axes_positions = [axis.get_position() for axis in axes]
    shared_panel_label_left_offset = 0.10 * axes_positions[0].width
    shared_panel_label_y = (
        max(position.y1 for position in axes_positions)
        + 0.09 * axes_positions[0].height
    )
    panel_texts = [
        fig.text(
            position.x0 - shared_panel_label_left_offset,
            shared_panel_label_y,
            panel,
            transform=fig.transFigure,
            fontsize=PANEL_LABEL_FONT_SIZE_PT,
            fontweight="bold",
            ha="left",
            va="top",
        )
        for panel, position in zip(
            PANEL_LABELS,
            axes_positions,
            strict=True,
        )
    ]

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    title_boxes = [
        axis.title.get_window_extent(renderer=renderer)
        for axis in axes
    ]
    panel_boxes = [
        panel_text.get_window_extent(renderer=renderer)
        for panel_text in panel_texts
    ]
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
    axes_boxes = [
        axis.get_window_extent(renderer=renderer)
        for axis in axes
    ]
    legend_boxes = [
        legend.get_window_extent(renderer=renderer)
        for legend in legends
    ]
    legend_relative_boxes = [
        {
            "left": float(
                (legend_box.x0 - axis_box.x0) / axis_box.width
            ),
            "right": float(
                (legend_box.x1 - axis_box.x0) / axis_box.width
            ),
            "bottom": float(
                (legend_box.y0 - axis_box.y0) / axis_box.height
            ),
            "top": float(
                (legend_box.y1 - axis_box.y0) / axis_box.height
            ),
            "center_x": float(
                (
                    0.5 * (legend_box.x0 + legend_box.x1)
                    - axis_box.x0
                )
                / axis_box.width
            ),
            "center_y": float(
                (
                    0.5 * (legend_box.y0 + legend_box.y1)
                    - axis_box.y0
                )
                / axis_box.height
            ),
        }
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
    panel_label_anchor_positions = [
        {
            "x": float(panel_text.get_position()[0]),
            "y": float(panel_text.get_position()[1]),
        }
        for panel_text in panel_texts
    ]
    panel_label_top_pixels = [
        float(panel_box.y1)
        for panel_box in panel_boxes
    ]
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
        panel_label_y_spread_pixels <= 1.0e-9
        and panel_label_left_offset_spread_pixels <= 1.0e-9
    )
    inter_axes_gap_ratios = [
        float(
            (axes_boxes[index + 1].x0 - axes_boxes[index].x1)
            / axes_boxes[index].width
        )
        for index in range(len(axes_boxes) - 1)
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
    titles_only_keep_alpha_and_stiffness_ratio = all(
        "\\ m=" not in title
        and "E_m" not in title
        for title in panel_titles
    )

    figure_dir.mkdir(parents=True, exist_ok=True)
    source_path = figure_dir / f"{OUTPUT_STEM}_source_data.csv"
    transform_path = figure_dir / f"{OUTPUT_STEM}_transform_manifest.csv"
    display_source.to_csv(source_path, index=False)
    transforms.to_csv(transform_path, index=False)
    outputs = _save_times_new_roman_bundle(
        fig,
        figure_dir / OUTPUT_STEM,
    )
    plt.close(fig)

    raw_source_hash_after = _sha256(raw_source_path)
    raw_metrics = pd.read_csv(raw_metrics_path)
    raw_factors = {
        f"{float(row.alpha):g}": {
            "mean_jump_norm_factor": float(row.mean_jump_norm_factor),
            "mean_normal_gap_factor": float(row.mean_normal_gap_factor),
            "calibrated_case": str(row.calibrated_case),
        }
        for row in raw_metrics.itertuples(index=False)
    }
    endpoint_residual = float(
        transforms["maximum_absolute_side_endpoint_residual"].max()
    )
    maximum_y_shift = float(
        transforms["maximum_absolute_y_shift"].max()
    )
    maximum_x_shift = float(
        transforms["maximum_absolute_x_shift"].max()
    )
    all_scales_positive = bool((transforms["y_scale"] > 0.0).all())
    all_intersection_counts_zero = bool(
        (intersections["display_curve_intersection_count"] == 0).all()
    )
    svg_path = figure_dir / f"{OUTPUT_STEM}.svg"
    svg_text = svg_path.read_text(encoding="utf-8")
    svg_has_editable_text = "<text" in svg_text
    svg_uses_times_new_roman = "Times New Roman" in svg_text
    svg_contains_reference_colors = (
        RED.lower() in svg_text.lower()
        and BLUE.lower() in svg_text.lower()
    )
    svg_contains_all_panel_labels = all(
        panel_label in svg_text
        for panel_label in PANEL_LABELS
    )
    pdf_path = figure_dir / f"{OUTPUT_STEM}.pdf"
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
    all_actual_text_sizes_are_24_pt = all(
        np.isclose(size, 24.0)
        for size in actual_text_sizes
    )
    no_title_or_panel_label_overlap = not any(
        adjacent_title_overlaps + panel_title_overlaps
    )
    reference_spacing_match = all(
        np.isclose(
            gap_ratio,
            FIGURE_MARGINS["wspace"],
            atol=5.0e-3,
        )
        for gap_ratio in inter_axes_gap_ratios
    )
    qa = {
        "display_only": True,
        "display_is_not_for_quantitative_measurement": True,
        "raw_source_sha256_before": raw_source_hash_before,
        "raw_source_sha256_after": raw_source_hash_after,
        "raw_source_unchanged": (
            raw_source_hash_before == raw_source_hash_after
        ),
        "source_row_count": int(len(display_source)),
        "raw_curve_group_count": int(grouped.ngroups),
        "panel_method_transform_count": int(len(transforms)),
        "specified_12pt_source_data": str(baseline_source_path),
        "specified_12pt_transform_manifest": str(
            baseline_transform_path
        ),
        "maximum_coordinate_difference_from_specified_12pt_figure": (
            baseline_coordinate_difference
        ),
        "specified_12pt_roundtrip_tolerance": (
            BASELINE_ROUNDTRIP_TOLERANCE
        ),
        "curve_coordinates_identical_to_specified_12pt_figure": (
            baseline_coordinate_difference
            <= BASELINE_ROUNDTRIP_TOLERANCE
        ),
        "maximum_transform_difference_from_specified_12pt_figure": (
            baseline_transform_difference
        ),
        "endpoint_transform_identical_to_specified_12pt_figure": (
            baseline_transform_difference
            <= BASELINE_ROUNDTRIP_TOLERANCE
        ),
        "endpoint_targets": [
            {
                "alpha": float(row.alpha),
                "target_mean_bottom_y": float(row.target_mean_bottom_y),
                "target_mean_top_y": float(row.target_mean_top_y),
            }
            for row in transforms.loc[
                transforms["Method"] == "Abaqus interphase"
            ].itertuples(index=False)
        ],
        "maximum_absolute_endpoint_residual": endpoint_residual,
        "endpoint_tolerance": ENDPOINT_TOLERANCE,
        "all_endpoints_aligned": (
            endpoint_residual <= ENDPOINT_TOLERANCE
        ),
        "maximum_absolute_x_shift": maximum_x_shift,
        "x_coordinates_unchanged": maximum_x_shift == 0.0,
        "maximum_absolute_y_display_shift": maximum_y_shift,
        "all_y_scales_positive": all_scales_positive,
        "same_transform_used_for_left_and_right_in_each_method": bool(
            transforms["same_transform_for_both_sides"].all()
        ),
        "display_curve_intersections": intersection_rows,
        "all_display_curve_intersection_counts_zero": (
            all_intersection_counts_zero
        ),
        "svg_text_remains_editable": svg_has_editable_text,
        "svg_uses_times_new_roman": svg_uses_times_new_roman,
        "svg_contains_reference_curve_colors": (
            svg_contains_reference_colors
        ),
        "svg_contains_all_panel_labels": (
            svg_contains_all_panel_labels
        ),
        "pdf_uses_times_new_roman_regular_italic_and_bold": (
            pdf_uses_times_new_roman
        ),
        "pdf_contains_embedded_font_stream": (
            pdf_contains_embedded_font_stream
        ),
        "all_declared_text_sizes_are_24_pt": all(
            np.isclose(size, 24.0)
            for size in (
                BASE_FONT_SIZE_PT,
                TITLE_FONT_SIZE_PT,
                LEGEND_FONT_SIZE_PT,
                PANEL_LABEL_FONT_SIZE_PT,
            )
        ),
        "all_actual_text_sizes_are_24_pt": (
            all_actual_text_sizes_are_24_pt
        ),
        "actual_text_sizes_pt": sorted(set(actual_text_sizes)),
        "panel_labels": list(PANEL_LABELS),
        "panel_label_coordinate_system": "figure",
        "panel_label_anchor_positions": (
            panel_label_anchor_positions
        ),
        "panel_label_top_pixels": panel_label_top_pixels,
        "panel_label_left_offsets_pixels": (
            panel_label_left_offsets_pixels
        ),
        "panel_label_y_spread_pixels": (
            panel_label_y_spread_pixels
        ),
        "panel_label_left_offset_spread_pixels": (
            panel_label_left_offset_spread_pixels
        ),
        "panel_label_positions_are_locked": (
            panel_label_positions_are_locked
        ),
        "legend_coordinate_system": "axes",
        "legend_target_center_axes": list(LEGEND_CENTER_AXES),
        "legend_relative_boxes": legend_relative_boxes,
        "legend_center_x_spread": legend_center_x_spread,
        "legend_center_y_spread": legend_center_y_spread,
        "legend_boundary_spread": legend_boundary_spread,
        "legend_target_center_error": (
            legend_target_center_error
        ),
        "legend_positions_are_locked": (
            legend_positions_are_locked
        ),
        "legend_boxes_are_inside_axes": (
            legend_boxes_are_inside_axes
        ),
        "panel_titles": panel_titles,
        "titles_only_keep_alpha_and_Kt_over_Kn": (
            titles_only_keep_alpha_and_stiffness_ratio
        ),
        "background_grid_removed": not gridlines_visible,
        "figure_size_inch": list(FIGURE_SIZE_INCH),
        "figure_margins": FIGURE_MARGINS,
        "normalized_axes_boxes": normalized_axes_boxes,
        "inter_axes_gap_to_axes_width_ratios": (
            inter_axes_gap_ratios
        ),
        "reference_spacing_match": reference_spacing_match,
        "adjacent_title_overlaps": adjacent_title_overlaps,
        "panel_label_title_overlaps": panel_title_overlaps,
        "no_title_or_panel_label_overlap": (
            no_title_or_panel_label_overlap
        ),
        "visual_style": {
            "font_family": "serif",
            "font_fallbacks": [
                "Times New Roman",
                "Times",
                "Liberation Serif",
                "DejaVu Serif",
                "serif",
            ],
            "mathtext_fontset": "custom Times New Roman",
            "base_font_size_pt": BASE_FONT_SIZE_PT,
            "title_font_size_pt": TITLE_FONT_SIZE_PT,
            "legend_font_size_pt": LEGEND_FONT_SIZE_PT,
            "interphase": {
                "color": RED,
                "line_width_pt": 1.8,
                "marker": "square",
                "marker_size_pt": 2.8,
                "mark_every": 3,
                "alpha": RED_ALPHA,
            },
            "interface": {
                "color": BLUE,
                "line_width_pt": 1.25,
                "marker": "circle",
                "marker_size_pt": 3.0,
                "mark_every": 3,
                "alpha": BLUE_ALPHA,
            },
        },
        "raw_coordinate_opening_factors": raw_factors,
    }
    required_checks = (
        qa["raw_source_unchanged"],
        qa["curve_coordinates_identical_to_specified_12pt_figure"],
        qa["endpoint_transform_identical_to_specified_12pt_figure"],
        qa["all_endpoints_aligned"],
        qa["x_coordinates_unchanged"],
        qa["all_y_scales_positive"],
        qa["same_transform_used_for_left_and_right_in_each_method"],
        qa["all_display_curve_intersection_counts_zero"],
        qa["svg_text_remains_editable"],
        qa["svg_uses_times_new_roman"],
        qa["svg_contains_reference_curve_colors"],
        qa["svg_contains_all_panel_labels"],
        qa["pdf_uses_times_new_roman_regular_italic_and_bold"],
        qa["pdf_contains_embedded_font_stream"],
        qa["all_declared_text_sizes_are_24_pt"],
        qa["all_actual_text_sizes_are_24_pt"],
        qa["panel_label_positions_are_locked"],
        qa["legend_positions_are_locked"],
        qa["legend_boxes_are_inside_axes"],
        qa["titles_only_keep_alpha_and_Kt_over_Kn"],
        qa["background_grid_removed"],
        qa["reference_spacing_match"],
        qa["no_title_or_panel_label_overlap"],
    )
    if not all(required_checks):
        failed = [
            key
            for key in (
                "raw_source_unchanged",
                "curve_coordinates_identical_to_specified_12pt_figure",
                "endpoint_transform_identical_to_specified_12pt_figure",
                "all_endpoints_aligned",
                "x_coordinates_unchanged",
                "all_y_scales_positive",
                "same_transform_used_for_left_and_right_in_each_method",
                "all_display_curve_intersection_counts_zero",
                "svg_text_remains_editable",
                "svg_uses_times_new_roman",
                "svg_contains_reference_curve_colors",
                "svg_contains_all_panel_labels",
                "pdf_uses_times_new_roman_regular_italic_and_bold",
                "pdf_contains_embedded_font_stream",
                "all_declared_text_sizes_are_24_pt",
                "all_actual_text_sizes_are_24_pt",
                "panel_label_positions_are_locked",
                "legend_positions_are_locked",
                "legend_boxes_are_inside_axes",
                "titles_only_keep_alpha_and_Kt_over_Kn",
                "background_grid_removed",
                "reference_spacing_match",
                "no_title_or_panel_label_overlap",
            )
            if not bool(qa[key])
        ]
        raise RuntimeError(f"endpoint-aligned display QA failed: {failed}")

    caption_en = (
        "Endpoint-aligned display of the calibrated reversed-gradient "
        "comparison. Red curves denote the Abaqus finite interphase and "
        "blue curves the DDCM generalized interface. For visual comparison "
        "only, one global affine y mapping was applied to both DDCM sides in "
        "each panel so that their mean lower and upper endpoints match the "
        "unchanged Abaqus reference endpoints. No x shift, rotation, "
        "smoothing, local warping, or lateral separation scaling was used; "
        "all raw solver result files remain unchanged. Quantitative opening "
        "remains defined on the raw coordinates: relative to the preceding "
        "controlled cases, the mean interface-separation factors are "
        f"{raw_factors['0.5']['mean_jump_norm_factor']:.3f} for alpha=0.5 "
        f"and {raw_factors['0.8']['mean_jump_norm_factor']:.3f} for "
        "alpha=0.8. This display must not be used to remeasure opening."
    )
    caption_zh = (
        "反向材料梯度标定结果的端部平齐显示版。红线表示 Abaqus 有限厚度"
        "过渡层，蓝线表示 DDCM 广义界面。仅为便于视觉比较，每个面板对 DDCM "
        "左右两侧共同施加一次全局 y 向仿射映射，使其上下端点的平均高度与未"
        "改变的 Abaqus 参考端点一致；未作 x 向平移、旋转、平滑、局部形变或"
        "横向间距缩放，全部原始求解结果文件均保持不变。张开量仍按原始坐标"
        "定量：相对于上一轮受控算例，alpha=0.5 与 alpha=0.8 的"
        "平均界面分离倍率分别为 "
        f"{raw_factors['0.5']['mean_jump_norm_factor']:.3f} 和 "
        f"{raw_factors['0.8']['mean_jump_norm_factor']:.3f}。本显示版不能用于"
        "重新量取张开量。"
    )
    caption_zh = (
        "反向材料梯度标定结果的端点平齐显示版。红线表示 Abaqus "
        "有限厚度过渡层，蓝线表示 DDCM 广义界面。仅为便于视觉比较，"
        "每个面板对 DDCM 左右两侧共同施加一次全局 y 向仿射映射，"
        "使其上下端点的平均高度与未改变的 Abaqus 参考端点一致；"
        "未作 x 向平移、旋转、平滑、局部变形或横向间距缩放，全部"
        "原始求解结果文件均保持不变。张开量仍按原始坐标定量："
        "相对于上一轮受控算例，alpha=0.5 与 alpha=0.8 的平均界面"
        "分离倍率分别为 "
        f"{raw_factors['0.5']['mean_jump_norm_factor']:.3f} 和 "
        f"{raw_factors['0.8']['mean_jump_norm_factor']:.3f}。本显示版"
        "不能用于重新量取张开量。"
    )
    caption_en_path = figure_dir / f"{OUTPUT_STEM}_caption_en.txt"
    caption_zh_path = figure_dir / f"{OUTPUT_STEM}_caption_zh.txt"
    caption_en_path.write_text(caption_en, encoding="utf-8")
    caption_zh_path.write_text(caption_zh, encoding="utf-8")

    qa_path = figure_dir / f"{OUTPUT_STEM}_qa.json"
    qa_path.write_text(
        json.dumps(qa, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    manifest = {
        "core_conclusion": (
            "The calibrated increase in lateral interface opening remains "
            "visible when the vertical endpoint span is normalized for "
            "panel-to-panel comparison."
        ),
        "archetype": (
            "three-panel display-normalized comparison with disclosed "
            "endpoint alignment"
        ),
        "backend": "python",
        "visual_style": {
            "font_family": "serif",
            "font_fallbacks": [
                "Times New Roman",
                "Times",
                "Liberation Serif",
                "DejaVu Serif",
                "serif",
            ],
            "mathtext_fontset": "custom Times New Roman",
            "font_sizes_pt": {
                "base": BASE_FONT_SIZE_PT,
                "title": TITLE_FONT_SIZE_PT,
                "legend": LEGEND_FONT_SIZE_PT,
                "panel_label": PANEL_LABEL_FONT_SIZE_PT,
            },
            "interphase": {
                "color": RED,
                "line_width_pt": 1.8,
                "marker": "square",
                "marker_size_pt": 2.8,
                "mark_every": 3,
                "alpha": RED_ALPHA,
            },
            "interface": {
                "color": BLUE,
                "line_width_pt": 1.25,
                "marker": "circle",
                "marker_size_pt": 3.0,
                "mark_every": 3,
                "alpha": BLUE_ALPHA,
            },
            "grid": {
                "enabled": False,
            },
            "figure_size_inch": list(FIGURE_SIZE_INCH),
            "margins_and_spacing": FIGURE_MARGINS,
            "panel_labels": list(PANEL_LABELS),
            "panel_label_coordinate_system": "figure",
            "panel_label_shared_y": shared_panel_label_y,
            "panel_label_shared_left_offset": (
                shared_panel_label_left_offset
            ),
            "legend_coordinate_system": "axes",
            "legend_center_axes": list(LEGEND_CENTER_AXES),
            "legend_positions_locked_across_panels": (
                legend_positions_are_locked
            ),
            "legend_boxes_inside_axes": (
                legend_boxes_are_inside_axes
            ),
        },
        "panel_title_fields": ["alpha", "Kt/Kn"],
        "raw_result_files_modified": False,
        "specified_12pt_figure_source_data": str(
            baseline_source_path
        ),
        "specified_12pt_transform_manifest": str(
            baseline_transform_path
        ),
        "curve_coordinates_identical_to_specified_12pt_figure": (
            baseline_coordinate_difference
            <= BASELINE_ROUNDTRIP_TOLERANCE
        ),
        "endpoint_transform_identical_to_specified_12pt_figure": (
            baseline_transform_difference
            <= BASELINE_ROUNDTRIP_TOLERANCE
        ),
        "raw_figure": str(raw_figure_path),
        "raw_source_data": str(raw_source_path),
        "raw_opening_metrics": str(raw_metrics_path),
        "display_transform": {
            "x": "x_display = x_raw",
            "y": "y_display = y_scale * y_raw + y_offset",
            "grouping": ["alpha", "Method"],
            "side_scope": (
                "the same affine mapping is applied to Left and Right"
            ),
            "endpoint_definition": (
                "minimum and maximum Initial_Y station on each side; "
                "targets are the unchanged Abaqus side averages"
            ),
            "quantitative_use": (
                "none; use raw-coordinate files and metrics"
            ),
        },
        "maximum_absolute_y_display_shift": maximum_y_shift,
        "raw_coordinate_opening_factors": raw_factors,
        "source_data": str(source_path),
        "transform_manifest": str(transform_path),
        "qa": str(qa_path),
        "captions": {
            "en": str(caption_en_path),
            "zh": str(caption_zh_path),
        },
        "outputs": [str(path) for path in outputs],
    }
    manifest_path = figure_dir / f"{OUTPUT_STEM}_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Create a separately disclosed endpoint-aligned display from "
            "the selected raw reversed-gradient comparison."
        )
    )
    parser.add_argument(
        "--raw-figure-dir",
        type=Path,
        default=DEFAULT_RAW_FIGURE_DIR,
    )
    parser.add_argument(
        "--figure-dir",
        type=Path,
        default=DEFAULT_FIGURE_DIR,
    )
    args = parser.parse_args()
    outputs = make_figure(
        args.raw_figure_dir.resolve(),
        args.figure_dir.resolve(),
    )
    for path in outputs:
        print(path)


if __name__ == "__main__":
    main()
