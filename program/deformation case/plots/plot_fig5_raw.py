from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CASE_MANIFEST = PACKAGE_ROOT / "data" / "fig5" / "raw" / "cases.json"
DEFAULT_OUTPUT_DIR = PACKAGE_ROOT / "outputs" / "fig5" / "raw"
DEFAULT_GOLDEN_SOURCE = (
    PACKAGE_ROOT
    / "data"
    / "fig5"
    / "raw"
    / "golden"
    / "reverse_gradient_opening_calibrated_raw_source_data.csv"
)
ALPHAS = (0.2, 0.5, 0.8)
SIDES = ("Left", "Right")
RED = "#d62728"
BLUE = "#1f77b4"


mpl.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "Liberation Serif", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 12.0,
        "axes.linewidth": 0.8,
        "legend.frameon": False,
    }
)


@dataclass(frozen=True)
class ResampledPair:
    s: np.ndarray
    reference: dict[str, np.ndarray]
    reduced: dict[str, np.ndarray]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _package_path(value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (PACKAGE_ROOT / path).resolve()


def _read_interface(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = {"Side", "Initial_X", "Initial_Y", "Deformed_X", "Deformed_Y"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    output = frame.copy()
    output["Side"] = output["Side"].astype(str).str.title()
    return output


def _side_curve(frame: pd.DataFrame, side: str) -> pd.DataFrame:
    curve = frame.loc[frame["Side"].eq(side)].copy()
    if curve.empty:
        raise ValueError(f"side {side!r} has no rows")
    if "Station" in curve.columns:
        curve["Station"] = pd.to_numeric(curve["Station"], errors="raise")
        curve.sort_values("Station", inplace=True, kind="stable")
    else:
        curve.sort_values(["Initial_Y", "Initial_X"], inplace=True, kind="stable")
    curve.drop_duplicates(["Initial_X", "Initial_Y"], inplace=True, keep="first")
    return curve.reset_index(drop=True)


def _normalized_arclength(xy: np.ndarray) -> np.ndarray:
    distances = np.linalg.norm(np.diff(np.asarray(xy, dtype=float), axis=0), axis=1)
    arclength = np.concatenate(([0.0], np.cumsum(distances)))
    if arclength[-1] <= 0.0:
        raise ValueError("curve has zero initial arclength")
    return arclength / arclength[-1]


def _interp_xy(s: np.ndarray, xy: np.ndarray, query: np.ndarray) -> np.ndarray:
    data = pd.DataFrame({"s": s, "x": xy[:, 0], "y": xy[:, 1]})
    data = data.groupby("s", as_index=False)[["x", "y"]].mean().sort_values("s")
    return np.column_stack(
        (
            np.interp(query, data["s"], data["x"]),
            np.interp(query, data["s"], data["y"]),
        )
    )


def remove_initial_thickness(frame: pd.DataFrame, n_samples: int = 401) -> pd.DataFrame:
    curves = {side: _side_curve(frame, side) for side in SIDES}
    query = np.linspace(0.0, 1.0, int(n_samples))
    initial: dict[str, np.ndarray] = {}
    deformed: dict[str, np.ndarray] = {}
    for side in SIDES:
        initial_xy = curves[side][["Initial_X", "Initial_Y"]].to_numpy(float)
        deformed_xy = curves[side][["Deformed_X", "Deformed_Y"]].to_numpy(float)
        s = _normalized_arclength(initial_xy)
        initial[side] = _interp_xy(s, initial_xy, query)
        deformed[side] = _interp_xy(s, deformed_xy, query)
    midline = 0.5 * (initial["Left"] + initial["Right"])
    rows: list[pd.DataFrame] = []
    for side in SIDES:
        adjusted = deformed[side] - (initial[side] - midline)
        rows.append(
            pd.DataFrame(
                {
                    "Side": side,
                    "Station": np.arange(query.size),
                    "Initial_X": midline[:, 0],
                    "Initial_Y": midline[:, 1],
                    "Deformed_X": adjusted[:, 0],
                    "Deformed_Y": adjusted[:, 1],
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def _resample_pair(reference: pd.DataFrame, reduced: pd.DataFrame, n: int = 401) -> ResampledPair:
    reference = remove_initial_thickness(reference, n_samples=n)
    query = np.linspace(0.0, 1.0, int(n))
    sampled: dict[str, dict[str, np.ndarray]] = {"reference": {}, "reduced": {}}
    for family, frame in (("reference", reference), ("reduced", reduced)):
        for side in SIDES:
            curve = _side_curve(frame, side)
            initial = curve[["Initial_X", "Initial_Y"]].to_numpy(float)
            deformed = curve[["Deformed_X", "Deformed_Y"]].to_numpy(float)
            sampled[family][side] = _interp_xy(
                _normalized_arclength(initial), deformed, query
            )
    return ResampledPair(query, sampled["reference"], sampled["reduced"])


def _local_basis(centerline: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    tangent = np.gradient(centerline, axis=0)
    norm = np.linalg.norm(tangent, axis=1)
    if np.any(norm <= np.finfo(float).tiny):
        raise ValueError("centerline contains a zero tangent")
    tangent /= norm[:, None]
    return tangent, np.column_stack((-tangent[:, 1], tangent[:, 0]))


def _polyline_intersection_count(
    first: np.ndarray, second: np.ndarray, tolerance: float = 1.0e-10
) -> int:
    """Inline copy of the audited proper-intersection test; no legacy import."""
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
    nonparallel = np.abs(denominator) > tolerance
    safe = np.where(nonparallel, denominator, 1.0)
    first_parameter = cross(q, s[None, :, :]) / safe
    second_parameter = cross(q, r[:, None, :]) / safe
    interior = (
        nonparallel
        & (first_parameter > tolerance)
        & (first_parameter < 1.0 - tolerance)
        & (second_parameter > tolerance)
        & (second_parameter < 1.0 - tolerance)
    )
    return int(np.count_nonzero(interior))


def _opening_metrics(reference: pd.DataFrame, reduced: pd.DataFrame, alpha: float) -> dict[str, object]:
    pair = _resample_pair(reference, reduced, n=401)
    weights = np.ones(pair.s.size)
    weights[[0, -1]] = 0.5
    ref_left, ref_right = pair.reference["Left"], pair.reference["Right"]
    red_left, red_right = pair.reduced["Left"], pair.reduced["Right"]
    reference_jump = ref_right - ref_left
    jump = red_right - red_left
    reference_center = (1.0 - alpha) * ref_left + alpha * ref_right
    center = (1.0 - alpha) * red_left + alpha * red_right
    _, reference_normal = _local_basis(reference_center)
    _, normal = _local_basis(center)
    orientation = np.sign(np.sum(reference_jump * reference_normal, axis=1))
    orientation[orientation == 0.0] = 1.0
    reference_normal *= orientation[:, None]
    normal = np.where((np.sum(normal * reference_normal, axis=1) < 0.0)[:, None], -normal, normal)
    normal_gap = np.sum(jump * normal, axis=1)
    return {
        "sample_count": int(pair.s.size),
        "reference_mean_jump_norm": float(
            np.average(np.linalg.norm(reference_jump, axis=1), weights=weights)
        ),
        "raw_mean_jump_norm": float(np.average(np.linalg.norm(jump, axis=1), weights=weights)),
        "raw_mean_signed_normal_gap": float(np.average(normal_gap, weights=weights)),
        "raw_minimum_signed_normal_gap": float(np.min(normal_gap)),
        "raw_maximum_signed_normal_gap": float(np.max(normal_gap)),
        "raw_curve_intersection_count": _polyline_intersection_count(red_left, red_right),
    }


def _nearest_load(frame: pd.DataFrame, target: float) -> pd.DataFrame:
    loads = pd.to_numeric(frame["LoadFactor"], errors="raise").to_numpy(float)
    selected = float(loads[np.argmin(np.abs(loads - target))])
    return frame.loc[np.isclose(loads, selected)].copy()


def _raw_side(curve: pd.DataFrame) -> pd.DataFrame:
    output = curve.copy()
    output["Raw_Deformed_X"] = output["Deformed_X"]
    output["Raw_Deformed_Y"] = output["Deformed_Y"]
    output["Display_Deformed_X"] = output["Deformed_X"]
    output["Display_Deformed_Y"] = output["Deformed_Y"]
    return output


def _save_figure(fig: plt.Figure, base: Path) -> list[Path]:
    base.parent.mkdir(parents=True, exist_ok=True)
    outputs = [base.with_suffix(".png"), base.with_suffix(".svg"), base.with_suffix(".pdf")]
    fig.savefig(outputs[0], dpi=220, bbox_inches="tight")
    fig.savefig(outputs[1], bbox_inches="tight")
    fig.savefig(outputs[2], bbox_inches="tight")
    return outputs


def _convergence_status(case: dict[str, object], input_track: str) -> dict[str, object]:
    if input_track == "archived":
        return {
            "all_steps_converged": bool(case["all_steps_converged"]),
            "final_step_converged": bool(case["final_step_converged"]),
            "converged_step_count": int(case["converged_step_count"]),
            "step_count": int(case["step_count"]),
        }
    convergence_path = _package_path(str(case["run_convergence"]))
    convergence = pd.read_csv(convergence_path)
    values = convergence["Converged"].astype(str).str.lower().map(
        {"true": True, "false": False, "1": True, "0": False}
    )
    if values.isna().any() or values.empty:
        raise ValueError(f"invalid convergence flags in {convergence_path}")
    flags = values.to_numpy(dtype=bool)
    return {
        "all_steps_converged": bool(np.all(flags)),
        "final_step_converged": bool(flags[-1]),
        "converged_step_count": int(np.count_nonzero(flags)),
        "step_count": int(flags.size),
    }


def make_figure(
    case_manifest: Path,
    output_dir: Path,
    check_golden: bool,
    input_track: str,
) -> dict[str, object]:
    manifest = json.loads(case_manifest.read_text(encoding="utf-8"))
    reference_path = _package_path(manifest["reference_history"])
    reference_history = pd.read_csv(reference_path)
    reference_final = _nearest_load(reference_history, 1.0)
    reference_plot = remove_initial_thickness(reference_final, n_samples=401)

    cases = sorted(manifest["cases"], key=lambda item: float(item["alpha"]))
    if tuple(float(case["alpha"]) for case in cases) != ALPHAS:
        raise ValueError(f"expected alphas {ALPHAS}")

    fig, axes = plt.subplots(1, 3, figsize=(12.0, 5.2), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.06, right=0.99, bottom=0.15, top=0.88, wspace=0.25)
    source_parts: list[pd.DataFrame] = []
    metrics: list[dict[str, object]] = []

    for label, axis, case in zip(("(a)", "(b)", "(c)"), axes, cases, strict=True):
        alpha = float(case["alpha"])
        tag = str(case["tag"])
        config_path = _package_path(case["config"])
        interface_key = "interface" if input_track == "archived" else "run_interface"
        interface_path = _package_path(str(case[interface_key]))
        config = json.loads(config_path.read_text(encoding="utf-8"))
        interface = _read_interface(interface_path)
        case_metrics = {
            "alpha": alpha,
            "case": tag,
            **_opening_metrics(reference_final, interface, alpha),
            **_convergence_status(case, input_track),
        }
        if case_metrics["raw_curve_intersection_count"] != 0:
            raise RuntimeError(f"raw DDCM sides intersect for alpha={alpha:g}")
        metrics.append(case_metrics)

        for side in SIDES:
            reference_side = _raw_side(_side_curve(reference_plot, side))
            interface_side = _raw_side(_side_curve(interface, side))
            axis.plot(
                reference_side["Deformed_X"],
                reference_side["Deformed_Y"],
                color=RED,
                marker="s",
                markersize=2.4,
                markevery=22,
                label="Abaqus interphase" if side == "Left" else None,
            )
            axis.plot(
                interface_side["Deformed_X"],
                interface_side["Deformed_Y"],
                color=BLUE,
                marker="o",
                markersize=2.2,
                markevery=4,
                label="DDCM interface" if side == "Left" else None,
            )
            for method, curve in (
                ("Abaqus interphase", reference_side),
                ("DDCM interface", interface_side),
            ):
                part = curve[
                    [
                        "Side",
                        "Initial_X",
                        "Initial_Y",
                        "Raw_Deformed_X",
                        "Raw_Deformed_Y",
                        "Display_Deformed_X",
                        "Display_Deformed_Y",
                    ]
                ].copy()
                part.insert(0, "Safe_Modulus_Coh_n", float(config["Safe_Modulus_Coh_n"]))
                part.insert(0, "Safe_Modulus_memb", float(config["Safe_Modulus_memb"]))
                part.insert(0, "E_m", float(config["memb_E_mod"]))
                part.insert(0, "Method", method)
                part.insert(0, "case", tag)
                part.insert(0, "alpha", alpha)
                source_parts.append(part)

        kt = float(config["cohesive_kt_override"])
        kn = float(config["cohesive_kn_override"])
        axis.set_title(rf"$\alpha={alpha:g},\ K_t/K_n={kt:g}/{kn:g}$")
        axis.set_xlabel("$x$")
        axis.set_ylabel("$y$")
        axis.set_aspect("equal", adjustable="box")
        axis.legend(loc="center right")
        axis.text(-0.10, 1.08, label, transform=axis.transAxes, fontweight="bold")

    output_dir.mkdir(parents=True, exist_ok=True)
    source = pd.concat(source_parts, ignore_index=True)
    stem = "reverse_gradient_opening_calibrated_raw"
    source_path = output_dir / f"{stem}_source_data.csv"
    metrics_path = output_dir / f"{stem}_opening_metrics.csv"
    source.to_csv(source_path, index=False)
    pd.DataFrame(metrics).to_csv(metrics_path, index=False)
    figures = _save_figure(fig, output_dir / stem)
    plt.close(fig)

    golden_check: dict[str, object] | None = None
    if check_golden:
        golden = pd.read_csv(DEFAULT_GOLDEN_SOURCE)
        coordinate_columns = [
            "Initial_X",
            "Initial_Y",
            "Raw_Deformed_X",
            "Raw_Deformed_Y",
            "Display_Deformed_X",
            "Display_Deformed_Y",
        ]
        same_shape = golden.shape == source.shape
        max_difference = (
            float(
                np.max(
                    np.abs(
                        golden[coordinate_columns].to_numpy(float)
                        - source[coordinate_columns].to_numpy(float)
                    )
                )
            )
            if same_shape
            else float("inf")
        )
        golden_check = {
            "same_shape": same_shape,
            "maximum_coordinate_difference": max_difference,
            "tolerance": 1.0e-12,
            "passed": bool(same_shape and max_difference <= 1.0e-12),
        }
        if not golden_check["passed"]:
            raise RuntimeError(f"raw source differs from golden data: {golden_check}")

    output_manifest = {
        "figure": "Fig. 5 raw-coordinate track",
        "coordinate_track": "raw",
        "input_track": input_track,
        "display_transform": "identity",
        "numerical_regression_allowed": True,
        "source_manifest": str(case_manifest),
        "source_manifest_sha256": _sha256(case_manifest),
        "reference_history": str(reference_path),
        "reference_history_sha256": _sha256(reference_path),
        "source_data": str(source_path),
        "metrics": str(metrics_path),
        "outputs": [str(path) for path in figures],
        "golden_check": golden_check,
        "limitations": [
            "reverse_fixed_a02 has 6/12 converged nonzero steps; its final step converged",
            "only raw coordinates are used for numerical metrics",
        ],
    }
    manifest_path = output_dir / f"{stem}_manifest.json"
    manifest_path.write_text(
        json.dumps(output_manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return output_manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Regenerate the raw-coordinate Fig. 5 comparison directly from "
            "the three final DDCM interfaces and the finite-thickness history."
        )
    )
    parser.add_argument("--case-manifest", type=Path, default=DEFAULT_CASE_MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--input-track",
        choices=("archived", "runs"),
        default="archived",
        help="read packaged paper results or newly generated outputs/runs tables",
    )
    parser.add_argument("--check-golden", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = make_figure(
        args.case_manifest.resolve(),
        args.output_dir.resolve(),
        bool(args.check_golden),
        args.input_track,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
