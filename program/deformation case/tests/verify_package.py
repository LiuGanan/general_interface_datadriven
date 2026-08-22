from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from run_case import inspect_case  # noqa: E402
from reference.generate_references import replace_gradient_sections  # noqa: E402


EXPECTED_DATABASE_COUNTS = {
    "forward_alpha02.json": {"bulk": 814097, "membrane": 962, "cohesive": 6820},
    "forward_alpha05.json": {"bulk": 814097, "membrane": 962, "cohesive": 6820},
    "forward_alpha08.json": {"bulk": 814097, "membrane": 962, "cohesive": 52490},
    "reverse_alpha02.json": {"bulk": 814097, "membrane": 962, "cohesive": 52490},
    "reverse_alpha05.json": {"bulk": 814097, "membrane": 962, "cohesive": 215586},
    "reverse_alpha08.json": {"bulk": 814097, "membrane": 962, "cohesive": 215586},
}


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _assert_close(left, right, tolerance: float = 1.0e-12) -> float:
    difference = float(np.max(np.abs(np.asarray(left, float) - np.asarray(right, float))))
    assert difference <= tolerance, difference
    return difference


def _node_accounting(path: Path) -> dict[str, int]:
    node_ids: set[int] = set()
    referenced: set[int] = set()
    displacement: set[int] = set()
    mode = ""
    element_type = ""
    for raw_line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("**"):
            continue
        if line.startswith("*"):
            lower = line.lower()
            if lower.startswith("*node"):
                mode = "node"
            elif lower.startswith("*element"):
                mode = "element"
                match = re.search(r"type\s*=\s*([^,\s]+)", line, re.IGNORECASE)
                element_type = match.group(1).upper() if match else ""
            else:
                mode = ""
            continue
        values = [value.strip() for value in line.split(",") if value.strip()]
        if mode == "node":
            node_ids.add(int(values[0]))
        elif mode == "element":
            connectivity = {int(value) for value in values[1:]}
            referenced.update(connectivity)
            if element_type == "COH2D4P":
                displacement.update(int(value) for value in values[1:5])
            else:
                displacement.update(connectivity)
    return {
        "node_cards": len(node_ids),
        "unreferenced_nodes": len(node_ids - referenced),
        "pressure_only_nodes": len((referenced - displacement) & node_ids),
        "displacement_nodes": len(displacement & node_ids),
    }


def main() -> None:
    report: dict[str, object] = {}

    python_files = sorted(ROOT.rglob("*.py"))
    for path in python_files:
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    report["python_ast_files"] = len(python_files)

    core_files = {path.name for path in (ROOT / "KDdd").glob("*.py")}
    assert core_files == {
        "__init__.py",
        "config.py",
        "mesh.py",
        "fe.py",
        "projectors.py",
        "rebalance.py",
        "solver.py",
    }
    report["kddd_core_files"] = sorted(core_files)

    registry = json.loads((ROOT / "configs" / "cases.json").read_text(encoding="utf-8"))
    assert len(registry["cases"]) == 6
    config_audits = {}
    for case in registry["cases"]:
        config_path = ROOT / case["config"]
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        assert payload["source_root"] == ".."
        assert payload["filename"] == "inputs/Job-2"
        assert payload["write_outputs"] is False
        assert payload["bulk_data_path"] is None
        assert payload["coh_history_data_path"] is None
        _, audit = inspect_case(config_path)
        assert audit["expected_database_records"] == EXPECTED_DATABASE_COUNTS[config_path.name]
        assert audit["input_cards"]["node_cards"] == 9193
        assert audit["solver_displacement_nodes"] == 8281
        assert audit["solver_bulk_elements"] == 8010
        assert audit["solver_interface_elements"] == 110
        config_audits[config_path.name] = audit["expected_database_records"]
    report["full_config_dry_run_counts"] = config_audits

    registry_text = (ROOT / "configs" / "cases.json").read_text(encoding="utf-8")
    assert "26-7-23-python-KDtree" not in registry_text
    assert not re.search(r"[A-Za-z]:\\", registry_text)

    accounting = _node_accounting(ROOT / "inputs" / "Job-2.inp")
    assert accounting == {
        "node_cards": 9193,
        "unreferenced_nodes": 801,
        "pressure_only_nodes": 111,
        "displacement_nodes": 8281,
    }
    report["job2_node_accounting"] = accounting

    forbidden_material_files = [
        str(path.relative_to(ROOT))
        for path in ROOT.rglob("*")
        if path.is_file() and path.suffix.lower() in {".npy", ".npz"}
    ]
    assert not forbidden_material_files
    report["shipped_binary_material_database_files"] = forbidden_material_files

    fig4_manifest = pd.read_csv(ROOT / "data" / "fig4" / "fig4_yspan_transform_manifest.csv")
    fig4_max_residual = 0.0
    for row in fig4_manifest.itertuples(index=False):
        label = f"{float(row.alpha):.1f}"
        raw = pd.read_csv(ROOT / "data" / "fig4" / "interface_raw_solver_data" / f"interface_raw_alpha_{label}.csv")
        display = pd.read_csv(ROOT / "data" / "fig4" / "interface_yspan_aligned_display_data" / f"interface_yspan_aligned_alpha_{label}.csv")
        assert raw.shape[0] == display.shape[0]
        _assert_close(raw["Deformed_X"], display["Deformed_X"])
        _assert_close(raw["Deformed_Y"], display["Deformed_Y_raw"])
        expected_y = float(row.y_scale) * raw["Deformed_Y"].to_numpy(float) + float(row.y_offset)
        fig4_max_residual = max(fig4_max_residual, _assert_close(expected_y, display["Deformed_Y"]))
        assert str(row.quantitative_use).lower() == "raw only"
    report["fig4_affine_max_residual"] = fig4_max_residual

    plot4 = _load_module("portable_plot_fig4", ROOT / "plots" / "plot_fig4.py")
    loaded4, _, source4, _ = plot4._read_inputs(ROOT / "data" / "fig4")
    assert len(loaded4) == 3
    assert source4.groupby(["alpha", "Method", "Side"]).ngroups == 12
    assert {"Raw_Deformed_X", "Raw_Deformed_Y", "Display_Deformed_X", "Display_Deformed_Y"}.issubset(source4.columns)

    raw_source_path = ROOT / "data" / "fig5" / "raw" / "golden" / "reverse_gradient_opening_calibrated_raw_source_data.csv"
    raw_source = pd.read_csv(raw_source_path)
    _assert_close(raw_source["Raw_Deformed_X"], raw_source["Display_Deformed_X"])
    _assert_close(raw_source["Raw_Deformed_Y"], raw_source["Display_Deformed_Y"])

    display_plot = _load_module("portable_plot_fig5_display", ROOT / "plots" / "plot_fig5_display.py")
    rebuilt_display, rebuilt_transforms = display_plot._build_display_source(raw_source)
    golden_display = pd.read_csv(
        ROOT / "data" / "fig5" / "display" / "golden"
        / "reverse_gradient_endpoint_aligned_tnr_24pt_compact_source_data.csv"
    )
    coordinate_columns = ["Raw_Deformed_X", "Raw_Deformed_Y", "Display_Deformed_X", "Display_Deformed_Y"]
    fig5_max_difference = _assert_close(
        rebuilt_display[coordinate_columns], golden_display[coordinate_columns]
    )
    golden_transforms = pd.read_csv(
        ROOT / "data" / "fig5" / "display" / "golden"
        / "reverse_gradient_endpoint_aligned_tnr_24pt_compact_transform_manifest.csv"
    )
    numeric_transform_columns = [
        column for column in rebuilt_transforms.columns
        if pd.api.types.is_numeric_dtype(rebuilt_transforms[column])
    ]
    _assert_close(
        rebuilt_transforms[numeric_transform_columns],
        golden_transforms[numeric_transform_columns],
    )
    assert float(rebuilt_transforms["maximum_absolute_x_shift"].max()) == 0.0
    report["fig5_display_rebuild_max_coordinate_difference"] = fig5_max_difference
    report["fig5_display_maximum_absolute_y_shift"] = float(
        rebuilt_transforms["maximum_absolute_y_shift"].max()
    )

    reverse_cases = json.loads((ROOT / "data" / "fig5" / "raw" / "cases.json").read_text(encoding="utf-8"))
    alpha02 = next(case for case in reverse_cases["cases"] if np.isclose(case["alpha"], 0.2))
    convergence = pd.read_csv(ROOT / alpha02["convergence"])
    flags = convergence["Converged"].astype(str).str.lower().eq("true").to_numpy(bool)
    assert flags.size == 12
    assert np.count_nonzero(flags) == 6
    assert not np.all(flags)
    assert flags[-1]
    report["reverse_alpha02_convergence"] = {
        "converged_step_count": 6,
        "step_count": 12,
        "all_steps_converged": False,
        "final_step_converged": True,
    }

    source_input = (ROOT / "inputs" / "Job-3.inp").read_text(encoding="utf-8", errors="replace")
    forward_input = replace_gradient_sections(source_input, "forward")
    reverse_input = replace_gradient_sections(source_input, "reverse")
    assert forward_input != reverse_input
    for material in ("soft", "mid", "hard"):
        assert forward_input.lower().count(f"material={material}") >= 1
        assert reverse_input.lower().count(f"material={material}") >= 1
    report["abaqus_gradient_prepare"] = "passed"

    provenance_path = ROOT / "provenance.json"
    assert provenance_path.is_file()
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    for entry in provenance["files"]:
        package_path = ROOT / entry["package_path"]
        assert package_path.is_file(), package_path
        assert _sha256(package_path) == entry["package_sha256"], package_path
    report["provenance_hash_entries_checked"] = len(provenance["files"])

    report["status"] = "passed"
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
