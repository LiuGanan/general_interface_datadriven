#!/usr/bin/env python3
"""Static audit for portability, scope and frozen legacy semantics."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PUBLIC_CONFIGS = {
    "flat_general", "flat_cohesive_only", "s_general", "s_cohesive_only",
    "alpha_02_general", "alpha_02_cohesive_only",
    "alpha_05_general", "alpha_05_cohesive_only",
    "alpha_08_general", "alpha_08_cohesive_only",
}
CORE_FILES = {"__init__.py", "config.py", "mesh.py", "fe.py", "projectors.py", "solver.py"}
FORMAL_DB_CONFIGS = {
    "analytic_reference.json", "bulk_n21.json", "bulk_n31.json", "bulk_n41.json",
    "cohesive_ndelta21.json", "cohesive_ndelta41.json", "cohesive_ndelta81.json",
}
FORBIDDEN_SUFFIXES = {".dat", ".odb", ".com", ".msg", ".prt", ".sta", ".pyc", ".npz", ".npy"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def audit() -> list[str]:
    errors: list[str] = []
    configs = sorted((ROOT / "configs").glob("*.json"))
    if {path.stem for path in configs} != PUBLIC_CONFIGS:
        errors.append("configs/ must contain exactly the ten public manuscript cases")
    for path in configs:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if Path(str(payload.get("source_root", ""))).is_absolute():
            errors.append(f"absolute source_root: {path.relative_to(ROOT)}")
        if payload.get("coh_history_data_path") is not None:
            errors.append(f"external cohesive data path: {path.relative_to(ROOT)}")
        if payload.get("coh_history_database_source") != "generated":
            errors.append(f"cohesive source is not generated: {path.relative_to(ROOT)}")

    core = {path.name for path in (ROOT / "KDdd").glob("*.py")}
    if core != CORE_FILES:
        errors.append(f"KDdd closure differs from six-file freeze: {sorted(core)}")
    projector_text = (ROOT / "KDdd" / "projectors.py").read_text(encoding="utf-8")
    start = projector_text.index("    def _build_membrane_database")
    end = projector_text.index("    def _build_cohesive_effective_database", start)
    membrane_builder = projector_text[start:end].lower()
    if "identity" in membrane_builder or "vstack" in membrane_builder or "concatenate([states" in membrane_builder:
        errors.append("legacy membrane builder appears to append an extra state")
    alpha = json.loads((ROOT / "configs" / "alpha_05_general.json").read_text(encoding="utf-8"))
    if (int(alpha["memb_db_f11_points"]) + 1) * (int(alpha["memb_db_f21_points"]) + 1) != 6561:
        errors.append("legacy 6561-row membrane contract is broken")

    formal = {path.name for path in (ROOT / "benchmarks" / "configs" / "database_convergence").glob("*.json")}
    if formal != FORMAL_DB_CONFIGS:
        errors.append(f"database convergence configs are not the formal 3+3 closure: {sorted(formal)}")
    mesh_configs = sorted((ROOT / "benchmarks" / "configs" / "mesh_efficiency").glob("*_kddd.json"))
    if len(mesh_configs) != 3:
        errors.append("mesh efficiency must contain exactly three KDDD configs")

    figure_hashes = json.loads((ROOT / "expected" / "figure_hashes.json").read_text(encoding="utf-8"))
    for relative, expected in figure_hashes["figures"].items():
        figure = ROOT / relative
        if not figure.is_file() or sha256(figure) != expected:
            errors.append(f"final figure hash mismatch: {relative}")

    for path in ROOT.rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(ROOT)
        lower_parts = [part.lower() for part in rel.parts]
        if "__pycache__" in lower_parts:
            # Importing this audit from the unit suite creates an ignored cache.
            # Repository-level checks verify that no cache is tracked; its local
            # presence is not part of the public package.
            continue
        if "peel" in str(rel).lower():
            errors.append(f"peel file/content path in damage package: {rel}")
        if path.suffix.lower() in FORBIDDEN_SUFFIXES:
            errors.append(f"forbidden generated/binary result file: {rel}")
        if path.stat().st_size > 50 * 1024 * 1024:
            errors.append(f"file larger than 50 MiB: {rel}")

    provenance = ROOT / "provenance.json"
    if provenance.exists():
        payload = json.loads(provenance.read_text(encoding="utf-8"))
        for entry in payload.get("files", []):
            destination = ROOT / entry["destination"]
            if not destination.is_file():
                errors.append(f"provenance destination missing: {entry['destination']}")
            elif sha256(destination) != entry["destination_sha256"]:
                errors.append(f"provenance destination hash mismatch: {entry['destination']}")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    errors = audit()
    report = {"ok": not errors, "errors": errors, "root": str(ROOT)}
    print(json.dumps(report, indent=2) if args.json else ("PASS" if not errors else "\n".join(errors)))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
