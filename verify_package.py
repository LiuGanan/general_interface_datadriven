"""Repository-level, dependency-free reproducibility-package checks."""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
PROGRAM = ROOT / "program"
CASES = ("deformation case", "damage interface case", "peel case")
FORBIDDEN_SUFFIXES = {
    ".odb",
    ".lck",
    ".msg",
    ".dat",
    ".com",
    ".prt",
    ".sim",
    ".sta",
    ".npz",
    ".npy",
    ".h5",
    ".hdf5",
    ".mat",
}
GITHUB_LIMIT = 100 * 1024 * 1024
WINDOWS_ABSOLUTE = re.compile(r"^[A-Za-z]:[\\/]")


def _iter_files(root: Path):
    for path in root.rglob("*"):
        if (
            path.is_file()
            and ".git" not in path.parts
            and "__pycache__" not in path.parts
        ):
            yield path


def _walk_strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _walk_strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _walk_strings(item)


def _is_operational_config(path: Path) -> bool:
    lowered = {part.lower() for part in path.parts}
    return bool({"config", "configs"} & lowered) and path.name != "provenance.json"


def _verify_manifest(errors: list[str]) -> None:
    manifest = ROOT / "SHA256SUMS"
    if not manifest.exists():
        return
    for number, raw in enumerate(manifest.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        try:
            expected, relative = raw.split("  ", 1)
        except ValueError:
            errors.append(f"SHA256SUMS:{number}: malformed line")
            continue
        candidate = ROOT / Path(relative)
        if not candidate.is_file():
            errors.append(f"SHA256SUMS:{number}: missing {relative}")
            continue
        actual = hashlib.sha256(candidate.read_bytes()).hexdigest()
        if actual.lower() != expected.lower():
            errors.append(f"SHA256 mismatch: {relative}")


def main() -> int:
    errors: list[str] = []

    for case in CASES:
        case_root = PROGRAM / case
        if not case_root.is_dir():
            errors.append(f"missing case directory: program/{case}")
            continue
        if not (case_root / "README.md").is_file():
            errors.append(f"missing reviewer README: program/{case}/README.md")

    for path in _iter_files(ROOT):
        relative = path.relative_to(ROOT).as_posix()
        if path.suffix.lower() in FORBIDDEN_SUFFIXES:
            errors.append(f"forbidden generated dataset or solver product: {relative}")
        if path.stat().st_size >= GITHUB_LIMIT:
            errors.append(f"file reaches GitHub 100 MiB limit: {relative}")
        if path.suffix.lower() != ".json":
            continue
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            errors.append(f"invalid JSON {relative}: {exc}")
            continue
        if _is_operational_config(path):
            for text in _walk_strings(value):
                if WINDOWS_ABSOLUTE.match(text) or text.startswith("\\\\"):
                    errors.append(f"absolute path in operational config {relative}: {text}")

    _verify_manifest(errors)

    if errors:
        print("PACKAGE CHECK FAILED")
        for error in errors:
            print(f"- {error}")
        return 1

    print("PACKAGE CHECK PASSED")
    print(f"- cases: {len(CASES)}")
    print(f"- files checked: {sum(1 for _ in _iter_files(ROOT))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
