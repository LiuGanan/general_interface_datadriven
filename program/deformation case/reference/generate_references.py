from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
SOURCE_INPUT = PACKAGE_ROOT / "inputs" / "Job-3.inp"
SOURCE_UMAT = PACKAGE_ROOT / "inputs" / "a.f"
STATION_CSV = PACKAGE_ROOT / "reference" / "abaqus_interface_job3_outer.csv"
EXTRACTOR = PACKAGE_ROOT / "reference" / "extract_abaqus_history.py"
DEFAULT_OUTPUT = PACKAGE_ROOT / "outputs" / "abaqus_reference"

GRADIENT_MATERIALS = {
    "forward": {
        "_PickedSet82": "soft",
        "_PickedSet83": "mid",
        "_PickedSet84": "hard",
    },
    "reverse": {
        "_PickedSet82": "hard",
        "_PickedSet83": "mid",
        "_PickedSet84": "soft",
    },
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replace_gradient_sections(text: str, gradient: str) -> str:
    if gradient not in GRADIENT_MATERIALS:
        raise ValueError(f"unsupported gradient: {gradient}")
    output = text
    for element_set, material in GRADIENT_MATERIALS[gradient].items():
        prefix = f"*Solid Section, elset={element_set}, material="
        matches = [
            line
            for line in output.splitlines()
            if line.lower().startswith(prefix.lower())
        ]
        if len(matches) != 1:
            raise ValueError(
                f"expected one section assignment for {element_set}, found {len(matches)}"
            )
        output = output.replace(matches[0], f"{prefix}{material}")
    return output


def _run_checked(command: list[str], cwd: Path, log_path: Path) -> None:
    result = subprocess.run(
        command,
        cwd=cwd,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    log_path.write_text(result.stdout, encoding="utf-8", errors="replace")
    if result.returncode != 0:
        raise RuntimeError(
            f"command failed with return code {result.returncode}; see {log_path}"
        )


def prepare_and_run(
    output_dir: Path,
    gradients: list[str],
    targets: list[float],
    reuse: bool,
    prepare_only: bool,
    abaqus_command: str,
) -> list[dict[str, object]]:
    for path in (SOURCE_INPUT, SOURCE_UMAT, STATION_CSV, EXTRACTOR):
        if not path.is_file():
            raise FileNotFoundError(path)

    abaqus = None if prepare_only else shutil.which(abaqus_command)
    if not prepare_only and abaqus is None:
        raise FileNotFoundError(
            f"Abaqus command {abaqus_command!r} was not found on PATH; "
            "use --prepare-only to generate the input decks without solving"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    source_text = SOURCE_INPUT.read_text(encoding="utf-8", errors="replace")
    target_text = ",".join(f"{value:g}" for value in targets)
    records: list[dict[str, object]] = []

    for gradient in gradients:
        case_dir = output_dir / gradient
        case_dir.mkdir(parents=True, exist_ok=True)
        job_name = f"job2_ft_{gradient}"
        input_path = case_dir / f"{job_name}.inp"
        input_path.write_text(
            replace_gradient_sections(source_text, gradient),
            encoding="utf-8",
        )
        odb_path = case_dir / f"{job_name}.odb"
        geometry_csv = case_dir / "finite_thickness_history.csv"
        reaction_csv = case_dir / "finite_thickness_reaction.csv"
        metadata_json = case_dir / "extraction_metadata.json"

        record: dict[str, object] = {
            "gradient": gradient,
            "materials": GRADIENT_MATERIALS[gradient],
            "input": str(input_path.relative_to(PACKAGE_ROOT)),
            "input_sha256": _sha256(input_path),
            "source_input_sha256": _sha256(SOURCE_INPUT),
            "source_umat_sha256": _sha256(SOURCE_UMAT),
            "station_csv_sha256": _sha256(STATION_CSV),
            "targets": targets,
            "status": "prepared" if prepare_only else "pending",
        }
        if prepare_only:
            records.append(record)
            continue

        if not reuse or not odb_path.is_file():
            _run_checked(
                [
                    str(abaqus),
                    f"job={job_name}",
                    f"input={input_path.name}",
                    f"user={SOURCE_UMAT}",
                    "interactive",
                ],
                cwd=case_dir,
                log_path=case_dir / "abaqus_run.log",
            )
        if not odb_path.is_file():
            raise FileNotFoundError(odb_path)

        if not reuse or not all(
            path.is_file() for path in (geometry_csv, reaction_csv, metadata_json)
        ):
            _run_checked(
                [
                    str(abaqus),
                    "python",
                    str(EXTRACTOR),
                    "--odb",
                    str(odb_path),
                    "--reference-stations",
                    str(STATION_CSV),
                    "--out-geometry",
                    str(geometry_csv),
                    "--out-reaction",
                    str(reaction_csv),
                    "--out-metadata",
                    str(metadata_json),
                    "--targets",
                    target_text,
                    "--gradient",
                    gradient,
                ],
                cwd=PACKAGE_ROOT,
                log_path=case_dir / "abaqus_extract.log",
            )
        record.update(
            {
                "status": "complete",
                "odb": str(odb_path.relative_to(PACKAGE_ROOT)),
                "geometry_csv": str(geometry_csv.relative_to(PACKAGE_ROOT)),
                "reaction_csv": str(reaction_csv.relative_to(PACKAGE_ROOT)),
                "metadata": json.loads(metadata_json.read_text(encoding="utf-8")),
            }
        )
        records.append(record)

    manifest_path = output_dir / "reference_manifest.json"
    manifest_path.write_text(
        json.dumps(records, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return records


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare, solve, and extract the forward/reverse finite-thickness "
            "Job-3 Abaqus references used by manuscript Figs. 4 and 5."
        )
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--gradients",
        nargs="+",
        choices=tuple(GRADIENT_MATERIALS),
        default=list(GRADIENT_MATERIALS),
    )
    parser.add_argument(
        "--targets",
        nargs="+",
        type=float,
        default=[0.25, 0.50, 0.75, 1.00],
    )
    parser.add_argument("--reuse", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--abaqus-command", default="abaqus")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    records = prepare_and_run(
        args.output_dir.resolve(),
        list(args.gradients),
        [float(value) for value in args.targets],
        bool(args.reuse),
        bool(args.prepare_only),
        str(args.abaqus_command),
    )
    print(json.dumps(records, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
