from __future__ import annotations

import argparse
import csv
import importlib.util
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
BENCHMARK_ROOT = Path(__file__).resolve().parent
BUILD_SCRIPT = BENCHMARK_ROOT / "abaqus" / "build_submit_zero_thickness.py"
DEFAULT_ABAQUS = Path(r"D:\ABAQUS2023\commands\abaqus.bat")
DEFAULT_MESH_SUMMARY = BENCHMARK_ROOT / "reference" / "mesh_efficiency" / "generated_mesh_summary.csv"
DEFAULT_WORK_DIR = ROOT / "outputs" / "benchmarks" / "abaqus_work"
DEFAULT_OUT_CSV = ROOT / "outputs" / "benchmarks" / "mesh_efficiency" / "abaqus_cyclic_solver_observed.csv"
DEFAULT_CONFIG = BENCHMARK_ROOT / "configs" / "mesh_efficiency" / "abaqus_config.json"

LOAD_FACTORS = [
    0.0,
    0.06,
    0.12,
    0.18,
    0.24,
    0.30,
    0.36,
    0.42,
    0.48,
    0.54,
    0.60,
    0.54,
    0.48,
    0.42,
    0.36,
    0.30,
    0.24,
    0.18,
    0.12,
    0.06,
    0.0,
    0.1,
    0.2,
    0.3,
    0.4,
    0.5,
    0.6,
    0.7,
    0.8,
    0.9,
    1.0,
]


def parse_load_factors(text: str) -> list[float]:
    values = [float(part.strip()) for part in text.split(",") if part.strip()]
    if len(values) < 2:
        raise ValueError("--load-path-factors must contain at least two comma-separated values.")
    return values


def load_builder_module() -> Any:
    spec = importlib.util.spec_from_file_location("build_submit_zero_thickness", BUILD_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {BUILD_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def count_mesh(source_inp: Path) -> tuple[int, int]:
    builder = load_builder_module()
    mesh = builder.read_inp_mesh(str(source_inp))
    total, _counts = builder.count_elements(mesh)
    return len(mesh["nodes"]), int(total)


def _parse_job_time_summaries(dat_path: Path) -> list[dict[str, float | None]]:
    if not dat_path.exists():
        return []
    lines = dat_path.read_text(errors="ignore").splitlines()
    summaries: list[dict[str, float | None]] = []
    patterns = {
        "user_s": r"USER TIME \(SEC\)\s*=\s*([0-9.Ee+\-]+)",
        "system_s": r"SYSTEM TIME \(SEC\)\s*=\s*([0-9.Ee+\-]+)",
        "cpu_s": r"TOTAL CPU TIME \(SEC\)\s*=\s*([0-9.Ee+\-]+)",
        "wall_s": r"WALLCLOCK TIME \(SEC\)\s*=\s*([0-9.Ee+\-]+)",
    }
    for i, line in enumerate(lines):
        if "JOB TIME SUMMARY" not in line:
            continue
        block = "\n".join(lines[i : i + 8])
        summary: dict[str, float | None] = {}
        for key, pattern in patterns.items():
            match = re.search(pattern, block)
            summary[key] = float(match.group(1)) if match else None
        summaries.append(summary)
    return summaries


def parse_dat_times(dat_path: Path) -> dict[str, float | str | None]:
    summaries = _parse_job_time_summaries(dat_path)
    if not summaries:
        return {
            "abaqus_input_cpu_s": None,
            "abaqus_input_wall_s": None,
            "abaqus_analysis_cpu_s": None,
            "abaqus_analysis_wall_s": None,
            "abaqus_cpu_s": None,
            "abaqus_dat_wall_s": None,
            "abaqus_solver_time_s": None,
            "abaqus_solver_time_source": "missing_dat",
        }
    input_summary = summaries[0] if len(summaries) > 1 else None
    analysis_summary = summaries[-1]
    analysis_cpu = analysis_summary.get("cpu_s")
    analysis_wall = analysis_summary.get("wall_s")
    return {
        "abaqus_input_cpu_s": input_summary.get("cpu_s") if input_summary else None,
        "abaqus_input_wall_s": input_summary.get("wall_s") if input_summary else None,
        "abaqus_analysis_cpu_s": analysis_cpu,
        "abaqus_analysis_wall_s": analysis_wall,
        "abaqus_cpu_s": analysis_cpu,
        "abaqus_dat_wall_s": analysis_wall,
        "abaqus_solver_time_s": analysis_cpu,
        "abaqus_solver_time_source": "dat_analysis_cpu_time",
    }


def parse_sta(sta_path: Path) -> dict[str, int | str]:
    if not sta_path.exists():
        return {"abaqus_increments": 0, "abaqus_total_iterations": 0, "status": "missing_sta"}
    inc = 0
    total_iters = 0
    status = "unknown"
    with sta_path.open("r", errors="ignore") as fp:
        for line in fp:
            if "THE ANALYSIS HAS COMPLETED SUCCESSFULLY" in line:
                status = "completed"
            elif "THE ANALYSIS HAS NOT BEEN COMPLETED" in line:
                status = "not_completed"
            parts = line.split()
            if len(parts) >= 7 and parts[0].isdigit() and parts[1].isdigit():
                inc = max(inc, int(parts[1]))
                try:
                    total_iters += int(parts[5])
                except ValueError:
                    pass
    return {"abaqus_increments": inc, "abaqus_total_iterations": total_iters, "status": status}


def remove_old_job_files(work_dir: Path, job_name: str) -> None:
    work_dir.mkdir(parents=True, exist_ok=True)
    for path in work_dir.glob(job_name + ".*"):
        if path.is_file():
            path.unlink()


def generate_input(
    source_inp: Path,
    job_name: str,
    work_dir: Path,
    config: Path,
    bulk_model: str,
    nlgeom: str,
    bd: float,
    load_factors: list[float],
) -> Path:
    inc = 1.0 / float(len(load_factors) - 1)
    cmd = [
        sys.executable,
        str(BUILD_SCRIPT),
        "--source-inp",
        str(source_inp),
        "--work-dir",
        str(work_dir),
        "--job-name",
        job_name,
        "--config",
        str(config),
        "--bd",
        str(bd),
        "--bulk-model",
        bulk_model,
        "--nlgeom",
        nlgeom,
        "--time-period",
        "1.0",
        "--initial-inc",
        f"{inc:.12g}",
        "--max-inc",
        f"{inc:.12g}",
        "--min-inc",
        "1e-9",
        "--max-num-inc",
        "10000",
        "--load-path-factors",
        ",".join(f"{v:.12g}" for v in load_factors),
        "--no-submit",
        "--no-mesh-image",
        "--no-extract",
    ]
    subprocess.run(cmd, cwd=ROOT, check=True)
    inp_path = work_dir / f"{job_name}.inp"
    if not inp_path.exists():
        raise FileNotFoundError(inp_path)
    return inp_path


def run_abaqus_solver(abaqus: Path, inp_path: Path, job_name: str, work_dir: Path, cpus: int) -> tuple[float, int]:
    cmd = [str(abaqus), f"job={job_name}", f"input={inp_path.name}", f"cpus={cpus}", "interactive"]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=work_dir)
    elapsed = time.perf_counter() - t0
    return elapsed, int(proc.returncode)


def job_rows(mesh_summary: Path, include_original: bool) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if mesh_summary.exists():
        mesh_df = pd.read_csv(mesh_summary)
        for row in mesh_df.to_dict("records"):
            rows.append(
                {
                    "mesh_name": row["mesh_name"],
                    "source_inp": BENCHMARK_ROOT / "abaqus" / "inputs" / "source_meshes" / f"{row['mesh_name']}.inp",
                    "n_nodes": int(row["n_nodes"]),
                    "n_elements": int(row["n_elements"]),
                }
            )
    if include_original:
        source_inp = ROOT / "ABAQUS_FILE" / "Job-0409.inp"
        n_nodes, n_elements = count_mesh(source_inp)
        rows.append(
            {
                "mesh_name": "Job-0409_original",
                "source_inp": source_inp,
                "n_nodes": n_nodes,
                "n_elements": n_elements,
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--abaqus", type=Path, default=DEFAULT_ABAQUS)
    parser.add_argument("--mesh-summary", type=Path, default=DEFAULT_MESH_SUMMARY)
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    parser.add_argument("--out-csv", type=Path, default=DEFAULT_OUT_CSV)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--bulk-model", choices=("neo_hooke", "linear_elastic"), default="neo_hooke")
    parser.add_argument("--nlgeom", choices=("YES", "NO"), default="YES")
    parser.add_argument("--bd", type=float, default=0.05)
    parser.add_argument("--cpus", type=int, default=1)
    parser.add_argument("--include-original", action="store_true")
    parser.add_argument("--only", nargs="*", default=None, help="Optional mesh_name filter.")
    parser.add_argument("--load-path-factors", default="0,1")
    parser.add_argument("--dry-run", action="store_true", help="Resolve the three local jobs without launching Abaqus.")
    parser.add_argument("--generate-only", action="store_true", help="Generate Abaqus inputs but do not launch the solver.")
    args = parser.parse_args()

    if not args.generate_only and not args.dry_run and not args.abaqus.exists():
        raise FileNotFoundError(args.abaqus)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)

    rows = job_rows(args.mesh_summary, include_original=args.include_original)
    if args.only:
        wanted = set(args.only)
        rows = [row for row in rows if row["mesh_name"] in wanted]

    if args.dry_run:
        print(pd.DataFrame(rows).to_string(index=False))
        return

    result_rows: list[dict[str, Any]] = []
    load_factors = parse_load_factors(args.load_path_factors)
    for row in rows:
        mesh_name = str(row["mesh_name"])
        job_name = f"{mesh_name}_abaqus_cyclic_damage_coh"
        source_inp = Path(row["source_inp"])
        remove_old_job_files(args.work_dir, job_name)
        inp_path = generate_input(
            source_inp=source_inp,
            job_name=job_name,
            work_dir=args.work_dir,
            config=args.config,
            bulk_model=args.bulk_model,
            nlgeom=args.nlgeom,
            bd=args.bd,
            load_factors=load_factors,
        )
        if args.generate_only:
            print(f"generated {inp_path}")
            continue
        elapsed, return_code = run_abaqus_solver(args.abaqus, inp_path, job_name, args.work_dir, args.cpus)
        sta_info = parse_sta(args.work_dir / f"{job_name}.sta")
        dat_info = parse_dat_times(args.work_dir / f"{job_name}.dat")
        result = {
            "mesh_name": mesh_name,
            "n_nodes": int(row["n_nodes"]),
            "n_elements": int(row["n_elements"]),
            "abaqus_job_name": job_name,
            "abaqus_process_wall_s": elapsed,
            "abaqus_return_code": return_code,
            "source_inp": str(source_inp),
            "input_inp": str(inp_path),
            "protocol": "custom_load_path_factors",
            "timing_scope": "abaqus_dat_analysis_cpu_time",
            "bulk_model": args.bulk_model,
            "nlgeom": args.nlgeom,
            "bd": args.bd,
            "load_path_factors": ",".join(f"{v:.12g}" for v in load_factors),
        }
        result.update(sta_info)
        result.update(dat_info)
        result["abaqus_wall_s"] = result.get("abaqus_solver_time_s")
        result_rows.append(result)
        pd.DataFrame(result_rows).to_csv(args.out_csv, index=False, quoting=csv.QUOTE_MINIMAL)
        print(pd.DataFrame([result])[["mesh_name", "n_elements", "abaqus_wall_s", "abaqus_increments", "status"]].to_string(index=False))

    print(args.out_csv)


if __name__ == "__main__":
    main()
