from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import scipy
from threadpoolctl import threadpool_info, threadpool_limits


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BENCHMARK_ROOT = Path(__file__).resolve().parent
for path in (PROJECT_ROOT, BENCHMARK_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from KDdd import load_run_config  # noqa: E402
from KDdd.projectors import (  # noqa: E402
    MetricKDTree,
    ProjectorManager,
    _bulk_pk_response_batch,
)


DEFAULT_OUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "benchmarks"
    / "kdtree_strict_query_benchmark"
)


def build_project_database(points_per_axis: int, leafsize: int) -> MetricKDTree:
    """Build the project's actual 8D bulk material-state database."""
    cfg = load_run_config(
        None,
        overrides={
            "source_root": str(PROJECT_ROOT),
            "case": "nodamage_no_memb",
            "memb_mode": "off",
            "bulk_projection_mode": "kdtree",
            "coh_projection_mode": "analytic",
            "bulk_db_points_per_axis": int(points_per_axis) - 1,
            "bulk_kdtree_law": "neo_hookean_abaqus",
            "bulk_db_diag_min": 1.0e-4,
            "bulk_db_diag_max": 2.0,
            "bulk_db_shear_min": -1.0,
            "bulk_db_shear_max": 1.0,
            "E_mod": 1000.0,
            "nu": 0.3,
            "Safe_Modulus_bulk": 4500.0,
            "kdtree_leafsize": int(leafsize),
            "kdtree_workers": 1,
        },
        default_source_root=PROJECT_ROOT,
    )
    manager = ProjectorManager(cfg)
    database = manager.bulk_db_strong
    if database is None:
        raise RuntimeError("The requested project bulk KD-tree was not built.")
    return database


def make_queries(
    database: MetricKDTree,
    n_query: int,
    seed: int,
) -> np.ndarray:
    """Generate one physical query distribution independent of database size."""
    rng = np.random.default_rng(int(seed))
    if database.states.shape[1] != 8:
        raise ValueError("The strict bulk benchmark expects 8D [F,P] states.")
    deformation = np.empty((int(n_query), 4), dtype=np.float64)
    deformation[:, 0] = rng.uniform(0.75, 1.25, size=int(n_query))
    deformation[:, 3] = rng.uniform(0.75, 1.25, size=int(n_query))
    deformation[:, 1] = rng.uniform(-0.25, 0.25, size=int(n_query))
    deformation[:, 2] = rng.uniform(-0.25, 0.25, size=int(n_query))
    if np.any(
        deformation[:, 0] * deformation[:, 3]
        - deformation[:, 1] * deformation[:, 2]
        <= 0.0
    ):
        raise RuntimeError("The controlled query generator produced det(F)<=0.")
    stress = _bulk_pk_response_batch(
        deformation,
        E_mod=1000.0,
        nu=0.3,
        law="neo_hookean_abaqus",
    )
    return np.ascontiguousarray(np.concatenate([deformation, stress], axis=1))


def blocked_exhaustive_query(
    query_features: np.ndarray,
    database: MetricKDTree,
    *,
    block_rows: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact exhaustive nearest neighbour with bounded temporary memory."""
    query = np.ascontiguousarray(np.asarray(query_features, dtype=np.float64))
    transformed_query = np.ascontiguousarray(query @ database.transform)
    transformed_database = np.asarray(database.tree.data, dtype=np.float64)
    query_norm = np.einsum("ij,ij->i", transformed_query, transformed_query)
    best_distance_sq = np.full(transformed_query.shape[0], np.inf, dtype=np.float64)
    best_index = np.full(transformed_query.shape[0], -1, dtype=np.int64)

    for start in range(0, transformed_database.shape[0], int(block_rows)):
        stop = min(start + int(block_rows), transformed_database.shape[0])
        block = transformed_database[start:stop]
        block_norm = np.einsum("ij,ij->i", block, block)
        distance_sq = (
            query_norm[:, None]
            + block_norm[None, :]
            - 2.0 * transformed_query @ block.T
        )
        np.maximum(distance_sq, 0.0, out=distance_sq)
        local_index = np.argmin(distance_sq, axis=1)
        local_distance_sq = distance_sq[np.arange(distance_sq.shape[0]), local_index]
        replace = local_distance_sq < best_distance_sq
        best_distance_sq[replace] = local_distance_sq[replace]
        best_index[replace] = start + local_index[replace]

    return (
        database.states[best_index],
        best_index,
        np.sqrt(best_distance_sq),
    )


def kd_query(
    query_features: np.ndarray,
    database: MetricKDTree,
    *,
    block_rows: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    del block_rows
    return database.query(query_features, workers=1, query_eps=0.0)


def timed_repeats(
    method: Callable[..., tuple[np.ndarray, np.ndarray, np.ndarray]],
    query: np.ndarray,
    database: MetricKDTree,
    *,
    block_rows: int,
    warmups: int,
    repeats: int,
) -> tuple[list[float], tuple[np.ndarray, np.ndarray, np.ndarray]]:
    output: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    for _ in range(int(warmups)):
        output = method(query, database, block_rows=int(block_rows))
    timings: list[float] = []
    for _ in range(int(repeats)):
        tic = time.perf_counter_ns()
        output = method(query, database, block_rows=int(block_rows))
        timings.append((time.perf_counter_ns() - tic) * 1.0e-9)
    if output is None:
        raise RuntimeError("Benchmark produced no output.")
    return timings, output


def summarize(raw: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    keys = ["points_per_axis", "database_size", "state_dimension", "n_query", "method"]
    for key, frame in raw.groupby(keys, sort=True, dropna=False):
        timings = frame["query_time_s"].to_numpy(dtype=np.float64)
        q1, median, q3 = np.quantile(timings, [0.25, 0.5, 0.75])
        row = dict(zip(keys, key, strict=True))
        row.update(
            {
                "median_query_time_s": float(median),
                "q1_query_time_s": float(q1),
                "q3_query_time_s": float(q3),
                "iqr_query_time_s": float(q3 - q1),
                "median_time_per_query_us": float(1.0e6 * median / int(row["n_query"])),
                "repeat_count": int(timings.size),
            }
        )
        rows.append(row)
    summary = pd.DataFrame(rows)
    fair = summary[summary["n_query"] == int(summary["n_query"].min())]
    pivot = fair.pivot(index="database_size", columns="method", values="median_query_time_s")
    if {"cKDTree", "Exhaustive NumPy"}.issubset(pivot.columns):
        speedup = (pivot["Exhaustive NumPy"] / pivot["cKDTree"]).rename("speedup")
        summary = summary.merge(speedup, on="database_size", how="left")
        summary.loc[summary["n_query"] != int(fair["n_query"].iloc[0]), "speedup"] = np.nan
    else:
        summary["speedup"] = np.nan
    return summary.sort_values(["n_query", "database_size", "method"], kind="stable")


def run_scaling(args: argparse.Namespace) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    checks: list[dict[str, Any]] = []
    for points in args.points_per_axis:
        print(f"[build] bulk grid {int(points)}^4", flush=True)
        build_tic = time.perf_counter()
        database = build_project_database(int(points), int(args.leafsize))
        build_s = time.perf_counter() - build_tic
        query = make_queries(database, int(args.n_query), int(args.seed))

        method_outputs: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for method_name, method in (
            ("cKDTree", kd_query),
            ("Exhaustive NumPy", blocked_exhaustive_query),
        ):
            print(
                f"[query] method={method_name}, N_D={database.states.shape[0]:,}, "
                f"N_q={query.shape[0]}",
                flush=True,
            )
            timings, output = timed_repeats(
                method,
                query,
                database,
                block_rows=int(args.block_rows),
                warmups=int(args.warmups),
                repeats=int(args.repeats),
            )
            method_outputs[method_name] = output
            for repeat, elapsed in enumerate(timings, start=1):
                rows.append(
                    {
                        "points_per_axis": int(points),
                        "nominal_grid_size": int(points) ** 4,
                        "database_size": int(database.states.shape[0]),
                        "state_dimension": int(database.states.shape[1]),
                        "n_query": int(query.shape[0]),
                        "method": method_name,
                        "repeat": int(repeat),
                        "query_time_s": float(elapsed),
                        "database_build_time_s_excluded": float(build_s),
                    }
                )

        kd_state, kd_index, kd_distance = method_outputs["cKDTree"]
        brute_state, brute_index, brute_distance = method_outputs["Exhaustive NumPy"]
        check = {
            "points_per_axis": int(points),
            "database_size": int(database.states.shape[0]),
            "same_indices": bool(np.array_equal(kd_index, brute_index)),
            "max_state_abs_difference": float(np.max(np.abs(kd_state - brute_state))),
            "max_distance_abs_difference": float(
                np.max(np.abs(kd_distance - brute_distance))
            ),
        }
        checks.append(check)
        if not check["same_indices"] or check["max_state_abs_difference"] > 1.0e-12:
            raise AssertionError(f"Strict nearest-neighbour validation failed: {check}")
        del database, query, method_outputs
        gc.collect()
    return pd.DataFrame(rows), checks


def run_production_queries(args: argparse.Namespace) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for points in args.points_per_axis:
        database = build_project_database(int(points), int(args.leafsize))
        query = make_queries(
            database,
            int(args.production_n_query),
            int(args.seed) + 10_000,
        )
        timings, _ = timed_repeats(
            kd_query,
            query,
            database,
            block_rows=int(args.block_rows),
            warmups=int(args.production_warmups),
            repeats=int(args.production_repeats),
        )
        for repeat, elapsed in enumerate(timings, start=1):
            rows.append(
                {
                    "points_per_axis": int(points),
                    "nominal_grid_size": int(points) ** 4,
                    "database_size": int(database.states.shape[0]),
                    "state_dimension": int(database.states.shape[1]),
                    "n_query": int(query.shape[0]),
                    "method": "cKDTree large batch",
                    "repeat": int(repeat),
                    "query_time_s": float(elapsed),
                    "database_build_time_s_excluded": np.nan,
                }
            )
        del database, query
        gc.collect()
    return pd.DataFrame(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Strict same-Python cKDTree versus exhaustive nearest-neighbour "
            "benchmark for the project's actual 8D bulk material database."
        )
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--points-per-axis", type=int, nargs="+", default=[11, 16, 21, 26, 31, 36, 41]
    )
    parser.add_argument("--n-query", type=int, default=64)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--production-n-query", type=int, default=2048)
    parser.add_argument("--production-warmups", type=int, default=1)
    parser.add_argument("--production-repeats", type=int, default=5)
    parser.add_argument("--block-rows", type=int, default=16384)
    parser.add_argument("--leafsize", type=int, default=32)
    parser.add_argument("--seed", type=int, default=20260720)
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.smoke:
        args.points_per_axis = [7, 9]
        args.n_query = 8
        args.repeats = 2
        args.production_n_query = 64
        args.production_repeats = 2
        args.production_warmups = 1
        args.out_dir = args.out_dir / "smoke"
    args.out_dir.mkdir(parents=True, exist_ok=True)

    with threadpool_limits(limits=1):
        fair_raw, checks = run_scaling(args)
        production_raw = run_production_queries(args)
    raw = pd.concat([fair_raw, production_raw], ignore_index=True)
    summary = summarize(raw)

    raw.to_csv(args.out_dir / "kdtree_query_raw_repeats.csv", index=False)
    summary.to_csv(args.out_dir / "kdtree_query_summary.csv", index=False)
    pd.DataFrame(checks).to_csv(args.out_dir / "kdtree_query_correctness.csv", index=False)
    metadata = {
        "design": "same Python process, exact k=1, workers=1, build excluded",
        "python": sys.version,
        "platform": platform.platform(),
        "processor": platform.processor() or os.environ.get("PROCESSOR_IDENTIFIER", "unknown"),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "seed": int(args.seed),
        "fair_n_query": int(args.n_query),
        "fair_warmups": int(args.warmups),
        "fair_repeats": int(args.repeats),
        "production_n_query": int(args.production_n_query),
        "production_warmups": int(args.production_warmups),
        "production_repeats": int(args.production_repeats),
        "block_rows": int(args.block_rows),
        "leafsize": int(args.leafsize),
        "threadpool_limits": 1,
        "threadpool_info": threadpool_info(),
        "timing_scope": "query transform, search, index lookup; database build excluded",
        "database": "project neo_hookean_abaqus bulk states [F11,F12,F21,F22,P11,P12,P21,P22]",
        "query_distribution": (
            "identical across N_D; analytic neo_hookean_abaqus states with "
            "F11,F22~U(0.75,1.25), F12,F21~U(-0.25,0.25)"
        ),
    }
    (args.out_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(summary.to_string(index=False), flush=True)
    print(pd.DataFrame(checks).to_string(index=False), flush=True)
    print(args.out_dir / "kdtree_query_summary.csv", flush=True)


if __name__ == "__main__":
    main()
