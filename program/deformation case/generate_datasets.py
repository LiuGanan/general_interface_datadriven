from __future__ import annotations

import argparse
import json
from pathlib import Path

from run_case import CASES_MANIFEST, PACKAGE_ROOT, _resolve_config, inspect_case


def _paper_configs() -> list[Path]:
    manifest = json.loads(CASES_MANIFEST.read_text(encoding="utf-8"))
    return [_resolve_config(case["config"]) for case in manifest["cases"]]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate the bulk, membrane, and cohesive material databases in memory "
            "with KDdd.projectors.ProjectorManager. No NPZ/NPY/TXT database is required."
        )
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--config",
        default="configs/smoke.json",
        help="one portable run config (default: configs/smoke.json)",
    )
    selection.add_argument(
        "--all",
        action="store_true",
        help="process all six paper configs",
    )
    parser.add_argument(
        "--audit-only",
        action="store_true",
        help="calculate expected record counts without allocating the databases",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = _paper_configs() if args.all else [_resolve_config(args.config)]
    reports = []
    for path in paths:
        _, audit = inspect_case(path, build_databases=not args.audit_only)
        audit["config"] = str(path.relative_to(PACKAGE_ROOT)).replace("\\", "/")
        audit["storage"] = "generated in memory; no material-database file is shipped"
        reports.append(audit)
    print(json.dumps({"database_reports": reports}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
