from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import audit_package
from KDdd import load_run_config
from KDdd.projectors import ProjectorManager


class PublicPackageTests(unittest.TestCase):
    def test_static_audit(self) -> None:
        self.assertEqual(audit_package.audit(), [])

    def test_ten_portable_generated_source_configs(self) -> None:
        paths = sorted((ROOT / "configs").glob("*.json"))
        self.assertEqual(len(paths), 10)
        for path in paths:
            payload = json.loads(path.read_text(encoding="utf-8"))
            self.assertFalse(Path(payload["source_root"]).is_absolute())
            self.assertIsNone(payload["coh_history_data_path"])
            self.assertEqual(payload["coh_history_database_source"], "generated")

    def test_frozen_membrane_database_has_6561_rows(self) -> None:
        path = ROOT / "configs" / "alpha_05_general.json"
        cfg = load_run_config(path, overrides={
            "source_root": str(ROOT), "case": "nodamage_memb",
            "bulk_projection_mode": "analytic", "coh_projection_mode": "analytic",
            "write_outputs": False,
        }, default_source_root=ROOT)
        manager = ProjectorManager(cfg)
        self.assertIsNotNone(manager.memb_db)
        self.assertEqual(manager.memb_db.states.shape, (6561, 4))

    def test_solver_and_generators_smoke_in_temporary_directory(self) -> None:
        with tempfile.TemporaryDirectory(prefix="damage-interface-smoke-") as tmp:
            case_dir = Path(tmp) / "case"
            subprocess.run([
                sys.executable, str(ROOT / "run_damage_case.py"), "flat_general",
                "--smoke", "--output-dir", str(case_dir),
            ], check=True, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            self.assertTrue((case_dir / "summary.json").is_file())

            data_dir = Path(tmp) / "datasets"
            subprocess.run([
                sys.executable, str(ROOT / "generate_datasets.py"),
                "--config", "alpha_05_general", "--component", "all", "--smoke",
                "--output-dir", str(data_dir),
            ], check=True, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            manifest = json.loads((data_dir / "dataset_generation_manifest.json").read_text(encoding="utf-8"))
            generated = {item["component"]: item for item in manifest["generated"]}
            self.assertEqual(generated["membrane"]["rows"], 9)


if __name__ == "__main__":
    unittest.main()
