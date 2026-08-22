from __future__ import annotations

import json
import unittest

from KDdd.config import RunConfig
from run_case import CONFIG_PATHS, load_profile


class PublicConfigTests(unittest.TestCase):
    def test_full_config_is_exact_adopted_u7_closure(self) -> None:
        cfg = load_profile("full")
        self.assertTrue(cfg.strict_model_free)
        self.assertEqual(cfg.nTs, 70)
        self.assertAlmostEqual(cfg.BD, 7.0)
        self.assertEqual(cfg.bulk_kdtree_graph_projection, "local_regression")
        self.assertEqual(cfg.coh_kdtree_graph_projection, "local_regression")
        self.assertEqual(cfg.coh_history_slice_mode, "linear")
        self.assertFalse(cfg.coh_front_release_enabled)
        self.assertFalse(cfg.analytic_fixed_damage_rebalance)
        self.assertFalse(cfg.membrane_enabled)

    def test_configs_store_only_package_relative_paths(self) -> None:
        for path in CONFIG_PATHS.values():
            payload = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(payload["source_root"], "..")
            for name in (
                "filename",
                "bulk_data_path_strong",
                "bulk_data_path_weak",
                "coh_history_data_path",
            ):
                self.assertFalse(payload[name].startswith(("/", "\\")))
                self.assertNotIn(":", payload[name])

    def test_strict_gate_rejects_manual_release(self) -> None:
        cfg = load_profile("smoke")
        payload = cfg.to_dict()
        payload["coh_front_release_enabled"] = True
        with self.assertRaisesRegex(ValueError, "manual cohesive front release"):
            RunConfig(**payload).resolved()


if __name__ == "__main__":
    unittest.main()

