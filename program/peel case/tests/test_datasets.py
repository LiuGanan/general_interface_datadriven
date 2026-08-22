from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from generate_datasets import (
    FULL_BULK,
    FULL_COHESIVE,
    _cohesive_grids,
    bilinear_damage,
    build_deformation_states,
    generate_profile,
    merge_deformation_states,
)


class DatasetGenerationTests(unittest.TestCase):
    def test_full_profile_has_paper_database_dimensions(self) -> None:
        base = build_deformation_states(
            np.asarray(FULL_BULK["stretches"], dtype=float),
            np.asarray(FULL_BULK["shears"], dtype=float),
            np.linspace(
                FULL_BULK["angle_min"],
                FULL_BULK["angle_max"],
                FULL_BULK["angle_count"],
            ),
        )
        refined = build_deformation_states(
            np.asarray(FULL_BULK["refine_stretches"], dtype=float),
            np.asarray(FULL_BULK["refine_shears"], dtype=float),
            np.linspace(
                FULL_BULK["refine_angle_min"],
                FULL_BULK["refine_angle_max"],
                FULL_BULK["refine_angle_count"],
            ),
        )
        self.assertEqual(merge_deformation_states(base, refined).shape, (484471, 4))
        delta_t, delta_n = _cohesive_grids(FULL_COHESIVE)
        self.assertEqual((delta_t.size, delta_n.size), (151, 538))
        self.assertEqual(delta_t.size * delta_n.size * 61 * 2, 9911036)

    def test_bilinear_damage_has_correct_onset_failure_and_irreversibility(self) -> None:
        opening = np.asarray([0.0, 0.025, 0.08, 0.16], dtype=np.float64)
        damage = bilinear_damage(np.zeros_like(opening), opening, 0.0)
        self.assertAlmostEqual(float(damage[0]), 0.0)
        self.assertAlmostEqual(float(damage[1]), 0.0)
        self.assertGreater(float(damage[2]), 0.0)
        self.assertAlmostEqual(float(damage[-1]), 1.0)
        unloaded = bilinear_damage(np.zeros(1), np.zeros(1), float(damage[2]))
        self.assertAlmostEqual(float(unloaded[0]), float(damage[2]))

    def test_smoke_profile_is_small_and_deterministic(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = generate_profile("smoke", root, force=True)
            second = generate_profile("smoke", root, force=True)
            first_hashes = [record["sha256"] for record in first["files"]]
            second_hashes = [record["sha256"] for record in second["files"]]
            self.assertEqual(first_hashes, second_hashes)
            self.assertGreaterEqual(first["bulk"]["state_count"], 64)
            self.assertGreater(first["cohesive"]["grid_dt"], 16)
            self.assertGreater(first["cohesive"]["grid_dn"], 16)
            self.assertLess(first["cohesive"]["rows"], 100000)


if __name__ == "__main__":
    unittest.main()
