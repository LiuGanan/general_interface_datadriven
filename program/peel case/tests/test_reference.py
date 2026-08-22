from __future__ import annotations

import unittest

from postprocess.plot_u7 import verify_reference


class FrozenReferenceTests(unittest.TestCase):
    def test_reference_tables_reproduce_recorded_u7_metrics(self) -> None:
        metrics = verify_reference()
        self.assertAlmostEqual(metrics["Final_load_displacement_mm"], 7.0)
        self.assertAlmostEqual(metrics["KDDD_rebalance_total_steps"], 70.0)
        self.assertLess(metrics["Force_NRMSE_percent"], 5.0)


if __name__ == "__main__":
    unittest.main()
