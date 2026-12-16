"""Small deterministic tests for the causal budget predictor."""
import math
import unittest

from p22_execution_budget import Predictor, calibrate, nominal_seconds, q75


class BudgetTests(unittest.TestCase):
    def setUp(self):
        self.cal = {"wall_scale": 1.2, "reserve_q75_sim_s": 3.0,
                    "initial_mse_wall_s2": 4.0, "alpha": .25, "lambda": 1.0}

    def test_nominal_and_quantile(self):
        self.assertAlmostEqual(nominal_seconds([0] * 8, [0] * 8), 3.0)
        self.assertEqual(q75([4, 1, 3, 2]), 3)
        with self.assertRaises(ValueError):
            nominal_seconds([0], [1])

    def test_causal_margin(self):
        predictor = Predictor(self.cal, "risk_aware")
        self.assertAlmostEqual(predictor.predict(3)["forecast_s"], 9.2)
        predictor.update(3, 5, 7.0)
        self.assertEqual(predictor.previous, 2)
        self.assertAlmostEqual(predictor.mse, .75 * 4 + .25 * (7 - 7.2) ** 2)
        self.assertAlmostEqual(predictor.predict(3)["forecast_s"], 6 + math.sqrt(predictor.mse))

    def test_fixed_is_unchanged(self):
        predictor = Predictor(self.cal, "fixed_q75")
        predictor.update(3, 7, 8)
        self.assertAlmostEqual(predictor.predict(3)["forecast_s"], 7.2)

    def test_calibration_resets_between_routes(self):
        rows = [{"run_id": "a", "wall": 6., "sim": 5., "nominal": 3., "extra": 2.},
                {"run_id": "b", "wall": 6., "sim": 5., "nominal": 3., "extra": 2.}]
        self.assertEqual(calibrate(rows)["reserve_q75_sim_s"], 2)


if __name__ == "__main__":
    unittest.main()
