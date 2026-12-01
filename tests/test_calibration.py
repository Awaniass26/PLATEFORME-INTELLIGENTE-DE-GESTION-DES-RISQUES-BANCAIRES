import unittest

import numpy as np

from src.evaluation.calibration import (
    apply_sigmoid_calibrator,
    binary_group_metrics,
    calibration_summary,
    fit_sigmoid_calibrator,
)


class CalibrationTests(unittest.TestCase):
    def test_sigmoid_calibration_returns_probabilities_in_unit_interval(self):
        labels = np.array([0, 0, 1, 0, 1, 1, 0, 1])
        scores = np.array([0.1, 0.2, 0.4, 0.3, 0.6, 0.7, 0.2, 0.9])

        calibrator = fit_sigmoid_calibrator(labels, scores)
        calibrated = apply_sigmoid_calibrator(calibrator, scores)
        metrics, bins = calibration_summary(labels, calibrated, number_of_bins=4)

        self.assertEqual(len(calibrated), len(labels))
        self.assertTrue(((calibrated >= 0) & (calibrated <= 1)).all())
        self.assertGreaterEqual(metrics["brier_score"], 0)
        self.assertLessEqual(metrics["brier_score"], 1)
        self.assertFalse(bins.empty)

    def test_group_metrics_report_prevalence_and_error_rates(self):
        metrics = binary_group_metrics(
            [0, 1, 0, 1],
            [0.1, 0.8, 0.7, 0.4],
            ["A", "A", "B", "B"],
            threshold=0.5,
        )

        self.assertAlmostEqual(metrics.loc["A", "recall"], 1.0)
        self.assertAlmostEqual(metrics.loc["B", "false_positive_rate"], 1.0)
        self.assertEqual(metrics["count"].sum(), 4)

    def test_invalid_calibration_scores_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "dans \\[0, 1\\]"):
            calibration_summary([0, 1], [0.1, np.nan])


if __name__ == "__main__":
    unittest.main()
