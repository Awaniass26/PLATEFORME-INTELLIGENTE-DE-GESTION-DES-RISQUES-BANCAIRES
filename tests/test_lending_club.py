import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.lending_club import (
    ORIGINATION_FEATURES,
    compute_realized_principal_loss,
    load_completed_loan_sample,
    split_by_issue_date,
)
from src.evaluation.lending_club import bound_loss_predictions, regression_metrics
from src.pipelines.lending_club import make_preprocessor


class LendingClubRegressionDataTests(unittest.TestCase):
    def test_loss_target_is_bounded_and_preserves_missing_values(self):
        frame = pd.DataFrame(
            {
                "funded_amnt": [100.0, 100.0, 100.0, 100.0, None],
                "total_rec_prncp": [80.0, 120.0, 10.0, None, 0.0],
                "recoveries": [5.0, 0.0, 120.0, 0.0, 0.0],
            }
        )

        loss = compute_realized_principal_loss(frame)

        self.assertEqual(loss.iloc[:3].tolist(), [15.0, 0.0, 0.0])
        self.assertTrue(pd.isna(loss.iloc[3]))
        self.assertTrue(pd.isna(loss.iloc[4]))

    def test_temporal_split_keeps_vintages_disjoint(self):
        frame = pd.DataFrame(
            {
                "issue_d": pd.to_datetime(
                    ["2014-12-01", "2015-01-01", "2015-12-01", "2016-01-01"]
                ),
                "value": [1, 2, 3, 4],
            }
        )

        train, validation, test = split_by_issue_date(frame)

        self.assertEqual(train["value"].tolist(), [1])
        self.assertEqual(validation["value"].tolist(), [2, 3])
        self.assertEqual(test["value"].tolist(), [4])

    def test_temporal_split_reports_invalid_dates(self):
        frame = pd.DataFrame({"issue_d": ["not-a-date"]})

        with self.assertRaisesRegex(ValueError, "dates invalides"):
            split_by_issue_date(frame)

    def test_loss_predictions_respect_financial_bounds(self):
        bounded = bound_loss_predictions(
            np.array([-10.0, 40.0, 150.0]),
            np.array([100.0, 25.0, 100.0]),
        )

        self.assertEqual(bounded.tolist(), [0.0, 25.0, 100.0])

    def test_regression_metrics_are_reported_in_dollars(self):
        metrics = regression_metrics([0.0, 10.0, 20.0], [1.0, 8.0, 24.0])

        self.assertAlmostEqual(metrics["MAE_dollars"], 7.0 / 3)
        self.assertAlmostEqual(metrics["RMSE_dollars"], np.sqrt(7.0))
        self.assertAlmostEqual(metrics["R2"], 0.895)

    def test_preprocessor_ignores_categories_absent_from_training(self):
        training = pd.DataFrame(
            {
                "funded_amnt": [100.0, None, 300.0],
                "grade": ["A", "B", "A"],
            }
        )
        validation = pd.DataFrame({"funded_amnt": [200.0], "grade": ["Z"]})
        preprocessor = make_preprocessor(training)

        train_matrix = preprocessor.fit_transform(training)
        validation_matrix = preprocessor.transform(validation)
        learned_grades = preprocessor.named_transformers_["categorical"].named_steps[
            "encoder"
        ].categories_[0]

        self.assertEqual(train_matrix.shape[0], 3)
        self.assertEqual(validation_matrix.shape[0], 1)
        self.assertNotIn("Z", learned_grades)

    def test_streaming_sample_excludes_open_loans_and_future_outcomes(self):
        rows = []
        statuses = [
            ("Fully Paid", "Jan-2014", 100, 100, 0),
            ("Charged Off", "Feb-2015", 100, 60, 10),
            ("Current", "Mar-2016", 100, 0, 0),
        ]
        for index, (status, issue, funded, repaid, recovery) in enumerate(statuses):
            row = {
                column: "sample"
                for column in ORIGINATION_FEATURES
                if column not in {"loan_amnt", "funded_amnt", "int_rate", "revol_util"}
            }
            row.update(
                {
                    "loan_amnt": funded,
                    "funded_amnt": funded,
                    "int_rate": "10.5%",
                    "revol_util": "50%",
                    "issue_d": issue,
                    "loan_status": status,
                    "total_rec_prncp": repaid,
                    "recoveries": recovery,
                }
            )
            rows.append(row)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "accepted.csv"
            pd.DataFrame(rows).to_csv(path, index=False)
            sample, audit = load_completed_loan_sample(
                path,
                sample_size=10,
                chunksize=2,
                random_state=7,
            )

        self.assertEqual(len(sample), 2)
        self.assertEqual(sample["loan_status"].tolist(), ["Fully Paid", "Charged Off"])
        self.assertEqual(sample["realized_principal_loss"].tolist(), [0.0, 30.0])
        self.assertEqual(sample["int_rate"].tolist(), [10.5, 10.5])
        self.assertEqual(sample["revol_util"].tolist(), [50.0, 50.0])
        self.assertEqual(audit["rows_scanned"], 3)
        self.assertEqual(audit["eligible_rows"], 2)
        self.assertEqual(audit["completed_status_counts"]["Fully Paid"], 1)


if __name__ == "__main__":
    unittest.main()
