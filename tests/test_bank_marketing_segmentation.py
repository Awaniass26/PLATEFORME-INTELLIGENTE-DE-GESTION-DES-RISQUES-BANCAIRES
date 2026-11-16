import unittest

import numpy as np
import pandas as pd

from src.data.bank_marketing import (
    SEGMENTATION_FEATURES,
    load_bank_marketing,
    make_customer_features,
)
from src.evaluation.bank_marketing_segmentation import (
    summarize_anomalies,
    summarize_segments,
)
from src.pipelines.bank_marketing_segmentation import make_segmentation_preprocessor


def sample_customers():
    return pd.DataFrame(
        {
            "age": [25, 45, 70, 38],
            "job": ["student", "management", "retired", "technician"],
            "marital": ["single", "married", "married", "single"],
            "education": ["tertiary", "tertiary", "primary", "secondary"],
            "default": ["no", "no", "no", "yes"],
            "balance": [100, 2_000, -50, 500],
            "housing": ["yes", "no", "no", "yes"],
            "loan": ["no", "no", "no", "yes"],
            "pdays": [-1, 10, -1, 20],
            "previous": [0, 1, 0, 3],
            "poutcome": ["unknown", "success", "unknown", "failure"],
            "duration": [20, 200, 300, 400],
            "y": ["no", "yes", "yes", "no"],
        }
    )


class BankMarketingSegmentationTests(unittest.TestCase):
    def test_customer_features_exclude_outcomes_and_current_campaign(self):
        customers = sample_customers()

        features = make_customer_features(customers)

        self.assertEqual(set(features.columns), set(SEGMENTATION_FEATURES))
        self.assertNotIn("y", features.columns)
        self.assertNotIn("duration", features.columns)
        self.assertEqual(features["previously_contacted"].tolist(), [0, 1, 0, 1])
        self.assertTrue(pd.isna(features.loc[0, "pdays"]))
        self.assertAlmostEqual(features.loc[1, "pdays"], np.log1p(10))
        self.assertAlmostEqual(features.loc[3, "previous"], np.log1p(3))
        self.assertAlmostEqual(features.loc[1, "balance"], np.log1p(2_000))

    def test_preprocessor_transforms_unknown_categories(self):
        features = make_customer_features(sample_customers())
        preprocessor = make_segmentation_preprocessor()
        training_matrix = preprocessor.fit_transform(features)
        unseen = features.iloc[[0]].copy()
        unseen.loc[:, "job"] = "new_category"
        transformed = preprocessor.transform(unseen)

        self.assertEqual(training_matrix.shape[0], len(features))
        self.assertEqual(transformed.shape[0], 1)

    def test_load_bank_marketing_rejects_missing_file(self):
        with self.assertRaises(FileNotFoundError):
            load_bank_marketing("missing-bank-marketing.csv")

    def test_segment_and_anomaly_summaries_report_response_posthoc(self):
        customers = sample_customers()
        segment_summary = summarize_segments(customers, [0, 0, 1, 1])
        anomaly_summary = summarize_anomalies(customers, [False, True, False, True])

        self.assertEqual(segment_summary["customers"].sum(), len(customers))
        self.assertAlmostEqual(segment_summary.loc[0, "subscription_rate"], 0.5)
        self.assertEqual(anomaly_summary["customers"].sum(), len(customers))
        self.assertAlmostEqual(anomaly_summary.loc["anomaly", "subscription_rate"], 0.5)

    def test_segment_summary_rejects_misaligned_labels(self):
        with self.assertRaisesRegex(ValueError, "une étiquette par client"):
            summarize_segments(sample_customers(), [0, 1])


if __name__ == "__main__":
    unittest.main()
