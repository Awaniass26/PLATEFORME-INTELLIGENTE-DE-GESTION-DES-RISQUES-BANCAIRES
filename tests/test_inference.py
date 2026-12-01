import unittest

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.inference import align_to_model_schema, coerce_numeric_columns


class InferenceSchemaTests(unittest.TestCase):
    def setUp(self):
        self.model = Pipeline([("scaler", StandardScaler())]).fit(
            pd.DataFrame({"first": [1.0, 2.0], "second": [3.0, 4.0]})
        )

    def test_alignment_preserves_trained_order_and_reports_extra_columns(self):
        features = pd.DataFrame({"extra": [9], "second": [2.0], "first": [1.0]})

        aligned, missing, extra = align_to_model_schema(features, self.model)

        self.assertEqual(aligned.columns.tolist(), ["first", "second"])
        self.assertEqual(aligned.iloc[0].tolist(), [1.0, 2.0])
        self.assertEqual(missing, [])
        self.assertEqual(extra, ["extra"])

    def test_missing_columns_require_explicit_permission(self):
        features = pd.DataFrame({"first": [1.0]})

        with self.assertRaisesRegex(ValueError, "Colonnes requises absentes"):
            align_to_model_schema(features, self.model)
        aligned, missing, _ = align_to_model_schema(
            features,
            self.model,
            allow_missing=True,
        )

        self.assertTrue(np.isnan(aligned.loc[0, "second"]))
        self.assertEqual(missing, ["second"])

    def test_duplicate_input_columns_are_rejected(self):
        features = pd.DataFrame([[1.0, 2.0]], columns=["first", "first"])

        with self.assertRaisesRegex(ValueError, "dupliquées"):
            align_to_model_schema(features, self.model)

    def test_numeric_columns_reject_non_numeric_values(self):
        features = pd.DataFrame({"first": ["bad"], "second": ["2.5"]})

        with self.assertRaisesRegex(ValueError, "Valeurs non numériques"):
            coerce_numeric_columns(features, ["first", "second"])

        converted = coerce_numeric_columns(
            pd.DataFrame({"first": ["1.5"], "second": ["2.5"]}),
            ["first", "second"],
        )
        self.assertEqual(converted.iloc[0].tolist(), [1.5, 2.5])


if __name__ == "__main__":
    unittest.main()
