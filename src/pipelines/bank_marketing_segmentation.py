"""Prétraitement pour la segmentation non supervisée des clients."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

from src.data.bank_marketing import (
    SEGMENTATION_CATEGORICAL_FEATURES,
    SEGMENTATION_NUMERIC_FEATURES,
)


def make_segmentation_preprocessor() -> ColumnTransformer:
    """Construire le prétraitement des variables définies pour les segments."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", RobustScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, SEGMENTATION_NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, SEGMENTATION_CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        sparse_threshold=1.0,
    )
