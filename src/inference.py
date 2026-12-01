"""Vérification et alignement des entrées avec les schémas des modèles."""

import pandas as pd


def coerce_numeric_columns(
    features: pd.DataFrame,
    columns: list[str] | tuple[str, ...],
) -> pd.DataFrame:
    """Convertir des champs numériques et rejeter explicitement les valeurs invalides."""
    missing_columns = set(columns).difference(features.columns)
    if missing_columns:
        raise ValueError(f"Colonnes numériques absentes : {sorted(missing_columns)}")
    converted = features.copy()
    invalid_values = {}
    for column in columns:
        numeric = pd.to_numeric(converted[column], errors="coerce")
        invalid = converted[column].notna() & numeric.isna()
        if invalid.any():
            invalid_values[column] = int(invalid.sum())
        converted[column] = numeric
    if invalid_values:
        details = ", ".join(
            f"{column}: {count}" for column, count in sorted(invalid_values.items())
        )
        raise ValueError(f"Valeurs non numériques dans les colonnes : {details}")
    return converted


def align_to_model_schema(
    features: pd.DataFrame,
    model,
    *,
    allow_missing: bool = False,
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Aligner les colonnes d'une requête sur l'ordre appris par le pipeline."""
    if not isinstance(features, pd.DataFrame) or features.empty:
        raise ValueError("features doit être un DataFrame non vide.")
    if features.columns.has_duplicates:
        duplicates = features.columns[features.columns.duplicated()].unique().tolist()
        raise ValueError(f"Colonnes d'entrée dupliquées : {duplicates}")
    expected = getattr(model, "feature_names_in_", None)
    if expected is None:
        raise ValueError("Le modèle doit exposer feature_names_in_.")
    expected_columns = list(expected)
    missing_columns = [column for column in expected_columns if column not in features.columns]
    extra_columns = [column for column in features.columns if column not in expected_columns]
    if missing_columns and not allow_missing:
        raise ValueError(f"Colonnes requises absentes : {missing_columns}")
    aligned = features.reindex(columns=expected_columns)
    return aligned, missing_columns, extra_columns
