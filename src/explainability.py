"""Explications SHAP pour les pipelines XGBoost tabulaires du projet."""

import numpy as np
import pandas as pd
from scipy import sparse


def _dense_array(values) -> np.ndarray:
    """Convertir une matrice creuse limitée à l'échantillon d'explication."""
    if sparse.issparse(values):
        return values.toarray()
    return np.asarray(values)


def explain_xgboost_pipeline(
    pipeline,
    features: pd.DataFrame,
    *,
    background_size: int = 50,
    explanation_size: int = 100,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Retourner importances SHAP globales et contributions locales.

    Les valeurs expliquent la sortie brute (marge/log-odds pour classification,
    sortie numérique pour régression) du modèle arborescent après le
    prétraitement sauvegardé. Le background et les lignes expliquées proviennent
    du même échantillon de référence ; aucun réajustement n'est effectué.
    """
    if not isinstance(features, pd.DataFrame) or features.empty:
        raise ValueError("features doit être un DataFrame non vide.")
    if not features.columns.equals(pd.Index(pipeline.feature_names_in_)):
        raise ValueError("Les colonnes de features doivent suivre le schéma du pipeline.")
    if background_size < 1 or explanation_size < 1:
        raise ValueError("Les tailles background_size et explanation_size doivent être positives.")

    import shap

    rng = np.random.default_rng(random_state)
    sample_size = min(len(features), background_size + explanation_size)
    positions = rng.choice(len(features), size=sample_size, replace=False)
    sample = features.iloc[positions]
    split_at = min(background_size, max(1, len(sample) - 1))
    background_raw = sample.iloc[:split_at]
    explained_raw = sample.iloc[split_at : split_at + explanation_size]
    if explained_raw.empty:
        explained_raw = sample.iloc[:1]

    preprocessor = pipeline.named_steps.get("preprocessor")
    if preprocessor is None:
        preprocessor = pipeline.named_steps.get("imputer")
    if preprocessor is None:
        raise ValueError("Le pipeline doit contenir un préprocesseur ou un imputer ajusté.")
    estimator_name = "classifier" if "classifier" in pipeline.named_steps else "regressor"
    estimator = pipeline.named_steps[estimator_name]
    background = _dense_array(preprocessor.transform(background_raw))
    explained = _dense_array(preprocessor.transform(explained_raw))
    transformed_names = preprocessor.get_feature_names_out()
    if len(transformed_names) != background.shape[1]:
        raise RuntimeError("Le préprocesseur a retourné un schéma de sortie inattendu.")

    explainer = shap.TreeExplainer(
        estimator,
        data=background,
        feature_perturbation="interventional",
        model_output="raw",
    )
    values = np.asarray(explainer.shap_values(explained, check_additivity=False))
    if values.ndim == 3 and values.shape[-1] == 1:
        values = values[..., 0]
    if values.ndim != 2 or values.shape != explained.shape:
        raise RuntimeError(
            f"Forme SHAP inattendue : {values.shape}; données expliquées : {explained.shape}."
        )

    local_values = pd.DataFrame(values, columns=transformed_names, index=explained_raw.index)
    global_values = (
        local_values.abs()
        .mean()
        .sort_values(ascending=False)
        .rename("mean_absolute_shap")
        .to_frame()
    )
    return global_values, local_values


def top_local_contributions(
    local_values: pd.DataFrame,
    *,
    row_position: int = 0,
    top_n: int = 15,
) -> pd.DataFrame:
    """Lister les contributions locales SHAP les plus fortes et leur direction."""
    if local_values.empty:
        raise ValueError("local_values ne doit pas être vide.")
    if row_position < 0 or row_position >= len(local_values):
        raise IndexError("row_position est hors des lignes expliquées.")
    if top_n < 1:
        raise ValueError("top_n doit être strictement positif.")
    row = local_values.iloc[row_position]
    selected = row.abs().nlargest(top_n).index
    return pd.DataFrame(
        {
            "shap_value_raw_output": row.loc[selected],
            "direction": np.where(row.loc[selected] >= 0, "increase", "decrease"),
        }
    )
