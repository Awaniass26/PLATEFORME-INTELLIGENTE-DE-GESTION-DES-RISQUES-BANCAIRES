"""Calibration de probabilités et diagnostics descriptifs par groupes."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss


def _validate_binary_scores(y_true, probabilities) -> tuple[np.ndarray, np.ndarray]:
    truth = np.asarray(y_true)
    scores = np.asarray(probabilities, dtype=float)
    if truth.ndim != 1 or scores.ndim != 1 or len(truth) != len(scores):
        raise ValueError("y_true et probabilities doivent être des vecteurs de même longueur.")
    if not len(truth) or not np.isin(truth, [0, 1]).all():
        raise ValueError("y_true doit être non vide et contenir uniquement 0 et 1.")
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("Les probabilités doivent être finies et dans [0, 1].")
    if len(np.unique(truth)) != 2:
        raise ValueError("y_true doit contenir les deux classes.")
    return truth.astype(int), scores


def fit_sigmoid_calibrator(y_validation, probabilities) -> LogisticRegression:
    """Ajuster Platt scaling sur des probabilités d'un jeu de validation."""
    truth, scores = _validate_binary_scores(y_validation, probabilities)
    logits = np.log(np.clip(scores, 1e-6, 1 - 1e-6) / np.clip(1 - scores, 1e-6, 1))
    return LogisticRegression(C=1e6, max_iter=1_000).fit(logits.reshape(-1, 1), truth)


def apply_sigmoid_calibrator(calibrator, probabilities) -> np.ndarray:
    """Appliquer le calibrateur logistique aux probabilités prédites."""
    scores = np.asarray(probabilities, dtype=float)
    if scores.ndim != 1 or not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("Les probabilités doivent être un vecteur fini dans [0, 1].")
    logits = np.log(np.clip(scores, 1e-6, 1 - 1e-6) / np.clip(1 - scores, 1e-6, 1))
    return calibrator.predict_proba(logits.reshape(-1, 1))[:, 1]


def calibration_summary(
    y_true,
    probabilities,
    *,
    number_of_bins: int = 10,
) -> tuple[dict[str, float], pd.DataFrame]:
    """Calculer Brier, ECE et les moyennes observées par décile de score."""
    truth, scores = _validate_binary_scores(y_true, probabilities)
    if number_of_bins < 2:
        raise ValueError("number_of_bins doit être au moins égal à 2.")
    calibration_frame = pd.DataFrame({"observed": truth, "predicted": scores})
    calibration_frame["bin"] = pd.qcut(
        calibration_frame["predicted"],
        q=min(number_of_bins, calibration_frame["predicted"].nunique()),
        duplicates="drop",
    )
    bins = calibration_frame.groupby("bin", observed=True).agg(
        count=("observed", "size"),
        mean_predicted=("predicted", "mean"),
        observed_rate=("observed", "mean"),
    )
    weights = bins["count"] / len(truth)
    ece = float((weights * (bins["mean_predicted"] - bins["observed_rate"]).abs()).sum())
    return {
        "brier_score": float(brier_score_loss(truth, scores)),
        "expected_calibration_error": ece,
    }, bins.reset_index(drop=True)


def binary_group_metrics(
    y_true,
    probabilities,
    groups,
    *,
    threshold: float = 0.5,
    minimum_group_size: int = 1,
) -> pd.DataFrame:
    """Comparer descriptivement prévalence et erreurs selon une catégorie."""
    truth, scores = _validate_binary_scores(y_true, probabilities)
    group_values = np.asarray(groups, dtype=object)
    if group_values.ndim != 1 or len(group_values) != len(truth):
        raise ValueError("groups doit avoir une valeur par observation.")
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("threshold doit être compris entre 0 et 1.")
    if minimum_group_size < 1:
        raise ValueError("minimum_group_size doit être positif.")

    frame = pd.DataFrame(
        {
            "actual": truth,
            "predicted": scores >= threshold,
            "group": pd.Series(group_values).fillna("__MISSING__"),
        }
    )
    rows = []
    for group, part in frame.groupby("group", sort=True, observed=True):
        if len(part) < minimum_group_size:
            continue
        actual = part["actual"].to_numpy(dtype=bool)
        predicted = part["predicted"].to_numpy(dtype=bool)
        positives = int(actual.sum())
        negatives = len(part) - positives
        true_positive = int((actual & predicted).sum())
        false_positive = int((~actual & predicted).sum())
        rows.append(
            {
                "group": group,
                "count": len(part),
                "prevalence": float(actual.mean()),
                "selection_rate": float(predicted.mean()),
                "recall": true_positive / positives if positives else np.nan,
                "false_positive_rate": (
                    false_positive / negatives if negatives else np.nan
                ),
                "mean_predicted_probability": float(scores[part.index].mean()),
            }
        )
    return pd.DataFrame(rows).set_index("group")
