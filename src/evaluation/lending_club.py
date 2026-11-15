"""Métriques et contraintes de sortie pour la perte de principal Lending Club."""

import numpy as np
from sklearn.metrics import mean_absolute_error, r2_score


def bound_loss_predictions(predictions, funded_amounts) -> np.ndarray:
    """Borner les pertes prédites entre zéro et le principal financé."""
    predicted = np.asarray(predictions, dtype=float)
    funded = np.asarray(funded_amounts, dtype=float)
    if predicted.ndim != 1 or funded.ndim != 1 or len(predicted) != len(funded):
        raise ValueError("predictions et funded_amounts doivent être des vecteurs de même longueur.")
    if not np.isfinite(predicted).all():
        raise ValueError("Les prédictions doivent être finies.")
    if not np.isfinite(funded).all() or (funded < 0).any():
        raise ValueError("Les montants financés doivent être finis et non négatifs.")
    return np.minimum(np.maximum(predicted, 0), funded)


def regression_metrics(actual, predicted) -> dict[str, float]:
    """Calculer MAE, RMSE et R² en dollars."""
    truth = np.asarray(actual, dtype=float)
    estimate = np.asarray(predicted, dtype=float)
    if truth.ndim != 1 or estimate.ndim != 1 or len(truth) != len(estimate):
        raise ValueError("actual et predicted doivent être des vecteurs de même longueur.")
    if not len(truth):
        raise ValueError("Il faut au moins une observation pour calculer les métriques.")
    if not np.isfinite(truth).all() or not np.isfinite(estimate).all():
        raise ValueError("Les valeurs réelles et prédites doivent être finies.")
    if len(truth) < 2:
        raise ValueError("Il faut au moins deux observations pour calculer R².")

    residuals = truth - estimate
    return {
        "MAE_dollars": float(mean_absolute_error(truth, estimate)),
        "RMSE_dollars": float(np.sqrt(np.mean(np.square(residuals)))),
        "R2": float(r2_score(truth, estimate)),
    }
