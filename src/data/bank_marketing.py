"""Chargement et préparation des variables client Bank Marketing."""

from pathlib import Path

import numpy as np
import pandas as pd

BANK_MARKETING_COLUMNS = {
    "age",
    "job",
    "marital",
    "education",
    "default",
    "balance",
    "housing",
    "loan",
    "pdays",
    "previous",
    "poutcome",
    "duration",
    "y",
}

SEGMENTATION_NUMERIC_FEATURES = [
    "age",
    "balance",
    "previous",
    "pdays",
    "previously_contacted",
]
SEGMENTATION_CATEGORICAL_FEATURES = [
    "job",
    "marital",
    "education",
    "default",
    "housing",
    "loan",
    "poutcome",
]
SEGMENTATION_FEATURES = (
    SEGMENTATION_NUMERIC_FEATURES + SEGMENTATION_CATEGORICAL_FEATURES
)
_SOURCE_FEATURES = [
    feature for feature in SEGMENTATION_FEATURES if feature != "previously_contacted"
]


def load_bank_marketing(path: str | Path) -> pd.DataFrame:
    """Lire le fichier UCI Bank Marketing délimité par des points-virgules."""
    csv_path = Path(path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"Fichier Bank Marketing introuvable : {csv_path}")

    frame = pd.read_csv(csv_path, sep=";")
    missing_columns = BANK_MARKETING_COLUMNS.difference(frame.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Colonnes Bank Marketing requises absentes : {missing}")
    if frame.empty:
        raise ValueError("Le fichier Bank Marketing ne contient aucune observation.")
    if not frame["y"].isin({"yes", "no"}).all():
        raise ValueError("La cible Bank Marketing doit contenir uniquement 'yes' ou 'no'.")
    return frame


def make_customer_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Construire les variables client en excluant la campagne en cours et sa cible.

    La durée de l'appel, les variables de contact de la campagne courante et la
    souscription (`y`) ne sont pas des attributs de segmentation. Le code `-1`
    de `pdays` signifie qu'aucun contact antérieur n'est enregistré ; il est
    représenté par un indicateur séparé et une valeur de délai manquante.
    """
    required_columns = set(_SOURCE_FEATURES)
    missing_columns = required_columns.difference(frame.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Colonnes requises pour la segmentation absentes : {missing}")

    features = frame[_SOURCE_FEATURES].copy()
    pdays = pd.to_numeric(features["pdays"], errors="coerce")
    features["previously_contacted"] = pdays.ge(0).astype("int8")
    features["pdays"] = np.log1p(pdays.mask(pdays.lt(0)))
    previous_contacts = pd.to_numeric(features["previous"], errors="coerce")
    if previous_contacts.lt(0).any():
        raise ValueError("Le nombre de contacts antérieurs ne peut pas être négatif.")
    features["previous"] = np.log1p(previous_contacts)
    features["balance"] = pd.to_numeric(features["balance"], errors="coerce")
    features["balance"] = np.sign(features["balance"]) * np.log1p(
        features["balance"].abs()
    )
    return features[SEGMENTATION_FEATURES]
