"""Vérifier et reconstruire les artefacts versionnés pour la démonstration."""

import hashlib
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

import joblib
import numpy
import pandas
import shap
import sklearn
import streamlit
import xgboost
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline

from src.data.bank_marketing import load_bank_marketing, make_customer_features
from src.pipelines.bank_marketing_segmentation import make_segmentation_preprocessor

MODEL_DIR = ROOT_DIR / "models"
DATA_PATH = ROOT_DIR / "data" / "raw" / "bank_marketing" / "bank-full.csv"
SEGMENTATION_PATH = MODEL_DIR / "bank_marketing_segmentation.joblib"
MANIFEST_PATH = MODEL_DIR / "manifest.json"
THRESHOLDS_PATH = MODEL_DIR / "decision_thresholds.json"


def sha256_file(path: Path) -> str:
    """Calculer l'empreinte d'un fichier en flux, sans le charger en mémoire."""
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    required_models = {
        "home_credit": MODEL_DIR / "home_credit_best_pipeline.joblib",
        "fraud": MODEL_DIR / "fraud_best_pipeline.joblib",
        "lending_club": MODEL_DIR / "lending_club_best_regressor.joblib",
    }
    loaded_models = {}
    for name, path in required_models.items():
        if not path.is_file():
            raise FileNotFoundError(f"Pipeline entraîné introuvable : {path}")
        loaded_models[name] = joblib.load(path)

    customers = load_bank_marketing(DATA_PATH)
    features = make_customer_features(customers)
    preprocessor = make_segmentation_preprocessor()
    transformed = preprocessor.fit_transform(features)
    segmenter = KMeans(
        n_clusters=2,
        n_init=10,
        max_iter=300,
        random_state=42,
    ).fit(transformed)
    anomaly_detector = IsolationForest(
        n_estimators=200,
        contamination=0.03,
        max_samples="auto",
        n_jobs=-1,
        random_state=42,
    ).fit(transformed)
    segmentation_bundle = {
        "preprocessor": preprocessor,
        "segmenter": segmenter,
        "anomaly_detector": anomaly_detector,
        "feature_columns": list(features.columns),
        "training_rows": len(customers),
        "silhouette_reference": 0.2749,
        "contamination": 0.03,
        "warning": (
            "Pédagogique : la contamination est un seuil expérimental; "
            "aucune étiquette de vérité terrain pour les anomalies."
        ),
    }
    joblib.dump(segmentation_bundle, SEGMENTATION_PATH, compress=3)

    artifact_paths = {
        **required_models,
        "bank_marketing_segmentation": SEGMENTATION_PATH,
    }
    calibrator_path = MODEL_DIR / "fraud_probability_calibrator.joblib"
    if calibrator_path.is_file():
        artifact_paths["fraud_probability_calibrator"] = calibrator_path
    manifest = {
        "artifact_format": "joblib trusted local project artifacts",
        "created_by": "scripts/build_deployment_artifacts.py",
        "runtime_versions": {
            "python": sys.version.split()[0],
            "numpy": numpy.__version__,
            "pandas": pandas.__version__,
            "scikit_learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
            "joblib": joblib.__version__,
            "shap": shap.__version__,
            "streamlit": streamlit.__version__,
        },
        "models": {},
    }
    for name, path in artifact_paths.items():
        model = loaded_models.get(name)
        if name == "fraud_probability_calibrator":
            feature_count = 1
            model_type = "LogisticRegression (Platt scaling)"
            target = "calibration of the fraud model probability"
        elif name == "bank_marketing_segmentation":
            feature_count = len(segmentation_bundle["feature_columns"])
            model_type = "KMeans + IsolationForest"
            target = "segments exploratoires et profils atypiques"
        else:
            feature_count = len(model.feature_names_in_)
            estimator_key = "classifier" if "classifier" in model.named_steps else "regressor"
            model_type = type(model.named_steps[estimator_key]).__name__
            target = {
                "home_credit": "probabilité de défaut Home Credit",
                "fraud": "probabilité de fraude sur données anonymisées",
                "lending_club": "perte nette de principal Lending Club observée",
            }[name]
        manifest["models"][name] = {
            "file": path.name,
            "sha256": sha256_file(path),
            "size_bytes": path.stat().st_size,
            "model_type": model_type,
            "input_feature_count": feature_count,
            "target": target,
        }
    manifest["decision_thresholds"] = (
        json.loads(THRESHOLDS_PATH.read_text(encoding="utf-8"))
        if THRESHOLDS_PATH.is_file()
        else {}
    )

    MANIFEST_PATH.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Artefact segmentation sauvegardé : {SEGMENTATION_PATH}")
    print(f"Manifeste des modèles écrit : {MANIFEST_PATH}")
    for name, record in manifest["models"].items():
        print(
            f"{name}: {record['model_type']} — {record['input_feature_count']} entrées — "
            f"{record['size_bytes']:,} octets — sha256 {record['sha256'][:12]}…"
        )


if __name__ == "__main__":
    main()
