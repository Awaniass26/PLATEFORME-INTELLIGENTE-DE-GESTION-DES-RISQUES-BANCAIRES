"""Interface de démonstration Streamlit pour les modèles du projet."""

import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src.data.bank_marketing import make_customer_features
from src.evaluation.calibration import apply_sigmoid_calibrator
from src.inference import align_to_model_schema, coerce_numeric_columns

ROOT_DIR = Path(__file__).resolve().parent
MODEL_DIR = ROOT_DIR / "models"
MANIFEST_PATH = MODEL_DIR / "manifest.json"
FRAUD_FEATURES = [f"V{number}" for number in range(1, 29)] + ["Amount"]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as artifact:
        for block in iter(lambda: artifact.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@st.cache_resource
def load_manifest() -> dict:
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


@st.cache_resource
def load_model(name: str):
    """Charger un artefact du dépôt après contrôle de son empreinte."""
    manifest = load_manifest()
    if name not in manifest["models"]:
        raise ValueError(f"Modèle absent du manifeste : {name}")
    model_record = manifest["models"][name]
    model_path = MODEL_DIR / model_record["file"]
    if not model_path.is_file():
        raise FileNotFoundError(f"Artefact modèle absent : {model_path}")
    if _sha256_file(model_path) != model_record["sha256"]:
        raise ValueError(f"Empreinte invalide pour l'artefact : {model_path}")
    return joblib.load(model_path)


def _to_csv_bytes(frame: pd.DataFrame) -> bytes:
    return frame.to_csv(index=False).encode("utf-8")


def _show_artifact_runtime_warning() -> None:
    built_versions = load_manifest()["runtime_versions"]
    installed_versions = {
        "scikit_learn": version("scikit-learn"),
        "xgboost": version("xgboost"),
        "joblib": version("joblib"),
    }
    mismatches = [
        f"{package}: construit avec {built_versions[package]}, installé {installed}"
        for package, installed in installed_versions.items()
        if built_versions.get(package) != installed
    ]
    if mismatches:
        st.warning(
            "Les versions installées diffèrent de celles des artefacts; "
            "reconstruisez les modèles avant tout usage. " + "; ".join(mismatches)
        )


def _credit_demo_form() -> pd.DataFrame:
    pipeline = load_model("home_credit")
    preprocessor = pipeline.named_steps["preprocessor"]
    numeric_columns = preprocessor.transformers_[0][2]
    categorical_columns = preprocessor.transformers_[1][2]
    row = {column: np.nan for column in pipeline.feature_names_in_}

    with st.form("credit_demo_form"):
        st.caption("Profil fictif — complétez les caractéristiques disponibles.")
        first, second = st.columns(2)
        with first:
            income = st.number_input("Revenu annuel ($)", min_value=0.0, value=150_000.0, step=10_000.0)
            credit = st.number_input("Crédit demandé ($)", min_value=0.0, value=500_000.0, step=25_000.0)
            annuity = st.number_input("Annuité ($)", min_value=0.0, value=25_000.0, step=1_000.0)
            goods_price = st.number_input("Prix du bien ($)", min_value=0.0, value=450_000.0, step=25_000.0)
            age_years = st.slider("Âge", min_value=18, max_value=90, value=38)
            employment_years = st.slider("Ancienneté professionnelle (années)", 0, 50, 5)
        with second:
            gender = st.selectbox("Genre enregistré dans le dataset", ["F", "M", "XNA"])
            contract = st.selectbox("Contrat", ["Cash loans", "Revolving loans"])
            education = st.selectbox(
                "Niveau d'études",
                [
                    "Secondary / secondary special",
                    "Higher education",
                    "Incomplete higher",
                    "Lower secondary",
                    "Academic degree",
                ],
            )
            income_type = st.selectbox(
                "Type de revenu",
                [
                    "Working",
                    "Commercial associate",
                    "Pensioner",
                    "State servant",
                    "Unemployed",
                ],
            )
            external_score = st.slider(
                "Score externe de référence (EXTERNAL SOURCE 2)",
                min_value=0.0,
                max_value=1.0,
                value=0.5,
                step=0.01,
            )
            children = st.number_input("Nombre d'enfants", min_value=0, max_value=20, value=0)
        submitted = st.form_submit_button("Estimer le score")

    if not submitted:
        return pd.DataFrame()
    values = {
        "AMT_INCOME_TOTAL": income,
        "AMT_CREDIT": credit,
        "AMT_ANNUITY": annuity,
        "AMT_GOODS_PRICE": goods_price,
        "DAYS_BIRTH": -age_years * 365,
        "DAYS_EMPLOYED": -employment_years * 365,
        "DAYS_EMPLOYED_ANOMALY": 0,
        "CODE_GENDER": gender,
        "NAME_CONTRACT_TYPE": contract,
        "NAME_EDUCATION_TYPE": education,
        "NAME_INCOME_TYPE": income_type,
        "EXT_SOURCE_2": external_score,
        "CNT_CHILDREN": children,
        "CNT_FAM_MEMBERS": children + 2,
    }
    for column, value in values.items():
        if column in numeric_columns or column in categorical_columns:
            row[column] = value
    return pd.DataFrame([row], columns=pipeline.feature_names_in_)


def render_credit_scoring() -> None:
    st.header("Scoring de crédit — Home Credit")
    st.warning(
        "Démonstration pédagogique uniquement. Le formulaire ne renseigne pas les "
        "historiques multi-tables utilisés à l'entraînement; ce résultat partiel "
        "ne doit jamais guider une décision réelle."
    )
    pipeline = load_model("home_credit")
    uploaded = st.file_uploader(
        "Ou importer un CSV de caractéristiques d'octroi et d'agrégats Home Credit",
        type=["csv"],
        key="home_credit_csv",
        help="Les colonnes non fournies seront imputées; les colonnes hors schéma sont ignorées.",
    )
    if uploaded is not None:
        input_frame = pd.read_csv(uploaded)
        input_frame, missing, extra = align_to_model_schema(
            input_frame,
            pipeline,
            allow_missing=True,
        )
        numeric_columns = pipeline.named_steps["preprocessor"].transformers_[0][2]
        input_frame = coerce_numeric_columns(input_frame, numeric_columns)
        if extra:
            st.info(f"Colonnes ignorées hors du modèle : {', '.join(extra[:10])}")
        if missing:
            st.warning(
                f"{len(missing)} caractéristiques manquent et seront imputées, dont les "
                "agrégats historiques si absents."
            )
        missing_values = int(input_frame.isna().sum().sum())
        if missing_values:
            st.info(f"Valeurs manquantes à imputer dans le fichier : {missing_values:,}.")
        if st.button("Calculer le score du fichier", key="score_credit_csv"):
            probabilities = pipeline.predict_proba(input_frame)[:, 1]
            result = pd.DataFrame(
                {
                    "probability_default": probabilities,
                    "missing_feature_count": len(missing),
                }
            )
            st.dataframe(result, use_container_width=True)
            st.download_button(
                "Télécharger les scores",
                _to_csv_bytes(result),
                file_name="home_credit_scores.csv",
                mime="text/csv",
            )
        return

    input_frame = _credit_demo_form()
    if input_frame.empty:
        return
    aligned, missing, _ = align_to_model_schema(input_frame, pipeline, allow_missing=True)
    missing_value_count = int(aligned.isna().sum(axis=1).iloc[0])
    probability = float(pipeline.predict_proba(aligned)[:, 1][0])
    st.metric("Probabilité estimée par le modèle", f"{probability:.1%}")
    st.caption(
        f"Score modèle, pas décision ni probabilité calibrée. {missing_value_count} "
        "valeurs non saisies (dont historique multi-tables) ont été imputées."
    )


def render_fraud_detection() -> None:
    st.header("Détection de fraude")
    st.warning(
        "Le dataset Fraud contient des variables anonymisées V1–V28. Cette démo "
        "sert à explorer le pipeline et ne constitue pas un système anti-fraude."
    )
    pipeline = load_model("fraud")
    threshold_config = load_manifest()["decision_thresholds"]["fraud"]
    threshold = st.slider(
        "Seuil d'alerte",
        min_value=0.01,
        max_value=0.999,
        value=float(threshold_config["threshold"]),
        step=0.01,
        help=(
            "Seuil fixé par validation. Coûts illustratifs FN:FP = "
            f"{threshold_config['false_negative_cost']}:"
            f"{threshold_config['false_positive_cost']}."
        ),
    )
    template = pd.DataFrame([{column: 0.0 for column in FRAUD_FEATURES}])
    st.download_button(
        "Télécharger le gabarit CSV",
        _to_csv_bytes(template),
        file_name="fraud_input_template.csv",
        mime="text/csv",
    )
    uploaded = st.file_uploader(
        "Importer une ou plusieurs transactions (V1–V28, Amount)",
        type=["csv"],
        key="fraud_csv",
    )
    if uploaded is None:
        st.info("Importez un CSV avec les 29 variables anonymisées pour obtenir un score.")
        return
    input_frame = pd.read_csv(uploaded)
    aligned, missing, extra = align_to_model_schema(
        input_frame,
        pipeline,
        allow_missing=False,
    )
    aligned = coerce_numeric_columns(aligned, FRAUD_FEATURES)
    if missing:
        raise ValueError(f"Variables fraude absentes : {missing}")
    if extra:
        st.info(f"Colonnes supplémentaires ignorées : {', '.join(extra[:10])}")
    if st.button("Analyser les transactions", key="score_fraud"):
        probabilities = pipeline.predict_proba(aligned)[:, 1]
        calibrated_pipeline = load_model("fraud_probability_calibrator")
        calibrated_probabilities = apply_sigmoid_calibrator(
            calibrated_pipeline,
            probabilities,
        )
        decisions = probabilities >= threshold
        results = pd.DataFrame(
            {
                "probability_fraud_raw": probabilities,
                "probability_fraud_calibrated": calibrated_probabilities,
                "alert": decisions,
                "threshold": threshold,
            },
            index=input_frame.index,
        )
        st.metric("Transactions signalées", f"{int(decisions.sum()):,} / {len(decisions):,}")
        st.dataframe(results.head(100), use_container_width=True)
        st.download_button(
            "Télécharger les résultats",
            _to_csv_bytes(results.reset_index(drop=True)),
            file_name="fraud_scores.csv",
            mime="text/csv",
        )


def render_customer_segmentation() -> None:
    st.header("Segmentation client — Bank Marketing")
    st.info(
        "Importez des profils au format Bank Marketing (`;`). Le clustering et "
        "Isolation Forest ont été ajustés sur le dataset historique. Un profil "
        "signalé est atypique statistiquement, pas nécessairement frauduleux."
    )
    bundle = load_model("bank_marketing_segmentation")
    uploaded = st.file_uploader(
        "Importer des profils clients Bank Marketing",
        type=["csv"],
        key="bank_marketing_csv",
        help="Le séparateur point-virgule du dataset UCI est pris en charge.",
    )
    if uploaded is None:
        st.info("Importez un fichier contenant les caractéristiques du dataset Bank Marketing.")
        return
    customers = pd.read_csv(uploaded, sep=";")
    features = make_customer_features(customers)
    if list(features.columns) != bundle["feature_columns"]:
        raise ValueError("Le schéma des variables de segmentation ne correspond pas au modèle.")
    transformed = bundle["preprocessor"].transform(features)
    segment = bundle["segmenter"].predict(transformed)
    anomaly = bundle["anomaly_detector"].predict(transformed) == -1
    results = customers.copy()
    results["segment"] = segment
    results["anomaly_flag"] = anomaly
    results["anomaly_score"] = bundle["anomaly_detector"].score_samples(transformed)
    left, right = st.columns(2)
    left.metric("Segments", bundle["segmenter"].n_clusters)
    right.metric("Profils signalés", f"{int(anomaly.sum()):,} ({anomaly.mean():.1%})")
    if "y" in customers.columns:
        display_columns = ["segment", "anomaly_flag", "anomaly_score", "y"]
    else:
        display_columns = ["segment", "anomaly_flag", "anomaly_score"]
    st.dataframe(results[display_columns].head(100), use_container_width=True)
    st.download_button(
        "Télécharger les profils segmentés",
        _to_csv_bytes(results),
        file_name="bank_marketing_segments.csv",
        mime="text/csv",
    )


def main() -> None:
    st.set_page_config(
        page_title="Plateforme risques bancaires",
        page_icon="🏦",
        layout="wide",
    )
    st.title("Plateforme intelligente de gestion des risques bancaires")
    st.caption("Application de démonstration — prototypes pédagogiques, non destinés à la production.")
    _show_artifact_runtime_warning()
    module = st.sidebar.radio(
        "Module",
        [
            "Scoring de crédit",
            "Détection de fraude",
            "Segmentation client",
        ],
    )
    if module == "Scoring de crédit":
        render_credit_scoring()
    elif module == "Détection de fraude":
        render_fraud_detection()
    else:
        render_customer_segmentation()
    with st.expander("Limites et confidentialité"):
        st.write(
            "Les prédictions ne sont ni calibrées de façon uniforme ni autorisées "
            "pour une décision réelle. Les données importées restent en mémoire "
            "du processus local Streamlit et ne sont pas sauvegardées par cette "
            "application. N'importez pas de données personnelles ou confidentielles."
        )


if __name__ == "__main__":
    main()
