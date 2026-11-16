"""Profils métier et contrôles descriptifs des segments/anomalies."""

import numpy as np
import pandas as pd


def summarize_segments(
    customers: pd.DataFrame,
    labels: pd.Series | np.ndarray,
) -> pd.DataFrame:
    """Résumer les segments sans utiliser la cible pour construire les groupes."""
    segment_labels = np.asarray(labels)
    if segment_labels.ndim != 1 or len(segment_labels) != len(customers):
        raise ValueError("labels doit contenir une étiquette par client.")
    required_columns = {
        "age",
        "balance",
        "housing",
        "loan",
        "pdays",
        "previous",
        "poutcome",
        "y",
    }
    missing_columns = required_columns.difference(customers.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Colonnes manquantes pour résumer les segments : {missing}")

    profile = customers[
        ["age", "balance", "housing", "loan", "previous", "y"]
    ].copy()
    profile["segment"] = segment_labels
    profile["housing_yes"] = profile["housing"].eq("yes").astype(float)
    profile["loan_yes"] = profile["loan"].eq("yes").astype(float)
    profile["previously_contacted"] = customers["pdays"].ge(0).to_numpy(dtype=float)
    profile["previous_campaign_success"] = (
        customers["poutcome"].eq("success").to_numpy(dtype=float)
    )
    profile["subscribed"] = profile["y"].eq("yes").astype(float)
    summary = profile.groupby("segment", sort=True).agg(
        customers=("age", "size"),
        age_median=("age", "median"),
        balance_median=("balance", "median"),
        housing_loan_pct=("housing_yes", "mean"),
        personal_loan_pct=("loan_yes", "mean"),
        previous_contacts_mean=("previous", "mean"),
        previously_contacted_pct=("previously_contacted", "mean"),
        previous_campaign_success_pct=("previous_campaign_success", "mean"),
        subscription_rate=("subscribed", "mean"),
    )
    summary["share_pct"] = summary["customers"] / len(profile) * 100
    return summary[
        [
            "customers",
            "share_pct",
            "age_median",
            "balance_median",
            "housing_loan_pct",
            "personal_loan_pct",
            "previous_contacts_mean",
            "previously_contacted_pct",
            "previous_campaign_success_pct",
            "subscription_rate",
        ]
    ]


def summarize_anomalies(
    customers: pd.DataFrame,
    anomaly_mask: pd.Series | np.ndarray,
) -> pd.DataFrame:
    """Comparer descriptivement les observations signalées et non signalées."""
    anomalies = np.asarray(anomaly_mask, dtype=bool)
    if anomalies.ndim != 1 or len(anomalies) != len(customers):
        raise ValueError("anomaly_mask doit contenir un indicateur par client.")
    required_columns = {
        "age",
        "balance",
        "housing",
        "loan",
        "pdays",
        "previous",
        "poutcome",
        "y",
    }
    missing_columns = required_columns.difference(customers.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Colonnes manquantes pour résumer les anomalies : {missing}")

    comparison = customers[
        ["age", "balance", "housing", "loan", "pdays", "previous", "poutcome", "y"]
    ].copy()
    comparison["anomaly"] = np.where(anomalies, "anomaly", "regular")
    comparison["previously_contacted"] = comparison["pdays"].ge(0).astype(float)
    comparison["previous_campaign_success"] = comparison["poutcome"].eq("success").astype(
        float
    )
    comparison["subscribed"] = comparison["y"].eq("yes").astype(float)
    summary = comparison.groupby("anomaly", sort=True).agg(
        customers=("age", "size"),
        age_median=("age", "median"),
        balance_median=("balance", "median"),
        previous_contacts_mean=("previous", "mean"),
        previously_contacted_pct=("previously_contacted", "mean"),
        previous_campaign_success_pct=("previous_campaign_success", "mean"),
        subscription_rate=("subscribed", "mean"),
    )
    summary["share_pct"] = summary["customers"] / len(comparison) * 100
    return summary[
        [
            "customers",
            "share_pct",
            "age_median",
            "balance_median",
            "previous_contacts_mean",
            "previously_contacted_pct",
            "previous_campaign_success_pct",
            "subscription_rate",
        ]
    ]
