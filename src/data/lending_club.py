"""Chargement prudent des résultats clôturés Lending Club par blocs."""

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

OUTCOME_COLUMNS = ("loan_status", "funded_amnt", "total_rec_prncp", "recoveries")
DATE_COLUMN = "issue_d"
TARGET_COLUMN = "realized_principal_loss"
COMPLETED_STATUSES = {
    "Fully Paid",
    "Charged Off",
    "Does not meet the credit policy. Status:Fully Paid",
    "Does not meet the credit policy. Status:Charged Off",
}

# Variables connues à l'octroi du prêt ; aucun paiement ou statut futur n'est utilisé.
ORIGINATION_FEATURES = [
    "loan_amnt",
    "funded_amnt",
    "term",
    "int_rate",
    "installment",
    "grade",
    "sub_grade",
    "emp_length",
    "home_ownership",
    "annual_inc",
    "verification_status",
    "purpose",
    "dti",
    "delinq_2yrs",
    "fico_range_low",
    "fico_range_high",
    "inq_last_6mths",
    "mths_since_last_delinq",
    "mths_since_last_record",
    "open_acc",
    "pub_rec",
    "revol_bal",
    "revol_util",
    "total_acc",
    "initial_list_status",
    "application_type",
    "acc_now_delinq",
    "tot_coll_amt",
    "tot_cur_bal",
    "total_rev_hi_lim",
    "acc_open_past_24mths",
    "bc_open_to_buy",
    "bc_util",
    "mort_acc",
    "num_accts_ever_120_pd",
    "pub_rec_bankruptcies",
    "tax_liens",
    "tot_hi_cred_lim",
    "total_bal_ex_mort",
    "total_bc_limit",
    "total_il_high_credit_limit",
]


def compute_realized_principal_loss(frame: pd.DataFrame) -> pd.Series:
    """Calculer la perte de principal nette observée à la date d'extraction.

    La perte est financé - principal remboursé - recouvrements, bornée entre
    zéro et le principal financé. Les frais, intérêts et valeur temporelle de
    l'argent ne sont pas inclus ; les valeurs manquantes restent manquantes.
    """
    required = {"funded_amnt", "total_rec_prncp", "recoveries"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Colonnes de cible Lending Club absentes : {', '.join(sorted(missing))}")

    funded = pd.to_numeric(frame["funded_amnt"], errors="coerce")
    principal_repaid = pd.to_numeric(frame["total_rec_prncp"], errors="coerce")
    recoveries = pd.to_numeric(frame["recoveries"], errors="coerce")
    raw_loss = funded - principal_repaid - recoveries
    bounded_loss = raw_loss.clip(lower=0)
    return bounded_loss.where(bounded_loss.isna(), bounded_loss.clip(upper=funded)).rename(
        TARGET_COLUMN
    )


def split_by_issue_date(
    frame: pd.DataFrame,
    *,
    validation_year: int = 2015,
    test_start_year: int = 2016,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Séparer train/validation/test par millésime d'émission."""
    if DATE_COLUMN not in frame.columns:
        raise ValueError(f"Colonne temporelle absente : {DATE_COLUMN}")
    issue_dates = pd.to_datetime(frame[DATE_COLUMN], errors="coerce")
    if issue_dates.isna().any():
        raise ValueError("issue_d contient des dates invalides ou manquantes.")
    if validation_year >= test_start_year:
        raise ValueError("validation_year doit précéder test_start_year.")

    train_mask = issue_dates.dt.year < validation_year
    validation_mask = issue_dates.dt.year == validation_year
    test_mask = issue_dates.dt.year >= test_start_year
    if not train_mask.any() or not validation_mask.any() or not test_mask.any():
        raise ValueError("Chaque période temporelle doit contenir au moins une observation.")
    if not (train_mask | validation_mask | test_mask).all():
        raise ValueError("Les années sont disjointes ou hors des périodes prises en charge.")

    return (
        frame.loc[train_mask].copy(),
        frame.loc[validation_mask].copy(),
        frame.loc[test_mask].copy(),
    )


def load_completed_loan_sample(
    csv_path: str | Path,
    *,
    sample_size: int = 100_000,
    random_state: int = 42,
    chunksize: int = 100_000,
) -> tuple[pd.DataFrame, dict[str, int | dict[str, int]]]:
    """Échantillonner uniformément les prêts clôturés sans charger le CSV entier.

    Un algorithme par priorités aléatoires maintient les `sample_size` plus
    petites clés tirées parmi tous les candidats, ce qui forme un échantillon
    uniforme reproductible. Les échéances ouvertes et résultats inconnus sont
    exclus de la cible, pas convertis en pertes nulles.
    """
    if sample_size < 1:
        raise ValueError("sample_size doit être supérieur à zéro.")
    if chunksize < 1:
        raise ValueError("chunksize doit être supérieur à zéro.")
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Fichier Lending Club introuvable : {path}")

    header = pd.read_csv(path, nrows=0).columns
    required_columns = set(OUTCOME_COLUMNS) | {DATE_COLUMN} | set(ORIGINATION_FEATURES)
    missing_columns = required_columns.difference(header)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Colonnes Lending Club requises absentes : {missing}")

    selected_columns = sorted(required_columns)
    rng = np.random.default_rng(random_state)
    reservoir = pd.DataFrame()
    status_counts: Counter[str] = Counter()
    audit = {
        "rows_scanned": 0,
        "completed_rows": 0,
        "invalid_issue_date": 0,
        "missing_outcome": 0,
        "nonpositive_funded_amount": 0,
        "eligible_rows": 0,
        "completed_status_counts": {},
    }

    for chunk in pd.read_csv(
        path,
        usecols=selected_columns,
        chunksize=chunksize,
        low_memory=False,
    ):
        audit["rows_scanned"] += len(chunk)
        status_counts.update(
            chunk["loan_status"].fillna("__MISSING_STATUS__").astype(str).value_counts().to_dict()
        )
        completed = chunk["loan_status"].isin(COMPLETED_STATUSES)
        audit["completed_rows"] += int(completed.sum())
        if not completed.any():
            continue

        candidates = chunk.loc[completed].copy()
        issue_dates = pd.to_datetime(
            candidates[DATE_COLUMN],
            format="%b-%Y",
            errors="coerce",
        )
        audit["invalid_issue_date"] += int(issue_dates.isna().sum())
        candidates[DATE_COLUMN] = issue_dates
        outcome_values = compute_realized_principal_loss(candidates)
        missing_outcome = outcome_values.isna()
        audit["missing_outcome"] += int(missing_outcome.sum())
        funded = pd.to_numeric(candidates["funded_amnt"], errors="coerce")
        nonpositive = funded.le(0) | funded.isna()
        audit["nonpositive_funded_amount"] += int(nonpositive.sum())
        eligible = ~missing_outcome & ~nonpositive & issue_dates.notna()
        candidates = candidates.loc[eligible].copy()
        if candidates.empty:
            continue

        candidates[TARGET_COLUMN] = outcome_values.loc[eligible]
        candidates["__sample_priority"] = rng.random(len(candidates))
        audit["eligible_rows"] += len(candidates)
        reservoir = (
            pd.concat([reservoir, candidates], ignore_index=True)
            .nsmallest(sample_size, "__sample_priority")
            .reset_index(drop=True)
        )

    if reservoir.empty:
        raise ValueError("Aucun prêt clôturé avec cible et date d'émission valides.")

    audit["completed_status_counts"] = {
        status: int(status_counts[status])
        for status in sorted(COMPLETED_STATUSES)
        if status_counts[status]
    }
    sample = (
        reservoir.drop(columns="__sample_priority")
        .sort_values(DATE_COLUMN, kind="stable")
        .reset_index(drop=True)
    )
    sample["int_rate"] = pd.to_numeric(
        sample["int_rate"].astype("string").str.rstrip("%"),
        errors="coerce",
    )
    sample["revol_util"] = pd.to_numeric(
        sample["revol_util"].astype("string").str.rstrip("%"),
        errors="coerce",
    )
    return sample, audit
