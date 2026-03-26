"""
data_loader.py
--------------
Load and validate all raw data files. Each loader function returns a DataFrame
and raises a clear ValueError if validation fails.

Validation checks performed:
  - File existence
  - Required columns present
  - No duplicate primary keys where expected
  - Missing values in critical columns
  - Assignment arm values match expected set
  - Reasonable date parsing
"""

import json
import pandas as pd
from pathlib import Path
from typing import Dict

from config import DATA_FILES, ALL_ARMS, EXPERIMENT_ID


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------

def _read_csv(key: str, parse_dates: list = None) -> pd.DataFrame:
    """Load a CSV from the DATA_FILES registry."""
    path: Path = DATA_FILES[key]
    if not path.exists():
        raise FileNotFoundError(f"Required data file not found: {path}")
    df = pd.read_csv(path, parse_dates=parse_dates)
    print(f"  [loaded] {key:30s} -> {df.shape[0]:>7,} rows x {df.shape[1]} cols")
    return df


def _check_columns(df: pd.DataFrame, required: list, source: str):
    """Assert that all required columns are present."""
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f"[{source}] Missing columns: {missing}")


def _check_no_duplicates(df: pd.DataFrame, key_cols: list, source: str):
    """Assert no duplicate key combinations."""
    dupes = df.duplicated(subset=key_cols).sum()
    if dupes:
        raise ValueError(
            f"[{source}] Found {dupes} duplicate rows on key {key_cols}"
        )


def _check_no_nulls(df: pd.DataFrame, cols: list, source: str):
    """Assert no missing values in critical columns."""
    for col in cols:
        n_null = df[col].isna().sum()
        if n_null:
            raise ValueError(
                f"[{source}] Column '{col}' has {n_null} missing values"
            )


def _check_arm_values(df: pd.DataFrame, col: str, source: str):
    """Assert all arm values belong to the expected set."""
    unexpected = set(df[col].unique()) - set(ALL_ARMS)
    if unexpected:
        raise ValueError(
            f"[{source}] Unexpected arm values in '{col}': {unexpected}"
        )


# ---------------------------------------------------------------------------
# Individual loaders
# ---------------------------------------------------------------------------

def load_customer_master() -> pd.DataFrame:
    """Load customer_master.csv — 1 row per customer."""
    df = _read_csv("customer_master", parse_dates=["subscription_start_date", "renewal_date"])
    _check_columns(df, ["customer_id", "plan_type", "tenure_days",
                        "monthly_revenue", "margin_30d"], "customer_master")
    _check_no_duplicates(df, ["customer_id"], "customer_master")
    _check_no_nulls(df, ["customer_id", "plan_type"], "customer_master")
    return df


def load_baseline_features() -> pd.DataFrame:
    """Load baseline_features.csv — 1 row per customer baseline snapshot."""
    df = _read_csv("baseline_features", parse_dates=["feature_snapshot_date"])
    _check_columns(df, ["customer_id", "engagement_level",
                        "avg_sessions_28d", "days_since_last_activity"], "baseline_features")
    _check_no_duplicates(df, ["customer_id"], "baseline_features")
    _check_no_nulls(df, ["customer_id", "engagement_level"], "baseline_features")
    return df


def load_daily_churn_scores() -> pd.DataFrame:
    """
    Load daily_churn_scores.csv — 1 row per customer per score date.
    NOTE: This is the largest file (1.8M rows). We load it fully but
    callers should filter to assignment_date before joins.
    """
    df = _read_csv("daily_churn_scores", parse_dates=["score_date"])
    _check_columns(df, ["customer_id", "score_date",
                        "churn_probability_30d", "churn_decile"], "daily_churn_scores")
    _check_no_nulls(df, ["customer_id", "score_date", "churn_decile"], "daily_churn_scores")
    decile_range = df["churn_decile"].between(1, 10)
    n_bad = (~decile_range).sum()
    if n_bad > 0:
        raise ValueError(f"[daily_churn_scores] {n_bad} rows with churn_decile outside [1,10]")
    return df


def load_eligible_population() -> pd.DataFrame:
    """Load eligible_population.csv — eligibility flags for all customers."""
    df = _read_csv("eligible_population")
    _check_columns(df, ["customer_id", "eligible_flag", "churn_decile",
                        "engagement_level", "plan_type"], "eligible_population")
    _check_no_duplicates(df, ["customer_id"], "eligible_population")
    _check_no_nulls(df, ["customer_id", "eligible_flag"], "eligible_population")
    n_eligible = df["eligible_flag"].sum()
    print(f"    eligible customers: {n_eligible:,} / {len(df):,} total")
    return df


def load_experiment_assignments() -> pd.DataFrame:
    """Load experiment_assignments.csv — assignment arm + frozen baseline."""
    df = _read_csv("experiment_assignments", parse_dates=["assignment_date"])
    _check_columns(
        df,
        ["customer_id", "assigned_arm", "churn_decile", "engagement_level",
         "plan_type", "monthly_revenue", "margin_30d",
         "overlap_campaign_flag_30d", "assignment_date"],
        "experiment_assignments",
    )
    _check_no_duplicates(df, ["customer_id"], "experiment_assignments")
    _check_no_nulls(df, ["customer_id", "assigned_arm"], "experiment_assignments")
    _check_arm_values(df, "assigned_arm", "experiment_assignments")

    # Sanity: all customers have the same assignment date
    unique_dates = df["assignment_date"].nunique()
    if unique_dates > 1:
        print(f"  [WARN] Multiple assignment dates: {df['assignment_date'].unique()}")

    return df


def load_treatment_exposures() -> pd.DataFrame:
    """Load treatment_exposures.csv — delivery / open / click logs."""
    df = _read_csv("treatment_exposures")
    _check_columns(df, ["customer_id", "treatment_type",
                        "delivered_flag", "opened_flag", "clicked_flag"], "treatment_exposures")
    _check_no_nulls(df, ["customer_id", "treatment_type"], "treatment_exposures")
    return df


def load_other_campaigns() -> pd.DataFrame:
    """Load other_campaigns.csv — contamination / overlapping campaign exposures."""
    df = _read_csv("other_campaigns")
    _check_columns(df, ["customer_id", "campaign_type", "channel"], "other_campaigns")
    _check_no_nulls(df, ["customer_id"], "other_campaigns")
    return df


def load_experiment_outcomes() -> pd.DataFrame:
    """Load experiment_outcomes.csv — outcome variables per enrolled customer."""
    df = _read_csv("experiment_outcomes")
    _check_columns(
        df,
        ["customer_id", "churn_30d_flag", "churn_90d_flag",
         "post_sessions_30d", "realized_margin_30d", "realized_margin_90d"],
        "experiment_outcomes",
    )
    _check_no_duplicates(df, ["customer_id"], "experiment_outcomes")
    _check_no_nulls(df, ["customer_id", "churn_30d_flag", "churn_90d_flag"], "experiment_outcomes")

    # Flag integrity
    for col in ["churn_30d_flag", "churn_90d_flag"]:
        bad = ~df[col].isin([0, 1])
        if bad.sum():
            raise ValueError(f"[experiment_outcomes] Non-binary values in '{col}'")

    return df


def load_billing_events() -> pd.DataFrame:
    """Load billing_events.csv — hard churn / renewal events."""
    df = _read_csv("billing_events", parse_dates=["event_date"])
    _check_columns(df, ["customer_id", "event_type", "price_paid"], "billing_events")
    _check_no_nulls(df, ["customer_id", "event_type"], "billing_events")
    return df


def load_customer_value() -> pd.DataFrame:
    """Load customer_value.csv — CLV estimates."""
    df = _read_csv("customer_value")
    _check_columns(df, ["customer_id", "monthly_revenue",
                        "margin_30d", "estimated_clv"], "customer_value")
    _check_no_duplicates(df, ["customer_id"], "customer_value")
    return df


def load_overall_summary() -> pd.DataFrame:
    """Load pre-computed overall summary (used only for sanity checks)."""
    return _read_csv("overall_summary")


def load_segment_summary() -> pd.DataFrame:
    """Load pre-computed segment summary (used only for sanity checks)."""
    return _read_csv("segment_summary")


def load_data_dictionary() -> Dict:
    """Load the data dictionary JSON."""
    path = DATA_FILES["data_dictionary"]
    if not path.exists():
        raise FileNotFoundError(f"data_dictionary.json not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Cross-file alignment checks
# ---------------------------------------------------------------------------

def validate_alignment(assignments: pd.DataFrame, outcomes: pd.DataFrame):
    """
    Check that experiment_assignments and experiment_outcomes cover
    the same set of customers.
    """
    ids_assign  = set(assignments["customer_id"])
    ids_outcome = set(outcomes["customer_id"])

    only_in_assign  = ids_assign  - ids_outcome
    only_in_outcome = ids_outcome - ids_assign

    if only_in_assign:
        print(f"  [WARN] {len(only_in_assign)} customers in assignments but NOT in outcomes")
    if only_in_outcome:
        print(f"  [WARN] {len(only_in_outcome)} customers in outcomes but NOT in assignments")

    if not only_in_assign and not only_in_outcome:
        print(f"  [OK] assignments <-> outcomes aligned on {len(ids_assign):,} customers")


# ---------------------------------------------------------------------------
# Load-all convenience
# ---------------------------------------------------------------------------

def load_all() -> Dict[str, pd.DataFrame]:
    """
    Load and validate all datasets. Returns a dict of DataFrames keyed
    by a short name.
    """
    print("\n=== Loading data ===")
    raw = {}
    raw["customer_master"]        = load_customer_master()
    raw["baseline_features"]      = load_baseline_features()
    raw["eligible_population"]    = load_eligible_population()
    raw["experiment_assignments"] = load_experiment_assignments()
    raw["treatment_exposures"]    = load_treatment_exposures()
    raw["other_campaigns"]        = load_other_campaigns()
    raw["experiment_outcomes"]    = load_experiment_outcomes()
    raw["billing_events"]         = load_billing_events()
    raw["customer_value"]         = load_customer_value()
    raw["overall_summary"]        = load_overall_summary()
    raw["segment_summary"]        = load_segment_summary()

    print("\n=== Cross-file alignment checks ===")
    validate_alignment(raw["experiment_assignments"], raw["experiment_outcomes"])

    print(f"\n  [OK] All data loaded successfully.\n")
    return raw
