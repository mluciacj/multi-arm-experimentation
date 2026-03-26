"""
cohort_builder.py
-----------------
Build the customer-level analysis dataset by joining relevant files.

Design rules:
  - Baseline variables come exclusively from experiment_assignments (frozen at
    assignment time), NOT from post-treatment data.
  - Outcomes come from experiment_outcomes.
  - Contamination flags come from experiment_assignments + other_campaigns.
  - CLV comes from customer_value.
  - No leakage: post-treatment engagement (post_sessions_30d) is an outcome,
    not a covariate.

Output: one row per enrolled customer with columns:
  customer_id, assigned_arm,
  churn_decile, engagement_level, plan_type,   <- frozen baseline strat vars
  risk_group,                                   <- derived from churn_decile
  churn_probability_30d, monthly_revenue, margin_30d,
  overlap_campaign_flag_30d,                    <- contamination flag
  n_other_campaigns,                            <- count of other campaign touches
  churn_30d_flag, churn_90d_flag,
  post_sessions_30d, realized_margin_30d, realized_margin_90d,
  estimated_clv,
  delivered_flag, opened_flag, clicked_flag,
  assignment_date
"""

import pandas as pd
import numpy as np
from typing import Dict

from config import (
    CONTROL_ARM,
    ALL_ARMS,
    ASSIGNMENT_DATE,
    DECILE_RISK_MAP,
    ANALYSIS_DATASET_PATH,
)


def _add_risk_group(df: pd.DataFrame) -> pd.DataFrame:
    """Map churn_decile to a 3-level risk group: high / mid / low."""
    df = df.copy()
    df["risk_group"] = df["churn_decile"].map(DECILE_RISK_MAP)
    return df


def _add_contamination_count(
    df: pd.DataFrame, other_campaigns: pd.DataFrame
) -> pd.DataFrame:
    """
    Count how many distinct other-campaign touches each customer received.
    This supplements the binary overlap_campaign_flag_30d already in assignments.
    """
    counts = (
        other_campaigns.groupby("customer_id")
        .size()
        .reset_index(name="n_other_campaigns")
    )
    df = df.merge(counts, on="customer_id", how="left")
    df["n_other_campaigns"] = df["n_other_campaigns"].fillna(0).astype(int)
    return df


def _add_exposure_flags(
    df: pd.DataFrame, treatment_exposures: pd.DataFrame
) -> pd.DataFrame:
    """
    Join delivery / open / click flags from treatment_exposures.
    For control customers these will be NaN → fill to 0.
    De-duplicate to one row per customer (take max of binary flags).
    """
    exp = (
        treatment_exposures.groupby("customer_id")
        .agg(
            delivered_flag=("delivered_flag", "max"),
            opened_flag=("opened_flag", "max"),
            clicked_flag=("clicked_flag", "max"),
        )
        .reset_index()
    )
    # assignments already have these columns — use them directly
    # (they were pre-joined at data generation time), so we skip re-joining
    # unless the columns are missing.
    for col in ["delivered_flag", "opened_flag", "clicked_flag"]:
        if col not in df.columns:
            df = df.merge(exp[["customer_id", col]], on="customer_id", how="left")
            df[col] = df[col].fillna(0).astype(int)
    return df


def build_analysis_dataset(raw: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Join all relevant raw frames into a single analysis-ready customer-level
    DataFrame. Saves a copy to ANALYSIS_DATASET_PATH.

    Parameters
    ----------
    raw : dict returned by data_loader.load_all()

    Returns
    -------
    pd.DataFrame with one row per enrolled customer
    """
    print("=== Building analysis dataset ===")

    assignments = raw["experiment_assignments"].copy()
    outcomes    = raw["experiment_outcomes"].copy()
    cust_value  = raw["customer_value"].copy()
    other_camps = raw["other_campaigns"].copy()
    treat_exp   = raw["treatment_exposures"].copy()

    # ------------------------------------------------------------------
    # 1. Start from experiment_assignments — this is the enrolled cohort
    # ------------------------------------------------------------------
    base = assignments[[
        "customer_id", "assigned_arm",
        "churn_decile", "engagement_level", "plan_type",
        "churn_probability_30d", "monthly_revenue", "margin_30d",
        "overlap_campaign_flag_30d",
        "delivered_flag", "opened_flag", "clicked_flag",
        "assignment_date",
    ]].copy()

    # ------------------------------------------------------------------
    # 2. Add derived risk group from frozen churn_decile
    # ------------------------------------------------------------------
    base = _add_risk_group(base)

    # ------------------------------------------------------------------
    # 3. Join outcomes (primary + secondary)
    # ------------------------------------------------------------------
    outcome_cols = [
        "customer_id", "churn_30d_flag", "churn_90d_flag",
        "post_sessions_30d", "realized_margin_30d", "realized_margin_90d",
    ]
    base = base.merge(outcomes[outcome_cols], on="customer_id", how="inner")

    n_before, n_after = len(assignments), len(base)
    if n_before != n_after:
        print(f"  [WARN] Inner join dropped {n_before - n_after} rows "
              f"(assignments without outcomes)")

    # ------------------------------------------------------------------
    # 4. Join CLV from customer_value
    # ------------------------------------------------------------------
    base = base.merge(
        cust_value[["customer_id", "estimated_clv"]],
        on="customer_id", how="left",
    )
    base["estimated_clv"] = base["estimated_clv"].fillna(0.0)

    # ------------------------------------------------------------------
    # 5. Add other-campaign exposure count (contamination severity)
    # ------------------------------------------------------------------
    base = _add_contamination_count(base, other_camps)

    # ------------------------------------------------------------------
    # 6. Verify treatment exposures are consistent
    # ------------------------------------------------------------------
    base = _add_exposure_flags(base, treat_exp)

    # ------------------------------------------------------------------
    # 7. Encode categorical variables for regression use
    # ------------------------------------------------------------------
    engagement_order = {"low": 0, "medium": 1, "high": 2}
    risk_order       = {"low": 0, "mid": 1, "high": 2}

    base["engagement_num"] = base["engagement_level"].map(engagement_order)
    base["risk_num"]       = base["risk_group"].map(risk_order)
    base["plan_num"]       = (base["plan_type"] == "premium").astype(int)

    # ------------------------------------------------------------------
    # 8. Flag combinations for named micro-segments
    # ------------------------------------------------------------------
    base["seg_high_risk_low_eng_basic"] = (
        (base["risk_group"] == "high") &
        (base["engagement_level"] == "low") &
        (base["plan_type"] == "basic")
    ).astype(int)

    base["seg_mid_risk_engaged_premium"] = (
        (base["risk_group"] == "mid") &
        (base["engagement_level"].isin(["medium", "high"])) &
        (base["plan_type"] == "premium")
    ).astype(int)

    base["seg_low_risk_high_eng_premium"] = (
        (base["risk_group"] == "low") &
        (base["engagement_level"] == "high") &
        (base["plan_type"] == "premium")
    ).astype(int)

    # ------------------------------------------------------------------
    # 9. Sanity checks on final dataset
    # ------------------------------------------------------------------
    assert base["assigned_arm"].isin(ALL_ARMS).all(), \
        "Unexpected arm values in analysis dataset"
    assert base["customer_id"].nunique() == len(base), \
        "Duplicate customer_ids in analysis dataset"

    n_null_outcome = base["churn_30d_flag"].isna().sum()
    if n_null_outcome:
        print(f"  [WARN] {n_null_outcome} missing churn_30d_flag values")

    # ------------------------------------------------------------------
    # 10. Save and report
    # ------------------------------------------------------------------
    base.to_csv(ANALYSIS_DATASET_PATH, index=False)
    print(f"  Analysis dataset: {len(base):,} customers, {base.shape[1]} columns")
    print(f"  Arm counts:\n{base['assigned_arm'].value_counts().to_string()}")
    print(f"  Contamination (overlap_campaign_flag_30d): "
          f"{base['overlap_campaign_flag_30d'].sum():,} "
          f"({base['overlap_campaign_flag_30d'].mean():.1%})")
    print(f"  Saved -> {ANALYSIS_DATASET_PATH}\n")

    return base


def split_clean_contaminated(df: pd.DataFrame):
    """
    Return (clean_df, contaminated_df) split by overlap_campaign_flag_30d.
    Used for sensitivity / contamination analysis.
    """
    clean = df[df["overlap_campaign_flag_30d"] == 0].copy()
    cont  = df[df["overlap_campaign_flag_30d"] == 1].copy()
    return clean, cont
