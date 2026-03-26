"""
descriptive_analysis.py
-----------------------
Descriptive / balance analysis of the enrolled cohort:
  1. Arm counts
  2. Baseline variable distributions by arm
  3. Balance checks (chi-sq / ANOVA across arms within strata)
  4. Contamination rates by arm
  5. Basic outcome summaries by arm (unadjusted)

These outputs are used to:
  - Confirm randomization balance
  - Quantify contamination
  - Provide context for interpreting treatment effect estimates
"""

import numpy as np
import pandas as pd
from scipy import stats

from config import (
    ALL_ARMS, CONTROL_ARM, TREATMENT_ARMS,
    STRAT_VARS, ALPHA,
    BALANCE_TABLE_PATH, OUTPUT_DIR,
)


# ---------------------------------------------------------------------------
# 1. Arm counts
# ---------------------------------------------------------------------------

def arm_counts(df: pd.DataFrame) -> pd.DataFrame:
    """Return a table of n and % per assigned_arm."""
    counts = (
        df.groupby("assigned_arm")
        .size()
        .reset_index(name="n")
    )
    counts["pct"] = counts["n"] / counts["n"].sum()
    counts = counts.sort_values("assigned_arm").reset_index(drop=True)
    return counts


# ---------------------------------------------------------------------------
# 2. Baseline distributions
# ---------------------------------------------------------------------------

def baseline_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """
    For each stratification variable, compute arm-level distribution.
    Returns a stacked table: variable | value | arm | n | pct
    """
    rows = []
    for var in STRAT_VARS:
        for arm, grp in df.groupby("assigned_arm"):
            vc = grp[var].value_counts(normalize=False).reset_index()
            vc.columns = ["value", "n"]
            vc["pct"]  = vc["n"] / len(grp)
            vc["arm"]  = arm
            vc["variable"] = var
            rows.append(vc)
    out = pd.concat(rows, ignore_index=True)
    out = out[["variable", "value", "arm", "n", "pct"]]
    return out.sort_values(["variable", "value", "arm"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# 3. Balance checks
# ---------------------------------------------------------------------------

def balance_check_binary(df: pd.DataFrame, col: str) -> dict:
    """
    Chi-squared test for a categorical/binary column across arms.
    Returns {col, chi2, p_value, balanced}.
    """
    contingency = pd.crosstab(df["assigned_arm"], df[col])
    chi2, p, dof, _ = stats.chi2_contingency(contingency)
    return {"column": col, "chi2": chi2, "dof": dof,
            "p_value": p, "balanced": p >= ALPHA}


def balance_check_continuous(df: pd.DataFrame, col: str) -> dict:
    """
    One-way ANOVA test for a continuous column across arms.
    Returns {col, F_stat, p_value, balanced}.
    """
    groups = [df.loc[df["assigned_arm"] == arm, col].dropna() for arm in ALL_ARMS]
    f_stat, p = stats.f_oneway(*groups)
    return {"column": col, "F_stat": f_stat, "p_value": p,
            "balanced": p >= ALPHA}


def run_balance_checks(df: pd.DataFrame) -> pd.DataFrame:
    """
    Run balance checks for all baseline variables across arms.
    Saves results to BALANCE_TABLE_PATH.
    """
    results = []
    cat_cols  = ["churn_decile", "engagement_level", "plan_type", "risk_group"]
    cont_cols = ["churn_probability_30d", "monthly_revenue", "margin_30d"]

    for col in cat_cols:
        if col in df.columns:
            r = balance_check_binary(df, col)
            r["test"] = "chi2"
            results.append(r)

    for col in cont_cols:
        if col in df.columns:
            r = balance_check_continuous(df, col)
            r["test"] = "ANOVA"
            results.append(r)

    balance_df = pd.DataFrame(results)
    balance_df.to_csv(BALANCE_TABLE_PATH, index=False)
    print(f"  Balance checks saved -> {BALANCE_TABLE_PATH}")
    return balance_df


# ---------------------------------------------------------------------------
# 4. Contamination analysis
# ---------------------------------------------------------------------------

def contamination_by_arm(df: pd.DataFrame) -> pd.DataFrame:
    """Contamination rate (overlap_campaign_flag_30d) per arm."""
    tbl = (
        df.groupby("assigned_arm")
        .agg(
            n=("customer_id", "count"),
            n_contaminated=("overlap_campaign_flag_30d", "sum"),
        )
        .reset_index()
    )
    tbl["contamination_rate"] = tbl["n_contaminated"] / tbl["n"]
    return tbl.sort_values("assigned_arm").reset_index(drop=True)


def contamination_by_campaign_type(
    df: pd.DataFrame, other_campaigns: pd.DataFrame
) -> pd.DataFrame:
    """Break down contamination by campaign type and arm."""
    # Join arm to contaminated customers
    contaminated_ids = df[df["overlap_campaign_flag_30d"] == 1][
        ["customer_id", "assigned_arm"]
    ]
    merged = other_campaigns.merge(contaminated_ids, on="customer_id", how="inner")
    tbl = (
        merged.groupby(["assigned_arm", "campaign_type"])
        .size()
        .reset_index(name="n_exposures")
    )
    return tbl.sort_values(["assigned_arm", "campaign_type"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# 5. Outcome summaries by arm
# ---------------------------------------------------------------------------

def outcome_summary_by_arm(df: pd.DataFrame) -> pd.DataFrame:
    """
    Unadjusted outcome summary per arm for all primary + secondary outcomes.
    Returns means (rates for binary, averages for continuous).
    """
    outcome_cols = [
        "churn_30d_flag", "churn_90d_flag",
        "post_sessions_30d", "realized_margin_30d", "realized_margin_90d",
    ]
    available = [c for c in outcome_cols if c in df.columns]

    agg_dict = {c: "mean" for c in available}
    agg_dict["customer_id"] = "count"

    tbl = df.groupby("assigned_arm").agg(agg_dict).reset_index()
    tbl.rename(columns={"customer_id": "n"}, inplace=True)
    return tbl.sort_values("assigned_arm").reset_index(drop=True)


def outcome_summary_by_arm_segment(
    df: pd.DataFrame,
    segment_col: str,
) -> pd.DataFrame:
    """
    Unadjusted churn_30d_flag rate per arm x segment value.
    Useful for quick segment-level heatmaps.
    """
    tbl = (
        df.groupby(["assigned_arm", segment_col])
        .agg(
            n=("customer_id", "count"),
            churn_30d=("churn_30d_flag", "mean"),
            churn_90d=("churn_90d_flag", "mean"),
            margin_30d=("realized_margin_30d", "mean"),
        )
        .reset_index()
    )
    return tbl.sort_values(["assigned_arm", segment_col]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

def run_descriptive_analysis(df: pd.DataFrame, other_campaigns=None) -> dict:
    """Run all descriptive analyses and return a results dict."""
    print("=== Descriptive analysis ===")

    counts = arm_counts(df)
    print(f"\n  Arm counts:\n{counts.to_string(index=False)}")

    baseline = baseline_distribution(df)
    baseline.to_csv(OUTPUT_DIR / "baseline_distribution.csv", index=False)
    print(f"  Baseline distribution saved.")

    balance = run_balance_checks(df)
    unbalanced = balance[~balance["balanced"]]
    if len(unbalanced):
        print(f"  [WARN] Potentially unbalanced variables: {unbalanced['column'].tolist()}")
    else:
        print(f"  All balance checks passed (p >= {ALPHA})")

    contamination = contamination_by_arm(df)
    print(f"\n  Contamination by arm:\n{contamination.to_string(index=False)}")
    contamination.to_csv(OUTPUT_DIR / "contamination_by_arm.csv", index=False)

    if other_campaigns is not None:
        cont_by_type = contamination_by_campaign_type(df, other_campaigns)
        cont_by_type.to_csv(OUTPUT_DIR / "contamination_by_campaign_type.csv", index=False)

    outcome_summ = outcome_summary_by_arm(df)
    print(f"\n  Outcome summary by arm:\n{outcome_summ.to_string(index=False)}")
    outcome_summ.to_csv(OUTPUT_DIR / "outcome_summary_by_arm.csv", index=False)

    # Segment-level outcome summaries
    for seg_col in ["churn_decile", "engagement_level", "plan_type", "risk_group"]:
        tbl = outcome_summary_by_arm_segment(df, seg_col)
        tbl.to_csv(OUTPUT_DIR / f"outcome_by_arm_{seg_col}.csv", index=False)

    print()
    return {
        "counts":       counts,
        "baseline":     baseline,
        "balance":      balance,
        "contamination": contamination,
        "outcome_summary": outcome_summ,
    }
