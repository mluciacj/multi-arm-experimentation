"""
contamination_analysis.py
-------------------------
Sensitivity analysis: how do results change when contaminated customers
(those who also received another campaign during the 30d post-assignment window)
are excluded?

Outputs:
  - Main results vs clean-only results side-by-side
  - Contamination rate by arm
  - Whether contamination materially changes any conclusions
  - Campaign-type breakdown of contamination

Key nuance:
  Contamination biases naive intent-to-treat estimates in an ambiguous direction:
  - If other campaigns helped retention, they inflate the control arm's
    apparent performance (attenuating treatment effects)
  - If other campaigns increased engagement, they may inflate treatment arm
    outcomes
  - We cannot determine direction without knowing which arm received which
    campaign type; we only report sensitivity
"""

import numpy as np
import pandas as pd
from typing import Tuple

from config import (
    CONTROL_ARM, TREATMENT_ARMS, PRIMARY_OUTCOME,
    SECONDARY_OUTCOMES, BONFERRONI_ARMS,
    CONTAMINATION_COMPARE_PATH, OUTPUT_DIR, MIN_CELL_SIZE,
)
from statistical_testing import run_arm_comparisons, proportion_test_vs_control
from cohort_builder import split_clean_contaminated


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _arm_comparison_summary(df: pd.DataFrame, label: str) -> pd.DataFrame:
    """
    Run overall arm comparisons for primary outcome and return with a label.
    """
    results = run_arm_comparisons(
        df, outcome_col=PRIMARY_OUTCOME,
        label=label, bonferroni_k=BONFERRONI_ARMS,
    )
    results["sample"] = label
    return results


def _margin_summary(df: pd.DataFrame, label: str) -> pd.DataFrame:
    """Mean margin by arm for a given sample."""
    tbl = (
        df.groupby("assigned_arm")
        .agg(
            n=("customer_id", "count"),
            churn_30d=(PRIMARY_OUTCOME, "mean"),
            churn_90d=("churn_90d_flag", "mean"),
            margin_30d=("realized_margin_30d", "mean"),
            margin_90d=("realized_margin_90d", "mean"),
        )
        .reset_index()
    )
    tbl["sample"] = label
    return tbl


# ---------------------------------------------------------------------------
# Main sensitivity comparison
# ---------------------------------------------------------------------------

def run_contamination_sensitivity(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compare main results (all customers) vs clean sample (no other campaigns).

    Returns:
        comparison_df  : stacked table with columns for both samples
        delta_df       : how much estimates shift when contamination is removed
    """
    clean, contaminated = split_clean_contaminated(df)

    n_total = len(df)
    n_clean = len(clean)
    n_cont  = len(contaminated)
    print(f"  Total: {n_total:,}  |  Clean: {n_clean:,}  |  Contaminated: {n_cont:,} "
          f"({n_cont / n_total:.1%})")

    # Arm-level results for both samples
    all_results   = _arm_comparison_summary(df,    "all_users")
    clean_results = _arm_comparison_summary(clean, "clean_only")

    comparison = pd.concat([all_results, clean_results], ignore_index=True)

    # Compute shift in estimate
    all_pivot   = all_results.set_index("arm")[["abs_diff", "p_value", "significant_bonferroni"]]
    clean_pivot = clean_results.set_index("arm")[["abs_diff", "p_value", "significant_bonferroni"]]

    delta = (clean_pivot["abs_diff"] - all_pivot["abs_diff"]).reset_index()
    delta.columns = ["arm", "estimate_shift"]
    delta["conclusion_changed"] = (
        all_pivot["significant_bonferroni"].values !=
        clean_pivot["significant_bonferroni"].values
    )
    delta["abs_diff_all"]   = all_pivot["abs_diff"].values
    delta["abs_diff_clean"] = clean_pivot["abs_diff"].values
    delta["p_value_all"]    = all_pivot["p_value"].values
    delta["p_value_clean"]  = clean_pivot["p_value"].values

    return comparison, delta


def contamination_by_campaign_type_and_arm(
    df: pd.DataFrame, other_campaigns: pd.DataFrame
) -> pd.DataFrame:
    """
    Cross-tabulate contamination exposures by:
      assigned_arm x campaign_type x channel
    """
    contaminated_ids = df[df["overlap_campaign_flag_30d"] == 1][
        ["customer_id", "assigned_arm"]
    ]
    merged = other_campaigns.merge(contaminated_ids, on="customer_id", how="inner")

    tbl = (
        merged.groupby(["assigned_arm", "campaign_type", "channel"])
        .size()
        .reset_index(name="n_exposures")
    )

    # Also compute share per arm
    arm_totals = contaminated_ids.groupby("assigned_arm").size().reset_index(name="n_contaminated")
    tbl = tbl.merge(arm_totals, on="assigned_arm", how="left")
    tbl["share_of_arm_contaminated"] = tbl["n_exposures"] / tbl["n_contaminated"]

    return tbl.sort_values(["assigned_arm", "campaign_type"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Segment-level contamination check
# ---------------------------------------------------------------------------

def segment_contamination_check(df: pd.DataFrame) -> pd.DataFrame:
    """
    Check whether contamination rates differ significantly across arms
    within each stratum. High contamination in treatment arms (vs control)
    could bias results upward or downward.
    """
    clean, _ = split_clean_contaminated(df)
    rows = []
    for seg_col in ["risk_group", "engagement_level", "plan_type"]:
        for seg_val, sub in df.groupby(seg_col):
            ctrl_cont = sub.loc[
                sub["assigned_arm"] == CONTROL_ARM, "overlap_campaign_flag_30d"
            ].mean()
            for arm in TREATMENT_ARMS:
                trt = sub[sub["assigned_arm"] == arm]
                if len(trt) < MIN_CELL_SIZE:
                    continue
                trt_cont = trt["overlap_campaign_flag_30d"].mean()
                rows.append({
                    "segment_col":        seg_col,
                    "segment_value":      seg_val,
                    "arm":                arm,
                    "contamination_ctrl": ctrl_cont,
                    "contamination_trt":  trt_cont,
                    "diff":               trt_cont - ctrl_cont,
                    "differential_contamination": abs(trt_cont - ctrl_cont) > 0.05,
                })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

def run_contamination_analysis(
    df: pd.DataFrame, other_campaigns: pd.DataFrame
) -> dict:
    """Run all contamination analyses and return results dict."""
    print("\n=== Contamination / sensitivity analysis ===")

    comparison, delta = run_contamination_sensitivity(df)
    comparison.to_csv(CONTAMINATION_COMPARE_PATH, index=False)
    print(f"  Contamination sensitivity saved -> {CONTAMINATION_COMPARE_PATH}")

    print(f"\n  Estimate shift when removing contaminated users:")
    print(delta[["arm", "abs_diff_all", "abs_diff_clean", "estimate_shift", "conclusion_changed"]].to_string(index=False))

    if delta["conclusion_changed"].any():
        changed = delta.loc[delta["conclusion_changed"], "arm"].tolist()
        print(f"\n  [WARN] Conclusion changed for arms: {changed}")
        print("  Contamination materially affects interpretation — report both results.")
    else:
        print("\n  Contamination does NOT materially change statistical conclusions.")

    # Campaign-type breakdown
    camp_breakdown = contamination_by_campaign_type_and_arm(df, other_campaigns)
    camp_breakdown.to_csv(OUTPUT_DIR / "contamination_campaign_breakdown.csv", index=False)

    # Segment-level differential contamination
    seg_cont = segment_contamination_check(df)
    seg_cont.to_csv(OUTPUT_DIR / "contamination_by_segment.csv", index=False)
    diff_cont = seg_cont[seg_cont["differential_contamination"]]
    if len(diff_cont):
        print(f"\n  [WARN] Differential contamination >5pp in {len(diff_cont)} segment x arm cells")

    # Clean-sample margin comparison
    clean, _ = split_clean_contaminated(df)
    margin_all   = _margin_summary(df,    "all_users")
    margin_clean = _margin_summary(clean, "clean_only")
    margin_compare = pd.concat([margin_all, margin_clean], ignore_index=True)
    margin_compare.to_csv(OUTPUT_DIR / "margin_contamination_compare.csv", index=False)

    print()
    return {
        "comparison":      comparison,
        "delta":           delta,
        "camp_breakdown":  camp_breakdown,
        "seg_cont":        seg_cont,
        "margin_compare":  margin_compare,
    }
