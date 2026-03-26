"""
experiment_analysis.py
----------------------
Core experimental analysis:
  1. Overall arm comparisons vs control (all outcomes)
  2. Segment-level comparisons by churn_decile, engagement_level, plan_type
  3. Named micro-segment comparisons
  4. Clear labeling: PRIMARY vs EXPLORATORY

Important design notes:
  - Treatment effects are estimated within strata to avoid confounding by
    the stratification variables
  - Subgroup comparisons are EXPLORATORY -- no multiplicity adjustment
    beyond the Bonferroni correction for the number of arms
  - Sparse cell warnings are emitted (n < MIN_CELL_SIZE per arm per stratum)
  - We compare churn RATES (not customers counts) as the estimand
"""

import numpy as np
import pandas as pd
from typing import List

from config import (
    CONTROL_ARM, TREATMENT_ARMS, ALL_ARMS,
    PRIMARY_OUTCOME, SECONDARY_OUTCOMES, ALL_OUTCOMES,
    STRAT_VARS, MIN_CELL_SIZE, BONFERRONI_ARMS,
    OVERALL_RESULTS_PATH, SEGMENT_RESULTS_PATH, MICROSEG_RESULTS_PATH,
    OUTPUT_DIR,
)
from statistical_testing import run_arm_comparisons, proportion_test_vs_control


# ---------------------------------------------------------------------------
# 1. Overall arm comparisons
# ---------------------------------------------------------------------------

def overall_arm_comparisons(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compare each treatment arm vs control for all outcomes.
    This is the PRIMARY analysis for churn_30d_flag.
    All other outcomes are SECONDARY (pre-specified) or EXPLORATORY.
    """
    print("  [PRIMARY] Overall arm comparisons vs control")
    all_results = []

    for outcome in ALL_OUTCOMES:
        if outcome not in df.columns:
            continue
        results = run_arm_comparisons(
            df, outcome_col=outcome, label="overall", bonferroni_k=BONFERRONI_ARMS
        )
        all_results.append(results)

    out = pd.concat(all_results, ignore_index=True)
    out["analysis_type"] = "primary"
    out.loc[out["outcome"] != PRIMARY_OUTCOME, "analysis_type"] = "secondary"
    out.to_csv(OVERALL_RESULTS_PATH, index=False)
    print(f"    Saved -> {OVERALL_RESULTS_PATH}")
    return out


# ---------------------------------------------------------------------------
# 2. Segment-level analysis (by individual strat variables)
# ---------------------------------------------------------------------------

def segment_arm_comparisons(
    df: pd.DataFrame,
    segment_col: str,
    outcome: str = PRIMARY_OUTCOME,
) -> pd.DataFrame:
    """
    For each value of segment_col, run treatment vs control comparison.
    These are EXPLORATORY subgroup analyses.
    """
    rows = []
    for seg_val, seg_df in df.groupby(segment_col):
        ctrl = seg_df[seg_df["assigned_arm"] == CONTROL_ARM]

        for arm in TREATMENT_ARMS:
            trt = seg_df[seg_df["assigned_arm"] == arm]

            if trt.empty:
                continue

            unique_vals = df[outcome].dropna().unique()
            is_binary   = set(unique_vals).issubset({0, 1})

            if is_binary:
                res = proportion_test_vs_control(
                    n_control=len(ctrl),
                    success_control=int(ctrl[outcome].sum()),
                    n_treatment=len(trt),
                    success_treatment=int(trt[outcome].sum()),
                    bonferroni_k=1,  # exploratory: no correction
                )
            else:
                # For continuous outcomes just report means and skip
                res = {
                    "n_control": len(ctrl),
                    "n_treatment": len(trt),
                    "p_control":   ctrl[outcome].mean(),
                    "p_treatment": trt[outcome].mean(),
                    "abs_diff":    trt[outcome].mean() - ctrl[outcome].mean(),
                    "p_value":     np.nan,
                    "significant": False,
                    "sparse_warning": (
                        len(ctrl) < MIN_CELL_SIZE or len(trt) < MIN_CELL_SIZE
                    ),
                }

            row = {
                "segment_col":   segment_col,
                "segment_value": seg_val,
                "arm":           arm,
                "outcome":       outcome,
                "analysis_type": "exploratory",
                **res,
            }
            rows.append(row)

    return pd.DataFrame(rows)


def run_all_segment_comparisons(df: pd.DataFrame) -> pd.DataFrame:
    """Run segment comparisons for all strat vars and save."""
    print("  [EXPLORATORY] Segment-level arm comparisons")
    all_segs = []

    for seg_col in STRAT_VARS + ["risk_group"]:
        if seg_col not in df.columns:
            continue
        for outcome in [PRIMARY_OUTCOME, "churn_90d_flag", "realized_margin_30d"]:
            if outcome not in df.columns:
                continue
            seg_df = segment_arm_comparisons(df, seg_col, outcome)
            all_segs.append(seg_df)

    out = pd.concat(all_segs, ignore_index=True)
    out.to_csv(SEGMENT_RESULTS_PATH, index=False)
    print(f"    Saved -> {SEGMENT_RESULTS_PATH}")
    return out


# ---------------------------------------------------------------------------
# 3. Named micro-segment comparisons
# ---------------------------------------------------------------------------

def microsegment_comparison(
    df: pd.DataFrame,
    segment_name: str,
    filter_mask: pd.Series,
    label: str,
    outcomes: List[str] = None,
) -> pd.DataFrame:
    """
    Run arm comparisons within a named micro-segment.
    Returns a DataFrame with results for each arm x outcome.
    """
    seg_df = df[filter_mask].copy()
    if outcomes is None:
        outcomes = ALL_OUTCOMES

    rows = []
    ctrl = seg_df[seg_df["assigned_arm"] == CONTROL_ARM]

    # Warn if sparse
    n_ctrl = len(ctrl)
    if n_ctrl < MIN_CELL_SIZE:
        print(f"    [SPARSE CELL WARNING] {label} control n={n_ctrl}")

    for arm in TREATMENT_ARMS:
        trt = seg_df[seg_df["assigned_arm"] == arm]
        n_trt = len(trt)
        if n_trt < MIN_CELL_SIZE:
            print(f"    [SPARSE CELL WARNING] {label} | {arm} n={n_trt}")

        for outcome in outcomes:
            if outcome not in df.columns:
                continue
            unique_vals = df[outcome].dropna().unique()
            is_binary   = set(unique_vals).issubset({0, 1})

            if is_binary:
                res = proportion_test_vs_control(
                    n_control=len(ctrl),
                    success_control=int(ctrl[outcome].sum()),
                    n_treatment=len(trt),
                    success_treatment=int(trt[outcome].sum()),
                    bonferroni_k=1,
                )
            else:
                res = {
                    "n_control": len(ctrl),
                    "n_treatment": len(trt),
                    "p_control":   ctrl[outcome].mean() if len(ctrl) else np.nan,
                    "p_treatment": trt[outcome].mean()  if len(trt)  else np.nan,
                    "abs_diff":    (
                        (trt[outcome].mean() - ctrl[outcome].mean())
                        if len(ctrl) and len(trt) else np.nan
                    ),
                    "p_value":     np.nan,
                    "significant": False,
                    "sparse_warning": (
                        len(ctrl) < MIN_CELL_SIZE or len(trt) < MIN_CELL_SIZE
                    ),
                }

            rows.append({
                "micro_segment": segment_name,
                "label":         label,
                "arm":           arm,
                "outcome":       outcome,
                "analysis_type": "exploratory",
                "n_segment_total": len(seg_df),
                **res,
            })

    return pd.DataFrame(rows)


def run_microsegment_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """Run the three named micro-segment comparisons and save."""
    print("  [EXPLORATORY] Named micro-segment arm comparisons")
    results = []

    # Segment 1: High-risk + low-engagement + basic
    mask1 = (
        (df["risk_group"] == "high") &
        (df["engagement_level"] == "low") &
        (df["plan_type"] == "basic")
    )
    res1 = microsegment_comparison(
        df, "high_risk_low_eng_basic", mask1,
        "High-Risk + Low-Eng + Basic"
    )
    results.append(res1)

    # Segment 2: Mid-risk + engaged (medium or high) + premium
    mask2 = (
        (df["risk_group"] == "mid") &
        (df["engagement_level"].isin(["medium", "high"])) &
        (df["plan_type"] == "premium")
    )
    res2 = microsegment_comparison(
        df, "mid_risk_engaged_premium", mask2,
        "Mid-Risk + Engaged + Premium"
    )
    results.append(res2)

    # Segment 3: Low-risk + high-engagement + premium
    mask3 = (
        (df["risk_group"] == "low") &
        (df["engagement_level"] == "high") &
        (df["plan_type"] == "premium")
    )
    res3 = microsegment_comparison(
        df, "low_risk_high_eng_premium", mask3,
        "Low-Risk + High-Eng + Premium"
    )
    results.append(res3)

    out = pd.concat(results, ignore_index=True)
    out.to_csv(MICROSEG_RESULTS_PATH, index=False)
    print(f"    Saved -> {MICROSEG_RESULTS_PATH}")
    return out


# ---------------------------------------------------------------------------
# 4. Summarise significant findings
# ---------------------------------------------------------------------------

def summarise_findings(overall: pd.DataFrame, segment: pd.DataFrame) -> str:
    """
    Return a short text summary of statistically significant findings.
    """
    lines = ["=== Key statistical findings ===\n"]

    # Overall primary outcome
    primary = overall[
        (overall["outcome"] == PRIMARY_OUTCOME) &
        (overall["analysis_type"] == "primary")
    ]
    lines.append("PRIMARY OUTCOME (churn_30d_flag) -- overall:")
    for _, row in primary.iterrows():
        direction = "lower" if row.get("abs_diff", 0) < 0 else "higher"
        sig_tag = "**SIGNIFICANT**" if row.get("significant_bonferroni") else "(not significant)"
        lines.append(
            f"  {row['arm']:25s}: diff={row.get('abs_diff', np.nan):+.3f} "
            f"({direction}), p={row.get('p_value', np.nan):.4f} {sig_tag}"
        )
    lines.append("")

    # Segment findings
    sig_segs = segment[
        (segment["outcome"] == PRIMARY_OUTCOME) &
        (segment["significant"] == True)
    ]
    if len(sig_segs):
        lines.append("EXPLORATORY SEGMENTS with significant effects:")
        for _, row in sig_segs.iterrows():
            lines.append(
                f"  {row['segment_col']}={row['segment_value']} | "
                f"{row['arm']:25s}: diff={row.get('abs_diff', np.nan):+.3f}, "
                f"p={row.get('p_value', np.nan):.4f}"
            )

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

def run_experiment_analysis(df: pd.DataFrame) -> dict:
    """Run all experiment analyses and return results dict."""
    print("\n=== Core experiment analysis ===")
    overall  = overall_arm_comparisons(df)
    segments = run_all_segment_comparisons(df)
    microseg = run_microsegment_analysis(df)
    summary  = summarise_findings(overall, segments)
    print(summary)
    print()
    return {
        "overall":   overall,
        "segments":  segments,
        "microseg":  microseg,
        "summary":   summary,
    }
