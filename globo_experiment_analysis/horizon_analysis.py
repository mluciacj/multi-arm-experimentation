"""
horizon_analysis.py
-------------------
Compare treatment effects at 30 days vs 90 days.

Key questions:
  1. Does a treatment that reduces churn at 30d still show retention at 90d?
  2. Which treatments are economically durable vs short-lived?
  3. For discount_offer specifically: strong short-term retention may mask
     poor 90d economics because the incentive cost is realized in the early
     window while subscribers may still churn at 90d.

Outputs:
  - Side-by-side treatment effect table at 30d and 90d
  - "Durability score" = ratio of 90d effect to 30d effect
  - Identification of treatments with strong short-term but weak long-term effects
  - Segment-level horizon comparison for the three named segments
"""

import numpy as np
import pandas as pd

from config import (
    CONTROL_ARM, TREATMENT_ARMS, PRIMARY_OUTCOME,
    BONFERRONI_ARMS, HORIZON_COMPARE_PATH, OUTPUT_DIR, MIN_CELL_SIZE,
)
from statistical_testing import proportion_test_vs_control


# ---------------------------------------------------------------------------
# Arm-level horizon comparison
# ---------------------------------------------------------------------------

def arm_horizon_comparison(df: pd.DataFrame) -> pd.DataFrame:
    """
    For each treatment arm, compare:
      - churn_30d_flag  difference vs control
      - churn_90d_flag  difference vs control
      - realized_margin_30d difference vs control
      - realized_margin_90d difference vs control

    Returns a wide-format table.
    """
    ctrl = df[df["assigned_arm"] == CONTROL_ARM]
    n_ctrl = len(ctrl)

    rows = []
    for arm in TREATMENT_ARMS:
        trt = df[df["assigned_arm"] == arm]
        n_trt = len(trt)

        if n_trt == 0:
            continue

        # 30d churn
        stat30 = proportion_test_vs_control(
            n_ctrl, int(ctrl["churn_30d_flag"].sum()),
            n_trt,  int(trt["churn_30d_flag"].sum()),
            bonferroni_k=BONFERRONI_ARMS,
        )

        # 90d churn
        stat90 = proportion_test_vs_control(
            n_ctrl, int(ctrl["churn_90d_flag"].sum()),
            n_trt,  int(trt["churn_90d_flag"].sum()),
            bonferroni_k=BONFERRONI_ARMS,
        )

        # Margin
        margin_diff_30d = trt["realized_margin_30d"].mean() - ctrl["realized_margin_30d"].mean()
        margin_diff_90d = trt["realized_margin_90d"].mean() - ctrl["realized_margin_90d"].mean()

        # Durability: if 30d effect is negative (lower churn = good), check if 90d is also
        effect_30d = stat30.get("abs_diff", np.nan)
        effect_90d = stat90.get("abs_diff", np.nan)

        if not np.isnan(effect_30d) and effect_30d != 0 and not np.isnan(effect_90d):
            durability = effect_90d / effect_30d  # ratio; <1 means 90d effect is weaker
        else:
            durability = np.nan

        # Identify the discount economic erosion pattern:
        # churn helps at 30d but margin is worse because incentive cost
        short_term_strong = (
            stat30.get("significant", False) and effect_30d < 0
        )
        long_term_weak_margin = margin_diff_90d < margin_diff_30d * 0.7  # margin deteriorates

        rows.append({
            "arm":                 arm,
            "n":                   n_trt,
            # 30d
            "churn_rate_ctrl_30d":  stat30["p_control"],
            "churn_rate_trt_30d":   stat30["p_treatment"],
            "churn_diff_30d":       effect_30d,
            "p_value_30d":          stat30.get("p_value", np.nan),
            "significant_30d":      stat30.get("significant_bonferroni", False),
            "margin_diff_30d":      margin_diff_30d,
            # 90d
            "churn_rate_ctrl_90d":  stat90["p_control"],
            "churn_rate_trt_90d":   stat90["p_treatment"],
            "churn_diff_90d":       effect_90d,
            "p_value_90d":          stat90.get("p_value", np.nan),
            "significant_90d":      stat90.get("significant_bonferroni", False),
            "margin_diff_90d":      margin_diff_90d,
            # Derived
            "durability_ratio":     durability,
            "short_strong_long_weak": short_term_strong and long_term_weak_margin,
            "margin_erodes_at_90d": margin_diff_90d < 0 and margin_diff_30d > 0,
        })

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Segment-level horizon comparison
# ---------------------------------------------------------------------------

def segment_horizon_comparison(
    df: pd.DataFrame,
    segment_col: str,
) -> pd.DataFrame:
    """
    For each segment value x arm, compare 30d and 90d churn rates vs control.
    """
    rows = []
    for seg_val, seg_df in df.groupby(segment_col):
        ctrl = seg_df[seg_df["assigned_arm"] == CONTROL_ARM]
        if len(ctrl) < MIN_CELL_SIZE:
            continue

        churn_ctrl_30d = ctrl["churn_30d_flag"].mean()
        churn_ctrl_90d = ctrl["churn_90d_flag"].mean()
        margin_ctrl_30d = ctrl["realized_margin_30d"].mean()
        margin_ctrl_90d = ctrl["realized_margin_90d"].mean()

        for arm in TREATMENT_ARMS:
            trt = seg_df[seg_df["assigned_arm"] == arm]
            if len(trt) < MIN_CELL_SIZE:
                continue

            churn_trt_30d  = trt["churn_30d_flag"].mean()
            churn_trt_90d  = trt["churn_90d_flag"].mean()
            margin_trt_30d = trt["realized_margin_30d"].mean()
            margin_trt_90d = trt["realized_margin_90d"].mean()

            d30 = churn_trt_30d - churn_ctrl_30d
            d90 = churn_trt_90d - churn_ctrl_90d
            dur = d90 / d30 if d30 != 0 else np.nan

            rows.append({
                "segment_col":   segment_col,
                "segment_value": seg_val,
                "arm":           arm,
                "n_control":     len(ctrl),
                "n_treatment":   len(trt),
                "churn_diff_30d": d30,
                "churn_diff_90d": d90,
                "margin_diff_30d": margin_trt_30d - margin_ctrl_30d,
                "margin_diff_90d": margin_trt_90d - margin_ctrl_90d,
                "durability_ratio": dur,
                "sparse": len(ctrl) < MIN_CELL_SIZE or len(trt) < MIN_CELL_SIZE,
            })

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Named microsegment horizon comparison
# ---------------------------------------------------------------------------

def microsegment_horizon_comparison(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compare 30d vs 90d effects for the three named micro-segments.
    """
    segments = {
        "High-Risk + Low-Eng + Basic": (
            (df["risk_group"] == "high") &
            (df["engagement_level"] == "low") &
            (df["plan_type"] == "basic")
        ),
        "Mid-Risk + Engaged + Premium": (
            (df["risk_group"] == "mid") &
            (df["engagement_level"].isin(["medium", "high"])) &
            (df["plan_type"] == "premium")
        ),
        "Low-Risk + High-Eng + Premium": (
            (df["risk_group"] == "low") &
            (df["engagement_level"] == "high") &
            (df["plan_type"] == "premium")
        ),
    }

    all_rows = []
    for seg_name, mask in segments.items():
        seg_df = df[mask].copy()
        horizon = arm_horizon_comparison(seg_df)
        horizon["micro_segment"] = seg_name
        all_rows.append(horizon)

    if not all_rows:
        return pd.DataFrame()
    return pd.concat(all_rows, ignore_index=True)


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

def run_horizon_analysis(df: pd.DataFrame) -> dict:
    """Run all horizon analyses and return results dict."""
    print("\n=== Horizon analysis (30d vs 90d) ===")

    overall_horizon = arm_horizon_comparison(df)
    overall_horizon.to_csv(HORIZON_COMPARE_PATH, index=False)
    print(f"  Overall horizon comparison:\n"
          f"{overall_horizon[['arm','churn_diff_30d','churn_diff_90d','margin_diff_30d','margin_diff_90d','durability_ratio']].to_string(index=False)}")

    # Flag patterns of interest
    for _, row in overall_horizon.iterrows():
        if row.get("short_strong_long_weak"):
            print(f"\n  [PATTERN] {row['arm']}: Strong short-term churn effect "
                  f"but economically weaker at 90d (durability={row['durability_ratio']:.2f})")

    # Segment-level
    for seg_col in ["risk_group", "engagement_level", "plan_type"]:
        sh = segment_horizon_comparison(df, seg_col)
        sh.to_csv(OUTPUT_DIR / f"horizon_by_{seg_col}.csv", index=False)

    # Microsegment
    micro_horizon = microsegment_horizon_comparison(df)
    if not micro_horizon.empty:
        micro_horizon.to_csv(OUTPUT_DIR / "horizon_microsegments.csv", index=False)

    print()
    return {
        "overall":        overall_horizon,
        "micro_horizon":  micro_horizon,
    }
