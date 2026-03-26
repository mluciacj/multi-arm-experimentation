"""
business_impact.py
------------------
Translate statistical churn differences into business-significant metrics:

  1. Incremental retained customers by arm vs control
  2. Incremental retained margin (30d and 90d) by arm
  3. Economic break-even: at what churn reduction does a treatment pay for itself?
  4. Identify segments where:
     - Statistically positive churn results are economically weak (discount cost erodes margin)
     - No treatment may be the best decision (low effect + low base risk)
  5. Segment-level business impact for the three named micro-segments

Key concept:
  "Business significance" = the treatment improves churn AND the economic gain
  exceeds the cost of the intervention. For discount_offer, the cost is embedded
  in reduced realized_margin_30d vs control. For email and personalized_reco,
  the marginal cost is low so the benefit analysis is simpler.
"""

import numpy as np
import pandas as pd

from config import (
    CONTROL_ARM, TREATMENT_ARMS, ALL_ARMS, PRIMARY_OUTCOME,
    BUSINESS_IMPACT_PATH, OUTPUT_DIR, MIN_CELL_SIZE,
)
from statistical_testing import proportion_test_vs_control


# ---------------------------------------------------------------------------
# Assumed intervention costs (illustrative; can be adjusted)
# ---------------------------------------------------------------------------
INTERVENTION_COSTS = {
    "email_marketing":   0.10,  # R$ per customer (very low)
    "discount_offer":    0.00,  # Cost already embedded in realized_margin
    "personalized_reco": 0.50,  # R$ per customer (recommendation engine cost)
}


# ---------------------------------------------------------------------------
# 1. Overall incremental business impact
# ---------------------------------------------------------------------------

def overall_business_impact(df: pd.DataFrame) -> pd.DataFrame:
    """
    For each treatment arm, compute:
      - n enrolled
      - absolute churn rate difference vs control
      - incremental customers retained (count)
      - incremental margin 30d vs control (per customer and total)
      - incremental margin 90d vs control (per customer and total)
      - net margin after intervention cost
      - ROI flag: whether margin gain > intervention cost
    """
    ctrl = df[df["assigned_arm"] == CONTROL_ARM]
    n_ctrl = len(ctrl)
    churn_ctrl_30d  = ctrl["churn_30d_flag"].mean()
    margin_ctrl_30d = ctrl["realized_margin_30d"].mean()
    margin_ctrl_90d = ctrl["realized_margin_90d"].mean()

    rows = []
    for arm in TREATMENT_ARMS:
        trt = df[df["assigned_arm"] == arm]
        n_trt = len(trt)

        if n_trt == 0:
            continue

        churn_trt_30d  = trt["churn_30d_flag"].mean()
        margin_trt_30d = trt["realized_margin_30d"].mean()
        margin_trt_90d = trt["realized_margin_90d"].mean()

        abs_churn_diff_30d = churn_trt_30d - churn_ctrl_30d
        incremental_retained = -abs_churn_diff_30d * n_trt  # positive = more retained
        abs_margin_diff_30d  = margin_trt_30d - margin_ctrl_30d
        abs_margin_diff_90d  = margin_trt_90d - margin_ctrl_90d

        total_incr_margin_30d = abs_margin_diff_30d * n_trt
        total_incr_margin_90d = abs_margin_diff_90d * n_trt

        intervention_cost = INTERVENTION_COSTS.get(arm, 0) * n_trt
        net_margin_30d = total_incr_margin_30d - intervention_cost

        # Statistical test for churn difference
        stat = proportion_test_vs_control(
            n_ctrl, int(ctrl["churn_30d_flag"].sum()),
            n_trt,  int(trt["churn_30d_flag"].sum()),
            bonferroni_k=3,
        )

        rows.append({
            "arm":                      arm,
            "n_enrolled":               n_trt,
            "churn_rate_30d_control":   churn_ctrl_30d,
            "churn_rate_30d_treatment": churn_trt_30d,
            "abs_churn_diff_30d":       abs_churn_diff_30d,
            "incremental_retained_30d": incremental_retained,
            "margin_per_customer_30d_ctrl": margin_ctrl_30d,
            "margin_per_customer_30d_trt":  margin_trt_30d,
            "margin_diff_per_customer_30d": abs_margin_diff_30d,
            "total_incr_margin_30d":    total_incr_margin_30d,
            "total_incr_margin_90d":    total_incr_margin_90d,
            "intervention_cost_total":  intervention_cost,
            "net_margin_30d":           net_margin_30d,
            "churn_stat_significant":   stat.get("significant_bonferroni", False),
            "churn_p_value":            stat.get("p_value", np.nan),
            "economically_significant": (
                net_margin_30d > 0 and incremental_retained > 0
            ),
        })

    out = pd.DataFrame(rows)
    out.to_csv(BUSINESS_IMPACT_PATH, index=False)
    print(f"    Overall business impact saved -> {BUSINESS_IMPACT_PATH}")
    return out


# ---------------------------------------------------------------------------
# 2. Segment-level business impact
# ---------------------------------------------------------------------------

def segment_business_impact(
    df: pd.DataFrame,
    segment_col: str,
) -> pd.DataFrame:
    """
    For each (segment_col value x arm), compute incremental retained customers
    and incremental margin vs control within the segment.
    """
    rows = []
    for seg_val, seg_df in df.groupby(segment_col):
        ctrl_seg  = seg_df[seg_df["assigned_arm"] == CONTROL_ARM]
        n_ctrl    = len(ctrl_seg)
        if n_ctrl < MIN_CELL_SIZE:
            continue
        churn_ctrl  = ctrl_seg["churn_30d_flag"].mean()
        margin_ctrl_30d = ctrl_seg["realized_margin_30d"].mean()
        margin_ctrl_90d = ctrl_seg["realized_margin_90d"].mean()

        for arm in TREATMENT_ARMS:
            trt_seg = seg_df[seg_df["assigned_arm"] == arm]
            n_trt   = len(trt_seg)
            if n_trt < MIN_CELL_SIZE:
                continue
            churn_trt       = trt_seg["churn_30d_flag"].mean()
            margin_trt_30d  = trt_seg["realized_margin_30d"].mean()
            margin_trt_90d  = trt_seg["realized_margin_90d"].mean()
            incr_retained   = -(churn_trt - churn_ctrl) * n_trt
            incr_margin_30d = (margin_trt_30d - margin_ctrl_30d) * n_trt
            incr_margin_90d = (margin_trt_90d - margin_ctrl_90d) * n_trt

            rows.append({
                "segment_col":          segment_col,
                "segment_value":        seg_val,
                "arm":                  arm,
                "n_control":            n_ctrl,
                "n_treatment":          n_trt,
                "churn_rate_ctrl":      churn_ctrl,
                "churn_rate_trt":       churn_trt,
                "abs_churn_diff":       churn_trt - churn_ctrl,
                "incr_retained":        incr_retained,
                "margin_diff_per_cust_30d": margin_trt_30d - margin_ctrl_30d,
                "total_incr_margin_30d":    incr_margin_30d,
                "total_incr_margin_90d":    incr_margin_90d,
                "positive_retention":   incr_retained > 0,
                "positive_margin_30d":  incr_margin_30d > 0,
                "economically_weak_discount": (
                    arm == "discount_offer" and
                    incr_retained > 0 and
                    incr_margin_30d <= 0
                ),
            })

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 3. No-treatment recommendation check
# ---------------------------------------------------------------------------

def no_treatment_recommendation(df: pd.DataFrame) -> pd.DataFrame:
    """
    Identify segments where no treatment is likely the best policy:
      - Churn rate in control is already low (< 15%)
      - No arm shows statistically significant improvement
      - Or all incremental margins are negative
    """
    rows = []
    for (risk, eng, plan), sub in df.groupby(
        ["risk_group", "engagement_level", "plan_type"]
    ):
        ctrl = sub[sub["assigned_arm"] == CONTROL_ARM]
        if len(ctrl) < MIN_CELL_SIZE:
            continue

        ctrl_churn = ctrl["churn_30d_flag"].mean()
        best_arm = None
        best_incr = 0.0

        for arm in TREATMENT_ARMS:
            trt = sub[sub["assigned_arm"] == arm]
            if len(trt) < MIN_CELL_SIZE:
                continue
            incr = -(trt["churn_30d_flag"].mean() - ctrl_churn) * len(trt)
            if incr > best_incr:
                best_incr = incr
                best_arm  = arm

        rows.append({
            "risk_group":       risk,
            "engagement_level": eng,
            "plan_type":        plan,
            "n_control":        len(ctrl),
            "churn_rate_ctrl":  ctrl_churn,
            "best_arm":         best_arm if best_arm else "no_treatment",
            "best_incr_retained": best_incr,
            "recommend_no_treatment": (
                ctrl_churn < 0.15 or best_incr < 1.0
            ),
        })

    out = pd.DataFrame(rows)
    out.to_csv(OUTPUT_DIR / "no_treatment_recommendation.csv", index=False)
    return out


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

def run_business_impact_analysis(df: pd.DataFrame) -> dict:
    """Run all business impact analyses and return results dict."""
    print("\n=== Business impact analysis ===")

    overall = overall_business_impact(df)
    print(f"\n  Overall business impact:\n{overall[['arm','incremental_retained_30d','total_incr_margin_30d','total_incr_margin_90d','economically_significant']].to_string(index=False)}")

    seg_risk = segment_business_impact(df, "risk_group")
    seg_risk.to_csv(OUTPUT_DIR / "business_impact_by_risk.csv", index=False)

    seg_eng = segment_business_impact(df, "engagement_level")
    seg_eng.to_csv(OUTPUT_DIR / "business_impact_by_engagement.csv", index=False)

    seg_plan = segment_business_impact(df, "plan_type")
    seg_plan.to_csv(OUTPUT_DIR / "business_impact_by_plan.csv", index=False)

    no_treatment = no_treatment_recommendation(df)
    n_no_treat = no_treatment["recommend_no_treatment"].sum()
    print(f"  Segments where no treatment is likely best: {n_no_treat}")

    print()
    return {
        "overall":       overall,
        "by_risk":       seg_risk,
        "by_engagement": seg_eng,
        "by_plan":       seg_plan,
        "no_treatment":  no_treatment,
    }
