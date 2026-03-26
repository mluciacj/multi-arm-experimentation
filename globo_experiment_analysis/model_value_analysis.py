"""
model_value_analysis.py
-----------------------
Analysis of whether the churn_decile (ML model score) adds incremental
targeting value beyond simpler business segmentation variables
(engagement_level + plan_type).

Key questions:
  1. Does treatment effect heterogeneity exist across churn_decile tiers?
  2. Does treatment effect heterogeneity exist across engagement_level x plan_type?
  3. After controlling for engagement_level and plan_type, does churn_decile
     explain additional outcome variance or alter targeting recommendations?

Methods:
  A. Regression Model A: outcome ~ arm + churn_decile
  B. Regression Model B: outcome ~ arm + engagement_level + plan_type
  C. Regression Model C: outcome ~ arm + churn_decile + engagement_level + plan_type
  D. Interaction model: adds arm x churn_decile interactions
  E. Interaction model: adds arm x engagement_level interactions
  F. Compare R² / AIC across models for parsimony

Caveats embedded in output:
  - churn_decile and engagement_level are correlated (high risk ≈ low engagement)
  - Interaction terms in correlated-regressor models need careful interpretation
  - Churn propensity ≠ treatment responsiveness (uplift ≠ risk score)
  - This analysis cannot prove causal value of the model in production;
    only an uplift model / counterfactual model can do that
"""

import numpy as np
import pandas as pd
from typing import Optional

from config import (
    CONTROL_ARM, TREATMENT_ARMS, ALL_ARMS, PRIMARY_OUTCOME,
    ALPHA, MODEL_VALUE_PATH, REGRESSION_RESULTS_PATH, OUTPUT_DIR,
    MIN_CELL_SIZE,
)
from statistical_testing import logistic_regression, ols_regression


# ---------------------------------------------------------------------------
# Helpers: dummy-encode categorical variables
# ---------------------------------------------------------------------------

def _encode_for_regression(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create dummy-encoded columns for arm, engagement_level, plan_type.
    Reference categories: arm=control, engagement=low, plan=basic.
    """
    enc = df.copy()

    # Arm dummies (reference = control)
    for arm in TREATMENT_ARMS:
        enc[f"arm_{arm}"] = (enc["assigned_arm"] == arm).astype(int)

    # Engagement dummies (reference = low)
    for lvl in ["medium", "high"]:
        enc[f"eng_{lvl}"] = (enc["engagement_level"] == lvl).astype(int)

    # Plan dummy (reference = basic)
    enc["plan_premium"] = (enc["plan_type"] == "premium").astype(int)

    # Churn decile as ordinal numeric (already 1-10)
    enc["decile_num"] = enc["churn_decile"].astype(float)

    return enc


def _arm_dummies() -> list:
    return [f"arm_{arm}" for arm in TREATMENT_ARMS]

def _engagement_dummies() -> list:
    return ["eng_medium", "eng_high"]

def _plan_dummies() -> list:
    return ["plan_premium"]


# ---------------------------------------------------------------------------
# Treatment effect heterogeneity by churn_decile
# ---------------------------------------------------------------------------

def heterogeneity_by_decile(df: pd.DataFrame) -> pd.DataFrame:
    """
    For each churn_decile value, estimate treatment vs control effect.
    This shows whether the churn model's risk tiers align with treatment responsiveness.
    """
    rows = []
    for decile in sorted(df["churn_decile"].unique()):
        sub = df[df["churn_decile"] == decile]
        ctrl = sub[sub["assigned_arm"] == CONTROL_ARM]
        for arm in TREATMENT_ARMS:
            trt = sub[sub["assigned_arm"] == arm]
            if len(ctrl) < MIN_CELL_SIZE or len(trt) < MIN_CELL_SIZE:
                sparse = True
            else:
                sparse = False
            p_ctrl = ctrl[PRIMARY_OUTCOME].mean() if len(ctrl) > 0 else np.nan
            p_trt  = trt[PRIMARY_OUTCOME].mean()  if len(trt)  > 0 else np.nan
            rows.append({
                "churn_decile": decile,
                "arm": arm,
                "n_control": len(ctrl),
                "n_treatment": len(trt),
                "churn_rate_control": p_ctrl,
                "churn_rate_treatment": p_trt,
                "abs_diff": p_trt - p_ctrl if not (np.isnan(p_ctrl) or np.isnan(p_trt)) else np.nan,
                "sparse_warning": sparse,
            })
    return pd.DataFrame(rows)


def heterogeneity_by_engagement_plan(df: pd.DataFrame) -> pd.DataFrame:
    """
    For each engagement_level x plan_type combination, estimate treatment effects.
    This is the 'simpler business segmentation' baseline.
    """
    rows = []
    for (eng, plan), sub in df.groupby(["engagement_level", "plan_type"]):
        ctrl = sub[sub["assigned_arm"] == CONTROL_ARM]
        for arm in TREATMENT_ARMS:
            trt = sub[sub["assigned_arm"] == arm]
            sparse = len(ctrl) < MIN_CELL_SIZE or len(trt) < MIN_CELL_SIZE
            p_ctrl = ctrl[PRIMARY_OUTCOME].mean() if len(ctrl) > 0 else np.nan
            p_trt  = trt[PRIMARY_OUTCOME].mean()  if len(trt)  > 0 else np.nan
            rows.append({
                "engagement_level": eng,
                "plan_type": plan,
                "segment": f"{eng} x {plan}",
                "arm": arm,
                "n_control":   len(ctrl),
                "n_treatment": len(trt),
                "churn_rate_control":   p_ctrl,
                "churn_rate_treatment": p_trt,
                "abs_diff": p_trt - p_ctrl if not (np.isnan(p_ctrl) or np.isnan(p_trt)) else np.nan,
                "sparse_warning": sparse,
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Regression models
# ---------------------------------------------------------------------------

def run_regression_models(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fit four logistic regression models for primary outcome and compare.

    Model A: outcome ~ arm_dummies + decile_num
    Model B: outcome ~ arm_dummies + engagement_dummies + plan_premium
    Model C: outcome ~ arm_dummies + decile_num + engagement_dummies + plan_premium
    Model D: outcome ~ arm_dummies + decile_num + eng + plan + arm x decile interactions

    Returns concatenated coefficient table with model label.
    """
    enc = _encode_for_regression(df)
    arm_cols = _arm_dummies()
    eng_cols = _engagement_dummies()
    pln_cols = _plan_dummies()

    results = []

    # Model A: arm + decile
    covA = arm_cols + ["decile_num"]
    rA = logistic_regression(enc, PRIMARY_OUTCOME, covA, label="A: arm + decile")
    if rA is not None:
        results.append(rA)

    # Model B: arm + engagement + plan
    covB = arm_cols + eng_cols + pln_cols
    rB = logistic_regression(enc, PRIMARY_OUTCOME, covB, label="B: arm + eng + plan")
    if rB is not None:
        results.append(rB)

    # Model C: arm + decile + engagement + plan
    covC = arm_cols + ["decile_num"] + eng_cols + pln_cols
    rC = logistic_regression(enc, PRIMARY_OUTCOME, covC, label="C: arm + decile + eng + plan")
    if rC is not None:
        results.append(rC)

    # Model D: arm + decile + eng + plan + arm x decile interactions
    for arm in TREATMENT_ARMS:
        enc[f"arm_{arm}_x_decile"] = enc[f"arm_{arm}"] * enc["decile_num"]
    arm_x_decile = [f"arm_{arm}_x_decile" for arm in TREATMENT_ARMS]
    covD = arm_cols + ["decile_num"] + eng_cols + pln_cols + arm_x_decile
    rD = logistic_regression(enc, PRIMARY_OUTCOME, covD, label="D: arm + decile + eng + plan + arm*decile")
    if rD is not None:
        results.append(rD)

    # Model E: arm + engagement + plan + arm x engagement interactions
    for arm in TREATMENT_ARMS:
        for eng in ["medium", "high"]:
            enc[f"arm_{arm}_x_eng_{eng}"] = enc[f"arm_{arm}"] * enc[f"eng_{eng}"]
    arm_x_eng = [f"arm_{arm}_x_eng_{eng}" for arm in TREATMENT_ARMS for eng in ["medium", "high"]]
    covE = arm_cols + eng_cols + pln_cols + arm_x_eng
    rE = logistic_regression(enc, PRIMARY_OUTCOME, covE, label="E: arm + eng + plan + arm*eng")
    if rE is not None:
        results.append(rE)

    if not results:
        print("  [WARN] All regression models failed; skipping")
        return pd.DataFrame()

    out = pd.concat(results, ignore_index=True)
    out.to_csv(REGRESSION_RESULTS_PATH, index=False)
    print(f"    Regression results saved -> {REGRESSION_RESULTS_PATH}")
    return out


# ---------------------------------------------------------------------------
# Model-value summary table
# ---------------------------------------------------------------------------

def compute_model_value_table(
    by_decile: pd.DataFrame,
    by_eng_plan: pd.DataFrame,
) -> pd.DataFrame:
    """
    Build a comparison table:
    For each arm, report:
      - best targeted decile tier (where abs_diff is most negative = most retained)
      - best targeted engagement x plan tier
      - whether they agree or disagree

    This highlights whether churn_decile adds targeting signal beyond simpler vars.
    """
    rows = []
    for arm in TREATMENT_ARMS:
        decile_arm = by_decile[by_decile["arm"] == arm].dropna(subset=["abs_diff"])
        eng_arm    = by_eng_plan[by_eng_plan["arm"] == arm].dropna(subset=["abs_diff"])

        if decile_arm.empty or eng_arm.empty:
            continue

        best_decile = decile_arm.loc[decile_arm["abs_diff"].idxmin(), "churn_decile"]
        best_decile_effect = decile_arm["abs_diff"].min()

        best_seg = eng_arm.loc[eng_arm["abs_diff"].idxmin(), "segment"]
        best_seg_effect = eng_arm["abs_diff"].min()

        rows.append({
            "arm":                        arm,
            "best_churn_decile_tier":     best_decile,
            "best_decile_abs_diff":       best_decile_effect,
            "best_eng_plan_segment":      best_seg,
            "best_eng_plan_abs_diff":     best_seg_effect,
            "churn_decile_agrees_with_eng_plan": (
                "high" if best_decile >= 8 else "mid" if best_decile >= 5 else "low"
            ),
        })

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

def run_model_value_analysis(df: pd.DataFrame) -> dict:
    """Run model-value analysis and return results dict."""
    print("\n=== Model value / incremental churn_decile analysis ===")

    by_decile  = heterogeneity_by_decile(df)
    by_eng_plan = heterogeneity_by_engagement_plan(df)

    by_decile.to_csv(OUTPUT_DIR / "heterogeneity_by_decile.csv", index=False)
    by_eng_plan.to_csv(OUTPUT_DIR / "heterogeneity_by_eng_plan.csv", index=False)
    print(f"    Heterogeneity tables saved.")

    reg_results = run_regression_models(df)

    model_value = compute_model_value_table(by_decile, by_eng_plan)
    model_value.to_csv(MODEL_VALUE_PATH, index=False)
    print(f"    Model-value table saved -> {MODEL_VALUE_PATH}")

    # Print correlation between churn_decile and engagement_num
    if "engagement_num" in df.columns:
        corr = df["churn_decile"].corr(df["engagement_num"])
        print(f"\n  Correlation: churn_decile <-> engagement_level (numeric): {corr:.3f}")
        print("  NOTE: Correlated regressors - interpret interaction terms cautiously\n")

    return {
        "by_decile":    by_decile,
        "by_eng_plan":  by_eng_plan,
        "regression":   reg_results,
        "model_value":  model_value,
    }
