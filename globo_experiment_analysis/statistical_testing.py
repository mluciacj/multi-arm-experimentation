"""
statistical_testing.py
----------------------
Statistical testing primitives used across the analysis.

Provides:
  - proportion_test_vs_control : two-sample z-test for binary outcomes
  - proportion_ci               : Wilson CI for a single proportion
  - diff_in_proportions_ci      : CI for difference in two proportions
  - run_arm_comparisons         : run all treatment arms vs control, one outcome
  - logistic_regression         : outcome ~ treatment + covariates
  - ols_regression              : continuous outcome ~ treatment + covariates

Statistical notes baked into this module:
  - We use two-sided tests throughout
  - Bonferroni correction applied for multiple arm comparisons
  - Sparse cells (n < MIN_CELL_SIZE per arm) are flagged but not suppressed
  - Interaction models are estimated but caveated for correlated regressors
"""

import warnings
import numpy as np
import pandas as pd
from scipy import stats
from typing import Optional, List

# Suppress convergence warnings from statsmodels in sparse cells
warnings.filterwarnings("ignore", category=RuntimeWarning)

try:
    import statsmodels.api as sm
    from statsmodels.stats.proportion import proportions_ztest, proportion_confint
    STATSMODELS_AVAILABLE = True
except ImportError:
    STATSMODELS_AVAILABLE = False
    print("[WARN] statsmodels not available; some analyses will be limited")

from config import ALPHA, CI_LEVEL, BONFERRONI_ARMS, MIN_CELL_SIZE, CONTROL_ARM


# ---------------------------------------------------------------------------
# Proportion confidence intervals
# ---------------------------------------------------------------------------

def proportion_ci(
    n_success: int, n_total: int, method: str = "wilson"
) -> tuple:
    """
    Compute a confidence interval for a single proportion.

    Returns (lower, upper) at CI_LEVEL coverage.
    Falls back to (nan, nan) if n_total == 0.
    """
    if n_total == 0:
        return (np.nan, np.nan)
    if STATSMODELS_AVAILABLE:
        alpha_one_sided = (1 - CI_LEVEL) / 2
        lo, hi = proportion_confint(
            count=n_success, nobs=n_total,
            alpha=1 - CI_LEVEL, method=method
        )
        return (lo, hi)
    else:
        # Normal approximation fallback
        p = n_success / n_total
        se = np.sqrt(p * (1 - p) / n_total)
        z = stats.norm.ppf(1 - (1 - CI_LEVEL) / 2)
        return (max(0, p - z * se), min(1, p + z * se))


def diff_in_proportions_ci(
    n1: int, count1: int, n2: int, count2: int
) -> tuple:
    """
    CI for (p2 - p1) using the standard asymptotic formula.
    p1 = control proportion, p2 = treatment proportion.
    Returns (lower, upper, se).
    """
    if n1 == 0 or n2 == 0:
        return (np.nan, np.nan, np.nan)
    p1 = count1 / n1
    p2 = count2 / n2
    se = np.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    z  = stats.norm.ppf(1 - (1 - CI_LEVEL) / 2)
    return (p2 - p1 - z * se, p2 - p1 + z * se, se)


# ---------------------------------------------------------------------------
# Two-sample proportion test (treatment vs control)
# ---------------------------------------------------------------------------

def proportion_test_vs_control(
    n_control: int,
    success_control: int,
    n_treatment: int,
    success_treatment: int,
    bonferroni_k: int = BONFERRONI_ARMS,
) -> dict:
    """
    Two-sided z-test comparing treatment proportion vs control proportion.

    Parameters
    ----------
    n_control, success_control       : control arm size and successes
    n_treatment, success_treatment   : treatment arm size and successes
    bonferroni_k                     : number of comparisons for Bonferroni
                                       correction (set 1 to skip)

    Returns a dict with keys:
      p_control, p_treatment, abs_diff, rel_diff,
      ci_lower, ci_upper, z_stat, p_value,
      p_value_bonferroni, significant, significant_bonferroni,
      sparse_warning
    """
    result = {
        "n_control":       n_control,
        "n_treatment":     n_treatment,
        "p_control":       np.nan,
        "p_treatment":     np.nan,
        "abs_diff":        np.nan,
        "rel_diff":        np.nan,
        "ci_lower":        np.nan,
        "ci_upper":        np.nan,
        "z_stat":          np.nan,
        "p_value":         np.nan,
        "p_value_bonferroni": np.nan,
        "significant":     False,
        "significant_bonferroni": False,
        "sparse_warning":  False,
    }

    if n_control < MIN_CELL_SIZE or n_treatment < MIN_CELL_SIZE:
        result["sparse_warning"] = True
        if n_control == 0 or n_treatment == 0:
            return result

    p1 = success_control / n_control   if n_control   > 0 else np.nan
    p2 = success_treatment / n_treatment if n_treatment > 0 else np.nan

    result["p_control"]   = p1
    result["p_treatment"] = p2

    if np.isnan(p1) or np.isnan(p2):
        return result

    result["abs_diff"] = p2 - p1
    result["rel_diff"] = (p2 - p1) / p1 if p1 > 0 else np.nan

    # CI for the difference
    ci_lo, ci_hi, _ = diff_in_proportions_ci(
        n_control, success_control, n_treatment, success_treatment
    )
    result["ci_lower"] = ci_lo
    result["ci_upper"] = ci_hi

    # z-test
    if STATSMODELS_AVAILABLE:
        try:
            count_arr = np.array([success_treatment, success_control])
            nobs_arr  = np.array([n_treatment, n_control])
            z, p = proportions_ztest(count_arr, nobs_arr, alternative="two-sided")
            result["z_stat"]  = z
            result["p_value"] = p
        except Exception:
            result["p_value"] = np.nan
    else:
        # Chi-squared fallback
        contingency = np.array([
            [success_treatment, n_treatment - success_treatment],
            [success_control,   n_control   - success_control],
        ])
        chi2, p, _, _ = stats.chi2_contingency(contingency, correction=False)
        result["z_stat"]  = np.sqrt(chi2) * np.sign(p2 - p1)
        result["p_value"] = p

    result["p_value_bonferroni"] = min(result["p_value"] * bonferroni_k, 1.0)
    result["significant"]            = result["p_value"]            < ALPHA
    result["significant_bonferroni"] = result["p_value_bonferroni"] < ALPHA

    return result


# ---------------------------------------------------------------------------
# Convenience: compare all arms vs control for one outcome
# ---------------------------------------------------------------------------

def run_arm_comparisons(
    df: pd.DataFrame,
    outcome_col: str,
    arm_col: str = "assigned_arm",
    bonferroni_k: int = BONFERRONI_ARMS,
    label: str = "",
) -> pd.DataFrame:
    """
    For each treatment arm, compare outcome_col distribution vs control.
    Works for binary (proportion test) and continuous (t-test) outcomes.

    Returns a DataFrame with one row per treatment arm.
    """
    ctrl = df[df[arm_col] == CONTROL_ARM]
    rows = []

    for arm in df[arm_col].unique():
        if arm == CONTROL_ARM:
            continue
        trt = df[df[arm_col] == arm]

        # Detect if binary or continuous
        unique_vals = df[outcome_col].dropna().unique()
        is_binary = set(unique_vals).issubset({0, 1})

        if is_binary:
            res = proportion_test_vs_control(
                n_control=len(ctrl),
                success_control=int(ctrl[outcome_col].sum()),
                n_treatment=len(trt),
                success_treatment=int(trt[outcome_col].sum()),
                bonferroni_k=bonferroni_k,
            )
            rows.append({
                "arm":        arm,
                "outcome":    outcome_col,
                "segment":    label,
                **res,
            })
        else:
            # Continuous outcome: t-test
            row = _continuous_test(ctrl, trt, outcome_col, arm, label, bonferroni_k)
            rows.append(row)

    return pd.DataFrame(rows)


def _continuous_test(
    ctrl_df: pd.DataFrame,
    trt_df: pd.DataFrame,
    outcome_col: str,
    arm: str,
    label: str,
    bonferroni_k: int,
) -> dict:
    """Run a Welch t-test for a continuous outcome (treatment vs control)."""
    ctrl_vals = ctrl_df[outcome_col].dropna()
    trt_vals  = trt_df[outcome_col].dropna()

    mean_ctrl = ctrl_vals.mean()
    mean_trt  = trt_vals.mean()
    abs_diff  = mean_trt - mean_ctrl
    rel_diff  = abs_diff / mean_ctrl if mean_ctrl != 0 else np.nan

    sparse = len(ctrl_vals) < MIN_CELL_SIZE or len(trt_vals) < MIN_CELL_SIZE
    p_val  = np.nan
    ci_lo  = ci_hi = np.nan

    if len(ctrl_vals) >= 2 and len(trt_vals) >= 2:
        t_stat, p_val = stats.ttest_ind(trt_vals, ctrl_vals, equal_var=False)
        se = np.sqrt(trt_vals.var(ddof=1) / len(trt_vals) +
                     ctrl_vals.var(ddof=1) / len(ctrl_vals))
        z  = stats.norm.ppf(1 - (1 - CI_LEVEL) / 2)
        ci_lo = abs_diff - z * se
        ci_hi = abs_diff + z * se
    else:
        t_stat = np.nan

    p_bonf = min(p_val * bonferroni_k, 1.0) if not np.isnan(p_val) else np.nan

    return {
        "arm":           arm,
        "outcome":       outcome_col,
        "segment":       label,
        "n_control":     len(ctrl_vals),
        "n_treatment":   len(trt_vals),
        "p_control":     mean_ctrl,
        "p_treatment":   mean_trt,
        "abs_diff":      abs_diff,
        "rel_diff":      rel_diff,
        "ci_lower":      ci_lo,
        "ci_upper":      ci_hi,
        "z_stat":        t_stat,
        "p_value":       p_val,
        "p_value_bonferroni": p_bonf,
        "significant":   (p_val < ALPHA) if not np.isnan(p_val) else False,
        "significant_bonferroni": (p_bonf < ALPHA) if not np.isnan(p_bonf) else False,
        "sparse_warning": sparse,
    }


# ---------------------------------------------------------------------------
# Logistic regression helpers
# ---------------------------------------------------------------------------

def logistic_regression(
    df: pd.DataFrame,
    outcome: str,
    covariates: List[str],
    label: str = "",
) -> Optional[pd.DataFrame]:
    """
    Fit logistic regression: outcome ~ covariates.

    Returns a DataFrame of coefficients with OR, CI, p-value.
    Returns None if statsmodels is unavailable or model fails.
    """
    if not STATSMODELS_AVAILABLE:
        print("[WARN] statsmodels unavailable; skipping logistic regression")
        return None

    subset = df[[outcome] + covariates].dropna()
    if len(subset) < MIN_CELL_SIZE:
        print(f"[WARN] Too few rows for logistic regression ({len(subset)})")
        return None

    X = sm.add_constant(subset[covariates])
    y = subset[outcome].astype(float)

    try:
        model = sm.Logit(y, X).fit(disp=False, maxiter=200)
    except Exception as e:
        print(f"[WARN] Logistic regression failed for '{label}': {e}")
        return None

    coef_df = pd.DataFrame({
        "covariate": model.params.index,
        "coef":      model.params.values,
        "OR":        np.exp(model.params.values),
        "ci_lower":  np.exp(model.conf_int()[0]),
        "ci_upper":  np.exp(model.conf_int()[1]),
        "p_value":   model.pvalues.values,
        "significant": model.pvalues.values < ALPHA,
    })
    coef_df["outcome"] = outcome
    coef_df["model"]   = label
    return coef_df


def ols_regression(
    df: pd.DataFrame,
    outcome: str,
    covariates: List[str],
    label: str = "",
) -> Optional[pd.DataFrame]:
    """
    Fit OLS regression for continuous outcomes.

    Returns a DataFrame of coefficients with CI, p-value.
    Returns None if statsmodels unavailable or model fails.
    """
    if not STATSMODELS_AVAILABLE:
        return None

    subset = df[[outcome] + covariates].dropna()
    if len(subset) < MIN_CELL_SIZE:
        return None

    X = sm.add_constant(subset[covariates])
    y = subset[outcome].astype(float)

    try:
        model = sm.OLS(y, X).fit()
    except Exception as e:
        print(f"[WARN] OLS failed for '{label}': {e}")
        return None

    ci = model.conf_int()
    coef_df = pd.DataFrame({
        "covariate": model.params.index,
        "coef":      model.params.values,
        "ci_lower":  ci[0].values,
        "ci_upper":  ci[1].values,
        "p_value":   model.pvalues.values,
        "significant": model.pvalues.values < ALPHA,
    })
    coef_df["outcome"] = outcome
    coef_df["model"]   = label
    coef_df["r2"]      = model.rsquared
    return coef_df
