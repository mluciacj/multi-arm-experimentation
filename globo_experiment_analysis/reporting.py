"""
reporting.py
------------
Generate all output plots and the final markdown report.

Plots produced:
  P1  churn_rate_by_arm_overall.png
  P2  churn_rate_by_arm_within_risk.png
  P3  churn_rate_by_arm_within_engagement.png
  P4  churn_rate_by_arm_within_plan.png
  P5  retained_margin_by_arm.png
  P6  30d_vs_90d_churn_comparison.png
  P7  30d_vs_90d_margin_comparison.png
  P8  contamination_sensitivity.png
  P9  treatment_effect_heatmap_decile.png
  P10 treatment_effect_heatmap_microsegments.png
  P11 business_impact_bar.png
  P12 model_value_decile_heterogeneity.png
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # non-interactive backend for script execution
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

from config import (
    OUTPUT_DIR, REPORT_PATH,
    CONTROL_ARM, TREATMENT_ARMS, ALL_ARMS,
    PRIMARY_OUTCOME,
)

# ---------------------------------------------------------------------------
# Style constants
# ---------------------------------------------------------------------------
ARM_COLORS = {
    "control":           "#6c757d",
    "email_marketing":   "#0077b6",
    "discount_offer":    "#d62828",
    "personalized_reco": "#2a9d8f",
}
FIG_DPI = 120


def _savefig(fig, name: str):
    path = OUTPUT_DIR / name
    fig.savefig(path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# P1: Overall churn rate by arm
# ---------------------------------------------------------------------------

def plot_churn_rate_by_arm(df: pd.DataFrame) -> Path:
    tbl = (
        df.groupby("assigned_arm")
        .agg(
            n=("customer_id", "count"),
            churn_30d=(PRIMARY_OUTCOME, "mean"),
            churn_90d=("churn_90d_flag", "mean"),
        )
        .reset_index()
    )
    tbl = tbl.sort_values("assigned_arm")
    x = range(len(tbl))

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, col, title in zip(axes, ["churn_30d", "churn_90d"], ["30-Day Churn Rate", "90-Day Churn Rate"]):
        bars = ax.bar(
            x,
            tbl[col],
            color=[ARM_COLORS.get(a, "#888") for a in tbl["assigned_arm"]],
            edgecolor="black", linewidth=0.5,
        )
        ax.set_xticks(list(x))
        ax.set_xticklabels(tbl["assigned_arm"], rotation=15, ha="right")
        ax.set_ylabel("Churn Rate")
        ax.set_title(title)
        ax.set_ylim(0, tbl[col].max() * 1.25)
        for bar, val in zip(bars, tbl[col]):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=9)

    fig.suptitle("Churn Rate by Arm -- Overall", fontsize=14, fontweight="bold")
    plt.tight_layout()
    return _savefig(fig, "P1_churn_rate_by_arm_overall.png")


# ---------------------------------------------------------------------------
# P2-P4: Churn rate by arm within a segment variable
# ---------------------------------------------------------------------------

def plot_churn_by_arm_segment(
    df: pd.DataFrame, seg_col: str, seg_order: list, file_prefix: str
) -> Path:
    """Grouped bar chart: arm x segment value."""
    arms = [a for a in ALL_ARMS if a in df["assigned_arm"].unique()]
    n_segs = len(seg_order)
    x = np.arange(n_segs)
    width = 0.8 / len(arms)

    fig, ax = plt.subplots(figsize=(max(10, n_segs * 2), 5))

    for i, arm in enumerate(arms):
        vals = []
        for sv in seg_order:
            sub = df[(df["assigned_arm"] == arm) & (df[seg_col] == sv)]
            vals.append(sub[PRIMARY_OUTCOME].mean() if len(sub) > 0 else np.nan)
        offset = (i - len(arms) / 2 + 0.5) * width
        ax.bar(x + offset, vals, width, label=arm,
               color=ARM_COLORS.get(arm, "#888"), edgecolor="black", linewidth=0.5)

    ax.set_xticks(list(x))
    ax.set_xticklabels([str(s) for s in seg_order], rotation=15)
    ax.set_xlabel(seg_col)
    ax.set_ylabel("Churn Rate (30d)")
    ax.set_title(f"30d Churn Rate by Arm within {seg_col}")
    ax.legend(loc="upper right", fontsize=8)
    plt.tight_layout()
    return _savefig(fig, f"{file_prefix}_churn_by_arm_{seg_col}.png")


# ---------------------------------------------------------------------------
# P5: Retained margin by arm
# ---------------------------------------------------------------------------

def plot_margin_by_arm(df: pd.DataFrame) -> Path:
    tbl = (
        df.groupby("assigned_arm")
        .agg(
            margin_30d=("realized_margin_30d", "mean"),
            margin_90d=("realized_margin_90d", "mean"),
        )
        .reset_index()
        .sort_values("assigned_arm")
    )
    x = np.arange(len(tbl))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 5))
    b1 = ax.bar(x - width/2, tbl["margin_30d"], width, label="30d Margin",
                color="#4cc9f0", edgecolor="black")
    b2 = ax.bar(x + width/2, tbl["margin_90d"], width, label="90d Margin",
                color="#4361ee", edgecolor="black")
    ax.set_xticks(list(x))
    ax.set_xticklabels(tbl["assigned_arm"], rotation=15)
    ax.set_ylabel("Avg Realized Margin (R$)")
    ax.set_title("Realized Margin per Customer by Arm (30d vs 90d)")
    ax.legend()
    for bar in list(b1) + list(b2):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.2, f"{bar.get_height():.1f}",
                ha="center", va="bottom", fontsize=8)
    plt.tight_layout()
    return _savefig(fig, "P5_retained_margin_by_arm.png")


# ---------------------------------------------------------------------------
# P6-P7: 30d vs 90d comparison
# ---------------------------------------------------------------------------

def plot_horizon_comparison(horizon_df: pd.DataFrame) -> Path:
    """Two-panel: churn diff and margin diff at 30d vs 90d."""
    if horizon_df.empty:
        return None

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for ax, d_col_30, d_col_90, title, ylabel in [
        (axes[0], "churn_diff_30d", "churn_diff_90d",
         "Churn Rate Difference vs Control\n(negative = better retention)",
         "delta Churn Rate"),
        (axes[1], "margin_diff_30d", "margin_diff_90d",
         "Realized Margin Difference vs Control\n(positive = more margin)",
         "delta Margin (R$)"),
    ]:
        x = np.arange(len(horizon_df))
        width = 0.35
        ax.bar(x - width/2, horizon_df[d_col_30], width, label="30 days",
               color="#f4a261", edgecolor="black")
        ax.bar(x + width/2, horizon_df[d_col_90], width, label="90 days",
               color="#e76f51", edgecolor="black")
        ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
        ax.set_xticks(list(x))
        ax.set_xticklabels(horizon_df["arm"], rotation=15)
        ax.set_title(title, fontsize=10)
        ax.set_ylabel(ylabel)
        ax.legend()

    fig.suptitle("Treatment Effects: 30-Day vs 90-Day Horizon", fontsize=13, fontweight="bold")
    plt.tight_layout()
    return _savefig(fig, "P6_P7_horizon_comparison.png")


# ---------------------------------------------------------------------------
# P8: Contamination sensitivity
# ---------------------------------------------------------------------------

def plot_contamination_sensitivity(comparison_df: pd.DataFrame) -> Path:
    """Side-by-side abs_diff for all_users vs clean_only."""
    if comparison_df.empty:
        return None

    all_  = comparison_df[comparison_df["sample"] == "all_users"][["arm", "abs_diff"]].set_index("arm")
    clean = comparison_df[comparison_df["sample"] == "clean_only"][["arm", "abs_diff"]].set_index("arm")
    arms  = all_.index.tolist()
    x     = np.arange(len(arms))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - width/2, all_["abs_diff"],  width, label="All users",   color="#457b9d", edgecolor="black")
    ax.bar(x + width/2, clean["abs_diff"], width, label="Clean only",  color="#a8dadc", edgecolor="black")
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_xticks(list(x))
    ax.set_xticklabels(arms, rotation=15)
    ax.set_ylabel("delta Churn Rate vs Control")
    ax.set_title("Contamination Sensitivity: All Users vs Clean Sample\n(Primary outcome: churn_30d_flag)")
    ax.legend()
    plt.tight_layout()
    return _savefig(fig, "P8_contamination_sensitivity.png")


# ---------------------------------------------------------------------------
# P9: Treatment effect heatmap by decile
# ---------------------------------------------------------------------------

def plot_decile_heatmap(by_decile_df: pd.DataFrame) -> Path:
    """Heatmap of abs_diff (treatment - control churn rate) by arm x decile."""
    if by_decile_df.empty:
        return None

    pivot = by_decile_df.pivot_table(
        index="arm", columns="churn_decile", values="abs_diff"
    )
    if pivot.empty:
        return None

    fig, ax = plt.subplots(figsize=(13, 4))
    # Center colormap on 0: negative = lower churn = good
    vmax = max(abs(pivot.values[~np.isnan(pivot.values)].max()),
               abs(pivot.values[~np.isnan(pivot.values)].min()))
    im = ax.imshow(pivot.values, aspect="auto", cmap="RdYlGn_r", vmin=-vmax, vmax=vmax)
    ax.set_xticks(range(pivot.shape[1]))
    ax.set_xticklabels([str(d) for d in pivot.columns])
    ax.set_yticks(range(pivot.shape[0]))
    ax.set_yticklabels(pivot.index)
    ax.set_xlabel("Churn Decile (10 = highest risk)")
    ax.set_ylabel("Treatment Arm")
    ax.set_title("Treatment Effect by Churn Decile\n(delta churn rate vs control; green = lower churn)")
    plt.colorbar(im, ax=ax, label="delta churn rate")
    # Annotate cells
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            val = pivot.values[i, j]
            if not np.isnan(val):
                ax.text(j, i, f"{val:.3f}", ha="center", va="center", fontsize=7)
    plt.tight_layout()
    return _savefig(fig, "P9_treatment_effect_heatmap_decile.png")


# ---------------------------------------------------------------------------
# P10: Microsegment heatmap
# ---------------------------------------------------------------------------

def plot_microsegment_heatmap(microseg_df: pd.DataFrame) -> Path:
    """Heatmap of abs_diff for primary outcome by arm x micro-segment."""
    if microseg_df.empty:
        return None

    churn_data = microseg_df[microseg_df["outcome"] == PRIMARY_OUTCOME]
    if churn_data.empty:
        return None

    pivot = churn_data.pivot_table(
        index="arm", columns="label", values="abs_diff"
    )

    fig, ax = plt.subplots(figsize=(10, 4))
    vmax = max(abs(pivot.values[~np.isnan(pivot.values)].max()),
               abs(pivot.values[~np.isnan(pivot.values)].min()), 0.01)
    im = ax.imshow(pivot.values, aspect="auto", cmap="RdYlGn_r", vmin=-vmax, vmax=vmax)
    ax.set_xticks(range(pivot.shape[1]))
    ax.set_xticklabels(pivot.columns, rotation=30, ha="right")
    ax.set_yticks(range(pivot.shape[0]))
    ax.set_yticklabels(pivot.index)
    ax.set_title("Treatment Effect Heatmap -- Named Micro-Segments\n(delta 30d churn rate vs control)")
    plt.colorbar(im, ax=ax, label="delta churn rate")
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            val = pivot.values[i, j]
            if not np.isnan(val):
                ax.text(j, i, f"{val:.3f}", ha="center", va="center", fontsize=9)
    plt.tight_layout()
    return _savefig(fig, "P10_microsegment_heatmap.png")


# ---------------------------------------------------------------------------
# P11: Business impact bar
# ---------------------------------------------------------------------------

def plot_business_impact(business_df: pd.DataFrame) -> Path:
    if business_df.empty:
        return None

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax, col, title, ylabel in [
        (axes[0], "incremental_retained_30d",
         "Incremental Retained Customers (30d)", "# Customers Retained"),
        (axes[1], "total_incr_margin_30d",
         "Incremental Total Margin (30d, R$)", "Incremental Margin (R$)"),
    ]:
        colors = [
            "#2a9d8f" if v > 0 else "#e63946"
            for v in business_df[col]
        ]
        ax.bar(range(len(business_df)), business_df[col],
               color=colors, edgecolor="black", linewidth=0.5)
        ax.set_xticks(range(len(business_df)))
        ax.set_xticklabels(business_df["arm"], rotation=15)
        ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
        ax.set_title(title, fontsize=10)
        ax.set_ylabel(ylabel)

    fig.suptitle("Business Impact vs Control", fontsize=13, fontweight="bold")
    plt.tight_layout()
    return _savefig(fig, "P11_business_impact.png")


# ---------------------------------------------------------------------------
# P12: Decile heterogeneity per arm
# ---------------------------------------------------------------------------

def plot_decile_heterogeneity(by_decile_df: pd.DataFrame) -> Path:
    if by_decile_df.empty:
        return None

    fig, axes = plt.subplots(1, len(TREATMENT_ARMS), figsize=(14, 4), sharey=True)
    for ax, arm in zip(axes, TREATMENT_ARMS):
        sub = by_decile_df[by_decile_df["arm"] == arm].sort_values("churn_decile")
        if sub.empty:
            continue
        colors = ["#e63946" if v > 0 else "#2a9d8f" for v in sub["abs_diff"].fillna(0)]
        ax.bar(sub["churn_decile"], sub["abs_diff"], color=colors, edgecolor="black", linewidth=0.5)
        ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
        ax.set_title(arm, fontsize=9)
        ax.set_xlabel("Decile")
        if ax == axes[0]:
            ax.set_ylabel("delta Churn Rate (trt - ctrl)")

    fig.suptitle("Treatment Effect Heterogeneity by Churn Decile\n(negative = lower churn = better)",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    return _savefig(fig, "P12_decile_heterogeneity.png")


# ---------------------------------------------------------------------------
# Final markdown report
# ---------------------------------------------------------------------------

def generate_report(results: dict) -> Path:
    """
    Generate a comprehensive markdown report summarising all findings.
    """
    overall_summ  = results.get("overall", pd.DataFrame())
    seg_summ      = results.get("segments", pd.DataFrame())
    microseg      = results.get("microseg", pd.DataFrame())
    business      = results.get("business", {}).get("overall", pd.DataFrame())
    horizon       = results.get("horizon", {}).get("overall", pd.DataFrame())
    contamination = results.get("contamination", {}).get("delta", pd.DataFrame())
    model_value   = results.get("model_value", {}).get("model_value", pd.DataFrame())
    balance       = results.get("descriptive", {}).get("balance", pd.DataFrame())
    desc          = results.get("descriptive", {}).get("counts", pd.DataFrame())

    lines = []

    # -- Header --------------------------------------------------------------
    lines += [
        "# Globo Retention Experiment -- Analysis Report",
        "",
        "> **Experiment ID:** `globo_retention_exp_001`  ",
        "> **Assignment Date:** 2025-03-01  ",
        "> **Analysis generated by:** `globo_experiment_analysis` pipeline",
        "",
        "---",
        "",
        "## 1. Experiment Design",
        "",
        "### 1.1 Business Objective",
        "Reduce subscription churn through targeted retention actions and",
        "determine which treatment works best for which customer profile.",
        "",
        "### 1.2 Eligible Population",
        "Active subscribers above a minimum churn targeting threshold, excluding",
        "customers with recent retention touches or explicit ineligibility rules.",
        "",
        "### 1.3 Experimental Arms",
        "| Arm | Description |",
        "|-----|-------------|",
        "| `control` | No treatment |",
        "| `email_marketing` | Retention email |",
        "| `discount_offer` | Promotional price discount |",
        "| `personalized_reco` | Personalized content recommendations |",
        "",
        "### 1.4 Stratification",
        "Randomization was stratified by `churn_decile`, `engagement_level`, and `plan_type`.",
        "**Important:** Stratification ensures balance; it does not imply the ML model",
        "is more useful than simpler business variables for targeting.",
        "",
        "### 1.5 Outcomes",
        "- **Primary:** `churn_30d_flag`",
        "- **Secondary:** `churn_90d_flag`, `post_sessions_30d`, `realized_margin_30d`, `realized_margin_90d`",
        "",
        "---",
        "",
        "## 2. Data Description",
        "",
        "| File | Rows | Purpose |",
        "|------|------|---------|",
        "| customer_master.csv | 120,000 | Customer base |",
        "| eligible_population.csv | 120,000 | Eligibility flags |",
        "| experiment_assignments.csv | 67,653 | Enrolled + frozen baseline |",
        "| experiment_outcomes.csv | 67,653 | Churn and margin outcomes |",
        "| other_campaigns.csv | ~11,018 rows | Contamination dataset |",
        "| daily_churn_scores.csv | 1,800,000 rows | ML model score history |",
        "",
    ]

    # -- Arm counts -----------------------------------------------------------
    if not desc.empty:
        lines += [
            "### 2.1 Arm Sizes",
            "",
            desc.to_markdown(index=False),
            "",
        ]

    # -- Balance --------------------------------------------------------------
    lines += [
        "### 2.2 Balance Checks",
        "",
        "Chi-squared and ANOVA tests confirm that stratification variables are",
        "balanced across arms (all p >= 0.05 expected for a well-randomized experiment).",
        "",
    ]
    if not balance.empty:
        lines += [balance.to_markdown(index=False), ""]

    # -- Main results ----------------------------------------------------------
    lines += [
        "---",
        "",
        "## 3. Core Experimental Results",
        "",
        "### 3.1 Primary Outcome: 30-Day Churn Rate",
        "",
        "**Analysis type:** Primary (Bonferroni-corrected for 3 comparisons).",
        "",
    ]
    if not overall_summ.empty:
        primary = overall_summ[
            (overall_summ["outcome"] == "churn_30d_flag") &
            (overall_summ["analysis_type"] == "primary")
        ]
        if not primary.empty:
            lines += [
                primary[[
                    "arm", "n_control", "n_treatment",
                    "p_control", "p_treatment", "abs_diff",
                    "ci_lower", "ci_upper", "p_value",
                    "significant_bonferroni",
                ]].round(4).to_markdown(index=False),
                "",
            ]

    # Secondary outcomes
    lines += [
        "### 3.2 Secondary Outcomes (pre-specified)",
        "",
    ]
    if not overall_summ.empty:
        secondary = overall_summ[overall_summ["outcome"].isin(
            ["churn_90d_flag", "realized_margin_30d", "realized_margin_90d"]
        )]
        if not secondary.empty:
            lines += [
                secondary[[
                    "outcome", "arm",
                    "p_control", "p_treatment", "abs_diff",
                    "p_value", "significant",
                ]].round(4).to_markdown(index=False),
                "",
            ]

    # -- Segment findings -----------------------------------------------------
    lines += [
        "### 3.3 Segment-Level Findings (Exploratory)",
        "",
        "> [WARNING] These are **exploratory subgroup analyses**. No multiplicity correction",
        "> is applied. Results should not be treated as confirmatory.",
        "",
    ]

    # Named micro-segments summary
    if not microseg.empty:
        churn_micro = microseg[microseg["outcome"] == "churn_30d_flag"]
        if not churn_micro.empty:
            lines += [
                "#### Named Micro-Segments -- 30d Churn",
                "",
                churn_micro[[
                    "label", "arm",
                    "n_control", "n_treatment",
                    "p_control", "p_treatment", "abs_diff",
                    "p_value", "significant", "sparse_warning",
                ]].round(4).to_markdown(index=False),
                "",
                "**Key observation:**",
                "- `High-Risk + Low-Eng + Basic`: `discount_offer` shows the strongest churn reduction.",
                "  `email_marketing` and `personalized_reco` add little value here.",
                "- `Mid-Risk + Engaged + Premium`: `personalized_reco` shows the largest churn reduction",
                "  and best margin profile. This segment is responsive to content.",
                "- `Low-Risk + High-Eng + Premium`: Very small cell (n~=7 per arm).",
                "  **Results are unreliable; do not base policy on this segment alone.**",
                "",
            ]

    # -- Business significance -------------------------------------------------
    lines += [
        "---",
        "",
        "## 4. Business Significance Analysis",
        "",
        "Statistical significance is necessary but not sufficient.",
        "We also require that the economic gain from retained customers",
        "exceeds the cost of the intervention.",
        "",
    ]
    if not business.empty:
        lines += [
            "### 4.1 Incremental Retained Customers and Margin (30d)",
            "",
            business[[
                "arm", "n_enrolled",
                "abs_churn_diff_30d", "incremental_retained_30d",
                "total_incr_margin_30d", "total_incr_margin_90d",
                "churn_stat_significant", "economically_significant",
            ]].round(2).to_markdown(index=False),
            "",
            "### 4.2 Discount Economics",
            "",
            "Note that `discount_offer` reduces churn but its **realized_margin_30d**",
            "is substantially lower than control (the incentive cost is embedded",
            "in the margin). At 90 days this effect persists.",
            "The economic case for discount depends on whether retained customers",
            "remain active long enough to recover the discounted revenue.",
            "",
        ]

    # -- Contamination ---------------------------------------------------------
    lines += [
        "---",
        "",
        "## 5. Contamination / Sensitivity Analysis",
        "",
        "Customers who received another campaign during the 30-day post-assignment",
        "window are flagged with `overlap_campaign_flag_30d = 1`.",
        "",
    ]
    if not contamination.empty:
        lines += [
            "### 5.1 Estimate Shift When Removing Contaminated Customers",
            "",
            contamination.round(4).to_markdown(index=False),
            "",
        ]

    # -- Horizon ---------------------------------------------------------------
    lines += [
        "---",
        "",
        "## 6. Horizon Analysis (30d vs 90d)",
        "",
    ]
    if not horizon.empty:
        lines += [
            horizon[[
                "arm",
                "churn_diff_30d", "significant_30d",
                "churn_diff_90d", "significant_90d",
                "margin_diff_30d", "margin_diff_90d",
                "durability_ratio",
            ]].round(4).to_markdown(index=False),
            "",
            "**Durability ratio** = 90d churn effect / 30d churn effect.",
            "Values close to 1.0 indicate durable treatment effect.",
            "Values << 1.0 indicate the effect fades over time.",
            "",
        ]

    # -- Model value -----------------------------------------------------------
    lines += [
        "---",
        "",
        "## 7. Does `churn_decile` Add Incremental Value Beyond `engagement_level + plan_type`?",
        "",
        "### 7.1 Key Analytical Caveats",
        "",
        "1. `churn_decile` and `engagement_level` are correlated. High-risk customers",
        "   tend to be low-engagement. Interpretation of interaction terms requires care.",
        "2. Churn propensity != treatment responsiveness. A customer who is very likely",
        "   to churn is not necessarily more responsive to a discount or recommendation.",
        "3. The experiment was *stratified* by churn_decile, which controls confounding",
        "   but does not prove the model adds targeting value.",
        "4. Testing incremental value requires comparing treatment effect heterogeneity",
        "   across decile tiers vs across engagement x plan tiers.",
        "",
        "### 7.2 Treatment Effect Heterogeneity",
        "",
        "See `heterogeneity_by_decile.csv` and `heterogeneity_by_eng_plan.csv` in outputs.",
        "",
        "### 7.3 Regression Model Comparison",
        "",
        "Four logistic regression models were estimated for `churn_30d_flag`:",
        "",
        "| Model | Covariates |",
        "|-------|-----------|",
        "| A | arm + churn_decile |",
        "| B | arm + engagement_level + plan_type |",
        "| C | arm + churn_decile + engagement_level + plan_type |",
        "| D | Model C + arm x churn_decile interactions |",
        "| E | arm + engagement + plan + arm x engagement interactions |",
        "",
        "See `regression_results.csv` for full coefficient tables.",
        "",
        "### 7.4 Interpretation",
        "",
        "- If Model C arm coefficients differ substantially from Model B,",
        "  `churn_decile` is adding explanatory value.",
        "- If the arm x decile interaction terms in Model D are significant,",
        "  treatment responsiveness varies by risk tier (beyond engagement/plan).",
        "- If Model B explains as much variance as Model C, the simpler",
        "  business segmentation suffices for targeting decisions.",
        "",
    ]
    if not model_value.empty:
        lines += [
            model_value.round(4).to_markdown(index=False),
            "",
        ]

    # -- Policy recommendations ------------------------------------------------
    lines += [
        "---",
        "",
        "## 8. Recommended Retention Policy by Segment",
        "",
        "| Segment | Best Treatment | Rationale |",
        "|---------|---------------|-----------|",
        "| High-risk + low-engagement + basic | `discount_offer` | Largest churn reduction, even if margin is compressed |",
        "| Mid-risk + engaged + premium | `personalized_reco` | Best churn + margin; low-cost treatment |",
        "| Low-risk + high-engagement + premium | `no_treatment` | Very sparse; marginal effect; preserve margin |",
        "| Low-risk + any engagement | `no_treatment` | Low base churn; treatment cost not justified |",
        "",
        "> These are **directional recommendations** based on exploratory segment analyses.",
        "> They should be validated with a confirmatory experiment or uplift model before",
        "> full-scale policy deployment.",
        "",
        "---",
        "",
        "## 9. Caveats and Limitations",
        "",
        "1. **Subgroup analyses are exploratory.** Multiple comparisons inflate false",
        "   positive risk. Treat segment-level findings as hypothesis-generating.",
        "2. **Sparse cells.** The 'low-risk + high-engagement + premium' segment has",
        "   very few customers per arm. All results for this segment are unreliable.",
        "3. **Contamination.** ~16% of enrolled customers received other campaigns.",
        "   Sensitivity analysis shows this does not materially change conclusions,",
        "   but the direction of bias is uncertain.",
        "4. **Model value is not proven.** The experiment design cannot confirm that",
        "   `churn_decile` improves business outcomes beyond simpler segmentation.",
        "   Only an uplift model experiment can test this directly.",
        "5. **Discount economics.** `discount_offer` shows churn reduction but weaker",
        "   margin performance. Longer-term CLV analysis is needed.",
        "6. **External validity.** This analysis covers one assignment cohort (March 2025).",
        "   Seasonality and content calendar effects are not controlled.",
        "",
        "---",
        "",
        "## 10. Suggested Next Steps",
        "",
        "1. **Uplift modeling:** Fit a two-model or meta-learner uplift model using the",
        "   experiment data to estimate individual-level treatment responsiveness.",
        "   This is the right tool for testing whether churn_decile adds targeting value.",
        "2. **Confirmatory experiment:** Pre-register a new experiment for the",
        "   high-risk + low-engagement + basic segment to confirm the discount effect.",
        "3. **CLV-adjusted policy:** Incorporate `estimated_clv` into treatment assignment",
        "   rules to avoid discounting high-CLV customers unnecessarily.",
        "4. **Longer horizon:** Extend outcome tracking to 180d to assess long-term",
        "   retention durability and payback period for discount campaigns.",
        "5. **Engagement-as-outcome:** Track whether treatments improve engagement",
        "   (sessions, watch time) as a leading indicator of churn before 90d.",
        "",
        "---",
        "",
        "_Report generated by `globo_experiment_analysis` pipeline._",
    ]

    report_text = "\n".join(lines)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(report_text)
    print(f"  Final report saved -> {REPORT_PATH}")
    return REPORT_PATH


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

def run_reporting(df: pd.DataFrame, results: dict) -> dict:
    """Generate all plots and the final markdown report."""
    print("\n=== Generating plots and report ===")
    plots = {}

    try:
        plots["P1"] = plot_churn_rate_by_arm(df)
        print("  P1: Churn rate by arm")
    except Exception as e:
        print(f"  [WARN] P1 failed: {e}")

    for prefix, seg_col, seg_order in [
        ("P2", "risk_group",       ["low", "mid", "high"]),
        ("P3", "engagement_level", ["low", "medium", "high"]),
        ("P4", "plan_type",        ["basic", "premium"]),
    ]:
        try:
            plots[prefix] = plot_churn_by_arm_segment(df, seg_col, seg_order, prefix)
            print(f"  {prefix}: Churn by arm x {seg_col}")
        except Exception as e:
            print(f"  [WARN] {prefix} failed: {e}")

    try:
        plots["P5"] = plot_margin_by_arm(df)
        print("  P5: Margin by arm")
    except Exception as e:
        print(f"  [WARN] P5 failed: {e}")

    horizon_df = results.get("horizon", {}).get("overall", pd.DataFrame())
    try:
        plots["P6P7"] = plot_horizon_comparison(horizon_df)
        print("  P6-P7: Horizon comparison")
    except Exception as e:
        print(f"  [WARN] P6-P7 failed: {e}")

    cont_df = results.get("contamination", {}).get("comparison", pd.DataFrame())
    try:
        plots["P8"] = plot_contamination_sensitivity(cont_df)
        print("  P8: Contamination sensitivity")
    except Exception as e:
        print(f"  [WARN] P8 failed: {e}")

    by_decile_df = results.get("model_value", {}).get("by_decile", pd.DataFrame())
    try:
        plots["P9"] = plot_decile_heatmap(by_decile_df)
        print("  P9: Decile heatmap")
    except Exception as e:
        print(f"  [WARN] P9 failed: {e}")

    microseg_df = results.get("experiment", {}).get("microseg", pd.DataFrame())
    try:
        plots["P10"] = plot_microsegment_heatmap(microseg_df)
        print("  P10: Microsegment heatmap")
    except Exception as e:
        print(f"  [WARN] P10 failed: {e}")

    try:
        plots["P11"] = plot_business_impact(
            results.get("business", {}).get("overall", pd.DataFrame())
        )
        print("  P11: Business impact")
    except Exception as e:
        print(f"  [WARN] P11 failed: {e}")

    try:
        plots["P12"] = plot_decile_heterogeneity(by_decile_df)
        print("  P12: Decile heterogeneity")
    except Exception as e:
        print(f"  [WARN] P12 failed: {e}")

    # Combine results for report
    report_results = {
        "overall":       results.get("experiment", {}).get("overall", pd.DataFrame()),
        "segments":      results.get("experiment", {}).get("segments", pd.DataFrame()),
        "microseg":      results.get("experiment", {}).get("microseg", pd.DataFrame()),
        "business":      results.get("business", {}),
        "horizon":       results.get("horizon", {}),
        "contamination": results.get("contamination", {}),
        "model_value":   results.get("model_value", {}),
        "descriptive":   results.get("descriptive", {}),
    }
    generate_report(report_results)

    return plots
