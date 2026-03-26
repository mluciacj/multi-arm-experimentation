"""
main.py
-------
Entrypoint for the Globo retention experiment analysis pipeline.

Run with:
    python main.py

Pipeline steps:
  1. Load and validate all datasets
  2. Build analysis dataset (join + cohort construction)
  3. Descriptive analysis (balance, contamination rates)
  4. Core experiment analysis (overall + segment comparisons)
  5. Model value analysis (churn_decile vs simpler vars)
  6. Business impact analysis (economic significance)
  7. Contamination sensitivity
  8. Horizon analysis (30d vs 90d)
  9. Reporting (plots + markdown report)
"""

import sys
import traceback
from pathlib import Path

# Make sure the project root is on the path (in case of relative imports)
sys.path.insert(0, str(Path(__file__).parent))

from data_loader import load_all
from cohort_builder import build_analysis_dataset
from descriptive_analysis import run_descriptive_analysis
from experiment_analysis import run_experiment_analysis
from model_value_analysis import run_model_value_analysis
from business_impact import run_business_impact_analysis
from contamination_analysis import run_contamination_analysis
from horizon_analysis import run_horizon_analysis
from reporting import run_reporting
from config import OUTPUT_DIR


# ---------------------------------------------------------------------------
# Terminal summary printer
# ---------------------------------------------------------------------------

def print_terminal_summary(results: dict):
    """Print a concise summary to the terminal at the end of the pipeline."""
    sep = "=" * 70

    print(f"\n{sep}")
    print("  GLOBO RETENTION EXPERIMENT -- ANALYSIS SUMMARY")
    print(sep)

    # Arm counts
    counts = results.get("descriptive", {}).get("counts", None)
    if counts is not None:
        print("\n[ARM COUNTS] Enrolled customers by arm:")
        for _, row in counts.iterrows():
            print(f"   {row['assigned_arm']:25s}: {row['n']:>6,}  ({row['pct']:.1%})")

    # Primary outcome
    overall = results.get("experiment", {}).get("overall", None)
    if overall is not None and not overall.empty:
        primary = overall[
            (overall["outcome"] == "churn_30d_flag") &
            (overall["analysis_type"] == "primary")
        ]
        print("\n[PRIMARY OUTCOME] 30d Churn Rate:")
        ctrl_rate = primary["p_control"].iloc[0] if not primary.empty else None
        if ctrl_rate is not None:
            print(f"   Control churn rate: {ctrl_rate:.3f}")
        for _, row in primary.iterrows():
            sig_tag = "[SIG]" if row.get("significant_bonferroni") else " n.s."
            print(
                f"   {row['arm']:25s}: {row.get('p_treatment', float('nan')):.3f}  "
                f"diff={row.get('abs_diff', float('nan')):+.4f}  "
                f"p={row.get('p_value', float('nan')):.4f}  {sig_tag}"
            )

    # Business impact
    biz = results.get("business", {}).get("overall", None)
    if biz is not None and not biz.empty:
        print("\n[BUSINESS IMPACT] (30d):")
        for _, row in biz.iterrows():
            eco_tag = "[ECON]" if row.get("economically_significant") else " not econ."
            print(
                f"   {row['arm']:25s}: "
                f"+{row['incremental_retained_30d']:.0f} customers retained  |  "
                f"margin_diff R${row['total_incr_margin_30d']:+.0f}  {eco_tag}"
            )

    # Contamination
    delta = results.get("contamination", {}).get("delta", None)
    if delta is not None and not delta.empty:
        changed = delta[delta["conclusion_changed"]]["arm"].tolist()
        if changed:
            print(f"\n[WARN] Contamination changes conclusions for: {changed}")
        else:
            print("\n[OK] Contamination does NOT change statistical conclusions.")

    # Horizon
    horizon = results.get("horizon", {}).get("overall", None)
    if horizon is not None and not horizon.empty:
        print("\n[HORIZON] 30d vs 90d durability:")
        for _, row in horizon.iterrows():
            dur = row.get("durability_ratio", float("nan"))
            dur_str = f"{dur:.2f}" if not (dur != dur) else "n/a"  # nan check
            print(
                f"   {row['arm']:25s}: "
                f"30d diff={row.get('churn_diff_30d', float('nan')):+.4f}  "
                f"90d diff={row.get('churn_diff_90d', float('nan')):+.4f}  "
                f"durability={dur_str}"
            )

    print(f"\nOutputs saved to: {OUTPUT_DIR}")
    print(f"Report: {OUTPUT_DIR / 'experiment_report.md'}")
    print(f"{sep}\n")


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def main():
    print("\n" + "=" * 70)
    print("  GLOBO RETENTION EXPERIMENT ANALYSIS PIPELINE")
    print("=" * 70 + "\n")

    results = {}

    # ------------------------------------------------------------------
    # 1. Load data
    # ------------------------------------------------------------------
    try:
        raw = load_all()
    except Exception as e:
        print(f"\n[FATAL] Data loading failed: {e}")
        traceback.print_exc()
        sys.exit(1)

    # ------------------------------------------------------------------
    # 2. Build analysis dataset
    # ------------------------------------------------------------------
    try:
        df = build_analysis_dataset(raw)
    except Exception as e:
        print(f"\n[FATAL] Cohort building failed: {e}")
        traceback.print_exc()
        sys.exit(1)

    # ------------------------------------------------------------------
    # 3. Descriptive analysis
    # ------------------------------------------------------------------
    try:
        results["descriptive"] = run_descriptive_analysis(
            df, other_campaigns=raw.get("other_campaigns")
        )
    except Exception as e:
        print(f"[ERROR] Descriptive analysis failed: {e}")
        traceback.print_exc()
        results["descriptive"] = {}

    # ------------------------------------------------------------------
    # 4. Core experiment analysis
    # ------------------------------------------------------------------
    try:
        results["experiment"] = run_experiment_analysis(df)
    except Exception as e:
        print(f"[ERROR] Experiment analysis failed: {e}")
        traceback.print_exc()
        results["experiment"] = {}

    # ------------------------------------------------------------------
    # 5. Model value analysis
    # ------------------------------------------------------------------
    try:
        results["model_value"] = run_model_value_analysis(df)
    except Exception as e:
        print(f"[ERROR] Model value analysis failed: {e}")
        traceback.print_exc()
        results["model_value"] = {}

    # ------------------------------------------------------------------
    # 6. Business impact
    # ------------------------------------------------------------------
    try:
        results["business"] = run_business_impact_analysis(df)
    except Exception as e:
        print(f"[ERROR] Business impact analysis failed: {e}")
        traceback.print_exc()
        results["business"] = {}

    # ------------------------------------------------------------------
    # 7. Contamination sensitivity
    # ------------------------------------------------------------------
    try:
        results["contamination"] = run_contamination_analysis(
            df, other_campaigns=raw.get("other_campaigns", None)
        )
    except Exception as e:
        print(f"[ERROR] Contamination analysis failed: {e}")
        traceback.print_exc()
        results["contamination"] = {}

    # ------------------------------------------------------------------
    # 8. Horizon analysis
    # ------------------------------------------------------------------
    try:
        results["horizon"] = run_horizon_analysis(df)
    except Exception as e:
        print(f"[ERROR] Horizon analysis failed: {e}")
        traceback.print_exc()
        results["horizon"] = {}

    # ------------------------------------------------------------------
    # 9. Reporting
    # ------------------------------------------------------------------
    try:
        results["plots"] = run_reporting(df, results)
    except Exception as e:
        print(f"[ERROR] Reporting failed: {e}")
        traceback.print_exc()
        results["plots"] = {}

    # ------------------------------------------------------------------
    # Terminal summary
    # ------------------------------------------------------------------
    print_terminal_summary(results)

    return results


if __name__ == "__main__":
    main()
