"""
config.py
---------
Central configuration: file paths, column constants, experiment parameters,
segment definitions, and output paths.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Root paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT.parent / "globo_synthetic_experiment"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Data files
# ---------------------------------------------------------------------------
DATA_FILES = {
    "customer_master":        DATA_DIR / "customer_master.csv",
    "baseline_features":      DATA_DIR / "baseline_features.csv",
    "daily_churn_scores":     DATA_DIR / "daily_churn_scores.csv",
    "eligible_population":    DATA_DIR / "eligible_population.csv",
    "experiment_assignments": DATA_DIR / "experiment_assignments.csv",
    "treatment_exposures":    DATA_DIR / "treatment_exposures.csv",
    "other_campaigns":        DATA_DIR / "other_campaigns.csv",
    "experiment_outcomes":    DATA_DIR / "experiment_outcomes.csv",
    "billing_events":         DATA_DIR / "billing_events.csv",
    "customer_value":         DATA_DIR / "customer_value.csv",
    "overall_summary":        DATA_DIR / "overall_summary.csv",
    "segment_summary":        DATA_DIR / "segment_summary_examples.csv",
    "data_dictionary":        DATA_DIR / "data_dictionary.json",
}

# ---------------------------------------------------------------------------
# Experiment parameters
# ---------------------------------------------------------------------------
EXPERIMENT_ID = "globo_retention_exp_001"
CONTROL_ARM   = "control"
TREATMENT_ARMS = ["email_marketing", "discount_offer", "personalized_reco"]
ALL_ARMS       = [CONTROL_ARM] + TREATMENT_ARMS

# Assignment date (frozen baseline)
ASSIGNMENT_DATE = "2025-03-01"

# ---------------------------------------------------------------------------
# Stratification / baseline variables (frozen at assignment)
# ---------------------------------------------------------------------------
STRAT_VARS = ["churn_decile", "engagement_level", "plan_type"]

# Churn decile groupings
HIGH_RISK_DECILES  = [8, 9, 10]
MID_RISK_DECILES   = [5, 6, 7]
LOW_RISK_DECILES   = [1, 2, 3, 4]

DECILE_RISK_MAP = {d: "high" for d in HIGH_RISK_DECILES}
DECILE_RISK_MAP.update({d: "mid"  for d in MID_RISK_DECILES})
DECILE_RISK_MAP.update({d: "low"  for d in LOW_RISK_DECILES})

# Engagement labels (as in data)
ENGAGEMENT_LEVELS = ["low", "medium", "high"]

# Plan types
PLAN_TYPES = ["basic", "premium"]

# ---------------------------------------------------------------------------
# Named micro-segments of interest
# ---------------------------------------------------------------------------
MICRO_SEGMENTS = {
    "high_risk_low_eng_basic": {
        "risk_group": "high",
        "engagement_level": "low",
        "plan_type": "basic",
        "label": "High-Risk + Low-Engagement + Basic",
    },
    "mid_risk_engaged_premium": {
        "risk_group": "mid",
        "engagement_level": "medium",   # "engaged" maps to medium/high
        "plan_type": "premium",
        "label": "Mid-Risk + Engaged + Premium",
        "engagement_alt": ["medium", "high"],  # accept medium or high
    },
    "low_risk_high_eng_premium": {
        "risk_group": "low",
        "engagement_level": "high",
        "plan_type": "premium",
        "label": "Low-Risk + High-Engagement + Premium",
    },
}

# Sparse-cell warning threshold (n per arm per segment)
SPARSE_CELL_THRESHOLD = 30

# ---------------------------------------------------------------------------
# Primary and secondary outcomes
# ---------------------------------------------------------------------------
PRIMARY_OUTCOME = "churn_30d_flag"
SECONDARY_OUTCOMES = [
    "churn_90d_flag",
    "post_sessions_30d",
    "realized_margin_30d",
    "realized_margin_90d",
]
ALL_OUTCOMES = [PRIMARY_OUTCOME] + SECONDARY_OUTCOMES

# ---------------------------------------------------------------------------
# Statistical testing
# ---------------------------------------------------------------------------
ALPHA            = 0.05        # significance level
CI_LEVEL         = 0.95        # confidence interval level
MIN_CELL_SIZE    = 30          # minimum n to run a test
BONFERRONI_ARMS  = len(TREATMENT_ARMS)  # number of comparisons for Bonferroni

# ---------------------------------------------------------------------------
# Output file names
# ---------------------------------------------------------------------------
ANALYSIS_DATASET_PATH      = OUTPUT_DIR / "analysis_dataset.csv"
BALANCE_TABLE_PATH         = OUTPUT_DIR / "balance_table.csv"
OVERALL_RESULTS_PATH       = OUTPUT_DIR / "overall_results.csv"
SEGMENT_RESULTS_PATH       = OUTPUT_DIR / "segment_results.csv"
MICROSEG_RESULTS_PATH      = OUTPUT_DIR / "microsegment_results.csv"
MODEL_VALUE_PATH           = OUTPUT_DIR / "model_value_analysis.csv"
REGRESSION_RESULTS_PATH    = OUTPUT_DIR / "regression_results.csv"
BUSINESS_IMPACT_PATH       = OUTPUT_DIR / "business_impact.csv"
CONTAMINATION_COMPARE_PATH = OUTPUT_DIR / "contamination_sensitivity.csv"
HORIZON_COMPARE_PATH       = OUTPUT_DIR / "horizon_comparison.csv"
REPORT_PATH                = OUTPUT_DIR / "experiment_report.md"
