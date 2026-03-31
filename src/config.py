"""
config.py
Central configuration for the Telecom Churn Fuzzy Inference + CWW Pipeline.
All thresholds, universe bounds, rule weights, and file paths live here.

Dataset: 440,833-row telecom churn dataset
Columns: CustomerID, Age, Gender, Tenure, Usage Frequency, Support Calls,
         Payment Delay, Subscription Type, Contract Length, Total Spend,
         Last Interaction, Churn
"""

from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR      = Path(__file__).resolve().parent.parent
DATA_DIR      = BASE_DIR / "data"
OUTPUT_DIR    = BASE_DIR / "outputs"
RAW_DATA_PATH = BASE_DIR / "data/raw/customer_churn_dataset-master.csv"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Column names (post-rename) ────────────────────────────────────────────────
FEATURE_COLS = [
    "tenure",           # months as customer                    [0, 72]
    "MonthlyCharges",   # TotalCharges / (tenure+1) proxy       [0, 120]
    "UsageRate",        # UsageFrequency normalised to [0, 10]  [0, 10]
    "NumServices",      # derived from SubscriptionType         [0, 8]
    "ContractType",     # Monthly=0, Quarterly=1, Annual=2      [0, 2]
    "SupportCalls",     # direct from dataset                   [0, 10]
]

TARGET_COL = "Churn"

# ── Universe of Discourse ─────────────────────────────────────────────────────
UNIVERSE = {
    "tenure":         (0, 72),
    "MonthlyCharges": (0, 120),
    "UsageRate":      (0, 10),
    "NumServices":    (0, 8),
    "ContractType":   (0, 2),
    "SupportCalls":   (0, 10),
    "churn_risk":     (0, 1),
}

# ── Membership Function Parameters ────────────────────────────────────────────
# type: "trimf"=triangular, "trapmf"=trapezoidal, "gaussmf"=(mean, sigma)
MF_PARAMS = {
    "tenure": {
        "new":   ("trimf",  [0,   0,  12]),
        "mid":   ("trimf",  [6,  24,  48]),
        "loyal": ("trapmf", [36, 54,  72, 72]),
    },
    "MonthlyCharges": {
        "low":    ("trimf",  [0,   0,  40]),
        "medium": ("trimf",  [25, 55,  85]),
        "high":   ("trapmf", [70, 90, 120, 120]),
    },
    "UsageRate": {
        "low":    ("trimf",  [0,  0,  3]),
        "medium": ("trimf",  [2,  5,  8]),
        "high":   ("trapmf", [6,  8, 10, 10]),
    },
    "NumServices": {
        "few":  ("trimf",  [0, 1, 3]),
        "some": ("trimf",  [2, 4, 6]),
        "many": ("trapmf", [5, 7, 8, 8]),   # fixed: was trimf [5,8,8]
    },
    # ContractType: gaussmf captures uncertainty at category boundaries
    # Monthly(0), Quarterly(1), Annual(2) — gaussian spread σ=0.35
    "ContractType": {
        "monthly":   ("gaussmf", [0, 0.35]),
        "quarterly": ("gaussmf", [1, 0.35]),
        "annual":    ("gaussmf", [2, 0.35]),
    },
    "SupportCalls": {
        "few":      ("trimf",  [0, 0, 3]),
        "moderate": ("trimf",  [2, 5, 8]),
        "many":     ("trapmf", [6, 8, 10, 10]),
    },
    "churn_risk": {
        "low":    ("trapmf", [0,    0,    0.25, 0.40]),
        "medium": ("trimf",  [0.30, 0.50, 0.70]),
        "high":   ("trapmf", [0.60, 0.75, 1.0,  1.0]),
    },
}

# ── Defuzzification ───────────────────────────────────────────────────────────
DEFUZZ_METHOD = "centroid"

# ── Rule Weights ──────────────────────────────────────────────────────────────
# Weights derived via certainty factor (CF) method — Shortliffe & Buchanan (1975)
# CF proportional to churn lift observed per feature in telecom literature
RULE_WEIGHTS = {
    "contract_tenure":   0.90,  # CF≈0.90 — contract type is top churn predictor
    "support_charges":   0.85,  # CF≈0.85 — service friction × cost
    "usage_services":    0.75,  # CF≈0.75 — disengagement signal
    "tenure_charges":    0.80,  # CF≈0.80 — sticker shock (new + expensive)
    "support_tenure":    0.70,  # CF≈0.70 — early frustration
}

# ── CWW Quantifiers ───────────────────────────────────────────────────────────
# Zadeh (1983) proportional quantifiers — linear ramp model
# (alpha, beta): μ_Q(r) = 0 if r≤α, (r-α)/(β-α) if α<r<β, 1 if r≥β
CWW_QUANTIFIERS = {
    "almost_all": (0.80, 1.00),
    "most":       (0.60, 1.00),
    "many":       (0.40, 0.80),
    "some":       (0.20, 0.50),
    "few":        (0.05, 0.30),  # α=0.05 guards against zero-division edge case
}

# ── Risk Thresholds ───────────────────────────────────────────────────────────
RISK_THRESHOLDS = {
    "low":    (0.00, 0.35),
    "medium": (0.35, 0.65),
    "high":   (0.65, 1.00),
}

# ── Recommendations ───────────────────────────────────────────────────────────
RECOMMENDATIONS = {
    "low": {
        "label":   "Low Churn Risk",
        "actions": [
            "Send a loyalty appreciation message.",
            "Offer an optional service bundle upgrade.",
            "Schedule a satisfaction survey in 90 days.",
        ],
    },
    "medium": {
        "label":   "Medium Churn Risk",
        "actions": [
            "Proactively offer a discounted contract renewal.",
            "Assign a dedicated support agent for next interaction.",
            "Send personalised offers based on usage pattern.",
            "Invite to loyalty rewards programme.",
        ],
    },
    "high": {
        "label":   "High Churn Risk",
        "actions": [
            "Escalate to retention specialist immediately.",
            "Offer a significant discount or free month.",
            "Propose contract upgrade with added benefits.",
            "Schedule a direct outreach call within 48 hours.",
            "Review and resolve any outstanding support tickets.",
        ],
    },
}

# ── Runtime ───────────────────────────────────────────────────────────────────
VERBOSE     = True
SAMPLE_SIZE = 1000   # set to None for full dataset