"""
src/fuzzy/rule_base.py
Mamdani fuzzy rule base for telecom churn risk inference.

Rule format:
    {
        "id":          str,
        "antecedents": [(var, term, negated), ...],
        "connective":  "AND" | "OR",
        "consequent":  (var, term),
        "weight":      float in [0, 1],   # certainty factor
        "description": str,
    }

Connectives supported: AND (min t-norm), OR (max t-conorm)
Negation supported:    set negated=True  (standard complement 1-μ)
"""

from src.fuzzy.membership import membership_degree
from src.fuzzy.operations  import minimum, maximum, complement, mamdani_implication
from src.config             import RULE_WEIGHTS


RULES = [
    # ═══════════════════════════════════════════════════════════
    #  HIGH CHURN RISK RULES
    # ═══════════════════════════════════════════════════════════

    # R01: Monthly contract + new customer → strongest churn signal
    {
        "id": "R01",
        "antecedents": [
            ("ContractType", "monthly", False),
            ("tenure",       "new",     False),
        ],
        "connective": "AND",
        "consequent": ("churn_risk", "high"),
        "weight": RULE_WEIGHTS["contract_tenure"],
        "description": "New monthly-contract customers — highest churn risk.",
    },
    # R02: Many support calls + high charges → friction-driven churn
    {
        "id": "R02",
        "antecedents": [
            ("SupportCalls",   "many", False),
            ("MonthlyCharges", "high", False),
        ],
        "connective": "AND",
        "consequent": ("churn_risk", "high"),
        "weight": RULE_WEIGHTS["support_charges"],
        "description": "High support calls with high charges — friction churn.",
    },
    # R03: Low usage + few services → disengaged customer
    {
        "id": "R03",
        "antecedents": [
            ("UsageRate",   "low", False),
            ("NumServices", "few", False),
        ],
        "connective": "AND",
        "consequent": ("churn_risk", "high"),
        "weight": RULE_WEIGHTS["usage_services"],
        "description": "Low usage and few services — disengaged, high churn risk.",
    },
    # R04: New customer + high charges → sticker shock
    {
        "id": "R04",
        "antecedents": [
            ("tenure",         "new",  False),
            ("MonthlyCharges", "high", False),
        ],
        "connective": "AND",
        "consequent": ("churn_risk", "high"),
        "weight": RULE_WEIGHTS["tenure_charges"],
        "description": "New customer with high charges — sticker shock churn.",
    },
    # R05: Many support calls + new tenure → early frustration
    {
        "id": "R05",
        "antecedents": [
            ("SupportCalls", "many", False),
            ("tenure",       "new",  False),
        ],
        "connective": "AND",
        "consequent": ("churn_risk", "high"),
        "weight": RULE_WEIGHTS["support_tenure"],
        "description": "Many calls early in tenure — frustrated new customer.",
    },
    # R06 [OR rule]: High charges OR many support calls alone signals risk
    # Demonstrates OR connective — either condition sufficient to raise concern
    {
        "id": "R06",
        "antecedents": [
            ("MonthlyCharges", "high", False),
            ("SupportCalls",   "many", False),
        ],
        "connective": "OR",
        "consequent": ("churn_risk", "high"),
        "weight": 0.65,
        "description": "OR rule: high charges OR many support calls → elevated risk.",
    },
    # R07 [NOT rule]: Low usage AND NOT loyal tenure → at-risk disengaged
    # Demonstrates negation — catches mid-tenure disengaged customers
    {
        "id": "R07",
        "antecedents": [
            ("UsageRate", "low",   False),
            ("tenure",    "loyal", True),   # NOT loyal
        ],
        "connective": "AND",
        "consequent": ("churn_risk", "high"),
        "weight": 0.70,
        "description": "NOT rule: low usage AND NOT loyal tenure → disengaged risk.",
    },

    # ═══════════════════════════════════════════════════════════
    #  MEDIUM CHURN RISK RULES
    # ═══════════════════════════════════════════════════════════

    # R08: Quarterly contract + mid tenure → moderate commitment zone
    {
        "id": "R08",
        "antecedents": [
            ("ContractType", "quarterly", False),
            ("tenure",       "mid",       False),
        ],
        "connective": "AND",
        "consequent": ("churn_risk", "medium"),
        "weight": 0.75,
        "description": "Quarterly contract, mid tenure — moderate risk zone.",
    },
    # R09: Moderate support + medium charges → watch zone
    {
        "id": "R09",
        "antecedents": [
            ("SupportCalls",   "moderate", False),
            ("MonthlyCharges", "medium",   False),
        ],
        "connective": "AND",
        "consequent": ("churn_risk", "medium"),
        "weight": 0.70,
        "description": "Moderate support activity with medium charges.",
    },
    # R10: Medium usage + some services → average engagement
    {
        "id": "R10",
        "antecedents": [
            ("UsageRate",   "medium", False),
            ("NumServices", "some",   False),
        ],
        "connective": "AND",
        "consequent": ("churn_risk", "medium"),
        "weight": 0.65,
        "description": "Average usage and services — medium risk profile.",
    },
    # R11 [OR rule]: Monthly contract OR new tenure alone is concerning
    {
        "id": "R11",
        "antecedents": [
            ("ContractType", "monthly", False),
            ("tenure",       "new",     False),
        ],
        "connective": "OR",
        "consequent": ("churn_risk", "medium"),
        "weight": 0.55,
        "description": "OR rule: monthly contract OR new tenure → moderate concern.",
    },

    # ═══════════════════════════════════════════════════════════
    #  LOW CHURN RISK RULES
    # ═══════════════════════════════════════════════════════════

    # R12: Annual contract + loyal tenure → strongest retention signal
    {
        "id": "R12",
        "antecedents": [
            ("ContractType", "annual", False),
            ("tenure",       "loyal",  False),
        ],
        "connective": "AND",
        "consequent": ("churn_risk", "low"),
        "weight": 0.95,
        "description": "Annual contract + loyal tenure — very low churn risk.",
    },
    # R13: Few support calls + many services → satisfied, embedded customer
    {
        "id": "R13",
        "antecedents": [
            ("SupportCalls", "few",  False),
            ("NumServices",  "many", False),
        ],
        "connective": "AND",
        "consequent": ("churn_risk", "low"),
        "weight": 0.85,
        "description": "Low support needs, highly subscribed — satisfied customer.",
    },
    # R14: High usage + loyal tenure → deeply engaged long-term user
    {
        "id": "R14",
        "antecedents": [
            ("UsageRate", "high",  False),
            ("tenure",    "loyal", False),
        ],
        "connective": "AND",
        "consequent": ("churn_risk", "low"),
        "weight": 0.88,
        "description": "High usage + loyal tenure — strongly retained customer.",
    },
    # R15: Low charges + few support calls + loyal tenure → low-friction loyal
    {
        "id": "R15",
        "antecedents": [
            ("MonthlyCharges", "low",   False),
            ("SupportCalls",   "few",   False),
            ("tenure",         "loyal", False),
        ],
        "connective": "AND",
        "consequent": ("churn_risk", "low"),
        "weight": 0.80,
        "description": "Long-tenure, low-bill, low-friction — loyal customer.",
    },
    # R16 [NOT rule]: NOT monthly contract AND high usage → committed engaged user
    {
        "id": "R16",
        "antecedents": [
            ("ContractType", "monthly", True),   # NOT monthly
            ("UsageRate",    "high",    False),
        ],
        "connective": "AND",
        "consequent": ("churn_risk", "low"),
        "weight": 0.78,
        "description": "NOT rule: NOT monthly contract AND high usage → retained.",
    },
]


# ── Rule Firing Engine ────────────────────────────────────────────────────────

def _fire_antecedents(antecedents: list, connective: str, inputs: dict) -> float:
    degrees = []
    for (var, term, negated) in antecedents:
        if var not in inputs:
            raise KeyError(f"Rule expects input '{var}' but it was not provided.")
        mu = membership_degree(var, term, inputs[var])
        if negated:
            mu = complement(mu)
        degrees.append(mu)

    if connective == "AND":
        return minimum(*degrees)
    elif connective == "OR":
        return maximum(*degrees)
    else:
        raise ValueError(f"Unknown connective '{connective}'")


def evaluate_rules(inputs: dict) -> list[dict]:
    """
    Fire all rules against crisp inputs.
    Returns list of fired rule dicts with weighted strength.
    """
    fired = []
    for rule in RULES:
        strength = _fire_antecedents(
            rule["antecedents"],
            rule["connective"],
            inputs,
        )
        fired.append({
            "id":               rule["id"],
            "strength":         strength * rule["weight"],
            "raw_strength":     strength,
            "weight":           rule["weight"],
            "connective":       rule["connective"],
            "consequent_var":   rule["consequent"][0],
            "consequent_term":  rule["consequent"][1],
            "description":      rule["description"],
        })
    return fired


def summarise_fired_rules(fired: list[dict]) -> dict:
    """Group fired rules by consequent term for quick inspection."""
    summary = {}
    for r in fired:
        term = r["consequent_term"]
        if term not in summary:
            summary[term] = []
        summary[term].append({
            "id":       r["id"],
            "strength": round(r["strength"], 4),
            "connective": r["connective"],
        })
    return summary