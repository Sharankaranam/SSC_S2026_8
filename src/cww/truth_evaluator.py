"""
src/cww/truth_evaluator.py
Computes the truth value of a fuzzy quantified statement:

    "Q customers have churn_risk R"

Using Zadeh's fuzzy syllogism / GCQ approach:
    T(Q A's are B) = μ_Q ( Σ μ_B(x_i) / n )

where:
    Q    = fuzzy quantifier (e.g. "most")
    A    = a crisp group/population (all rows in a segment)
    B    = a fuzzy predicate (e.g. "high churn risk")
    x_i  = individual churn_risk_score
    n    = group size
"""

import numpy as np
from src.cww.quantifiers   import quantifier_membership, best_quantifier
from src.fuzzy.membership  import membership_degree


def compute_truth(
    scores: list[float],
    risk_term: str,
    quantifier: str,
) -> dict:
    """
    Evaluate: "Q customers in this group have [risk_term] churn risk."

    Parameters
    ----------
    scores     : list of crisp churn_risk_score values for the group
    risk_term  : "low" | "medium" | "high"
    quantifier : quantifier name from CWW_QUANTIFIERS

    Returns
    -------
    {
        "statement":   natural language string,
        "proportion":  float — fraction of customers satisfying B,
        "truth_value": float in [0, 1],
        "quantifier":  str,
        "risk_term":   str,
        "n":           int,
    }
    """
    if len(scores) == 0:
        return {
            "statement":   "No customers to evaluate.",
            "proportion":  0.0,
            "truth_value": 0.0,
            "quantifier":  quantifier,
            "risk_term":   risk_term,
            "n":           0,
        }

    # μ_B(x_i) for each customer
    memberships = [membership_degree("churn_risk", risk_term, s) for s in scores]

    # proportion r = (Σ μ_B) / n   [Zadeh's GCQ]
    proportion = float(np.mean(memberships))

    # truth value = μ_Q(r)
    truth_value = quantifier_membership(quantifier, proportion)

    statement = (
        f'"{quantifier.replace("_", " ").capitalize()} customers '
        f'in this segment have {risk_term} churn risk." '
        f'[truth={truth_value:.3f}]'
    )

    return {
        "statement":   statement,
        "proportion":  round(proportion, 4),
        "truth_value": round(truth_value, 4),
        "quantifier":  quantifier,
        "risk_term":   risk_term,
        "n":           len(scores),
    }


def best_truth_statement(scores: list[float], risk_term: str) -> dict:
    """
    Find the quantifier that best (highest truth) describes the group
    for a given risk_term.
    """
    from src.config import CWW_QUANTIFIERS

    best = {"truth_value": -1.0}
    for q_name in CWW_QUANTIFIERS:
        result = compute_truth(scores, risk_term, q_name)
        if result["truth_value"] > best["truth_value"]:
            best = result
    return best


def evaluate_all_risk_levels(scores: list[float]) -> dict:
    """
    For each risk level (low/medium/high), find the best-fitting
    quantifier and return all truth statements.

    Returns
    -------
    { "low": {...}, "medium": {...}, "high": {...} }
    """
    return {
        term: best_truth_statement(scores, term)
        for term in ["low", "medium", "high"]
    }