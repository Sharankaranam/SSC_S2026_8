"""
src/fuzzy/defuzzification.py
Defuzzification via Mamdani implication + max aggregation + centroid.
"""

import numpy as np
import skfuzzy as fuzz
from src.config            import UNIVERSE, DEFUZZ_METHOD
from src.fuzzy.membership  import build_mf
from src.fuzzy.operations  import mamdani_implication, aggregate_max


def build_output_universe(resolution: int = 500) -> np.ndarray:
    lo, hi = UNIVERSE["churn_risk"]
    return np.linspace(lo, hi, resolution)


def aggregate_consequents(fired_rules: list[dict], resolution: int = 500) -> tuple:
    x_out      = build_output_universe(resolution)
    aggregated = np.zeros_like(x_out)

    for rule in fired_rules:
        if rule["consequent_var"] != "churn_risk":
            continue
        if rule["strength"] <= 0:
            continue
        _, mf    = build_mf("churn_risk", rule["consequent_term"], x_out)
        clipped  = mamdani_implication(rule["strength"], mf)
        aggregated = aggregate_max(aggregated, clipped)

    return x_out, aggregated


def defuzzify(x_out: np.ndarray, aggregated: np.ndarray, method: str = None) -> float:
    method = method or DEFUZZ_METHOD

    if aggregated.max() <= 0:
        # Theoretically correct: no rule fired → no evidence of churn → 0.0
        # (not 0.5 — that would imply medium risk with zero evidence)
        return 0.0

    try:
        score = fuzz.defuzz(x_out, aggregated, method)
    except Exception as e:
        raise RuntimeError(f"Defuzzification failed (method='{method}'): {e}")

    return float(np.clip(score, 0.0, 1.0))


def run_inference(inputs: dict, method: str = None) -> dict:
    """
    End-to-end Mamdani fuzzy inference for a single customer record.

    Returns
    -------
    {
        "churn_risk_score": float in [0,1],
        "fired_rules":      list[dict],
        "x_out":            np.ndarray,
        "aggregated_mf":    np.ndarray,
    }
    """
    from src.fuzzy.rule_base import evaluate_rules

    fired      = evaluate_rules(inputs)
    x_out, agg = aggregate_consequents(fired)
    score      = defuzzify(x_out, agg, method)

    return {
        "churn_risk_score": score,
        "fired_rules":      fired,
        "x_out":            x_out,
        "aggregated_mf":    agg,
    }