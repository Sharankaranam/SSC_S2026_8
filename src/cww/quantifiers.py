"""
src/cww/quantifiers.py
Zadeh-style proportional fuzzy quantifiers for Computing With Words.

A quantifier Q is modelled as a fuzzy set over [0, 1] (proportion space).
The standard S-shaped (linear ramp) quantifier is used:
    μ_Q(r) = 0              if r ≤ α
             (r - α)/(β-α)  if α < r < β
             1              if r ≥ β

where (α, β) are the quantifier's support boundaries from config.
"""

import numpy as np
from src.config import CWW_QUANTIFIERS


def quantifier_membership(q_name: str, proportion: float) -> float:
    """
    Compute membership of a proportion value in quantifier Q.

    Parameters
    ----------
    q_name     : quantifier name (must exist in CWW_QUANTIFIERS)
    proportion : float in [0, 1]  — e.g. fraction of customers in a group

    Returns
    -------
    float in [0, 1]
    """
    if q_name not in CWW_QUANTIFIERS:
        raise ValueError(f"Unknown quantifier '{q_name}'. Available: {list(CWW_QUANTIFIERS)}")

    alpha, beta = CWW_QUANTIFIERS[q_name]
    r = float(np.clip(proportion, 0.0, 1.0))

    if r <= alpha:
        return 0.0
    elif r >= beta:
        return 1.0
    else:
        return (r - alpha) / (beta - alpha)


def build_quantifier_mf(q_name: str, resolution: int = 200) -> tuple[np.ndarray, np.ndarray]:
    """
    Build the full MF array for a quantifier over [0, 1].

    Returns
    -------
    x  : np.ndarray  proportion axis
    mf : np.ndarray  membership values
    """
    x = np.linspace(0, 1, resolution)
    mf = np.array([quantifier_membership(q_name, r) for r in x])
    return x, mf


def all_quantifier_mfs(resolution: int = 200) -> dict:
    """
    Build MFs for all quantifiers in CWW_QUANTIFIERS.

    Returns
    -------
    { q_name: (x, mf) }
    """
    return {
        q: build_quantifier_mf(q, resolution)
        for q in CWW_QUANTIFIERS
    }


def best_quantifier(proportion: float) -> str:
    """
    Return the quantifier name with highest membership for a given proportion.
    Useful for converting a computed ratio into a linguistic label.
    """
    best_name, best_mu = None, -1.0
    for q_name in CWW_QUANTIFIERS:
        mu = quantifier_membership(q_name, proportion)
        if mu > best_mu:
            best_mu   = mu
            best_name = q_name
    return best_name