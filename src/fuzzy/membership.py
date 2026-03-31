"""
src/fuzzy/membership.py
Membership function construction using skfuzzy.
Reads MF_PARAMS from config and builds numpy arrays over each variable's universe.
"""

import numpy as np
import skfuzzy as fuzz
from src.config import UNIVERSE, MF_PARAMS


def _linspace(var: str, resolution: int = 500) -> np.ndarray:
    lo, hi = UNIVERSE[var]
    return np.linspace(lo, hi, resolution)


def build_mf(var: str, term: str, x: np.ndarray = None) -> tuple[np.ndarray, np.ndarray]:
    """
    Build a single membership function.

    Returns
    -------
    x : np.ndarray   universe array
    mf : np.ndarray  membership degrees in [0, 1]
    """
    if x is None:
        x = _linspace(var)

    mf_type, params = MF_PARAMS[var][term]

    if mf_type == "trimf":
        mf = fuzz.trimf(x, params)
    elif mf_type == "trapmf":
        mf = fuzz.trapmf(x, params)
    elif mf_type == "gaussmf":
        mean, sigma = params
        mf = fuzz.gaussmf(x, mean, sigma)
    else:
        raise ValueError(f"Unknown MF type '{mf_type}' for {var}.{term}")

    return x, mf


def build_all_mfs(resolution: int = 500) -> dict:
    """
    Build every MF defined in MF_PARAMS.

    Returns
    -------
    mfs : dict
        { var: { term: (x, mf_array) } }
    """
    mfs = {}
    for var, terms in MF_PARAMS.items():
        x = _linspace(var, resolution)
        mfs[var] = {}
        for term in terms:
            _, mf = build_mf(var, term, x)
            mfs[var][term] = (x, mf)
    return mfs


def membership_degree(var: str, term: str, value: float) -> float:
    """
    Compute μ(value) for a specific variable/term.

    Parameters
    ----------
    var   : variable name (must exist in MF_PARAMS)
    term  : linguistic term (e.g. "high", "low")
    value : crisp input

    Returns
    -------
    float in [0, 1]
    """
    x, mf = build_mf(var, term)
    return float(fuzz.interp_membership(x, mf, value))


def fuzzify(var: str, value: float) -> dict[str, float]:
    """
    Fuzzify a single crisp value for all terms of a variable.

    Returns
    -------
    { term: membership_degree }
    """
    return {
        term: membership_degree(var, term, value)
        for term in MF_PARAMS[var]
    }