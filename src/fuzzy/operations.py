"""
src/fuzzy/operations.py
Standard fuzzy set operations (t-norms, t-conorms, complement, aggregation).
All operate on scalar membership degrees (floats) or numpy arrays.
"""

import numpy as np


# ── T-norms (AND) ──────────────────────────────────────────────────────────────

def minimum(*args) -> float:
    """Zadeh minimum t-norm: AND = min(a, b, ...)"""
    return float(np.min(args))


def product(*args) -> float:
    """Algebraic product t-norm: AND = a * b * ..."""
    result = 1.0
    for a in args:
        result *= a
    return result


def lukasiewicz_and(*args) -> float:
    """Łukasiewicz t-norm: AND = max(0, a + b - 1)"""
    return float(max(0.0, sum(args) - (len(args) - 1)))


# ── T-conorms (OR) ────────────────────────────────────────────────────────────

def maximum(*args) -> float:
    """Zadeh maximum t-conorm: OR = max(a, b, ...)"""
    return float(np.max(args))


def probabilistic_sum(*args) -> float:
    """Probabilistic sum: OR = a + b - a*b"""
    result = 0.0
    for a in args:
        result = result + a - result * a
    return result


def lukasiewicz_or(*args) -> float:
    """Łukasiewicz t-conorm: OR = min(1, a + b)"""
    return float(min(1.0, sum(args)))


# ── Complement (NOT) ──────────────────────────────────────────────────────────

def complement(a: float) -> float:
    """Standard fuzzy complement: NOT a = 1 - a"""
    return 1.0 - float(a)


# ── Implication ───────────────────────────────────────────────────────────────

def mamdani_implication(antecedent_strength: float, consequent_mf: np.ndarray) -> np.ndarray:
    """
    Mamdani min-implication: clips the consequent MF at antecedent_strength.

    Parameters
    ----------
    antecedent_strength : float in [0, 1]
    consequent_mf       : np.ndarray of membership values

    Returns
    -------
    np.ndarray (clipped MF)
    """
    return np.fmin(antecedent_strength, consequent_mf)


# ── Aggregation ───────────────────────────────────────────────────────────────

def aggregate_max(*mfs: np.ndarray) -> np.ndarray:
    """Aggregate multiple clipped MFs via point-wise maximum (Mamdani standard)."""
    result = np.zeros_like(mfs[0])
    for mf in mfs:
        result = np.fmax(result, mf)
    return result


def aggregate_sum(*mfs: np.ndarray) -> np.ndarray:
    """Aggregate multiple clipped MFs via point-wise bounded sum."""
    result = np.zeros_like(mfs[0])
    for mf in mfs:
        result = np.fmin(1.0, result + mf)
    return result


# ── Convenience wrapper ───────────────────────────────────────────────────────

TNORM_MAP = {
    "min":         minimum,
    "product":     product,
    "lukasiewicz": lukasiewicz_and,
}

TCONORM_MAP = {
    "max":         maximum,
    "probsum":     probabilistic_sum,
    "lukasiewicz": lukasiewicz_or,
}


def apply_tnorm(method: str, *args) -> float:
    if method not in TNORM_MAP:
        raise ValueError(f"Unknown t-norm '{method}'. Choose from {list(TNORM_MAP)}")
    return TNORM_MAP[method](*args)


def apply_tconorm(method: str, *args) -> float:
    if method not in TCONORM_MAP:
        raise ValueError(f"Unknown t-conorm '{method}'. Choose from {list(TCONORM_MAP)}")
    return TCONORM_MAP[method](*args)