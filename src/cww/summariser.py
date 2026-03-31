"""
src/cww/summariser.py
Generates natural-language CWW summaries for customer segments.

A "summary" describes a group using the best-fitting quantified statement
across all risk levels, and formats it into human-readable insight text.
"""

from src.cww.truth_evaluator import evaluate_all_risk_levels, compute_truth
from src.config import CWW_QUANTIFIERS


def summarise_segment(
    scores: list[float],
    segment_label: str = "this segment",
) -> dict:
    """
    Generate full linguistic summary for a customer segment.

    Parameters
    ----------
    scores        : list of churn_risk_score floats
    segment_label : human label for the group (e.g. "Month-to-Month, New")

    Returns
    -------
    {
        "segment":      str,
        "n":            int,
        "mean_score":   float,
        "statements":   { low: {...}, medium: {...}, high: {...} },
        "headline":     str  — the single most truthful statement,
        "summary_text": str  — multi-line narrative,
    }
    """
    if not scores:
        return {
            "segment":      segment_label,
            "n":            0,
            "mean_score":   None,
            "statements":   {},
            "headline":     "No data available for this segment.",
            "summary_text": "",
        }

    import numpy as np
    mean_score = float(np.mean(scores))

    # Evaluate all risk levels
    statements = evaluate_all_risk_levels(scores)

    # Find the most truthful statement overall
    headline_entry = max(statements.values(), key=lambda x: x["truth_value"])
    headline = headline_entry["statement"]

    # Build narrative
    lines = [
        f"Segment: {segment_label}  (n={len(scores)}, mean risk={mean_score:.3f})",
        "",
    ]
    for term in ["high", "medium", "low"]:
        st = statements[term]
        bar = "█" * int(st["truth_value"] * 20)
        lines.append(
            f"  [{term:6s}] {st['quantifier'].replace('_',' '):12s} | "
            f"truth={st['truth_value']:.3f} | prop={st['proportion']:.3f} | {bar}"
        )
    lines.append("")
    lines.append(f"  → {headline}")

    return {
        "segment":      segment_label,
        "n":            len(scores),
        "mean_score":   round(mean_score, 4),
        "statements":   statements,
        "headline":     headline,
        "summary_text": "\n".join(lines),
    }


def summarise_all_segments(
    segment_scores: dict[str, list[float]],
) -> list[dict]:
    """
    Generate summaries for multiple named segments.

    Parameters
    ----------
    segment_scores : { segment_label: [churn_risk_score, ...] }

    Returns
    -------
    list of summary dicts, sorted by mean_score descending
    """
    summaries = []
    for label, scores in segment_scores.items():
        summary = summarise_segment(scores, segment_label=label)
        summaries.append(summary)

    summaries.sort(key=lambda s: s["mean_score"] or 0, reverse=True)
    return summaries


def print_summaries(summaries: list[dict]) -> None:
    """Pretty-print a list of segment summaries to stdout."""
    sep = "─" * 70
    for s in summaries:
        print(sep)
        print(s["summary_text"])
    print(sep)