"""
src/pipeline/recommender.py
Maps churn risk scores/labels to actionable retention recommendations.
Also generates per-customer and per-segment output records.
"""

import pandas as pd
from src.config import RECOMMENDATIONS, RISK_THRESHOLDS


def recommend_for_score(score: float) -> dict:
    """
    Return the recommendation dict for a single churn_risk_score.

    Returns
    -------
    {
        "risk_label": str,
        "label":      str  (human-friendly label),
        "actions":    list[str],
        "score":      float,
    }
    """
    for label, (lo, hi) in RISK_THRESHOLDS.items():
        if lo <= score < hi:
            rec = RECOMMENDATIONS[label].copy()
            rec["risk_label"] = label
            rec["score"]      = round(score, 4)
            return rec

    # score == 1.0 edge case
    rec = RECOMMENDATIONS["high"].copy()
    rec["risk_label"] = "high"
    rec["score"]      = round(score, 4)
    return rec


def recommend_for_row(row: pd.Series) -> dict:
    """Wrapper for DataFrame.apply usage."""
    score = float(row.get("churn_risk_score", 0.5))
    return recommend_for_score(score)


def annotate_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add recommendation columns to a scored DataFrame.

    Adds:
        rec_label    : human-readable risk label
        rec_actions  : pipe-separated action string
    """
    df = df.copy()

    recs = df.apply(recommend_for_row, axis=1)
    df["rec_label"]   = recs.apply(lambda r: r["label"])
    df["rec_actions"] = recs.apply(lambda r: " | ".join(r["actions"]))

    return df


def top_at_risk(df: pd.DataFrame, n: int = 20) -> pd.DataFrame:
    """Return the top-N highest-risk customers with their recommendations."""
    cols = ["customerID", "churn_risk_score", "risk_label", "rec_label", "rec_actions"]
    available = [c for c in cols if c in df.columns]
    return (
        df[available]
        .sort_values("churn_risk_score", ascending=False)
        .head(n)
        .reset_index(drop=True)
    )


def segment_summary_table(
    df: pd.DataFrame,
    cww_summaries: list[dict],
) -> pd.DataFrame:
    """
    Build a segment-level summary table combining risk stats + CWW headlines.

    Parameters
    ----------
    df            : annotated DataFrame (with risk_label column)
    cww_summaries : output of summariser.summarise_all_segments()

    Returns
    -------
    pd.DataFrame with one row per segment
    """
    records = []
    for s in cww_summaries:
        records.append({
            "segment":       s["segment"],
            "n_customers":   s["n"],
            "mean_risk":     s.get("mean_score"),
            "cww_headline":  s.get("headline", ""),
        })
    return pd.DataFrame(records)


def export_results(df: pd.DataFrame, output_path: str) -> None:
    """Save the annotated DataFrame to CSV."""
    df.to_csv(output_path, index=False)
    print(f"[Recommender] Results saved → {output_path}")