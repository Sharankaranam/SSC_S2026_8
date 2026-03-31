"""
src/pipeline/evaluator.py
Runs fuzzy inference over every row of the preprocessed DataFrame.
Produces a churn_risk_score column and a risk_label column.
"""

import pandas as pd
import numpy as np
from tqdm import tqdm
from src.fuzzy.defuzzification import run_inference
from src.config import FEATURE_COLS, RISK_THRESHOLDS, VERBOSE, SAMPLE_SIZE


def _row_to_inputs(row: pd.Series) -> dict:
    """Extract the inference input dict from a DataFrame row."""
    cols = ["tenure", "MonthlyCharges", "UsageRate", "NumServices",
            "ContractType", "SupportCalls"]
    return {c: float(row[c]) for c in cols if c in row.index}


def score_risk_label(score: float) -> str:
    """Convert a crisp score to a categorical label per config thresholds."""
    for label, (lo, hi) in RISK_THRESHOLDS.items():
        if lo <= score < hi:
            return label
    return "high"   # catch-all for score == 1.0


def evaluate_dataframe(
    df: pd.DataFrame,
    sample_size: int = None,
    verbose: bool = None,
) -> pd.DataFrame:
    """
    Run fuzzy inference on every row.

    Parameters
    ----------
    df          : preprocessed DataFrame from preprocessor.preprocess()
    sample_size : if set, only process first N rows (useful for dev/testing)
    verbose     : override config VERBOSE

    Returns
    -------
    df with added columns:
        churn_risk_score  float in [0, 1]
        risk_label        "low" | "medium" | "high"
    """
    verbose     = VERBOSE if verbose is None else verbose
    sample_size = sample_size or SAMPLE_SIZE

    if sample_size and len(df) > sample_size:
        if verbose:
            print(f"[Evaluator] Sampling {sample_size:,} rows from {len(df):,}")
        df = df.sample(n=sample_size, random_state=42).copy()
    else:
        df = df.copy()

    scores = []
    iterator = tqdm(df.iterrows(), total=len(df), desc="Scoring") if verbose else df.iterrows()

    for _, row in iterator:
        try:
            inputs = _row_to_inputs(row)
            result = run_inference(inputs)
            scores.append(result["churn_risk_score"])
        except Exception as e:
            scores.append(0.5)   # fallback neutral score
            if verbose:
                print(f"  [Warning] Inference failed for row: {e}")

    df["churn_risk_score"] = scores
    df["risk_label"]       = df["churn_risk_score"].apply(score_risk_label)

    if verbose:
        print(f"\n[Evaluator] Score distribution:")
        print(df["risk_label"].value_counts().to_string())
        print(f"  Mean score: {df['churn_risk_score'].mean():.4f}")

    return df


def build_segment_scores(df: pd.DataFrame) -> dict:
    """
    Group scored customers into segments for CWW analysis.
    Segments by: ContractType × tenure_label

    Returns
    -------
    { segment_label: [churn_risk_score, ...] }
    """
    df = df.copy()

    # Bin tenure into labels
    df["tenure_label"] = pd.cut(
        df["tenure"],
        bins=[0, 12, 36, 72],
        labels=["new", "mid", "loyal"],
        include_lowest=True,
    )

    # Map ContractType ordinal back to label
    contract_map = {0: "M2M", 1: "1yr", 2: "2yr"}
    if "ContractType" in df.columns:
        df["contract_label"] = df["ContractType"].round().astype(int).map(contract_map)
    elif "Contract" in df.columns:
        df["contract_label"] = df["Contract"]
    else:
        df["contract_label"] = "Unknown"

    segment_scores = {}
    for (contract, tenure), group in df.groupby(["contract_label", "tenure_label"]):
        label = f"{contract} | {tenure}"
        segment_scores[label] = group["churn_risk_score"].tolist()

    return segment_scores