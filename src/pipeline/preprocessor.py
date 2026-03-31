"""
src/pipeline/preprocessor.py
Loads raw telecom churn CSV, cleans it, engineers features,
and returns a DataFrame ready for fuzzy inference.

Dataset columns: CustomerID, Age, Gender, Tenure, Usage Frequency,
Support Calls, Payment Delay, Subscription Type, Contract Length,
Total Spend, Last Interaction, Churn
"""

import pandas as pd
import numpy as np
from pathlib import Path
from src.config import RAW_DATA_PATH, TARGET_COL, UNIVERSE, VERBOSE


def load_raw(path: Path = None) -> pd.DataFrame:
    path = path or RAW_DATA_PATH
    df = pd.read_csv(path)
    if VERBOSE:
        print(f"[Preprocessor] Loaded {len(df):,} rows from {path.name}")
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Rename columns to pipeline-standard names
    df = df.rename(columns={
        "Tenure":            "tenure",
        "Support Calls":     "SupportCalls",
        "Total Spend":       "TotalCharges",
        "Contract Length":   "Contract",
        "Usage Frequency":   "UsageFrequency",
        "Payment Delay":     "PaymentDelay",
        "Subscription Type": "SubscriptionType",
        "Last Interaction":  "LastInteraction",
        "CustomerID":        "customerID",
    })

    # Coerce numerics
    for col in ["tenure", "SupportCalls", "TotalCharges", "UsageFrequency",
                "PaymentDelay", "LastInteraction"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Drop nulls on required columns
    required = ["tenure", "SupportCalls", "TotalCharges", "UsageFrequency",
                "Contract", "Churn"]
    required = [c for c in required if c in df.columns]
    before = len(df)
    df = df.dropna(subset=required)
    if VERBOSE:
        print(f"[Preprocessor] Dropped {before - len(df):,} null rows → {len(df):,} remain")

    # Encode Churn — handles both 0/1 int and "Yes"/"No" string
    if "Churn" in df.columns:
        if df["Churn"].dtype == object:
            df["Churn_binary"] = (df["Churn"].str.strip().str.lower() == "yes").astype(int)
        else:
            df["Churn_binary"] = df["Churn"].astype(int)

    return df


def encode_contract(df: pd.DataFrame) -> pd.DataFrame:
    """
    Contract Length → ContractType ordinal
    Monthly=0  (highest risk — shortest commitment)
    Quarterly=1 (medium risk)
    Annual=2   (lowest risk — longest commitment)
    """
    df = df.copy()
    if "Contract" in df.columns and "ContractType" not in df.columns:
        if df["Contract"].dtype == object:
            mapping = {
                "monthly":   0,
                "quarterly": 1,
                "annual":    2, "yearly": 2, "one year": 2,
                "two year":  2, "biennial": 2,
            }
            df["ContractType"] = (
                df["Contract"].str.strip().str.lower()
                .map(mapping)
                .fillna(0)
                .astype(float)
            )
        else:
            # Already numeric — normalise to 0–2
            mn, mx = df["Contract"].min(), df["Contract"].max()
            df["ContractType"] = (
                ((df["Contract"] - mn) / max(mx - mn, 1) * 2)
                .round().clip(0, 2).astype(float)
            )
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # ── UsageRate ─────────────────────────────────────────────────────────────
    # Normalise UsageFrequency (raw counts) to [0, 10] universe
    if "UsageRate" not in df.columns:
        uf = df["UsageFrequency"]
        mn, mx = uf.min(), uf.max()
        df["UsageRate"] = ((uf - mn) / max(mx - mn, 1) * 10).clip(0, 10)

    # ── MonthlyCharges proxy ──────────────────────────────────────────────────
    # TotalCharges / (tenure + 1) gives a per-month spend estimate
    if "MonthlyCharges" not in df.columns:
        df["MonthlyCharges"] = (
            df["TotalCharges"] / (df["tenure"] + 1)
        ).clip(0, 120)

    # ── NumServices from SubscriptionType ────────────────────────────────────
    # Basic=1–3 services, Standard=4–5, Premium=6–8
    # Use a continuous spread within each tier + small noise for realism
    if "NumServices" not in df.columns and "SubscriptionType" in df.columns:
        rng = np.random.default_rng(seed=42)
        tier_map = {"basic": (1, 3), "standard": (4, 5), "premium": (6, 8)}
        def sample_services(sub_type):
            lo, hi = tier_map.get(str(sub_type).strip().lower(), (3, 5))
            return float(rng.integers(lo, hi + 1))
        df["NumServices"] = df["SubscriptionType"].apply(sample_services)

    # ── SupportCalls — already in dataset, just ensure float ─────────────────
    if "SupportCalls" in df.columns:
        df["SupportCalls"] = df["SupportCalls"].clip(0, 10).astype(float)
    else:
        df["SupportCalls"] = 0.0

    # ── PaymentDelay — normalise to [0, 10] for fuzzy universe ───────────────
    # Raw range is 0–30 days; map to 0–10 score
    if "PaymentDelay" in df.columns and "PaymentDelayScore" not in df.columns:
        df["PaymentDelayScore"] = (df["PaymentDelay"] / 3.0).clip(0, 10)

    return df


def clip_to_universe(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for var, (lo, hi) in UNIVERSE.items():
        if var in df.columns and var != "churn_risk":
            df[var] = df[var].clip(lo, hi)
    return df


def preprocess(path: Path = None) -> pd.DataFrame:
    df = load_raw(path)
    df = clean(df)
    df = encode_contract(df)
    df = engineer_features(df)
    df = clip_to_universe(df)
    if VERBOSE:
        print(f"[Preprocessor] Final shape: {df.shape}")
        print(f"[Preprocessor] Churn rate : {df['Churn_binary'].mean():.2%}")
        # Show contract distribution so we can verify encoding
        if "ContractType" in df.columns:
            ct = df["ContractType"].value_counts().sort_index()
            labels = {0: "Monthly", 1: "Quarterly", 2: "Annual"}
            for k, v in ct.items():
                print(f"  ContractType {int(k)} ({labels.get(int(k),'?')}): {v:,}")
    return df