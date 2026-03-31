"""
main.py
Telecom Churn Fuzzy Inference + CWW Pipeline
=============================================
Entry point. Runs:
  1. Preprocessing
  2. Fuzzy inference (scoring)
  3. CWW linguistic summarisation
  4. Recommendation generation
  5. CSV export

Usage:
    python main.py                        # full run with SAMPLE_SIZE from config
    python main.py --full                 # process entire dataset
    python main.py --sample 500           # process 500 rows
    python main.py --data path/to/csv     # custom data path
"""

import argparse
import sys
import time
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.config import OUTPUT_DIR, VERBOSE
from src.pipeline.preprocessor import preprocess
from src.pipeline.evaluator    import evaluate_dataframe, build_segment_scores
from src.pipeline.recommender  import annotate_dataframe, top_at_risk, export_results
from src.cww.summariser        import summarise_all_segments, print_summaries


def parse_args():
    parser = argparse.ArgumentParser(description="Telecom Churn Fuzzy + CWW Pipeline")
    parser.add_argument("--data",   type=str, default=None,  help="Path to raw CSV")
    parser.add_argument("--sample", type=int, default=None,  help="Number of rows to process")
    parser.add_argument("--full",   action="store_true",     help="Process full dataset")
    parser.add_argument("--quiet",  action="store_true",     help="Suppress verbose output")
    return parser.parse_args()


def main():
    args = parse_args()
    start = time.time()

    # Override config verbosity if requested
    import src.config as cfg
    if args.quiet:
        cfg.VERBOSE = False

    data_path   = Path(args.data) if args.data else None
    sample_size = None if args.full else (args.sample or cfg.SAMPLE_SIZE)

    print("=" * 60)
    print("  Telecom Churn Fuzzy + CWW Pipeline")
    print("=" * 60)

    # ── Step 1: Preprocess ────────────────────────────────────────
    print("\n[1/4] Preprocessing...")
    df = preprocess(path=data_path)

    # ── Step 2: Fuzzy Inference ───────────────────────────────────
    print("\n[2/4] Running fuzzy inference...")
    df_scored = evaluate_dataframe(df, sample_size=sample_size)

    # ── Step 3: CWW Summarisation ─────────────────────────────────
    print("\n[3/4] Computing CWW linguistic summaries...")
    segment_scores = build_segment_scores(df_scored)
    cww_summaries  = summarise_all_segments(segment_scores)

    print("\n── CWW Segment Summaries ──────────────────────────────────")
    print_summaries(cww_summaries)

    # ── Step 4: Recommendations ───────────────────────────────────
    print("\n[4/4] Generating recommendations...")
    df_final = annotate_dataframe(df_scored)

    print("\n── Top 10 Highest-Risk Customers ──────────────────────────")
    top = top_at_risk(df_final, n=10)
    print(top.to_string(index=False))

    # ── Export ────────────────────────────────────────────────────
    out_path = OUTPUT_DIR / "churn_scored_results.csv"
    export_results(df_final, str(out_path))

    elapsed = time.time() - start
    print(f"\n✓ Pipeline complete in {elapsed:.1f}s")
    print(f"  Output → {out_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()