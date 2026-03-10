"""
Project entry point for customer churn pipeline.

Usage examples:
    python main.py --mode train
    python main.py --mode evaluate
    python main.py --mode predict --input data/new_customers.csv --output artifacts/predictions.csv
    python main.py --mode all
"""

from pathlib import Path
import argparse
import sys


PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def main():
    parser = argparse.ArgumentParser(
        description="Run train/evaluate/predict pipeline for customer churn project."
    )
    parser.add_argument(
        "--mode",
        required=True,
        choices=["train", "evaluate", "predict", "all"],
        help="Pipeline mode to run.",
    )
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Input CSV for prediction mode (default: data/new_customers.csv).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output CSV for prediction mode (default: artifacts/predictions.csv).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Prediction threshold for churn class (used in predict mode).",
    )

    args = parser.parse_args()

    if args.mode in ("train", "all"):
        from model_training import run_training_pipeline

        print("\n[1/3] Running training pipeline...")
        run_training_pipeline()

    if args.mode in ("evaluate", "all"):
        from model_evaluation import run_evaluation_pipeline

        print("\n[2/3] Running evaluation pipeline...")
        run_evaluation_pipeline()

    if args.mode in ("predict", "all"):
        from model_prediction import run_prediction_pipeline, DEFAULT_THRESHOLD

        print("\n[3/3] Running prediction pipeline...")
        threshold = args.threshold if args.threshold is not None else DEFAULT_THRESHOLD
        run_prediction_pipeline(
            input_csv=args.input,
            output_csv=args.output,
            threshold=threshold,
        )

    print("\nPipeline run completed.")


if __name__ == "__main__":
    main()
