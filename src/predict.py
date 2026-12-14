"""Score a CSV with the exact training pipeline and saved decision threshold.

Run from anywhere with `python src/predict.py --input data/test.csv --output artifacts/predictions.csv`
or `python -m src.predict ...`; the default model is artifacts/model.joblib next to this package.
Each option can also be set with an environment variable (BATCH_INPUT, BATCH_OUTPUT, MODEL_PATH), the
usual way to configure a Cloud Run Job; command-line arguments take precedence.
"""

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib  # noqa: E402
import pandas as pd  # noqa: E402

from src.features import ID, unseen_nominal_values, validate_frame  # noqa: E402


def score(frame, bundle):
    """Return Employee ID, attrition_probability and high_risk_flag for a validated input frame."""
    probabilities = bundle["pipeline"].predict_proba(frame[bundle["input_features"]])[:, 1]
    return pd.DataFrame({
        ID: frame[ID],
        "attrition_probability": probabilities,
        "high_risk_flag": (probabilities >= bundle["threshold"]).astype(int),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", default=os.environ.get("BATCH_INPUT"),
                        help="CSV with Employee ID and the 22 predictor columns (env: BATCH_INPUT)")
    parser.add_argument("--output", default=os.environ.get("BATCH_OUTPUT"),
                        help="Scored CSV to write (env: BATCH_OUTPUT)")
    parser.add_argument("--model", default=os.environ.get("MODEL_PATH") or str(ROOT / "artifacts" / "model.joblib"),
                        help="Saved pipeline bundle (env: MODEL_PATH; default: artifacts/model.joblib)")
    args = parser.parse_args()
    if not args.input or not args.output:
        parser.error("--input and --output are required (or set BATCH_INPUT and BATCH_OUTPUT)")
    output = Path(args.output)
    try:
        if output.resolve() in {Path(args.input).resolve(), Path(args.model).resolve()}:
            raise ValueError("Output must not overwrite the input CSV or model")
        frame = pd.read_csv(args.input)
        validate_frame(frame)
        bundle = joblib.load(args.model)
        unseen = unseen_nominal_values(bundle["pipeline"], frame)
        if unseen:
            print(f"WARNING: values not seen in training are scored as uninformative: {unseen}", flush=True)
        result = score(frame, bundle)
    except (ValueError, FileNotFoundError) as error:
        sys.exit(f"predict.py: error: {error}")
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False)
    print(f"Scored {len(result)} rows; threshold={bundle['threshold']:.6f}; output={output}")


if __name__ == "__main__":
    main()
