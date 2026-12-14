"""Write schema-compatible synthetic CSVs for container smoke tests (no real HR data)."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.features import NOMINAL, NUMERIC, ORDINAL, TARGET


def make_frame(rows, start_id, rng):
    frame = pd.DataFrame({"Employee ID": np.arange(start_id, start_id + rows)})
    for column in NUMERIC:
        frame[column] = rng.integers(0, 60, rows) + (18 if column == "Age" else 0)
    frame["Monthly Income"] = rng.integers(2000, 15000, rows)
    for column, levels in ORDINAL.items():
        frame[column] = rng.choice(levels, rows)
    for column in NOMINAL:
        frame[column] = rng.choice(["A", "B", "C"] if column == "Job Role" else ["Yes", "No"], rows)
    score = (frame["Overtime"] == "Yes").astype(int) + (frame["Work-Life Balance"] == "Poor").astype(int)
    frame[TARGET] = np.where(score + rng.random(rows) > 1.0, "Left", "Stayed")
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--rows", type=int, default=600)
    args = parser.parse_args()
    rng = np.random.default_rng(42)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    make_frame(args.rows, 1, rng).to_csv(output / "train.csv", index=False)
    make_frame(args.rows // 3, 1_000_000, rng).to_csv(output / "test.csv", index=False)


if __name__ == "__main__":
    main()
