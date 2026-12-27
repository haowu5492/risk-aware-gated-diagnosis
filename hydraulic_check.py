"""Check 5% hydraulic noise with fresh seeds using frozen outer-fold models."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from core import O, evidence, load, predict, signal
from report import metrics
from run import H


def replay(directory, label, seeds):
    x, cooler, y, _ = load("HY")
    rows = []
    for path in sorted(directory.glob("HY?.joblib")):
        model, test = joblib.load(path)
        records = json.loads(path.with_suffix(".json").read_text())
        for noise_seed in seeds:
            disturbed = signal(x[test], cooler[test], 5, noise_seed, model["sd"])
            scores, _ = evidence(model, disturbed, cooler[test])
            for search_seed in (42, 43, 44):
                for method in (4, 6, 8, "fixed_local"):
                    if method == "fixed_local":
                        prediction = predict(scores, 8, H)[0]
                    else:
                        config = records[f"M{method}_{search_seed}"]
                        prediction = predict(
                            scores, 4 if config["fallback"] else method, config["p"]
                        )[0]
                    values = metrics(y[test], prediction, 3)
                    severe_precision = np.sum((y[test] == 2) & (prediction == 2)) / max(
                        1, np.sum(prediction == 2)
                    )
                    rows.append(
                        (
                            label,
                            path.stem,
                            int(cooler[test[0]]),
                            noise_seed,
                            search_seed,
                            str(method),
                            *values,
                            severe_precision,
                        )
                    )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--original", type=Path, help="Optional directory with frozen original models"
    )
    parser.add_argument("--output", type=Path, default=O / "hydraulic_repeat.csv")
    args = parser.parse_args()
    seeds = range(900, 905)
    data = replay(O, "revised", seeds)
    if args.original:
        data.extend(replay(args.original, "original", seeds))
    table = pd.DataFrame(
        data,
        columns=(
            "version",
            "fold",
            "cooler",
            "noise_seed",
            "search_seed",
            "method",
            "MacroF1",
            "accuracy",
            "severe_recall",
            "severe_to_normal",
            "severe_precision",
        ),
    )
    table.to_csv(args.output, index=False)
    print(
        table.groupby(["version", "method"])[
            ["MacroF1", "severe_recall", "severe_to_normal", "severe_precision"]
        ]
        .mean()
        .round(4)
    )
