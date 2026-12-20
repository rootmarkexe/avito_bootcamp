import sys
from pathlib import Path

import numpy as np
import pandas as pd

from price_features import NONE, VERTICALS


def exact_f1(correct, predicted, target):
    return 2 * correct / max(1, predicted + target)


def metric(dialogs, predictions):
    targets = dialogs.target.to_numpy()
    predictions = np.asarray(predictions)
    scores = {}
    for vertical in VERTICALS:
        mask = dialogs.vertical.to_numpy() == vertical
        predicted, target = predictions[mask], targets[mask]
        scores[vertical] = exact_f1(
            sum((predicted == target) & (target != NONE)),
            sum(predicted != NONE),
            sum(target != NONE),
        )
    return {"macro": float(np.mean(list(scores.values()))), **scores}


def macro_f1(df):
    result = metric(df, df.prediction.to_numpy())
    macro = result.pop("macro")
    return result, macro


if __name__ == "__main__":
    path = (
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else Path(__file__).resolve().parent / "output" / "validation_predictions.csv"
    )
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    scores, macro = macro_f1(df)
    for vertical, score in scores.items():
        print(f"{vertical}: {score:.6f}")
    print(f"Macro-F1: {macro:.6f}")
