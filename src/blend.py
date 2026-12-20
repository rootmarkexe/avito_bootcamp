import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from check_submission import check
from data_utils import load_splits
from decision import select_predictions
from io_utils import dump
from metrics import exact_f1, metric
from price_features import NONE, VERTICALS
from score_utils import load_scores, view


def weights(model_count, total=4):
    if model_count == 1:
        yield (total,)
        return
    for units in range(total + 1):
        for rest in weights(model_count - 1, total - units):
            yield (units, *rest)


def fit(calibration, candidates, model_scores):
    targets = calibration.target.to_numpy()
    verticals = calibration.vertical.to_numpy()
    selected = {}
    records = []
    for weight_vector in weights(len(model_scores)):
        weight_vector = np.array(weight_vector) / 4
        blended_scores = sum(
            weight * scores for weight, scores in zip(weight_vector, model_scores)
        )
        predictions, confidence = select_predictions(
            calibration, candidates, blended_scores
        )
        for vertical in VERTICALS:
            mask = verticals == vertical
            target = targets[mask]
            predicted = predictions[mask]
            vertical_confidence = confidence[mask]
            positive_count = sum(target != NONE)
            options = []
            for threshold in np.arange(0.025, 1.0, 0.025):
                active = (vertical_confidence >= threshold) & (predicted != NONE)
                correct_count = sum(active & (target == predicted))
                f1 = exact_f1(correct_count, sum(active), positive_count)
                options.append((float(f1), float(threshold)))
            f1, threshold = max(options, key=lambda pair: pair[0])
            record = {
                "vertical": vertical,
                "weights": weight_vector.tolist(),
                "threshold": threshold,
                "cal_f1": f1,
            }
            records.append(record)
            key = (f1, weight_vector[0], -np.count_nonzero(weight_vector))
            if vertical not in selected or key > selected[vertical][0]:
                selected[vertical] = (key, record)
    return {
        vertical: predicted for vertical, (_, predicted) in selected.items()
    }, records


def predict(dialogs, candidates, model_scores, selected):
    result = np.full(len(dialogs), NONE, dtype=object)
    for vertical, config in selected.items():
        scores = sum(
            weight * probability
            for weight, probability in zip(config["weights"], model_scores)
        )
        predictions = select_predictions(
            dialogs, candidates, scores, {vertical: config["threshold"]}
        )[0]
        mask = dialogs.vertical.to_numpy() == vertical
        result[mask] = predictions[mask]
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--classic", type=Path, required=True)
    parser.add_argument("--neural", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    _, *splits = load_splits(args.data)
    views = [view(dialogs) for dialogs in splits]
    candidate_indices = [candidate_index for candidate_index, _ in views]
    folders = [args.classic, *args.neural]
    all_scores = []
    for model_index, folder in enumerate(folders):
        all_scores.append(
            [
                load_scores(
                    folder,
                    "classic" if model_index == 0 else "neural",
                    split_name,
                    digest,
                    len(candidate_index.dialog_indices),
                )
                for split_name, (candidate_index, digest) in zip(
                    ("cal", "val", "test"), views
                )
            ]
        )
    by_split = list(zip(*all_scores))
    selected, records = fit(splits[0], candidate_indices[0], by_split[0])
    predictions = [
        predict(dialogs, candidate_index, scores, selected)
        for dialogs, candidate_index, scores in zip(splits, candidate_indices, by_split)
    ]
    report = {
        "models": list(map(str, folders)),
        "selected": selected,
        "calibration": metric(splits[0], predictions[0]),
        "validation": metric(splits[1], predictions[1]),
    }
    dump(args.out / "selected.json", report)
    pd.DataFrame(records).to_csv(args.out / "calibration_grid.csv", index=False)
    pd.DataFrame(
        {
            "chat_id": splits[1].chat_id,
            "vertical": splits[1].vertical,
            "target": splits[1].target,
            "prediction": predictions[1],
        }
    ).to_csv(args.out / "validation_predictions.csv", index=False)
    pd.DataFrame({"chat_id": splits[2].chat_id, "target_price": predictions[2]}).to_csv(
        args.out / "answer.csv", index=False
    )
    check(args.data / "test.csv", args.out / "answer.csv")
    print(json.dumps(report, indent=2, default=float))


if __name__ == "__main__":
    main()
