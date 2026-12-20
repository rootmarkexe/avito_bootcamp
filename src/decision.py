import numpy as np

from metrics import exact_f1
from price_features import NONE, VERTICALS
from structures import CandidateIndex


def select_predictions(
    dialogs, candidates: CandidateIndex, probabilities, thresholds=None
):
    best_scores = np.zeros(len(dialogs))
    predictions = np.full(len(dialogs), NONE, dtype=object)
    for dialog_index, span, score in zip(
        candidates.dialog_indices, candidates.spans, probabilities
    ):
        if score > best_scores[dialog_index]:
            best_scores[dialog_index] = score
            predictions[dialog_index] = span
    if thresholds:
        for vertical, threshold in thresholds.items():
            predictions[
                (dialogs.vertical.to_numpy() == vertical) & (best_scores < threshold)
            ] = NONE
    return predictions, best_scores


def tune_thresholds(dialogs, candidates: CandidateIndex, probabilities):
    predictions, scores = select_predictions(dialogs, candidates, probabilities)
    targets = dialogs.target.to_numpy()
    thresholds = {}
    for vertical in VERTICALS:
        mask = dialogs.vertical.to_numpy() == vertical
        predicted = predictions[mask]
        confidence = scores[mask]
        target = targets[mask]
        thresholds[vertical] = float(
            max(
                np.arange(0.05, 0.96, 0.025),
                key=lambda threshold: exact_f1(
                    sum(
                        (predicted == target)
                        & (target != NONE)
                        & (confidence >= threshold)
                    ),
                    sum((confidence >= threshold) & (predicted != NONE)),
                    sum(target != NONE),
                ),
            )
        )
    return thresholds
