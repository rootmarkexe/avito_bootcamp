import numpy as np
import torch

from data_utils import candidate_records, fingerprint, load_splits
from decision import select_predictions, tune_thresholds
from metrics import metric
from score_utils import index_from_rows


def data_views(data):
    splits = load_splits(data)
    rows = [list(candidate_records(dialogs)) for dialogs in splits]
    return splits, rows


def evaluate(dialogs, rows, scores):
    candidates = index_from_rows(rows)
    thresholds = tune_thresholds(dialogs, candidates, scores)
    predictions, _ = select_predictions(dialogs, candidates, scores, thresholds)
    return metric(dialogs, predictions), thresholds


def save_scores(folder, name, dialogs, rows, scores):
    scores = np.asarray(scores, dtype=np.float32)
    assert (
        scores.shape == (len(rows),)
        and np.isfinite(scores).all()
        and (scores >= 0).all()
        and (scores <= 1).all()
    )
    np.savez_compressed(
        folder / f"neural_{name}.npz",
        scores=scores,
        fingerprint=fingerprint(dialogs, rows),
    )


def pad_batch(items, pad_token_id, device):
    padded_length = ((max(len(example["input_ids"]) for example in items) + 7) // 8) * 8
    keys = items[0].keys()
    result = {}
    for key in keys:
        fill = pad_token_id if key == "input_ids" else 0
        result[key] = torch.tensor(
            [
                example[key] + [fill] * (padded_length - len(example[key]))
                for example in items
            ],
            dtype=torch.long,
            device=device,
        )
    return result


def amp(device):
    return torch.autocast(
        device_type=device.type,
        dtype=torch.bfloat16
        if device.type == "cuda" and torch.cuda.is_bf16_supported()
        else torch.float16,
        enabled=device.type == "cuda",
    )


def scaler_for(device):
    return torch.amp.GradScaler(
        "cuda", enabled=device.type == "cuda" and not torch.cuda.is_bf16_supported()
    )


def update(loss, model, optimizer, scaler, scheduler):
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    previous_scale = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    if scaler.get_scale() >= previous_scale:
        scheduler.step()
