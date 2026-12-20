import argparse
import itertools
import random
import time
from pathlib import Path

import numpy as np
import torch

from encoder_utils import encode_rows, seed_all
from io_utils import dump
from neural_utils import (
    amp,
    data_views,
    evaluate,
    pad_batch,
    save_scores,
    scaler_for,
    update,
)


def groups(rows):
    return [
        (dialog_index, [candidate_index for candidate_index, _ in group])
        for dialog_index, group in itertools.groupby(
            enumerate(rows), key=lambda pair: pair[1][0]
        )
    ]


def pack(dialog_groups, budget):
    batch = []
    candidate_count = 0
    for group in dialog_groups:
        size = len(group[1])
        if batch and candidate_count + size > budget:
            yield batch
            batch = []
            candidate_count = 0
        batch.append(group)
        candidate_count += size
    if batch:
        yield batch


def group_loss(logits, labels):
    logits_with_none = torch.cat([logits.new_zeros(1), logits])
    if any(labels):
        mask = torch.as_tensor(
            [False] + list(map(bool, labels)), device=logits_with_none.device
        )
        numerator = torch.logsumexp(logits_with_none[mask], dim=0)
    else:
        numerator = logits_with_none[0]
    return torch.logsumexp(logits_with_none, dim=0) - numerator


def group_scores(logits, spans):
    logits_with_none = torch.cat([logits.new_zeros(1), logits])
    probabilities = torch.softmax(logits_with_none.float(), dim=0)[1:].cpu().numpy()
    totals = {}
    for span, probability in zip(spans, probabilities):
        totals[span] = totals.get(span, 0.0) + float(probability)
    return [min(1.0, totals[span]) for span in spans]


def run_logits(model, tokenizer, device, items):
    with amp(device):
        return (
            model(**pad_batch(items, tokenizer.pad_token_id, device))
            .logits.float()
            .reshape(-1)
        )


@torch.inference_mode()
def predict(model, tokenizer, device, rows, encoded, dialog_groups, batch_size):
    model.eval()
    scores = np.zeros(len(rows), dtype=np.float32)
    for batch in pack(dialog_groups, batch_size):
        batch_indices = [
            candidate_index
            for _, candidate_indices in batch
            for candidate_index in candidate_indices
        ]
        logits = run_logits(
            model,
            tokenizer,
            device,
            [encoded[candidate_index] for candidate_index in batch_indices],
        )
        start = 0
        for _, candidate_indices in batch:
            candidate_count = len(candidate_indices)
            scores[candidate_indices] = group_scores(
                logits[start : start + candidate_count],
                [
                    rows[candidate_index][1]["span"]
                    for candidate_index in candidate_indices
                ],
            )
            start += candidate_count
    return scores


def train_epoch(
    model,
    tokenizer,
    device,
    optimizer,
    scaler,
    scheduler,
    dialogs,
    rows,
    encoded,
    batches,
    epoch,
    services_weight,
):
    model.train()
    total = 0.0
    for step, batch in enumerate(batches, 1):
        optimizer.zero_grad(set_to_none=True)
        batch_indices = [
            candidate_index
            for _, candidate_indices in batch
            for candidate_index in candidate_indices
        ]
        logits = run_logits(
            model,
            tokenizer,
            device,
            [encoded[candidate_index] for candidate_index in batch_indices],
        )
        losses = []
        weights = []
        start = 0
        for dialog_index, candidate_indices in batch:
            candidate_count = len(candidate_indices)
            losses.append(
                group_loss(
                    logits[start : start + candidate_count],
                    [
                        rows[candidate_index][1]["label"]
                        for candidate_index in candidate_indices
                    ],
                )
            )
            start += candidate_count
            weights.append(
                services_weight
                if dialogs.vertical.iloc[dialog_index] == "Services"
                else 1.0
            )
        loss_weights = logits.new_tensor(weights)
        loss = (torch.stack(losses) * loss_weights).sum() / loss_weights.sum()
        update(loss, model, optimizer, scaler, scheduler)
        total += loss.item()
        if step % 100 == 0 or step == len(batches):
            print(
                f"epoch {epoch} step {step}/{len(batches)} loss {total / step:.5f}",
                flush=True,
            )
    return total


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--model", default="DeepPavlov/rubert-base-cased-conversational"
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Approximate candidate budget, complete chats stay together",
    )
    parser.add_argument("--max-length", type=int, default=192)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--services-weight", type=float, default=1.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--allow-cpu", action="store_true")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda" and not args.allow_cpu:
        parser.error("CUDA unavailable")
    return args, device


def main():
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        get_linear_schedule_with_warmup,
    )

    args, device = parse_args()
    seed_all(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    start_time = time.time()
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=1
    ).to(device)
    if device.type == "cuda":
        model.gradient_checkpointing_enable()
    splits, rows = data_views(args.data)
    print("encoding candidate contexts", flush=True)
    encoded = [
        [
            {"input_ids": token_ids, "attention_mask": [1] * len(token_ids)}
            for token_ids in encode_rows(tokenizer, candidate_rows, args.max_length)
        ]
        for candidate_rows in rows
    ]
    dialog_groups = [groups(candidate_rows) for candidate_rows in rows]
    fit_groups = [
        (dialog_index, candidate_indices)
        for dialog_index, candidate_indices in dialog_groups[0]
        if splits[0].target.iloc[dialog_index] == "NONE"
        or any(
            rows[0][candidate_index][1]["label"]
            for candidate_index in candidate_indices
        )
    ]
    print(
        "device",
        device,
        "groups",
        list(map(len, dialog_groups)),
        "fit groups",
        len(fit_groups),
        flush=True,
    )
    schedules = []
    rng = random.Random(args.seed)
    for epoch in range(args.epochs):
        order = fit_groups.copy()
        rng.shuffle(order)
        schedules.append(list(pack(order, args.batch_size)))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = sum(map(len, schedules))
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.08 * steps), steps)
    scaler = scaler_for(device)

    best = -1.0
    history = []
    for epoch, batches in enumerate(schedules, 1):
        total = train_epoch(
            model,
            tokenizer,
            device,
            optimizer,
            scaler,
            scheduler,
            splits[0],
            rows[0],
            encoded[0],
            batches,
            epoch,
            args.services_weight,
        )
        scores = predict(
            model,
            tokenizer,
            device,
            rows[1],
            encoded[1],
            dialog_groups[1],
            args.batch_size,
        )
        metrics, thresholds = evaluate(splits[1], rows[1], scores)
        history.append(
            {
                "epoch": epoch,
                "loss": total / len(batches),
                "calibration": metrics,
                "thresholds": thresholds,
            }
        )
        print(history[-1], flush=True)
        if metrics["macro"] > best:
            best = metrics["macro"]
            model.save_pretrained(args.out / "checkpoint")
            tokenizer.save_pretrained(args.out / "checkpoint")
            save_scores(args.out, "cal", splits[1], rows[1], scores)
        dump(
            args.out / "training.json",
            {
                "params": vars(args),
                "history": history,
                "best_calibration_macro": best,
                "seconds": time.time() - start_time,
            },
        )
    del optimizer, scheduler, scaler, model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    model = AutoModelForSequenceClassification.from_pretrained(
        args.out / "checkpoint"
    ).to(device)
    for split_index, name in ((2, "val"), (3, "test")):
        save_scores(
            args.out,
            name,
            splits[split_index],
            rows[split_index],
            predict(
                model,
                tokenizer,
                device,
                rows[split_index],
                encoded[split_index],
                dialog_groups[split_index],
                args.batch_size,
            ),
        )
    print("Done", args.out, "best calibration", best, flush=True)


if __name__ == "__main__":
    main()
