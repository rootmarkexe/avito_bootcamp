import argparse
import itertools
import random
import time
from pathlib import Path

import numpy as np
import torch

from encoder_utils import seed_all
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


def prepare(tokenizer, rows, max_length):
    examples = []
    questions = []
    contexts = []
    candidate_metadata = []
    for _, group in itertools.groupby(
        enumerate(rows), key=lambda pair: (pair[1][0], pair[1][1]["message_index"])
    ):
        group = list(group)
        record = group[0][1][1]
        message_index = record["message_index"]
        messages = record["messages"]

        def context_message(index):
            message = messages[index]
            return ("Продавец: " if message["side"] else "Покупатель: ") + (
                message["text"][-320:]
                if index < message_index
                else message["text"][:320]
            )

        prefix = (
            "\n".join(
                context_message(index)
                for index in range(max(0, message_index - 2), message_index)
            )
            + "\nПокупатель: "
        )
        context = (
            prefix
            + record["text"]
            + "\n"
            + "\n".join(
                context_message(index)
                for index in range(
                    message_index + 1, min(len(messages), message_index + 3)
                )
            )
        )
        questions.append(
            "Какую максимальную цену покупатель предложил? Категория: "
            + record["vertical"]
        )
        contexts.append(context)
        candidate_metadata.append(
            [
                (
                    candidate_index,
                    len(prefix) + candidate["start"],
                    len(prefix) + candidate["end"],
                    candidate["label"],
                )
                for candidate_index, (_, candidate) in group
            ]
        )
    for start in range(0, len(contexts), 128):
        encoded = tokenizer(
            questions[start : start + 128],
            contexts[start : start + 128],
            truncation="only_second",
            max_length=max_length,
            stride=64,
            return_overflowing_tokens=True,
            return_offsets_mapping=True,
            return_attention_mask=True,
        )
        for window_index, sample_index in enumerate(
            encoded["overflow_to_sample_mapping"]
        ):
            sequence_ids = encoded.sequence_ids(window_index)
            offsets = encoded["offset_mapping"][window_index]
            token_ids = encoded["input_ids"][window_index]
            cls_index = token_ids.index(tokenizer.cls_token_id)
            valid = [
                token_index
                for token_index, (sequence_id, (start_offset, end_offset)) in enumerate(
                    zip(sequence_ids, offsets)
                )
                if sequence_id == 1 and end_offset > start_offset
            ]
            if not valid:
                continue
            spans = []
            labels = []
            for candidate_index, start_offset, end_offset, label in candidate_metadata[
                start + sample_index
            ]:
                if (
                    start_offset < offsets[valid[0]][0]
                    or end_offset > offsets[valid[-1]][1]
                ):
                    continue
                left = next(
                    (
                        token_index
                        for token_index in valid
                        if offsets[token_index][0]
                        <= start_offset
                        < offsets[token_index][1]
                    ),
                    None,
                )
                right = next(
                    (
                        token_index
                        for token_index in reversed(valid)
                        if offsets[token_index][0]
                        < end_offset
                        <= offsets[token_index][1]
                    ),
                    None,
                )
                if left is None or right is None or left > right:
                    continue
                spans.append((candidate_index, left, right))
                if label:
                    labels.append((left, right))
            if not spans:
                continue

            inputs = {
                key: encoded[key][window_index]
                for key in ("input_ids", "attention_mask", "token_type_ids")
                if key in encoded
            }
            examples.append(
                (
                    inputs,
                    spans,
                    labels[0] if labels else (cls_index, cls_index),
                    cls_index,
                )
            )
    return examples


def batches(order, batch_size):
    for start in range(0, len(order), batch_size):
        yield order[start : start + batch_size]


def forward(model, tokenizer, device, items):
    with amp(device):
        return model(
            **pad_batch(
                [example[0] for example in items], tokenizer.pad_token_id, device
            )
        )


@torch.inference_mode()
def predict(model, tokenizer, device, rows, windows, batch_size):
    model.eval()
    scores = np.zeros(len(rows), dtype=np.float32)
    for batch_indices in batches(list(range(len(windows))), batch_size):
        items = [windows[index] for index in batch_indices]
        model_output = forward(model, tokenizer, device, items)
        start_logits = model_output.start_logits.float().cpu().numpy()
        end_logits = model_output.end_logits.float().cpu().numpy()
        for batch_index, (_, mapped_spans, _, cls_index) in enumerate(items):
            for candidate_index, left_idx, right_idx in mapped_spans:
                margin = (
                    start_logits[batch_index, left_idx]
                    + end_logits[batch_index, right_idx]
                    - start_logits[batch_index, cls_index]
                    - end_logits[batch_index, cls_index]
                ) / 2
                scores[candidate_index] = max(
                    scores[candidate_index], 1 / (1 + np.exp(-np.clip(margin, -30, 30)))
                )
    return scores


def train_epoch(
    model,
    tokenizer,
    device,
    optimizer,
    scaler,
    scheduler,
    windows,
    rng,
    epoch,
    batch_size,
    steps_per_epoch,
):
    model.train()
    order = list(range(len(windows)))
    rng.shuffle(order)
    total = 0.0
    for step, batch_indices in enumerate(batches(order, batch_size), 1):
        items = [windows[index] for index in batch_indices]
        optimizer.zero_grad(set_to_none=True)
        model_output = forward(model, tokenizer, device, items)
        labels = torch.tensor([example[2] for example in items], device=device)
        mask = pad_batch(
            [example[0] for example in items], tokenizer.pad_token_id, device
        )["attention_mask"].bool()
        loss = (
            torch.nn.functional.cross_entropy(
                model_output.start_logits.float().masked_fill(~mask, -1e4), labels[:, 0]
            )
            + torch.nn.functional.cross_entropy(
                model_output.end_logits.float().masked_fill(~mask, -1e4), labels[:, 1]
            )
        ) / 2
        update(loss, model, optimizer, scaler, scheduler)
        total += loss.item()
        if step % 100 == 0 or step == steps_per_epoch:
            print(
                f"epoch {epoch} step {step}/{steps_per_epoch} loss {total / step:.5f}",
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
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--allow-cpu", action="store_true")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda" and not args.allow_cpu:
        parser.error("CUDA unavailable")
    return args, device


def main():
    from transformers import (
        AutoModelForQuestionAnswering,
        AutoTokenizer,
        get_linear_schedule_with_warmup,
    )

    args, device = parse_args()
    seed_all(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    start_time = time.time()
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    assert tokenizer.is_fast
    model = AutoModelForQuestionAnswering.from_pretrained(args.model).to(device)
    splits, rows = data_views(args.data)
    print("Preparing QA windows", flush=True)
    windows = [
        prepare(tokenizer, candidate_rows, args.max_length) for candidate_rows in rows
    ]
    print("QA windows", list(map(len, windows)), flush=True)
    for split_index, items in enumerate(windows):
        covered = {
            candidate_index
            for _, mapped_spans, _, _ in items
            for candidate_index, _, _ in mapped_spans
        }
        print(
            "Mapped candidates",
            split_index,
            len(covered),
            "/",
            len(rows[split_index]),
            flush=True,
        )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps_per_epoch = (len(windows[0]) + args.batch_size - 1) // args.batch_size
    total_steps = steps_per_epoch * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(0.08 * total_steps), total_steps
    )
    scaler = scaler_for(device)
    rng = random.Random(args.seed)
    best = -1.0
    history = []
    for epoch in range(1, args.epochs + 1):
        total = train_epoch(
            model,
            tokenizer,
            device,
            optimizer,
            scaler,
            scheduler,
            windows[0],
            rng,
            epoch,
            args.batch_size,
            steps_per_epoch,
        )
        scores = predict(model, tokenizer, device, rows[1], windows[1], args.batch_size)
        metrics, thresholds = evaluate(splits[1], rows[1], scores)
        history.append(
            {
                "epoch": epoch,
                "loss": total / steps_per_epoch,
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
    model = AutoModelForQuestionAnswering.from_pretrained(args.out / "checkpoint").to(
        device
    )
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
                windows[split_index],
                args.batch_size,
            ),
        )
    print("Done", args.out, "best calibration", best, flush=True)


if __name__ == "__main__":
    main()
