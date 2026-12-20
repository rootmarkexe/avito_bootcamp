import random

import numpy as np


def context_parts(record):
    text, start, end, message_index = (
        record["text"],
        record["start"],
        record["end"],
        record["message_index"],
    )
    messages = record["messages"]

    def message(index):
        entry = messages[index]
        role = "продавец: " if entry["side"] else "покупатель: "
        return role + (
            entry["text"][-320:] if index < message_index else entry["text"][:320]
        )

    previous_messages = " ".join(
        message(index) for index in range(max(0, message_index - 2), message_index)
    )
    next_messages = " ".join(
        message(index)
        for index in range(message_index + 1, min(len(messages), message_index + 3))
    )
    return (
        record["vertical"] + " покупатель: " + text[max(0, start - 420) : start],
        record["span"],
        text[end : end + 420],
        previous_messages,
        next_messages,
    )


def encode_rows(tokenizer, rows, max_length=192):
    """Encode the candidate and allocate the remaining tokens to its context."""
    if max_length < 64:
        raise ValueError("max_length must be >=64")
    cls_id, sep_id = tokenizer.cls_token_id, tokenizer.sep_token_id
    if cls_id is None or sep_id is None:
        raise ValueError("BERT tokenizer with CLS and SEP required")
    encoded = []
    for start in range(0, len(rows), 256):
        batch = rows[start : start + 256]
        flat = [part for _, record in batch for part in context_parts(record)]
        tokens = tokenizer(flat, add_special_tokens=False, truncation=False)[
            "input_ids"
        ]
        for offset in range(0, len(tokens), 5):
            left, span, right, previous, following = tokens[offset : offset + 5]
            span = span[: min(40, max_length // 3)]
            budget = max_length - 6 - len(span)
            left_budget = min(len(left), budget // 3)
            right_budget = min(len(right), budget // 3)
            remaining = budget - left_budget - right_budget
            previous_budget = min(len(previous), remaining // 2)
            following_budget = min(len(following), remaining - previous_budget)
            previous_budget = min(len(previous), remaining - following_budget)
            spare = (
                budget - left_budget - right_budget - previous_budget - following_budget
            )
            extra = min(len(left) - left_budget, spare // 2)
            left_budget += extra
            spare -= extra
            extra = min(len(right) - right_budget, spare)
            right_budget += extra
            spare -= extra
            left_budget += min(len(left) - left_budget, spare)
            token_ids = (
                [cls_id]
                + (left[-left_budget:] if left_budget else [])
                + [sep_id]
                + span
                + [sep_id]
                + right[:right_budget]
                + [sep_id]
                + (previous[-previous_budget:] if previous_budget else [])
                + [sep_id]
                + following[:following_budget]
                + [sep_id]
            )
            assert len(token_ids) <= max_length
            encoded.append(token_ids)
    return encoded


def seed_all(seed):
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
