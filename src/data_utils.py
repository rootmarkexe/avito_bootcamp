import hashlib
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from candidates import spans
from price_features import NONE


def load_splits(data):
    train, validation, test = [
        pd.read_csv(Path(data) / f"{split_name}.csv", dtype=str, keep_default_na=False)
        for split_name in ("train", "val", "test")
    ]
    conflicts = (
        train.groupby("chat_id").target.nunique().loc[lambda counts: counts > 1].index
    )
    train = train[~train.chat_id.isin(conflicts)]
    conflicts = (
        train.groupby("payload").target.nunique().loc[lambda counts: counts > 1].index
    )
    train = (
        train[~train.payload.isin(conflicts)]
        .drop_duplicates("chat_id")
        .drop_duplicates("payload")
    )
    train = train[~train.payload.isin(validation.payload)].reset_index(drop=True)
    stratification = train.vertical + "_" + train.target.ne(NONE).astype(str)
    fit_indices, calibration_indices = next(
        StratifiedGroupKFold(5, shuffle=True, random_state=42).split(
            train, stratification, groups=train.chat_id
        )
    )
    return [
        train.iloc[fit_indices].reset_index(drop=True),
        train.iloc[calibration_indices].reset_index(drop=True),
        validation,
        test,
    ]


def candidate_records(dialogs):
    for dialog_index, row in enumerate(dialogs.itertuples(index=False)):
        messages = json.loads(row.payload)
        for message_index, message in enumerate(messages):
            if message["side"]:
                continue
            text = message["text"]
            for start, end in spans(text):
                yield (
                    dialog_index,
                    {
                        "message_index": message_index,
                        "start": start,
                        "end": end,
                        "span": text[start:end],
                        "text": text,
                        "messages": messages,
                        "vertical": row.vertical,
                        "label": int(text[start:end] == getattr(row, "target", None)),
                    },
                )


def fingerprint(dialogs, rows):
    digest = hashlib.sha256()
    for record in dialogs.itertuples(index=False):
        digest.update(
            json.dumps(
                [
                    record.chat_id,
                    record.vertical,
                    record.payload,
                    getattr(record, "target", None),
                ],
                ensure_ascii=False,
            ).encode()
        )
    for dialog_index, record in rows:
        digest.update(
            f"{dialog_index}:{record['message_index']}:{record['start']}:{record['end']}\n".encode()
        )
    return digest.hexdigest()
