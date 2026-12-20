import argparse
import json
from pathlib import Path

import pandas as pd


def check(test_path, answer_path):
    test = pd.read_csv(test_path, dtype=str, keep_default_na=False)
    answer = pd.read_csv(
        answer_path, dtype=str, keep_default_na=False, encoding="utf-8"
    )
    assert list(answer.columns) == ["chat_id", "target_price"]
    assert len(answer) == len(test)
    assert not answer.chat_id.duplicated().any()
    assert set(answer.chat_id) == set(test.chat_id)
    assert answer.target_price.str.len().gt(0).all()
    pred = answer.set_index("chat_id").target_price.to_dict()
    for row in test.itertuples(index=False):
        value = pred[row.chat_id]
        if value == "NONE":
            continue
        assert value == value.strip(), row.chat_id
        assert any(
            not msg["side"] and value in msg["text"] for msg in json.loads(row.payload)
        ), row.chat_id
    print(
        f"OK: {len(answer)} unique IDs; all non-NONE answers are literal buyer spans."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("test", type=Path)
    p.add_argument("answer", type=Path)
    a = p.parse_args()
    check(a.test, a.answer)
