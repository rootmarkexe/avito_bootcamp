import argparse
import json
from itertools import combinations
from pathlib import Path

from data_utils import load_splits


def normalized_payload(payload):
    messages = json.loads(payload)
    return tuple((m["side"], " ".join(m["text"].casefold().split())) for m in messages)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    args = parser.parse_args()
    names = ("fit", "cal", "val", "test")
    splits = load_splits(args.data)
    normalized = [set(d.payload.map(normalized_payload)) for d in splits]
    for name, d in zip(names, splits):
        print(
            name,
            "rows:",
            len(d),
            "duplicate ids:",
            d.chat_id.duplicated().sum(),
            "duplicate payloads:",
            d.payload.duplicated().sum(),
        )
    for i, j in combinations(range(len(splits)), 2):
        a, b = splits[i], splits[j]
        ids = len(set(a.chat_id) & set(b.chat_id))
        raw = len(set(a.payload) & set(b.payload))
        norm = len(normalized[i] & normalized[j])
        print(
            names[i],
            names[j],
            "id overlap:",
            ids,
            "raw payload overlap:",
            raw,
            "normalized overlap:",
            norm,
        )
        assert ids == 0 and raw == 0


if __name__ == "__main__":
    main()
