import argparse
import json
from pathlib import Path

import pandas as pd

from candidates import spans
from metrics import exact_f1
from price_features import VERTICALS
from price_features import spans as original_spans


def evaluate(val, pred):
    assert not pred.chat_id.duplicated().any()
    assert set(val.chat_id) == set(pred.chat_id)
    d = val[["chat_id", "vertical", "target"]].merge(
        pred[["chat_id", "prediction"]], on="chat_id", validate="one_to_one"
    )
    out = []
    for v in VERTICALS:
        q = d[d.vertical == v]
        t = q.target
        p = q.prediction
        P = int(p.ne("NONE").sum())
        T = int(t.ne("NONE").sum())
        C = int((p.eq(t) & t.ne("NONE")).sum())
        out.append(
            dict(
                vertical=v,
                P=P,
                T=T,
                C=C,
                F1=exact_f1(C, P, T),
                precision=C / max(1, P),
                recall=C / max(1, T),
                FP=int((p.ne("NONE") & t.eq("NONE")).sum()),
                FN=int((p.eq("NONE") & t.ne("NONE")).sum()),
                wrong_span=int((p.ne(t) & p.ne("NONE") & t.ne("NONE")).sum()),
            )
        )
    return out


def coverage(df):
    out = {v: dict(T=0, original=0, extended=0, literal=0) for v in VERTICALS}
    for r in df.itertuples(index=False):
        if r.target == "NONE":
            continue
        ts = [m["text"] for m in json.loads(r.payload) if not m["side"]]
        h = out[r.vertical]
        h["T"] += 1
        h["original"] += any(
            r.target == t[a:b] for t in ts for a, b in original_spans(t)
        )
        h["extended"] += any(r.target == t[a:b] for t in ts for a, b in spans(t))
        h["literal"] += any(r.target in t for t in ts)
    for h in out.values():
        for k in ["original", "extended", "literal"]:
            h[k + "_recall"] = h[k] / max(1, h["T"])
            h[k + "_ceiling"] = 2 * h[k] / max(1, h["T"] + h[k])
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--pred", type=Path)
    a = ap.parse_args()
    df = pd.read_csv(a.data / "val.csv", dtype=str, keep_default_na=False)
    print(json.dumps(coverage(df), ensure_ascii=False, indent=2))
    if a.pred:
        result = evaluate(df, pd.read_csv(a.pred, dtype=str, keep_default_na=False))
        print(pd.DataFrame(result).to_string(index=False))
        print("Macro-F1", sum(r["F1"] for r in result) / 4)
