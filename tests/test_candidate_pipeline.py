import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from classic import build
from data_utils import candidate_records
from decision import select_predictions
from encoder_utils import encode_rows
from price_features import VERTICALS
from score_utils import load_scores, view


class FakeTokenizer:
    cls_token_id, sep_token_id, pad_token_id = 1, 2, 0

    def __call__(self, texts, **kwargs):
        return {"input_ids": [[100 + ord(c) for c in t] for t in texts]}


class CandidatePipelineTests(unittest.TestCase):
    def data(self):
        return pd.DataFrame(
            [
                {
                    "chat_id": f"{i:03d}",
                    "vertical": v,
                    "target": "12,5к",
                    "payload": json.dumps(
                        [
                            {"side": True, "text": "За 14 тысяч отдам"},
                            {"side": False, "text": "За 12,5к заберу, 2015 год?"},
                        ],
                        ensure_ascii=False,
                    ),
                }
                for i, v in enumerate(VERTICALS)
            ]
        )

    def test_candidate_order_and_original_text(self):
        dialogs = self.data()
        rows = list(candidate_records(dialogs))
        features = build(dialogs)
        expected = [(i, record["span"]) for i, record in rows]
        actual = list(
            zip(features.candidates.dialog_indices, features.candidates.spans)
        )
        self.assertEqual(actual, expected)
        self.assertTrue(any(r["span"] == "12,5к" and r["label"] == 1 for _, r in rows))
        self.assertFalse(any("14" in r["span"] for _, r in rows))

    def test_candidate_survives_context_truncation(self):
        dialogs = self.data()
        messages = [{"side": False, "text": "а" * 300 + " 12,5к " + "б" * 300}]
        dialogs.loc[0, "payload"] = json.dumps(messages, ensure_ascii=False)
        row = next(
            (i, record)
            for i, record in candidate_records(dialogs)
            if i == 0 and record["span"] == "12,5к"
        )
        tokenizer = FakeTokenizer()
        encoded = encode_rows(tokenizer, [row], 64)[0]
        price_tokens = [2] + tokenizer(["12,5к"])["input_ids"][0] + [2]
        self.assertTrue(
            any(
                encoded[i : i + len(price_tokens)] == price_tokens
                for i in range(len(encoded))
            )
        )
        self.assertLessEqual(len(encoded), 64)

    def test_chat_without_candidates_preserves_dialog_order(self):
        dialogs = self.data()
        dialogs.loc[1, "payload"] = json.dumps(
            [{"side": False, "text": "Здравствуйте, ещё актуально?"}],
            ensure_ascii=False,
        )
        dialogs.loc[1, "target"] = "NONE"
        features = build(dialogs)
        candidates = features.candidates
        self.assertNotIn(1, candidates.dialog_indices)
        self.assertEqual(len(features.dialog_texts), len(dialogs))
        scores = np.where(candidates.spans == "12,5к", 0.9, 0.1)
        predictions, _ = select_predictions(dialogs, candidates, scores)
        np.testing.assert_array_equal(predictions, dialogs.target.to_numpy())

    def test_score_fingerprint_and_legacy_prefix(self):
        candidates, digest = view(self.data())
        scores = np.array(
            [0.9 if span == "12,5к" else 0.01 for span in candidates.spans]
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            np.savez_compressed(
                path / "classic_cal.npz", scores=scores, fingerprint=digest
            )
            np.testing.assert_array_equal(
                load_scores(path, "classic", "cal", digest, len(scores)), scores
            )
            np.savez_compressed(
                path / "rubert_cal.npz", scores=scores, fingerprint=digest
            )
            np.testing.assert_array_equal(
                load_scores(path, "neural", "cal", digest, len(scores)), scores
            )
            np.savez_compressed(
                path / "neural_cal.npz", scores=scores / 2, fingerprint=digest
            )
            np.testing.assert_array_equal(
                load_scores(path, "neural", "cal", digest, len(scores)), scores / 2
            )
            with self.assertRaises(ValueError):
                load_scores(path, "classic", "cal", "wrong", len(scores))

    def test_invalid_scores_are_rejected(self):
        candidates, digest = view(self.data())
        n = len(candidates.spans)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            for scores in (
                np.full(n, np.nan),
                np.full(n, -0.1),
                np.full(n, 1.1),
                np.zeros(n + 1),
            ):
                with self.subTest(scores=scores):
                    np.savez_compressed(
                        path / "classic_cal.npz", scores=scores, fingerprint=digest
                    )
                    with self.assertRaises(ValueError):
                        load_scores(path, "classic", "cal", digest, n)


if __name__ == "__main__":
    unittest.main()
