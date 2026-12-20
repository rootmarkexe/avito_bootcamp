import json
import unittest

import numpy as np
import pandas as pd

from blend import fit, predict, weights
from classic import build
from data_utils import candidate_records
from decision import select_predictions
from structures import CandidateIndex


class DataIsolationTests(unittest.TestCase):
    def test_features_do_not_depend_on_target(self):
        rows = pd.DataFrame(
            [
                {
                    "chat_id": "001",
                    "vertical": "Goods",
                    "target": "12,5к",
                    "payload": json.dumps(
                        [
                            {"side": True, "text": "Цена 15 тысяч"},
                            {"side": False, "text": "До 12,5к могу заплатить"},
                        ],
                        ensure_ascii=False,
                    ),
                }
            ]
        )
        without = rows.drop(columns="target")
        x, y = build(rows), build(without)
        np.testing.assert_array_equal(x.numeric_features, y.numeric_features)
        self.assertEqual(x.text_features, y.text_features)
        np.testing.assert_array_equal(
            x.candidates.dialog_indices, y.candidates.dialog_indices
        )
        np.testing.assert_array_equal(x.candidates.spans, y.candidates.spans)
        self.assertEqual(x.dialog_texts, y.dialog_texts)
        a, b = list(candidate_records(rows)), list(candidate_records(without))
        self.assertEqual(len(a), len(b))
        for (i, r), (j, s) in zip(a, b):
            self.assertEqual(i, j)
            self.assertEqual(
                {k: v for k, v in r.items() if k != "label"},
                {k: v for k, v in s.items() if k != "label"},
            )

    def test_blend(self):
        d = pd.DataFrame(
            {
                "vertical": ["Goods", "Transport", "Realty", "Services"],
                "target": ["1", "2", "3", "4"],
            }
        )
        x = CandidateIndex(np.arange(4), np.array(["1", "2", "3", "4"]))
        models = [np.full(4, 0.9), np.full(4, 0.1)]
        selected, _ = fit(d, x, models)
        self.assertEqual(list(predict(d, x, models, selected)), list(d.target))
        self.assertEqual(len(list(weights(3))), 15)

    def test_decision_preserves_first_span_on_tie(self):
        dialogs = pd.DataFrame({"vertical": ["Goods", "Services"]})
        candidates = CandidateIndex(
            dialog_indices=np.array([0, 0, 1]),
            spans=np.array(["12,5к", "12,5", "500"]),
        )
        predicted, confidence = select_predictions(
            dialogs, candidates, np.array([0.6, 0.6, 0.3]), {"Services": 0.4}
        )
        np.testing.assert_array_equal(predicted, ["12,5к", "NONE"])
        np.testing.assert_array_equal(confidence, [0.6, 0.3])
