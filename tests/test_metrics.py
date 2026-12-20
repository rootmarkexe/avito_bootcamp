import unittest

import pandas as pd

from metrics import macro_f1, metric


class MetricsTests(unittest.TestCase):
    def test_exact_span_and_none(self):
        df = pd.DataFrame(
            {
                "vertical": ["Goods", "Goods", "Goods", "Transport", "Realty"],
                "target": ["100", "1000", "NONE", "NONE", "50"],
                "prediction": ["100", "1 000", "NONE", "100", "NONE"],
            }
        )
        self.assertEqual(
            metric(df, df.prediction),
            {
                "macro": 0.125,
                "Goods": 0.5,
                "Transport": 0.0,
                "Realty": 0.0,
                "Services": 0.0,
            },
        )
        scores, macro = macro_f1(df)
        self.assertEqual(scores["Goods"], 0.5)
        self.assertEqual(macro, 0.125)
