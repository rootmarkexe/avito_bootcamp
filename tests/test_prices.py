import unittest

from candidates import spans, value


class Prices(unittest.TestCase):
    def test_literal_spans(self):
        for price in [
            "12 тысяч",
            "тысяч 5",
            "пять тысяч",
            "полтора миллиона",
            "тыщу",
            "12,5к",
            "12.5К",
            "2м 400",
            "миллион 100",
            "1 млн 50",
            "4млн 900 т",
            "1’850",
            "80.000 руб/мес",
            "27+ ку",
            "1 500 000 рублей",
            "15–17 тысяч",
        ]:
            with self.subTest(price=price):
                text = "Готов заплатить " + price + "?"
                candidates = spans(text)
                self.assertIn((len("Готов заплатить "), len(text) - 1), candidates)
                self.assertIn(price, [text[a:b] for a, b in candidates])

    def test_value(self):
        for price, n in [
            ("12 тысяч", 12000),
            ("тысяч 5", 5000),
            ("пять тысяч", 5000),
            ("полтора миллиона", 1500000),
            ("шесть сотен", 600),
            ("тыщу", 1000),
            ("12,5к", 12500),
            ("12.5К", 12500),
            ("2м 400", 2400000),
            ("миллион 100", 1100000),
            ("1 млн 50", 1050000),
            ("4млн 900 т", 4900000),
            ("1’850", 1850),
            ("80.000 руб/мес", 80000),
            ("1 500 000 рублей", 1500000),
            ("15–17 тысяч", 17000),
        ]:
            with self.subTest(price=price):
                self.assertEqual(value(price)[0], n)

    def test_placeholder(self):
        text = "<PHONE-#0> за 500 заберу"
        self.assertNotIn("0", [text[a:b] for a, b in spans(text)])

    @unittest.expectedFailure
    def test_known_limitation(self):
        text = "За шесть сотен заберу"
        self.assertIn("шесть сотен", [text[a:b] for a, b in spans(text)])


if __name__ == "__main__":
    unittest.main()
