import tempfile
import unittest
from pathlib import Path

from price.baseline import baseline
from price.candidates import Dataset, find_candidates
from price.common import NONE, VERTICALS, Chat, bootstrap_interval, folds, metrics
from price.submission import check_submission, write_submission


def example(text, target=NONE, chat_id="007", reply=""):
    return Chat(
        chat_id,
        "Goods",
        [{"text": text, "side": False}, {"text": reply, "side": True}],
        target,
    )


class PriceTests(unittest.TestCase):
    def test_fragments(self):
        cases = {
            "За 12,5к заберу?": ["12,5к"],
            "В пределах 2 000 000.": ["2 000 000"],
            "500 край": ["500"],
            "До 1 млн 200 тысяч": ["1 млн 200 тысяч"],
            "Могу 3 т.р.": ["3 т.р."],
            "До 2,5 млн рублей.": ["2,5 млн рублей"],
            "От 10 до 12 тысяч": ["10", "12 тысяч"],
            "Мой бюджет 30–40 тыс.": ["30", "40 тыс"],
            "Шесть сотен": ["Шесть сотен"],
            "Дам 2 000 ₽.": ["2 000 ₽"],
            r"<PHONE-#0>\uD83C\uDF1E": [],
        }
        for message, expected in cases.items():
            with self.subTest(message=message):
                spans = find_candidates(example(message, reply="За 32 отдам"))
                self.assertEqual([s.text for s in spans], expected)
                for s in spans:
                    self.assertEqual(message[s.start : s.end], s.text)

    def test_no_seller(self):
        c = example("Торг возможен?", reply="За 14 тысяч отдам")
        self.assertEqual(baseline(c), NONE)
        self.assertEqual(find_candidates(c), [])

    def test_exact_f1(self):
        chats = [
            example("", t) for t in ("13 тысяч", NONE, "8.5к", "шесть сотен", NONE)
        ]
        res = metrics(chats, ["13 тысяч", "1 лям", "8к", NONE, NONE])["Goods"]
        self.assertEqual((res["P"], res["T"], res["C"]), (3, 3, 1))
        self.assertAlmostEqual(res["f1"], 1 / 3)

    def test_identical_dialogues_stay_together(self):
        chats = [
            example(f"Дам {n}", str(n), str(2 * n + i))
            for n in range(10)
            for i in range(2)
        ]
        for train, valid in folds(chats, n=3):
            self.assertTrue(
                {chats[i].target for i in train}.isdisjoint(
                    {chats[i].target for i in valid}
                )
            )

    def test_perfect_score(self):
        chats = [Chat(str(i), v, [], "5") for i, v in enumerate(VERTICALS)]
        self.assertEqual(list(bootstrap_interval(chats, ["5"] * 4)), [1.0, 1.0])

    def test_extra_price_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "answer.csv"
            path.write_text("chat_id,target_price\n007,4000\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                check_submission(path, [example("Дорого", reply="4000")])

    def test_csv(self):
        chats = [example("12,5к"), example("Дорого", chat_id="008")]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "answer.csv"
            write_submission(path, chats, ["12,5к", NONE])
            self.assertIn('007,"12,5к"', path.read_text(encoding="utf-8"))
            path.write_text(
                "chat_id,target_price\n007,NONE\n007,NONE\n", encoding="utf-8"
            )
            with self.assertRaises(ValueError):
                check_submission(path, chats)

    def test_decode(self):
        import numpy as np

        d = Dataset([example("10–15 тысяч"), example("Дорого"), example("25 см")])
        self.assertEqual(
            d.decode(np.array([0.3, 0.8, 0.1]), {"Goods": 0.4}).tolist(),
            ["15 тысяч", NONE, NONE],
        )


if __name__ == "__main__":
    unittest.main()
