import tempfile
import unittest
from pathlib import Path

import numpy as np

from price.candidates import Dataset
from price.common import NONE, Chat
from price.evaluation import summary
from price.intent import roles, tasks
from price.services_data import Slice
from price.services_rank import Inputs, normalized, predict
from price.submission import check_submission, write_submission


def make(text, answer=None, seller=""):
    c = Chat(
        "id",
        "Services",
        [{"text": seller, "side": True}, {"text": text, "side": False}],
        answer,
    )
    d = Dataset([c])
    return Slice(d, np.full((len(d.owner), 4), 0.6), np.array([0]))


class V4Tests(unittest.TestCase):
    def test_exact(self):
        for text, part, want in [
            ("Дам тысяч 8.", "8", "тысяч 8"),
            ("Бюджет 500₽/час", "500₽", "500₽/час"),
            ("Могу 1'200'000", "000", "1'200'000"),
            ("15 минут", "15", "15"),
            ("До 12,5к", "12,5к", "12,5к"),
            ("За 7 тыс", "NONE", "NONE"),
        ]:
            with self.subTest(want=want):
                s = make(text)
                self.assertEqual(normalized(s, np.array([part], dtype=object))[0], want)

    def test_no_targets_in_keys_or_features(self):
        a, b = (
            make("За 5 приедете?", "5", "Цена 7"),
            make("За 5 приедете?", None, "Цена 7"),
        )
        b.data.chats[0].chat_id = "another"
        b.fold[:] = -1
        key = next(tasks(a)).key
        self.assertEqual(key, next(tasks(b)).key)
        lookup = {key: "F"}
        u, v = (Inputs.make(s, roles(s, lookup, [True])) for s in (a, b))
        for name in ("balance", "auto", "negotiation"):
            np.testing.assert_array_equal(u.matrix(name), v.matrix(name))
        self.assertNotEqual(u.target[0], v.target[0])

    def test_invalid_cache_fails_closed(self):
        s = make("Бюджет 3000-5000")
        key = next(tasks(s)).key
        with self.assertRaises(KeyError):
            roles(s, {}, [True])
        for bad in ("L", "LLB", "LZ"):
            with self.assertRaises(ValueError):
                roles(s, {key: bad}, [True])
        self.assertEqual(list(roles(s, {key: "LB"}, [True])), ["L", "B"])

    def test_crossfit_labels(self):
        examples = [
            make("Бюджет 4000", "4000"),
            make("Ровно 4000 штук", NONE),
            make("До 3000", "3000"),
        ]
        d = Dataset([s.data.chats[0] for s in examples])
        s = Slice(d, np.full((3, 4), 0.5), np.arange(3))
        m = Inputs.make(s, np.array(["B", "N", "B"]))
        p = predict(m, m, s.fold != 2, "balance", "light")
        m.target[2] = 0
        np.testing.assert_array_equal(p, predict(m, m, s.fold != 2, "balance", "light"))
        self.assertGreater(p[2], p[1])

    def test_wrong_price(self):
        r = summary(
            np.array(["15", NONE]), np.array(["12", NONE]), np.array(["15", NONE])
        )
        self.assertEqual(r["baseline"]["wrong_price"], 1)
        self.assertEqual(r["delta"], 1)

    def test_no_seller_text(self):
        s = make("Дам 3500", None, "За 5500")
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "answer.csv"
            write_submission(f, s.data.chats, ["3500"])
            self.assertEqual(check_submission(f, s.data.chats), {"id": "3500"})
            with self.assertRaises(ValueError):
                write_submission(f, s.data.chats, ["5500"])
