import unittest

import numpy as np

from price.candidates import Dataset, find_candidates
from price.common import NONE, Chat
from price.evaluation import audit
from price.policy_v8 import Panel, extend, orders, realty, sale_policy, solicited
from price.review_v8 import reviews
from price.services_data import Slice
from price.v9_data import offsets


def chat(text, category="Services", target=None):
    return Chat("a", category, [{"text": text, "side": False}], target)


def sample(c, baseline=NONE, kind="D", event="W", prior=0.4):
    d = Dataset([c])
    n = len(d.owner)
    s = Slice(d, np.full((n, 4), prior), np.array([0]))
    s.d = d
    s.y = np.array([c.target], object)
    s.edge = offsets(d)
    s.v7 = np.array([baseline], object)
    s.q = np.full(n, prior)
    s.tags = np.full(n, "A")
    s.k = np.array([kind])
    s.e = np.array(list(event))
    s.sale = np.array([kind in "VES"])
    s.done = np.array([True])
    s.p2 = np.full(n, prior)
    return s


def make_panel(c, code, **kw):
    s = sample(c, **kw)
    record = next(reviews(s, c.vertical))
    return Panel.make(s, c.vertical, {record.key: code})


class TestV8(unittest.TestCase):
    def test_exact(self):
        for msg, expected in [
            ("Сдам за 58.000₽/мес.", "58.000₽/мес"),
            ("Даю 31+ ку", "31+ ку"),
            ("До 5,6 млн. руб.", "5,6 млн. руб."),
            ("Сниму за 55+ залог", "55"),
            ("За 1200 рублей за квадрат", "1200 рублей за квадрат"),
            ("Плачу 20 тысяч в месяц", "20 тысяч"),
        ]:
            with self.subTest(msg=msg):
                c = chat(msg, "Realty")
                self.assertEqual(extend(c, find_candidates(c)[0]), expected)

    def test_review(self):
        c = chat("Мне уже предложили 7000", target="7000")
        s = sample(c)
        record = next(reviews(s, c.vertical))
        self.assertIn("[7000]", record.text)
        a = make_panel(c, "C")
        c.chat_id = "b"
        c.target = None
        b = make_panel(c, "C")
        self.assertEqual(next(reviews(s, c.vertical)).key, record.key)
        np.testing.assert_equal(a.features, b.features)
        np.testing.assert_equal(a.extra, b.extra)
        self.assertEqual(a.target[0], 1)
        self.assertEqual(b.target[0], 0)
        with self.assertRaises(KeyError):
            Panel.make(s, c.vertical, {})
        for bad in ["CC", "?", ""]:
            with self.assertRaises(ValueError):
                Panel.make(s, c.vertical, {record.key: bad})

    def test_competing_or_market(self):
        p = make_panel(chat("Мне вчера предложили 2300"), "C")
        self.assertEqual(orders(p, np.ones((4, 1)) * 0.6, "core")[0], "2300")
        self.assertEqual(orders(p, np.ones((4, 1)) * 0.1, "core")[0], NONE)
        p = make_panel(chat("В магазинах стоит 2300"), "M", baseline="2300")
        self.assertEqual(orders(p, np.ones((4, 1)) * 0.8, "core")[0], NONE)

    def test_request_or_quote(self):
        for tag, want in [("H", "3300"), ("Q", NONE), ("X", NONE)]:
            p = make_panel(chat("За 3300?"), tag, event="Q")
            self.assertEqual(orders(p, np.ones((4, 1)) * 0.8, "core")[0], want)
        p = make_panel(chat("За 100,200,300 или 400?"), "HH", event="QQ")
        self.assertEqual(orders(p, np.ones((4, 2)) * 0.8, "core")[0], NONE)

    def test_negotiation(self):
        c = chat("Хочу 400")
        c.messages.append({"text": "Край 390", "side": False})
        s = sample(c, "390", "V", "KF")
        self.assertEqual(sale_policy(s, s.v7)[0], "400")
        c.messages.insert(1, {"text": "Дорого", "side": True})
        s = sample(c, "390", "V", "KF")
        self.assertEqual(sale_policy(s, s.v7)[0], "390")
        s = sample(chat("За 1'250'000"), kind="S", event="NNK")
        self.assertEqual(solicited(s)[0], "1'250'000")

    def test_instalment(self):
        p = make_panel(
            chat("В рассрочку по 35000 в месяц", "Realty"), "F", baseline="35000"
        )
        self.assertEqual(realty(p, "open")[0], NONE)
        p = make_panel(chat("Заберу за 35000", "Realty"), "T", baseline="35000")
        self.assertEqual(realty(p, "open")[0], "35000")

    def test_wrong_to_wrong(self):
        a, b, c = (
            np.array(x) for x in (["9", "6", NONE], ["7", NONE, "2"], ["5", "6", NONE])
        )
        r = audit(a, b, c)
        self.assertEqual(r["replaced"], {"n": 1, "fixed": 0, "broken": 0})
        self.assertEqual(r["added"]["fixed"], 1)
        self.assertEqual(r["removed"]["fixed"], 1)
