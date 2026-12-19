import unittest

import numpy as np

from price.candidates import Dataset
from price.common import NONE, Chat
from price.dialog_v7 import annotate, dialogs
from price.services_data import Slice
from price.services_rank import Inputs
from price.services_v7 import (
    Panel,
    buyback,
    conditional,
    distributed,
    estimate,
    filter_order,
    majority,
    trainable,
)


def sample(texts, targets):
    chats = [
        Chat(
            str(i),
            "Services",
            [{"text": "Сколько хотите?", "side": True}, {"text": t, "side": False}],
            y,
        )
        for i, (t, y) in enumerate(zip(texts, targets, strict=True))
    ]
    d = Dataset(chats)
    return Slice(d, np.full((len(d.owner), 4), 0.6), np.arange(len(chats)))


def panel(last):
    s = sample(
        ["Дам за 12", "За 25", "Продам за 31", "За 45"], ["12", NONE, "31", last]
    )
    tags = np.full(len(s.data.owner), "S")
    cache = {d.key: "VK" for d in dialogs(s, tags)}
    return Panel.create(Inputs.make(s, tags), cache)


class V7Tests(unittest.TestCase):
    def test_blind_context(self):
        a, b = panel("45"), panel(None)
        b.data.sample.data.chats[-1].chat_id = "another"
        ctx = [list(dialogs(p.data.sample, p.data.tags))[-1] for p in (a, b)]
        self.assertIn("-Сколько хотите?", ctx[0].text)
        self.assertIn("[45]", ctx[0].text)
        self.assertEqual(ctx[0].key, ctx[1].key)
        self.assertNotEqual(a.y[-1], b.y[-1])
        np.testing.assert_array_equal(a.gate_features, b.gate_features)
        np.testing.assert_array_equal(a.matrix("choice"), b.matrix("choice"))
        fit = a.data.sample.fold != 3
        u, v = (estimate(p, p, fit) for p in (a, b))
        for attr in ("base", "presence", "choice"):
            np.testing.assert_allclose(getattr(u, attr), getattr(v, attr))

    def test_coverage(self):
        p = panel("не извлекается")
        ids = trainable(p, np.ones(4, bool), "buyback")
        np.testing.assert_array_equal(ids, [True, True, True, False])
        self.assertFalse(p.chats("orders").any())

    def test_annotations(self):
        s = sample(["От 10 до 30"], [None])
        tags = np.array(["S", "S"])
        key = next(dialogs(s, tags)).key
        with self.assertRaises(KeyError):
            annotate(s, tags, {})
        for bad in ["K", "ZLK", "VZZ"]:
            with self.assertRaises(ValueError):
                annotate(s, tags, {key: bad})
        kind, event = annotate(s, tags, {key: "VLK"})
        self.assertEqual(kind[0], "V")
        self.assertEqual("".join(event), "LK")

    def test_softmax_with_none_and_repeats(self):
        owner = np.array([0, 0, 0, 3])
        q, z = conditional(np.zeros(4), owner)
        np.testing.assert_allclose(np.exp(-z), [0.25, 0.5])
        np.testing.assert_allclose(q, [0.25, 0.25, 0.25, 0.5])
        x = distributed(q, owner, np.array(["20", "10", "20", "20"]))
        np.testing.assert_allclose(x, [0.5, 0.25, 0.5, 0.5])
        q, _ = conditional(np.array([1000.0, 0.0, 1000.0, -1000.0]), owner)
        np.testing.assert_allclose(q, [0.5, 0, 0.5, 0])

    def test_buyback(self):
        v = np.array(["20", "18", "18"])
        e = np.array(list("KTF"))
        a = np.array([0.15, 0.25, 0.15])
        b = np.array([0.1, 0.3, 0.3])
        self.assertEqual(buyback(v, e, a, b, 0.4, NONE)["buyback"], NONE)
        self.assertEqual(buyback(v, e, a, b, 0.8, NONE)["buyback"], "18")
        self.assertEqual(buyback(v, e, a, b, 0.8, "20")["buyback"], "20")
        self.assertEqual(
            buyback(v[:1], e[:1], a[:1], b[:1], 0.8, "20")["buyback"], "20"
        )
        self.assertEqual(
            buyback(v[:1], e[:1], a[:1], b[:1], 0.1, "20")["buyback"], NONE
        )

    def test_tariff_filter(self):
        self.assertEqual(filter_order("D", ["Q", "N"], [0.6, 0.1], "500"), NONE)
        self.assertEqual(filter_order("D", ["Q", "B"], [0.1, 0.7], "300"), "300")
        self.assertEqual(filter_order("J", ["O"], [0.7], "350"), NONE)

    def test_majority_exact(self):
        votes = [
            ["12", "500", "3к"],
            ["12", "500", "3"],
            ["12к", "500", "3к"],
            ["12к", NONE, "3к"],
        ]
        out = majority(
            np.array([NONE, NONE, "3"]), np.array(["12", "500", "3к"]), votes
        )
        self.assertEqual(out.tolist(), [NONE, "500", "3к"])
