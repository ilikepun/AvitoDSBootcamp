import unittest
from types import SimpleNamespace

import numpy as np

from price.candidates import Dataset
from price.common import NONE, VERTICALS, Chat
from price.offer_rank import expand, feature_set, fit_model, mixture
from price.offer_roles import margin, read_roles, screen, tasks5


def sample(label="100", uid="x"):
    d = Dataset(
        [
            Chat(
                uid,
                "Goods",
                [
                    {"side": True, "text": "Цена 250"},
                    {"side": False, "text": "Заберу за 100, доставка 30"},
                ],
                label,
            ),
            Chat("a", "Transport", [{"side": False, "text": "Пробег 150"}], NONE),
            Chat("b", "Realty", [{"side": False, "text": "Могу 6 млн"}], "6 млн"),
            Chat("c", "Services", [{"side": False, "text": "Бюджет 300"}], "300"),
            Chat("d", "Goods", [], NONE),
        ]
    )
    p = np.array([0.50, 0.24, 0.31, 0.81, 0.41])
    cuts = dict.fromkeys(VERTICALS, 0.4)
    return SimpleNamespace(
        d=d,
        scores=p,
        p1=p,
        p2=p,
        vs=np.array([c.vertical for c in d.chats]),
        best=np.array([0.5, 0.31, 0.81, 0.41, 0]),
        pred=d.decode(p, cuts),
        cuts=cuts,
    )


class Offers(unittest.TestCase):
    def test_scopes(self):
        a = sample()
        self.assertEqual(list(screen(a)), [True, True, False, False, False])
        self.assertEqual(list(margin(a)), [False, False, True, False, False])
        tasks = list(tasks5(a))
        self.assertEqual(tasks[0].rows, [0, 1])
        self.assertNotIn("[250]", tasks[0].text)
        with self.assertRaises(KeyError):
            read_roles(a, {}, screen(a))
        for bad in ["B", "BCQ", "BZ"]:
            with self.assertRaises(ValueError):
                read_roles(a, {tasks[0].key: bad}, screen(a))

    def test_roles_do_not_see_labels(self):
        a, b = sample(), sample(None, "new")
        cache = {t.key: code for t, code in zip(tasks5(a), ["BC", "N"], strict=True)}
        x, y = [feature_set(s, read_roles(s, cache, screen(s))) for s in (a, b)]
        self.assertNotEqual(x.target[0], y.target[0])
        np.testing.assert_array_equal(x.matrix("full"), y.matrix("full"))
        np.testing.assert_array_equal(x.prior, y.prior)

        keep = np.array([False, True, True, True, True])
        np.testing.assert_allclose(
            fit_model(x, keep, "full"), fit_model(y, keep, "full")
        )
        for model in ["simple", "full", "choice", "blend"]:
            pred = mixture(b, y, x, screen(a), model)
            np.testing.assert_array_equal(pred[2:], b.pred[2:])

    def test_boundaries(self):
        for text, part, want in [
            ("Миллион 200 дам", "Миллион", "Миллион 200"),
            ("Могу 1’850", "850", "1’850"),
            ("Отдам 1 млн 50", "1 млн", "1 млн 50"),
            ("Бюджет 1 млн 2 дня", "1 млн", "1 млн"),
            ("Есть 14' 000", "14", "14' 000"),
            ("За 1 млн 500 тысяч?", "1 млн 500 тысяч", "1 млн 500 тысяч"),
            ("Согласен на 4.5", "4.5", "4.5"),
        ]:
            c = Chat("z", "Realty", [{"text": text, "side": False}], None)
            x = next(x for x in Dataset([c]).spans[0] if x.text == part)
            self.assertEqual(expand(c, x), want)
