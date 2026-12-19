import unittest
from dataclasses import replace

import numpy as np

from price.assembly import label
from price.candidates import find_candidates
from price.common import NONE, Chat
from price.evaluation import error_type, macro_ci
from price.evidence_v9 import same
from price.policy_v9 import alternatives
from price.review_v9 import task
from price.v9_data import Example


def make(*dialog, old=NONE, cat="Goods", tags=None, events=None, kind="-", prob=0.35):
    messages = [{"text": t[1:], "side": t.startswith("-")} for t in dialog]
    c = Chat("synthetic", cat, messages, None)
    spans = find_candidates(c)
    n = len(spans)
    p = np.broadcast_to(prob, (n,))
    return Example(
        c, "test", -1, spans, old, p, tags or "-" * n, events or "-" * n, kind
    )


def run(r, role="-", name="v9"):
    p = np.full((len(r.spans), 7), 0.4)
    rv = task(r, p)
    return alternatives(r, rv, role, p)[name].price


class TestV9(unittest.TestCase):
    def test_phrase_and_zeros(self):
        self.assertEqual(run(make("+Заберу за 14  000₽!", old="14")), "14  000₽")
        self.assertEqual(run(make("+Есть 30 тисич", old="30")), "30 тисич")
        self.assertEqual(run(make("+Отдам за 43т/р", old="43т")), "43т/р")
        self.assertEqual(run(make("+За 13000 ток могу", old="13000")), "13000")

    def test_slang_requires_intent(self):
        self.assertEqual(run(make("+За стольник заберу")), "стольник")
        self.assertEqual(run(make("+Косарь за доставку")), NONE)
        self.assertEqual(run(make("+Кто готов?", "-Забирайте за косарь")), NONE)

    def test_join_only_price(self):
        self.assertEqual(run(make("+Готов 3м.8т", old="8т", cat="Realty")), "3м.8т")
        self.assertEqual(run(make("+3.00000", "-3.200", cat="Transport")), "3.00000")
        self.assertEqual(
            run(make("+3.00000", "-Уточните марку", cat="Transport")), NONE
        )

    def test_scaled_repeat(self):
        self.assertTrue(same(91, 91000))
        self.assertFalse(same(91, 91001))
        self.assertEqual(
            run(make("+Дам 87к", "-Мало", "+Могу только 87", old="87", tags="FB")),
            "87к",
        )
        self.assertEqual(
            run(make("+Раньше стоил 87к", "+Дам 87", old="87", tags="AB")), "87"
        )

    def test_spaces_dont_break_ties(self):
        r = make(
            "+Могу дать 13тр",
            "-Уточните ваше имя",
            "+Готов за 13 тр",
            old="13тр",
            tags="BB",
        )
        self.assertEqual(run(r), "13тр")

    def test_buyer_turn(self):
        self.assertEqual(
            run(make("+70", "+А за", "+Отдадите?", "-Нет", tags="U"), "D"), "70"
        )
        self.assertEqual(run(make("+70", "-Нет", "+Отдадите?", tags="U"), "D"), NONE)

    def test_seller_confirms_offer(self):
        r = make(
            "+Торг на 700 тысяч возможен?", "-За 700 не отдам", cat="Realty", tags="C"
        )
        self.assertEqual(run(r, "H"), "700 тысяч")
        self.assertEqual(run(r, "F"), NONE)

    def test_echo(self):
        r = make("-Хочу 18", "+Это 18 000?", "-Да", old="18 000", tags="Q")
        self.assertEqual(run(r, "E"), NONE)
        self.assertEqual(run(r, "D"), "18 000")

    def test_service_valuation(self):
        r = make(
            "+Цену вижу в 225 тыс", "-Можно фото?", cat="Services", kind="V", prob=0.01
        )
        self.assertEqual(run(r, "V"), "225 тыс")
        self.assertEqual(run(r, "A"), NONE)

    def test_same_item(self):
        r = make(
            "+Возьмёте за 18к?",
            "-За 12 возьмем",
            "+Меньше 18 не отдам",
            cat="Services",
            tags="SS",
            events="OF",
            kind="E",
            prob=[0.3, 0.14],
        )
        self.assertEqual(run(r, "T"), "18к")
        self.assertEqual(run(r, "U"), NONE)

    def test_counter_after_refusal(self):
        r = make(
            "+Не интересует монитор 9000₽?",
            "-За эту цену нет",
            "+А за сколько?",
            "-Выкупаем по 5000",
            cat="Services",
            kind="E",
            tags="S",
            events="O",
        )
        self.assertEqual(run(r, "T"), "9000₽")
        self.assertEqual(run(r, "T", "no_counter"), NONE)
        self.assertEqual(run(r, "A"), NONE)
        r.chat.messages[-1]["text"] = "В 19 часов на месте"
        self.assertEqual(run(r, "T"), NONE)
        r.chat.messages[-1]["text"] = "Выкупаем по 15000"
        self.assertEqual(run(r, "T"), NONE)

    def test_quote_requires_context(self):
        r = make(
            "+Нам насчитали 16000",
            "-За ту же работу?",
            cat="Services",
            tags="A",
            events="W",
            kind="D",
        )
        self.assertEqual(run(r, "C"), "16000")
        self.assertEqual(run(r, "C", "core"), NONE)
        self.assertEqual(run(r, "A"), NONE)

    def test_blind_context(self):
        r = make("+Одни перчатки за 2700 какого размера?", old="2700", tags="Q")
        p = np.zeros((1, 7))
        rv = task(r, p)
        changed = replace(
            r, chat=replace(r.chat, chat_id="another", target="2700"), split="val"
        )
        self.assertEqual(rv, task(changed, p))
        with self.assertRaises(ValueError):
            label(rv, {rv.key: "incorrect"})

    def test_missing_span_is_distinct(self):
        row = make("+Есть 30 тисич")
        row.chat = replace(row.chat, target="30 тисич")
        self.assertEqual(error_type(row, "30"), "no_exact_span")
        self.assertEqual(error_type(row, "30 тисич"), "correct")
        row.chat = replace(row.chat, target="30")
        self.assertEqual(error_type(row, NONE), "missed")

    def test_paired(self):
        y = np.array([NONE, "20"])
        self.assertEqual(macro_ci([(y, y, y)]), [0, 0])


if __name__ == "__main__":
    unittest.main()
