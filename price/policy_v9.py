import re
from dataclasses import dataclass

import numpy as np

from price.common import NONE
from price.evidence_v9 import MISSPELLED, PROPOSE, SPLIT, normalized, propose, views
from price.service_context import seller_amounts


@dataclass(frozen=True)
class Change:
    name: str
    price: str
    group: str


def spelling(r):
    for name, value in propose(r):
        if name == "format":
            return Change(name, value, "shape")
        if name == "slang" and not r.spans:
            return Change(name, value, "shape")
        if name == "joined":
            if re.fullmatch(r"\d{1,2}[.,]0{4,5}", value) and any(
                v.counters
                and v.first
                and re.fullmatch(r"[\d., ]+", v.after)
                and len(r.spans) == 2
                for v in views(r)
            ):
                return Change("counter", value, "shape")
            if (
                MISSPELLED.fullmatch(value)
                and not re.search(
                    r"пробег|км\b|метров|размер", normalized(" ".join(r.chat.buyer()))
                )
                and (
                    max(r.prob) > 0.12 or any(PROPOSE.search(v.turn) for v in views(r))
                )
            ):
                return Change("unit", value, "shape")
            if (
                SPLIT.fullmatch(value)
                and re.search(r"\d\s*[лтм]\b", value, re.IGNORECASE)
                and any(PROPOSE.search(v.phrase) for v in views(r))
            ):
                return Change("compound", value, "shape")


def detailed(r):
    """Второе написание той же цены. Не принимаем простую замену разделителя."""
    if r.old == NONE:
        return
    candidates = []
    vv = list(views(r))
    for j, x in enumerate(r.spans):
        if x.text != r.old:
            continue
        for z in vv[j].equivalent:
            s = r.spans[z]
            if (
                x.message == s.message
                or s.text == x.text
                or r.tags[z] in "CQANRL"
                or r.events[z] in "CPNQR"
                or r.prob[z] < 0.03
            ):
                continue
            if re.search(
                r"не понял|уточнит\w* (?:сумм|цен)|сколько это", vv[z].before
            ) and (
                z > j
                and s.currency
                and s.scale
                and not x.currency
                and len(s.text) > len(x.text)
            ):
                raw = r.chat.messages[s.message]["text"]
                full = s.text
                if "." in s.text and raw[s.end :].startswith("."):
                    full += "."
                return Change("clarified", full, "alias")
            if not x.text.isdigit() or len(s.text) <= len(x.text):
                continue
            if s.scale and s.number == x.number:
                priority = 2
            elif (
                s.value() >= x.value() * 1000
                and not s.scale
                and re.fullmatch(r"\d{1,3}(?:[ .,\u00a0]?\d{3}){1,2}", s.number)
            ):
                priority = 1
            else:
                continue
            candidates.append((priority, r.prob[z], s.text))
    if candidates:
        return Change("unit_in_repeat", max(candidates)[2], "alias")


def nonprice(r, code, rv):
    if r.cat == "Services":
        if code == "A" and r.events[rv.j] != "D":
            return Change("past_or_unrelated", NONE, "exclude")
        return
    for name, value in propose(r):
        if code == "E" and name in {"identify", "echo", "confirm"}:
            return Change(name, value, "exclude")
        if (
            code == "S"
            and name == "own_item"
            and any(re.search("продал бы|продала бы", v.right) for v in views(r))
        ):
            return Change("hypothetical_sale", value, "exclude")
        if name == "last_price":
            return Change(name, value, "dialogue")


def buyback_counter(r, v, s):
    """Цена выкупа электроники в первом ходе и встречная ставка в ответ.

    После отказа клиент может ещё раз спросить о цене. Учитываем второй
    ответ с явным глаголом выкупа. Конкурирующие ставки клиента исключаем.
    """
    if not (
        r.kind == "E"
        and v.first
        and r.events[v.ix] == "O"
        and r.events.count("O") == 1
        and not set("TFK").intersection(r.events)
        and s.currency
        and r.prob[v.ix] >= 0.2
    ):
        return False
    reply = re.fullmatch(r"(?:не[т]?[\s,.]+)?\d+(?:\s*[-–]\s*\d+)?[ .!]*", v.after)
    if reply:
        quotes = [v.after]
    elif re.search(r"(?:за .*цен|дорого|не интерес|много)", v.after):
        msgs = r.chat.messages[s.message + 1 :]
        replies = [normalized(m["text"]) for m in msgs if m["side"] and m["text"]]
        quotes = [
            t for t in replies[:2] if re.search(r"скуп|выкуп|забер|возьм|можем дать", t)
        ]
    else:
        return False
    return any(
        0.2 * s.value() <= amount * factor < s.value()
        for t in quotes
        for amount in seller_amounts(t)
        for factor in (1, 1000)
    )


def restore(r, code, rv, scores):
    if rv is None:
        return
    j = rv.j
    s = r.spans[j]
    v = list(views(r))[j]
    confidence = float(np.mean(scores[j, :2]))
    reasons = {key for key, price in propose(r) if price == s.text}
    if r.cat == "Services":
        if code in "VT" and "valuation" in reasons:
            return Change("valuation", s.text, "dialogue")
        if code == "T" and "repeated_ask" in reasons and s.scale and r.prob[j] >= 0.2:
            return Change("repeated_ask", s.text, "dialogue")
        if code == "T" and buyback_counter(r, v, s):
            return Change("buyback_counter", s.text, "dialogue")
        if (
            code == "C"
            and "quote_for_job" in reasons
            and re.search(r"мне|нам", v.left)
            and not re.search(r"ищ[уе]м? дешевле|не готов|дорого|отказ", v.turn)
        ):
            return Change("quote_for_job", s.text, "other_bid")
        return
    if code not in "DH":
        return
    for name in (
        "limit",
        "purchase",
        "split_turn",
        "seller_interprets",
        "prefix",
        "commit",
    ):
        if name in reasons:
            return Change(name, s.text, "dialogue")
    if (
        code == "H"
        and r.tags[j] in "IC"
        and r.prob[j] > 0.20
        and confidence >= 0.36
        and not any(t in "BF" for t in r.tags)
    ):
        return Change("countered", s.text, "dialogue")
    if code == "D" and r.tags[j] == "I" and confidence >= 0.5:
        return Change("short_bid", s.text, "dialogue")


def alternatives(r, rv, code, scores):
    base = Change("keep", r.old, "keep")
    shape = spelling(r)
    alias = detailed(r)
    action = nonprice(r, code, rv) if r.old != NONE else restore(r, code, rv, scores)
    chosen = shape or alias or action or base
    full = chosen
    if full == base and rv is not None:
        j = rv.j
        if r.old == NONE and code in "DHVTYC":
            full = Change("permissive", r.spans[j].text, "broad")
        elif r.old != NONE and code in "AENSRF":
            full = Change("permissive", NONE, "broad")
    return {
        "v8": base,
        "shape": shape or base,
        "shape_alias": shape or alias or base,
        "requests": action if action and action.group == "dialogue" else base,
        "exclusions": action if action and action.group == "exclude" else base,
        "no_counter": base if chosen.name == "buyback_counter" else chosen,
        "core": base if chosen.group == "other_bid" else chosen,
        "v9": chosen,
        "broad": full,
    }
