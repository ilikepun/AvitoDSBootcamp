"""Простой ориентир. Берём самую большую сумму из реплик покупателя."""

import re

from price.common import NONE

AMOUNT = re.compile(
    r"(?P<num>\d{1,3}(?:[ \xa0.]\d{3})+(?!\d)|\d+(?:[.,]\d+)?)"
    r"(?:\s*(?P<unit>миллион[а-я]*|млн|тысяч[а-я]*|тыс|тр|[ктk])\b)?"
    r"(?:\s*(?:рублей\b|руб\b|р\b|₽))?",
    re.IGNORECASE,
)


def amount(match):
    num = re.sub(r"[ \xa0]|\.(?=\d{3}(?:\.|$))", "", match["num"]).replace(",", ".")
    unit = (match["unit"] or "").lower()
    scale = 1_000_000 if unit.startswith("м") else 1000 if unit else 1
    return float(num) * scale


def baseline(chat):
    matches = (
        m for s in chat.buyer() for m in AMOUNT.finditer(re.sub(r"<[^>]*>", " ", s))
    )
    best = max(matches, default=None, key=amount)
    return best[0] if best else NONE
