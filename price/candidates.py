"""Поиск границ сумм. Нормализация применяется только к признакам."""

import re
from dataclasses import dataclass

import numpy as np

MONEY = r"(?:рэ|руб(?:л(?:ей|я|ь|и|ях))?|р|rub|доллар(?:а|ов)?|евро|дирхам)\b|[₽$€]"
MILLION = (
    r"миллион(?:а|ов|у)?|милион(?:а|ов)?|мильон|млн|милл?|мл|лям(?:а|ов|чик)?|лимон|м"
)
KILO = r"тысяч(?:и|у|а)?|тыщ[аиу]?|тысч?|тсч|тис|т|кк?|k"
NUMBER = (
    r"(?:\d{1,4}(?:(?:[ \xa0\u202f.,:]|\. )\d{3}){1,2}(?!\d)|\d+(?:[.,]\d{1,3}(?!\d))?)"
)
WORD = (
    r"один|одну|одна|два|две|три|четыре|пять|шесть|семь|восемь|девять|десять|"
    r"(?:один|две|три|четыр|пят|шест|сем|восем|девят)надцать|двадцать|тридцать|сорок|"
    r"(?:пять|шесть|семь|восемь)десят|девяносто|сто|двести|триста|четыреста|"
    r"(?:пять|шесть|семь|восемь|девять)сот|полтора|полторы|полмиллиона|"
    r"сотку|десятку|пят[её]рку|полтинник|миллион|лям|тысяч[ауи]|сотен|тыщу|мильон|милион"
)

PATTERN = re.compile(
    rf"<[A-Z_]+(?:-#\d+)?>|\\u[\da-f]{{4}}|"
    rf"(?P<price>(?P<number>{NUMBER}|\b(?:{WORD})\b(?:[ \xa0]+(?:{WORD})\b){{0,4}})"
    rf"(?:[ \xa0]*(?P<scale>{MILLION}|{KILO})(?=\b|р\b|руб\b|₽))?"
    rf"(?:\.?[ \xa0]*(?P<currency>{MONEY}))?)",
    re.IGNORECASE,
)


@dataclass
class Candidate:
    message: int
    start: int
    end: int
    text: str
    number: str
    scale: str
    currency: str

    def value(self):
        if not self.number[0].isdigit():
            return 1e6 if self.number.lower() in ("миллион", "лям") else 0
        normalized = re.sub(r"\s|[.,:](?=\s?\d{3}(?:[.,:]|$))", "", self.number)
        value = float(normalized.replace(",", "."))
        if re.fullmatch(MILLION, self.scale, re.IGNORECASE):
            value *= 1e6
            part = re.search(r"\s(\d{3})(?!\d)", self.text[len(self.number) :])
            if part:
                value += int(part[1]) * 1000
        elif self.scale:
            value *= 1000
        return min(value, 1e10)


def find_candidates(chat):
    result = []
    for i, msg in enumerate(chat.messages):
        if msg["side"]:
            continue
        for match in PATTERN.finditer(msg["text"]):
            if match["price"] is not None:
                start, end = match.span()
                scale, currency = match["scale"] or "", match["currency"] or ""
                # В «500 к вам приеду» буква к — предлог.
                if match[0].endswith(" к") and re.match(
                    r"\s+(?:вам|нам|тебе|нему|вечеру|цене|завтра|сожалению|\d)",
                    msg["text"][end:],
                    re.IGNORECASE,
                ):
                    end, scale = match.end("number"), ""
                # Конечная точка является частью двойного сокращения «т.р.».
                if re.search(r"т\.\s?р$", match[0], re.IGNORECASE) and msg["text"][
                    end:
                ].startswith("."):
                    end += 1
                # «1 млн 200 тысяч» — одна сумма. Сохраняем обе части.
                if result and result[-1].message == i:
                    prev = result[-1]
                    if (
                        re.fullmatch(MILLION, prev.scale, re.IGNORECASE)
                        and not prev.currency
                        and re.fullmatch(r"\s{1,2}", msg["text"][prev.end : start])
                        and re.fullmatch(r"\d{3}(?:[. ]000)?", match["number"])
                    ):
                        prev.end = end
                        prev.text = msg["text"][prev.start : end]
                        prev.currency = currency
                        continue
                result.append(
                    Candidate(
                        i,
                        start,
                        end,
                        msg["text"][start:end],
                        match["number"],
                        scale,
                        currency,
                    )
                )
    return result


class Dataset:
    def __init__(self, chats):
        self.chats = chats
        self.spans = [find_candidates(c) for c in chats]
        self.owner = np.repeat(np.arange(len(chats)), [len(x) for x in self.spans])
        self.labels = np.array(
            [s.text == c.target for c, spans in zip(chats, self.spans) for s in spans],
            dtype=np.float32,
        )
        self.texts = np.array(
            [s.text for spans in self.spans for s in spans], dtype=object
        )

    def decode(self, probabilities, thresholds):
        best = np.full(len(self.chats), -1.0)
        np.maximum.at(best, self.owner, probabilities)
        pred = np.full(len(best), "NONE", dtype=object)
        cutoff = np.array([thresholds[c.vertical] for c in self.chats])
        keep = (probabilities == best[self.owner]) & (
            probabilities >= cutoff[self.owner]
        )
        pred[self.owner[keep]] = self.texts[keep]
        return pred
