import math
import re
from functools import cached_property

import numpy as np

from price.candidates import PATTERN, Candidate
from price.context_v2 import Features
from price.features import NOISE

BUDGET = re.compile(
    r"бюджет|расс?читыва|расч[её]т[еа]? на|располага|какую сумму|сколько готовы|сколько хотите|ваша цена|сколько дадите|предлагайте|хотели бы|на какую цен"
)
QUOTE = re.compile(
    r"вы (?:писали|сказали|говорили)|у вас|в объявлен|указан|правильно|верно|получается|выходит|это за|за что|входит|стоит|цена такая|итого"
)
PAST = re.compile(
    r"раньше|уже|было|делал[аи]? за|платил|отдал[аи]? за|в прошл|покупал|предлагали|брал[аи]? за|наш[её]л|нашл[аи]|другие|мне считали|обошл"
)
REJECT = re.compile(
    r"дорог|не подойд|не подход|не потян|не готов|не устраив|накладно|многовато|не вывез|слишком|не по карману|перебор|откаж|не вариант"
)
INTENT = re.compile(
    r"могу|готов[ыа]? |соглас|предлага|предлож|уложи|устроит|не более|не выше|максим|предел|потолок|на руках|хотел|планиру|возьм|куплю|давайте|договорим|сможете|забер|сделаете"
)
TECH = re.compile(
    r"размер|длина|ширина|высота|площад|пробег|модель|сколько (?:мест|гостей|человек|лет|дней)|на какое|во сколько|на когда|дат[ау]|какого года"
)
RATE = re.compile(
    r"^.{0,6}(?:/|за |в |на )(?:кг|км|час|день|сут|смен|метр|кв|чел|одн|шт|месяц)"
)
TOPICS = [
    re.compile(p)
    for p in (
        r"выкуп|прода[жтм]|сдать|скупк|оценит|состояни|неисправ|пробег",
        r"монтаж|ремонт|отделк|квадрат|плитк|покрас|материал|смет[ау]|объект",
        r"перев[ое]з|груз|маршрут|достав|поездк|такси|эвакуатор",
        r"запис|сеанс|процедур|занятие|дат[ау]|свободн|сутки|аренд",
        r"на услугу (?:от|до)|бюджет на услугу|на выполнение|комментарий:",
    )
]
CATEGORY = {
    "Goods": "товары",
    "Transport": "транспорт",
    "Realty": "жильё",
    "Services": "услуги",
}


def clean(text):
    return " ".join(NOISE.sub(" ", text).split())


def seller_amounts(text):
    for m in PATTERN.finditer(text):
        if m["price"] and m["number"][0].isdigit():
            number = Candidate(
                0, *m.span(), m[0], m["number"], m["scale"] or "", m["currency"] or ""
            )
            try:
                yield number.value()
            except ValueError:
                # Смешанные разделители технических характеристик в реплике продавца.
                continue


def relation(x, y):
    """Совпадение или соотношение сумм с учётом разговорного «за 5» вместо 5000."""
    if min(x, y) <= 0:
        return 0.0, False, False
    logdiff = math.log(x / y)
    direct = abs(logdiff) < 0.001
    if max(x, y) >= 1000 and min(x, y) < 1000:
        logdiff = min(
            (logdiff, logdiff + math.log(1000), logdiff - math.log(1000)), key=abs
        )
    return logdiff, direct, abs(logdiff) < 0.001


def views(chat, spans):
    if not spans:
        return
    msgs = chat.messages
    texts = [clean(m["text"]).lower() for m in msgs]
    sellers = [i for i, m in enumerate(msgs) if m["side"] and texts[i]]
    buyers = [i for i, m in enumerate(msgs) if not m["side"] and texts[i]]
    amounts = {i: list(seller_amounts(texts[i])) for i in sellers}
    overview = " ".join(texts)[:3000]
    topics = [bool(p.search(overview)) for p in TOPICS]
    values = [s.value() for s in spans]
    for j, s in enumerate(spans):
        i, value = s.message, values[j]
        prev = [t for t in sellers if t < i]
        nxt = [t for t in sellers if t > i]
        last = texts[prev[-1]] if prev else ""
        reply = texts[nxt[0]] if nxt else ""
        prior = next((texts[t] for t in reversed(buyers) if t < i), "")
        following = next((texts[t] for t in buyers if t > i), "")
        left = clean(msgs[i]["text"][: s.start]).lower()[-110:]
        right = clean(msgs[i]["text"][s.end :]).lower()[:110]
        phrase = left + " # " + right
        older = [(t, y) for t in prev for y in amounts[t] if y > 0]
        matched = [t for t, y in older if relation(value, y)[2]]
        first_buyer = next(
            (spans[k].message for k in range(j) if relation(value, values[k])[2]), i
        )
        seller_first = bool(matched and matched[0] < first_buyer)
        budget = [t for t in prev if BUDGET.search(texts[t])]
        difference, same, similar = (
            relation(value, older[-1][1]) if older else (0.0, False, False)
        )
        copied = bool(matched)
        quotation = bool(QUOTE.search(phrase))
        rejected = bool(REJECT.search(phrase))
        flags = [
            *topics,
            bool(older),
            same,
            similar,
            copied,
            seller_first,
            first_buyer < i,
            seller_first and rejected,
            seller_first and quotation,
            bool(matched and matched[-1] == prev[-1]),
            i - matched[-1] if matched else 99,
            len(older),
            difference,
            bool(older and difference < 0),
            bool(nxt and any(relation(value, y)[2] for y in amounts[nxt[0]])),
            i - budget[-1] if budget else 99,
            bool(budget and budget[-1] == prev[-1]),
            copied and rejected,
            copied and quotation,
            bool(older and REJECT.search(prior) and difference < 0),
            bool(budget and not copied),
            bool(RATE.match(right)),
            bool(re.search(r"\d\s*[,;]\s*\d\s*[,;]\s*\d", s.text)),
            bool(re.search(r"бюджет на услугу до\W*$", left)),
            bool(re.search(r"бюджет на услугу от\W*$", left)),
            bool(re.search(r"^\s*(?:тыс|мил|руб|к\b|т\b|р\b)", right)),
            *[
                bool(p.search(txt))
                for txt in (last, prior, left, right, following, reply)
                for p in (BUDGET, QUOTE, PAST, REJECT, INTENT, TECH)
            ],
        ]

        # Отдельный вход для каждой суммы. Длинные серии изображений не вытесняют вопрос.
        important = (
            matched[-1]
            if matched
            else budget[-1]
            if budget
            else older[-1][0]
            if older
            else None
        )
        quote = (
            texts[important][-105:]
            if important is not None and important != prev[-1]
            else ""
        )
        prefix = f"{CATEGORY[chat.vertical]}. ранее: {quote} {prior[-55:]} продавец: {last[-125:]} покупатель: {left}"
        suffix = (
            f"{s.text} {right} продавец: {reply[:105]} покупатель: {following[:60]}"
        )
        yield flags, prefix, suffix


class DialogFeatures(Features):
    @cached_property
    def context(self):
        return [
            row
            for c, spans in zip(self.data.chats, self.data.spans)
            for row in views(c, spans)
        ]

    @cached_property
    def x(self):
        flags = np.asarray([r[0] for r in self.context], dtype=np.float32)
        return np.column_stack((self.extended, flags))
