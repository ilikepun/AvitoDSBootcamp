import re
from functools import cached_property

import numpy as np

from price.features import NOISE, feature_matrix

CUES = [
    r"бюджет|укладыва|уложи|рассчитыв|рассчитан|располага|на руках|по карману|позволить",
    r"до\b|максим|предел|потолок|не выше|не более|не больше|не дороже|ограничен",
    r"предлага|предлож|готов|дам\b|возьм|забер|забра|куплю|давайте|рассмотр|устроит",
    r"отдади|отдадут|продади|сделае|возьм[её]те|примете|сможете|договоримся|уступите",
    r"по цен|оцени|на руки|хочу|отдам|выкуп|продать|готов заплатить|за работу|оплачу",
    r"сколько|что стоит|поч[её]м|какая цена|указа|в объяв|верно|правильно|получается|уточн",
    r"скидк|сброс|скин|доплат|обмен|аванс|предопл|залог|комисси|рассроч|взнос",
    r"доставк|пересылк|такси|курьер|транспортн|выезд|за км|проезд",
    r"продал|купил|взял|наш[её]л|нашл|другие|раньше|уже платил|брал|предлагали",
    r"запис|свободн|врем[яе]|дата|числ[оа]|сегодня|завтра|график|начало|когда|вечера",
    r"размер|площад|ширин|высот|длин|диаметр|этаж|объ[её]м|пробег|год[ау]? выпуска",
    r"аренд|в месяц|в сутки|за час|за день|всего|за вс[её]|на двоих|за смену",
]
CUES = [re.compile(r"\b(?:" + pat + ")") for pat in CUES]
UNITS = [
    r"кг|тонн\w*|шт\w*|чел\w*|гост\w*|мест\w*|штук\w*|раз[а]?|шаг\w*|комнат\w*",
    r"см|мм|м2|м²|кв\w*|метр\w*|км|куб\w*|сот\w*|литр\w*|гб|gb|вт|квт|лс",
    r"мин\w*|час\w*|ч|дней|дн[яе]\w*|сут\w*|год\w*|г|лет|мес\w*|числа|недел\w*",
    r"янв\w*|фев\w*|март\w*|апр\w*|ма[йя]|ию[нл]\w*|авг\w*|сен\w*|окт\w*|ноя\w*|дек\w*",
]
UNITS = [re.compile(r"^(?:" + u + r")\b") for u in UNITS]
SELLER = [
    r"бюджет|на какую сумму|рассчитыва|сколько готовы|цену предлож|ваша цена|сколько хотите",
    r"какой|какая|размер|вес|пробег|какого года|сколько (?:чел|гостей|метр)|на какое|когда",
    r"дорог|маловато|мало\b|дешев|уступ|торг|ниже|откаж|миним|максим|край|цена оконч",
    r"нет\b|не готов|не интерес|не могу|не получится|не смогу|не вариант|увы|не отдам",
    r"хорошо|соглас|устроит|давайте|забирай|приезжа|по рукам|договорились",
    r"стоит|стоимость|расч[её]т|прайс|цен[ау]|от \d|₽|руб|тыс",
]
SELLER = [re.compile(p) for p in SELLER]
NUM = re.compile(r"\d+(?:[.,]\d+)?")
RANGE = re.compile(r"\d\s*(?:[–—-]|до|или)\s*$")


def chat_context(chat, spans):
    if not spans:
        return
    texts = [m["text"].lower() for m in chat.messages]
    seller = [i for i, m in enumerate(chat.messages) if m["side"]]
    values = np.array([s.value() for s in spans])
    for j, s in enumerate(spans):
        i = s.message
        left = NOISE.sub(" ", texts[i][: s.start]).rstrip()[-100:]
        right = NOISE.sub(" ", texts[i][s.end :]).lstrip()[:100]
        before = [t for t in seller if t < i]
        after = [t for t in seller if t > i]
        prev = " ".join(texts[t] for t in before[-2:])[-200:]
        reply = " ".join(texts[t] for t in after[:2])[:200]
        dist = []
        for pattern in CUES:
            start = max((m.end() for m in pattern.finditer(left)), default=-200)
            hit = pattern.search(right)
            dist.extend([min(101, len(left) - start), hit.start() if hit else 101])

        number = re.sub(r"\s+", "", s.number).replace(",", ".")
        repeats = []
        for section in (prev, reply):
            numbers = NUM.findall(NOISE.sub(" ", section))
            repeats.extend(
                [len(numbers), number in [n.replace(",", ".") for n in numbers]]
            )
        value = values[j]
        comparable = values[(values > 0) & (values != value)]
        ratio = np.log((comparable + 1) / (value + 1))
        prev_price = values[j - 1] if j else 0
        next_price = values[j + 1] if j + 1 < len(spans) else 0
        yield [
            *dist,
            *repeats,
            *[bool(p.search(section)) for section in (prev, reply) for p in SELLER],
            *[bool(p.match(right)) for p in UNITS],
            bool(RANGE.search(left)),
            bool(re.match(r"^(?:[–—-]|до|или)\s*\d", right)),
            bool(re.search(r"\d\s*[xх×*/:]\s*$", left)),
            bool(re.match(r"^[xх×*/:]\s*\d", right)),
            bool(re.search(r"\b(?:к|в|на)\s*$", left) and 0 < value <= 24),
            bool(re.fullmatch(r"\d{1,2}[.,]\d{1,2}", number) and value < 32),
            bool(re.search(r"\b(?:iphone|айфон|модель|номер|марка|серия)\s*$", left)),
            right.startswith("%"),
            bool(re.match(r"^(?:за|в|на)\s+\d", right)),
            bool(re.search(r"бюджет на услугу (до|от)\s*:$", left)),
            s.text.endswith(("м", " м", "мл")),
            s.scale.lower() == "т" and "тонн" in right,
            i - before[-1] if before else 1000,
            after[0] - i if after else 1000,
            value == values[-1],
            int((values == value).sum()),
            int((values > value).sum()),
            np.min(np.abs(ratio)) if len(ratio) else 20,
            int((np.abs(ratio) < 0.35).sum()),
            *[np.log((v + 1) / (value + 1)) for v in (prev_price, next_price)],
            j > 0 and spans[j - 1].message == i,
            j + 1 < len(spans) and spans[j + 1].message == i,
            bool(before and "?" in prev[-60:]),
            bool(after and "?" in reply[:60]),
        ]


class Features:
    def __init__(self, dataset):
        self.data = dataset
        self.services = np.array([c.vertical == "Services" for c in dataset.chats])
        self.counts = np.bincount(dataset.owner, minlength=len(dataset.chats))

    @cached_property
    def base(self):
        return feature_matrix(self.data)

    @cached_property
    def extended(self):
        extra = np.asarray(
            [
                row
                for c, ss in zip(self.data.chats, self.data.spans)
                for row in chat_context(c, ss)
            ],
            dtype=np.float32,
        )
        return np.column_stack((self.base, extra))
