import re
from dataclasses import dataclass

import numpy as np
from catboost import CatBoostClassifier
from scipy.optimize import minimize
from scipy.special import expit, logit

from price.intent import CLASSES, LIMIT, clean
from price.service_context import (
    BUDGET,
    INTENT,
    PAST,
    QUOTE,
    REJECT,
    TECH,
    relation,
    seller_amounts,
)

ASK = re.compile(
    r"сколько (?:вы )?(?:хот|прос|жел|готов)|(?:ваш[аиу]?|какая|какую|крайн[яю]+|минимальн\w*) (?:сумм|цен)|за сколько|поч[её]м|сколько за|^цен[ау]\b"
)
BUYBACK = re.compile(
    r"выкуп|скуп|сдать|продам|продать|прода[её]те|продаю|забер[её]те|на разбор|купите|пробег|отда[мт]|собственник|забирай"
)
PROPOSE = re.compile(
    r"бюджет|выделил|рас+чит|рас+читы|располага|уложи|в предел|не больше|максимум|потолок|договори|по рукам|устрои|давай|соглас|предлагаю|могу заплатить|денег|у меня есть"
)
RESPONSE = re.compile(
    r"нет\b|мало\b|много\b|откаж|вряд|не интерес|не смо|не готов|не возьм|не получится|не делаем|отказ|невыгод|дорог|минимум|дешевле|к сожалению|невозмож"
)
MARKET = re.compile(
    r"предложили|предлагают|мне за|наш[её]л|нашла|нашли|другие|другой|берут|брали|делали|договорил[аи]сь|платил"
)
PAID = re.compile(
    r"покупал|покупк|купил|взял|брал|продал|оценка|рынк|магазин|потратил|обошл"
)
RANGE = re.compile(r"\b(?:от|до|за|в|около|примерно)\s*$|[-–—]\s*$")
SEPARATE = re.compile(r"\b(?:тысяч|тыщ|тыс|мил|млн)\s+$", re.IGNORECASE)
GROUPED = re.compile(r"(?<!\d)\d{1,3}(?:['’]\d{3})+(?!\d)")
RATE = re.compile(r"/(?:час|кг|км|шт|месяц|мес|м2|мин)\b", re.IGNORECASE)


def exact_text(chat, span):
    """Добавляем пропущенные части суммы непосредственно из исходной строки."""
    raw = chat.messages[span.message]["text"]
    a, b = span.start, span.end
    if span.number[0].isdigit():
        prefix = SEPARATE.search(raw[:a])
        if prefix and not span.scale:
            a = prefix.start()
        for m in GROUPED.finditer(raw):
            if m.start() <= a < m.end():
                a, b = m.start(), max(b, m.end())
                break
        suffix = RATE.match(raw, b)
        if suffix and (span.currency or span.scale):
            b = suffix.end()
    return raw[a:b]


def normalized(s, pred):
    out = pred.copy()
    for i, (chat, ss) in enumerate(zip(s.data.chats, s.data.spans, strict=True)):
        for span in ss:
            if span.text == pred[i]:
                out[i] = exact_text(chat, span)
                break
    return out


def lexical(s):
    result = []
    p = s.p3
    offset = 0
    for chat, ss in zip(s.data.chats, s.data.spans, strict=True):
        if not ss:
            continue
        msgs = chat.messages
        text = [clean(m["text"]).lower() for m in msgs]
        provider = [j for j, m in enumerate(msgs) if m["side"] and text[j]]
        amounts = {j: list(seller_amounts(text[j])) for j in provider}
        topic = bool(BUYBACK.search(" ".join(text)))
        vals = [x.value() for x in ss]
        for j, x in enumerate(ss):
            k = x.message
            prev = [m for m in provider if m < k]
            nxt = [m for m in provider if m > k]
            question = text[prev[-1]] if prev else ""
            reply = text[nxt[0]] if nxt else ""
            left = clean(msgs[k]["text"][: x.start]).lower()[-55:]
            right = clean(msgs[k]["text"][x.end :]).lower()[:48]
            phrase = left + " # " + right
            same = any(relation(vals[j], v)[2] for m in prev for v in amounts[m])
            price = any(amounts[m] for m in prev)
            other = [
                r for r, z in enumerate(ss) if z.text != x.text and p[offset + r] > 0.1
            ]
            before = [r for r in other if r < j]
            after = [r for r in other if r > j]
            cut = any(relation(vals[j], vals[r])[0] < 0 for r in before)
            bargain = any(relation(vals[j], vals[r])[0] > 0 for r in after)
            signs = [
                topic,
                price,
                same,
                not prev,
                not nxt,
                cut,
                bargain,
                topic and cut,
                topic and bargain,
                bool(before),
                bool(after),
                bool(x.scale or x.currency),
                not left,
                not right,
                "?" in right,
                len(phrase) < 10,
                len(phrase) > 65,
                bool(RANGE.search(left)),
                bool(re.search(r"\bза\s*$", left)),
                bool(re.search(r"\bдо\s*$", left)),
                bool(re.search(r"^[-–—]\s*\d+", right)),
                bool(re.search(r"\d\s*[-–—]$", left)),
                bool(re.search(r"бюджет на услугу до\W*$", left)),
                bool(re.search(r"бюджет на услугу от\W*$", left)),
                bool(re.search(r"бюджет|рас+чит|рас+читы", left)),
                bool(
                    re.search(
                        r"сделаете|сможете|можете|поедете|возьметесь|возьмётесь|договоримся",
                        phrase,
                    )
                ),
                *[
                    bool(q.search(question))
                    for q in (BUDGET, ASK, TECH, BUYBACK, REJECT)
                ],
                *[
                    bool(q.search(phrase))
                    for q in (
                        PROPOSE,
                        MARKET,
                        PAID,
                        REJECT,
                        PAST,
                        QUOTE,
                        TECH,
                        INTENT,
                        BUYBACK,
                    )
                ],
                *[
                    bool(q.search(reply))
                    for q in (RESPONSE, REJECT, ASK, BUYBACK, PROPOSE)
                ],
            ]
            result.append(signs)
        offset += len(ss)
    return np.array(result, dtype=float)


@dataclass
class Inputs:
    sample: object
    tags: np.ndarray
    raw: np.ndarray
    context: np.ndarray
    sem: np.ndarray
    prior: np.ndarray
    target: np.ndarray

    @classmethod
    def make(cls, s, tags):
        d = s.data
        p = s.p3
        # Один экземпляр того же точного текста не должен конкурировать с другим.
        rival = np.zeros_like(p)
        repeated = np.zeros_like(p)
        sale = np.zeros_like(p)
        final = np.zeros_like(p)
        target = []
        offset = 0
        for c, ss in zip(d.chats, d.spans, strict=True):
            group = tags[offset : offset + len(ss)]
            for j, x in enumerate(ss):
                i = offset + j
                rival[i] = max(
                    (p[offset + k] for k, sp in enumerate(ss) if sp.text != x.text),
                    default=0.0,
                )
                repeated[i] = sum(sp.text == x.text for sp in ss) > 1
                sale[i] = "S" in group
                final[i] = not any(t in "BSILF" for t in group[j + 1 :])
                target.append(c.target in (x.text, exact_text(c, x)))
            offset += len(ss)
        prior = logit(np.clip(p, 0.007, 0.993))
        raw = np.column_stack(
            [s.values, s.p1, p, repeated, rival, p - rival, s.values.std(axis=1)]
        )
        pos = np.isin(tags, list("BSIF"))
        neg = np.isin(tags, list("NRC"))
        sem = np.column_stack(
            [
                *(tags == k for k in CLASSES),
                pos,
                neg,
                sale * (tags == "L"),
                sale * final * pos,
                (tags == "S") * (1 - final),
                (tags == "L") * (1 - sale),
                pos * final,
            ]
        )
        return cls(
            s, tags, raw, lexical(s), sem, prior, np.asarray(target, dtype=float)
        )

    def matrix(self, kind):
        if kind == "score":
            return self.raw
        if kind == "auto":
            return np.column_stack([self.raw, self.context])
        if kind == "intent":
            return np.column_stack([self.raw, self.sem])
        if kind == "all":
            return np.column_stack([self.raw, self.context, self.sem])
        if kind == "balance":
            return np.column_stack([self.sem, self.competition])
        if kind == "negotiation":
            return np.column_stack([self.raw, self.sem, self.competition, self.context])
        raise ValueError(kind)

    @property
    def competition(self):
        if not hasattr(self, "_extra"):
            self._extra = interaction(self.sample, self.tags)
        return self._extra


def predict(train, other, fit, kind, method="ridge"):
    """Решение на уровне фрагментов. fit содержит только чаты обучающей части."""
    s = train.sample
    keep = fit[s.data.owner] & (s.ceiling >= LIMIT)
    x = train.matrix(kind)[keep]
    y = train.target[keep]
    test = other.matrix(kind)
    if method == "tree":
        models = []
        for seed in (42, 87, 137):
            model = CatBoostClassifier(
                iterations=155,
                depth=4,
                learning_rate=0.045,
                l2_leaf_reg=6,
                random_seed=seed,
                thread_count=4,
                verbose=False,
                allow_writing_files=False,
            )
            model.fit(x, y)
            models.append(model.predict_proba(test, thread_count=4)[:, 1])
        q = np.mean(models, axis=0)
    else:
        # L2 ограничивает поправку к исходному логарифму шансов.
        x = np.column_stack([np.ones(len(x)), x])
        anchor = train.prior[keep]
        penalties = np.full(x.shape[1], 3.0 if method == "ridge" else 0.75)
        penalties[0] = 0.05

        def objective(coef):
            z = anchor + x @ coef
            dev = (np.logaddexp(0, z) - y * z).sum() + 0.5 * (penalties * coef**2).sum()
            return dev, x.T @ (expit(z) - y) + penalties * coef

        sol = minimize(
            objective,
            np.zeros(x.shape[1]),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 600},
        )
        if not sol.success:
            raise RuntimeError(sol.message)
        q = expit(other.prior + sol.x[0] + test @ sol.x[1:])
    return np.where(other.sample.ceiling >= LIMIT, q, 0)


def oof(train, mask, kind, method):
    s = train.sample
    q = np.zeros_like(s.p3)
    for k in np.unique(s.fold[mask]):
        fit = mask & (s.fold != k)
        keep = s.fold[s.data.owner] == k
        q[keep] = predict(train, train, fit, kind, method)[keep]
    return q


def interaction(s, tags):
    out = []
    offset = 0
    score = s.p3
    for chat, ss in zip(s.data.chats, s.data.spans, strict=True):
        labels = tags[offset : offset + len(ss)]
        for j, x in enumerate(ss):
            c = labels[j]
            i = offset + j
            active = [
                k
                for k, t in enumerate(labels)
                if t in "BSIF" or (t == "L" and "S" in labels)
            ]
            same = [k for k, z in enumerate(ss) if x.text == z.text]
            others = [k for k in active if k not in same]
            strong = max((score[offset + k] for k in others), default=0.0)
            earlier = any(k < j for k in others)
            later = any(k > j for k in others)
            reverse = "S" in labels and c in "SL"
            direct = c in "BIFS" or reverse
            phrase = chat.messages[x.message]["text"].lower()
            single = len(clean(phrase)) <= len(x.text) + 3
            # Не путать десятичное число с перечнем трёх и более расценок.
            series = bool(re.fullmatch(r"\d+(?:,\d+){2,}", x.number))
            out.append(
                [
                    direct,
                    direct and not others,
                    not direct and bool(active),
                    direct and earlier,
                    direct and later,
                    reverse and not later,
                    reverse and later,
                    reverse and c == "L",
                    "B" in labels and c == "L",
                    direct and single,
                    bool(active) and c in "QA",
                    strong,
                    c == "A" and bool(MARKET.search(phrase)),
                    c == "A" and bool(PAID.search(phrase)),
                    c == "Q" and bool(QUOTE.search(phrase)),
                    c == "S" and bool(BUYBACK.search(phrase)),
                    c == "B" and bool(PROPOSE.search(phrase)),
                    c in "BSIF" and len(same) > 1,
                    series,
                    np.clip(logit(np.clip(score[i], 0.01, 0.99)), -3, 3),
                ]
            )
        offset += len(ss)
    return np.array(out, dtype=float)


def decision(s, p, cutoff):
    return normalized(s, s.decode(p, cutoff))
