import re
from dataclasses import dataclass

import numpy as np
from scipy.special import logit

from price.common import NONE
from price.intent import clean
from price.offer_rank import expand
from price.review_v8 import CODES, annotate
from price.services_rank import exact_text
from price.services_v7 import ACTIVE, distributed, logistic

UNIT = re.compile(
    r"/\s*(?:мес(?:яц)?|сут(?:ки)?|м2|м²|кв\.\s*м|чел|час|кг|км)\b", re.IGNORECASE
)
COSTS = re.compile(
    r"(?:\+\s*(?:к/?у|коммуналка|сч[её]тчики)|\.?\s*с\s+ку)\b", re.IGNORECASE
)
MULTI_DOT = re.compile(r"(?:млн|мил|т)\.\s*(?:р|руб)$", re.IGNORECASE)
SCALE = re.compile(r"(?:\.\s*(?:тыс|тр)|\s*тыр|\s+л)\b", re.IGNORECASE)
DURATION = re.compile(
    r"\s+(?:в сутки|за (?:1\s+)?кв\.\s*м|за человека)\b", re.IGNORECASE
)
PARTS = re.compile(
    r"рассроч|взнос|платить по|в месяц буду платить|одобри|каждый месяц|в мес(?:яц)?\b",
    re.IGNORECASE,
)
BID = re.compile(
    r"предложили|озвучили|наш[её]л|приемлем|соглас|устроит|бюджет|рассчитыв|договорил|готов|цену|прос[яи]т|дорог",
    re.IGNORECASE,
)
COMPETE = re.compile(
    r"мне|нам|рассматривал|предложили|озвучили|предложение|просят|обозначил|готова|за всё|за все|соглас|договор|уже|дорог",
    re.IGNORECASE,
)
ASK = re.compile(
    r"в какую|сколько|какой бюджет|цена|сумм|предлаг|рассчитыва|расчитыва|за что|секрет",
    re.IGNORECASE,
)
REFUSE = re.compile(
    r"не готов|не соглас|не интерес|не буду|не устро|ищ[уе]м? дешевле|всё равно дорого|все равно дорого|невыгод|даже не|дороговато",
    re.IGNORECASE,
)
REPLY = re.compile(
    r"\b(?:да|хорошо|верно|ок|согласен|договорились|устраивает|так точно)\b",
    re.IGNORECASE,
)


def exact(chat, sp):
    return exact_text(chat, sp) if chat.vertical == "Services" else expand(chat, sp)


def extend(chat, sp):
    raw = chat.messages[sp.message]["text"]
    base = exact(chat, sp)
    if base != sp.text:
        return base
    after = raw[sp.end :]
    if after.startswith(".") and (
        MULTI_DOT.search(base)
        or (
            chat.vertical == "Services"
            and sp.currency.lower() == "руб"
            and not sp.scale
        )
    ):
        return base + "."
    if not sp.scale and not sp.currency:
        unit = SCALE.match(after)
        if unit:
            return base + unit[0]
    unit = UNIT.match(after)
    if unit and not (sp.scale and sp.currency):
        return base + unit[0]
    if chat.vertical == "Realty":
        cost = COSTS.match(after)
        if cost and not sp.currency:
            return base + cost[0]
        if (
            sp.currency
            and (rate := re.match(r"\s+за квадрат\b", after, re.IGNORECASE))
            and sp.currency.lower().startswith("руб")
        ):
            return base + rate[0]
    elif not sp.scale and not sp.currency:
        prefix = re.search(r"\bмил\s+$", raw[: sp.start], re.IGNORECASE)
        if prefix:
            return prefix[0] + base
        rate = DURATION.match(after)
        if rate:
            return base + rate[0]
    return base


def shapes(s, values, mask):
    pred = values.copy()
    for i in np.flatnonzero(mask & (pred != NONE)):
        chat = s.d.chats[i]
        for sp in s.d.spans[i]:
            if pred[i] == sp.text:
                pred[i] = extend(chat, sp)
                break
    return pred


def sale_policy(s, old):
    """Две цены подряд без ответа контрагента и отдельный раунд торга."""
    pred = old.copy()
    for i in np.flatnonzero(s.sale):
        events = s.e[s.edge[i] : s.edge[i + 1]]
        chat = s.d.chats[i]
        rows = [
            (sp, c) for sp, c in zip(s.d.spans[i], events, strict=True) if c in ACTIVE
        ]
        if len(rows) < 2:
            continue
        first, role = rows[0]
        last, other = rows[-1]
        if not any(
            m["side"] and clean(m["text"])
            for m in chat.messages[first.message : last.message]
        ) and (
            role in "KFT"
            and other in "TF"
            and 0 < last.value() < first.value() <= last.value() * 2
            and (old[i] == exact(chat, last) or old[i] == NONE)
        ):
            pred[i] = exact(chat, first)
    return pred


@dataclass
class Panel:
    s: object
    cat: str
    mask: np.ndarray
    idx: np.ndarray
    owner: np.ndarray
    text: np.ndarray
    code: np.ndarray
    prior: np.ndarray
    features: np.ndarray
    extra: np.ndarray
    target: np.ndarray
    rules: dict

    @classmethod
    def make(cls, s, cat, cache):
        service = cat == "Services"
        mask = np.ones(len(s.y), bool) if service else s.done
        z = annotate(s, cat, cache)
        idx = np.flatnonzero(z != "-")
        owner = s.d.owner[idx]
        code = z[idx]
        raw = s.q[idx]
        text = []
        extra = []
        y = []
        base = s.v7
        rules = {
            k: base.copy()
            for k in (("market", "specific") if service else ("guard", "request"))
        }
        for i in np.unique(owner):
            chat = s.d.chats[i]
            rows = np.flatnonzero(owner == i)
            tags = code[rows]
            client = np.isin(tags, list("BTIY"))
            prices = []
            strong = []
            finance = []
            for j in rows:
                sp = s.d.spans[i][idx[j] - s.edge[i]]
                msg = chat.messages[sp.message]["text"]
                before = msg[: sp.start][-90:]
                after = msg[sp.end :][:85]
                prices.append(exact(chat, sp))
                y.append(prices[-1] == chat.target)
                others = [
                    m["text"]
                    for m in chat.messages[: sp.message]
                    if m["side"] and clean(m["text"])
                ]
                reply = [
                    m["text"]
                    for m in chat.messages[sp.message + 1 :]
                    if m["side"] and clean(m["text"])
                ]
                prev = " ".join(others[-2:])
                nxt = " ".join(reply[:2])
                local = before + " # " + after
                competing = bool(COMPETE.search(local) or ASK.search(prev))
                denied = bool(REFUSE.search(local))
                strong.append(competing and not denied)
                finance.append(bool(PARTS.search(msg)))
                extra.append(
                    [
                        code[j] in "CD" and competing,
                        code[j] in "CD" and denied,
                        code[j] in "CD" and bool(ASK.search(prev)),
                        code[j] in "HT" and not others,
                        code[j] in "F" and finance[-1],
                        code[j] in "F"
                        and bool(re.search("залог|уступ|торг", local, re.IGNORECASE)),
                        not others,
                        not reply,
                        "?" in after,
                        bool(BID.search(local)),
                        bool(ASK.search(prev)),
                        denied,
                        bool(REPLY.search(nxt)),
                        bool(re.search(r"\d", prev)),
                        bool(re.search(r"\d", nxt)),
                        len(msg.strip()) <= len(sp.text) + 3,
                        bool(sp.currency or sp.scale),
                        raw[j] == max(raw[rows]),
                        client.sum() > 1,
                        client.sum() == 0,
                        raw[j],
                        s.p3[idx[j]] if service else s.p2[idx[j]],
                    ]
                )
            text.extend(prices)
            probs = raw[rows]
            prices = np.array(prices, object)
            existing = base[i]
            best = int(np.argmax(probs))
            cur = tags[best]
            if service:
                if existing != NONE:
                    if cur in "MSN" and not client.any():
                        rules["market"][i] = NONE
                    continue
                if client.any():
                    continue
                picks = [j for j, k in enumerate(tags) if k in "CD"]
                if picks:
                    winner = max(picks, key=lambda j: (tags[j] == "D", probs[j]))
                    if strong[winner] or tags[winner] == "D":
                        rules["specific"][i] = prices[winner]
            else:
                if existing != NONE:
                    if (
                        cur in "XSNU"
                        or (cur == "F" and finance[best])
                        or (cur == "Q" and "F" in tags)
                    ):
                        rules["guard"][i] = NONE
                    continue
                if "H" in tags:
                    rules["request"][i] = prices[
                        np.argmax(np.where(tags == "H", probs, -1))
                    ]
        features = np.column_stack(
            [
                *(code == k for k in CODES),
                np.isin(code, list("BTIY")),
                np.isin(code, list("CDH")),
                np.isin(code, list("XFMSN")),
            ]
        )
        return cls(
            s,
            cat,
            mask,
            idx,
            owner,
            np.asarray(text, object),
            code,
            logit(np.clip(raw, 0.008, 0.992)),
            features.astype(float),
            np.asarray(extra, float),
            np.array(y, float),
            rules,
        )

    def decode(self, q, cut):
        pred = self.s.v7.copy()
        for i in np.unique(self.owner):
            use = np.flatnonzero(self.owner == i)
            j = use[np.argmax(q[use])]
            pred[i] = self.text[j] if q[j] >= cut else NONE
        return pred


def combine(base, *arr):
    result = base.copy()
    for pred in arr:
        new = pred != base
        result[new] = pred[new]
    return result


def estimate(h, v, fit, wide=False, choice=False, strength=0.5, reg=3):
    train = fit[h.owner]
    x = h.features if not wide else np.column_stack([h.features, h.extra])
    z = v.features if not wide else np.column_stack([v.features, v.extra])
    q = logistic(
        x[train],
        h.target[train],
        h.owner[train],
        strength * h.prior[train],
        z,
        v.owner,
        strength * v.prior,
        choice,
        reg,
    )
    return distributed(q, v.owner, v.text) if choice else q


def high(s, ix):
    vals = []
    for j in ix:
        i = s.d.owner[j]
        sp = s.d.spans[i][j - s.edge[i]]
        vals.append(sp.value())
    return ix[np.argmax(vals)]


def orders(p, q, mode):
    s = p.s
    pred = p.rules["market"].copy()
    votes = q.mean(axis=0)
    for i in np.unique(p.owner):
        ix = p.owner == i
        if s.v7[i] != NONE:
            continue
        rows = p.idx[ix]
        tags = p.code[ix]
        scores = votes[ix]
        maxes = s.q[rows]
        prior = s.p3[rows]
        cid = [k for k, t in enumerate(tags) if t in "CD"]
        if (
            cid
            and p.rules["specific"][i] != NONE
            and max(scores[cid]) >= 0.36
            and max(maxes[cid]) >= 0.12
        ):
            if len(set(p.text[ix][cid])) > 1:
                if all(tags[k] == "C" for k in cid) and not any(
                    k in "MX" for k in tags
                ):
                    pred[i] = p.text[p.idx == high(s, rows[cid])][0]
            elif mode == "open" or max(scores[cid]) >= 0.40 or max(maxes[cid]) >= 0.25:
                pred[i] = p.text[ix][cid[0]]
        if "H" in tags and len(set(p.text[ix][tags == "H"])) == 1:
            best = np.argmax(np.where(tags == "H", prior, -1))
            if mode == "open" or max(prior[tags == "H"]) >= 0.25 or maxes[best] >= 0.20:
                pred[i] = p.text[ix][best]
        if (
            mode == "open"
            and "T" in tags
            and max(scores) >= 0.36
            and sum(tags == "T") == 1
        ):
            z = np.flatnonzero(tags == "T")[0]
            if s.e[rows[z]] == "D" and maxes[z] > 0.30 and s.tags[rows[z]] in "IF":
                pred[i] = p.text[ix][z]
    return pred


def solicited(s):
    pred = s.v7.copy()
    for i in np.flatnonzero((s.k != "-") & (s.k != "J") & (s.v7 == NONE)):
        sl = slice(*s.edge[i : i + 2])
        ix = [j for j, z in enumerate(s.e[sl]) if z in ACTIVE]
        if len(ix) == 1 and s.e[sl][ix[0]] == "K" and s.q[sl][ix[0]] >= 0.2:
            pred[i] = exact(s.d.chats[i], s.d.spans[i][ix[0]])
    return pred


def realty(p, mode):
    s = p.s
    new = p.rules["guard"].copy()
    for i in np.unique(p.owner):
        if s.v7[i] != NONE:
            continue
        ix = p.owner == i
        rows = p.idx[ix]
        tags = p.code[ix]
        direct = np.flatnonzero(np.isin(tags, list("BT")))
        if not len(direct):
            if (
                "H" in tags
                and not ("U" in tags or "F" in tags)
                and s.p1[rows[tags == "H"]].max() >= 0.1
            ):
                new[i] = p.rules["request"][i]
            continue
        work = [
            z for z in direct if s.tags[rows[z]] not in "CL" and s.q[rows[z]] >= 0.08
        ]
        if not work:
            continue
        z = max(work, key=lambda z: s.q[rows[z]])
        r = rows[z]
        sp = s.d.spans[i][r - s.edge[i]]
        if ("F" in tags or "U" in tags) and s.q[r] < 0.3:
            continue
        if (
            s.q[r] < 0.3
            and sp.number[0].isdigit()
            and not re.search(
                r"/(?:мес|кв|день)",
                s.d.chats[i].messages[sp.message]["text"],
                re.IGNORECASE,
            )
            and (mode == "core" or s.q[r] < 0.14 or (sp.currency and s.p1[r] < 0.15))
        ):
            continue
        if len(work) > 1:
            same = [
                t
                for t in work
                if s.q[rows[t]] >= 0.3
                and s.d.texts[r].isdigit()
                and re.fullmatch(
                    re.escape(s.d.texts[r]) + r"\s*[^\d\s]+", s.d.texts[rows[t]]
                )
            ]
            if same:
                z = max(same, key=lambda t: len(p.text[ix][t]))
        new[i] = p.text[ix][z]
    return shapes(s, new, s.done)


def models(h, p, fit):
    """Два набора признаков и два способа учесть конкуренцию цен."""
    return np.stack(
        [
            estimate(h, p, fit, wide, choice, 0.5)
            for choice in (False, True)
            for wide in (False, True)
        ]
    )


def crossfit(h):
    fold = h.s.fold
    result = np.zeros((4, len(h.idx)))
    for k in np.unique(fold):
        test = fold[h.owner] == k
        result[:, test] = models(h, h, fold != k)[:, test]
    return result


def services_variants(p, q):
    s = p.s
    base = s.v7
    sale = sale_policy(s, base)
    answer = solicited(s)
    strict = orders(p, q, "core")
    broad = orders(p, q, "open")
    return {
        "v7": base,
        "logistic": p.decode(q[0], 0.36),
        "logistic_context": p.decode(q[1], 0.36),
        "choice": p.decode(q[2], 0.36),
        "choice_context": p.decode(q[3], 0.36),
        "average": p.decode(q.mean(axis=0), 0.36),
        "shapes": shapes(s, base, p.mask),
        "same_turn": sale,
        "solicited": answer,
        "market": p.rules["market"],
        "orders": strict,
        "broad": combine(base, broad, sale, answer),
        "v8": combine(base, strict, sale, answer),
    }


def realty_variants(p):
    s = p.s
    return {
        "v7": s.v7,
        "guards": p.rules["guard"],
        "shapes": shapes(s, s.v7, p.mask),
        "strict": realty(p, "core"),
        "v8": realty(p, "open"),
    }
