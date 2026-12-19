import re
from dataclasses import dataclass

import numpy as np
from catboost import CatBoostClassifier
from scipy.optimize import minimize
from scipy.special import expit

from price.common import NONE
from price.dialog_v7 import EVENTS, KINDS, annotate
from price.intent import clean
from price.service_context import relation
from price.services_phase import DEAL, LIST, PRICE, REQUEST, WANTED
from price.services_rank import RESPONSE, exact_text

SALE = "VES"
ACTIVE = "OKTFBD"
REFUSAL = re.compile(r"дорог|откаж|нет\b|не под|не смо|маловато|вряд|спасибо|уже наш")
QUESTION = re.compile(
    r"сколько|какой|какую|на\s+что|рассчитыв|поч[её]м|ваш[аиу]|предлагай|готовы|сумм|бюджет"
)
FIRM = re.compile(
    r"окончат|не ниже|миним|максим|край|предел|не больше|не меньш|меньше|дороже|ниже|потолок"
)
ALREADY = re.compile(
    r"наш[её]л|нашл[аи]|договорил|заказал|выбрал|едет|взял|остановлюсь|приедет|уже за"
)
TERMS = re.compile(
    r"если|готов|давайте|уступ|забирай|могу отдать|соглас|отдам|по рукам"
)
PER_UNIT = re.compile(r"\bпо\b|штук|кажд|за од|за 1\b|за всё|за все|за оба|комплект")
PRICE_LIST = re.compile(r"[-:—]\s*\d{3,}.*[-:—]\s*\d{3,}", re.DOTALL)


@dataclass
class Panel:
    data: object
    kind: np.ndarray
    labels: np.ndarray
    rows: np.ndarray
    price: np.ndarray
    features: np.ndarray
    history: np.ndarray
    y: np.ndarray

    @property
    def owner(self):
        return self.data.sample.data.owner[self.rows]

    def chats(self, group):
        sale = np.isin(self.kind, list(SALE))
        if group == "buyback":
            return sale
        if group == "orders":
            return (self.kind != "-") & ~sale
        raise ValueError(group)

    @classmethod
    def create(cls, h, lookup):
        s = h.sample
        kind, events = annotate(s, h.tags, lookup)
        rows = np.flatnonzero(events != "-")
        x, z = [], []
        target = []
        price = []
        offset = 0
        base = s.p3
        for i, (chat, ss) in enumerate(zip(s.data.chats, s.data.spans, strict=True)):
            first = offset
            offset += len(ss)
            if kind[i] == "-":
                continue
            codes = events[first:offset]
            ids = [j for j, t in enumerate(codes) if t != "-"]
            own = [j for j in ids if codes[j] in ACTIVE]
            text = [clean(m["text"]).lower() for m in chat.messages]
            partner = [i for i, m in enumerate(chat.messages) if m["side"] and text[i]]
            for j in ids:
                sp = ss[j]
                at = sp.message
                value = sp.value()
                code = codes[j]
                p = first + j
                prev = [t for t in partner if t < at]
                later = [t for t in partner if t > at]
                turn = text[at]
                ask = " ".join(text[t] for t in prev[-3:])
                reply = " ".join(text[t] for t in later[:2])
                phrase = chat.messages[at]["text"]
                left = clean(phrase[: sp.start]).lower()[-60:]
                right = clean(phrase[sp.end :]).lower()[:45]
                part = left + " # " + right
                different = [k for k in ids if ss[k].text != sp.text]
                others = [k for k in own if k in different]
                earlier = [k for k in others if k < j]
                newer = [k for k in others if k > j]
                counter = any(ss[k].message < t < at for t in partner for k in earlier)
                replaced = any(at < t < ss[k].message for t in partner for k in newer)
                self_price = code in ACTIVE
                explicit = code in "KFT"
                limit = code == "F"
                alt = code in "AW"
                quote = code in "QY"
                ask_price = bool(REQUEST.search(ask))
                rival = max((base[first + k] for k in different), default=0)
                peak = max((base[first + k] for k in others), default=0)
                same_turn = any(ss[k].message == at for k in others)
                repeated = any(k != j and ss[k].text == sp.text for k in ids)
                reduced = any(relation(value, ss[k].value())[0] < 0 for k in earlier)
                direct = any(c in "KTFDB" for c in codes)
                destination = exact_text(chat, sp)
                price.append(destination)
                target.append(chat.target == destination)
                x.append(
                    [
                        *(code == v for v in EVENTS),
                        *(kind[i] == v for v in KINDS),
                        self_price,
                        explicit,
                        alt,
                        quote,
                        code in "RNPC",
                        self_price and not others,
                        not self_price and direct,
                        self_price and counter,
                        self_price and replaced,
                        self_price and not earlier,
                        self_price and not newer,
                        limit and same_turn,
                        self_price and same_turn,
                        explicit and not newer,
                        code == "O" and not prev,
                        self_price and bool(prev),
                        self_price and ask_price,
                        alt and not own,
                        code == "A" and not own,
                        quote and not own,
                        base[p],
                        rival,
                        peak,
                        base[p] >= rival,
                        repeated,
                    ]
                )
                z.append(
                    [
                        not prev,
                        not later,
                        ask_price,
                        bool(PRICE.search(ask)),
                        bool(QUESTION.search(ask)),
                        bool(RESPONSE.search(reply)),
                        bool(PRICE.search(reply)),
                        bool(REFUSAL.search(reply)),
                        bool(PRICE_LIST.search(phrase)),
                        len(turn) > 85,
                        len(turn) <= len(sp.text) + 3,
                        "?" in right,
                        bool(sp.scale or sp.currency),
                        bool(re.search(r"\bза\s*$", left)),
                        bool(FIRM.search(part)),
                        bool(TERMS.search(part)),
                        bool(PER_UNIT.search(part)),
                        bool(WANTED.search(part)),
                        bool(ALREADY.search(turn)),
                        bool(DEAL.search(turn)),
                        bool(LIST.search(turn)),
                        bool(earlier),
                        bool(newer),
                        same_turn,
                        reduced,
                        self_price and bool(PRICE.search(ask)),
                        self_price and not prev,
                        counter and reduced,
                        self_price and not replaced,
                        code == "T" and reduced,
                        code == "T" and not newer,
                        limit and counter,
                        alt and bool(QUESTION.search(ask)),
                        alt and bool(ALREADY.search(turn)),
                        alt and bool(REFUSAL.search(turn)),
                        quote and bool(WANTED.search(turn)),
                        quote and bool(PRICE.search(ask)),
                        code == "Q" and bool(LIST.search(turn)),
                        code == "Q" and bool(TERMS.search(part)),
                        *s.values[p],
                    ]
                )
        return cls(
            h,
            kind,
            events,
            rows,
            np.array(price, object),
            np.asarray(x, float),
            np.asarray(z, float),
            np.asarray(target, float),
        )

    def matrix(self, mode):
        if mode == "events":
            return self.features
        return np.column_stack([self.features, self.history, self.data.sem[self.rows]])

    @property
    def gate_features(self):
        if not hasattr(self, "_gate_features"):
            self._gate_features = group_features(self)
        return self._gate_features


def boundaries(owner):
    if not len(owner):
        return np.array([], int), np.array([], int)
    edges = np.r_[0, np.flatnonzero(owner[1:] != owner[:-1]) + 1, len(owner)]
    return edges[:-1], np.diff(edges)


def distributed(prob, owner, text):
    """Сложить массу совпадающих строк только в пределах одного диалога."""
    result = prob.copy()
    for start, n in zip(*boundaries(owner), strict=True):
        if n > 1:
            block = slice(start, start + n)
            for i in range(start, start + n):
                result[i] = prob[block][text[block] == text[i]].sum()
    return result


def conditional(z, owner):
    starts, lens = boundaries(owner)
    top = np.maximum(0, np.maximum.reduceat(z, starts))
    e = np.exp(z - np.repeat(top, lens))
    denom = np.exp(-top) + np.add.reduceat(e, starts)
    return e / np.repeat(denom, lens), top + np.log(denom)


def logistic(x, y, owner, prior, x2, owner2, prior2, choice, reg):
    x = np.column_stack([np.ones(len(x)), x])
    x2 = np.column_stack([np.ones(len(x2)), x2])
    penalty = np.full(x.shape[1], reg, dtype=float)
    penalty[0] = 0.05
    if choice:
        starts, lens = boundaries(owner)
        y = y / np.repeat(np.maximum(1, np.add.reduceat(y, starts)), lens)

    def loss(w):
        z = prior + x @ w
        if choice:
            prob, partition = conditional(z, owner)
            val = partition.sum() - z @ y
        else:
            prob = expit(z)
            val = np.logaddexp(0, z).sum() - z @ y
        return val + 0.5 * penalty @ (w * w), x.T @ (prob - y) + penalty * w

    fit = minimize(
        loss,
        np.zeros(x.shape[1]),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 500},
    )
    if not fit.success:
        raise RuntimeError(fit.message)
    z = prior2 + x2 @ fit.x
    return conditional(z, owner2)[0] if choice else expit(z)


def trainable(h, fit, group):
    """Исключаем только в обучении эталоны, которых нет среди кандидатов."""
    keep = fit & h.chats(group)
    possible = np.bincount(h.owner, weights=h.y, minlength=len(keep)) > 0
    return keep & (
        possible | np.array([chat.target == NONE for chat in h.data.sample.data.chats])
    )


def expert(h, v, fit, group, method, reg=3.0):
    rows = trainable(h, fit, group)[h.owner]
    x = h.matrix(method)[rows]
    y = h.y[rows]
    x2 = v.matrix(method)
    if method == "tree":
        models = []
        for seed in [42, 137, 311]:
            model = CatBoostClassifier(
                iterations=140,
                depth=4,
                learning_rate=0.045,
                l2_leaf_reg=6,
                random_seed=seed,
                thread_count=4,
                verbose=False,
                allow_writing_files=False,
            )
            model.fit(x, y)
            models.append(model.predict_proba(x2, thread_count=4)[:, 1])
        q = np.mean(models, axis=0)
    else:
        if method not in ("events", "full", "choice"):
            raise ValueError(method)
        anchor = h.data.prior[h.rows[rows]]
        val = v.data.prior[v.rows]
        q = logistic(
            x, y, h.owner[rows], anchor, x2, v.owner, val, method == "choice", reg
        )
        if method == "choice":
            q = distributed(q, v.owner, v.price)
    return q


def group_features(p):
    """Одна строка на диалог. Порядок индикаторов задан в Panel.create."""
    data = []
    for start, n in zip(*boundaries(p.owner), strict=True):
        block = slice(start, start + n)
        rs = p.rows[block]
        codes = p.labels[rs]
        own = np.isin(codes, list(ACTIVE))
        x = p.features[block]
        z = p.history[block]
        logits = p.data.prior[rs]
        peak = np.argmax(logits)
        num = len(set(p.price[block][own]))
        data.append(
            [
                *x[:, : len(EVENTS) + len(KINDS)].max(axis=0),
                num > 1,
                num == 0,
                num == 1,
                # Предел, отсутствие собеседника до / после, вопрос, котировка, отказ.
                max(z[:, 14]),
                min(z[:, 0]),
                min(z[:, 1]),
                *z[:, [2, 3, 6, 7]].max(axis=0),
                # Длинная реплика, вопрос клиента, условия, договорённость, уступка.
                *z[:, [9, 11, 15, 19, 24, 27]].max(axis=0),
                np.logaddexp.reduce(logits) - max(logits),
                *z[peak, -4:],
            ]
        )
    return np.array(data)


def gate(h, p, fit, reg=3.0):
    """Есть ли цена вообще. Базовые шансы всех фрагментов суммируются."""
    t, _ = boundaries(h.owner)
    k, j = boundaries(p.owner)
    y = np.maximum.reduceat(h.y, t)
    mask = trainable(h, fit, "buyback")[h.owner[t]]
    base = np.logaddexp.reduceat(h.data.prior[h.rows], t)
    other = np.logaddexp.reduceat(p.data.prior[p.rows], k)
    prob = logistic(
        h.gate_features[mask],
        y[mask],
        None,
        base[mask],
        p.gate_features,
        None,
        other,
        False,
        reg,
    )
    return np.repeat(prob, j)


@dataclass
class Scores:
    base: np.ndarray
    choice: np.ndarray
    presence: np.ndarray
    extras: dict


def estimate(h, p, fit, reg=3.0, compare=False):
    from price.services_rank import predict

    base = predict(h.data, p.data, fit, "balance", "light")
    choice = expert(h, p, fit, "buyback", "choice", reg)
    presence = gate(h, p, fit, reg)
    extras = {}
    if compare:
        for group, method in [
            ("buyback", "events"),
            ("buyback", "full"),
            ("buyback", "tree"),
            ("orders", "choice"),
        ]:
            extras[group + "_" + method] = expert(h, p, fit, group, method, reg)
    return Scores(base, choice, presence, extras)


def buyback(vals, event, prior, prob, gate_score, old, cut=0.36):
    """Вероятность повторного текста уже объединена. Вторично её не суммируем."""
    multi = len(set(vals[np.isin(event, list(ACTIVE))])) >= 2
    total = prob[np.unique(vals, return_index=True)[1]].sum()
    estimate = (total + gate_score) / 2
    rank = vals[np.argmax(prob + prior)]
    winner = vals[np.argmax(prob)] if max(prob) >= cut else NONE
    safe = old
    if multi:
        if old == NONE and estimate >= 0.5:
            safe = rank
    elif (max(prob) >= cut) == (gate_score >= cut):
        safe = winner
    return {
        "choice": winner,
        "gate": rank if gate_score >= cut else NONE,
        "joint": rank if estimate >= 0.5 else NONE,
        "buyback": safe,
    }


def filter_order(kind, event, prior, old):
    if kind == "J" or event[np.argmax(prior)] == "N" or set(event) <= set("QN"):
        return NONE
    return old


def variants(p, scores):
    from price.services_rank import decision

    base = decision(p.data.sample, scores.base, 0.36)
    result = {
        name: base.copy()
        for name in [
            "v5",
            "orders",
            "choice",
            "gate",
            "joint",
            "buyback",
            *scores.extras,
        ]
    }
    sale = p.chats("buyback")
    owner = p.owner
    for start, n in zip(*boundaries(owner), strict=True):
        block = slice(start, start + n)
        i = owner[start]
        rs = p.rows[block]
        vals = p.price[block]
        event = p.labels[rs]
        prior = scores.base[rs]
        if sale[i]:
            row = buyback(
                vals,
                event,
                prior,
                scores.choice[block],
                scores.presence[start],
                base[i],
            )
            for name, v in row.items():
                result[name][i] = v
        else:
            result["orders"][i] = filter_order(p.kind[i], event, prior, base[i])
        for name, q in scores.extras.items():
            if name.startswith("buyback_") == sale[i]:
                best = np.argmax(q[block])
                result[name][i] = vals[best] if q[block][best] >= 0.36 else NONE
    result["v7_raw"] = np.where(sale, result["buyback"], result["orders"])
    return result


def majority(base, raw, votes):
    """Новое значение сохраняется при строгом большинстве за точную строку."""
    support = np.sum(np.stack(votes) == raw, axis=0)
    return np.where(2 * support > len(votes), raw, base)


def stabilized(h, p, fit, compare=False):
    fold = h.data.sample.fold
    scores = estimate(h, p, fit, compare=compare)
    pred = variants(p, scores)
    subsets = [
        variants(p, estimate(h, p, fit & (fold != j))) for j in np.unique(fold[fit])
    ]
    pred["v7"] = majority(pred["v5"], pred["v7_raw"], [m["v7_raw"] for m in subsets])
    return pred, scores, subsets


def crossfit(h, compare=True):
    fold = h.data.sample.fold
    if np.any(fold < 0):
        raise ValueError("Нужны обучающие разбиения")
    out = {}
    for k in np.unique(fold):
        test = fold == k
        models, _, _ = stabilized(h, h, ~test, compare=compare)
        for name, pred in models.items():
            if name not in out:
                out[name] = np.empty(len(fold), object)
            out[name][test] = pred[test]
    return out
