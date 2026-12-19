import re
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

from price.common import NONE
from price.offer_roles import TYPES


def expand(chat, x):
    raw = chat.messages[x.message]["text"]
    a, b = x.start, x.end
    for m in SPLIT.finditer(raw):
        if m.start() <= a < m.end() and b <= m.end():
            return m[0]
    return raw[a:b]


SPLIT = re.compile(
    r"(?<!\w)(?:(?:миллион|лям|милион|лимон)\s+\d{3}|"
    r"\d{1,3}(?:\s*['’]\s*\d{3}){1,2}|"
    r"\d{1,3}\s+\.\s*\d{3}|"
    r"\d+\s*(?:млн|миллион[а-я]*|лям[а-я]*)\s+\d{2})"
    r"(?!\d)(?:\s*(?:тыс(?:яч)?|т))?(?:\s*(?:₽|руб(?:лей)?\b|р\b))?",
    re.IGNORECASE,
)


def feature_set(a, tags):
    rows = np.flatnonzero(tags != "-")
    col = tags[rows]
    owner = a.d.owner[rows]
    p = a.scores[rows]
    prior = logit(np.clip(p, 0.005, 0.995))
    text = a.d.texts[rows]
    direct = np.isin(col, list("BIF"))
    other = np.isin(col, list("NACRQ"))
    sem = np.column_stack([*(col == k for k in TYPES), direct, other])
    more = []
    target = []
    edge = np.r_[0, np.cumsum(list(map(len, a.d.spans)))]
    for j, k in zip(*boundaries(owner)):
        i = owner[j]
        chat = a.d.chats[i]
        run = np.arange(j, k)
        for t in run:
            x = a.d.spans[i][rows[t] - edge[i]]
            target.append(x.text == chat.target)
            diff = run[text[j:k] != x.text]
            rivals = diff[direct[diff]]
            strong = max(p[diff], default=0)
            win = strong <= p[t]
            last = not any(r > t for r in rivals)
            short = len(chat.messages[x.message]["text"].strip()) <= len(x.text) + 3
            more.append(
                [
                    direct[t] and not len(rivals),
                    direct[t] and last,
                    direct[t] and short,
                    direct[t] and len(rivals) > 0,
                    col[t] == "L" and last and t == k - 1,
                    not direct[t] and len(rivals) > 0,
                    col[t] == "L" and not len(rivals),
                    len(diff) > 0,
                    short,
                    np.sum(text[j:k] == x.text) > 1,
                    max(p[rivals], default=0),
                    strong,
                    win,
                    win and not direct[t],
                    win and direct[t],
                    t == k - 1,
                    bool(x.scale or x.currency),
                ]
            )
    return Features(
        rows,
        owner,
        prior,
        sem,
        np.asarray(more, dtype=float),
        np.asarray(target, dtype=float),
        text,
    )


def boundaries(groups):
    edges = np.flatnonzero(np.r_[True, groups[1:] != groups[:-1], True])
    return edges[:-1], edges[1:]


@dataclass
class Features:
    rows: np.ndarray
    owner: np.ndarray
    prior: np.ndarray
    sem: np.ndarray
    extra: np.ndarray
    target: np.ndarray
    text: np.ndarray

    def matrix(self, kind):
        parts = [np.ones(len(self.rows)), self.sem]
        if kind != "simple":
            parts.extend([self.extra, self.prior])
        return np.column_stack(parts)


def fit_model(f, mask, kind, penalty=3.0):
    """Поправка к логарифму отношения шансов. Базовые прогнозы зафиксированы."""
    select = mask[f.owner]
    x = f.matrix(kind)[select]
    anchor = f.prior[select]
    y = f.target[select]
    reg = np.full(x.shape[1], penalty)
    reg[0] = 0.05
    starts, ends = boundaries(f.owner[select])
    sizes = ends - starts
    if kind == "choice":
        # Ровно один ответ в чате, включая NONE. Повторы делят массу эталона.
        y = y / np.repeat(np.maximum(1, np.add.reduceat(y, starts)), sizes)

    def loss(w):
        z = anchor + x @ w
        if kind == "choice":
            peak = np.maximum(0, np.maximum.reduceat(z, starts))
            num = np.exp(z - np.repeat(peak, sizes))
            den = np.exp(-peak) + np.add.reduceat(num, starts)
            ll = (peak + np.log(den)).sum() - y @ z
            p = num / np.repeat(den, sizes)
        else:
            ll = (np.logaddexp(0, z) - y * z).sum()
            p = expit(z)
        return ll + 0.5 * (reg * w**2).sum(), x.T @ (p - y) + reg * w

    sol = minimize(
        loss,
        np.zeros(x.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 500},
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.x


def adjusted(a, f, kind, coef, weight=1.0):
    z = f.prior + weight * (f.matrix(kind) @ coef)
    if kind == "choice":
        start, end = boundaries(f.owner)
        denom = np.log1p(np.add.reduceat(np.exp(z), start))
        proba = np.exp(z - np.repeat(denom, end - start))
        for j, k in zip(start, end):
            if k - j > 1:
                raw = proba[j:k].copy()
                for r in range(j, k):
                    proba[r] = raw[f.text[j:k] == f.text[r]].sum()
    else:
        proba = expit(z)
    p = a.scores.copy()
    p[f.rows] = proba
    return p


def rerank(a, f, kind, coef, weight=1.0, correct=False):
    p = adjusted(a, f, kind, coef, weight)
    pred = a.pred.copy()
    ids = np.unique(f.owner)
    pred[ids] = a.d.decode(p, a.cuts)[ids]
    return fix_spans(a, pred) if correct else pred


def fix_spans(a, pred):
    pred = pred.copy()
    for i in np.flatnonzero((pred != NONE) & (a.vs != "Services")):
        for x in a.d.spans[i]:
            if x.text == pred[i]:
                pred[i] = expand(a.d.chats[i], x)
                break
    return pred


def blend_coef(train, mask, reg=3.0):
    wide = fit_model(train, mask, "full", reg)
    simple = fit_model(train, mask, "simple", reg)
    wide[: len(simple)] += simple
    return wide / 2


def mixture(a, f, train, mask, kind="blend", reg=3.0, weight=1.0, correct=True):
    if kind == "base":
        return a.pred.copy()
    if kind == "shapes":
        return fix_spans(a, a.pred)
    if kind == "blend":
        return rerank(a, f, "full", blend_coef(train, mask, reg), weight, correct)
    return rerank(a, f, kind, fit_model(train, mask, kind, reg), weight, correct)
