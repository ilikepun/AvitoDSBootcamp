from copy import copy
from dataclasses import dataclass

import numpy as np

from price import offer_rank as rank
from price import offer_roles as roles
from price import policy_v8 as policy
from price import services_rank, services_v7
from price.intent import roles as intent_roles
from price.services_rank import Inputs
from price.training import get_sample, get_services


@dataclass
class Example:
    chat: object
    split: str
    fold: int
    spans: list
    old: str
    prob: np.ndarray
    tags: str
    events: str
    kind: str

    @property
    def cat(self):
        return self.chat.vertical

    @property
    def y(self):
        return self.chat.target


def rows(s, split, keep, pred):
    for i in np.flatnonzero(keep):
        sl = slice(*s.edge[i : i + 2])
        serv = s.d.chats[i].vertical == "Services"
        yield Example(
            s.d.chats[i],
            split,
            int(s.fold[i]),
            s.d.spans[i],
            pred[i],
            s.q[sl].copy(),
            "".join(s.tags[sl]),
            "".join(s.e[sl]) if serv else "-" * len(s.d.spans[i]),
            s.k[i] if serv else "-",
        )


def offsets(d):
    return np.r_[0, np.cumsum(list(map(len, d.spans)))]


def service_data(p, pred, probabilities):
    raw = p.data.sample
    s = copy(raw)
    s.d = s.data
    s.edge = offsets(s.d)
    s.tags = p.data.tags
    s.k = p.kind
    s.e = p.labels
    s.sale = p.chats("buyback")
    s.q = probabilities
    s.v7 = pred["v7"]
    s.y = np.array([c.target for c in s.data.chats], dtype=object)
    return s


def real_data(data, train, cache, control=False):
    """Для Realty отдельно размечен контрольный фолд 4."""
    s = copy(data)
    valid = s.fold == 4 if control else s.fold < 2
    s.done = valid & (s.vs == "Realty")
    lookup = roles.read_roles(s, cache, s.done, roles.screen(s) & s.done)
    f = rank.feature_set(s, lookup)
    s.tags = lookup
    s.edge = offsets(s.d)
    s.q = s.scores.copy()
    for test in np.unique(s.fold[s.done]):
        fit = (train.fold < 2) & (train.fold != test)
        q = rank.adjusted(s, f, "full", rank.blend_coef(train.features, fit))
        take = s.fold[s.d.owner] == test
        s.q[take] = q[take]
    s.v7 = rank.fix_spans(s, s.d.decode(s.q, s.cuts))
    return s


def general(data, roles_by_stage, reserve):
    samples = {name: get_sample(part) for name, part in data.items()}
    source = samples["train"]
    # Дополнительная проверка написания цены. В этих частях нет всех ролей
    # для V5/V8, поэтому здесь используем ранний ансамбль без смысловой поправки.
    aux = (
        (source.fold >= 2)
        & (source.vs != "Services")
        & ~((source.vs == "Realty") & (source.fold == 4))
    )
    source.edge = offsets(source.d)
    source.q = source.scores
    source.tags = np.full(len(source.q), "-")
    reserve.extend(rows(source, "reserve", aux, rank.fix_spans(source, source.pred)))
    tags = roles_by_stage["v5"]
    source.features = rank.feature_set(
        source, roles.read_roles(source, tags, source.fold < 2)
    )
    for split, a in samples.items():
        s = real_data(a, source, tags)

        ids = (a.fold < 2) & np.isin(a.vs, ["Goods", "Transport"])
        s.tags = roles.read_roles(a, tags, a.fold < 2)
        f = rank.feature_set(a, s.tags)
        for k in np.unique(a.fold[ids]):
            fit = (source.fold < 2) & (source.fold != k)
            q = rank.adjusted(a, f, "full", rank.blend_coef(source.features, fit))
            m = (ids & (a.fold == k))[a.d.owner]
            s.q[m] = q[m]
        p = rank.fix_spans(s, s.d.decode(s.q, s.cuts))
        yield from rows(s, split, ids, p)
        panel = policy.Panel.make(s, "Realty", roles_by_stage["realty"])
        yield from rows(s, split, s.done, policy.realty_variants(panel)["v8"])
    ctl = real_data(source, source, roles_by_stage["control5"], control=True)
    panel = policy.Panel.make(ctl, "Realty", roles_by_stage["control8"])
    yield from rows(ctl, "train", ctl.done, policy.realty_variants(panel)["v8"])


def services(data, roles_by_stage):
    c4, c7, c8 = (roles_by_stage[k] for k in ("v4", "v7", "services"))

    def inputs(split):
        s = get_services(data[split])
        tags = intent_roles(s, c4, np.ones(len(s.data.chats), dtype=bool))
        return Inputs.make(s, tags)

    h = services_v7.Panel.create(inputs("train"), c7)
    fit = h.data.sample.fold >= 0
    q = services_rank.oof(h.data, fit, "balance", "light")
    s = service_data(h, services_v7.crossfit(h, compare=False), q)
    head = policy.Panel.make(s, "Services", c8)
    pred = policy.services_variants(head, policy.crossfit(head))["v8"]
    yield from rows(s, "train", head.mask, pred)
    for split in ("val", "test"):
        p = services_v7.Panel.create(inputs(split), c7)
        pred, scores, _ = services_v7.stabilized(h, p, fit)
        s = service_data(p, pred, scores.base)
        panel = policy.Panel.make(s, "Services", c8)
        out = policy.services_variants(panel, policy.models(head, panel, fit))["v8"]
        yield from rows(s, split, panel.mask, out)


def build(data, roles_by_stage):
    reserve = []
    ds = list(general(data, roles_by_stage, reserve)) + list(
        services(data, roles_by_stage)
    )
    for split in ("val", "test"):
        if sum(r.split == split for r in ds) != len(data[split].dataset.chats):
            raise ValueError(f"Неполное покрытие {split}")
    return ds, reserve
