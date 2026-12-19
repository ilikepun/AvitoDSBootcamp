"""Пять разбиений на train для валидации, ещё пять на train + val для test."""

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from price import boost_v2, service_encoder
from price.boost import train_boost
from price.candidates import Dataset
from price.common import VERTICALS, folds, load
from price.context_v2 import Features
from price.linear import train_linear
from price.neural import train_encoder
from price.service_context import DialogFeatures
from price.services_data import Slice


@dataclass
class Part:
    dataset: Dataset
    fold: np.ndarray
    components: np.ndarray
    ranker: np.ndarray
    services: np.ndarray

    @property
    def base(self):
        boost, bert, linear = self.components.T
        return 0.6 * (0.4 * boost + 0.6 * bert) + 0.4 * linear


def cached(path: Path, fit):
    """Только числовые массивы. Незавершённое обучение не оставляет готового кэша."""
    if not path.exists():
        values = fit()
        if not all(np.isfinite(v).all() for v in values.values()):
            raise ValueError(f"В результате обучения {path.name} есть NaN или Inf")
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, **values)
        tmp.replace(path)
    else:
        print("Загрузка", path.name, flush=True)
    with np.load(path, allow_pickle=False) as archive:
        return {k: archive[k] for k in archive.files}


def fit_base(train, other, splits, model):
    cb_oof, cb = train_boost(train, other, splits)
    bert_oof, bert = train_encoder(train, other, splits, base=model, verbose=True)
    tfidf_oof, tfidf = train_linear(train, other, splits)
    return {
        "cb_oof": cb_oof,
        "cb": cb,
        "bert_oof": bert_oof,
        "bert": bert,
        "tfidf_oof": tfidf_oof,
        "tfidf": tfidf,
    }


def base_pair(train, other, splits, model, directory):
    result = cached(
        directory / "base.npz", lambda: fit_base(train, other, splits, model)
    )
    return tuple(
        np.column_stack(
            (
                result["cb" + suffix][-1],
                result["bert" + suffix][-2:].mean(axis=0),
                result["tfidf" + suffix],
            )
        )
        for suffix in ("_oof", "")
    )


def rank_pair(train, other, splits, directory):
    train, other = Features(train), Features(other)
    a = np.zeros(len(train.data.owner))
    b = np.zeros(len(other.data.owner))
    coverage = np.zeros(len(a), dtype=int)
    trial = boost_v2.RANKER
    for k, (fit, valid) in enumerate(splits):
        print(f"CatBoostRanker {k + 1}/{len(splits)}", flush=True)

        def train_ranker(fit=fit, valid=valid, k=k):
            return boost_v2.fit_fold(train, other, fit, valid, trial, trial.trees, k, 6)

        z = cached(directory / f"rank_{k}.npz", train_ranker)
        ids = z["valid_rows"]
        coverage[ids] += 1
        a[ids] = z["valid"][-1]
        if not np.array_equal(z["other_rows"], np.arange(len(b))):
            raise ValueError("Нарушена привязка тестовых строк ранжировщика")
        b += z["probs"][-1] / len(splits)
    if not (coverage == 1).all():
        raise ValueError("Проверьте разбиения ранжировщика")
    return a, b


def service_pair(train, other, splits, model, directory):
    train, other = DialogFeatures(train), DialogFeatures(other)
    a = np.zeros(len(train.data.owner))
    b = np.zeros(len(other.data.owner))
    inputs = None
    for k, (fit, held) in enumerate(splits):
        print(f"Services ruBERT {k + 1}/{len(splits)}", flush=True)
        valid = held[train.services[held]]

        def train_net(fit=fit, valid=valid, k=k):
            nonlocal inputs
            if inputs is None:
                inputs = service_encoder.encode_pair(train, other, model, 6)
            va, te = service_encoder.train_fold(*inputs, fit, valid, k, model, 32)
            return {"oof": va, "other": te}

        z = cached(directory / f"services_{k}.npz", train_net)
        a += z["oof"]
        b += z["other"] / len(splits)
    return a, b


def make_pair(data, final):
    train = load(data, "train")
    val = load(data, "val")
    if final:
        train += val
        other = load(data, "test")
    else:
        other = val
    return Dataset(train), Dataset(other), folds(train)


def prepare(data, model, work):
    result = {}
    for final in (False, True):
        name = "test" if final else "val"
        print(f"Обучение для {name}", flush=True)
        directory = work / name
        directory.mkdir(parents=True, exist_ok=True)
        train, other, splits = make_pair(data, final)
        base = base_pair(train, other, splits, model, directory)
        rank = rank_pair(train, other, splits, directory)
        net = service_pair(train, other, splits, model, directory)
        for i, d in enumerate((train, other)):
            if final and i == 0:
                continue
            fold = np.full(len(d.chats), -1)
            if i == 0:
                for k, (_, ids) in enumerate(splits):
                    fold[ids] = k
            for values in (base[i], rank[i], net[i]):
                if (
                    len(values) != len(d.owner)
                    or not np.isfinite(values).all()
                    or np.any((values < 0) | (values > 1.00001))
                ):
                    raise ValueError("Некорректные вероятности кандидатов")
            result[name if i else "train"] = Part(d, fold, base[i], rank[i], net[i])
    return result


def get_sample(part):
    d = part.dataset
    vs = np.array([c.vertical for c in d.chats])
    p1, p2 = part.base, part.ranker
    scores = np.where(vs[d.owner] == "Realty", p1, 0.55 * p1 + 0.45 * p2)
    cuts = dict.fromkeys(VERTICALS, 0.4)
    cuts["Realty"] = 0.45
    best = np.zeros(len(vs))
    np.maximum.at(best, d.owner, scores)
    return SimpleNamespace(
        d=d,
        vs=vs,
        p1=p1,
        p2=p2,
        scores=scores,
        cuts=cuts,
        pred=d.decode(scores, cuts),
        fold=part.fold,
        best=best,
        y=np.array([c.target for c in d.chats], dtype=object),
    )


def get_services(part):
    """Объединяем вероятности одинаковых фрагментов в пределах одного чата."""
    ids = np.array([c.vertical == "Services" for c in part.dataset.chats])
    data = Dataset([c for c in part.dataset.chats if c.vertical == "Services"])
    ix = ids[part.dataset.owner]
    net = part.services[ix].copy()
    offset = 0
    for spans in data.spans:
        mass = {}
        for j, s in enumerate(spans):
            mass[s.text] = mass.get(s.text, 0.0) + net[offset + j]
        net[offset : offset + len(spans)] = [mass[s.text] for s in spans]
        offset += len(spans)
    return Slice(data, np.column_stack([part.components[ix], net]), part.fold[ids])
