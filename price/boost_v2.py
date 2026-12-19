"""Ранжирование фрагментов и варианта NONE с помощью CatBoost QuerySoftMax."""

from dataclasses import dataclass

import numpy as np
from catboost import CatBoostRanker, Pool
from scipy.special import softmax

from price.common import NONE


@dataclass(frozen=True)
class Trial:
    name: str
    depth: int
    lr: float
    l2: float
    trees: tuple[int, ...]
    seed: int = 42


RANKER = Trial("choice_deep", 7, 0.045, 10, (1100,), 137)


class Choice:
    """Одна группа на чат, дополнительный кандидат NONE в конце каждой группы."""

    def __init__(self, features, chat_ids, training):
        d = features.data
        ids = np.asarray(chat_ids)
        ids = ids[features.counts[ids] > 0]
        if training:
            hits = np.bincount(d.owner, weights=d.labels, minlength=len(d.chats))
            # Если правильной подстроки нет среди вариантов, NONE тоже неверен.
            ids = np.array(
                [i for i in ids if hits[i] or d.chats[i].target == NONE], dtype=int
            )
        self.rows = np.flatnonzero(np.isin(d.owner, ids))
        self.lengths = features.counts[np.sort(ids)]
        self.ends = np.cumsum(self.lengths + 1) - 1
        self.real = np.ones(self.ends[-1] + 1, dtype=bool)
        self.real[self.ends] = False
        groups = np.repeat(np.arange(len(ids)), self.lengths + 1)
        x = features.extended[self.rows]
        matrix = np.zeros((len(groups), x.shape[1] + 1), dtype=np.float32)
        matrix[self.real, :-1] = x
        starts = np.cumsum(self.lengths) - self.lengths
        matrix[self.ends, :-1] = (
            np.add.reduceat(x, starts, axis=0) / self.lengths[:, None]
        )
        matrix[self.ends, -1] = 1
        y = None
        if training:
            y = np.zeros(len(groups), dtype=np.float32)
            y[self.real] = d.labels[self.rows]
            count = np.add.reduceat(y, self.ends - self.lengths)
            y[self.ends] = count == 0
            # Если цена повторяется, общий вес правильных фрагментов равен единице.
            y /= np.maximum(1, count[groups])
        self.pool = Pool(matrix, label=y, group_id=groups)
        self.texts = d.texts[self.rows]

    def predict(self, model, trees, threads):
        raw = np.asarray(
            model.predict(self.pool, ntree_end=trees, thread_count=threads)
        ).ravel()
        out = np.empty(len(self.rows))
        a = 0
        for n, end in zip(self.lengths, self.ends, strict=True):
            prob = softmax(raw[end - n : end + 1])[:-1]

            total = {}
            for text, p in zip(self.texts[a : a + n], prob, strict=True):
                total[text] = total.get(text, 0.0) + p
            out[a : a + n] = [total[t] for t in self.texts[a : a + n]]
            a += n
        return out


def fit_fold(train, other, fit, held, trial, checkpoints, k, threads):
    settings = {
        "iterations": max(checkpoints),
        "learning_rate": trial.lr,
        "depth": trial.depth,
        "l2_leaf_reg": trial.l2,
        "random_seed": trial.seed + k,
        "thread_count": threads,
        "verbose": False,
        "allow_writing_files": False,
    }
    model = CatBoostRanker(loss_function="QuerySoftMax", **settings)
    model.fit(Choice(train, fit, True).pool)

    def predict(data, ids):
        view = Choice(data, ids, False)
        return view.rows, np.stack(
            [view.predict(model, t, threads) for t in checkpoints]
        )

    valid_rows, valid = predict(train, held)
    other_rows, probs = predict(other, np.arange(len(other.data.chats)))
    return {
        "valid_rows": valid_rows,
        "valid": valid,
        "other_rows": other_rows,
        "probs": probs,
    }
