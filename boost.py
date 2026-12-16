"""Оценка кандидатов бустингом."""

import numpy as np
from catboost import CatBoostClassifier

from features import feature_matrix


def train_boost(train, test, splits, checkpoints=(100, 250, 500), seed=42):
    x, z = feature_matrix(train), feature_matrix(test)
    oof = np.zeros((len(checkpoints), len(x)))
    pred = np.zeros((len(checkpoints), len(z)))
    for k, (fit, valid) in enumerate(splits):
        a = np.isin(train.owner, fit)
        b = np.isin(train.owner, valid)
        model = CatBoostClassifier(
            iterations=max(checkpoints),
            depth=6,
            learning_rate=0.07,
            l2_leaf_reg=4,
            random_seed=seed + k,
            verbose=False,
            allow_writing_files=False,
            thread_count=6,
        )
        model.fit(x[a], train.labels[a])
        for r, trees in enumerate(checkpoints):
            oof[r, b] = model.predict_proba(x[b], ntree_end=trees)[:, 1]
            pred[r] += model.predict_proba(z, ntree_end=trees)[:, 1] / len(splits)
        print(f"CatBoost {k + 1}/{len(splits)}", flush=True)
    return oof, pred
