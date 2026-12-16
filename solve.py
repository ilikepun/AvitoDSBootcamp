"""Обучение, оценка и создание файла для Stepik."""

import argparse
import json
from pathlib import Path

import numpy as np

from baseline import baseline
from boost import train_boost
from candidates import Dataset
from common import (
    DEFAULT_DATA,
    VERTICALS,
    bootstrap_interval,
    folds,
    load,
    metrics,
    report,
)
from linear import train_linear
from neural import MODEL, train_encoder
from submission import write_submission

THRESHOLDS = {"Goods": 0.45, "Transport": 0.45, "Realty": 0.45, "Services": 0.30}


def blend(boost, neural, linear):
    pair = 0.4 * boost[-1] + 0.6 * neural[-2:].mean(axis=0)
    return 0.6 * pair + 0.4 * linear


def evaluate(train, valid, splits, boost, neural, linear):
    common_cut = dict.fromkeys(VERTICALS, 0.45)
    for title, dataset, col in [("OOF", train, 0), ("val", valid, 1)]:
        report(f"{title} baseline", dataset.chats, [baseline(c) for c in dataset.chats])
        for n, p in zip((100, 250, 500), boost[col], strict=True):
            report(f"{title} CatBoost {n}", dataset.chats, dataset.decode(p, common_cut))
        for n, p in enumerate(neural[col], 1):
            report(f"{title} ruBERT {n}", dataset.chats, dataset.decode(p, common_cut))
        report(f"{title} TF-IDF", dataset.chats, dataset.decode(linear[col], THRESHOLDS))
        for name, probs in [
            ("CatBoost", boost[col][-1]),
            ("ruBERT", neural[col][-2:].mean(axis=0)),
            ("CatBoost + ruBERT", 0.4 * boost[col][-1] + 0.6 * neural[col][-2:].mean(axis=0)),
        ]:
            report(f"{title} {name} по порогам", dataset.chats, dataset.decode(probs, THRESHOLDS))
        p = dataset.decode(blend(boost[col], neural[col], linear[col]), THRESHOLDS)
        report(f"{title} ensemble", dataset.chats, p)
        if col == 0:
            for k, (_, ids) in enumerate(splits):
                scores = metrics([train.chats[i] for i in ids], p[ids])
                score = np.mean([s["f1"] for s in scores.values()])
                print(f"fold {k + 1} macro-F1={score:.5f}")
        else:
            lo, hi = bootstrap_interval(valid.chats, p)
            print(f"val 95% bootstrap [{lo:.4f}, {hi:.4f}]")
            seen = {json.dumps(c.messages, sort_keys=True) for c in train.chats}
            ids = [
                i
                for i, c in enumerate(valid.chats)
                if json.dumps(c.messages, sort_keys=True) not in seen
            ]
            report("val без пересечений", [valid.chats[i] for i in ids], p[ids])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--model", default=MODEL, help="Локальный каталог ruBERT-tiny2")
    parser.add_argument("--output", type=Path, default=Path("answer.csv"))
    parser.add_argument(
        "--validate", action="store_true", help="Оценка на train и val без записи CSV"
    )
    parser.add_argument("--scores", type=Path, help="Сохранить вероятности кандидатов в .npz")
    args = parser.parse_args()
    train = load(args.data, "train")
    val = load(args.data, "val")
    if args.validate:
        other = Dataset(val)
    else:
        train += val
        other = Dataset(load(args.data, "test"))
    train = Dataset(train)
    splits = folds(train.chats)
    boost = train_boost(train, other, splits)
    neural = train_encoder(train, other, splits, base=args.model, verbose=True)
    linear = train_linear(train, other, splits)
    if args.scores:
        np.savez(
            args.scores,
            cb_oof=boost[0],
            cb=boost[1],
            bert_oof=neural[0],
            bert=neural[1],
            tfidf_oof=linear[0],
            tfidf=linear[1],
        )
    if args.validate:
        evaluate(train, other, splits, boost, neural, linear)
    else:
        predictions = other.decode(blend(boost[1], neural[1], linear[1]), THRESHOLDS)
        write_submission(args.output, other.chats, predictions)


if __name__ == "__main__":
    main()
