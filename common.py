"""Чтение исходных файлов, разбиения по чатам и метрика Stepik."""

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

VERTICALS = ("Goods", "Transport", "Realty", "Services")
NONE = "NONE"
DEFAULT_DATA = Path(__file__).resolve().parent.parent / "Данные_для_кандидатов"


@dataclass
class Chat:
    chat_id: str
    vertical: str
    messages: list[dict]
    target: str | None

    def buyer(self):
        return [m["text"] for m in self.messages if not m["side"]]


def load(directory, split):
    with (Path(directory) / f"{split}.csv").open(encoding="utf-8-sig", newline="") as f:
        return [
            Chat(r["chat_id"], r["vertical"], json.loads(r["payload"]), r.get("target"))
            for r in csv.DictReader(f)
        ]


def folds(chats, n=5):
    """Не разделяем повторы диалога между обучением и оценкой."""
    strata = [f"{c.vertical}_{c.target != NONE}" for c in chats]
    groups = [json.dumps(c.messages, ensure_ascii=False, sort_keys=True) for c in chats]
    cv = StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=42)
    return list(cv.split(groups, strata, groups))


def metrics(chats, predictions):
    if len(chats) != len(predictions) or any(c.target is None for c in chats):
        raise ValueError("Для каждого размеченного диалога нужно предсказание")
    true = np.array([c.target for c in chats], dtype=object)
    pred = np.array(predictions, dtype=object)
    vertical = np.array([c.vertical for c in chats], dtype=object)
    scores = {}
    for name in VERTICALS:
        mask = vertical == name
        p = int(np.sum(mask & (pred != NONE)))
        t = int(np.sum(mask & (true != NONE)))
        correct = int(np.sum(mask & (true == pred) & (pred != NONE)))
        scores[name] = {
            "P": p,
            "T": t,
            "C": correct,
            "precision": correct / max(p, 1),
            "recall": correct / max(t, 1),
            "f1": 2 * correct / max(1, p + t),
        }
    return scores


def bootstrap_interval(chats, predictions, repeats=2000):
    """Бутстрэп по диалогам внутри вертикали при фиксированных прогнозах."""
    rng = np.random.default_rng(42)
    scores = metrics(chats, predictions)
    macro = np.zeros(repeats)
    for name in VERTICALS:
        # Каждый чат вносит в (C, P+T) одну из четырёх возможных пар.
        total = sum(c.vertical == name for c in chats)
        correct = scores[name]["C"]
        both = sum(
            c.vertical == name and c.target != NONE and p != NONE
            for c, p in zip(chats, predictions, strict=True)
        )
        one = scores[name]["P"] + scores[name]["T"] - 2 * both
        freq = np.array([correct, both - correct, one, total - both - one])
        c, wrong, single, _ = rng.multinomial(total, freq / total, repeats).T
        macro += 2 * c / np.maximum(1, 2 * (c + wrong) + single) / len(VERTICALS)
    return np.quantile(macro, [0.025, 0.975])


def report(title, chats, predictions):
    scores = metrics(chats, predictions)
    macro = np.mean([s["f1"] for s in scores.values()])
    print(f"\n{title} | macro-F1 = {macro:.5f}")
    for name, s in scores.items():
        print(
            f"{name:10} F1={s['f1']:.4f} precision={s['precision']:.4f} "
            f"recall={s['recall']:.4f}  C={s['C']} P={s['P']} T={s['T']}"
        )
    return macro
