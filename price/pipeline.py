"""Воспроизводимая сборка версии V9 из исходных чатов."""

import json
from collections import Counter
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from price import review_v9, verifier_v9
from price.assembly import compose, label
from price.baseline import baseline
from price.common import NONE, metrics
from price.evaluation import (
    audit_roles,
    check_reserve,
    error_profile,
    evaluation,
    save_table,
)
from price.policy_v9 import alternatives
from price.resources import (
    REFERENCE_SHA,
    cache_key,
    check_data,
    digest,
    load_roles,
    resolve_model,
)
from price.submission import write_submission
from price.training import cached, prepare
from price.v9_data import build


def verify_candidates(ds, directory):
    def fit():
        with threadpool_limits(limits=2, user_api="blas"):
            scores = verifier_v9.predict(ds)
        return {"scores": np.concatenate(scores)}

    values = cached(directory / "verifier.npz", fit)["scores"]
    bounds = np.cumsum([len(r.spans) for r in ds])
    if (
        values.shape != (bounds[-1], 7)
        or not np.isfinite(values).all()
        or values.min() < 0
        or values.max() > 1
    ):
        raise ValueError("Повреждён кэш проверяющих моделей V9")
    return np.split(values, bounds[:-1])


def choose(ds, checks, roles):
    tasks, decisions = [], []
    for r, p in zip(ds, checks, strict=True):
        task = review_v9.task(r, p)
        if task and roles[task.key] is None:
            task = None
        tasks.append(task)
        decisions.append(alternatives(r, task, label(task, roles), p))
    return tasks, decisions


def save_result(output, chats, prices, strict):
    output = Path(output)
    output.parent.mkdir(exist_ok=True, parents=True)
    tmp = output.with_name(output.name + ".tmp")
    write_submission(tmp, chats, prices)
    sha = digest(tmp)
    if strict and sha != REFERENCE_SHA:
        raise ValueError(
            f"Файл отличается от контрольной V9. Результат сохранён отдельно в {tmp}"
        )
    tmp.replace(output)
    print(f"Готово {output.resolve()}\nSHA-256 {sha}")
    return sha


def run(data, model, output, work, strict=False):
    check_data(data)
    if output.resolve() in {
        (data / f"{name}.csv").resolve() for name in ("train", "val", "test")
    }:
        raise ValueError("Выходной путь совпал с исходным CSV")
    roles = load_roles()
    model = resolve_model(model)
    directory = work / cache_key(data)
    print("Кэш обучения", directory.resolve(), flush=True)
    parts = prepare(data, model, directory)
    val = parts["val"].dataset.chats
    chats = parts["test"].dataset.chats
    print("Признаки диалога и модели по категориям", flush=True)
    ds, reserve = build(parts, roles)
    checks = verify_candidates(ds, directory)
    tasks, decisions = choose(ds, checks, roles["v9"])
    missing = {name: len(table.missing) for name, table in roles.items()}
    if any(missing.values()):
        print("Контексты без разметки, смысловая поправка для них пропущена", missing)
        if strict:
            raise ValueError(
                "Набор контекстов изменился. Проверьте версии зависимостей и устройство."
            )
    print("Модель          OOF      val", flush=True)
    scores, board = evaluation(ds, decisions)
    prices, changes = compose(ds, checks, tasks, roles["v9"], decisions, chats)
    sha = save_result(output, chats, prices, strict)
    info = {
        "model": "v9",
        "scores": scores,
        "baseline_val": metrics(val, [baseline(c) for c in val]),
        "error_profile": error_profile(ds, decisions),
        "reserve_shapes_vs_early": check_reserve(reserve),
        "reviews": sum(t is not None for t in tasks),
        "missing_roles": missing,
        "file": {
            "rows": len(prices),
            "prices": sum(x != NONE for x in prices),
            "sha256": sha,
            "matches_reference": sha == REFERENCE_SHA,
            "changes": len(changes),
            "by_type": dict(Counter(c["type"] for c in changes)),
            "by_vertical": dict(Counter(c["vertical"] for c in changes)),
        },
    }
    save_table(work / "leaderboard.csv", board)
    save_table(work / "changes.csv", changes)
    save_table(work / "role_audit.csv", audit_roles(ds, tasks, roles["v9"]))
    (work / "report.json").write_text(
        json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        "Сравнение с контрольной V9",
        "совпадает" if sha == REFERENCE_SHA else "есть отличия",
    )
    print("Отчёт", (work / "report.json").resolve())
    return info
