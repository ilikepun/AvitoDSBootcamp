import numpy as np

from price import review_v9
from price.common import NONE
from price.policy_v9 import alternatives


def effect(old, new):
    if old == NONE:
        return "added"
    if new == NONE:
        return "removed"
    return "replaced"


def label(review, cache):
    if not review:
        return "-"
    code = cache.get(review.key, "")
    if code not in review_v9.CODES:
        raise ValueError(
            f"Отсутствует роль V9 для {review.key}. Проверьте словарь признаков."
        )
    return code


def check_refits(row, p, cache, chosen):
    """Сколько пар проверяющих моделей оставляют эту правку."""
    agrees = 0
    for fold in p[:, 2:].T:
        score = np.column_stack([fold, fold])
        task = review_v9.task(row, score)
        if task and task.key not in cache:
            continue
        alt = alternatives(row, task, label(task, cache), score)["v9"]
        agrees += int(alt.price == chosen.price)
    return agrees


def compose(ds, checks, tasks, roles, decisions, chats):
    new = {}
    changes = []
    for r, p, task, variants in zip(ds, checks, tasks, decisions, strict=True):
        if r.split != "test":
            continue
        choice = variants["v9"]
        key = r.chat.chat_id
        if key in new:
            raise ValueError("Повтор идентификатора на тесте")
        new[key] = choice.price
        if r.old == choice.price:
            continue
        changes.append(
            {
                "chat_id": key,
                "vertical": r.cat,
                "old": r.old,
                "new": choice.price,
                "type": effect(r.old, choice.price),
                "group": choice.group,
                "reason": choice.name,
                "review": label(task, roles),
                "support": check_refits(r, p, roles, choice),
                "refits": p.shape[1] - 2,
            }
        )
    if len(new) != len(chats):
        raise ValueError("Неполная сборка")
    return [new[c.chat_id] for c in chats], changes
