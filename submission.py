"""Запись CSV и независимая проверка после повторного чтения."""

import csv
from pathlib import Path

from common import NONE

HEADER = ["chat_id", "target_price"]


def check_submission(path, chats):
    with Path(path).open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        if next(reader, None) != HEADER:
            raise ValueError("Ожидался заголовок chat_id,target_price")
        rows = list(reader)
    if len(rows) != len(chats) or any(len(row) != 2 for row in rows):
        raise ValueError("Неверное число строк или столбцов")
    answers = dict(rows)
    if len(answers) != len(chats) or set(answers) != {c.chat_id for c in chats}:
        raise ValueError("Идентификаторы должны совпадать с test.csv без повторов")
    for chat in chats:
        text = answers[chat.chat_id]
        if not text or text.strip() != text or "\n" in text or "\r" in text:
            raise ValueError(f"Недопустимый ответ для {chat.chat_id}")
        if text != NONE and not any(text in msg for msg in chat.buyer()):
            raise ValueError(f"Фрагмента нет в сообщениях покупателя для {chat.chat_id}")
    return answers


def write_submission(path, chats, predictions):
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(HEADER)
        writer.writerows((c.chat_id, p) for c, p in zip(chats, predictions, strict=True))
    answers = check_submission(path, chats)
    if [answers[c.chat_id] for c in chats] != list(predictions):
        raise ValueError("Предсказания изменились после записи")
    print(
        f"{Path(path).resolve()} | {len(answers)} строк, "
        f"{sum(x != NONE for x in answers.values())} цен"
    )
