"""Проверка внешних весов, входных CSV и замороженных смысловых признаков."""

import hashlib
import json
import re
from importlib.metadata import version
from pathlib import Path

from price import dialog_v7, intent, offer_roles, review_v8, review_v9
from price.common import VERTICALS, load

ROOT = Path(__file__).resolve().parent
REFERENCE_SHA = "71d17b13023507a5d52ea747fdf0cef2aab7cb26ebc3d7d1301f52b545fb9fec"
DATA_SIZE = {"train": 19876, "val": 3621, "test": 3349}
ROLE_CODES = {
    "v4": intent.CLASSES,
    "v5": offer_roles.TYPES,
    "v7": dialog_v7.EVENTS,
    "control5": offer_roles.TYPES,
    "control8": review_v8.CODES,
    "realty": review_v8.CODES,
    "services": review_v8.CODES,
    "v9": review_v9.CODES,
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def resolve_model(model):
    from price.neural import MODEL, REVISION

    expected = json.loads((ROOT / "model.json").read_text(encoding="utf-8"))
    if model is None:
        from huggingface_hub import snapshot_download

        model = Path(
            snapshot_download(MODEL, revision=REVISION, allow_patterns=list(expected))
        )
    for name, checksum in expected.items():
        path = model / name
        if not path.is_file() or digest(path) != checksum:
            raise ValueError(
                f"Проверьте файл {path}. Нужен {MODEL}, ревизия {REVISION}"
            )
    return model


class Roles(dict):
    """Смена устройства может изменить набор отобранных контекстов."""

    def __init__(self, values):
        super().__init__(values)
        self.missing = set()

    def __missing__(self, key):
        self.missing.add(key)


def load_roles():
    result = {}
    for name, codes in ROLE_CODES.items():
        path = ROOT / "roles" / (name + ".json")
        values = json.loads(path.read_text(encoding="utf-8"))
        key_pattern = r"[a-f0-9]{24}" if name == "v4" else r"[a-f0-9]{32}"
        if not values:
            raise ValueError(f"Пустой файл {path}")
        for key, code in values.items():
            valid = (
                isinstance(code, str) and bool(code) and re.fullmatch(key_pattern, key)
            )
            if name == "v7" and valid:
                valid = code[0] in dialog_v7.KINDS and len(code) > 1
                code = code[1:]
            if (
                not valid
                or not set(code) <= codes.keys()
                or (name == "v9" and len(code) != 1)
            ):
                raise ValueError(f"Недопустимая запись в {path}")
        result[name] = Roles(values)
    return result


def check_data(data):
    for split, expected in DATA_SIZE.items():
        rows = load(data, split)
        if len(rows) != expected or {c.vertical for c in rows} != set(VERTICALS):
            raise ValueError(
                f"Проверьте {split}.csv. Ожидается {expected} чатов и четыре категории"
            )
        if any((c.target is None) != (split == "test") or not c.chat_id for c in rows):
            raise ValueError(f"Проверьте chat_id и target в {split}.csv")
        if split == "test" and len({c.chat_id for c in rows}) != len(rows):
            raise ValueError("Повтор chat_id в test.csv")


def cache_key(data):
    """Ключ для базовых моделей. Разные данные, исходники и версии не смешиваются."""
    from price.neural import DEVICE

    h = hashlib.sha256()
    for name in DATA_SIZE:
        h.update(digest(data / f"{name}.csv").encode())
    for path in sorted(ROOT.glob("*.py")) + sorted((ROOT / "roles").glob("*.json")):
        h.update(path.read_text(encoding="utf-8").encode())
    h.update((ROOT / "model.json").read_text(encoding="utf-8").encode())
    for package in (
        "torch",
        "transformers",
        "numpy",
        "scipy",
        "scikit-learn",
        "catboost",
        "tokenizers",
    ):
        h.update(version(package).encode())
    h.update(DEVICE.encode())
    return h.hexdigest()[:20]
