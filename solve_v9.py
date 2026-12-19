"""V9. Построение answer.csv и локальная проверка для задачи «Цена торга»."""

import argparse
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("../Данные_для_кандидатов"),
        help="Каталог с тремя исходными CSV",
    )
    parser.add_argument(
        "--output", type=Path, default=Path("answer.csv"), help="Путь к ответу"
    )
    parser.add_argument(
        "--work",
        type=Path,
        default=Path("runs/v9"),
        help="Отчёты и промежуточные расчёты",
    )
    parser.add_argument(
        "--model", type=Path, help="Локальный каталог ruBERT-tiny2 вместо загрузки"
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Требовать совпадения с контрольной суммой V9",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Только проверить существующий CSV без обучения и загрузки весов",
    )
    args = parser.parse_args()
    os.environ["OPENBLAS_NUM_THREADS"] = "2"
    os.environ["OMP_NUM_THREADS"] = "4"
    if args.check_only:
        from price.common import NONE, load
        from price.resources import REFERENCE_SHA, digest
        from price.submission import check_submission

        result = check_submission(args.output, load(args.data, "test"))
        sha = digest(args.output)
        print(f"Строк {len(result)}, цен {sum(p != NONE for p in result.values())}")
        print(f"SHA-256 {sha}")
        if args.strict and sha != REFERENCE_SHA:
            parser.error("CSV прошёл проверку формата, но отличается от контрольной V9")
        return

    from price.pipeline import run

    run(args.data, args.model, args.output, args.work, args.strict)


if __name__ == "__main__":
    main()
