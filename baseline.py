"""Оценка правила максимальной суммы на train и val."""

import argparse

from price.baseline import baseline
from price.common import DEFAULT_DATA, load, report

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=DEFAULT_DATA)
    args = parser.parse_args()
    for part in ("train", "val"):
        rows = load(args.data, part)
        report(part, rows, [baseline(c) for c in rows])
