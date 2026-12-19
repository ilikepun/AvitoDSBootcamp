import csv
from collections import Counter, defaultdict

import numpy as np

from price.common import NONE, VERTICALS
from price.policy_v9 import detailed, spelling


def stats(y, p):
    correct = int(((p == y) & (y != NONE)).sum())
    given = int((p != NONE).sum())
    true = int((y != NONE).sum())
    return {
        "F1": 2 * correct / max(1, given + true),
        "P": given,
        "T": true,
        "C": correct,
        "precision": correct / max(1, given),
        "recall": correct / max(1, true),
        "fp": int(((y == NONE) & (p != NONE)).sum()),
        "fn": int(((y != NONE) & (p == NONE)).sum()),
        "wrong_price": int(((y != NONE) & (p != NONE) & (y != p)).sum()),
    }


def paired_interval(y, old, new):
    columns = []
    for pred in (old, new):
        columns.extend(
            [2 * ((y == pred) & (y != NONE)), (pred != NONE).astype(int) + (y != NONE)]
        )
    outcomes, n = np.unique(np.stack(columns, axis=1), axis=0, return_counts=True)
    sampled = (
        np.random.default_rng(42).multinomial(len(y), n / n.sum(), 5000) @ outcomes
    )
    a, b, c, d = sampled.T
    return np.quantile(
        c / np.maximum(d, 1) - a / np.maximum(b, 1), [0.025, 0.975]
    ).tolist()


def save_table(path, rows):
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summary(y, old, new):
    a = stats(y, old)
    b = stats(y, new)
    return {
        "n": len(y),
        "baseline": a,
        "candidate": b,
        "delta": b["F1"] - a["F1"],
        "fixed": int(np.sum((old != y) & (new == y))),
        "broken": int(np.sum((old == y) & (new != y))),
        "changes": int(np.sum(old != new)),
        "paired_ci95": paired_interval(y, old, new),
    }


def audit(y, old, new):
    data = {}
    for kind, idx in (
        ("added", (old == NONE) & (new != NONE)),
        ("removed", (old != NONE) & (new == NONE)),
        ("replaced", (old != NONE) & (new != NONE) & (old != new)),
    ):
        data[kind] = {
            "n": int(idx.sum()),
            "fixed": int(sum(new[idx] == y[idx])),
            "broken": int(sum(old[idx] == y[idx])),
        }
    return data


def compare(y, old, pred):
    report = summary(y, old, pred)
    report["by_action"] = audit(y, old, pred)
    return report


def error_type(row, prediction):
    if row.y == prediction:
        return "correct"
    if row.y == NONE:
        return "spurious"
    if all(s.text != row.y for s in row.spans):
        return "no_exact_span"
    if prediction == NONE:
        return "missed"
    return "wrong_selection"


def error_profile(ds, decisions):
    result = {}
    for r, variants in zip(ds, decisions, strict=True):
        if r.split == "test":
            continue
        group = result.setdefault(r.split, {}).setdefault(r.cat, {})
        for model in ("v8", "v9"):
            group.setdefault(model, Counter())[
                error_type(r, variants[model].price)
            ] += 1
    return result


def macro_ci(groups):
    # Парный бутстрэп чатов при фиксированных прогнозах, отдельно для каждой категории.
    rng = np.random.default_rng(907)
    values = np.zeros(10000)
    for y, old, new in groups:
        cols = []
        for p in (old, new):
            cols.extend(
                [2 * ((y == p) & (p != NONE)), (y != NONE).astype(int) + (p != NONE)]
            )
        cases, n = np.unique(np.column_stack(cols), axis=0, return_counts=True)
        a, b, c, d = (rng.multinomial(len(y), n / n.sum(), size=len(values)) @ cases).T
        values += (c / np.maximum(d, 1) - a / np.maximum(b, 1)) / len(groups)
    return np.quantile(values, [0.025, 0.975]).tolist()


def evaluation(ds, decisions):
    scores = {}
    table = []
    split = np.array([r.split for r in ds])
    cats = np.array([r.cat for r in ds])
    fold = np.array([r.fold for r in ds])
    y = np.array([r.y for r in ds], object)
    old = np.array([r.old for r in ds], object)
    for name in decisions[0]:
        pred = np.array([a[name].price for a in decisions], object)
        scores[name] = {}
        for part in ["train", "val"]:
            result = {}
            seed = []
            for cat in VERTICALS:
                ids = (cats == cat) & (split == part)
                triplet = (y[ids], old[ids], pred[ids])
                seed.append(triplet)
                rec = compare(*triplet)
                if part == "train" and name == "v9":
                    rec["fold_delta"] = {}
                    for k in np.unique(fold[ids]):
                        z = ids & (fold == k)
                        rec["fold_delta"][str(k)] = summary(y[z], old[z], pred[z])[
                            "delta"
                        ]
                result[cat] = rec
                table.append(
                    {
                        "model": name,
                        "split": part,
                        "vertical": cat,
                        "n": rec["n"],
                        "F1_v8": rec["baseline"]["F1"],
                        **rec["candidate"],
                        **{k: rec[k] for k in ("delta", "fixed", "broken", "changes")},
                        "low": rec["paired_ci95"][0],
                        "high": rec["paired_ci95"][1],
                    }
                )
            before = sum(result[k]["baseline"]["F1"] for k in VERTICALS) / 4
            after = sum(result[k]["candidate"]["F1"] for k in VERTICALS) / 4
            result["macro"] = {
                "v8": before,
                "candidate": after,
                "delta": after - before,
                "paired_ci95": macro_ci(seed),
            }
            scores[name][part] = result
        idx = (split == "test") & (old != pred)
        scores[name]["changes_test"] = dict(Counter(cats[idx]))
        print(
            f"{name:14s} {scores[name]['train']['macro']['candidate']:.5f}  "
            f"{scores[name]['val']['macro']['candidate']:.5f}  правок {idx.sum()}",
            flush=True,
        )
    return scores, table


def check_reserve(rows):
    data = defaultdict(list)
    for r in rows:
        c = spelling(r) or detailed(r)
        data[r.cat].append((r.y, r.old, c.price if c else r.old))
    return {
        name: compare(*np.asarray(values, object).T) for name, values in data.items()
    }


def audit_roles(ds, tasks, roles):
    counts = defaultdict(Counter)
    for r, t in zip(ds, tasks, strict=True):
        if t is None:
            continue
        key = r.cat, r.split, roles[t.key], ("positive" if r.old != NONE else "none")
        counts[key]["n"] += 1
        if r.split != "test":
            counts[key]["exact"] += int(r.spans[t.j].text == r.y)
            counts[key]["none"] += int(r.y == NONE)
    return [
        {
            "vertical": k[0],
            "split": k[1],
            "code": k[2],
            "v8": k[3],
            "chats": c["n"],
            "exact": c["exact"] if k[1] != "test" else "",
            "no_price": c["none"] if k[1] != "test" else "",
        }
        for k, c in sorted(counts.items())
    ]
