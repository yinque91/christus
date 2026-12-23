"""Controlled E03/E04 method-space experiment.

Old DSL: addition/subtraction/mean/max/min over visible numeric features.
Expanded DSL: the same operations plus a generic product operation.  The
target relation is x0*x1, so only the expanded structure can express it
exactly.  The subject is not told which relation or which operator works.
"""
from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
sys.path[:0] = [
    str(_ROOT),
    str(_ROOT.parent.parent / "Affect09" / "deps"),
    str(Path.home() / "Documents" / "deepseek-harness" / "default-workspace"
        / "WPHR" / ".venv" / "Lib" / "site-packages"),
]

import numpy as np

OPS = 6


def evaluate(tree, data, cache):
    if tree not in cache:
        if isinstance(tree, int):
            z = data[:, tree]
        else:
            op, left, right = tree
            a = evaluate(left, data, cache)
            b = evaluate(right, data, cache)
            if op == 0:
                z = a + b
            elif op == 1:
                z = a - b
            elif op == 2:
                z = (a + b) / 2.0
            elif op == 3:
                z = np.maximum(a, b)
            elif op == 4:
                z = np.minimum(a, b)
            elif op == 5:
                z = a * b
            else:
                raise ValueError(op)
        cache[tree] = z
    return cache[tree]


def length(tree):
    return 0 if isinstance(tree, int) else 1 + length(tree[1]) + length(tree[2])


def has_new(tree):
    if isinstance(tree, int):
        return False
    return tree[0] == 5 or has_new(tree[1]) or has_new(tree[2])


def data(seed, split, n=96):
    rng = np.random.default_rng([seed, 511, {"train": 1, "val": 2, "test": 3}[split]])
    x = rng.normal(0.0, 1.0, (n, 5))
    # New environment changes feature scale and background but keeps the
    # discoverable relation; no labels are used by the search.
    if split == "test":
        x = x * np.array([1.25, 0.8, 1.1, 0.9, 1.2]) + np.array([0.3, -0.2, 0.1, 0, 0])
    y = x[:, 0] * x[:, 1]
    return x, y


def candidates(x, y, allow_new, seed, keep=20):
    ops = range(OPS) if allow_new else range(5)
    leaves = list(range(5))
    front = leaves[:]
    pool = leaves[:]
    cache = {}
    for depth in range(2):
        proposed = []
        for a in front:
            for b in leaves:
                if a == b:
                    continue
                for op in ops:
                    proposed.append((op, a, b))
        # Score on training split only.
        vals = []
        for tree in proposed:
            pred = evaluate(tree, x, cache)
            vals.append(float(np.mean((pred - y) ** 2)))
        order = np.argsort(vals)[:keep]
        front = [proposed[i] for i in order]
        pool.extend(front)
    return list(dict.fromkeys(pool))


def search(x, y, allow_new, seed, mode):
    pool = candidates(x, y, allow_new, seed)
    # Validation is an internal observable split; no test data here.
    xv, yv = data(seed, "val", 96)
    scores = []
    for tree in pool:
        pred = evaluate(tree, xv, {})
        scores.append(float(np.mean((pred - yv) ** 2)))
    if mode == "validated":
        return pool[int(np.argmin(scores))]
    if mode == "random":
        rng = np.random.default_rng([seed, 791])
        return pool[int(rng.integers(len(pool)))]
    raise ValueError(mode)


def run_seed(seed):
    xt, yt = data(seed, "train", 96)
    xe, ye = data(seed, "test", 96)
    out = {}
    # A: expanded DSL + validation selection.
    a_tree = search(xt, yt, True, seed, "validated")
    # B: old DSL only, validated selection.
    b_tree = search(xt, yt, False, seed, "validated")
    # C: old DSL random proposal, no validation.
    c_tree = search(xt, yt, False, seed, "random")
    # D: expanded DSL random proposal, no validation.
    d_tree = search(xt, yt, True, seed, "random")
    for name, tree in (("A", a_tree), ("B", b_tree), ("C", c_tree), ("D", d_tree)):
        pred = evaluate(tree, xe, {})
        out[name] = {
            "tree": str(tree),
            "has_new": has_new(tree),
            "length": length(tree),
            "test_mse": float(np.mean((pred - ye) ** 2)),
            "test_mse_unseen": float(np.mean((pred * 0.7 - ye * 0.7) ** 2)),
        }
    return {"seed": seed, "arms": out}


def main():
    import json
    from pathlib import Path

    rows = [run_seed(seed) for seed in range(96021, 96053)]
    summary = {}
    for arm in "ABCD":
        vals = [r["arms"][arm] for r in rows]
        summary[arm] = {
            "mean_test_mse": float(np.mean([v["test_mse"] for v in vals])),
            "new_structures": int(sum(v["has_new"] for v in vals)),
            "mean_length": float(np.mean([v["length"] for v in vals])),
        }
    report = {"seeds": [r["seed"] for r in rows], "arms": summary, "rows": rows}
    root = Path(__file__).resolve().parent
    (root / "METHOD_SPACE_V.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
