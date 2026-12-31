"""嵌套交叉验证、风险约束选参和留出集预测。"""

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from numba import njit
from sklearn.model_selection import (
    StratifiedKFold,
    LeaveOneGroupOut,
    StratifiedGroupKFold,
)

from core import LEVELS, O, evidence, fit, load, predict, predict_saved, signal


@njit(cache=True)
def evaluate(e, y, groups, method, p, c):
    a, w, t = p
    cm = np.zeros((10, c, c))
    for i in range(len(y)):
        d = e[i, 0]
        rule = int(e[i, 1])
        g = 1.0 if d > 0 else 0.0
        if method == 5:
            g = 1 / (1 + np.exp(-d / w))
        if method >= 6:
            g = max(0.0, min(1.0, 0.5 + 0.5 * d / w))
        best = -1.0
        k = 0
        mild = 0.0
        for j in range(c):
            auxiliary = a * e[i, 2 + j] + (1 - a) * e[i, 2 + c + j]
            s = (1 - g) * auxiliary + g * (j == rule)
            if j == 1:
                mild = s
            if c == 2:
                if j == 1:
                    k = int(s >= t)
            elif s > best:
                k, best = j, s
        if c == 3 and method >= 5 and k > 0:
            near_boundary = max(0.0, 1 - abs(e[i, 9] - e[i, 10]) / w)
            k = 2 if s * 3 ** ((2 * t - 1) * near_boundary) > mild else 1
        cm[groups[i], y[i], k] += 1
    out = np.empty((10, 3))
    for i in range(10):
        h = cm[i]
        v = 0.0
        for j in range(c):
            if c == 3 or j == 1:
                v += 2 * h[j, j] / max(1.0, h[j].sum() + h[:, j].sum())
        out[i, 0] = v / (3 if c == 3 else 1)
        out[i, 1] = 1 - h[-1, -1] / h[-1].sum()
        out[i, 2] = h[-1, 0] / h[-1].sum() if c == 3 else 0.0
    return out


def stats(data, method, p, c):
    # Clean data have one repeat, each of the three noisy levels has three.
    h = evaluate(*data, method, p, c)
    avg = (h[0] + h[1:].reshape(3, 3, 3).mean(1).sum(0)) / 4
    return avg[0], np.r_[avg[1:], h[-3:, 1:].mean(0)]


H = np.array([0.5, 0.25, 0.5])


def search(data, method, c, seed, lim, tune_severity=True):
    start = time.time()
    rng = np.random.default_rng(seed)
    low = np.array([0, 0.02, 0.1])
    high = np.array([1.0, 1.0, 0.9])
    if c == 3 and (not tune_severity or method == 4):
        low[2] = high[2] = 0.5
    elif c == 3:
        low[2], high[2] = 0.0, 1.0
    if method == 4:
        low[1] = high[1] = 0.25
    pop = [H.copy()] + list(rng.uniform(low, high, (19, 3)))
    hist = []
    pool = []
    seen = set()
    for gen in range(10):
        for p in pop:
            if tuple(p) in seen:
                p = rng.uniform(low, high)
            seen.add(tuple(p))
            f, r = stats(data, method, p, c)
            penalty = 0.0 if method == 7 else np.maximum(0, r - lim - 1e-10).sum()
            pool.append((penalty, -f, p, r))
        pool.sort(key=lambda z: z[:2])
        hist.append([-pool[0][1], pool[0][0]])
        pop = []
        for i in range(20):
            if method == 6:
                p = rng.uniform(low, high)
            else:
                u, v = [
                    pool[rng.integers(0, min(40, len(pool)), 3).min()][2]
                    for _ in range(2)
                ]
                mix = rng.random(3)
                p = np.clip(
                    u * mix
                    + v * (1 - mix)
                    + (rng.random(3) < 0.35) * rng.normal(0, 0.14, 3) * (high - low),
                    low,
                    high,
                )
            pop.append(p)
    pen, nf, p, r = pool[0]
    fallback = bool(pen > 0)
    if fallback:
        p = H
        f, r = stats(data, 4, H, c)
        nf = -f
    return dict(
        p=p.tolist(),
        fallback=fallback,
        val=-nf,
        risk=r.tolist(),
        limit=lim.tolist(),
        history=hist,
        seconds=time.time() - start,
    )


def split(task, y, t, inner=False, blocks=None):
    if task == "AI":
        return StratifiedKFold(3 if inner else 5, shuffle=True, random_state=42).split(
            t, y
        )
    if inner and blocks is not None:
        return StratifiedGroupKFold(3, shuffle=True, random_state=42).split(
            t, y, blocks
        )
    return LeaveOneGroupOut().split(t, y, t)


def batch(x, t, y, i, j, reps, seed, mode="windows"):
    assert not np.intersect1d(i, j).size and set(y[i]) == set(y[j]) == set(y)
    m = fit(x[i], t[i], y[i], mode)
    xx = x[j]
    batch = []
    for level in LEVELS:
        for s in range(reps if level else 1):
            a = signal(xx, t[j], level, seed + s, m["sd"])
            e, _ = evidence(m, a, t[j])
            assert np.isfinite(e).all()
            batch.append((level, seed + s, e))
    return m, batch


def run(
    task, mode="windows", tune_severity=True, output=O, test_seed=500, group_inner=True
):
    output.mkdir(parents=True, exist_ok=True)
    x, t, y, profile = load(task)
    if task == "HY" and group_inner:
        # Different levels of the controlled faults can persist for many adjacent cycles.
        groups = np.r_[0, np.cumsum(np.any(np.diff(profile[:, :4], axis=0), axis=1))]
    else:
        groups = None
    c = len(set(y))
    print(task, x.shape, np.bincount(y), flush=True)
    for fold, (tr, te) in enumerate(split(task, y, t)):
        tag = task + str(fold)
        chunks = []
        inner_groups = groups[tr] if groups is not None else None
        for z, (u, v) in enumerate(split(task, y[tr], t[tr], True, inner_groups)):
            m, blocks = batch(x, t, y, tr[u], tr[v], 3, 100 + z * 10, mode)
            for g, (_, _, e) in enumerate(blocks):
                chunks.append((e, y[tr[v]], np.full(len(v), g)))
        data = tuple(np.ascontiguousarray(np.concatenate(q)) for q in zip(*chunks))
        lim = stats(data, 4, H, c)[1]
        records = {}
        for method in range(4, 9):
            for seed in (42, 43, 44):
                records[f"M{method}_{seed}"] = search(
                    data, method, c, seed, lim, tune_severity
                )
        model, blocks = batch(x, t, y, tr, te, 5, test_seed, mode)
        joblib.dump((model, te), output / (tag + ".joblib"))
        (output / (tag + ".json")).write_text(json.dumps(records))
        rows = []
        for level, s, e in blocks:
            for seed in (42, 43, 44):
                tab = pd.DataFrame(
                    dict(
                        task=task,
                        fold=fold,
                        row=te,
                        noise=level,
                        rep=s,
                        seed=seed,
                        y=y[te],
                    )
                )
                for method in range(9):
                    if method >= 4:
                        record = records[f"M{method}_{seed}"]
                        labels, _, _ = predict_saved(e, method, record)
                    else:
                        # M0 uses the fixed hard gate. M1–M3 are untuned baselines.
                        labels, _, _ = predict(
                            e, method or 4, H, model.get("majority", 0)
                        )
                    tab[f"M{method}"] = labels
                rows.append(tab)
        pd.concat(rows).to_csv(output / (tag + ".csv.gz"), index=False)
        print(
            tag,
            "coverage",
            np.mean(blocks[0][2][:, 0] > 0),
            "fallback",
            sum(q["fallback"] for q in records.values()),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tasks", nargs="*")
    parser.add_argument(
        "--hydraulic-features",
        choices=["raw", "smooth", "phase", "windows"],
        default="windows",
    )
    parser.add_argument("--fixed-severity", action="store_true")
    parser.add_argument("--leave-cooler-inner", action="store_true")
    parser.add_argument("--output", type=Path, default=O)
    parser.add_argument("--test-seed", type=int, default=500)
    options = parser.parse_args()
    for task in options.tasks or ["AI", "HY"]:
        if task not in {"AI", "HY"}:
            parser.error(f"Unknown task: {task}")
        run(
            task,
            options.hydraulic_features,
            not options.fixed_severity,
            options.output,
            options.test_seed,
            not options.leave_cooler_inner,
        )
