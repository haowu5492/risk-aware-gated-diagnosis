"""Shared, fold-local sensor and evidence pipeline."""

from pathlib import Path
import zipfile
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from legacy.data import features, NUMERIC_COLUMNS
from legacy.inference import DiscreteBayes, FuzzyInference

ROOT = Path(__file__).resolve().parent
D = ROOT / "data"
O = ROOT / "results"
LEVELS = [0, 1, 3, 5]
channels = ["FS1", "PS1", "EPS1"]
HYDRAULIC_FEATURES = ("均值", "标准差", "分段差", "P95−P05")
HYDRAULIC_PHASE_FEATURES = ("高压段流量", "低压段流量", "低压减高压流量")


def load(task):
    if task == "AI":
        a = pd.read_csv(D / "ai4i2020.csv")
        return (
            a[NUMERIC_COLUMNS].values.astype(float),
            a.Type.values,
            a["Machine failure"].values,
            None,
        )
    if task != "HY":
        raise ValueError(f"Unknown task: {task}")
    with zipfile.ZipFile(D / "h.zip") as z:
        p = np.loadtxt(z.open("profile.txt"), dtype=int)
        assert p.shape == (2205, 5)
        if not (D / "raw.npy").exists():
            a = np.hstack(
                [np.loadtxt(z.open(q + ".txt"), dtype=np.float32) for q in channels]
            )
            assert a.shape == (2205, 12600) and np.isfinite(a).all()
            np.save(D / "raw.npy", a)
    return np.load(D / "raw.npy", mmap_mode="r"), p[:, 0], p[:, 2], p


def parts(x):
    return np.split(x, [600, 6600], axis=1)


def signal(x, t, level, seed, sd):
    if not level:
        return x
    r = np.random.default_rng(seed)
    return np.maximum(
        0, x + r.standard_normal(x.shape, dtype=x.dtype) * sd * (level / 100)
    )


def derive(x, t, mode="windows"):
    if x.shape[1] == 5:
        return features(pd.DataFrame(x, columns=NUMERIC_COLUMNS).assign(Type=t))
    # Aggregate each native sampling rate into the same 60 one-second windows.
    traces = (
        [a.reshape(len(a), 60, -1).mean(2) for a in parts(x)]
        if mode != "raw"
        else parts(x)
    )
    statistics = np.column_stack(
        [
            v
            for a in traces
            for v in (
                a.mean(1),
                a.std(1),
                a[:, : a.shape[1] // 3].mean(1) - a[:, -a.shape[1] // 3 :].mean(1),
                (
                    np.diff(np.percentile(a, [5, 95], axis=1), axis=0)[0]
                    if mode != "raw"
                    else np.ptp(a, axis=1)
                ),
            )
        ]
    ).astype(float)
    if mode == "windows":
        flow_blocks = traces[0].reshape(len(x), 6, 10).mean(2)
        return np.column_stack((statistics, flow_blocks))
    if mode != "phase":
        return statistics
    flow, pressure, _ = traces
    # Rank pressure within each cycle, independent of its absolute pressure offset.
    pressure_order = np.argsort(pressure, axis=1, kind="stable")
    flow_at_low_pressure = np.take_along_axis(
        flow, pressure_order[:, :12], axis=1
    ).mean(1)
    flow_at_high_pressure = np.take_along_axis(
        flow, pressure_order[:, -12:], axis=1
    ).mean(1)
    return np.column_stack(
        (
            statistics,
            flow_at_high_pressure,
            flow_at_low_pressure,
            flow_at_low_pressure - flow_at_high_pressure,
        )
    )


def fit(x, t, y, mode="windows"):
    a = derive(x, t, mode)
    if x.shape[1] == 5:
        return dict(
            sd=x.std(0), scale=a.iloc[:, 1:].std().values, b=DiscreteBayes().fit(a, y)
        )
    sd = np.concatenate(
        [np.full(q.shape[1], q.std(), dtype=np.float32) for q in parts(x)]
    )
    tree = (
        DecisionTreeClassifier(max_depth=3, min_samples_leaf=20, random_state=42)
        .fit(a, y)
        .tree_
    )
    paths = []

    def visit(i, path):
        j = tree.feature[i]
        if j < 0:
            prob = tree.value[i, 0] / tree.value[i, 0].sum()
            if prob.max() >= 0.7 and path:
                paths.append((int(prob.argmax()), path))
        else:
            for child, s in [(tree.children_left[i], -1), (tree.children_right[i], 1)]:
                visit(child, path + [(j, tree.threshold[i], s)])

    visit(0, [])
    assert paths
    return dict(
        feature_mode=mode,
        sd=sd,
        scale=a.std(0).clip(1e-7),
        b=GaussianNB().fit(a, y),
        paths=paths,
        majority=int(np.bincount(y).argmax()),
        q=np.array(
            [np.quantile(a[y == i], [0.05, 0.25, 0.75, 0.95], axis=0) for i in range(3)]
        ),
    )


def evidence(m, x, t, upper=9000):
    mode = m.get("feature_mode", "smooth" if m.get("robust", False) else "raw")
    a = derive(x, t, mode=mode)
    if x.shape[1] == 5:
        temp, speed, power, stress, _ = m["scale"]
        distances = np.column_stack(
            [
                np.minimum((8.6 - a.temp_diff) / temp, (1380 - a.speed) / speed),
                (3500 - a.power) / power,
                (a.power - upper) / power,
                (a.stress - 1) / stress,
            ]
        )
        d = distances.max(1)
        k = np.ones(len(a), int)
        b = m["b"].scores(a)
        f = FuzzyInference().scores(a)
        return np.column_stack([d, k, 1 - b, b, 1 - f, f]), distances.argmax(1)
    q = m["q"]
    f = (
        np.minimum(
            (a[:, None] - q[:, 0]) / (q[:, 1] - q[:, 0] + 1e-9),
            (q[:, 3] - a[:, None]) / (q[:, 3] - q[:, 2] + 1e-9),
        )
        .clip(0, 1)
        .mean(2)
        + 1e-8
    )
    f /= f.sum(1, keepdims=True)
    dist = np.column_stack(
        [
            np.min([s * (a[:, j] - h) / m["scale"][j] for j, h, s in path], axis=0)
            for c, path in m["paths"]
        ]
    )
    idx = dist.argmax(1)
    classes = np.array([c for c, path in m["paths"]])
    by_class = np.column_stack(
        [
            (
                dist[:, classes == c].max(1)
                if np.any(classes == c)
                else np.full(len(a), -1e6)
            )
            for c in range(3)
        ]
    )
    return (
        np.column_stack(
            [dist.max(1), classes[idx], m["b"].predict_proba(a), f, by_class]
        ),
        idx,
    )


def predict(e, method, p, majority=0):
    c = 2 if e.shape[1] == 6 else 3
    d = e[:, 0]
    k = e[:, 1].astype(int)
    b = e[:, 2 : 2 + c]
    f = e[:, 2 + c : 2 + 2 * c]
    alpha, w, tau = p
    g = (d > 0).astype(float)
    if method == 5:
        g = 1 / (1 + np.exp(np.clip(-d / w, -50, 50)))
    if method >= 6:
        g = np.clip(0.5 + 0.5 * d / w, 0, 1)
    auxiliary = alpha * b + (1 - alpha) * f
    score = (1 - g[:, None]) * auxiliary + g[:, None] * np.eye(c)[k]
    if method == 1:
        score = np.eye(c)[np.where(d > 0, k, majority)]
    if method == 2:
        score = b
    if method == 3:
        score = f
    if c == 2:
        return (score[:, 1] >= tau).astype(int), g, score
    label = score.argmax(1)
    if method >= 5:
        # Only reconsider leakage severity where the two rule margins are close.
        # Preserve the original no-leak decision and total leakage score.
        near_boundary = np.clip(1 - np.abs(e[:, 9] - e[:, 10]) / w, 0, 1)
        weight = 3 ** ((2 * tau - 1) * near_boundary)
        total = score[:, 1] + score[:, 2]
        severe = score[:, 2] * weight
        adjust = label > 0
        score[adjust, 2] = (
            total[adjust] * severe[adjust] / (score[adjust, 1] + severe[adjust])
        )
        score[adjust, 1] = total[adjust] - score[adjust, 2]
        label[adjust] = 1 + (score[adjust, 2] > score[adjust, 1])
    return label, g, score


def predict_saved(e, raw_id, record):
    """按搜索记录回放。不可行的候选在搜索时已写入固定参照参数。"""
    return predict(e, 4 if record["fallback"] else raw_id, record["p"])
