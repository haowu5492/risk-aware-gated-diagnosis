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


def load(task):
    if task == "AI":
        a = pd.read_csv(D / "ai4i2020.csv")
        return (
            a[NUMERIC_COLUMNS].values.astype(float),
            a.Type.values,
            a["Machine failure"].values,
            None,
        )
    z = zipfile.ZipFile(D / "h.zip")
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


def derive(x, t):
    if x.shape[1] == 5:
        return features(pd.DataFrame(x, columns=NUMERIC_COLUMNS).assign(Type=t))
    return np.column_stack(
        [
            v
            for a in parts(x)
            for v in (
                a.mean(1),
                a.std(1),
                a[:, : a.shape[1] // 3].mean(1) - a[:, -a.shape[1] // 3 :].mean(1),
                np.ptp(a, axis=1),
            )
        ]
    ).astype(float)


def fit(x, t, y):
    a = derive(x, t)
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
    a = derive(x, t)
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
    return (
        np.column_stack(
            [
                dist.max(1),
                np.array([c for c, path in m["paths"]])[idx],
                m["b"].predict_proba(a),
                f,
            ]
        ),
        idx,
    )


def predict(e, method, p, majority=0):
    c = (e.shape[1] - 2) // 2
    d = e[:, 0]
    k = e[:, 1].astype(int)
    b = e[:, 2 : 2 + c]
    f = e[:, 2 + c :]
    alpha, w, tau = p
    g = (d > 0).astype(float)
    if method == 5:
        g = 1 / (1 + np.exp(np.clip(-d / w, -50, 50)))
    if method >= 6:
        g = np.clip(0.5 + 0.5 * d / w, 0, 1)
    score = (1 - g[:, None]) * (alpha * b + (1 - alpha) * f) + g[:, None] * np.eye(c)[k]
    if method == 1:
        score = np.eye(c)[np.where(d > 0, k, majority)]
    if method == 2:
        score = b
    if method == 3:
        score = f
    return ((score[:, 1] >= tau).astype(int) if c == 2 else score.argmax(1)), g, score
