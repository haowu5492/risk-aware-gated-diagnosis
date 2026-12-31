"""汇总各折预测，同时导出原始编号和论文展示编号。"""

import json

import joblib
import numpy as np
import pandas as pd

from core import O, evidence, load, predict_saved
from methods import paper_summary


def metrics(y, z, c):
    a = np.bincount(y * c + z, minlength=c * c).reshape(c, c)
    f = 2 * a.diagonal() / (a.sum(0) + a.sum(1)).clip(1)
    return [
        f[-1] if c == 2 else f.mean(),
        a.trace() / a.sum(),
        a[-1, -1] / a[-1].sum(),
        a[-1, 0] / a[-1].sum(),
    ]


def report():
    rows = []
    shift = []
    logs = []
    for path in sorted(O.glob("???.csv.gz")):
        tag = path.name[:3]
        task = tag[:2]
        c = 2 if task == "AI" else 3
        df = pd.read_csv(path)
        rec = json.loads((O / (tag + ".json")).read_text())
        for key, v in rec.items():
            logs.append(
                [
                    task,
                    tag,
                    key[:2],
                    key[-2:],
                    *v["p"],
                    v["val"],
                    v["fallback"],
                    v["seconds"],
                    *v["risk"],
                    *v["limit"],
                ]
            )
        for (level, s, k), g in df.groupby(["noise", "rep", "seed"]):
            for i in range(9):
                rows.append(
                    [
                        task,
                        tag,
                        level,
                        s,
                        k,
                        "M" + str(i),
                        *metrics(g.y.values, g["M" + str(i)].values, c),
                    ]
                )
        if c == 2:
            m, j = joblib.load(O / (tag + ".joblib"))
            x, t, y, _ = load(task)
            for offset in [-5, -2, 0, 2, 5]:
                e, _ = evidence(m, x[j], t[j], 9000 * (1 + offset / 100))
                for k, v in rec.items():
                    z = predict_saved(e, int(k[1]), v)[0]
                    shift.append([tag, offset, k[:2], k[-2:], *metrics(y[j], z, 2)])
    cols = ["F1", "Acc", "Recall", "Miss"]
    a = pd.DataFrame(
        rows, columns=["task", "fold", "noise", "rep", "seed", "method"] + cols
    )
    a.to_csv(O / "metrics.csv", index=False)
    log = pd.DataFrame(
        logs,
        columns="task fold method seed alpha w tau val fallback seconds r1 r2 r3 r4 h1 h2 h3 h4".split(),
    )
    log.to_csv(O / "search.csv", index=False)
    pd.DataFrame(shift, columns=["fold", "offset", "method", "seed"] + cols).to_csv(
        O / "offset.csv", index=False
    )
    b = a.groupby(["task", "method", "noise"])[cols].mean()
    b.to_csv(O / "summary.csv")
    paper_summary(b.reset_index()).to_csv(O / "paper_summary.csv", index=False)
    print(b.F1.unstack().round(4))
    print(b.groupby(level=[0, 1]).mean().round(4))


if __name__ == "__main__":
    report()
