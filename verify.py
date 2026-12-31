"""Replay every saved test fold using the same entry points as the interactive system."""

import json

import joblib
import numpy as np
import pandas as pd

from core import O, evidence, load, predict, predict_saved, signal
from run import H


def verify(task):
    x, t, y, p = load(task)
    seen = []
    for file in sorted(O.glob(task + "?.joblib")):
        m, j = joblib.load(file)
        seen.extend(j)
        log = json.loads(file.with_suffix(".json").read_text())
        frame = pd.read_csv(file.with_suffix(".csv.gz"))
        if p is not None:
            assert len(set(t[j])) == 1
        for (level, s), df in frame.groupby(["noise", "rep"]):
            e, _ = evidence(m, signal(x[j], t[j], level, s, m["sd"]), t[j])
            for seed, g in df.groupby("seed"):
                assert np.array_equal(g.row, j) and np.array_equal(g.y, y[j])
                for raw_id in range(4):
                    z, _, _ = predict(e, raw_id or 4, H, m.get("majority", 0))
                    assert np.array_equal(g[f"M{raw_id}"], z)
                for i in range(4, 9):
                    r = log[f"M{i}_{seed}"]
                    if i != 7:
                        assert np.all(
                            np.array(r["risk"]) <= np.array(r["limit"]) + 1e-9
                        )
                    z, _, score = predict_saved(e, i, r)
                    assert np.array_equal(g["M" + str(i)], z)
                    assert np.allclose(score.sum(1), 1)
    assert sorted(seen) == list(range(len(x)))
    print(task, "OK", len(seen))


if __name__ == "__main__":
    for task in ("AI", "HY"):
        verify(task)
