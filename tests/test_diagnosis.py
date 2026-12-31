"""无需下载实验数据即可运行的回归检查。"""

import unittest

import numpy as np
import pandas as pd

from core import ROOT, predict, predict_saved
from methods import METHODS, paper_summary
from report import metrics


class PaperResultsTest(unittest.TestCase):
    def test_paper_ids_match_saved_predictions(self):
        self.assertEqual(
            {code: method.column for code, method in METHODS.items()},
            {"M1": "M1", "M2": "M4", "M3": "M5", "M4": "M8"},
        )
        ref = ROOT / "reference"
        summary = pd.read_csv(ref / "summary.csv")
        paper = paper_summary(summary)
        pd.testing.assert_frame_equal(paper, pd.read_csv(ref / "paper_summary.csv"))
        self.assertEqual(len(paper), 2 * 4 * 4)
        self.assertFalse(paper.duplicated(["task", "method", "noise"]).any())
        hydraulic = paper.query("task == 'HY' and noise == 5").set_index("method")
        self.assertEqual(f"{hydraulic.loc['M2', 'Miss']:.2%}", "2.89%")
        self.assertEqual(f"{hydraulic.loc['M4', 'Miss']:.2%}", "0.20%")

    def test_severe_to_normal_excludes_mild_predictions(self):
        y = np.array([0, 1, 2, 2, 2, 2])
        predicted = np.array([0, 1, 2, 2, 1, 0])
        _, _, recall, miss = metrics(y, predicted, 3)
        self.assertEqual(recall, 0.5)
        self.assertEqual(miss, 0.25)


class GateTest(unittest.TestCase):
    def test_local_gate_and_fallback_on_negative_margin(self):
        # 规则边界外，硬门控关闭。局部门控保留部分证据。
        evidence = np.array([[-0.05, 1, 0.6, 0.4, 0.6, 0.4]])
        record = {"p": [0.5, 0.25, 0.5], "fallback": False}
        prediction, gate, scores = predict_saved(evidence, 8, record)
        np.testing.assert_allclose(gate, [0.4])
        np.testing.assert_array_equal(prediction, [1])
        np.testing.assert_allclose(scores.sum(1), 1)
        record["fallback"] = True
        prediction, gate, _ = predict_saved(evidence, 8, record)
        np.testing.assert_array_equal(gate, [0])
        np.testing.assert_array_equal(prediction, [0])

    def test_severity_adjustment_preserves_leakage_mass(self):
        evidence = np.array(
            [
                [-1, 2, 0.1, 0.5, 0.4, 0.1, 0.5, 0.4, -3, -1, -1],
                [-1, 2, 0.6, 0.3, 0.1, 0.6, 0.3, 0.1, -3, -1, -1],
            ]
        )
        labels, _, scores = predict(evidence, 8, [0.5, 0.25, 1.0])
        np.testing.assert_array_equal(labels, [2, 0])
        np.testing.assert_allclose(scores[:, 0], [0.1, 0.6])
        np.testing.assert_allclose(scores[:, 1:].sum(1), [0.9, 0.4])
