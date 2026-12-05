"""Check the validation decision rule and binary metric counts."""

import sys
from pathlib import Path
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from evaluate import metrics, select_threshold


class EvaluationTest(unittest.TestCase):
    def test_threshold_maximizes_f1_with_declared_ties(self):
        labels = [0, 0, 1, 1]
        scores = [.1, .4, .3, .8]
        self.assertEqual(select_threshold(labels, scores), .3)
        result = metrics(labels, scores, .3)
        self.assertEqual([result[k] for k in ["true_negative", "false_positive", "false_negative", "true_positive"]],
                         [1, 1, 0, 2])
        self.assertEqual(result["sensitivity"], 1)
        self.assertAlmostEqual(result["f1"], .8)

    def test_rejects_invalid_validation_scores(self):
        with self.assertRaises(ValueError):
            select_threshold([0, 1], [np.nan, .8])


if __name__ == "__main__":
    unittest.main()
