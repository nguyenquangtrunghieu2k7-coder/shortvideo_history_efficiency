import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from scripts.scientific_dataset import CAP, DAY, reconstruct
from scripts.scientific_policy import PairedBootstrap, common_budget_mix, pareto


class ScientificEvaluationTests(unittest.TestCase):
    def test_history_bounds_and_cap(self):
        target = DAY + CAP + 10
        times = np.r_[target - DAY - 1, target - DAY, np.arange(target-CAP, target), target, target + 1]
        standard = pd.DataFrame({"user_id": 2, "video_id": np.arange(len(times)), "time_ms": times})
        history = pd.DataFrame({
            "user_id": [2, 2], "time_ms": [target, target - CAP],
            "history": [np.arange(2, CAP+2), np.array([0, 1])],
            "history_len": [CAP, 2], "history_available": [1, 1],
        })
        result = reconstruct(history, standard)
        self.assertEqual(result["ordered_mismatch"], 0)
        self.assertEqual(result["events_exactly_at_target_excluded"], 2)
        self.assertEqual(result["events_at_lower_boundary_included_before_cap"], 1)

    def test_paired_weighted_auc_with_ties(self):
        labels = np.array([0, 1, 0, 1, 0, 1])
        scores = np.array([.1, .3, .3, .7, .5, .5])
        users = np.repeat([11, 22, 33], 2)
        bootstrap = PairedBootstrap(labels, users)
        measures = bootstrap.measure(scores)
        for i in (0, 1, 12, 50, 500):
            weights = bootstrap.draws[i, bootstrap.groups]
            self.assertAlmostEqual(measures[i, 0], roc_auc_score(labels, scores, sample_weight=weights))
            self.assertAlmostEqual(measures[i, 1], np.average([1, 1, .5], weights=bootstrap.draws[i]))

    def test_constraint_mix_uses_feasible_validation_intersection(self):
        v = pd.DataFrame({"read_tokens": [0, 40, 100], "bce": [.3, .24, .22]}, index=[0, 50, 100])
        bce, expected, a, b, p = common_budget_mix(v, "read_tokens", 20)
        self.assertEqual((expected, a, b, p), (20, 0, 50, .5))
        self.assertAlmostEqual(bce, .27)
        self.assertIsNone(common_budget_mix(v, "read_tokens", -1))

    def test_pareto_respects_directions_missing_and_equal_points(self):
        d = pd.DataFrame({"cost": [0, 1, 1, 2, np.nan], "quality": [.1, .2, .2, .1, 1]})
        self.assertEqual(pareto(d, "cost", "quality").tolist(), [True, True, True, False, False])
        self.assertEqual(pareto(d, "cost", "quality", maximize=False).tolist(), [True, False, False, False, False])


if __name__ == "__main__":
    unittest.main()
