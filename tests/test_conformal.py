"""保形风险控制核心函数的单元测试；不依赖网络或测试集结果。"""
import unittest

import numpy as np

from src.conformal import (
    build_thresholds, crc_threshold, prediction_sets, select_lambda_vector,
    set_metrics, true_label_scores,
)


class TestCRC(unittest.TestCase):
    def test_known_threshold(self):
        scores = np.array([0.1, 0.2, 0.9])
        # lambda=.2: (3/4)*(1/3)+1/4=.5>.4；lambda=.9: 1/4<=.4。
        self.assertAlmostEqual(crc_threshold(scores, 0.4), 0.9)

    def test_infeasible_returns_lambda_max(self):
        scores = np.array([0.0, 0.1, 0.2])
        # 即使 lambda=1，上界也为 1/(n+1)=0.25 > 0.1。
        self.assertEqual(crc_threshold(scores, 0.1), 1.0)

    def test_threshold_is_lowest_feasible_candidate(self):
        rng = np.random.default_rng(7)
        scores = rng.choice([0.0, 0.1, 0.25, 0.3, 0.7, 0.9, 1.0], size=80)
        for alpha in [0.05, 0.1, 0.2, 0.4]:
            threshold = crc_threshold(scores, alpha)
            grid = np.unique(np.r_[0.0, scores, 1.0])
            feasible = []
            for lam in grid:
                bound = (len(scores) / (len(scores) + 1)) * np.mean(scores > lam) + 1 / (len(scores) + 1)
                if bound <= alpha + 1e-12:
                    feasible.append(lam)
            self.assertEqual(threshold, min(feasible))

    def test_dual_risk_respects_both_upper_bounds(self):
        rng = np.random.default_rng(12)
        y = rng.integers(0, 2, size=600)
        p1 = rng.uniform(0.05, 0.95, size=len(y))
        groups = rng.choice(["A", "B", "C"], size=len(y))
        alpha_cov, alpha_pos = 0.10, 0.05
        built = build_thresholds(y, p1, groups, alpha_cov, alpha_pos)
        scores = true_label_scores(y, p1)
        for name in ["GCP", "MCP", "G-DRC", "G-DRCC"]:
            lam = select_lambda_vector(groups, built["methods"][name])
            sets = prediction_sets(p1, lam)
            covered = sets[np.arange(len(y)), y]
            if name == "GCP":
                bound = len(y) / (len(y) + 1) * np.mean(~covered) + 1 / (len(y) + 1)
                self.assertLessEqual(bound, alpha_cov + 1e-10)
            for group in np.unique(groups):
                mask = groups == group
                bound_cov = len(lam[mask]) / (len(lam[mask]) + 1) * np.mean(~covered[mask]) + 1 / (len(lam[mask]) + 1)
                if name == "MCP":
                    self.assertLessEqual(bound_cov, alpha_cov + 1e-10)
                pos_mask = mask & (y == 1)
                bound_pos = len(lam[pos_mask]) / (len(lam[pos_mask]) + 1) * np.mean(~sets[pos_mask, 1]) + 1 / (len(lam[pos_mask]) + 1)
                if name == "G-DRCC":
                    self.assertLessEqual(bound_cov, alpha_cov + 1e-10)
                    self.assertLessEqual(bound_pos, alpha_pos + 1e-10)
                if name == "G-DRC":
                    # 全局保证单独核验。
                    global_cov = np.mean(~covered)
                    global_pos = np.mean(~sets[y == 1, 1])
                    self.assertLessEqual(len(y) / (len(y) + 1) * global_cov + 1 / (len(y) + 1), alpha_cov + 1e-10)
                    self.assertLessEqual(y.sum() / (y.sum() + 1) * global_pos + 1 / (y.sum() + 1), alpha_pos + 1e-10)

    def test_sets_and_metrics(self):
        p1 = np.array([0.2, 0.4, 0.6, 0.8])
        lam = np.full(4, 0.6)
        sets = prediction_sets(p1, lam)
        expected = np.array([[True, False], [True, True], [True, True], [False, True]])
        np.testing.assert_array_equal(sets, expected)
        metrics = set_metrics(
            np.array([0, 1, 1]),
            np.array([[True, False], [True, True], [False, False]]),
        )
        # 样本：负类用集合0，两个正类一个被包含、一个未包含。
        self.assertAlmostEqual(metrics["coverage"], 2 / 3)
        self.assertAlmostEqual(metrics["pos_recall"], 0.5)
        self.assertAlmostEqual(metrics["avg_size"], 1.0)

    def test_missing_group_falls_back_to_one(self):
        built = build_thresholds(
            np.array([0, 1, 1, 0]), np.array([0.1, 0.8, 0.7, 0.2]), np.array(list("AABB")),
        )
        lam = select_lambda_vector(np.array(["A", "new"]), built["methods"]["MCP"])
        self.assertEqual(lam[1], 1.0)


if __name__ == "__main__":
    unittest.main()
