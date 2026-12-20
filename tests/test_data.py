"""数据完整性、分组与划分测试。"""
import unittest
from pathlib import Path

import numpy as np

from src.data import FEATURE_COLUMNS, group_series, load_adult
from src.run_experiments import make_repeated_split

ROOT = Path(__file__).resolve().parents[1]


class TestData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = load_adult(ROOT / "data" / "raw")

    def test_shape_label_and_no_missing_protected(self):
        self.assertEqual(len(self.df), 48842)
        self.assertGreater(self.df["target"].mean(), 0.2)
        self.assertLess(self.df["target"].mean(), 0.3)
        self.assertTrue(self.df["sex"].notna().all())
        self.assertTrue(self.df["race"].notna().all())
        self.assertEqual(len(FEATURE_COLUMNS), 10)
        self.assertNotIn("sex", FEATURE_COLUMNS)
        self.assertNotIn("race", FEATURE_COLUMNS)
        self.assertNotIn("fnlwgt", FEATURE_COLUMNS)

    def test_groups_cover_all_rows(self):
        for grouping in ["sex", "race2", "age4", "sex_race", "race_raw"]:
            groups = group_series(self.df, grouping)
            self.assertEqual(len(groups), len(self.df))
            self.assertFalse(groups.isna().any())
            self.assertGreaterEqual(groups.nunique(), 2)

    def test_repeated_split_disjoint_and_sizes(self):
        split = make_repeated_split(self.df, 0)
        n = len(self.df)
        for key in ["train", "cal", "test"]:
            self.assertEqual(len(split[key]), len(set(split[key].tolist())))
        self.assertEqual(sum(len(split[k]) for k in split), n)
        self.assertAlmostEqual(len(split["train"]) / n, 0.60, delta=0.01)
        self.assertAlmostEqual(len(split["cal"]) / n, 0.20, delta=0.01)
        self.assertAlmostEqual(len(split["test"]) / n, 0.20, delta=0.01)
        union = np.concatenate([split["train"], split["cal"], split["test"]])
        np.testing.assert_array_equal(np.sort(union), np.arange(n))


if __name__ == "__main__":
    unittest.main()
