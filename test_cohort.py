import unittest
import numpy as np
import pandas as pd

from cohort import INPUTS, TARGET, features, partition
from models import log_odds, scores


class CohortTests(unittest.TestCase):
    def setUp(self):
        self.data = pd.DataFrame(np.ones((100, len(INPUTS))), columns=INPUTS)
        self.data["LIMIT_BAL"] = np.repeat(np.arange(1, 51), 2)
        self.data[TARGET] = np.arange(100) % 3 == 0
        self.data["SEX"] = 1
        self.data["ID"] = np.arange(100)

    def test_split_groups_never_overlap(self):
        x = features(self.data)
        folds = partition(x, self.data[TARGET])
        np.testing.assert_array_equal(np.sort(np.concatenate(folds)), np.arange(100))
        groups = [set(x.iloc[idx].LIMIT_BAL) for idx in folds]
        self.assertEqual(sum(map(len, groups)), 50)

    def test_excluded_fields_cannot_change_features(self):
        x = features(self.data)
        self.data[[TARGET, "ID", "SEX"]] = 0
        pd.testing.assert_frame_equal(x, features(self.data))

    def test_derived_features(self):
        self.data.loc[0, ["PAY_0", "PAY_2", "PAY_3"]] = [-2, 0, 4]
        x = features(self.data)
        self.assertEqual(x.late_months[0], 4)
        self.assertEqual(x.max_delay[0], 4)

    def test_invalid_limit(self):
        self.data.loc[0, "LIMIT_BAL"] = 0
        with self.assertRaises(ValueError):
            features(self.data)

    def test_baseline_metrics(self):
        result = scores([0, 0, 0, 1], [.25]*4)
        self.assertEqual(result["roc_auc"], .5)
        self.assertEqual(result["average_precision"], .25)
        self.assertTrue(np.isfinite(log_odds(np.array([0, 1]))).all())
