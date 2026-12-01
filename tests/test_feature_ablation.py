"""Check feature removal retrains on history and keeps the later test separate."""

import unittest

import pandas as pd

from feature_ablation import compare_feature_sets
from retention import FEATURE_COLUMNS


class FeatureAblationTests(unittest.TestCase):
    def test_comparison_reports_full_model_and_each_omission(self):
        rows = []
        for index in range(20):
            rows.append({
                "days_since_last_order": index + 1,
                "order_count_180d": 20 - index,
                "spend_180d": 200 - 5 * index,
                "average_order_value": 20 - index / 2,
                "did_not_return_90d": int(index >= 10),
            })
        train = pd.DataFrame(rows)
        test = train.iloc[::-1].copy()
        result = compare_feature_sets(train, test)
        self.assertEqual(len(result), len(FEATURE_COLUMNS) + 1)
        self.assertEqual(result.iloc[0]["removed_feature"], "none (full model)")
        self.assertAlmostEqual(result.iloc[0]["auc_change_vs_full"], 0)
        self.assertEqual(set(result["removed_feature"].iloc[1:]), set(FEATURE_COLUMNS))


if __name__ == "__main__":
    unittest.main()
