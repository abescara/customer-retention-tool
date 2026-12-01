"""Prevent a later cohort from learning labels that are not yet known."""

import unittest

import pandas as pd

from temporal_validation import evaluate_snapshots, evaluate_unseen_customers


class TemporalValidationTests(unittest.TestCase):
    def test_unseen_evaluation_excludes_training_ids(self):
        rows = []
        for cutoff, ids in [("2010-01-01", range(10)), ("2010-04-01", range(8, 18))]:
            for customer_id in ids:
                rows.append({
                    "cutoff": pd.Timestamp(cutoff), "Customer ID": customer_id,
                    "days_since_last_order": customer_id + 1,
                    "order_count_180d": 20 - customer_id,
                    "spend_180d": 200 - customer_id * 5,
                    "average_order_value": 20 - customer_id / 2,
                    "did_not_return_90d": int(customer_id % 2 == 0),
                })
        result = evaluate_unseen_customers(pd.DataFrame(rows), "2010-04-01")
        self.assertEqual(result["unseen_customers"].tolist(), [8, 8])
        self.assertEqual(result["test_customers"].tolist(), [10, 10])
        self.assertEqual(result["method"].tolist(), ["Recency only", "Trained model"])

    def test_only_complete_prior_outcome_windows_enter_training(self):
        dates = pd.to_datetime(["2010-01-01", "2010-03-01", "2010-04-01", "2010-07-01"])
        rows = []
        for date in dates:
            for i in range(10):
                rows.append({
                    "cutoff": date, "Customer ID": i,
                    "days_since_last_order": i + 1,
                    "order_count_180d": 10 - i,
                    "spend_180d": 100 - i * 5,
                    "average_order_value": 20 - i,
                    "did_not_return_90d": int(i >= 5),
                })
        results = evaluate_snapshots(pd.DataFrame(rows))
        april = results.loc[results["test_cutoff"] == "2010-04-01"]
        july = results.loc[results["test_cutoff"] == "2010-07-01"]
        self.assertEqual(set(april["training_snapshots"]), {1})
        self.assertEqual(set(july["training_snapshots"]), {3})
        self.assertEqual(len(results), 4)
        model = results.loc[(results["test_cutoff"] == "2010-07-01") & (results["method"] == "Trained model")].iloc[0]
        recency = results.loc[(results["test_cutoff"] == "2010-07-01") & (results["method"] == "Recency only")].iloc[0]
        self.assertTrue(0 <= model["model_brier"] <= 1)
        self.assertTrue(0 <= model["training_rate_brier"] <= 1)
        self.assertTrue(pd.isna(recency["model_brier"]))


if __name__ == "__main__":
    unittest.main()
