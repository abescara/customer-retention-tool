"""Check capacity selection and measurement on a small known cohort."""

import unittest

import pandas as pd

from evaluation import build_review_export, calibration_summary, capacity_comparison, paired_bootstrap_comparison, ranking_overlap, recency_breakdown, select_priority


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.customers = pd.DataFrame({
            "Customer ID": [4, 3, 2, 1, 5],
            "days_since_last_order": [10, 40, 30, 20, 40],
            "model_risk": [0.9, 0.1, 0.8, 0.2, 0.3],
            "did_not_return_90d": [1, 0, 1, 0, 1],
        })

    def test_selection_uses_capacity_and_stable_tie_break(self):
        selected = select_priority(self.customers, "days_since_last_order", 40)
        self.assertEqual(selected["Customer ID"].tolist(), [3, 5])

    def test_comparison_counts_selected_outcomes(self):
        summary = capacity_comparison(self.customers, shares=(40,))
        model = summary.loc[summary["Method"] == "Trained model"].iloc[0]
        self.assertEqual(model["Customers reviewed"], 2)
        self.assertEqual(model["Nonreturners found"], 2)
        self.assertAlmostEqual(model["Nonreturner capture"], 2 / 3)
        self.assertAlmostEqual(model["Expected nonreturners at random"], 2 * 3 / 5)
        self.assertAlmostEqual(model["Lift vs random"], 1 / (3 / 5))

    def test_capacity_handles_cohort_without_nonreturners(self):
        customers = self.customers.assign(did_not_return_90d=0)
        summary = capacity_comparison(customers, shares=(40,))
        self.assertTrue(summary["Nonreturner capture"].isna().all())
        self.assertTrue(summary["Lift vs random"].isna().all())

    def test_review_share_must_be_in_range(self):
        for share in (0, -1, 101):
            with self.assertRaises(ValueError):
                select_priority(self.customers, "model_risk", share)

    def test_overlap_explains_distinct_review_lists(self):
        overlap = ranking_overlap(self.customers, 40)
        self.assertEqual(overlap, {
            "shared_customers": 0,
            "recency_only_customers": 2,
            "model_only_customers": 2,
            "recency_only_nonreturners": 1,
            "model_only_nonreturners": 2,
        })

    def test_calibration_compares_risks_with_actual_outcomes(self):
        customers = pd.DataFrame({
            "Customer ID": [1, 2, 3, 4],
            "model_risk": [0.10, 0.15, 0.80, 1.0],
            "did_not_return_90d": [0, 1, 1, 1],
        })
        summary = calibration_summary(customers)
        self.assertEqual(summary["customers"].tolist(), [2, 2])
        self.assertAlmostEqual(summary.iloc[0]["average_predicted_risk"], .125)
        self.assertAlmostEqual(summary.iloc[0]["observed_nonreturn_share"], .5)
        self.assertAlmostEqual(summary.iloc[1]["observed_nonreturn_share"], 1)

    def test_calibration_rejects_invalid_probabilities(self):
        customers = pd.DataFrame({
            "Customer ID": [1], "model_risk": [1.2], "did_not_return_90d": [1]
        })
        with self.assertRaises(ValueError):
            calibration_summary(customers)

    def test_recency_breakdown_respects_band_boundaries(self):
        customers = pd.DataFrame({
            "Customer ID": [1, 2, 3, 4, 5],
            "days_since_last_order": [30, 31, 60, 90, 180],
            "did_not_return_90d": [0, 1, 0, 1, 1],
        })
        summary = recency_breakdown(customers)
        self.assertEqual(summary["customers"].tolist(), [1, 2, 1, 1])
        self.assertEqual(summary["observed_nonreturn_share"].tolist(), [0, .5, 1, 1])

    def test_review_export_identifies_method_and_omits_outcomes(self):
        customers = self.customers.assign(
            order_count_180d=[2, 1, 3, 1, 2],
            spend_180d=[40, 20, 60, 10, 30],
            average_order_value=[20, 20, 20, 10, 15],
        )
        priority = select_priority(customers, "model_risk", 40)
        exported = build_review_export(priority, "2011-09-01", "Trained model", 40)
        self.assertEqual(exported["rank"].tolist(), [1, 2])
        self.assertEqual(exported["Customer ID"].tolist(), [4, 2])
        self.assertEqual(exported["cutoff"].unique().tolist(), ["2011-09-01"])
        self.assertEqual(exported["score_unit"].unique().tolist(), ["uncalibrated_probability"])
        self.assertNotIn("did_not_return_90d", exported.columns)

    def test_bootstrap_comparison_is_reproducible(self):
        first = paired_bootstrap_comparison(self.customers, share=40, repeats=30, seed=7)
        second = paired_bootstrap_comparison(self.customers, share=40, repeats=30, seed=7)
        pd.testing.assert_frame_equal(first, second)
        self.assertGreater(first["valid_resamples"].iloc[0], 0)
        self.assertLessEqual(first["valid_resamples"].iloc[0], 30)
        self.assertTrue((first["lower_95"] <= first["upper_95"]).all())

    def test_bootstrap_requires_two_outcomes(self):
        with self.assertRaises(ValueError):
            paired_bootstrap_comparison(self.customers.iloc[[0, 2, 4]])


if __name__ == "__main__":
    unittest.main()
