"""Check that purchase and outcome rules respect the decision date."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from retention import build_cohort, clean_purchases, load_transactions, make_orders, validate_transactions


class RetentionTests(unittest.TestCase):
    def test_loading_workbook_reports_missing_date_column(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "missing_date.xlsx"
            pd.DataFrame({
                "Invoice": [1], "Quantity": [1], "Price": [2], "Customer ID": [1],
            }).to_excel(path, index=False)
            with self.assertRaisesRegex(ValueError, "Missing required transaction columns: InvoiceDate"):
                load_transactions(path)

    def test_source_validation_reports_missing_fields(self):
        with self.assertRaisesRegex(ValueError, "InvoiceDate.*Price"):
            validate_transactions(pd.DataFrame({
                "Invoice": [1], "Quantity": [1], "Customer ID": [1],
            }))

    def test_source_validation_rejects_unusable_values(self):
        rows = pd.DataFrame({
            "Invoice": [1], "InvoiceDate": [pd.NaT],
            "Quantity": [1], "Price": ["unknown"], "Customer ID": [1],
        })
        with self.assertRaisesRegex(ValueError, "no usable invoice dates"):
            validate_transactions(rows)
        rows["InvoiceDate"] = pd.Timestamp("2011-01-01")
        with self.assertRaisesRegex(ValueError, "Price must contain numeric"):
            validate_transactions(rows)

    def test_cleaning_excludes_unknown_customers_cancellations_and_nonpositive_lines(self):
        rows = pd.DataFrame({
            "Customer ID": [1, None, 1, 1, 1, 1],
            "Invoice": ["A", "B", "C123", "D", "E", "F"],
            "InvoiceDate": pd.to_datetime(["2011-01-01"] * 5 + [None]),
            "Quantity": [2, 1, 1, 0, 1, 1],
            "Price": [3, 3, 3, 3, 0, 3],
        })
        cleaned = clean_purchases(rows)
        self.assertEqual(cleaned["Invoice"].tolist(), ["A"])
        self.assertEqual(cleaned["line_revenue"].tolist(), [6])

    def test_cohort_uses_strict_history_and_future_boundaries(self):
        cutoff = pd.Timestamp("2011-06-01")
        orders = pd.DataFrame({
            "Customer ID": [1, 1, 2, 2, 3, 4],
            "Invoice": ["old", "last", "boundary", "future", "end", "future-only"],
            "order_date": [
                cutoff - pd.Timedelta(days=181),
                cutoff - pd.Timedelta(days=1),
                cutoff - pd.Timedelta(days=180),
                cutoff,
                cutoff + pd.Timedelta(days=90),
                cutoff + pd.Timedelta(days=1),
            ],
            "order_value": [999, 10, 20, 30, 40, 50],
        })
        cohort = build_cohort(orders, cutoff).set_index("Customer ID")
        self.assertEqual(set(cohort.index), {1, 2})
        self.assertEqual(cohort.loc[1, "spend_180d"], 10)
        self.assertEqual(cohort.loc[2, "spend_180d"], 20)
        self.assertEqual(cohort.loc[1, "did_not_return_90d"], 1)
        self.assertEqual(cohort.loc[2, "returned_90d"], 1)

    def test_multiple_lines_make_one_order(self):
        purchases = pd.DataFrame({
            "Customer ID": [1, 1], "Invoice": ["A", "A"],
            "InvoiceDate": pd.to_datetime(["2011-01-01", "2011-01-01"]),
            "line_revenue": [6, 4],
        })
        orders = make_orders(purchases)
        self.assertEqual(len(orders), 1)
        self.assertEqual(orders.iloc[0]["order_value"], 10)


if __name__ == "__main__":
    unittest.main()
