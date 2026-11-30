"""Capacity-based comparison of customer risk rankings."""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def select_priority(customers: pd.DataFrame, score: str, share: int) -> pd.DataFrame:
    """Select the highest scores with a stable customer-ID tie break."""
    if not 0 < share <= 100:
        raise ValueError("Review share must be above 0 and at most 100 percent.")
    count = int(np.ceil(len(customers) * share / 100))
    return customers.sort_values(
        [score, "Customer ID"], ascending=[False, True], kind="stable"
    ).head(count).copy()


def capacity_comparison(customers: pd.DataFrame, shares=(10, 20, 30)) -> pd.DataFrame:
    """Compare observed nonreturn among selected customers on the test cohort."""
    total_nonreturn = int(customers["did_not_return_90d"].sum())
    base_rate = customers["did_not_return_90d"].mean()
    rows = []
    for share in shares:
        for method, score in [("Recency only", "days_since_last_order"), ("Trained model", "model_risk")]:
            selected = select_priority(customers, score, share)
            nonreturn = int(selected["did_not_return_90d"].sum())
            rows.append({
                "Review share": f"{share}%",
                "Method": method,
                "Customers reviewed": len(selected),
                "Nonreturners found": nonreturn,
                "Selected nonreturn share": nonreturn / len(selected) if len(selected) else np.nan,
                "Nonreturner capture": nonreturn / total_nonreturn if total_nonreturn else np.nan,
                "Expected nonreturners at random": len(selected) * base_rate,
                "Lift vs random": (nonreturn / len(selected)) / base_rate if len(selected) and base_rate else np.nan,
            })
    return pd.DataFrame(rows)


def ranking_overlap(customers: pd.DataFrame, share: int) -> dict[str, int]:
    """Count review-list agreement and nonreturners unique to each method."""
    recency = select_priority(customers, "days_since_last_order", share).set_index("Customer ID")
    model = select_priority(customers, "model_risk", share).set_index("Customer ID")
    common = recency.index.intersection(model.index)
    recency_only = recency.loc[recency.index.difference(common)]
    model_only = model.loc[model.index.difference(common)]
    return {
        "shared_customers": len(common),
        "recency_only_customers": len(recency_only),
        "model_only_customers": len(model_only),
        "recency_only_nonreturners": int(recency_only["did_not_return_90d"].sum()),
        "model_only_nonreturners": int(model_only["did_not_return_90d"].sum()),
    }


def calibration_summary(customers: pd.DataFrame) -> pd.DataFrame:
    """Compare predicted nonreturn risk with observed rates in 20-point bands."""
    risk = customers["model_risk"]
    if risk.isna().any() or not risk.between(0, 1).all():
        raise ValueError("Model risk must contain probabilities between 0 and 1.")
    bands = np.minimum((risk * 5).astype(int), 4)
    labelled = customers.assign(risk_band=bands.map(
        {i: f"{i * 20}–{(i + 1) * 20}%" for i in range(5)}
    ))
    return labelled.groupby("risk_band", sort=True, observed=True).agg(
        customers=("Customer ID", "size"),
        average_predicted_risk=("model_risk", "mean"),
        observed_nonreturn_share=("did_not_return_90d", "mean"),
    ).reset_index()


def recency_breakdown(customers: pd.DataFrame) -> pd.DataFrame:
    """Describe observed nonreturn by days since the last order."""
    bands = pd.cut(
        customers["days_since_last_order"],
        bins=[-1, 30, 60, 90, 180],
        labels=["0–30 days", "31–60 days", "61–90 days", "91–180 days"],
    )
    if bands.isna().any():
        raise ValueError("Recency must be between 0 and 180 days in this cohort.")
    return customers.assign(recency_band=bands).groupby(
        "recency_band", observed=True
    ).agg(
        customers=("Customer ID", "size"),
        observed_nonreturn_share=("did_not_return_90d", "mean"),
    ).reset_index()


def build_review_export(priority: pd.DataFrame, cutoff: str | pd.Timestamp, method: str, share: int) -> pd.DataFrame:
    """Make a self-describing historical review list without outcome labels."""
    scores = {"Trained model": ("model_risk", "uncalibrated_probability"), "Recency only": ("days_since_last_order", "days")}
    if method not in scores:
        raise ValueError(f"Unknown ranking method: {method}")
    score, unit = scores[method]
    visible = priority[[
        "Customer ID", "days_since_last_order", "order_count_180d",
        "spend_180d", "average_order_value",
    ]].copy()
    visible["Customer ID"] = visible["Customer ID"].astype(int)
    visible.insert(0, "cutoff", pd.Timestamp(cutoff).date().isoformat())
    visible.insert(1, "ranking_method", method)
    visible.insert(2, "review_capacity_pct", share)
    visible.insert(3, "rank", np.arange(1, len(visible) + 1))
    visible["ranking_score"] = priority[score].to_numpy()
    visible["score_unit"] = unit
    return visible.reset_index(drop=True)


def paired_bootstrap_comparison(customers: pd.DataFrame, share: int = 20, repeats: int = 400, seed: int = 42) -> pd.DataFrame:
    """Estimate uncertainty in model minus recency on the same test customers."""
    if repeats < 1 or customers["did_not_return_90d"].nunique() != 2:
        raise ValueError("Use at least one resample and a test cohort with both outcomes.")
    random = np.random.default_rng(seed)
    auc_differences = []
    shortlist_differences = []
    for _ in range(repeats):
        sample = customers.iloc[random.integers(0, len(customers), len(customers))]
        actual = sample["did_not_return_90d"]
        if actual.nunique() != 2:
            continue
        auc_differences.append(
            roc_auc_score(actual, sample["model_risk"])
            - roc_auc_score(actual, sample["days_since_last_order"])
        )
        model_list = select_priority(sample, "model_risk", share)
        recency_list = select_priority(sample, "days_since_last_order", share)
        shortlist_differences.append(
            model_list["did_not_return_90d"].mean()
            - recency_list["did_not_return_90d"].mean()
        )
    if not auc_differences:
        raise ValueError("Resamples did not contain both outcomes; use a larger cohort.")
    rows = []
    for metric, values in [
        ("ROC AUC difference", auc_differences),
        (f"Top {share}% nonreturn-share difference", shortlist_differences),
    ]:
        low, high = np.quantile(values, [0.025, 0.975])
        rows.append({"metric": metric, "lower_95": low, "upper_95": high, "valid_resamples": len(values)})
    return pd.DataFrame(rows)
