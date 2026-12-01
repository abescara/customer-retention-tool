"""Historical decision-support view; run with `streamlit run app.py`."""

from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from evaluation import build_review_export, calibration_summary, capacity_comparison, paired_bootstrap_comparison, ranking_overlap, recency_breakdown, select_priority
from feature_ablation import compare_feature_sets
from modeling import eligible_training_snapshots, fit_risk_model, nonreturn_risk
from retention import CUTOFFS, build_cohort, load_orders
from temporal_validation import evaluate_snapshots, evaluate_unseen_customers


st.set_page_config(page_title="Customer Retention Tool", layout="wide")
st.title("Customer Retention Tool")
st.caption("Historical UK retail data · 180-day purchase history · 90-day return outcome")

source = Path(__file__).parent / "data/raw/online_retail_II.xlsx"
if not source.exists():
    st.error("Download Online Retail II from UCI and put online_retail_II.xlsx in data/raw/.")
    st.stop()


@st.cache_data(show_spinner="Reading and preparing the workbook…")
def get_snapshots(path: str, modified: float) -> pd.DataFrame:
    orders = load_orders(path)
    if CUTOFFS[-1] + pd.Timedelta(days=90) > orders["order_date"].max():
        raise ValueError("The workbook does not cover the full test outcome window.")
    return pd.concat([build_cohort(orders, date) for date in CUTOFFS], ignore_index=True)


@st.cache_data(show_spinner="Checking performance across historical cutoffs…")
def get_temporal_results(path: str, modified: float) -> pd.DataFrame:
    return evaluate_snapshots(get_snapshots(path, modified))


snapshots = get_snapshots(str(source), source.stat().st_mtime)
train = eligible_training_snapshots(snapshots, CUTOFFS[-1])
test = snapshots[snapshots["cutoff"] == CUTOFFS[-1]].copy()

model = fit_risk_model(train)
test["model_risk"] = nonreturn_risk(model, test)

st.info(
    "This is a replay of the September 2011 test period. The 90-day outcomes are "
    "shown only for evaluation; the ranking uses purchase history before September 1."
)
share = st.slider("Share of customers to review", min_value=5, max_value=50, value=20, step=5)
method = st.radio("Ranking method", ["Trained model", "Recency only"], horizontal=True)
score = "model_risk" if method == "Trained model" else "days_since_last_order"
priority = select_priority(test, score, share)

left, middle, right = st.columns(3)
left.metric("Eligible customers", f"{len(test):,}")
middle.metric("Customers to review", f"{len(priority):,}")
right.metric("Historical nonreturn share in selected group", f"{priority['did_not_return_90d'].mean():.1%}")

st.subheader("Model comparison on the later period")
actual = test["did_not_return_90d"]
comparison = pd.DataFrame({
    "Method": ["Recency only", "Trained model"],
    "ROC AUC": [roc_auc_score(actual, test["days_since_last_order"]), roc_auc_score(actual, test["model_risk"])],
    "Average precision": [average_precision_score(actual, test["days_since_last_order"]), average_precision_score(actual, test["model_risk"])],
})
st.dataframe(comparison.style.format({"ROC AUC": "{:.3f}", "Average precision": "{:.3f}"}), hide_index=True)

with st.expander("Which purchase-history inputs help this model?"):
    st.write("Each row retrains the model without one input and scores the same September cohort. A negative AUC change means removing that input weakened ranking in this test. Inputs can share information, so this is not a causal importance measure.")
    st.dataframe(compare_feature_sets(train, test).style.format({
        "roc_auc": "{:.3f}", "average_precision": "{:.3f}",
        "auc_change_vs_full": "{:+.3f}",
    }), hide_index=True)

@st.cache_data(show_spinner="Estimating ranking uncertainty…")
def get_uncertainty(customers: pd.DataFrame) -> pd.DataFrame:
    return paired_bootstrap_comparison(customers)


with st.expander("How uncertain is the September comparison?"):
    st.write("Paired customer resampling estimates a 95% interval for the model minus recency. An interval spanning zero means this sample does not clearly separate the methods on that measure. Repeated snapshots can contain the same customers; this interval only covers the September cohort.")
    st.dataframe(get_uncertainty(test).style.format({"lower_95": "{:+.3f}", "upper_95": "{:+.3f}"}), hide_index=True)

st.subheader("Does the ranking hold across time?")
st.write(
    "Each row tests a later cutoff using only training snapshots whose 90-day outcomes "
    "were already known. Compare methods within the same cutoff; customer populations "
    "can overlap across cutoffs."
)
temporal_results = get_temporal_results(str(source), source.stat().st_mtime)
st.dataframe(temporal_results.style.format({
    "nonreturn_share": "{:.1%}",
    "roc_auc": "{:.3f}",
    "average_precision": "{:.3f}",
    "top_20_nonreturn_share": "{:.1%}",
    "mean_model_probability": "{:.1%}",
    "model_brier": "{:.3f}",
    "training_rate_brier": "{:.3f}",
}), hide_index=True)
st.caption("Probability columns apply only to the trained model. The training-rate Brier score uses a constant probability equal to the earlier cohorts' nonreturn share; lower Brier is better.")

st.subheader("What about customers absent from training snapshots?")
st.write("This September subgroup has no customer ID in any eligible earlier training snapshot. It may still include customers with older purchases outside those snapshots; it is not a first-time-buyer test.")
unseen_results = evaluate_unseen_customers(snapshots, CUTOFFS[-1])
if unseen_results.empty:
    st.info("This subgroup cannot be evaluated because it is empty or has only one observed outcome.")
else:
    st.dataframe(unseen_results.style.format({
        "nonreturn_share": "{:.1%}", "roc_auc": "{:.3f}",
        "average_precision": "{:.3f}", "top_20_nonreturn_share": "{:.1%}",
    }), hide_index=True)

st.subheader("How does recent purchase history relate to nonreturn?")
st.write("These groups describe the September cohort before ranking. They show association between recency and later purchases; they do not show what outreach would change.")
st.dataframe(recency_breakdown(test).style.format({"observed_nonreturn_share": "{:.1%}"}), hide_index=True)

st.subheader("What different review capacities find")
st.write("Nonreturner capture is the share of all nonreturning customers on the review list. The random reference is the expected count from choosing the same number of customers at random; lift compares observed nonreturn share with the cohort average. These are historical selection results, not campaign gains.")
capacity = capacity_comparison(test)
st.dataframe(capacity.style.format({"Selected nonreturn share": "{:.1%}", "Nonreturner capture": "{:.1%}", "Expected nonreturners at random": "{:.1f}", "Lift vs random": "{:.2f}×"}), hide_index=True)

st.subheader("How the selected lists differ")
overlap = ranking_overlap(test, share)
st.write(
    f"At {share}% review capacity, both methods select {overlap['shared_customers']:,} of the same customers. "
    f"The model selects {overlap['model_only_customers']:,} others, including "
    f"{overlap['model_only_nonreturners']:,} historical nonreturners; recency selects "
    f"{overlap['recency_only_customers']:,} others, including "
    f"{overlap['recency_only_nonreturners']:,} historical nonreturners. "
    "These are observed outcomes, not customers saved by outreach."
)

st.subheader("Are the model risk percentages reliable?")
st.write(
    "Predicted risk is compared with the observed nonreturn share in each risk band. "
    "In this September test, the model overestimates nonreturn in every band. "
    "Use scores to rank customers, not as calibrated probabilities."
)
st.caption(f"Brier score: {brier_score_loss(actual, test['model_risk']):.3f} (lower is better; 0 is perfect).")
st.dataframe(calibration_summary(test).style.format({
    "average_predicted_risk": "{:.1%}",
    "observed_nonreturn_share": "{:.1%}",
}), hide_index=True)

st.subheader("Customers for review")
st.write("Review recent order history and spend before deciding whether a customer warrants outreach. The trained-model score is an uncalibrated ranking score; the recency score is days since the last order. Neither proves an offer will change behavior.")
visible = build_review_export(priority, CUTOFFS[-1], method, share)
score_format = "{:.3f}" if method == "Trained model" else "{:.0f}"
st.dataframe(visible.style.format({"spend_180d": "{:,.2f}", "average_order_value": "{:,.2f}", "ranking_score": score_format}), hide_index=True)
st.download_button("Download review list", visible.to_csv(index=False).encode("utf-8"), "customer_review_list.csv", "text/csv")

st.caption("Limits: this historical data has no campaign assignments or contact outcomes. The model does not measure outreach benefit; customers can recur across training snapshots and the later test cohort. Customer ID is a pseudonymous dataset identifier; do not treat this export as a contact list.")
