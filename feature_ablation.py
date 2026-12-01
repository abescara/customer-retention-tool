"""Test whether each purchase-history feature helps later-period ranking."""

import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from modeling import fit_risk_model, nonreturn_risk
from retention import FEATURE_COLUMNS


def compare_feature_sets(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Retrain after dropping one feature and score the same untouched test cohort."""
    if train["did_not_return_90d"].nunique() != 2 or test["did_not_return_90d"].nunique() != 2:
        raise ValueError("Training and test cohorts must each contain both outcomes.")
    rows = []
    for removed in [None, *FEATURE_COLUMNS]:
        features = [name for name in FEATURE_COLUMNS if name != removed]
        model = fit_risk_model(train, features)
        scores = nonreturn_risk(model, test, features)
        rows.append({
            "removed_feature": removed or "none (full model)",
            "roc_auc": roc_auc_score(test["did_not_return_90d"], scores),
            "average_precision": average_precision_score(test["did_not_return_90d"], scores),
        })
    result = pd.DataFrame(rows)
    result["auc_change_vs_full"] = result["roc_auc"] - result.iloc[0]["roc_auc"]
    return result
