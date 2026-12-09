import numpy as np
import pandas as pd

from churn.generate_data import DEMOGRAPHIC_COLS, generate
from churn.modeling import FEATURES, TARGET, xgb_knn_smote
from churn.train import recall_at_top, score, split_out_of_time


def _df():
    return generate(n=1500, seed=1)


def test_dataset_is_imbalanced_with_missing_demographics():
    df = _df()
    assert 0.08 < df[TARGET].mean() < 0.16
    for col in DEMOGRAPHIC_COLS:
        assert 0.13 < df[col].isna().mean() < 0.23
    assert df[[c for c in FEATURES if c not in DEMOGRAPHIC_COLS]].isna().sum().sum() == 0


def test_out_of_time_split_has_no_overlap_in_time():
    train, test = split_out_of_time(_df())
    assert train["observation_month"].max() < test["observation_month"].min()


def test_smote_pipeline_resamples_only_when_fitting():
    df = _df()
    train, test = split_out_of_time(df)
    model = xgb_knn_smote(0).fit(train[FEATURES], train[TARGET])
    assert [name for name, _ in model.steps] == ["impute", "smote", "clf"]
    proba = model.predict_proba(test[FEATURES])[:, 1]
    # predicting must not change the number of rows (SMOTE is skipped at predict time)
    assert len(proba) == len(test)


def test_metrics_helpers():
    y = np.array([1, 0, 0, 1, 0, 0, 0, 0, 0, 0])
    p = np.array([0.9, 0.1, 0.2, 0.15, 0.3, 0.1, 0.2, 0.1, 0.1, 0.05])
    assert recall_at_top(y, p, 0.2) == 0.5  # top 2 scores contain 1 of 2 churners
    s = score(y, p, 0.5)
    assert s["recall"] == 0.5 and s["precision"] == 1.0
