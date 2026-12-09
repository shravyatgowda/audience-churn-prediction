"""Model definitions. Imputation and SMOTE live INSIDE the pipeline, so under
cross-validation both are fitted on the training folds only (no leakage)."""
from __future__ import annotations

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

FEATURES = [
    "tenure_months", "plan_tier", "sessions_per_week", "avg_session_minutes",
    "days_since_last_login", "devices_count", "genres_watched", "weekend_usage_share",
    "support_tickets_90d", "payment_failures_90d", "age", "household_size", "income_code",
]
# Engineered by src/churn/spark_features.py (none of them uses the label)
EXTRA_FEATURES = ["weekly_watch_hours", "tickets_per_tenure_year",
                  "lapsed_30d_flag", "sessions_per_device"]
TARGET = "churned_30d"


def _xgb(seed: int) -> XGBClassifier:
    return XGBClassifier(
        n_estimators=250, max_depth=4, learning_rate=0.06, subsample=0.9,
        colsample_bytree=0.9, eval_metric="logloss", n_jobs=2, random_state=seed,
    )


def baseline_logreg(seed: int = 0) -> Pipeline:
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, random_state=seed)),
    ])


def xgb_knn(seed: int = 0) -> Pipeline:
    return Pipeline([("impute", KNNImputer(n_neighbors=5)), ("clf", _xgb(seed))])


def xgb_knn_smote(seed: int = 0) -> Pipeline:
    return Pipeline([
        ("impute", KNNImputer(n_neighbors=5)),
        ("smote", SMOTE(random_state=seed)),
        ("clf", _xgb(seed)),
    ])


MODELS = {
    "logreg_baseline": baseline_logreg,
    "xgb_knn_impute": xgb_knn,
    "xgb_knn_impute_smote": xgb_knn_smote,
}
