import numpy as np
import pandas as pd

from churn.generate_data import generate
from churn.modeling import EXTRA_FEATURES
from churn.spark_features import run


def test_spark_features_and_sql_summaries(tmp_path):
    df = generate(n=600, seed=3)
    src = tmp_path / "subs.csv"
    df.to_csv(src, index=False)

    info = run(str(src), str(tmp_path / "feat.csv"), str(tmp_path / "out"))
    feats = pd.read_csv(tmp_path / "feat.csv")

    assert info["rows"] == 600 and len(feats) == 600
    assert set(EXTRA_FEATURES) <= set(feats.columns)
    # the label is untouched and engineered columns come only from other columns
    assert feats["churned_30d"].sum() == df["churned_30d"].sum()
    expected = df.sort_values("user_id")["sessions_per_week"] * df.sort_values("user_id")["avg_session_minutes"] / 60
    assert np.allclose(feats["weekly_watch_hours"], expected.to_numpy(), atol=1e-3)

    cohort = pd.read_csv(tmp_path / "out" / "cohort_churn_summary.csv")
    assert cohort["users"].sum() == 600
    trend = pd.read_csv(tmp_path / "out" / "monthly_churn_trend.csv")
    assert len(trend) == 12 and trend["churn_rate_3m_avg"].notna().all()
