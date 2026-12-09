"""PySpark + Spark SQL feature engineering and cohort summaries.

Runs in Spark local mode here. The same code runs on a cluster by changing the
master and the input path (any path Spark can read). The demo data is only 12,000
rows, so this shows the pattern, not a big-data benchmark.

Outputs
-------
data/subscribers_features.csv   original columns + engineered features (no label leakage)
output/cohort_churn_summary.csv churn rate by plan and tenure band (ready to load into Tableau)
output/monthly_churn_trend.csv  monthly churn with a 3-month moving average (window function)
"""
from __future__ import annotations

import argparse
from pathlib import Path

from pyspark.sql import SparkSession

FEATURE_SQL = """
SELECT *,
       ROUND(sessions_per_week * avg_session_minutes / 60.0, 4)       AS weekly_watch_hours,
       ROUND(support_tickets_90d / (tenure_months / 12.0 + 0.25), 4)  AS tickets_per_tenure_year,
       CASE WHEN days_since_last_login >= 30 THEN 1 ELSE 0 END AS lapsed_30d_flag,
       ROUND(sessions_per_week / devices_count, 4)                    AS sessions_per_device
FROM subscribers
"""

COHORT_SQL = """
SELECT plan_tier,
       CASE WHEN tenure_months <= 6 THEN '0-6'
            WHEN tenure_months <= 24 THEN '7-24'
            ELSE '25+' END                       AS tenure_band,
       COUNT(*)                                  AS users,
       ROUND(AVG(churned_30d), 4)                AS churn_rate,
       ROUND(AVG(sessions_per_week), 2)          AS avg_sessions_per_week,
       ROUND(AVG(days_since_last_login), 1)      AS avg_days_since_login
FROM subscribers
GROUP BY plan_tier,
         CASE WHEN tenure_months <= 6 THEN '0-6'
              WHEN tenure_months <= 24 THEN '7-24'
              ELSE '25+' END
ORDER BY plan_tier, tenure_band
"""

TREND_SQL = """
WITH monthly AS (
    SELECT observation_month,
           COUNT(*)                   AS users,
           SUM(churned_30d)           AS churners
    FROM subscribers
    GROUP BY observation_month
)
SELECT observation_month,
       users,
       churners,
       ROUND(churners * 1.0 / users, 4) AS churn_rate,
       ROUND(AVG(churners * 1.0 / users) OVER (
             ORDER BY observation_month
             ROWS BETWEEN 2 PRECEDING AND CURRENT ROW), 4) AS churn_rate_3m_avg
FROM monthly
ORDER BY observation_month
"""


def get_spark(master: str = "local[2]") -> SparkSession:
    return (SparkSession.builder.master(master).appName("churn-features")
            .config("spark.ui.enabled", "false")
            .config("spark.sql.shuffle.partitions", "4").getOrCreate())


def run(input_path: str = "data/subscribers.csv",
        features_out: str = "data/subscribers_features.csv",
        out_dir: str = "output", master: str = "local[2]") -> dict:
    spark = get_spark(master)
    spark.sparkContext.setLogLevel("ERROR")
    try:
        df = spark.read.csv(input_path, header=True, inferSchema=True)
        df.createOrReplaceTempView("subscribers")

        feats = spark.sql(FEATURE_SQL).orderBy("user_id").toPandas()
        cohort = spark.sql(COHORT_SQL).toPandas()
        trend = spark.sql(TREND_SQL).toPandas()
    finally:
        spark.stop()

    Path(features_out).parent.mkdir(parents=True, exist_ok=True)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    feats.to_csv(features_out, index=False)
    cohort.to_csv(Path(out_dir) / "cohort_churn_summary.csv", index=False)
    trend.to_csv(Path(out_dir) / "monthly_churn_trend.csv", index=False)
    return {"rows": len(feats), "cohorts": len(cohort), "months": len(trend)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="data/subscribers.csv")
    parser.add_argument("--features-out", default="data/subscribers_features.csv")
    parser.add_argument("--out-dir", default="output")
    parser.add_argument("--master", default="local[2]")
    a = parser.parse_args()
    print(run(a.input, a.features_out, a.out_dir, a.master))
