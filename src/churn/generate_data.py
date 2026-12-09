"""Generate the SYNTHETIC subscriber dataset shipped in data/subscribers.csv.

No real subscriber data is used. Roughly 12% of users churn within 30 days and
~18% of each demographic column is missing completely at random, to mimic the
imbalance and missingness this pipeline is designed to handle.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
N_USERS = 12000
TARGET_PREVALENCE = 0.12
MISSING_RATE = 0.18
DEMOGRAPHIC_COLS = ["age", "household_size", "income_code"]


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


def generate(n: int = N_USERS, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    month = rng.integers(1, 13, size=n)  # observation month (1-12)
    tenure = rng.integers(1, 61, size=n)
    plan = rng.choice([0, 1, 2], size=n, p=[0.35, 0.45, 0.20])  # basic / standard / premium
    age = np.clip(rng.normal(36, 12, n), 18, 80).round()
    household = rng.choice([1, 2, 3, 4, 5, 6], size=n, p=[0.12, 0.25, 0.25, 0.22, 0.11, 0.05])
    income = rng.choice([1, 2, 3], size=n, p=[0.35, 0.45, 0.20])

    engagement = rng.normal(0, 1, n) - 0.15 * (plan == 0) + 0.1 * (plan == 2)
    sessions = np.clip(np.exp(1.2 + 0.45 * engagement + rng.normal(0, 0.25, n)), 0, 40)
    session_min = np.clip(np.exp(3.2 + 0.25 * engagement + rng.normal(0, 0.3, n)), 3, 240)
    days_since = np.clip(np.exp(1.6 - 0.55 * engagement + rng.normal(0, 0.6, n)), 0, 90)
    devices = np.clip(np.round(1 + 1.2 * rng.random(n) + 0.3 * engagement), 1, 6)
    genres = np.clip(np.round(5 + 2 * engagement + rng.normal(0, 1.5, n)), 1, 20)
    weekend = np.clip(0.35 + 0.05 * rng.normal(0, 1, n) + 0.03 * engagement, 0, 1)
    tickets = rng.poisson(np.clip(0.4 - 0.1 * engagement + 0.15 * (plan == 0), 0.05, None))
    pay_fail = rng.binomial(2, np.clip(0.05 + 0.03 * (plan == 0), 0, 1))

    logit_core = (
        1.8 * (days_since / 30)
        - 1.0 * engagement
        - 0.012 * tenure
        + 0.5 * tickets
        + 1.0 * pay_fail
        + 0.02 * (36 - age).clip(-10, 20)
        + rng.normal(0, 0.4, n)
    )
    lo, hi = -15.0, 5.0
    for _ in range(60):  # calibrate intercept to the target churn prevalence
        mid = (lo + hi) / 2
        if _sigmoid(logit_core + mid).mean() > TARGET_PREVALENCE:
            hi = mid
        else:
            lo = mid
    churn = (rng.random(n) < _sigmoid(logit_core + (lo + hi) / 2)).astype(int)

    df = pd.DataFrame(
        {
            "user_id": [f"U{i:05d}" for i in range(n)],
            "observation_month": month,
            "tenure_months": tenure,
            "plan_tier": plan,
            "sessions_per_week": sessions.round(2),
            "avg_session_minutes": session_min.round(1),
            "days_since_last_login": days_since.round(0),
            "devices_count": devices,
            "genres_watched": genres,
            "weekend_usage_share": weekend.round(3),
            "support_tickets_90d": tickets,
            "payment_failures_90d": pay_fail,
            "age": age,
            "household_size": household,
            "income_code": income,
            "churned_30d": churn,
        }
    )
    for col in DEMOGRAPHIC_COLS:
        df.loc[rng.random(n) < MISSING_RATE, col] = np.nan
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="data/subscribers.csv")
    args = parser.parse_args()
    data = generate()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(args.out, index=False)
    print(f"rows={len(data)} churn_rate={data['churned_30d'].mean():.3f}")
