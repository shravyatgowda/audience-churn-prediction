.PHONY: install data spark train train-engineered test

install:
	pip install -r requirements.txt

data:
	PYTHONPATH=src python -m churn.generate_data

# PySpark / Spark SQL: engineered features + cohort and trend tables (needs Java 8/11/17/21)
spark:
	PYTHONPATH=src python -m churn.spark_features

train:
	PYTHONPATH=src python -m churn.train

train-engineered:
	PYTHONPATH=src python -m churn.train --data data/subscribers_features.csv --out-dir output/with_engineered_features

test:
	python -m pytest -q
