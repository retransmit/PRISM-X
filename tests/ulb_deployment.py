"""A small trained ULB deployment (XGBoost and an isolation forest, with explanation
reference material) in a temporary directory, shared by the service and worker tests."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from prism.data.preprocess import prepare_splits, save_scaler
from prism.evaluation.threshold import tune_threshold
from prism.explain import artifacts
from prism.models import build

PCA_COLUMNS = [f"V{i}" for i in range(1, 29)]
FEATURES = ["Time", *PCA_COLUMNS, "Amount"]


@pytest.fixture(scope="session")
def trained(tmp_path_factory):
    """Train and persist XGBoost + Isolation Forest; return (dir, normal, fraud)."""
    rng = np.random.default_rng(21)
    n, n_fraud = 6_000, 60

    frame = pd.DataFrame(
        {
            **{c: rng.normal(size=n) for c in PCA_COLUMNS},
            "Time": rng.uniform(0, 172_800, size=n),
            "Amount": rng.gamma(2.0, 50.0, size=n),
        }
    )
    labels = np.zeros(n, dtype=int)
    labels[rng.choice(n, size=n_fraud, replace=False)] = 1
    frame["Class"] = labels

    mask = frame["Class"] == 1
    for column in PCA_COLUMNS[:6]:
        frame.loc[mask, column] += rng.normal(7.0, 1.0, size=n_fraud)
    frame.loc[mask, "Amount"] *= 6.0
    frame = frame[["Time", *PCA_COLUMNS, "Amount", "Class"]]

    splits = prepare_splits(frame)
    model_dir = tmp_path_factory.mktemp("models")

    thresholds = {}
    for name in ("isolation_forest", "xgboost"):
        model = build(name, **({"n_estimators": 60} if name == "xgboost" else {}))
        model.fit(splits.X_train, splits.y_train)
        model.save(model_dir)
        thresholds[name] = tune_threshold(splits.y_val, model.risk_score(splits.X_val))

    save_scaler(splits.scaler, model_dir / "scaler.joblib")
    (model_dir / "thresholds.json").write_text(json.dumps(thresholds), encoding="utf-8")
    reference, cases = artifacts.build(frame, splits)
    artifacts.save(reference, cases, model_dir)

    # Raw, unscaled rows; the service applies the scaler itself.
    raw_test = frame.loc[splits.X_test.index]
    fraud_row = raw_test[raw_test["Class"] == 1].iloc[0]
    normal_row = raw_test[raw_test["Class"] == 0].iloc[0]

    def payload(row, txn_id):
        body = {name: float(row[name]) for name in FEATURES}
        body["transaction_id"] = txn_id
        return body

    return (
        model_dir,
        payload(normal_row, "txn-normal"),
        payload(fraud_row, "txn-fraud"),
    )
