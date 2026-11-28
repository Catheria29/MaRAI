"""Smoke and regression tests for the MaRAI pipeline."""

from __future__ import annotations

import json

from marai.config import FEATURES, METRICS_PATH
from marai.data import load_real_sample, load_synthetic
from marai.evaluate import summarise
from marai.model import load_model, predict_one


def test_datasets_load_with_expected_schema():
    synthetic = load_synthetic()
    real = load_real_sample()

    assert len(synthetic) == 1500
    assert len(real) == 50

    for df in (synthetic, real):
        assert list(df[FEATURES].columns) == FEATURES
        assert set(df["target"].unique()) <= {0, 1, 2}
        assert df[FEATURES].isna().sum().sum() == 0


def test_model_artifact_is_compatible_and_predicts():
    model = load_model()

    assert list(model.feature_names_in_) == FEATURES
    assert len(model.classes_) == 3

    predicted, probabilities = predict_one(
        model,
        {
            "Age": 25,
            "SystolicBP": 120,
            "DiastolicBP": 80,
            "BS": 7.0,
            "BodyTemp": 98.6,
            "HeartRate": 70,
        },
    )

    assert predicted in {0, 1, 2}
    assert set(probabilities) == {"Low risk", "Mid risk", "High risk"}
    assert abs(sum(probabilities.values()) - 1.0) < 1e-6


def test_real_sample_beats_majority_baseline():
    """Guard against silent regressions on the external sanity check.

    Current result is 64% accuracy against a 40% majority baseline. The floor is
    deliberately loose because the sample has only 50 rows.
    """
    model = load_model()
    real = load_real_sample()

    accuracy = (model.predict(real[FEATURES]) == real["target"]).mean()

    assert accuracy >= 0.55


def test_summarise_returns_all_risk_classes():
    summary = summarise([0, 1, 2], [0, 1, 1])

    assert summary["n"] == 3
    assert set(summary["per_class"]) == {"Low risk", "Mid risk", "High risk"}
    assert summary["confusion_matrix"] == [[1, 0, 0], [0, 1, 0], [0, 1, 0]]


def test_metrics_file_matches_the_shipped_model():
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))

    assert metrics["model"]["features"] == FEATURES
    assert metrics["real_sample"]["n"] == 50
    assert 0.0 <= metrics["real_sample"]["accuracy"] <= 1.0
    assert 0.0 <= metrics["synthetic_holdout"]["accuracy"] <= 1.0
