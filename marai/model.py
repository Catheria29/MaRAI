"""Model construction, persistence and inference."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier

from marai.config import FEATURES, INT_TO_LABEL, MODEL_PATH


def build_model() -> RandomForestClassifier:
    """The single model definition used everywhere in the project."""
    return RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )


def train_model(df: pd.DataFrame) -> RandomForestClassifier:
    """Fit the classifier on a labelled dataframe."""
    model = build_model()
    model.fit(df[FEATURES], df["target"])
    return model


def save_model(
    model: RandomForestClassifier,
    path: str | Path = MODEL_PATH,
    n_training_rows: int | None = None,
) -> Path:
    """Persist the model together with the metadata needed to validate it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    bundle = {
        "model": model,
        "features": list(FEATURES),
        "sklearn_version": sklearn.__version__,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_training_rows": n_training_rows,
    }
    joblib.dump(bundle, path, compress=3)
    return path


def load_bundle(path: str | Path = MODEL_PATH) -> dict:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Model artifact not found at {path}. Run `python -m marai.train` first."
        )

    bundle = joblib.load(path)
    if not isinstance(bundle, dict) or "model" not in bundle:
        raise ValueError(
            f"{path.name} is not a MaRAI bundle. Retrain with `python -m marai.train`."
        )
    if list(bundle.get("features", [])) != FEATURES:
        raise ValueError(
            "Model feature order does not match marai.config.FEATURES. "
            "Retrain with `python -m marai.train`."
        )
    return bundle


def load_model(path: str | Path = MODEL_PATH) -> RandomForestClassifier:
    return load_bundle(path)["model"]


def predict_one(model: RandomForestClassifier, values: dict) -> tuple[int, dict[str, float]]:
    """Predict one patient from a ``{feature: value}`` mapping.

    Returns ``(class_index, {label: probability})``.
    """
    missing = [f for f in FEATURES if f not in values]
    if missing:
        raise ValueError(f"Missing input features: {missing}")

    row = pd.DataFrame([[values[f] for f in FEATURES]], columns=FEATURES)
    proba = model.predict_proba(row)[0]
    classes = [int(c) for c in model.classes_]
    best = classes[proba.argmax()]
    return best, {INT_TO_LABEL[c]: float(p) for c, p in zip(classes, proba)}
