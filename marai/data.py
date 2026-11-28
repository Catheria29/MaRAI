"""Dataset loading and basic validation."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from marai.config import (
    FEATURES,
    LABEL_TO_INT,
    REAL_SAMPLE_PATH,
    SYNTHETIC_DATA_PATH,
    TARGET_COLUMN,
)

REQUIRED_COLUMNS = FEATURES + [TARGET_COLUMN]


def load_labelled_csv(path: str | Path) -> pd.DataFrame:
    """Load a CSV with the six vitals plus a text ``RiskLevel`` column.

    Returns a copy with an integer ``target`` column added and the raw label kept
    for reference.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    df = pd.read_csv(path)

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path.name} is missing columns: {missing}")

    df = df.copy()
    df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(str).str.strip().str.lower()
    df["target"] = df[TARGET_COLUMN].map(LABEL_TO_INT)

    if df["target"].isna().any():
        bad = sorted(df.loc[df["target"].isna(), TARGET_COLUMN].unique())
        raise ValueError(f"Unknown labels in {path.name}: {bad}")

    if df[FEATURES].isna().any().any():
        raise ValueError(f"{path.name} contains missing values in feature columns")

    return df


def load_synthetic(path: str | Path = SYNTHETIC_DATA_PATH) -> pd.DataFrame:
    """The synthetic dataset the shipped model is trained on."""
    return load_labelled_csv(path)


def load_real_sample(path: str | Path = REAL_SAMPLE_PATH) -> pd.DataFrame:
    """A small real-data sample used only for the external sanity check.

    This is *not* used for training or model selection.
    """
    return load_labelled_csv(path)
