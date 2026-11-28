"""Train the MaRAI model and write the metrics that back the README.

Usage:
    python -m marai.train
"""

from __future__ import annotations

import json

from marai.config import METRICS_PATH, MODEL_PATH
from marai.data import load_synthetic
from marai.evaluate import build_metrics, format_report
from marai.model import load_bundle, save_model, train_model


def main() -> None:
    df = load_synthetic()
    model = train_model(df)
    save_model(model, n_training_rows=len(df))

    bundle = load_bundle()
    metrics = build_metrics(bundle)
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(format_report(metrics))
    print(f"\nSaved model  -> {MODEL_PATH.name} ({len(df)} rows)")
    print(f"Saved metrics -> {METRICS_PATH.name}")


if __name__ == "__main__":
    main()
