"""Evaluation helpers and a CLI report.

The important distinction in this project is:

* ``synthetic_holdout`` - a 20% split of the synthetic data, with a benchmark
  model fitted only on the other 80%. It is close to 100% because the generated
  classes are almost linearly separable. This number says nothing about
  clinical usefulness.
* ``real_sample`` - 50 rows from the public UCI Maternal Health Risk dataset,
  never used for training or model selection. This is the honest sanity check,
  and it is much lower.
"""

from __future__ import annotations

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split

from marai.config import FEATURES, INT_TO_LABEL, METRICS_PATH
from marai.data import load_real_sample, load_synthetic
from marai.model import build_model, load_bundle

LABELS = [0, 1, 2]
RISK_ORDER = [INT_TO_LABEL[label] for label in LABELS]


def summarise(y_true, y_pred) -> dict:
    """Return accuracy, macro F1 and per-class metrics for the three risk levels."""
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, zero_division=0
    )
    per_class = {
        INT_TO_LABEL[label]: {
            "precision": round(float(precision[i]), 4),
            "recall": round(float(recall[i]), 4),
            "f1": round(float(f1[i]), 4),
            "support": int(support[i]),
        }
        for i, label in enumerate(LABELS)
    }
    return {
        "n": int(len(y_true)),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", labels=LABELS)), 4),
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=LABELS).tolist(),
    }


def majority_baseline_accuracy(y_true) -> float:
    """Accuracy of always predicting the most frequent class."""
    return round(float(pd.Series(y_true).value_counts(normalize=True).max()), 4)


def synthetic_holdout_metrics(df: pd.DataFrame | None = None) -> dict:
    """Train on 80% of the synthetic data and evaluate on the held-out 20%.

    A separate benchmark model is used so that the reported score cannot come
    from a model that already saw the test rows.
    """
    df = load_synthetic() if df is None else df
    X_train, X_test, y_train, y_test = train_test_split(
        df[FEATURES], df["target"], test_size=0.2, random_state=42, stratify=df["target"]
    )
    benchmark = build_model()
    benchmark.fit(X_train, y_train)
    return summarise(y_test, benchmark.predict(X_test))


def real_sample_metrics(model, df: pd.DataFrame | None = None) -> dict:
    """Evaluate a trained model on the external real-data sample."""
    df = load_real_sample() if df is None else df
    return summarise(df["target"], model.predict(df[FEATURES]))


def build_metrics(bundle: dict) -> dict:
    model = bundle["model"]
    real = load_real_sample()

    return {
        "model": {
            "type": type(model).__name__,
            "sklearn_version": bundle.get("sklearn_version"),
            "trained_at_utc": bundle.get("trained_at_utc"),
            "n_training_rows": bundle.get("n_training_rows"),
            "features": list(FEATURES),
        },
        "synthetic_holdout": synthetic_holdout_metrics(),
        "real_sample": real_sample_metrics(model, real),
        "real_majority_baseline_accuracy": majority_baseline_accuracy(real["target"]),
        "note": (
            "synthetic_holdout is near-perfect by construction: the generated classes "
            "are almost linearly separable. It is not evidence of clinical utility. "
            "real_sample (n=50) is the external sanity check."
        ),
    }


def format_report(metrics: dict) -> str:
    lines = []
    for key in ("synthetic_holdout", "real_sample"):
        block = metrics[key]
        lines.append(
            f"{key} (n={block['n']}): accuracy={block['accuracy']:.3f}, "
            f"macro F1={block['macro_f1']:.3f}"
        )
        for label in RISK_ORDER:
            row = block["per_class"][label]
            lines.append(
                f"  {label:<10} precision={row['precision']:.2f} "
                f"recall={row['recall']:.2f} f1={row['f1']:.2f} support={row['support']}"
            )
        lines.append(f"  confusion matrix (rows=true, cols=pred): {block['confusion_matrix']}")
        lines.append("")
    lines.append(
        "real majority-class baseline accuracy: "
        f"{metrics['real_majority_baseline_accuracy']:.3f}"
    )
    lines.append(f"\nFull metrics: {METRICS_PATH.name} (written by `python -m marai.train`)")
    return "\n".join(lines)


def main() -> None:
    bundle = load_bundle()
    print(format_report(build_metrics(bundle)))


if __name__ == "__main__":
    main()
