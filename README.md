# MaRAI: Maternal Health Risk Demo

[![CI](https://github.com/Catheria29/MaRAI/actions/workflows/ci.yml/badge.svg)](https://github.com/Catheria29/MaRAI/actions/workflows/ci.yml)

A Streamlit demo that estimates a maternal health risk category (low / mid / high)
from six routine vitals: age, systolic and diastolic blood pressure, blood sugar,
body temperature and heart rate.

> **Research demo only.** This is not a medical device, has not been clinically
> validated, and must not be used for diagnosis, triage or treatment decisions.
> The model is trained on **synthetic** data. Always consult a qualified
> healthcare professional.

**Live demo:** <https://maraihealth.streamlit.app>

---

## Results — read this first

| Evaluation | n | Accuracy | Macro F1 |
|---|---|---|---|
| Synthetic hold-out (benchmark model) | 300 | 1.00 | 1.00 |
| **Real UCI sample (shipped model)** | **50** | **0.64** | **0.60** |
| Majority-class baseline on the real sample | 50 | 0.40 | — |

Per-class results on the real sample:

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Low risk | 0.65 | **1.00** | 0.78 | 20 |
| Mid risk | 0.36 | **0.27** | 0.31 | 15 |
| High risk | 1.00 | **0.53** | 0.70 | 15 |

Two things must be said plainly:

1. **The ~100% synthetic score is not an achievement.** The synthetic classes are
   almost linearly separable (systolic pressure and blood sugar barely overlap
   between risk levels), so any reasonable model learns two thresholds and scores
   ~100%. That number measures the generator, not clinical skill.
2. **The real-data score is the meaningful one.** On 50 held-out records from the
   public UCI Maternal Health Risk dataset the model reaches 64% accuracy, and it
   misses about half of the high-risk cases. The sample is small and this is not a
   validation study, but it is an honest external check.

An earlier version of this README quoted "99.6% accuracy" without that context.
That claim has been removed.

### Training on the full UCI dataset (1,014 rows)

[`notebooks/UCI_Training_Iterations.ipynb`](notebooks/UCI_Training_Iterations.ipynb)
reproduces the model on the complete public dataset, not just the 50-row sample.
It uses **group-disjoint cross-validation** so the 562 duplicate rows can never
leak between train and test, and it logs each iteration.

| Model | Accuracy | Macro F1 | High-risk recall |
|---|---|---|---|
| Majority-class baseline | 0.40 | 0.19 | 0.00 |
| Logistic regression | 0.585 | 0.585 | 0.74 |
| Random forest (tuned + engineered features) | **0.67** | **0.65** | **0.84** |

The score plateaus around 67% because the dataset holds only 416 unique patients
and 35 groups of identical vitals carry conflicting labels, giving a deterministic
ceiling of ~92%. The notebook's final cell shows that a 95–99% figure would
require leakage, deleting the hard rows, or testing on the training data — none of
which is a real model.

---

## Model

* **Algorithm:** `RandomForestClassifier` (200 trees, `max_depth=12`,
  `min_samples_leaf=2`, `class_weight="balanced"`, `random_state=42`).
* **Inputs:** six features, in a fixed order defined once in `marai/config.py`.
* **Artifact:** `models/marai_model.joblib`, saved together with the feature order
  and the scikit-learn version used to build it. Loading validates both.
* **Feature importance:** blood sugar (0.70) and systolic pressure (0.24) dominate,
  which is also why the synthetic task is too easy.

Training is deterministic: `python -m marai.train` rebuilds the artifact and
`models/metrics.json` from the committed data.

## Data

| File | Rows | Purpose |
|---|---|---|
| `data/synthetic/maternal_health_risk_synthetic.csv` | 1,500 | Training data (synthetic) |
| `data/raw/maternal_health_risk_real_sample.csv` | 50 | External sanity check only (UCI) |

The synthetic generator is **not** in this repository; its provenance is documented
in [`data/README.md`](data/README.md). The real sample is never used for training or
model selection.

## Repository structure

```
app.py                     Streamlit interface (inference only)
marai/
  config.py                features, labels, paths, units
  data.py                  CSV loading and validation
  model.py                 model definition, save/load, single-patient prediction
  train.py                 trains and writes the model + metrics
  evaluate.py              hold-out and real-sample evaluation
notebooks/
  MaRAI_Research.ipynb         cleaned research notebook (no stored outputs)
  UCI_Training_Iterations.ipynb  iterative training on the full UCI dataset
data/                      synthetic training data + real sample + provenance
models/                    model artifact + metrics.json
tests/                     smoke and regression tests
.github/workflows/ci.yml   install, rebuild model, run tests
```

## Quickstart

```bash
git clone https://github.com/Catheria29/MaRAI.git
cd MaRAI
python -m pip install -r requirements.txt

# Rebuild the model and metrics (optional; the artifact is committed)
python -m marai.train

# Run the app
streamlit run app.py
```

Evaluation and tests:

```bash
python -m marai.evaluate
pytest -q
```

## Limitations and ethics

* **Synthetic training data.** The shipped model has never been trained or tuned on
  real patients. Real-world accuracy is unknown beyond the 50-row sample.
* **Small external sample.** 50 rows give wide confidence intervals; the 64% figure
  is an illustration, not a benchmark.
* **High-risk recall is 0.53 on that sample.** A screening tool that misses half of
  the high-risk cases is not safe for clinical use, which is why this project is
  labelled a demo.
* **No calibration, no subgroup analysis, no clinical review.** Accuracy and F1 are
  not enough for a health application.
* **Not a medical device.** No regulatory approval, no intended clinical use.

A meaningful next version would use a larger, ethically sourced real dataset,
report per-class recall/calibration across subgroups, and be reviewed by clinicians
before any deployment beyond a demo.

## License

MIT — see [LICENSE](LICENSE).

## Author

Remi Toyin Catheria-Claire · [baracatheriaclaire@gmail.com](mailto:baracatheriaclaire@gmail.com)
