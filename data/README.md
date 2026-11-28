# Data

Two small CSV files, both in the same schema:

| Column | Meaning |
|---|---|
| `Age` | years |
| `SystolicBP` | mmHg |
| `DiastolicBP` | mmHg |
| `BS` | blood sugar, mmol/L |
| `BodyTemp` | °F |
| `HeartRate` | bpm |
| `RiskLevel` | `low risk` / `mid risk` / `high risk` |

## `synthetic/maternal_health_risk_synthetic.csv` — 1,500 rows

Synthetic data generated to resemble the public UCI Maternal Health Risk dataset.
The shipped model is trained on it.

**Provenance:** the generator that produced this file is **not** in the repository.
It predates the cleanup and could not be recovered. The file is committed as-is so
that training the shipped model is reproducible from the artifact, but the data
generation itself is not reproducible. This is recorded here rather than hidden.

**Limitation:** the class-conditional distributions are strongly separated, so a
classifier reaches ~100% on a hold-out split by construction. That score must not
be read as evidence of clinical usefulness.

## `raw/maternal_health_risk_real_sample.csv` — 50 rows

The first 50 rows of the public **UCI Maternal Health Risk** dataset
([UCI ML Repository, dataset 863](https://archive.ics.uci.edu/dataset/863/maternal+health+risk)).

Used **only** as an external sanity check. It is never used for training, model
selection or hyper-parameter tuning. With 50 rows it is an illustration, not a
validation study.
