# Network intrusion detection on UNSW-NB15

A machine-learning service that looks at **one network flow** (a connection record) and
says whether it is **normal traffic or an attack**. Built for ML Zoomcamp 2026, Capstone 1.

## 1. Problem

Security teams cannot read every connection by hand. A model that scores each flow lets
them focus on the suspicious ones. Two kinds of mistakes have different costs:

* **missed attack** (low recall) - an intrusion goes unnoticed;
* **false alarm** (high false-alarm rate) - analysts waste time and stop trusting the tool.

So accuracy alone is not enough; I report precision, recall, F1, ROC-AUC and the
false-alarm rate, and I make the decision threshold an explicit, adjustable parameter.

## 2. Data

[UNSW-NB15](https://research.unsw.edu.au/projects/unsw-nb15-dataset) (UNSW Canberra Cyber).
The dataset is **not stored in this repository**. Download the two CSV files of the
partitioned set and put them in `data/raw/`:

* `UNSW_NB15_training-set.csv` (82,332 rows)
* `UNSW_NB15_testing-set.csv` (175,341 rows)

> **Heads-up:** in the official release the file names are swapped compared to the paper.
> The *larger* file (named "testing-set") is used for training here, the *smaller* one
> (named "training-set") is the final test set. The commands below already do this.

Each row is a flow with 42 features (duration, bytes, packets, protocol, service, state,
TCP timings, ...). Targets: `label` (0 normal, 1 attack) and `attack_cat` (attack type).
I predict `label`. `attack_cat` is never a feature (it would leak the answer).

## 3. Exploratory data analysis (`scripts/01_explore.py`, `03_eda.py`; figures in `reports/figures/`)

* **Duplicates:** 39% of the larger file is exact duplicates (74,301 of 175,341 rows).
  Duplicates between fit and validation would inflate scores, so they are dropped before
  any split. This changes the class mix (normal becomes the majority: 51% / 49%).
* **Missing values:** none.
* **Distribution shift between the two files:** an *adversarial validation* model
  (classify "train row vs test row") reaches AUC 0.87, so the files are quite different.
  For example generic (DNS/UDP) attacks are ~4% of the de-duplicated train file but ~23%
  of the test file. The test file therefore behaves like data from a *different network
  day*, which makes the evaluation honest but harder.
* **Skewed features:** several columns are extremely heavy-tailed (`trans_depth` skew 170,
  `sbytes` 54). They are `log1p`-transformed.
* **Categorical features:** `proto` has 131 values; rare and unseen categories are
  grouped into an "infrequent" bucket (the test file contains protocols/states never seen
  in training).
* **Strong signals:** `sttl`, `ct_state_ttl` (TTL based), `dload`, `ct_*` counters.

## 4. Modelling

**Validation protocol (to avoid fooling myself)**

| Purpose | Data |
|---|---|
| fit & hyper-parameter search (3-fold CV) | de-duplicated training file |
| choose model and decision threshold | `test_A` (random half of the test file) |
| final reported numbers | `test_B` (other half, never used for a choice) |

**Feature sets (`scripts/04_feature_ablation.py`)** - XGBoost, F1 on test_A at threshold 0.5:

| Features | F1 | false-alarm |
|---|---|---|
| all 42 | 0.899 | 0.252 |
| without TTL features | 0.894 | 0.258 |
| without `ct_*` | 0.893 | 0.259 |
| without TTL and `ct_*` (**30, chosen**) | 0.894 | 0.256 |
| "behavioural only" (26) | 0.892 | 0.258 |

The differences are within noise, so I use the 30 *per-flow* features: TTL values depend
on the test-bed's operating systems, and `ct_*` need the last 100 connections, which a
single-flow API cannot provide.

**Models (`scripts/05_models_tuning.py`)**, random search, 3-fold CV on ROC-AUC, numbers on `test_B`:

| Model | ROC-AUC | F1 @0.5 | F1 @tuned thr. | recall @tuned | false alarms @tuned |
|---|---|---|---|---|---|
| Logistic regression | 0.901 | 0.824 | 0.782 | 0.670 | 0.053 |
| Decision tree | 0.970 | 0.886 | 0.918 | 0.884 | 0.050 |
| Random forest | 0.979 | 0.890 | 0.926 | 0.903 | 0.057 |
| **XGBoost** | **0.981** | 0.890 | **0.930** | 0.908 | 0.055 |

Tree models clearly beat the linear model (the problem is non-linear). XGBoost
(`n_estimators=400, max_depth=8, learning_rate=0.05, colsample_bytree=0.7`) is the final model.

**Threshold matters more than the algorithm.** ROC-AUC is the same on validation and test
(0.98), i.e. the model ranks flows well on shifted data, but the default 0.5 cut-off gives
26% false alarms there. Choosing the threshold for a 5% false-alarm budget (0.79) gives:

| Final model on `test_B` | threshold | precision | recall | F1 | false alarms |
|---|---|---|---|---|---|
| default | 0.50 | 0.819 | 0.977 | 0.891 | 0.265 |
| tuned for 5% false alarms | 0.79 | 0.953 | 0.910 | 0.931 | 0.055 |

You trade ~7 points of recall for ~20 points fewer false alarms. The service lets you pick
the threshold per request (`?threshold=`).

## 5. Limitations (please read)

* The threshold was tuned on this dataset's shifted test distribution. In a real network
  it must be re-calibrated on a sample of that network's normal traffic.
* UNSW-NB15 is a synthetic test-bed capture; results will not transfer 1:1 to production.
* Only the binary task is solved. Rare attack types (Worms: 44 training rows) are not
  analysed separately.

## 6. Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python scripts/01_explore.py  --train data/raw/UNSW_NB15_testing-set.csv --test data/raw/UNSW_NB15_training-set.csv
python scripts/02_baseline.py --train data/raw/UNSW_NB15_testing-set.csv --test data/raw/UNSW_NB15_training-set.csv
python scripts/03_eda.py      --train data/raw/UNSW_NB15_testing-set.csv --test data/raw/UNSW_NB15_training-set.csv
python scripts/04_feature_ablation.py --train data/raw/UNSW_NB15_testing-set.csv --test data/raw/UNSW_NB15_training-set.csv
python scripts/05_models_tuning.py    --train data/raw/UNSW_NB15_testing-set.csv --test data/raw/UNSW_NB15_training-set.csv

# final model -> models/model.joblib + models/metadata.json
python train.py --train data/raw/UNSW_NB15_testing-set.csv --test data/raw/UNSW_NB15_training-set.csv
```

## 7. Run the web service

Locally:

```bash
python scripts/make_sample_request.py --test data/raw/UNSW_NB15_training-set.csv   # writes examples/*.json
uvicorn predict:app --port 8000        # interactive docs: http://localhost:8000/docs
curl -s -X POST localhost:8000/predict -H 'Content-Type: application/json' -d @examples/attack_flow.json
```

Example response:

```json
{"attack_probability": 0.9871, "is_attack": true, "threshold_used": 0.7901}
```

Endpoints: `GET /health`, `GET /features` (required field names), `POST /predict`
(JSON body with the 30 features, optional `?threshold=0.5`). Missing fields return HTTP 422.

With Docker (the model in `models/` is copied into the image; library versions in
`requirements-serve.txt` must match the ones used for training):

```bash
docker build -t unsw-ids .
docker run --rm -p 8000:8000 unsw-ids
curl -s -X POST localhost:8000/predict -H 'Content-Type: application/json' -d @examples/attack_flow.json
```

## 8. Project layout

```
train.py  predict.py  Dockerfile  requirements*.txt
src/common.py            shared loading / preprocessing / threshold helpers
scripts/                 numbered experiments + helpers
models/                  trained pipeline + metadata (features, threshold, metrics, versions)
reports/                 figures and result tables
data/raw/                (not committed) the two CSV files
```
