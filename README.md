# Detection of Fraudulent Activities in Banks' Financial Transactions

CS 415 Introduction to Deep Learning, Sabancı University, Fall 2026–2027, Group 9: [Erenalp Küçükodacı](https://github.com/ErenalpK) and [Mehmet Pekpak](https://github.com/mehmetpekpak).

We compare logistic regression, XGBoost, an MLP, and an MLP with a GRU or a Transformer over the client's earlier transactions, on IEEE-CIS and PaySim. All splits are chronological, and on IEEE-CIS every model family gets the same search budget. The full report is [final_report/group9_final_report.pdf](final_report/group9_final_report.pdf).

Test results on IEEE-CIS, tuned models, mean of three seeds (± sample standard deviation):

| Model | AUPRC | ROC-AUC | Recall at 1% FPR |
|---|---|---|---|
| XGBoost | 0.548 ± 0.002 | 0.906 | 0.466 |
| MLP + GRU | 0.477 ± 0.011 | 0.877 | 0.407 |
| MLP + Transformer | 0.466 ± 0.013 | 0.863 | 0.389 |
| MLP | 0.463 ± 0.004 | 0.856 | 0.392 |
| Logistic regression | 0.443 ± 0.000 | 0.865 | 0.373 |

## Contents

- `experiments/code/`: data preparation, training, evaluation, figures and tables
- `experiments/results/`: result summaries (JSON) behind the numbers in the report
- `demo/`: command line demo that scores held-out test transactions
- `final_report/`: LaTeX source, figures and PDF

## Setup

Python 3.12. On macOS, XGBoost also needs `brew install libomp`.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r experiments/requirements.txt
```

## Data

The raw files (1.2 GB) exceed GitHub's file size limit and are subject to Kaggle's terms, so a script downloads them into `data/`:

```bash
.venv/bin/pip install kaggle
PATH=$PWD/.venv/bin:$PATH data/download.sh
```

It needs a Kaggle API key and an account that has accepted the [IEEE-CIS competition rules](https://www.kaggle.com/c/ieee-fraud-detection/rules). To download by hand, use these names:

| File | Source |
|---|---|
| `data/tt.csv` | `train_transaction.csv` from [IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection) |
| `data/ti.csv` | `train_identity.csv` from the same competition |
| `data/ps.csv` | `PS_20174392719_1491204439457_log.csv` from [PaySim](https://www.kaggle.com/datasets/ealaxi/paysim1) |

## Run the experiments

Run from `experiments/code/`, one script at a time (CPU only). The scripts write their scores to `experiments/results/`, and later scripts read them.

1. `run_baselines.py`: logistic regression and XGBoost
2. `run_nn_seeds.py`: MLP losses and GRU history length; run with `SEED=0`, `SEED=1` and `SEED=2`
3. `run_paysim.py`, `run_paysim_seq.py`, `run_paysim_controls.py` (`xgb`, then `nn`): PaySim
4. `run_ssl.py`, `run_gru_ssl.py`: self-supervised pretraining and label study; then `run_ssl_controls.py` with `scratch_lr5e-4`, `ssl_lr1e-3` and `probe_random` for the controls
5. `run_ae.py`: autoencoder; `run_ablation_seeds.py`: three seeds for the XGBoost and autoencoder ablations
6. `run_tune.py logreg`, then `xgb`, `mlp`, `gru` and `trf` (Transformer): hyperparameter search
7. `run_stack.py`, `run_drift.py`, `run_errors.py`, `run_thresholds.py`: fusion, drift, errors and thresholds
8. `run_bootstrap.py`, `extras.py`, `latency.py`: bootstrap intervals and latency
9. `make_figs.py`, `gen_tables.py`: figures and tables

```bash
cd experiments/code
../../.venv/bin/python run_baselines.py
```

| Report | Script |
|---|---|
| Table I, Fig. 2 (tuned models) | `run_tune.py` |
| Table II (ablations) | `run_ablation_seeds.py`, `run_nn_seeds.py` |
| Table III, Fig. 3 (label study) | `run_gru_ssl.py`, `run_ssl_controls.py` |
| Table IV (cases) | same six transactions as `demo/demo.py`, scored by the models of `run_tune.py` |
| Table V (errors) | `run_errors.py` |
| Table VI (drift) | `run_drift.py` |
| Table VII (PaySim) | `run_paysim.py`, `run_paysim_seq.py`, `run_paysim_controls.py` |

## Leakage test

Checks on synthetic data that history uses earlier rows only and that scaling is fitted on training rows. It needs no dataset.

```bash
.venv/bin/python experiments/code/test_leakage.py
```

## Build the report

Needs [tectonic](https://tectonic-typesetting.github.io) or another XeLaTeX distribution.

```bash
cd final_report
tectonic group9_final_report.tex
```

## Run the demo

The demo needs the datasets and the scores written by `run_tune.py xgb` and `run_tune.py gru`. `prepare_demo.py` builds the demo models once.

```bash
cd demo
../.venv/bin/python prepare_demo.py
../.venv/bin/python demo.py              # six cases, Enter = next
../.venv/bin/python demo.py --day 160    # one whole test day
```

See [demo/README.md](demo/README.md) for the other options.
