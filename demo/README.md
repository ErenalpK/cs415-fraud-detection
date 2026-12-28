# Demo

Input: a held-out IEEE-CIS test transaction and its client's history. Output: live scores and decisions of the tuned XGBoost and the tuned MLP + GRU.

```bash
cd demo
../.venv/bin/python prepare_demo.py     # once; needs data/ and experiments/results/
../.venv/bin/python demo.py             # six cases, Enter = next
../.venv/bin/python demo.py --day 160   # one whole test day
../.venv/bin/python demo.py --id 3540104
../.venv/bin/python demo.py --random 5 --fraud
```

Alert thresholds are fixed at 1% false positive rate on validation. XGBoost gives exactly the scores behind the report. The GRU is retrained with the same configuration and seed; its scores differ slightly (test AUPRC 0.467, report seed 0: 0.465).
`demo/model/` is not in git because it contains Kaggle data.
