"""PaySim controls: XGBoost on the same recipient sequence as the GRU, and more seeds for the networks.

Usage: python run_paysim_controls.py {xgb|nn}"""
import sys, json, numpy as np, pandas as pd, torch, xgboost as xgb
import common as c
from nnlib import *

PART, K = sys.argv[1], 5
SEEDS = range(10) if PART == "xgb" else range(3)  # the trees are cheap and vary more
df = pd.read_csv(c.DATA + "/ps.csv", usecols=["step", "type", "amount", "nameDest", "isFraud"],
                 dtype={"step": "int16", "amount": "float32", "isFraud": "int8"})
df = df.sort_values("step", kind="stable").reset_index(drop=True)
n = len(df); n_tr, n_va = int(.7 * n), int(.15 * n)
tr, va, te = np.arange(n_tr), np.arange(n_tr, n_tr + n_va), np.arange(n_tr + n_va, n)
y = df["isFraud"].values; step = df["step"].values.astype(np.float32)
F = pd.concat([pd.DataFrame({"amount": df["amount"], "hour": (df["step"] % 24).astype("float32")}),
               pd.get_dummies(df["type"]).astype("float32")], axis=1).values.astype(np.float32)
hist = c.history_index(pd.DataFrame({"uid": pd.factorize(df["nameDest"])[0]}), K); del df
res = {}

if PART == "xgb":
    def mk(idx, seq):
        if not seq: return F[idx]
        cols = [F[idx]]
        for j in range(K):                       # fields and time gap of each earlier transaction, NaN if there is none
            h = hist[idx, j]; ok = h >= 0; hh = np.where(ok, h, 0)
            cols.append(np.where(ok[:, None], np.c_[F[hh], step[idx] - step[hh]], np.nan).astype(np.float32))
        return np.hstack(cols)
    for name, seq in [("current", False), ("sequence", True)]:
        dtr, dva, dte = (xgb.DMatrix(mk(i, seq), label=y[i]) for i in (tr, va, te)); runs = []
        for s in SEEDS:                          # same parameters as run_paysim.py
            p = dict(objective="binary:logistic", eval_metric="aucpr", tree_method="hist", max_depth=6, eta=0.1, subsample=0.8,
                     colsample_bytree=0.8, max_bin=128, nthread=2, seed=s)
            b = xgb.train(p, dtr, 400, evals=[(dva, "val")], early_stopping_rounds=30, verbose_eval=False)
            it = (0, b.best_iteration + 1)
            runs.append(dict(val=c.metrics(y[va], b.predict(dva, iteration_range=it)), test=c.metrics(y[te], b.predict(dte, iteration_range=it)), rounds=it[1]))
            print(name, s, runs[-1], flush=True)
        res[f"xgb|{name}"] = runs; json.dump(res, open(f"{c.OUT}/paysim_control_xgb.json", "w"), indent=1)
else:                                            # same settings as run_paysim_seq.py
    x = np.sign(F) * np.log1p(np.abs(F)); mu, sd = x[tr].mean(0), x[tr].std(0) + 1e-6
    Zt = torch.from_numpy(np.clip((x - mu) / sd, -6, 6).astype(np.float32)); D = Zt.shape[1]
    histt, dt = torch.from_numpy(hist), torch.from_numpy(step * 3600)
    for s in SEEDS:
        for name in ("mlp", "gru"):
            torch.manual_seed(s)
            m, mb = (MLP(D, (128, 64)), lambda b: (Zt[b],)) if name == "mlp" else (HistGRU(D, D, K + 1), seq_batcher(Zt, Zt, histt, dt, K))
            fit(m, Zt, y, tr, va, mb, epochs=5, bs=4096, patience=2, seed=s, verbose=False)
            r = dict(val=c.metrics(y[va], predict(m, Zt, va, mb)), test=c.metrics(y[te], predict(m, Zt, te, mb)))
            res.setdefault(name, []).append(r); print(name, s, r, flush=True)
            json.dump(res, open(f"{c.OUT}/paysim_control_nn.json", "w"), indent=1)
print("DONE")
