"""Build demo/model/ for demo.py: XGBoost, MLP + GRU, test inputs and alert thresholds."""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "experiments", "code"))
import common as c
import pandas as pd, torch, xgboost as xgb
from nnlib import HistGRU, fit, predict, seq_setup, seq_batcher

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model"); os.makedirs(OUT, exist_ok=True)
SHOW = ["TransactionID", "TransactionDT", "TransactionAmt", "ProductCD", "card4", "card6", "addr1", "P_emaildomain"]

d = c.build(); y, sp, X = d["y"], d["split"], d["X"]
tr, va, te = [np.where(sp == k)[0] for k in range(3)]
ref = {m: np.load(f"{c.OUT}/tune_{m}_scores.npz") for m in ("xgb", "gru")}
thr = lambda s: float(np.quantile(s[y[va] == 0], 0.99))

# ---- tuned XGBoost
cfg = json.load(open(f"{c.OUT}/tune_xgb.json"))["best_cfg"]
p = dict(objective="binary:logistic", eval_metric="aucpr", tree_method="hist", max_bin=128, nthread=8, seed=0, **cfg)
cached = f"{c.CACHE}/xgb_tuned.json"
if os.path.exists(cached):
    bst = xgb.Booster(); bst.load_model(cached)
else:
    b = xgb.train(p, xgb.DMatrix(X[tr], label=y[tr]), 1500, evals=[(xgb.DMatrix(X[va], label=y[va]), "val")],
                  early_stopping_rounds=50, verbose_eval=False)
    bst = b[: b.best_iteration + 1]
bst.save_model(f"{OUT}/xgb.json")
sx_va, sx_te = bst.predict(xgb.DMatrix(X[va])), bst.predict(xgb.DMatrix(X[te]))

# ---- tuned MLP + GRU, same code path as run_tune.py
g = json.load(open(f"{c.OUT}/tune_gru.json"))["best_cfg"]
Z, names = c.nn_matrix(d); Zt = torch.from_numpy(Z)
base = [i for i, n in enumerate(names) if n.replace("_isna", "") not in c.HIST_COLS]; bt = torch.tensor(base)
Zs, histt, dt, d_seq = seq_setup(d, Zt, names, 10)
mb = seq_batcher(Zt, Zs, histt, dt, g["K"], bt)
torch.manual_seed(0); m = HistGRU(len(base), d_seq, g["K"] + 1, hid=g["hid"])
if os.path.exists(f"{OUT}/gru.pt"):                     # delete gru.pt to train again
    m.load_state_dict(torch.load(f"{OUT}/gru.pt"))
else:
    fit(m, Z, y, tr, va, mb, epochs=8, lr=g["lr"], bs=g["bs"], seed=0, wd=g["wd"])
    torch.save(m.state_dict(), f"{OUT}/gru.pt")
sg_va, sg_te = predict(m, Z, va, mb), predict(m, Z, te, mb)

for n, s in (("xgb", sx_te), ("gru", sg_te)):
    print(f"{n}: test AUPRC {c.metrics(y[te], s)['auprc']:.4f}, report {c.metrics(y[te], ref[n]['te'])['auprc']:.4f}, "
          f"largest score difference {np.abs(s - ref[n]['te']).max():.2e}", flush=True)

# ---- test pack: inputs of both models and the raw fields shown on screen
raw = pd.read_csv(f"{c.DATA}/tt.csv", usecols=SHOW).sort_values("TransactionDT", kind="stable").reset_index(drop=True)
assert (raw["TransactionDT"].values == d["dt"]).all()
xs, seqs = zip(*[mb(torch.from_numpy(te[i:i + 8192])) for i in range(0, len(te), 8192)])
h = histt[te][:, :g["K"]].numpy()                       # previous rows of the same client, nearest first
text = lambda col: np.array(raw[col].fillna("missing").astype(str).tolist())     # plain unicode array, loads without pickle
prev = lambda col: np.where(h >= 0, raw[col].values[np.maximum(h, 0)], np.nan)
np.savez_compressed(f"{OUT}/pack.npz", X=X[te], cur=torch.cat(xs).numpy(), seq=torch.cat(seqs).numpy(), y=y[te],
                    n_prev=X[te][:, list(d["feats"]).index("h_n_prev")],
                    prev_amt=prev("TransactionAmt"), prev_dt=prev("TransactionDT"),
                    prev_prod=np.where(h >= 0, text("ProductCD")[np.maximum(h, 0)], ""),
                    **{"raw_" + k: (raw[k].values if raw[k].dtype.kind in "fi" else text(k))[te] for k in SHOW})
json.dump(dict(feats=[str(f) for f in d["feats"]], gru=dict(d_in=len(base), d_seq=d_seq, K=g["K"], hid=g["hid"]),
               thr=dict(xgb=thr(sx_va), gru=thr(sg_va))), open(f"{OUT}/meta.json", "w"), indent=1)
print("wrote", OUT, json.load(open(f"{OUT}/meta.json"))["thr"])
