"""MLP loss study and GRU history length ablation for one seed (environment variable SEED, default 0)."""
import sys, json, numpy as np, torch
import common as c
from nnlib import *

d = c.build(); y, sp = d["y"], d["split"]
Z, names = c.nn_matrix(d)
Zt = torch.from_numpy(Z)
tr, va, te = [np.where(sp == k)[0] for k in range(3)]
import os
SEED = int(os.environ.get("SEED", "0")); SUF = f"_s{SEED}" if SEED else ""  # seed 0 keeps the unsuffixed file names
res = {}; test_scores = {"y": y[te]}
base_cols = [i for i, n in enumerate(names) if n.replace("_isna", "") not in c.HIST_COLS]
all_cols = list(range(Z.shape[1]))
pw = float((1 - y[tr].mean()) / y[tr].mean())

def run(tag, model, make_batch, **kw):
    t0 = time.time(); print(tag, flush=True)
    fit(model, Z, y, tr, va, make_batch, seed=SEED, **kw)
    s_va, s_te = predict(model, Z, va, make_batch), predict(model, Z, te, make_batch)
    res[tag + SUF] = dict(val=c.metrics(y[va], s_va), test=c.metrics(y[te], s_te), sec=time.time() - t0)
    test_scores[tag + SUF] = s_te
    print(tag, res[tag + SUF], flush=True)
    json.dump(res, open(c.OUT + f"/nn_results{SUF}.json", "w"), indent=1)
    np.savez(c.OUT + f"/nn_test_scores{SUF}.npz", **test_scores)

# 1. loss function study (MLP, all features incl. history aggregates)
cols_t = torch.tensor(all_cols)
mb = lambda b: (Zt[b],)
torch.manual_seed(SEED)
for loss in ["bce", "weighted", "focal"]:
    m = MLP(Z.shape[1]); run(f"mlp_{loss}", m, mb, loss=loss, epochs=12, pos_weight=pw ** 0.5)
# MLP without history aggregate features
bt = torch.tensor(base_cols)
m = MLP(len(base_cols)); run("mlp_bce_nohist", m, lambda b: (Zt[b][:, bt],), loss="bce", epochs=12)

# 2. history-length ablation with GRU
Zs, histt, dt, d_seq = seq_setup(d, Zt, names, 20)

# no history aggregates, so the GRU is the only history source
for K in [0, 3, 10, 20]:
    m = HistGRU(len(base_cols), d_seq, K + 1 if K > 0 else 0)
    run(f"gru_K{K}", m, seq_batcher(Zt, Zs, histt, dt, K, bt), loss="bce", epochs=8, bs=2048)
print("DONE")
