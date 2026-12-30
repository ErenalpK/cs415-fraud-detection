"""Masked-field pretraining of the MLP and label fraction study."""
import sys, json, copy, numpy as np, torch, xgboost as xgb
import common as c
from nnlib import *

d = c.build(); y, sp = d["y"], d["split"]
Z, names = c.nn_matrix(d); Zt = torch.from_numpy(Z); D = Z.shape[1]
tr, va, te = [np.where(sp == k)[0] for k in range(3)]
mb = lambda b: (Zt[b],)
res = {}
torch.manual_seed(0)

# self-supervised pretraining: masked-field reconstruction on UNLABELLED train rows
enc_model = MLP(D)
dec = nn.Linear(enc_model.dim, D)
opt = torch.optim.AdamW(list(enc_model.parameters()) + list(dec.parameters()), lr=1e-3, weight_decay=1e-4)
rng = np.random.default_rng(0); curve = []
for ep in range(8):
    enc_model.train(); perm = rng.permutation(tr); tot = 0; cnt = 0
    for i in range(0, len(perm), 1024):
        b = perm[i:i + 1024]; x = Zt[b]
        m = (torch.rand_like(x) < 0.25)
        xin = x.masked_fill(m, 0.0)
        rec = dec(enc_model.enc(xin))
        loss = ((rec - x) ** 2)[m].mean()
        opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item(); cnt += 1
    curve.append(tot / cnt); print(f"pretrain ep{ep} masked-MSE={tot/cnt:.4f}", flush=True)
res["pretrain_curve"] = curve
pre_state = copy.deepcopy(enc_model.enc.state_dict())
json.dump(res, open(c.OUT + "/ssl_results.json", "w"), indent=1)

def sub(idx, p, seed):
    r = np.random.default_rng(1000 + seed); k = max(50, int(p * len(idx)))
    return np.sort(r.choice(idx, k, replace=False))

def run_nn(pretrained, p, seed):
    tri, vai = sub(tr, p, seed), sub(va, p, seed)
    m = MLP(D)
    if pretrained: m.enc.load_state_dict(pre_state)
    bs = 256 if p <= 0.05 else 1024
    fit(m, Z, y, tri, vai, mb, epochs=40 if p <= 0.05 else 12, lr=5e-4 if pretrained else 1e-3, bs=bs, seed=seed, verbose=False, patience=5)
    return c.metrics(y[te], predict(m, Z, te, mb))

def run_xgb(p, seed):
    tri, vai = sub(tr, p, seed), sub(va, p, seed)
    X = d["X"]
    dtr = xgb.DMatrix(X[tri], label=y[tri]); dva = xgb.DMatrix(X[vai], label=y[vai]); dte = xgb.DMatrix(X[te])
    prm = dict(objective="binary:logistic", eval_metric="aucpr", tree_method="hist", max_depth=7, eta=0.1, subsample=0.8,
               colsample_bytree=0.5, max_bin=128, nthread=2, seed=seed)
    b = xgb.train(prm, dtr, 600, evals=[(dva, "v")], early_stopping_rounds=40, verbose_eval=False)
    return c.metrics(y[te], b.predict(dte, iteration_range=(0, b.best_iteration + 1)))

for p, seeds in [(0.01, 3), (0.05, 3), (0.20, 3), (1.0, 1)]:
    for name, fn in [("mlp_scratch", lambda s: run_nn(False, p, s)), ("mlp_ssl", lambda s: run_nn(True, p, s)), ("xgb", lambda s: run_xgb(p, s))]:
        runs = [fn(s) for s in range(seeds)]
        res[f"{name}|{p}"] = dict(runs=runs, auprc_mean=float(np.mean([r["auprc"] for r in runs])),
                                  auprc_std=float(np.std([r["auprc"] for r in runs], ddof=1)) if len(runs) > 1 else 0.0,
                                  rec_fpr1_mean=float(np.mean([r["rec_fpr1"] for r in runs])))
        print(name, p, res[f"{name}|{p}"]["auprc_mean"], res[f"{name}|{p}"]["auprc_std"], flush=True)
        json.dump(res, open(c.OUT + "/ssl_results.json", "w"), indent=1)
print("DONE")
