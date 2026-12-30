"""Autoencoder trained on legitimate rows: its error alone and as an extra feature for XGBoost."""
import sys, json, time, numpy as np, torch, torch.nn as nn, xgboost as xgb
import common as c
torch.set_num_threads(1)
d = c.build(); y, sp = d["y"], d["split"]; Z, names = c.nn_matrix(d); D = Z.shape[1]
tr, va, te = [np.where(sp == k)[0] for k in range(3)]
Zt = torch.from_numpy(Z)

def train_ae(rows, seed=0):
    torch.manual_seed(seed)
    ae = nn.Sequential(nn.Linear(D, 256), nn.ReLU(), nn.Linear(256, 64), nn.ReLU(), nn.Linear(64, 256), nn.ReLU(), nn.Linear(256, D))
    opt = torch.optim.AdamW(ae.parameters(), lr=1e-3, weight_decay=1e-5); rng = np.random.default_rng(seed)
    for ep in range(10):
        perm = rng.permutation(rows); tot = 0; k = 0
        for i in range(0, len(perm), 1024):
            x = Zt[perm[i:i + 1024]]; l = ((ae(x) - x) ** 2).mean(); opt.zero_grad(); l.backward(); opt.step(); tot += l.item(); k += 1
        print(f"ae ep{ep} mse={tot/k:.4f}", flush=True)
    return ae

def err(ae, idx):
    out = []
    with torch.no_grad():
        for i in range(0, len(idx), 8192):
            x = Zt[idx[i:i + 8192]]; out.append(((ae(x) - x) ** 2).mean(1).numpy())
    return np.concatenate(out)

# out-of-fold errors on train; val/test get the mean of the two fold models
fold = np.random.default_rng(0).integers(0, 2, len(tr))
e_all = np.zeros(len(y), dtype=np.float32)
for k in (0, 1):
    fit_rows, score_rows = tr[fold != k], tr[fold == k]
    ae = train_ae(fit_rows[y[fit_rows] == 0], seed=k)
    e_all[score_rows] = err(ae, score_rows)
    e_all[va] += err(ae, va) / 2; e_all[te] += err(ae, te) / 2
res = {"ae_alone": dict(val=c.metrics(y[va], e_all[va]), test=c.metrics(y[te], e_all[te]))}
print(res, flush=True)
json.dump(res, open(c.OUT + "/ae_results.json", "w"), indent=1)
import gc
del Z, Zt, ae; gc.collect()
# AE reconstruction error as an extra feature for XGBoost
p = dict(objective="binary:logistic", eval_metric="aucpr", tree_method="hist", max_depth=7, eta=0.1, subsample=0.8, colsample_bytree=0.5,
         min_child_weight=2, max_bin=128, nthread=2, seed=0)
Xo = d["X"]
mk = lambda idx: np.hstack([Xo[idx], e_all[idx, None]])
dtr = xgb.DMatrix(mk(tr), label=y[tr]); dva = xgb.DMatrix(mk(va), label=y[va]); dte = xgb.DMatrix(mk(te))
b = xgb.train(p, dtr, 800, evals=[(dva, "v")], early_stopping_rounds=50, verbose_eval=False)
st = b.predict(dte, iteration_range=(0, b.best_iteration + 1)); sv = b.predict(dva, iteration_range=(0, b.best_iteration + 1))
res["xgb_hist+ae_feature"] = dict(val=c.metrics(y[va], sv), test=c.metrics(y[te], st), best_iter=int(b.best_iteration))
print(res["xgb_hist+ae_feature"], flush=True)
json.dump(res, open(c.OUT + "/ae_results.json", "w"), indent=1)
np.savez(c.OUT + "/ae_test_scores.npz", y=y[te], ae=e_all[te], xgb_ae=st)
print("DONE")
