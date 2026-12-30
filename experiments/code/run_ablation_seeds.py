"""Seeds 0-2 for the XGBoost and autoencoder rows of the ablation table (same settings as run_baselines.py and run_ae.py)."""
import json
import numpy as np, torch, torch.nn as nn, xgboost as xgb
import common as c

torch.set_num_threads(2)
d = c.build(); X, y, sp = d["X"], d["y"], d["split"]; feats = list(d["feats"])
Z, _ = c.nn_matrix(d); Zt = torch.from_numpy(Z); D = Z.shape[1]
tr, va, te = [np.where(sp == k)[0] for k in range(3)]
base = [i for i, n in enumerate(feats) if n not in c.HIST_COLS]
res = {}


def record(name, s_va, s_te):
    res.setdefault(name, []).append(dict(val=c.metrics(y[va], s_va), test=c.metrics(y[te], s_te)))
    print(name, len(res[name]) - 1, round(res[name][-1]["test"]["auprc"], 4), flush=True)
    json.dump(res, open(f"{c.OUT}/ablation_seeds.json", "w"), indent=1)


def run_xgb(name, get, seed):
    p = dict(objective="binary:logistic", eval_metric="aucpr", tree_method="hist", max_depth=7, eta=0.1, subsample=0.8,
             colsample_bytree=0.5, min_child_weight=2, max_bin=128, nthread=2, seed=seed)
    dtr, dva, dte = xgb.DMatrix(get(tr), label=y[tr]), xgb.DMatrix(get(va), label=y[va]), xgb.DMatrix(get(te))
    b = xgb.train(p, dtr, 800, evals=[(dva, "val")], early_stopping_rounds=50, verbose_eval=False)
    it = (0, b.best_iteration + 1)
    record(name, b.predict(dva, iteration_range=it), b.predict(dte, iteration_range=it))


def train_ae(rows, seed):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    ae = nn.Sequential(nn.Linear(D, 256), nn.ReLU(), nn.Linear(256, 64), nn.ReLU(), nn.Linear(64, 256), nn.ReLU(), nn.Linear(256, D))
    opt = torch.optim.AdamW(ae.parameters(), lr=1e-3, weight_decay=1e-5)
    for _ in range(10):
        perm = rng.permutation(rows)
        for i in range(0, len(perm), 1024):
            x = Zt[perm[i:i + 1024]]; loss = ((ae(x) - x) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    return ae


def error(ae, idx):
    with torch.no_grad():
        return np.concatenate([((ae(Zt[b]) - Zt[b]) ** 2).mean(1).numpy() for b in np.array_split(idx, len(idx) // 8192 + 1)])


for s in range(3):
    run_xgb("xgb_base", lambda i: X[i][:, base], s)
    run_xgb("xgb_hist", lambda i: X[i], s)
    # out-of-fold errors on the training rows, mean of the two fold models on validation and test
    fold = np.random.default_rng(s).integers(0, 2, len(tr)); e = np.zeros(len(y), dtype=np.float32)
    for k in (0, 1):
        fit_rows, score_rows = tr[fold != k], tr[fold == k]
        ae = train_ae(fit_rows[y[fit_rows] == 0], seed=2 * s + k)
        e[score_rows] = error(ae, score_rows)
        e[va] += error(ae, va) / 2; e[te] += error(ae, te) / 2
    record("ae_alone", e[va], e[te])
    run_xgb("xgb_ae", lambda i: np.hstack([X[i], e[i, None]]), s)
print("DONE")
