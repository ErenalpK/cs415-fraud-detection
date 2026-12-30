"""Random search with the same budget for every model family.

Usage: python run_tune.py {logreg|xgb|mlp|gru|trf}
Selection uses validation AUPRC; the best configuration is retrained with seeds 0-2."""
import os, sys, json, time, numpy as np, torch, torch.nn as nn, xgboost as xgb
from sklearn.linear_model import LogisticRegression
import common as c
from nnlib import *

FAM = sys.argv[1]
N_TRIALS, SEEDS = int(os.environ.get("N_TRIALS", "20")), (0, 1, 2)
d = c.build(); y, sp = d["y"], d["split"]; X, feats = d["X"], list(d["feats"])
tr, va, te = [np.where(sp == k)[0] for k in range(3)]
rng = np.random.default_rng(42)
logu = lambda lo, hi: float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
pick = lambda opts: opts[rng.integers(len(opts))]

if FAM in ("logreg", "mlp", "gru", "trf"):
    Z, names = c.nn_matrix(d); Zt = torch.from_numpy(Z)


# per-family: sample(), train(cfg, seed) -> (val scores, test scores)
if FAM == "logreg":
    sample = lambda: dict(C=logu(1e-3, 1.0))
    def train(cfg, seed):
        m = LogisticRegression(max_iter=300, C=cfg["C"]).fit(Z[tr], y[tr])
        return m.predict_proba(Z[va])[:, 1], m.predict_proba(Z[te])[:, 1]

elif FAM == "xgb":
    sample = lambda: dict(max_depth=int(rng.integers(4, 11)), eta=logu(0.02, 0.2), subsample=float(rng.uniform(0.6, 1.0)),
                          colsample_bytree=float(rng.uniform(0.3, 0.9)), min_child_weight=pick([1, 2, 5, 10]),
                          reg_lambda=logu(0.1, 10.0))
    dtr, dva, dte = xgb.DMatrix(X[tr], label=y[tr]), xgb.DMatrix(X[va], label=y[va]), xgb.DMatrix(X[te])
    def train(cfg, seed):
        p = dict(objective="binary:logistic", eval_metric="aucpr", tree_method="hist", max_bin=128, nthread=2, seed=seed, **cfg)
        b = xgb.train(p, dtr, 1500, evals=[(dva, "val")], early_stopping_rounds=50, verbose_eval=False)
        it = (0, b.best_iteration + 1)
        return b.predict(dva, iteration_range=it), b.predict(dte, iteration_range=it)

elif FAM == "mlp":
    # embedding codes (missing/unseen -> 0)
    cat_j = [feats.index(n) for n in c.CAT_COLS if n in feats]
    codes = np.nan_to_num(X[:, cat_j], nan=-1).astype(np.int64) + 1
    Ct = torch.from_numpy(codes); cards = codes.max(0) + 1

    class EmbMLP(nn.Module):
        def __init__(self, h, p):
            super().__init__()
            self.embs = nn.ModuleList(nn.Embedding(int(k), int(min(16, (k + 1) // 2))) for k in cards)
            self.mlp = MLP(Z.shape[1] + sum(e.embedding_dim for e in self.embs), h, p)
        def forward(self, x, cc):
            return self.mlp(torch.cat([x] + [e(cc[:, i]) for i, e in enumerate(self.embs)], 1))

    sample = lambda: dict(h=pick([(256, 128), (512, 256, 128), (1024, 512, 256), (256, 256, 256)]), p=float(rng.uniform(0.0, 0.5)),
                          lr=logu(3e-4, 3e-3), wd=logu(1e-6, 1e-3), bs=pick([512, 1024, 2048]), loss=pick(["bce", "focal"]),
                          emb=bool(rng.integers(2)))
    def train(cfg, seed):
        torch.manual_seed(seed)
        if cfg["emb"]: m, mb = EmbMLP(cfg["h"], cfg["p"]), (lambda b: (Zt[b], Ct[b]))
        else: m, mb = MLP(Z.shape[1], cfg["h"], cfg["p"]), (lambda b: (Zt[b],))
        fit(m, Z, y, tr, va, mb, loss=cfg["loss"], epochs=12, lr=cfg["lr"], bs=cfg["bs"], seed=seed, wd=cfg["wd"], verbose=False)
        return predict(m, Z, va, mb), predict(m, Z, te, mb)

elif FAM in ("gru", "trf"):  # same 20 configurations for both
    base_cols = [i for i, n in enumerate(names) if n.replace("_isna", "") not in c.HIST_COLS]; bt = torch.tensor(base_cols)
    Zs, histt, dt, d_seq = seq_setup(d, Zt, names, 10)
    sample = lambda: dict(K=pick([3, 10]), hid=pick([32, 64, 128]), lr=logu(3e-4, 3e-3), wd=logu(1e-6, 1e-3), bs=pick([1024, 2048]))
    def train(cfg, seed):
        torch.manual_seed(seed); m = (HistGRU if FAM == "gru" else HistTransformer)(len(base_cols), d_seq, cfg["K"] + 1, hid=cfg["hid"])
        mb = seq_batcher(Zt, Zs, histt, dt, cfg["K"], bt)
        fit(m, Z, y, tr, va, mb, epochs=8, lr=cfg["lr"], bs=cfg["bs"], seed=seed, wd=cfg["wd"], verbose=False)
        return predict(m, Z, va, mb), predict(m, Z, te, mb)


# search (validation only), then seeds for the winner
out = dict(family=FAM, n_trials=N_TRIALS, trials=[])
OUTF = f"{c.OUT}/tune_{FAM}.json"
for t in range(N_TRIALS):
    cfg = sample(); t0 = time.time()
    s_va, _ = train(cfg, 0)
    out["trials"].append(dict(cfg=cfg, val=c.metrics(y[va], s_va), sec=time.time() - t0))
    print(f"[{FAM}] trial {t:2d} val AUPRC {out['trials'][-1]['val']['auprc']:.4f} ({time.time()-t0:.0f}s) {cfg}", flush=True)
    json.dump(out, open(OUTF, "w"), indent=1)

best = max(out["trials"], key=lambda r: r["val"]["auprc"])["cfg"]
out["best_cfg"] = best; runs = []
for s in SEEDS:
    s_va, s_te = train(best, s)
    runs.append(dict(seed=s, val=c.metrics(y[va], s_va), test=c.metrics(y[te], s_te)))
    if s == 0: np.savez(f"{c.OUT}/tune_{FAM}_scores.npz", y_va=y[va], y_te=y[te], va=s_va, te=s_te)
    print(f"[{FAM}] best cfg seed {s}: val {runs[-1]['val']['auprc']:.4f} test {runs[-1]['test']['auprc']:.4f}", flush=True)
out["best_runs"] = runs
out["test_auprc_mean"] = float(np.mean([r["test"]["auprc"] for r in runs]))
out["test_auprc_std"] = float(np.std([r["test"]["auprc"] for r in runs], ddof=1))
json.dump(out, open(OUTF, "w"), indent=1)
print("DONE", FAM, out["test_auprc_mean"], out["test_auprc_std"])
