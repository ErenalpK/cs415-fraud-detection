"""Self-supervised GRU pretraining and label fraction study.

Pretraining: masked fields of the current row + next transaction. Baselines: training from scratch and XGBoost."""
import os, json, time, numpy as np, torch, torch.nn as nn, xgboost as xgb
from scipy import stats
import common as c
from nnlib import *

K, PRE_EPOCHS = 10, 6
FRACS = [(0.01, 5), (0.05, 5), (0.20, 5), (1.0, 3)]      # (label fraction, seeds)
OUTF = c.OUT + "/gru_ssl_results.json"

d = c.build(); y, sp = d["y"], d["split"]
Z, names = c.nn_matrix(d); Zt = torch.from_numpy(Z)
tr, va, te = [np.where(sp == k)[0] for k in range(3)]
base_cols = [i for i, n in enumerate(names) if n.replace("_isna", "") not in c.HIST_COLS]  # GRU is the history source
D = len(base_cols)
Zs, histt, dt, d_seq = seq_setup(d, Zt, names, K)
mk_seq = seq_batcher(Zt, Zs, histt, dt, K, torch.tensor(base_cols))
mk_mlp = lambda b: (Zt[b],)
res = {}

# ---------------- pretraining ----------------
torch.manual_seed(0)
pre = HistGRU(D, d_seq, K + 1)
dec_row = nn.Linear(128, D)                         # reconstructs masked entries of the current row
dec_next = nn.Linear(pre.gru.hidden_size, d_seq)    # predicts the next transaction's fields
params = [*pre.cur.parameters(), *pre.gru.parameters(), *dec_row.parameters(), *dec_next.parameters()]
opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-4)
rng = np.random.default_rng(0); curve = []
for ep in range(PRE_EPOCHS):
    pre.train(); perm = rng.permutation(tr); tot = np.zeros(2); n = 0; t0 = time.time()
    for i in range(0, len(perm), 1024):
        x, seq = mk_seq(perm[i:i + 1024])
        m = torch.rand_like(x) < 0.25
        l_mask = ((dec_row(pre.cur(x.masked_fill(m, 0.0))) - x) ** 2)[m].mean()
        out, _ = pre.gru(seq)
        ok = seq[:, :-1, -1] * seq[:, 1:, -1]       # step t and t+1 are both real transactions (not padding)
        err = ((dec_next(out[:, :-1]) - seq[:, 1:, :d_seq]) ** 2).mean(-1)
        l_next = (err * ok).sum() / ok.sum().clamp(min=1)
        loss = l_mask + l_next
        opt.zero_grad(); loss.backward(); opt.step(); tot += [l_mask.item(), l_next.item()]; n += 1
    curve.append((tot / n).tolist())
    print(f"pretrain ep{ep} masked-MSE={tot[0]/n:.4f} next-MSE={tot[1]/n:.4f} ({time.time()-t0:.0f}s)", flush=True)
res["pretrain_curve"] = curve
pre_cur, pre_gru = [{k: v.clone() for k, v in mod.state_dict().items()} for mod in (pre.cur, pre.gru)]
del pre, dec_row, dec_next, opt


class Probe(nn.Module):
    """Frozen pretrained encoder (dense branch + GRU); only the head is trained."""
    def __init__(self, m):
        super().__init__(); self.m = m
        for p in [*m.cur.parameters(), *m.gru.parameters()]: p.requires_grad_(False)

    def train(self, mode=True):
        super().train(mode); self.m.cur.eval(); return self      # keep frozen BatchNorm statistics and no dropout

    def forward(self, *a): return self.m(*a)


def sub(idx, p, seed):          # same subsets as run_ssl.py for seeds 0-2
    r = np.random.default_rng(1000 + seed); k = max(50, int(p * len(idx)))
    return np.sort(r.choice(idx, k, replace=False))


def run_gru(mode, p, seed):
    tri, vai = sub(tr, p, seed), sub(va, p, seed)
    torch.manual_seed(seed); m = HistGRU(D, d_seq, K + 1)
    if mode != "scratch": m.cur.load_state_dict(pre_cur); m.gru.load_state_dict(pre_gru)
    if mode == "probe": m = Probe(m)
    small = p <= 0.05
    fit(m, Z, y, tri, vai, mk_seq, epochs=40 if small else 12, lr=5e-4 if mode == "ssl" else 1e-3,
        bs=256 if small else 1024, seed=seed, verbose=False, patience=5)
    return c.metrics(y[te], predict(m, Z, te, mk_seq))


def run_mlp(p, seed):
    tri, vai = sub(tr, p, seed), sub(va, p, seed)
    torch.manual_seed(seed); m = MLP(Z.shape[1]); small = p <= 0.05
    fit(m, Z, y, tri, vai, mk_mlp, epochs=40 if small else 12, bs=256 if small else 1024, seed=seed, verbose=False, patience=5)
    return c.metrics(y[te], predict(m, Z, te, mk_mlp))


def run_xgb(p, seed):
    tri, vai = sub(tr, p, seed), sub(va, p, seed); X = d["X"]
    prm = dict(objective="binary:logistic", eval_metric="aucpr", tree_method="hist", max_depth=7, eta=0.1, subsample=0.8,
               colsample_bytree=0.5, max_bin=128, nthread=2, seed=seed)
    b = xgb.train(prm, xgb.DMatrix(X[tri], label=y[tri]), 600, evals=[(xgb.DMatrix(X[vai], label=y[vai]), "v")],
                  early_stopping_rounds=40, verbose_eval=False)
    return c.metrics(y[te], b.predict(xgb.DMatrix(X[te]), iteration_range=(0, b.best_iteration + 1)))


def paired(a, b):
    """Mean paired AUPRC difference over seeds (same labelled subset per seed) with a t 95% CI."""
    dl = np.array([r["auprc"] for r in a]) - np.array([r["auprc"] for r in b]); n = len(dl)
    half = float(stats.t.ppf(0.975, n - 1) * dl.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
    return dict(mean=float(dl.mean()), lo=float(dl.mean() - half), hi=float(dl.mean() + half))


methods = [("xgb", run_xgb), ("mlp_scratch", run_mlp), ("gru_scratch", lambda p, s: run_gru("scratch", p, s)),
           ("gru_ssl", lambda p, s: run_gru("ssl", p, s)), ("gru_probe", lambda p, s: run_gru("probe", p, s))]
for p, n_seeds in FRACS:
    for name, fn in methods:
        t0 = time.time(); runs = [fn(p, s) for s in range(n_seeds)]
        a = [r["auprc"] for r in runs]
        res[f"{name}|{p}"] = dict(runs=runs, auprc_mean=float(np.mean(a)), auprc_std=float(np.std(a)),
                                  rec_fpr1_mean=float(np.mean([r["rec_fpr1"] for r in runs])))
        print(f"{name:12s} p={p:<5} AUPRC {np.mean(a):.3f} ± {np.std(a):.3f} ({time.time()-t0:.0f}s)", flush=True)
        json.dump(res, open(OUTF, "w"), indent=1)
    for other in ("gru_ssl", "gru_probe"):
        res[f"delta_{other}-gru_scratch|{p}"] = paired(res[f"{other}|{p}"]["runs"], res[f"gru_scratch|{p}"]["runs"])
    print("  paired vs scratch:", {k.split("|")[0]: round(v["mean"], 4) for k, v in res.items() if k.startswith("delta") and k.endswith(f"|{p}")}, flush=True)
    json.dump(res, open(OUTF, "w"), indent=1)
print("DONE")
