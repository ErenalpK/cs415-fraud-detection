"""Controls for the GRU pretraining study: matched learning rates and a frozen random encoder.

Usage: python run_ssl_controls.py {scratch_lr5e-4|ssl_lr1e-3|probe_random|ssl_lr5e-4}
Same labelled subsets and seeds as run_gru_ssl.py; the last mode repeats its pretrained runs as a check."""
import sys, json, time, numpy as np, torch, torch.nn as nn
import common as c
from nnlib import *

MODE = sys.argv[1]
K, PRE_EPOCHS = 10, 6
FRACS = [(0.01, 5), (0.05, 5), (0.20, 5), (1.0, 3)]
OUTF = f"{c.OUT}/ssl_control_{MODE}.json"
d = c.build(); y, sp = d["y"], d["split"]
Z, names = c.nn_matrix(d); Zt = torch.from_numpy(Z)
tr, va, te = [np.where(sp == k)[0] for k in range(3)]
base_cols = [i for i, n in enumerate(names) if n.replace("_isna", "") not in c.HIST_COLS]; D = len(base_cols)
Zs, histt, dt, d_seq = seq_setup(d, Zt, names, K)
mb = seq_batcher(Zt, Zs, histt, dt, K, torch.tensor(base_cols))
res = {}


def pretrain():
    """Same procedure and seed as run_gru_ssl.py."""
    torch.manual_seed(0); pre = HistGRU(D, d_seq, K + 1)
    dec_row, dec_next = nn.Linear(128, D), nn.Linear(pre.gru.hidden_size, d_seq)
    params = [*pre.cur.parameters(), *pre.gru.parameters(), *dec_row.parameters(), *dec_next.parameters()]
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-4); rng = np.random.default_rng(0); curve = []
    for ep in range(PRE_EPOCHS):
        pre.train(); perm = rng.permutation(tr); tot = np.zeros(2); n = 0
        for i in range(0, len(perm), 1024):
            x, seq = mb(perm[i:i + 1024]); m = torch.rand_like(x) < 0.25
            l_mask = ((dec_row(pre.cur(x.masked_fill(m, 0.0))) - x) ** 2)[m].mean()
            out, _ = pre.gru(seq); ok = seq[:, :-1, -1] * seq[:, 1:, -1]
            err = ((dec_next(out[:, :-1]) - seq[:, 1:, :d_seq]) ** 2).mean(-1)
            l_next = (err * ok).sum() / ok.sum().clamp(min=1); loss = l_mask + l_next
            opt.zero_grad(); loss.backward(); opt.step(); tot += [l_mask.item(), l_next.item()]; n += 1
        curve.append((tot / n).tolist())
    res["pretrain_curve"] = curve; print("pretrain", np.round(curve[-1], 4), flush=True)
    return [{k: v.clone() for k, v in mod.state_dict().items()} for mod in (pre.cur, pre.gru)]


class Probe(nn.Module):
    """Frozen encoder; only the head is trained."""
    def __init__(self, m):
        super().__init__(); self.m = m
        for p in [*m.cur.parameters(), *m.gru.parameters()]: p.requires_grad_(False)

    def train(self, mode=True):
        super().train(mode); self.m.cur.eval(); return self

    def forward(self, *a): return self.m(*a)


def calibrate_bn(m):
    """Give a random encoder BatchNorm statistics from unlabelled training rows (no weight is trained)."""
    for b in m.modules():
        if isinstance(b, nn.BatchNorm1d): b.reset_running_stats(); b.momentum = None      # cumulative average
    m.train(); rows = np.random.default_rng(0).permutation(tr)[:102400]
    with torch.no_grad():
        for i in range(0, len(rows), 1024): m(*mb(rows[i:i + 1024]))


def sub(idx, p, seed):
    r = np.random.default_rng(1000 + seed); k = max(50, int(p * len(idx)))
    return np.sort(r.choice(idx, k, replace=False))


state = pretrain() if MODE.startswith("ssl") else None
lr = {"scratch_lr5e-4": 5e-4, "ssl_lr1e-3": 1e-3, "probe_random": 1e-3, "ssl_lr5e-4": 5e-4}[MODE]
for p, n_seeds in FRACS:
    runs = []; t0 = time.time(); small = p <= 0.05
    for s in range(n_seeds):
        tri, vai = sub(tr, p, s), sub(va, p, s)
        torch.manual_seed(s); m = HistGRU(D, d_seq, K + 1)
        if state: m.cur.load_state_dict(state[0]); m.gru.load_state_dict(state[1])
        if MODE == "probe_random": calibrate_bn(m); m = Probe(m)
        fit(m, Z, y, tri, vai, mb, epochs=40 if small else 12, lr=lr, bs=256 if small else 1024, seed=s, verbose=False, patience=5)
        runs.append(c.metrics(y[te], predict(m, Z, te, mb)))
    a = [r["auprc"] for r in runs]; res[str(p)] = dict(runs=runs, auprc_mean=float(np.mean(a)), auprc_std=float(np.std(a, ddof=1)))
    print(MODE, p, np.round(a, 4), f"mean {np.mean(a):.4f} ({time.time()-t0:.0f}s)", flush=True)
    json.dump(res, open(OUTF, "w"), indent=1)
print("DONE")
