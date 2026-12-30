"""Neural models (MLP, GRU and Transformer over the client history), losses, training loop and sequence batches."""
import sys, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import common as c
from sklearn.metrics import average_precision_score
torch.set_num_threads(2)

SEQ_NAMES = (["TransactionAmt", "ProductCD", "card1", "card2", "card3", "card4", "card5", "card6", "addr1", "addr2",
              "dist1", "P_emaildomain"] + [f"C{i}" for i in range(1, 15)] + [f"D{i}" for i in range(1, 16)])


def focal_loss(logit, y, gamma=2.0, alpha=0.25):
    p = torch.sigmoid(logit)
    ce = F.binary_cross_entropy_with_logits(logit, y, reduction="none")
    pt = p * y + (1 - p) * (1 - y)
    a = alpha * y + (1 - alpha) * (1 - y)
    return (a * (1 - pt) ** gamma * ce).mean()


class MLP(nn.Module):
    def __init__(self, d_in, h=(512, 256, 128), p=0.2):
        super().__init__()
        L, last = [], d_in
        for k in h:
            L += [nn.Linear(last, k), nn.BatchNorm1d(k), nn.ReLU(), nn.Dropout(p)]; last = k
        self.enc = nn.Sequential(*L); self.out = nn.Linear(last, 1); self.dim = last

    def forward(self, x):
        return self.out(self.enc(x)).squeeze(-1)


class HistGRU(nn.Module):
    """Current-row MLP embedding + GRU over the K previous same-entity transactions."""
    def __init__(self, d_in, d_seq, K, hid=64):
        super().__init__()
        self.K = K
        self.cur = nn.Sequential(nn.Linear(d_in, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.2),
                                 nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU())
        if K > 0:
            self.gru = nn.GRU(d_seq + 2, hid, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(128 + (hid if K > 0 else 0), 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x, seq=None):
        h = self.cur(x)
        if self.K > 0:
            _, hn = self.gru(seq)
            h = torch.cat([h, hn[-1]], 1)
        return self.head(h).squeeze(-1)


class HistTransformer(HistGRU):
    """HistGRU with a Transformer encoder in place of the GRU: 2 layers, 4 heads, padding masked, last step read out."""
    def __init__(self, d_in, d_seq, K, hid=64):
        super().__init__(d_in, d_seq, K, hid)
        del self.gru
        self.inp = nn.Linear(d_seq + 2, hid); self.pos = nn.Parameter(0.02 * torch.randn(1, K, hid))
        layer = nn.TransformerEncoderLayer(hid, 4, 2 * hid, dropout=0.1, batch_first=True, norm_first=True)
        self.trf = nn.TransformerEncoder(layer, 2, norm=nn.LayerNorm(hid), enable_nested_tensor=False)

    def forward(self, x, seq):
        n = seq[..., -1].sum(1)                     # valid steps per row (last field: validity flag)
        z = torch.zeros(len(seq), self.pos.shape[-1]); lo = 0
        for L in sorted({1, 2, 4, seq.shape[1]}):   # rows grouped by length, so that padding costs little
            i = torch.where((n > lo) & (n <= L))[0]; lo = L
            if len(i):
                q = seq[i, -L:]
                z = z.index_copy(0, i, self.trf(self.inp(q) + self.pos[:, -L:], src_key_padding_mask=q[..., -1] == 0)[:, -1])
        return self.head(torch.cat([self.cur(x), z], 1)).squeeze(-1)


def seq_setup(d, Zt, names, Kmax):
    """Tensors for history sequences: selected per-step fields, previous-row index (nearest first), timestamps."""
    import pandas as pd
    seq_cols = [names.index(n) for n in SEQ_NAMES if n in names]
    hist = c.history_index(pd.DataFrame({"uid": d["uid"]}), Kmax)
    return Zt[:, torch.tensor(seq_cols)], torch.from_numpy(hist), torch.from_numpy(d["dt"].astype(np.float32)), len(seq_cols)


def seq_batcher(Zt, Zs, histt, dt, K, cols=None):
    """Batch -> (current row, sequence of K previous rows and the current row, oldest first, zero padded)."""
    def mk(b):
        x = Zt[b] if cols is None else Zt[b][:, cols]
        if K == 0: return (x,)
        h = histt[b][:, :K]                         # nearest first
        valid = (h >= 0)
        hh = torch.where(valid, h, torch.zeros_like(h))
        feat = Zs[hh] * valid.unsqueeze(-1)
        gap = torch.log1p((dt[b].unsqueeze(1) - dt[hh]).clamp(min=0) / 3600.0) * valid
        seq = torch.cat([feat, gap.unsqueeze(-1), valid.float().unsqueeze(-1)], -1)
        seq = torch.flip(seq, [1])                  # oldest first, most recent last
        cur = torch.cat([Zs[b], torch.zeros(len(b), 1), torch.ones(len(b), 1)], -1).unsqueeze(1)
        return (x, torch.cat([seq, cur], 1))
    return mk


def predict(model, Z, idx, make_batch=None, bs=8192):
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(idx), bs):
            b = idx[i:i + bs]
            out.append(torch.sigmoid(model(*make_batch(b))).numpy())
    return np.concatenate(out)


def fit(model, Z, y, tr_idx, va_idx, make_batch, loss="bce", epochs=10, lr=1e-3, bs=1024, seed=0, pos_weight=1.0,
        verbose=True, patience=3, wd=1e-4):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    best, best_state, bad = -1, None, 0
    yt = torch.from_numpy(y.astype(np.float32))
    for ep in range(epochs):
        model.train(); t0 = time.time()
        perm = rng.permutation(tr_idx)
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            if len(b) < 8: continue
            logit = model(*make_batch(b)); yb = yt[b]
            if loss == "focal": l = focal_loss(logit, yb)
            elif loss == "weighted":
                l = F.binary_cross_entropy_with_logits(logit, yb, pos_weight=torch.tensor(pos_weight))
            else: l = F.binary_cross_entropy_with_logits(logit, yb)
            opt.zero_grad(); l.backward(); opt.step()
        s = predict(model, Z, va_idx, make_batch)
        ap = average_precision_score(y[va_idx], s)
        if verbose: print(f"  ep{ep} val_auprc={ap:.4f} ({time.time()-t0:.0f}s)", flush=True)
        if ap > best: best, bad = ap, 0; best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience: break
    model.load_state_dict(best_state)
    return best
