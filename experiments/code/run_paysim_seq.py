"""Neural models on PaySim, with and without the leaking balance fields.

History is built per destination account, because origin accounts almost never repeat."""
import json, time, numpy as np, pandas as pd, torch, torch.nn as nn
import common as c
from nnlib import *

K = 5
df = pd.read_csv(c.DATA + "/ps.csv", dtype={"step": "int16", "amount": "float32", "oldbalanceOrg": "float32",
        "newbalanceOrig": "float32", "oldbalanceDest": "float32", "newbalanceDest": "float32", "isFraud": "int8"})
df = df.sort_values("step", kind="stable").reset_index(drop=True)
n = len(df); n_tr, n_va = int(.7 * n), int(.15 * n)
sp = np.array([0] * n_tr + [1] * n_va + [2] * (n - n_tr - n_va), dtype=np.int8)
tr, va, te = [np.where(sp == k)[0] for k in range(3)]
y = df["isFraud"].values

base = pd.concat([pd.DataFrame({"amount": df["amount"], "hour": (df["step"] % 24).astype("float32")}),
                  pd.get_dummies(df["type"]).astype("float32")], axis=1)
bal = pd.DataFrame({"oldbalanceOrg": df["oldbalanceOrg"], "newbalanceOrig": df["newbalanceOrig"],
                    "oldbalanceDest": df["oldbalanceDest"], "newbalanceDest": df["newbalanceDest"],
                    "errOrig": df["newbalanceOrig"] + df["amount"] - df["oldbalanceOrg"],
                    "errDest": df["oldbalanceDest"] + df["amount"] - df["newbalanceDest"]})
histt = torch.from_numpy(c.history_index(pd.DataFrame({"uid": pd.factorize(df["nameDest"])[0]}), K))
dt = torch.from_numpy(df["step"].values.astype(np.float32) * 3600)     # seconds, so gaps are in hours
del df

def scale(F):
    x = np.sign(F.values) * np.log1p(np.abs(F.values))
    mu, sd = x[tr].mean(0), x[tr].std(0) + 1e-6
    return torch.from_numpy(np.clip((x - mu) / sd, -6, 6).astype(np.float32))

res = {"entity": "nameDest", "K": K}
for tag, F in [("no_balances", base), ("balances", pd.concat([base, bal], axis=1))]:
    Zt = scale(F); D = Zt.shape[1]
    runs = {"mlp": (MLP(D, (128, 64)), lambda b: (Zt[b],)),
            "gru": (HistGRU(D, D, K + 1), seq_batcher(Zt, Zt, histt, dt, K))}
    for name, (m, mb) in runs.items():
        torch.manual_seed(0); t0 = time.time()
        fit(m, Zt, y, tr, va, mb, epochs=5, bs=4096, patience=2, verbose=True)
        res[f"{name}|{tag}"] = dict(val=c.metrics(y[va], predict(m, Zt, va, mb)), test=c.metrics(y[te], predict(m, Zt, te, mb)), sec=time.time() - t0)
        print(name, tag, res[f"{name}|{tag}"]["test"], flush=True)
    # autoencoder on legitimate training rows; reconstruction error as the fraud score
    torch.manual_seed(0); h = max(4, D // 2)
    ae = nn.Sequential(nn.Linear(D, h), nn.ReLU(), nn.Linear(h, max(2, D // 4)), nn.ReLU(), nn.Linear(max(2, D // 4), h), nn.ReLU(), nn.Linear(h, D))
    opt = torch.optim.AdamW(ae.parameters(), lr=1e-3); legit = tr[y[tr] == 0]; rng = np.random.default_rng(0)
    for ep in range(3):
        for i in range(0, len(legit), 4096):
            x = Zt[legit[rng.integers(0, len(legit), 4096)]]
            l = ((ae(x) - x) ** 2).mean(); opt.zero_grad(); l.backward(); opt.step()
    with torch.no_grad():
        err = lambda idx: ((ae(Zt[idx]) - Zt[idx]) ** 2).mean(1).numpy()
        res[f"ae|{tag}"] = dict(val=c.metrics(y[va], err(va)), test=c.metrics(y[te], err(te)))
    print("ae", tag, res[f"ae|{tag}"]["test"], flush=True)
    json.dump(res, open(f"{c.OUT}/paysim_seq_results.json", "w"), indent=1)
print("DONE")
