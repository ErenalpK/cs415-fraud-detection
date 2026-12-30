"""Bootstrap intervals, rank fusion, overlap and latency for the models with configurations fixed by hand."""
import sys, json, time, numpy as np, torch
import common as c
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_curve
bs = np.load(c.OUT + "/baseline_test_scores.npz"); ns = np.load(c.OUT + "/nn_test_scores.npz"); y = bs["y"]
S = {"logreg_hist": bs["logreg_hist"], "xgb_base": bs["xgb_base"], "xgb_hist": bs["xgb_hist"]}
for k in ["mlp_bce", "mlp_focal", "gru_K0", "gru_K3", "gru_K10", "gru_K20"]: S[k] = ns[k]
out = {"ci": {}, "fusion": {}, "overlap": {}, "latency_ms": {}}
# bootstrap 95% CI of AUPRC (same resamples for all models -> paired differences possible)
rng = np.random.default_rng(0); B = 300; n = len(y); idxs = [rng.integers(0, n, n) for _ in range(B)]
boot = {k: np.array([average_precision_score(y[i], s[i]) for i in idxs]) for k, s in S.items()}
for k, v in boot.items(): out["ci"][k] = [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
def paired(a, b):
    dlt = boot[a] - boot[b]; return dict(mean=float(dlt.mean()), lo=float(np.percentile(dlt, 2.5)), hi=float(np.percentile(dlt, 97.5)))
out["paired"] = {"xgb_hist-mlp_bce": paired("xgb_hist", "mlp_bce"), "xgb_hist-gru_K3": paired("xgb_hist", "gru_K3"),
                 "xgb_hist-xgb_base": paired("xgb_hist", "xgb_base"), "gru_K3-gru_K0": paired("gru_K3", "gru_K0")}
# rank-average fusion (no tuned weights)
r = lambda s: rankdata(s) / len(s)
for k in ["mlp_bce", "mlp_focal", "gru_K0", "gru_K3", "gru_K10", "gru_K20"]:
    f = 0.5 * r(S["xgb_hist"]) + 0.5 * r(S[k])
    m = c.metrics(y, f); out["fusion"]["xgb_hist+" + k] = m
    fb = np.array([average_precision_score(y[i], f[i]) for i in idxs]); d = fb - boot["xgb_hist"]
    out["fusion"]["xgb_hist+" + k]["delta_auprc_vs_xgb"] = dict(mean=float(d.mean()), lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5)))
# overlap of detected frauds at 1% FPR threshold (test-score based threshold)
def tp_set(s):
    thr = np.quantile(s[y == 0], 0.99); return set(np.where((s > thr) & (y == 1))[0])
A = tp_set(S["xgb_hist"])
for k in ["logreg_hist", "mlp_bce", "gru_K3", "gru_K10"]:
    Bs = tp_set(S[k]); out["overlap"]["xgb_hist|" + k] = dict(jaccard=len(A & Bs) / len(A | Bs), n_xgb=len(A), n_other=len(Bs), n_both=len(A & Bs))
# latency: single-transaction CPU inference (architecture-only, random weights)
import xgboost as xgb, importlib
from nnlib import MLP, HistGRU
torch.set_num_threads(1)
d = c.build(); f = list(d["feats"]); Xrow = d["X"][:200]
bst = xgb.Booster(); bst.load_model(c.OUT + "/xgb_hist.json"); bst.set_param({"nthread": 1})
t = []
for i in range(200):
    dm = xgb.DMatrix(Xrow[i:i + 1]); t0 = time.perf_counter(); bst.predict(dm); t.append(time.perf_counter() - t0)
out["latency_ms"]["xgboost_800trees_single_txn"] = float(np.median(t) * 1e3)
D = 500; m = MLP(D).eval(); x = torch.randn(1, D); t = []
with torch.no_grad():
    for _ in range(300):
        t0 = time.perf_counter(); m(x); t.append(time.perf_counter() - t0)
out["latency_ms"]["mlp_single_txn"] = float(np.median(t) * 1e3)
for K in [3, 10, 20]:
    g = HistGRU(D, 41, K + 1).eval(); x = torch.randn(1, D); sq = torch.randn(1, K + 1, 43); t = []
    with torch.no_grad():
        for _ in range(300):
            t0 = time.perf_counter(); g(x, sq); t.append(time.perf_counter() - t0)
    out["latency_ms"][f"gru_K{K}_single_txn"] = float(np.median(t) * 1e3)
json.dump(out, open(c.OUT + "/extras.json", "w"), indent=1)
print(json.dumps(out, indent=1)[:3500])
