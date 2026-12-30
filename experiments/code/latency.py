"""Single-transaction CPU latency (one thread, median of 300 calls).

Networks use random weights, since latency depends only on the architecture."""
import os, time, json, numpy as np, torch
import common as c, xgboost as xgb
from nnlib import MLP, HistGRU, HistTransformer
torch.set_num_threads(1)
out = {}
d = c.build(); X = d["X"][:300]
dms = [xgb.DMatrix(X[i:i + 1]) for i in range(300)]

def med(fn, n=300):
    t = []
    for _ in range(n):
        t0 = time.perf_counter(); fn(); t.append(time.perf_counter() - t0)
    return float(np.median(t) * 1e3)

def xgb_ms(bst):
    bst.set_param({"nthread": 1}); it = iter(range(10**9))
    return med(lambda: bst.predict(dms[next(it) % 300]))

bst = xgb.Booster(); bst.load_model(c.OUT + "/xgb_hist.json"); out["xgb_trees"] = int(bst.num_boosted_rounds())
out["xgboost"] = xgb_ms(bst)

# tuned XGBoost
cfg = json.load(open(c.OUT + "/tune_xgb.json"))["best_cfg"]; f = c.CACHE + "/xgb_tuned.json"
if not os.path.exists(f):
    sp, y = d["split"], d["y"]; tr, va = np.where(sp == 0)[0], np.where(sp == 1)[0]
    p = dict(objective="binary:logistic", eval_metric="aucpr", tree_method="hist", max_bin=128, nthread=8, seed=0, **cfg)
    b = xgb.train(p, xgb.DMatrix(d["X"][tr], label=y[tr]), 1500, evals=[(xgb.DMatrix(d["X"][va], label=y[va]), "val")],
                  early_stopping_rounds=50, verbose_eval=False)
    b[: b.best_iteration + 1].save_model(f)
bst = xgb.Booster(); bst.load_model(f); out["tuned_xgb_trees"] = int(bst.num_boosted_rounds()); out["tuned_xgb_depth"] = cfg["max_depth"]
out["tuned_xgboost"] = xgb_ms(bst)

D = 732; m = MLP(D).eval(); x = torch.randn(1, D)
Z, names = c.nn_matrix(d); Dt = Z.shape[1]; Db = sum(n.replace("_isna", "") not in c.HIST_COLS for n in names)
tg = json.load(open(c.OUT + "/tune_gru.json"))["best_cfg"]; tm = json.load(open(c.OUT + "/tune_mlp.json"))["best_cfg"]
with torch.no_grad():
    out["mlp"] = med(lambda: m(x))
    for K in (3, 10, 20):
        g = HistGRU(D, 41, K + 1).eval(); sq = torch.randn(1, K + 1, 43); out[f"gru_K{K}"] = med(lambda: g(x, sq))
    mt = MLP(Dt, tuple(tm["h"]), tm["p"]).eval(); xt = torch.randn(1, Dt); out["tuned_mlp"] = med(lambda: mt(xt))
    gt = HistGRU(Db, 41, tg["K"] + 1, hid=tg["hid"]).eval(); xb = torch.randn(1, Db); sq = torch.randn(1, tg["K"] + 1, 43)
    out[f"tuned_gru_K{tg['K']}"] = med(lambda: gt(xb, sq))
    tt = json.load(open(c.OUT + "/tune_trf.json"))["best_cfg"]; sq = torch.randn(1, tt["K"] + 1, 43); sq[..., -1] = 1  # full history
    ft = HistTransformer(Db, 41, tt["K"] + 1, hid=tt["hid"]).eval(); out[f"tuned_trf_K{tt['K']}"] = med(lambda: ft(xb, sq))
json.dump(out, open(c.OUT + "/latency.json", "w"), indent=1); print(out)
