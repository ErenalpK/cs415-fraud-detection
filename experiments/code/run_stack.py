"""Late fusion of the tuned models: logistic stacker and weighted rank average, both fitted on validation."""
import json, numpy as np
from scipy.stats import rankdata
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score as ap
import common as c

S = {f: np.load(f"{c.OUT}/tune_{f}_scores.npz") for f in ("logreg", "xgb", "mlp", "gru")}
y_va, y_te = S["xgb"]["y_va"], S["xgb"]["y_te"]
lg = lambda s: logit(np.clip(s, 1e-6, 1 - 1e-6))
rk = lambda s: rankdata(s) / len(s)
rng = np.random.default_rng(0); idxs = [rng.integers(0, len(y_te), len(y_te)) for _ in range(300)]
boot = lambda s: np.array([ap(y_te[i], s[i]) for i in idxs])
b_xgb = boot(S["xgb"]["te"])
res = {"single": {f: c.metrics(y_te, S[f]["te"]) for f in S}, "stack": {}, "weighted": {}}

def delta(s):
    dl = boot(s) - b_xgb
    return dict(mean=float(dl.mean()), lo=float(np.percentile(dl, 2.5)), hi=float(np.percentile(dl, 97.5)))

for combo in [("xgb", "gru"), ("xgb", "mlp"), ("xgb", "mlp", "gru"), ("logreg", "xgb", "mlp", "gru")]:
    key = "+".join(combo)
    m = LogisticRegression(C=1.0, max_iter=1000).fit(np.c_[[lg(S[f]["va"]) for f in combo]].T, y_va)
    s_te = m.predict_proba(np.c_[[lg(S[f]["te"]) for f in combo]].T)[:, 1]
    res["stack"][key] = dict(test=c.metrics(y_te, s_te), coef=dict(zip(combo, m.coef_[0].round(3).tolist())), delta_vs_xgb=delta(s_te))
    print("stack", key, round(res["stack"][key]["test"]["auprc"], 4), res["stack"][key]["delta_vs_xgb"], flush=True)

for other in ("gru", "mlp"):
    grid = np.linspace(0, 1, 21)
    w = float(grid[np.argmax([ap(y_va, g * rk(S["xgb"]["va"]) + (1 - g) * rk(S[other]["va"])) for g in grid])])
    s_te = w * rk(S["xgb"]["te"]) + (1 - w) * rk(S[other]["te"])
    res["weighted"][f"xgb+{other}"] = dict(w_xgb=w, test=c.metrics(y_te, s_te), delta_vs_xgb=delta(s_te))
    print("weighted", other, w, round(res["weighted"][f"xgb+{other}"]["test"]["auprc"], 4), flush=True)

json.dump(res, open(f"{c.OUT}/stack_results.json", "w"), indent=1)
print("DONE")
