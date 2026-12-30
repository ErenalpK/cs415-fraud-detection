"""Logistic regression and XGBoost with fixed configurations, with and without history aggregates."""
import sys, time, json, numpy as np
import common as c
import xgboost as xgb
from sklearn.linear_model import LogisticRegression

d = c.build(); X, y, sp = d["X"], d["y"], d["split"]; feats = list(d["feats"])
tr, va, te = sp == 0, sp == 1, sp == 2
res, preds = {}, {}

# logistic regression (standardised, imputed)
Z, names = c.nn_matrix(d)
base_idx = [i for i, n in enumerate(names) if n not in c.HIST_COLS and not any(n == h + "_isna" for h in c.HIST_COLS)]
for tag, idx in [("logreg_base", base_idx), ("logreg_hist", list(range(Z.shape[1])))]:
    t0 = time.time()
    m = LogisticRegression(max_iter=300, C=0.05, solver="lbfgs", n_jobs=2)
    m.fit(Z[tr][:, idx], y[tr])
    s_va, s_te = m.predict_proba(Z[va][:, idx])[:, 1], m.predict_proba(Z[te][:, idx])[:, 1]
    res[tag] = dict(val=c.metrics(y[va], s_va), test=c.metrics(y[te], s_te), sec=time.time() - t0)
    preds[tag] = s_te
    print(tag, res[tag], flush=True)
    json.dump(dict(results=res), open(c.OUT + "/baselines.json", "w"), indent=1)
del Z, m
import gc; gc.collect()

# XGBoost
fi_base = [i for i, n in enumerate(feats) if n not in c.HIST_COLS]
importance = None
for tag, idx in [("xgb_base", fi_base), ("xgb_hist", list(range(len(feats))))]:
    t0 = time.time()
    sel = (lambda A: A) if len(idx) == X.shape[1] else (lambda A: A[:, idx])
    dtr = xgb.DMatrix(sel(X[tr]), label=y[tr]); dva = xgb.DMatrix(sel(X[va]), label=y[va]); dte = xgb.DMatrix(sel(X[te]))
    p = dict(objective="binary:logistic", eval_metric="aucpr", tree_method="hist", max_depth=7, eta=0.1,
             subsample=0.8, colsample_bytree=0.5, min_child_weight=2, max_bin=128, nthread=2, seed=0)
    bst = xgb.train(p, dtr, 800, evals=[(dva, "val")], early_stopping_rounds=50, verbose_eval=100)
    s_va = bst.predict(dva, iteration_range=(0, bst.best_iteration + 1))
    s_te = bst.predict(dte, iteration_range=(0, bst.best_iteration + 1))
    res[tag] = dict(val=c.metrics(y[va], s_va), test=c.metrics(y[te], s_te), best_iter=int(bst.best_iteration), sec=time.time() - t0)
    preds[tag] = s_te
    print(tag, res[tag], flush=True)
    json.dump(dict(results=res), open(c.OUT + "/baselines.json", "w"), indent=1)
    if tag == "xgb_hist":
        sc = bst.get_score(importance_type="gain")
        importance = sorted(((feats[int(k[1:])], v) for k, v in sc.items()), key=lambda t: -t[1])[:20]
        bst.save_model(c.OUT + "/xgb_hist.json")
    del dtr, dva, dte, bst; gc.collect()

json.dump(dict(results=res, importance=importance), open(c.OUT + "/baselines.json", "w"), indent=1)
np.savez(c.OUT + "/baseline_test_scores.npz", y=y[te], **preds)
print("DONE")
