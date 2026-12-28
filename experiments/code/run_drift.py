"""Temporal drift: training window, update with the validation month, and a train vs test classifier."""
import json, numpy as np, xgboost as xgb
from sklearn.metrics import average_precision_score as ap, roc_auc_score
import common as c

d = c.build(); X, y, sp, feats = d["X"], d["y"], d["split"], list(d["feats"])
day = (d["dt"] // 86400).astype(int)
tr, va, te = [np.where(sp == k)[0] for k in range(3)]
P = dict(objective="binary:logistic", eval_metric="aucpr", tree_method="hist", max_depth=7, eta=0.1, subsample=0.8,
         colsample_bytree=0.5, min_child_weight=2, max_bin=128, nthread=2, seed=0)
dva, dte = xgb.DMatrix(X[va], label=y[va]), xgb.DMatrix(X[te])
res = {"windows": {}}

def train(rows, rounds=800, early=True):
    dm = xgb.DMatrix(X[rows], label=y[rows])
    if early:
        b = xgb.train(P, dm, rounds, evals=[(dva, "val")], early_stopping_rounds=50, verbose_eval=False)
        return b, (0, b.best_iteration + 1)
    return xgb.train(P, dm, rounds, verbose_eval=False), (0, rounds)

# 1. training-window size
end = day[tr].max()
for W in (30, 60, 90, None):
    rows = tr if W is None else tr[day[tr] > end - W]
    b, it = train(rows)
    res["windows"]["all" if W is None else str(W)] = dict(
        days=int(end - day[rows].min() + 1), n=len(rows), rounds=it[1],
        val_auprc=float(ap(y[va], b.predict(dva, iteration_range=it))), test=c.metrics(y[te], b.predict(dte, iteration_range=it)))
    if W is None: base, base_it = b, it
    print("window", W, res["windows"]["all" if W is None else str(W)], flush=True)

# 2. sliding-window update: add the validation month, keep the number of rounds found with early stopping
upd, upd_it = train(np.r_[tr, va], rounds=base_it[1], early=False)
s_base, s_upd = base.predict(dte, iteration_range=base_it), upd.predict(dte, iteration_range=upd_it)
res["update"] = dict(base=c.metrics(y[te], s_base), train_plus_val=c.metrics(y[te], s_upd))
wk = (day[te] - day[te].min()) // 7
res["weekly"] = [dict(week=int(w), n=int((wk == w).sum()), fraud_rate=float(y[te][wk == w].mean()),
                      base=float(ap(y[te][wk == w], s_base[wk == w])), train_plus_val=float(ap(y[te][wk == w], s_upd[wk == w])))
                 for w in np.unique(wk) if (wk == w).sum() >= 1000]
# separate clients already seen in validation from new ones
uid_te = d["uid"][te]; uid_va = d["uid"][va]
groups = [("entity_seen_in_val", np.isin(uid_te, uid_va)), ("entity_fraud_in_val", np.isin(uid_te, uid_va[y[va] == 1])),
          ("entity_not_in_val", ~np.isin(uid_te, uid_va))]
res["update_by_entity"] = {k: dict(n=int(g.sum()), fraud=int(y[te][g].sum()), base=float(ap(y[te][g], s_base[g])),
                                   train_plus_val=float(ap(y[te][g], s_upd[g]))) for k, g in groups}
print("update", res["update"], flush=True); print("weekly", res["weekly"], flush=True); print("by entity", res["update_by_entity"], flush=True)

# 3. domain classifier: training rows (label 0) vs test rows (label 1), random 70/30 holdout
rows = np.r_[tr, te]; dom = np.r_[np.zeros(len(tr)), np.ones(len(te))]
hold = np.random.default_rng(0).random(len(rows)) < 0.3
pd_ = dict(objective="binary:logistic", tree_method="hist", max_depth=6, eta=0.1, max_bin=128, nthread=2, seed=0)
b = xgb.train(pd_, xgb.DMatrix(X[rows[~hold]], label=dom[~hold]), 200)
auc = float(roc_auc_score(dom[hold], b.predict(xgb.DMatrix(X[rows[hold]]))))
gain = b.get_score(importance_type="gain"); tot = sum(gain.values())
res["domain_classifier"] = dict(holdout_auc=auc, top=[(feats[int(k[1:])], round(v / tot, 4)) for k, v in sorted(gain.items(), key=lambda t: -t[1])[:10]])
print("domain classifier", res["domain_classifier"], flush=True)
json.dump(res, open(f"{c.OUT}/drift_results.json", "w"), indent=1)
print("DONE")
