"""PaySim: XGBoost by input set and logistic regression, showing how the balance fields leak the label."""
import sys, json, time, numpy as np, pandas as pd, gc
import common as c
import xgboost as xgb
from sklearn.linear_model import LogisticRegression

df = pd.read_csv(c.DATA + "/ps.csv", dtype={"step": "int16", "amount": "float32", "oldbalanceOrg": "float32",
        "newbalanceOrig": "float32", "oldbalanceDest": "float32", "newbalanceDest": "float32", "isFraud": "int8"})
df = df.sort_values("step", kind="stable").reset_index(drop=True)
n = len(df); n_tr, n_va = int(.7 * n), int(.15 * n)
split = np.array([0] * n_tr + [1] * n_va + [2] * (n - n_tr - n_va), dtype=np.int8)
y = df["isFraud"].values
info = {k: dict(n=int((split == k).sum()), fraud=int(y[split == k].sum()), rate=float(y[split == k].mean()),
                step_min=int(df.step[split == k].min()), step_max=int(df.step[split == k].max())) for k in range(3)}
print(info, flush=True)

typ = pd.get_dummies(df["type"]).astype("float32")
F = pd.DataFrame({"amount": df["amount"], "hour": (df["step"] % 24).astype("float32")})
F = pd.concat([F, typ], axis=1)
bal = pd.DataFrame({"oldbalanceOrg": df["oldbalanceOrg"], "newbalanceOrig": df["newbalanceOrig"],
                    "oldbalanceDest": df["oldbalanceDest"], "newbalanceDest": df["newbalanceDest"]})
err = pd.DataFrame({"errOrig": (df["newbalanceOrig"] + df["amount"] - df["oldbalanceOrg"]).astype("float32"),
                    "errDest": (df["oldbalanceDest"] + df["amount"] - df["newbalanceDest"]).astype("float32")})
# causal history of the entities (strictly earlier transactions)
od = pd.factorize(df["nameDest"])[0]; oo = pd.factorize(df["nameOrig"])[0]
H = pd.DataFrame({"dest_n_prev": pd.Series(od).groupby(od).cumcount().astype("float32"),
                  "orig_n_prev": pd.Series(oo).groupby(oo).cumcount().astype("float32")})
g = pd.Series(df["amount"].values).groupby(od)
H["dest_amt_prev_mean"] = ((g.cumsum() - df["amount"]) / H["dest_n_prev"].replace(0, np.nan)).fillna(0).astype("float32")
H["dest_dt_prev"] = (df["step"] - pd.Series(df["step"].values).groupby(od).shift(1)).fillna(-1).astype("float32")
del df; gc.collect()

sets = {"type+amount": F, "+balances": pd.concat([F, bal], axis=1), "+balances+errors": pd.concat([F, bal, err], axis=1),
        "+balances+errors+history": pd.concat([F, bal, err, H], axis=1), "amount+history(no balances)": pd.concat([F, H], axis=1)}
tr, va, te = split == 0, split == 1, split == 2
res = {"split": info}; scores = {"y": y[te]}
for tag, X in sets.items():
    Xv = X.values.astype(np.float32); t0 = time.time()
    dtr = xgb.DMatrix(Xv[tr], label=y[tr]); dva = xgb.DMatrix(Xv[va], label=y[va]); dte = xgb.DMatrix(Xv[te])
    p = dict(objective="binary:logistic", eval_metric="aucpr", tree_method="hist", max_depth=6, eta=0.1, subsample=0.8,
             colsample_bytree=0.8, max_bin=128, nthread=2, seed=0, scale_pos_weight=1.0)
    b = xgb.train(p, dtr, 400, evals=[(dva, "val")], early_stopping_rounds=30, verbose_eval=False)
    sv = b.predict(dva, iteration_range=(0, b.best_iteration + 1)); st = b.predict(dte, iteration_range=(0, b.best_iteration + 1))
    res["xgb|" + tag] = dict(val=c.metrics(y[va], sv), test=c.metrics(y[te], st), best_iter=int(b.best_iteration), sec=time.time() - t0)
    scores["xgb|" + tag] = st
    print(tag, res["xgb|" + tag], flush=True)
    json.dump(res, open(c.OUT + "/paysim_results.json", "w"), indent=1)
# logistic regression on the richest set
X = sets["+balances+errors+history"]; Xv = np.sign(X.values) * np.log1p(np.abs(X.values)); mu, sd = Xv[tr].mean(0), Xv[tr].std(0) + 1e-6
Xv = ((Xv - mu) / sd).astype(np.float32)
m = LogisticRegression(max_iter=300, C=0.1).fit(Xv[tr], y[tr])
sv, st = m.predict_proba(Xv[va])[:, 1], m.predict_proba(Xv[te])[:, 1]
res["logreg|+balances+errors+history"] = dict(val=c.metrics(y[va], sv), test=c.metrics(y[te], st)); scores["logreg"] = st
print(res["logreg|+balances+errors+history"], flush=True)
json.dump(res, open(c.OUT + "/paysim_results.json", "w"), indent=1)
np.savez(c.OUT + "/paysim_test_scores.npz", **scores)
print("DONE")
