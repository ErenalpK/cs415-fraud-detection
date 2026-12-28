"""Compare the frauds caught by the tuned XGBoost and MLP + GRU at 1% FPR on test."""
import json, numpy as np, pandas as pd
import common as c

d = c.build(); sp, y, f = d["split"], d["y"], list(d["feats"])
te, tr = np.where(sp == 2)[0], np.where(sp == 0)[0]
S = {m: np.load(f"{c.OUT}/tune_{m}_scores.npz") for m in ("xgb", "gru")}
assert all((S[m]["y_te"] == y[te]).all() for m in S)
# raw ProductCD, sorted as in load_raw()
raw = pd.read_csv(f"{c.DATA}/tt.csv", usecols=["TransactionDT", "ProductCD"]).sort_values("TransactionDT", kind="stable")
prod = raw["ProductCD"].values[te]
assert (raw["TransactionDT"].values[te] == d["dt"][te]).all()

X = d["X"][te]; col = lambda n: X[:, f.index(n)]
amt, n_prev, dt_prev = col("TransactionAmt"), col("h_n_prev"), col("h_dt_prev") / 3600
in_train = np.isin(d["uid"][te], d["uid"][tr])
yt = y[te]
hit = {m: S[m]["te"] > np.quantile(S[m]["te"][yt == 0], 0.99) for m in S}
fraud = yt == 1
groups = {"both": hit["xgb"] & hit["gru"], "xgb_only": hit["xgb"] & ~hit["gru"],
          "gru_only": ~hit["xgb"] & hit["gru"], "neither": ~hit["xgb"] & ~hit["gru"]}
res = {"n_fraud": int(fraud.sum()), "fpr_check": {m: float(hit[m][yt == 0].mean()) for m in S}, "groups": {}, "examples": {}}
for k, g in groups.items():
    g = g & fraud
    pc = pd.Series(prod[g]).value_counts(normalize=True)
    res["groups"][k] = dict(n=int(g.sum()), median_amt=float(np.median(amt[g])), no_history=float((n_prev[g] == 0).mean()),
                            median_n_prev=float(np.median(n_prev[g])), entity_in_train=float(in_train[g].mean()),
                            top_product=pc.index[0], top_product_share=float(pc.iloc[0]), product_C=float(pc.get("C", 0.0)))
# all transactions, for reference
pc = pd.Series(prod[fraud]).value_counts(normalize=True)
res["all_fraud"] = dict(median_amt=float(np.median(amt[fraud])), no_history=float((n_prev[fraud] == 0).mean()),
                        entity_in_train=float(in_train[fraud].mean()), product_C=float(pc.get("C", 0.0)))
# top frauds that only one model catches
leg = {m: np.sort(S[m]["te"][yt == 0]) for m in S}
fpr_of = lambda m, i: float(1 - np.searchsorted(leg[m], S[m]["te"][i]) / len(leg[m]))   # share of legit scored higher
for k, m in [("xgb_only", "xgb"), ("gru_only", "gru")]:
    idx = np.where(groups[k] & fraud)[0]
    top = idx[np.argsort(-S[m]["te"][idx])[:3]]
    res["examples"][k] = [dict(amt=float(amt[i]), product=str(prod[i]), n_prev=int(n_prev[i]),
                               hours_since_prev=None if np.isnan(dt_prev[i]) else round(float(dt_prev[i]), 1),
                               entity_in_train=bool(in_train[i]), fpr_xgb=round(fpr_of("xgb", i), 4), fpr_gru=round(fpr_of("gru", i), 4))
                          for i in top]
assert sum(v["n"] for v in res["groups"].values()) == res["n_fraud"]
json.dump(res, open(f"{c.OUT}/errors_results.json", "w"), indent=1)
print(json.dumps(res, indent=1))
