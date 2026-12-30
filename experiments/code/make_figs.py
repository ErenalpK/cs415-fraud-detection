"""Draw the figures of the report from the saved results and scores."""
import sys, json, os, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, roc_curve
import common as c
O = c.OUT; FIG = os.path.join(c.REPORT, "figures"); os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5, "legend.fontsize": 6.5, "figure.dpi": 200,
                     "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})
COL = {"logreg": "#7f7f7f", "mlp": "#1f77b4", "xgb": "#d62728", "gru": "#2ca02c", "ssl": "#9467bd", "trf": "#ff7f0e"}
W = 3.4

# Fig: fraud rate over time + split boundaries
d = c.build(); dt, y, sp = d["dt"], d["y"], d["split"]; day = (dt // 86400).astype(int)
rate = np.array([y[day == k].mean() * 100 if (day == k).sum() else np.nan for k in range(day.max() + 1)])
cnt = np.array([(day == k).sum() for k in range(day.max() + 1)])
fig, ax = plt.subplots(figsize=(W, 1.9))
ax.bar(range(len(cnt)), cnt, color="#c7d3e3", width=1.0, label="transactions / day"); ax.set_xlabel("day"); ax.set_ylabel("transactions per day")
ax2 = ax.twinx(); ax2.spines["right"].set_visible(True)
ax2.plot(range(len(rate)), rate, color="#d62728", lw=0.9, label="fraud rate (%)"); ax2.set_ylabel("fraud rate (%)", color="#d62728")
for k, (a, b) in enumerate([(0, 1), (1, 2)]):
    ax.axvline(day[sp == b].min(), color="k", ls="--", lw=0.7)
ax.text(day[sp == 0].mean(), cnt.max() * 1.02, "train", ha="center", fontsize=7); ax.text(day[sp == 1].mean(), cnt.max() * 1.02, "val", ha="center", fontsize=7)
ax.text(day[sp == 2].mean(), cnt.max() * 1.02, "test", ha="center", fontsize=7)
fig.tight_layout(); fig.savefig(f"{FIG}/fraud_over_time.pdf"); plt.close(fig)

# Fig: history availability
f = list(d["feats"]); n_prev = d["X"][:, f.index("h_n_prev")]
fig, ax = plt.subplots(figsize=(W, 1.7))
bins = [0, 1, 2, 3, 5, 10, 20, 50, 1e9]; lab = ["0", "1", "2", "3-4", "5-9", "10-19", "20-49", "50+"]
h_all = np.histogram(n_prev, bins)[0] / len(n_prev) * 100
h_fr = np.histogram(n_prev[y == 1], bins)[0] / (y == 1).sum() * 100
xs = np.arange(len(lab)); ax.bar(xs - 0.2, h_all, 0.4, label="all transactions", color="#9bb7d4"); ax.bar(xs + 0.2, h_fr, 0.4, label="fraud transactions", color="#d62728")
ax.set_xticks(xs); ax.set_xticklabels(lab); ax.set_xlabel("number of earlier transactions of the same entity"); ax.set_ylabel("% of group"); ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(f"{FIG}/history_availability.pdf"); plt.close(fig)
json.dump(dict(frac_no_history=float((n_prev == 0).mean()), frac_ge5=float((n_prev >= 5).mean()), frac_ge20=float((n_prev >= 20).mean()),
               fraud_no_history=float((n_prev[y == 1] == 0).mean()), n_entities=int(len(np.unique(d["uid"]))),
               median_prev=float(np.median(n_prev))), open(f"{O}/history_stats.json", "w"), indent=1)

# Fig: PR curves + ROC on test
# tuned models of Table I, seed 0
tuned = {k: np.load(f"{O}/tune_{k}_scores.npz") for k in ("logreg", "xgb", "mlp", "gru", "trf")}
yt = tuned["xgb"]["y_te"]
curves = [("logreg", "Logistic reg."), ("xgb", "XGBoost"), ("mlp", "MLP"), ("gru", "MLP + GRU"), ("trf", "MLP + Transformer")]
fig, axs = plt.subplots(1, 2, figsize=(W * 2 + 0.1, 2.1))
for key, lab in curves:
    col, st = COL[key], tuned[key]["te"]
    p, r, _ = precision_recall_curve(yt, st); axs[0].plot(r, p, color=col, lw=1, label=lab)
    fpr, tpr, _ = roc_curve(yt, st); axs[1].plot(fpr, tpr, color=col, lw=1, label=lab)
axs[0].set_xlabel("recall"); axs[0].set_ylabel("precision"); axs[0].set_title("Precision-recall (test)"); axs[0].legend(frameon=False)
axs[1].axvline(0.01, color="k", ls=":", lw=0.7); axs[1].set_xscale("log"); axs[1].set_xlim(1e-4, 1); axs[1].set_xlabel("false positive rate (log)"); axs[1].set_ylabel("recall")
axs[1].set_title("ROC (test); dotted = 1% FPR")
fig.tight_layout(); fig.savefig(f"{FIG}/pr_roc_test.pdf"); plt.close(fig)

# Fig: XGBoost importance
b = json.load(open(f"{O}/baselines.json"))
if b.get("importance"):
    imp = b["importance"][:15][::-1]
    fig, ax = plt.subplots(figsize=(W, 2.3)); ax.barh([i[0] for i in imp], [i[1] for i in imp], color="#d62728")
    ax.set_xlabel("total gain"); ax.tick_params(axis="y", labelsize=6.5); fig.tight_layout(); fig.savefig(f"{FIG}/xgb_importance.pdf"); plt.close(fig)

# Fig: history-length ablation (mean +- std over seeds)
import glob
runs = [json.load(open(f"{O}/nn_results.json"))] + [{k.replace(f"_s{s}", ""): v for k, v in json.load(open(f"{O}/nn_results_s{s}.json")).items()} for s in (1, 2) if os.path.exists(f"{O}/nn_results_s{s}.json")]
ks = [k for k in [0, 3, 10, 20] if all(f"gru_K{k}" in r for r in runs)]
if ks:
    fig, ax = plt.subplots(figsize=(W, 1.9))
    for m_, ls, col, lab in [("auprc", "-o", "#2ca02c", "AUPRC"), ("rec_fpr1", "--s", "#1f77b4", "Recall@1%FPR")]:
        mu = [np.mean([r[f"gru_K{k}"]["test"][m_] for r in runs]) for k in ks]; sd = [np.std([r[f"gru_K{k}"]["test"][m_] for r in runs], ddof=1) for k in ks]
        ax.errorbar(ks, mu, yerr=sd, fmt=ls, color=col, ms=3.5, lw=1, capsize=2, label=lab)
    ax.axhline(b["results"]["xgb_hist"]["test"]["auprc"], color="#d62728", ls=":", lw=0.9, label="XGBoost AUPRC")
    ax.set_xlabel("history length K (previous transactions)"); ax.set_ylabel("test metric"); ax.set_xticks(ks); ax.set_ylim(0.37, 0.60); ax.legend(frameon=False, loc="upper center", ncol=3, fontsize=6)
    fig.tight_layout(); fig.savefig(f"{FIG}/history_length.pdf"); plt.close(fig)

# Fig: label fraction
sf = f"{O}/ssl_results.json"
if os.path.exists(sf):
    s = json.load(open(sf)); ps = [p for p in [0.01, 0.05, 0.2, 1.0] if f"xgb|{p}" in s and f"mlp_ssl|{p}" in s and f"mlp_scratch|{p}" in s]
    if ps:
        fig, ax = plt.subplots(figsize=(W, 2.0))
        for k, lab, col in [("mlp_scratch", "MLP from scratch", COL["mlp"]), ("mlp_ssl", "MLP + masked-field pretraining", COL["ssl"]), ("xgb", "XGBoost", COL["xgb"])]:
            m = [s[f"{k}|{p}"]["auprc_mean"] for p in ps]; sd = [s[f"{k}|{p}"]["auprc_std"] for p in ps]
            ax.errorbar([p * 100 for p in ps], m, yerr=sd, fmt="-o", ms=3.5, lw=1, capsize=2, color=col, label=lab)
        ax.set_xscale("log"); ax.set_xticks([p * 100 for p in ps]); ax.set_xticklabels([f"{p*100:g}" for p in ps])
        ax.set_xlabel("labelled fraction of training set (%)"); ax.set_ylabel("test AUPRC"); ax.legend(frameon=False)
        fig.tight_layout(); fig.savefig(f"{FIG}/label_fraction.pdf"); plt.close(fig)

# Fig: GRU pretraining and label fraction (main Q2 result, same numbers as Table grulf)
gf = f"{O}/gru_ssl_results.json"
if os.path.exists(gf):
    g = json.load(open(gf)); ps = [p for p in [0.01, 0.05, 0.2, 1.0] if f"gru_ssl|{p}" in g]
    for key, mode in [("gru_scratch", "scratch_lr5e-4"), ("gru_random", "probe_random")]:  # controls with matched settings
        g.update({f"{key}|{p}": r for p, r in json.load(open(f"{O}/ssl_control_{mode}.json")).items()})
    if ps:
        fig, ax = plt.subplots(figsize=(W, 2.3))
        for k, lab, col, ls in [("xgb", "XGBoost", COL["xgb"], "-"), ("mlp_scratch", "MLP from scratch", COL["mlp"], "-"),
                                ("gru_scratch", "GRU from scratch", COL["gru"], "-"), ("gru_ssl", "GRU pretrained", COL["ssl"], "-"),
                                ("gru_probe", "GRU frozen, pretrained", COL["ssl"], ":"), ("gru_random", "GRU frozen, random", COL["gru"], ":")]:
            m = [g[f"{k}|{p}"]["auprc_mean"] for p in ps]; sd = [g[f"{k}|{p}"]["auprc_std"] for p in ps]
            ax.errorbar([p * 100 for p in ps], m, yerr=sd, fmt="o", ls=ls, ms=3, lw=1, capsize=2, color=col, label=lab)
        ax.set_xscale("log"); ax.set_xticks([p * 100 for p in ps]); ax.set_xticklabels([f"{p*100:g}" for p in ps])
        ax.set_xlabel("labelled fraction of training set (%)"); ax.set_ylabel("test AUPRC")
        ax.legend(frameon=False, fontsize=6, ncol=3, loc="lower center", bbox_to_anchor=(0.45, 1.0), columnspacing=1.0)
        fig.tight_layout(); fig.savefig(f"{FIG}/label_fraction_gru.pdf"); plt.close(fig)

# Fig: PaySim ablation
pf = f"{O}/paysim_results.json"
if os.path.exists(pf):
    p = json.load(open(pf)); keys = [k for k in p if k.startswith("xgb|")]
    if keys:
        fig, ax = plt.subplots(figsize=(W, 2.0)); lab = [k.split("|")[1].replace("+", "+\n", 1) if False else k.split("|")[1] for k in keys]
        ax.barh(range(len(keys)), [p[k]["test"]["auprc"] for k in keys], color="#d62728"); ax.set_yticks(range(len(keys))); ax.set_yticklabels(lab, fontsize=6)
        ax.invert_yaxis(); ax.set_xlabel("test AUPRC (XGBoost)"); fig.tight_layout(); fig.savefig(f"{FIG}/paysim_ablation.pdf"); plt.close(fig)
print("figs ok", os.listdir(FIG))
