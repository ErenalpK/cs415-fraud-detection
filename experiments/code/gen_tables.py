"""Write the LaTeX tables and number macros of the report from the result files."""
import json, os, glob, numpy as np
import common as c
O = c.OUT; T = os.path.join(c.REPORT, "tables"); os.makedirs(T, exist_ok=True)
L = lambda p: json.load(open(f"{O}/{p}")) if os.path.exists(f"{O}/{p}") else {}
b = L("baselines.json")["results"]; nn0 = L("nn_results.json"); ex = L("extras.json"); ssl = L("ssl_results.json"); ps = L("paysim_results.json"); ae = L("ae_results.json")
nn_seeds = [nn0] + [{k.replace(f"_s{s}", ""): v for k, v in L(f"nn_results_s{s}.json").items()} for s in (1, 2) if L(f"nn_results_s{s}.json")]
f = lambda v, n=3: f"{v:.{n}f}"
def w(name, s): open(f"{T}/{name}.tex", "w").write(s + "\n")

# Table: main IEEE-CIS results
rows = []
def row(label, r, ci=None):
    t = r["test"]; v = r["val"]
    c = f" [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else ""
    rows.append(f"{label} & {f(v['auprc'])} & {f(t['auprc'])}{c} & {f(t['auroc'])} & {f(t['rec_fpr1'])} & {f(t['prec_k'])}\\\\")
ci = ex.get("ci", {})
row("Logistic regression", b["logreg_base"]); row("Logistic regression + hist. agg.", b["logreg_hist"], ci.get("logreg_hist"))
row("XGBoost", b["xgb_base"], ci.get("xgb_base")); row("XGBoost + hist. agg.", b["xgb_hist"], ci.get("xgb_hist"))
if ae: row("XGBoost + hist. agg. + AE error", ae["xgb_hist+ae_feature"])
row("MLP (BCE), no hist. agg.", nn0["mlp_bce_nohist"]); row("MLP (BCE) + hist. agg.", nn0["mlp_bce"], ci.get("mlp_bce"))
row("MLP (focal) + hist. agg.", nn0["mlp_focal"], ci.get("mlp_focal"))
row("MLP + GRU, $K{=}3$", nn0["gru_K3"], ci.get("gru_K3")); row("MLP + GRU, $K{=}10$", nn0["gru_K10"], ci.get("gru_K10"))
if ae: row("Autoencoder error (unsupervised)", ae["ae_alone"])
w("main", "\n".join(rows))

# loss + history, 3 seeds
def agg(tag, m="auprc"):
    v = [s[tag]["test"][m] for s in nn_seeds if tag in s]
    return np.mean(v), (np.std(v, ddof=1) if len(v) > 1 else float("nan")), len(v)
def line(label, tag):
    a, sa, n = agg(tag); r, sr, _ = agg(tag, "rec_fpr1")
    sd = lambda x: f"{x:.3f}" if x == x else "--"
    return f"{label} & {a:.3f} $\\pm$ {sd(sa)} & {r:.3f} $\\pm$ {sd(sr)} & {n}\\\\"
w("loss", "\n".join([line("BCE", "mlp_bce"), line("Class-weighted BCE ($\\sqrt{\\text{neg/pos}}$)", "mlp_weighted"), line("Focal ($\\gamma{=}2,\\alpha{=}0.25$)", "mlp_focal")]))
w("hist", "\n".join([line(f"$K={k}$" + (" (no history)" if k == 0 else ""), f"gru_K{k}") for k in (0, 3, 10, 20)]))
json.dump({k: dict(zip(["mean", "std", "n"], agg(k))) for k in ["mlp_bce", "mlp_weighted", "mlp_focal", "gru_K0", "gru_K3", "gru_K10", "gru_K20"]}, open(f"{O}/seed_summary.json", "w"), indent=1)

# label fraction
lf = []
for p in (0.01, 0.05, 0.2, 1.0):
    if f"xgb|{p}" not in ssl: continue
    g = lambda k: f"{ssl[f'{k}|{p}']['auprc_mean']:.3f}" + (f" $\\pm$ {ssl[f'{k}|{p}']['auprc_std']:.3f}" if len(ssl[f"{k}|{p}"]["runs"]) > 1 else "")
    lf.append(f"{p*100:g}\\% & {g('mlp_scratch')} & {g('mlp_ssl')} & {g('xgb')}\\\\")
w("labelfrac", "\n".join(lf))

# PaySim
pr = []
names = {"xgb|type+amount": "type + amount + hour", "xgb|+balances": "+ raw balances", "xgb|+balances+errors": "+ balances + errors",
         "xgb|+balances+errors+history": "+ balances + errors + history", "xgb|amount+history(no balances)": "no balances, + history",
         "logreg|+balances+errors+history": "LogReg: bal. + err. + hist."}
for k, lab in names.items():
    if k in ps:
        t = ps[k]["test"]; pr.append(f"{lab} & {f(t['auprc'], 4)} & {f(t['auroc'], 4)} & {f(t['rec_fpr1'], 3)}\\\\")
w("paysim", "\n".join(pr))
sp = ps.get("split", {})
w("splits", "\n".join([
 "IEEE-CIS train & 413,378 & 14,538 & 3.52 & 1--120 \\\\", "IEEE-CIS val. & 88,581 & 3,042 & 3.43 & 120--152 \\\\", "IEEE-CIS test & 88,581 & 3,083 & 3.48 & 152--182 \\\\"] +
 [f"PaySim {nm} & {sp[str(i)]['n']:,} & {sp[str(i)]['fraud']:,} & {100*sp[str(i)]['rate']:.2f} & {sp[str(i)]['step_min']}--{sp[str(i)]['step_max']} \\\\" for i, nm in enumerate(['train', 'val.', 'test']) if str(i) in sp]))
# fusion / overlap / latency
fu = []
for k, lab in [("xgb_hist+mlp_bce", "XGB + MLP"), ("xgb_hist+gru_K3", "XGB + GRU $K{=}3$"), ("xgb_hist+gru_K20", "XGB + GRU $K{=}20$")]:
    if k in ex.get("fusion", {}):
        m = ex["fusion"][k]; d = m["delta_auprc_vs_xgb"]
        fu.append(f"{lab} & {f(m['auprc'])} & {m['delta_auprc_vs_xgb']['mean']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}] & {f(m['rec_fpr1'])}\\\\")
w("fusion", "\n".join(fu))
print("tables:", sorted(os.listdir(T)))

# macros for prose
import math
mac = []
def M(name, v, nd=3): mac.append(f"\\newcommand{{\\{name}}}{{{v:.{nd}f}}}")
tags = {"bce": "mlp_bce", "wbce": "mlp_weighted", "focal": "mlp_focal", "gruZero": "gru_K0", "gruThree": "gru_K3", "gruTen": "gru_K10", "gruTwenty": "gru_K20"}
for nm, t in tags.items():
    a, s, n = agg(t); r, sr, _ = agg(t, "rec_fpr1"); u, su, _ = agg(t, "auroc")
    M(nm + "AP", a); M(nm + "APs", 0 if s != s else s); M(nm + "RF", r); M(nm + "RFs", 0 if sr != sr else sr); M(nm + "AUC", u); M(nm + "AUCs", 0 if su != su else su)
    mac.append(f"\\newcommand{{\\{nm}N}}{{{n}}}")
def MS(name, v): mac.append("\\newcommand{\\%s}{%s}" % (name, f"{v:+.1f}".replace("-", "$-$")))
MS("relThreeZero", 100 * (agg("gru_K3")[0] / agg("gru_K0")[0] - 1))
MS("relTenZero", 100 * (agg("gru_K10")[0] / agg("gru_K0")[0] - 1))
MS("relTwentyZero", 100 * (agg("gru_K20")[0] / agg("gru_K0")[0] - 1))
allstd = [agg(t)[1] for t in tags.values() if agg(t)[1] == agg(t)[1]]
M("maxSeedStd", max(allstd) if allstd else 0)
open(f"{c.REPORT}/nums.tex", "w").write("\n".join(mac) + "\n")
print(open(f"{c.REPORT}/nums.tex").read()[:600])

# autoencoder text
if ae:
    a = ae["ae_alone"]["test"]; av = ae["ae_alone"]["val"]; x = ae["xgb_hist+ae_feature"]["test"]; xb = b["xgb_hist"]["test"]
    txt = (f"The autoencoder, trained only on legitimate training transactions and never shown a fraud label, ranks fraud above chance: its reconstruction error gives test ROC-AUC {a['auroc']:.3f} and AUPRC {a['auprc']:.3f} "
           f"(a random score has ROC-AUC 0.5 and AUPRC equal to the 0.035 base rate). It is weak at the operating point we care about, however: Recall@1\\%FPR is {a['rec_fpr1']:.3f} on the test split against {av['rec_fpr1']:.3f} on validation, "
           f"which is consistent with the drift seen for the supervised models. As an extra XGBoost feature it makes no measurable difference: test AUPRC moves from {xb['auprc']:.3f} to {x['auprc']:.3f} and ROC-AUC from {xb['auroc']:.3f} to {x['auroc']:.3f} "
           f"(single run, Table~\\ref{{tab:main}}), well inside the bootstrap interval of XGBoost. A single reconstruction score therefore adds nothing beyond what the boosted trees already extract from the same fields.")
else:
    txt = "The autoencoder experiment had not finished at the time of writing."
open(f"{T}/ae_text.tex", "w").write(txt + "\n")

# tables of the tuned models (skipped if results are missing)
pm = lambda r: f"{r['auprc_mean']:.3f} $\\pm$ {r['auprc_std']:.3f}"
ci3 = lambda dl: f"{dl['mean']:+.3f} [{dl['lo']:+.3f}, {dl['hi']:+.3f}]".replace("-", "$-$")
g = L("gru_ssl_results.json")
if g:
    rows = []
    for p in (0.01, 0.05, 0.2, 1.0):
        if f"gru_probe|{p}" not in g: continue
        n = len(g[f"gru_scratch|{p}"]["runs"])
        rows.append(f"{p*100:g}\\% ({n}) & {pm(g[f'xgb|{p}'])} & {pm(g[f'mlp_scratch|{p}'])} & {pm(g[f'gru_scratch|{p}'])} & "
                    f"{pm(g[f'gru_ssl|{p}'])} & {pm(g[f'gru_probe|{p}'])} & {ci3(g[f'delta_gru_ssl-gru_scratch|{p}'])}\\\\")
    w("grulf", "\n".join(rows))
fam = {"logreg": "Logistic regression", "xgb": "XGBoost", "mlp": "MLP", "gru": "MLP + GRU", "trf": "MLP + Transformer"}
rows = []
for k, lab in fam.items():
    t = L(f"tune_{k}.json")
    if "best_runs" not in t: continue
    br = t["best_runs"]; m_ = lambda key: np.mean([r["test"][key] for r in br])
    bv = np.mean([r["val"]["auprc"] for r in br])
    rows.append(f"{lab} & {t['n_trials']} & {bv:.3f} & {t['test_auprc_mean']:.3f} $\\pm$ {t['test_auprc_std']:.3f} & {m_('auroc'):.3f} & {m_('rec_fpr1'):.3f} & {m_('prec_k'):.3f}\\\\")
if rows: w("tune", "\n".join(rows))
st = L("stack_results.json")
if st:
    rows = [f"Stacker: {k.replace('+', ' + ')} & {v['test']['auprc']:.3f} & {ci3(v['delta_vs_xgb'])} & {v['test']['rec_fpr1']:.3f}\\\\" for k, v in st["stack"].items()]
    rows += [f"Weighted rank avg.: {k.replace('+', ' + ')} ($w_{{xgb}}{{=}}{v['w_xgb']:.2f}$) & {v['test']['auprc']:.3f} & {ci3(v['delta_vs_xgb'])} & {v['test']['rec_fpr1']:.3f}\\\\" for k, v in st["weighted"].items()]
    w("stack", "\n".join(rows))
dr = L("drift_results.json")
if dr:
    rows = [f"Last {k} days" if k != "all" else "All training days" for k in dr["windows"]]
    rows = [f"{lab} & {v['n']:,} & {v['val_auprc']:.3f} & {v['test']['auprc']:.3f} & {v['test']['rec_fpr1']:.3f}\\\\" for lab, v in zip(rows, dr["windows"].values())]
    u = dr["update"]["train_plus_val"]
    rows.append(f"All training days + validation month & -- & -- & {u['auprc']:.3f} & {u['rec_fpr1']:.3f}\\\\")
    w("drift", "\n".join(rows))
    mac.append("\\newcommand{\\domainAUC}{%.3f}" % dr["domain_classifier"]["holdout_auc"])
    for k, nm in [("entity_seen_in_val", "Seen"), ("entity_fraud_in_val", "FraudSeen"), ("entity_not_in_val", "New")]:
        if k in dr.get("update_by_entity", {}):
            e = dr["update_by_entity"][k]; M(f"upd{nm}Base", e["base"]); M(f"upd{nm}Upd", e["train_plus_val"]); mac.append(f"\\newcommand{{\\upd{nm}N}}{{{e['n']:,}}}")
    open(f"{c.REPORT}/nums.tex", "w").write("\n".join(mac) + "\n")
pq = L("paysim_seq_results.json")
if pq:
    lab = {"mlp": "MLP", "gru": f"MLP + GRU (dest.\\ account, $K{{=}}{pq['K']}$)", "ae": "Autoencoder error"}
    rows = [f"{lab[k.split('|')[0]]}, {'with' if k.endswith('|balances') else 'no'} balances & {v['test']['auprc']:.4f} & {v['test']['auroc']:.4f} & {v['test']['rec_fpr1']:.3f}\\\\"
            for k, v in pq.items() if "|" in k]
    w("paysim_seq", "\n".join(rows))

er = L("errors_results.json")
if er:
    lab = {"both": "Both", "xgb_only": "XGBoost only", "gru_only": "MLP + GRU only", "neither": "Neither"}
    rows = [f"{lab[k]} & {v['n']:,} & {v['median_amt']:.0f} & {100*v['product_C']:.0f} & {100*v['no_history']:.0f} & {v['median_n_prev']:.0f} & {100*v['entity_in_train']:.0f}\\\\"
            for k, v in er["groups"].items()]
    w("errors", "\n".join(rows))

th = L("thresholds_results.json")
if th:
    rows = [f"{fam[k]} & {v['test_at_val_fpr1']['fpr']*100:.2f} & {v['test_at_val_fpr1']['recall']:.3f} & {v['test_at_val_fpr1']['precision']:.3f}"
            f" & {v['test_at_val_f1']['f1']:.3f} & {v['test_oracle_f1']['f1']:.3f}\\\\" for k, v in th.items()]
    w("thr", "\n".join(rows))

# wrap fragments into complete tabulars (avoids \input inside tabular)
specs = json.load(open(os.path.join(os.path.dirname(__file__), "tabspecs.json")))
for name, (spec, head) in specs.items():
    if not os.path.exists(f"{T}/{name}.tex"): continue
    body = open(f"{T}/{name}.tex").read().strip("\n")
    open(f"{T}/{name}_tab.tex", "w").write("\\begin{tabular}{" + spec + "}\n\\toprule\n" + head + "\n\\midrule\n" + body + "\n\\bottomrule\n\\end{tabular}\n")
