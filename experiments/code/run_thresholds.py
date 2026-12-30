"""Choose the 1% FPR and best F1 thresholds on validation and apply them to test."""
import json, os, numpy as np
from sklearn.metrics import precision_recall_curve

OUT = os.environ.get("OUT_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results"))
FAMS = ["logreg", "xgb", "mlp", "gru", "trf"]


def tau_at_fpr(y, s, fpr=0.01):
    """Smallest threshold whose false-positive rate (score >= tau) is at most `fpr`."""
    neg = np.sort(s[y == 0])[::-1]
    k = int(np.floor(fpr * len(neg)))          # at most k negatives may score >= tau
    return float(np.nextafter(neg[k], np.inf))  # strictly above the (k+1)-th highest negative


def at(y, s, tau):
    pred = s >= tau; tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum())
    prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
    return dict(tau=float(tau), recall=rec, precision=prec, f1=2 * prec * rec / max(prec + rec, 1e-12),
                fpr=fp / max(int((y == 0).sum()), 1), alerts=int(pred.sum()))


def best_f1_tau(y, s):
    p, r, t = precision_recall_curve(y, s)
    f1 = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12)
    return float(t[int(np.argmax(f1))])


res = {}
for fam in FAMS:
    f = f"{OUT}/tune_{fam}_scores.npz"
    if not os.path.exists(f): continue
    d = np.load(f); yv, sv, yt, st = d["y_va"], d["va"], d["y_te"], d["te"]
    tf, t1 = tau_at_fpr(yv, sv), best_f1_tau(yv, sv)
    res[fam] = dict(val_fpr1=at(yv, sv, tf), test_at_val_fpr1=at(yt, st, tf),
                    val_f1=at(yv, sv, t1), test_at_val_f1=at(yt, st, t1),
                    test_oracle_f1=at(yt, st, best_f1_tau(yt, st)))
    r = res[fam]
    print(f"{fam:7s} val-1%FPR tau -> test recall {r['test_at_val_fpr1']['recall']:.3f} at test FPR {r['test_at_val_fpr1']['fpr']*100:.2f}% | "
          f"val-F1 tau -> test F1 {r['test_at_val_f1']['f1']:.3f} (oracle {r['test_oracle_f1']['f1']:.3f})", flush=True)
json.dump(res, open(f"{OUT}/thresholds_results.json", "w"), indent=1)
