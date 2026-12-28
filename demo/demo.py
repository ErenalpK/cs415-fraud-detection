"""Score held-out test transactions with the trained models.

  python demo.py                six prepared cases (Enter = next)
  python demo.py --id 3540104   one transaction
  python demo.py --random 5     random transactions (--fraud, --seed N)
  python demo.py --day 160      one whole test day (152 to 182)
Add --no-pause to print without waiting."""
import os, sys, json, time, argparse
if sys.platform == "darwin" and "DYLD_LIBRARY_PATH" not in os.environ:   # torch and xgboost must share one libomp
    import importlib.util
    os.environ["DYLD_LIBRARY_PATH"] = os.path.join(os.path.dirname(importlib.util.find_spec("torch").origin), "lib")
    os.execv(sys.executable, [sys.executable] + sys.argv)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "experiments", "code"))
import numpy as np, torch, torch.nn as nn, xgboost as xgb

CASES = [(3571633, "Fraud caught by both models"),
         (3540104, "Fraud caught only by the GRU: rapid repetition in a long history"),
         (3508739, "Fraud caught only by XGBoost: the client has no history"),
         (3536703, "Fraud missed by both models: looks like an ordinary purchase"),
         (3523721, "Legitimate transaction, correctly approved"),
         (3516628, "Legitimate transaction, false alarm")]
tty = sys.stdout.isatty()
col = lambda s, k: f"\033[{k}m{s}\033[0m" if tty else str(s)
bold, dim, red, green, yellow = [lambda s, k=k: col(s, k) for k in ("1", "2", "1;31", "1;32", "1;33")]


class Demo:
    def __init__(self):
        from nnlib import HistGRU
        M = os.path.join(HERE, "model")
        if not os.path.exists(f"{M}/meta.json"):
            sys.exit("demo/model is missing: run python prepare_demo.py once first.")
        self.meta = json.load(open(f"{M}/meta.json")); g = self.meta["gru"]
        with np.load(f"{M}/pack.npz") as z: self.z = {k: z[k] for k in z.files}
        self.bst = xgb.Booster(); self.bst.load_model(f"{M}/xgb.json"); self.bst.set_param({"nthread": 1})
        self.gru = HistGRU(g["d_in"], g["d_seq"], g["K"] + 1, hid=g["hid"])
        self.gru.load_state_dict(torch.load(f"{M}/gru.pt")); self.gru.eval()
        torch.set_num_threads(1)

    def score_xgb(self, i): return self.bst.predict(xgb.DMatrix(self.z["X"][i]))

    def score_gru(self, i, hide_history=False):
        seq = torch.from_numpy(self.z["seq"][i]).clone()
        if hide_history: seq[:, :-1] = 0                      # keep only the current transaction (last step)
        with torch.no_grad(): return torch.sigmoid(self.gru(torch.from_numpy(self.z["cur"][i]), seq)).numpy()

    def show(self, i, title=None):
        z, j, thr = self.z, np.array([i]), self.meta["thr"]
        raw = lambda k: z["raw_" + k][i]
        t = int(raw("TransactionDT")); day, hour, minute = t // 86400, t // 3600 % 24, t // 60 % 60
        print("\n" + "=" * 78); print(bold(title or f"Test transaction {raw('TransactionID')}")); print("=" * 78)
        print(bold("INPUT"))
        print(f"  transaction {raw('TransactionID')}   day {day}, {hour:02d}:{minute:02d}")
        print(f"  amount ${float(raw('TransactionAmt')):,.2f}   product {raw('ProductCD')}   card {raw('card4')} {raw('card6')}   e-mail {raw('P_emaildomain')}")
        n = int(z["n_prev"][i]); print(f"  earlier transactions of this client: {n}")
        for a, p, s in zip(z["prev_amt"][i], z["prev_prod"][i], z["prev_dt"][i]):
            if not np.isnan(a):
                gap = (t - s) / 60; gap = f"{gap:.0f} min" if gap < 120 else f"{gap / 60:.0f} h" if gap < 2880 else f"{gap / 1440:.0f} days"
                print(dim(f"     {gap:>8} earlier   ${a:,.2f}   product {p}"))
        print(dim(f"  (plus the other fields of the row: XGBoost reads {z['X'].shape[1]} inputs, the network {z['cur'].shape[1]})"))
        t0 = time.perf_counter(); sx = float(self.score_xgb(j)[0]); t1 = time.perf_counter(); sg = float(self.score_gru(j)[0]); t2 = time.perf_counter()
        print(bold("OUTPUT"))
        for name, s, th, ms in (("XGBoost", sx, thr["xgb"], t1 - t0), ("MLP + GRU", sg, thr["gru"], t2 - t1)):
            bar = "#" * int(round(30 * s))
            print(f"  {name:<10} score {s:.3f}  [{bar:<30}]  threshold {th:.3f}  " + (red("ALERT  ") if s > th else green("approve")) + dim(f"  {ms * 1e3:.1f} ms"))
        if n:
            print(dim(f"  MLP + GRU with the history hidden: {float(self.score_gru(j, True)[0]):.3f}"))
        c = self.bst.predict(xgb.DMatrix(z["X"][j]), pred_contribs=True)[0][:-1]
        top = np.argsort(-np.abs(c))[:4]
        print(dim("  strongest XGBoost inputs (log odds): " + ", ".join(f"{self.meta['feats'][k]} {c[k]:+.2f}" for k in top)))
        y = int(z["y"][i]); hits = (sx > thr["xgb"]) + (sg > thr["gru"])
        print(bold("TRUE LABEL  ") + (red("FRAUD") if y else green("legitimate")) + "   " +
              ({0: red("missed by both models"), 1: yellow("caught by one model"), 2: green("caught by both models")} if y else
               {0: green("correctly approved"), 1: yellow("false alarm of one model"), 2: red("false alarm of both models")})[hits])

    def day(self, d):
        z = self.z; i = np.where(z["raw_TransactionDT"] // 86400 == d)[0]
        if not len(i): sys.exit(f"No test transactions on day {d}; the test split covers days {z['raw_TransactionDT'].min() // 86400} to {z['raw_TransactionDT'].max() // 86400}.")
        y = z["y"][i] == 1
        print(bold(f"\nINPUT   day {d}: {len(i):,} transactions, {y.sum()} of them fraud (label hidden from the models)"))
        print(bold("OUTPUT  ") + "alerts at the threshold fixed on validation")
        for name, s, th in (("XGBoost", self.score_xgb(i), self.meta["thr"]["xgb"]), ("MLP + GRU", self.score_gru(i), self.meta["thr"]["gru"])):
            a = s > th
            print(f"  {name:<10} {a.sum():>4} alerts   {(a & y).sum():>3} frauds caught ({(a & y).sum() / max(y.sum(), 1):.0%} of fraud)   "
                  f"{(a & ~y).sum():>3} false alarms ({(a & ~y).sum() / (~y).sum():.2%} of legitimate)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--id", type=int); ap.add_argument("--random", type=int, metavar="N"); ap.add_argument("--fraud", action="store_true")
    ap.add_argument("--seed", type=int); ap.add_argument("--day", type=int); ap.add_argument("--no-pause", action="store_true")
    a = ap.parse_args()
    print("Loading the trained models and the held-out test transactions ..."); D = Demo(); ids = D.z["raw_TransactionID"]
    print(f"{len(ids):,} test transactions, none of them used in training or model selection.")
    if a.day is not None: D.day(a.day); sys.exit()
    if a.id is not None:
        k = np.where(ids == a.id)[0]
        if not len(k): sys.exit(f"Transaction {a.id} is not in the test split ({ids.min()} to {ids.max()}).")
        todo = [(k[0], None)]
    elif a.random:
        pool = np.where(D.z["y"] == 1)[0] if a.fraud else np.arange(len(ids))
        todo = [(k, None) for k in np.random.default_rng(a.seed).choice(pool, a.random, replace=False)]
    else: todo = [(np.where(ids == t)[0][0], f"Case {n}: {s}") for n, (t, s) in enumerate(CASES, 1)]
    for n, (k, s) in enumerate(todo):
        if n and tty and not a.no_pause: input(dim("\n[Enter] next transaction "))
        D.show(k, s)
