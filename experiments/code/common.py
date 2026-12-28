"""IEEE-CIS data preparation, client history features and metrics."""
import os, sys
# macOS: re-exec once so that torch and xgboost share one libomp (two copies crash)
if sys.platform == "darwin" and "DYLD_LIBRARY_PATH" not in os.environ:
    import importlib.util
    _torch = importlib.util.find_spec("torch")
    if _torch:
        os.environ["DYLD_LIBRARY_PATH"] = os.path.join(os.path.dirname(_torch.origin), "lib")
        os.execv(sys.executable, [sys.executable] + sys.argv)
import numpy as np, pandas as pd, json
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA = os.environ.get("DATA_DIR", os.path.join(ROOT, "data"))
OUT = os.environ.get("OUT_DIR", os.path.join(ROOT, "experiments", "results"))
REPORT = os.environ.get("REPORT_DIR", os.path.join(ROOT, "final_report"))
CACHE = os.path.join(OUT, "cache")
os.makedirs(CACHE, exist_ok=True)

CAT_COLS = ["ProductCD", "card4", "card6", "P_emaildomain", "R_emaildomain",
            "M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8", "M9", "DeviceType", "DeviceInfo",
            "id_12", "id_15", "id_16", "id_23", "id_27", "id_28", "id_29", "id_30", "id_31",
            "id_33", "id_34", "id_35", "id_36", "id_37", "id_38"]
HIST_COLS = ["h_n_prev", "h_dt_prev", "h_amt_prev", "h_mean_amt", "h_amt_ratio", "h_dt_first"]


def load_raw():
    def rd(path):
        cols = pd.read_csv(path, nrows=0).columns
        dt = {c: ("object" if c in CAT_COLS else "float32") for c in cols}
        dt["TransactionID"] = "int64"
        return pd.read_csv(path, dtype=dt)
    tt = rd(f"{DATA}/tt.csv")
    ti = rd(f"{DATA}/ti.csv")
    df = tt.merge(ti, on="TransactionID", how="left")
    del tt, ti
    df = df.sort_values("TransactionDT", kind="stable").reset_index(drop=True)
    return df


def entity_key(df):
    day = np.floor(df["TransactionDT"].values / 86400.0)
    start = day - df["D1"].values            # NaN when D1 is missing
    start = np.where(np.isnan(start), -1, np.floor(start))
    key = (df["card1"].astype(str) + "_" + df["addr1"].fillna(-1).astype(int).astype(str)
           + "_" + pd.Series(start).astype(int).astype(str))
    return pd.factorize(key)[0]


def add_history(df, uid):
    """Causal features: use only strictly earlier transactions of the same entity."""
    df["uid"] = uid
    g = df.groupby("uid", sort=False)
    df["h_n_prev"] = g.cumcount().astype(np.float32)
    t = df["TransactionDT"]
    df["h_dt_prev"] = (t - g["TransactionDT"].shift(1)).astype(np.float32)
    df["h_dt_first"] = (t - g["TransactionDT"].transform("first")).astype(np.float32)
    df["h_amt_prev"] = g["TransactionAmt"].shift(1).astype(np.float32)
    csum = g["TransactionAmt"].cumsum() - df["TransactionAmt"]
    df["h_mean_amt"] = (csum / df["h_n_prev"].replace(0, np.nan)).astype(np.float32)
    df["h_amt_ratio"] = (df["TransactionAmt"] / df["h_mean_amt"]).astype(np.float32)
    return df


def history_index(df, K):
    """hist[i, j] = row index of the (j+1)-th previous transaction of the same entity (-1 pad)."""
    n = len(df)
    uid = df["uid"].values
    order = np.lexsort((np.arange(n), uid))     # group by uid, keep chronological order
    su = uid[order]
    pos = np.arange(n)
    first = np.r_[True, su[1:] != su[:-1]]
    gstart = np.maximum.accumulate(np.where(first, pos, 0))
    rank = pos - gstart
    hist = -np.ones((n, K), dtype=np.int64)
    for j in range(1, K + 1):
        ok = rank >= j
        hist[order[ok], j - 1] = order[pos[ok] - j]
    return hist


def build(use_cache=True):
    f = os.path.join(CACHE, "feat.npz")
    if use_cache and os.path.exists(f):
        z = np.load(f, allow_pickle=True)
        return {k: z[k] for k in z.files}
    df = load_raw()
    n = len(df)
    n_tr, n_va = int(0.70 * n), int(0.15 * n)
    split = np.array([0] * n_tr + [1] * n_va + [2] * (n - n_tr - n_va))
    df = add_history(df, entity_key(df))
    y = df["isFraud"].values.astype(np.int8)
    uid_arr = df["uid"].values
    dt = df["TransactionDT"].values
    # categorical: integer codes fitted on train only (unseen -> -1 -> NaN)
    cols = []
    for c in CAT_COLS:
        if c in df:
            codes = {v: i for i, v in enumerate(df.loc[split == 0, c].dropna().unique())}
            df[c] = df[c].map(codes).astype("float32")
    # raw time is not a feature: test values lie outside the training range
    drop = ["TransactionID", "isFraud", "uid", "TransactionDT"]
    feats = [c for c in df.columns if c not in drop]
    X = np.empty((n, len(feats)), dtype=np.float32)
    for j, c in enumerate(feats):
        X[:, j] = df[c].values
    del df
    # engineered cyclic/time fields (hour of day from TransactionDT offset)
    hour = (dt // 3600) % 24
    X = np.c_[X, np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)].astype(np.float32)
    feats += ["hour_sin", "hour_cos"]
    out = dict(X=X, y=y, split=split, dt=dt, uid=uid_arr, feats=np.array(feats))
    np.savez_compressed(f, **out)
    return out


# ---------------- metrics ----------------
def recall_at_fpr(y, s, fpr_t=0.01):
    fpr, tpr, _ = roc_curve(y, s)
    return float(np.interp(fpr_t, fpr, tpr))


def precision_at_k(y, s, frac=0.005):
    k = max(1, int(round(frac * len(y))))
    top = np.argsort(-s)[:k]
    return float(y[top].mean())


def metrics(y, s):
    return dict(auprc=float(average_precision_score(y, s)), auroc=float(roc_auc_score(y, s)),
                rec_fpr1=recall_at_fpr(y, s, 0.01), prec_k=precision_at_k(y, s, 0.005))


def bootstrap_ci(y, s, fn=average_precision_score, B=200, seed=0):
    rng = np.random.default_rng(seed)
    n = len(y)
    v = []
    for _ in range(B):
        i = rng.integers(0, n, n)
        if y[i].sum() == 0:
            continue
        v.append(fn(y[i], s[i]))
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


# ---------------- NN / linear preprocessing ----------------
def nn_matrix(d, use_cache=True):
    """Mean-imputed, signed-log, standardised matrix (+ missing indicators). Fitted on train only."""
    f = os.path.join(CACHE, "nn.npz")
    if use_cache and os.path.exists(f):
        z = np.load(f, allow_pickle=True)
        return z["Z"], list(z["names"])
    X, split, feats = d["X"], d["split"], list(d["feats"])
    tr = split == 0
    n = len(X)
    cols, names = [], []
    for j, name in enumerate(feats):
        x = X[:, j].astype(np.float64)
        miss = np.isnan(x)
        if name in CAT_COLS:
            vals, cnt = np.unique(x[tr & ~miss], return_counts=True)
            freq = dict(zip(vals, np.log1p(cnt)))
            x = np.array([freq.get(v, 0.0) if not np.isnan(v) else 0.0 for v in x])
        else:
            x = np.sign(x) * np.log1p(np.abs(x))
        mu = np.nanmean(np.where(tr, x, np.nan)) if not name in CAT_COLS else x[tr].mean()
        xm = np.where(miss & (name not in CAT_COLS), mu, x)
        sd = xm[tr].std()
        xm = (xm - xm[tr].mean()) / (sd if sd > 0 else 1.0)
        cols.append(np.clip(xm, -6, 6).astype(np.float32)); names.append(name)
        rate = miss[tr].mean()
        if 0.01 < rate < 0.99 and name not in CAT_COLS:
            cols.append(miss.astype(np.float32)); names.append(name + "_isna")
    Z = np.stack(cols, 1)
    np.savez_compressed(f, Z=Z, names=np.array(names))
    return Z, names
