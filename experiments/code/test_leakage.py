"""Leakage checks on synthetic data (no dataset needed): python test_leakage.py"""
import numpy as np, pandas as pd
import common as c


def toy(n=400, seed=0):
    r = np.random.default_rng(seed)
    return pd.DataFrame(dict(TransactionDT=np.sort(r.integers(0, 10**6, n)).astype("float32"),
                             TransactionAmt=r.uniform(1, 100, n).astype("float32"))), r.integers(0, 40, n)


def test_history_ignores_the_future():
    df, uid = toy(); cut = 250
    changed = df.copy(); changed.loc[cut:, "TransactionAmt"] *= 1000
    a, b = c.add_history(df.copy(), uid), c.add_history(changed, uid)
    pd.testing.assert_frame_equal(a.loc[:cut - 1, c.HIST_COLS], b.loc[:cut - 1, c.HIST_COLS])
    assert not np.allclose(a["h_mean_amt"][cut:], b["h_mean_amt"][cut:], equal_nan=True)


def test_history_index_points_to_earlier_rows_of_the_same_client():
    df, uid = toy(); df["uid"] = uid; K = 5
    h = c.history_index(df, K)
    for i in range(len(df)):
        want = [j for j in range(i - 1, -1, -1) if uid[j] == uid[i]][:K]
        assert h[i].tolist() == want + [-1] * (K - len(want))


def test_scaling_is_fitted_on_training_rows_only():
    r = np.random.default_rng(1); X = r.normal(size=(300, 3)).astype("float32")
    split = np.repeat([0, 1, 2], 100); feats = np.array(["a", "b", "card4"])
    X[:, 2] = r.integers(0, 4, 300); X2 = X.copy(); X2[split > 0] += 5
    c.np.savez_compressed, save = (lambda *a, **k: None), c.np.savez_compressed  # do not overwrite the cache
    try:
        z1, _ = c.nn_matrix(dict(X=X, split=split, feats=feats), use_cache=False)
        z2, _ = c.nn_matrix(dict(X=X2, split=split, feats=feats), use_cache=False)
    finally:
        c.np.savez_compressed = save
    assert np.array_equal(z1[split == 0], z2[split == 0]) and not np.array_equal(z1[split > 0], z2[split > 0])


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f(); print("ok", name)
