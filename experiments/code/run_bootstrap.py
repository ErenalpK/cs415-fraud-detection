"""Paired bootstrap intervals for the AUPRC gaps between the tuned models (seed 0, IEEE-CIS test).

Rows are resampled independently, and also by client, because frauds cluster by client.
"""
import json
import numpy as np
from sklearn.metrics import average_precision_score as ap
import common as c

B = 300
d = c.build(); te = d["split"] == 2
y = d["y"][te]; _, client = np.unique(d["uid"][te], return_inverse=True)
s = {}
for m in ("xgb", "gru", "mlp", "trf"):
    z = np.load(f"{c.OUT}/tune_{m}_scores.npz")
    assert np.array_equal(z["y_te"], y), m
    s[m] = z["te"]
n, G = len(y), client.max() + 1
rng = np.random.default_rng(0)
pairs = [("xgb", "gru"), ("gru", "mlp"), ("gru", "trf"), ("xgb", "trf")]
draw = {"row": lambda: np.bincount(rng.integers(0, n, n), minlength=n),
        "client": lambda: np.bincount(rng.integers(0, G, G), minlength=G)[client]}
out = {f"{a}-{b}": dict(gap=float(ap(y, s[a]) - ap(y, s[b]))) for a, b in pairs}
for unit, weights in draw.items():
    gaps = []
    for _ in range(B):
        w = weights()
        v = {m: ap(y, s[m], sample_weight=w) for m in s}
        gaps.append([v[a] - v[b] for a, b in pairs])
    lo, hi = np.percentile(gaps, [2.5, 97.5], axis=0)
    for i, (a, b) in enumerate(pairs):
        out[f"{a}-{b}"][unit] = [float(lo[i]), float(hi[i])]
json.dump(out, open(f"{c.OUT}/bootstrap_results.json", "w"), indent=1)
print(json.dumps(out, indent=1))
