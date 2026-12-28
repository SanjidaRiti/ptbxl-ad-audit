"""What age matching keeps: records per draw, coverage over draws, and mix of diagnostic superclasses (S1 test set).
Output: results/tables/matching_composition.csv
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import SPLITS, TABLES
meta = pd.read_csv(SPLITS / "record_metadata.csv").set_index("ecg_id")
d = pd.read_csv(SPLITS / "S1.csv"); d = d[d.subset == "test"].reset_index(drop=True)
d["age"] = np.minimum(meta.loc[d.ecg_id, "age"].values, 90); d["sc"] = meta.loc[d.ecg_id, "superclasses"].values
g = [(q.index[q.label == 0].values, q.index[q.label == 1].values) for _, q in d.groupby("age")]
rng = np.random.default_rng(0); R = 200; used = np.zeros(len(d))
for _ in range(R):
    for n, a in g:
        k = min(len(n), len(a))
        if k: used[rng.choice(n, k, replace=False)] += 1; used[rng.choice(a, k, replace=False)] += 1
d["p"] = used / R; k = int(sum(min(len(n), len(a)) for n, a in g))
print("superclass format:", d.sc.unique()[:8])
print(f"per draw: {k}+{k} of {(d.label == 0).sum()}+{(d.label == 1).sum()} = {2 * k / len(d):.1%}; "
      f"used in >=1 draw: normal {(d.p[d.label == 0] > 0).mean():.1%}, anomalous {(d.p[d.label == 1] > 0).mean():.1%}")
print("records at ages with no opposite class:", int((d.p == 0).sum()), d[d.p == 0].groupby("label").age.describe()[["count", "min", "50%", "max"]].to_string())
an = d[d.label == 1]; rows = []
for c in ["MI", "STTC", "CD", "HYP"]:
    m = an.sc.str.contains(c)
    rows.append(dict(superclass=c, n=int(m.sum()), share_full=m.mean(), n_matched=an.p[m].sum(), share_matched=an.p[m].sum() / an.p.sum()))
t = pd.DataFrame(rows); t.to_csv(TABLES / "matching_composition.csv", index=False); print(t.round(3).to_string(index=False))
