"""1a: Sweep PYTHONHASHSEED and measure how the ECGAD split changes."""
import json, os, subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import ROOT, TABLES, RAW, load_meta, superclasses

seeds = list(range(0, 50))
runs = {}
for s in seeds:
    env = dict(os.environ, PYTHONHASHSEED=str(s))
    r = subprocess.run([sys.executable, str(ROOT / "scripts/a1_hashseed_worker.py"), str(ROOT / "src")],
                       env=env, capture_output=True, text=True, check=True)
    runs[s] = json.loads(r.stdout)

df, scp = load_meta()
df["superclasses"] = df.scp_codes.apply(lambda c: superclasses(c, scp))
multi_norm = df[df.superclasses.apply(lambda s: "NORM" in s and len(s) > 1)]

rows = []
base_tr = set(runs[0]["train_norm"]); base_te = runs[0]["test"]
for s, r in runs.items():
    te = r["test"]; tr = set(r["train_norm"])
    rows.append(dict(hash_seed=s, n_train_normal=len(tr), n_test=len(te),
                     n_test_normal=sum(v == 0 for v in te.values()),
                     n_test_anomalous=sum(v == 1 for v in te.values()),
                     train_jaccard_vs_seed0=len(tr & base_tr) / len(tr | base_tr),
                     test_labels_flipped_vs_seed0=sum(te[k] != base_te[k] for k in te)))
res = pd.DataFrame(rows)
res.to_csv(TABLES / "1a_hashseed_sweep.csv", index=False)

# Per-record: fraction of seeds in which a record is called normal
tr_freq = pd.Series(0, index=df.index[df.strat_fold != 10])
te_norm_freq = pd.Series(0.0, index=df.index[df.strat_fold == 10])
for r in runs.values():
    tr_freq.loc[r["train_norm"]] += 1
    for k, v in r["test"].items():
        te_norm_freq.loc[int(k)] += (v == 0)
freq = pd.concat([tr_freq, te_norm_freq]) / len(runs)
amb = df.loc[multi_norm.index, ["strat_fold", "superclasses"]].assign(p_called_normal=freq.loc[multi_norm.index])
amb["superclasses"] = amb.superclasses.apply("+".join)
amb.to_csv(RAW / "1a_ambiguous_records.csv")
summary = dict(
    n_hash_seeds=len(seeds),
    n_records_with_NORM_plus_other_superclass=int(len(multi_norm)),
    n_in_train_folds=int((multi_norm.strat_fold != 10).sum()),
    n_in_test_fold=int((multi_norm.strat_fold == 10).sum()),
    n_records_no_diagnostic_superclass=int((df.superclasses.apply(len) == 0).sum()),
    train_normal_range=[int(res.n_train_normal.min()), int(res.n_train_normal.max())],
    test_normal_range=[int(res.n_test_normal.min()), int(res.n_test_normal.max())],
    test_anomalous_range=[int(res.n_test_anomalous.min()), int(res.n_test_anomalous.max())],
    max_test_labels_flipped=int(res.test_labels_flipped_vs_seed0.max()),
    min_train_jaccard=float(res.train_jaccard_vs_seed0.min()),
    paper_counts=dict(train_normal=8167, test_normal=912, test_anomalous=1248),
    note="counts before heartpy R-peak exclusion (preprocess.py denoise_* drops records where hp.process fails on lead II)")
json.dump(summary, open(TABLES / "1a_hashseed_summary.json", "w"), indent=2)
print(json.dumps(summary, indent=2))
print(res.describe().T[["min", "max"]])
print(amb.superclasses.value_counts().head(10))
