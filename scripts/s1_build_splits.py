"""Build fixed record-ID splits.
S1: normals = records whose diagnostic superclass set is exactly {NORM}; anomalies = records with any
    non-NORM diagnostic superclass (incl. NORM+X); records with no diagnostic superclass excluded.
    train = fold 1-8 normals only; val = fold 9 (normals + anomalies); test = fold 10.
S2: S1 with normals that carry any non-sinus rhythm statement or ectopy statement removed (all subsets).
S0: released ECGAD test set (ecg_ids recovered from test.npy); train ids are added by s0_train_ids.py."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import *

df, scp = load_meta()
rhythm_codes = scp.index[scp.rhythm == 1].tolist()
nonsinus = [c for c in rhythm_codes if c != "SR"]
sup = df.scp_codes.apply(lambda c: superclasses(c, scp))
pure = sup.apply(lambda s: s == ["NORM"]); anom = sup.apply(lambda s: len(s) > 0 and s != ["NORM"])
rhy = df.scp_codes.apply(lambda c: [k for k in c if k in nonsinus])
ect = df.scp_codes.apply(lambda c: [k for k in c if k in ECTOPY])
meta_cols = dict(patient_id=df.patient_id.astype(int), age=df.age.where(df.age < 300, 90), sex=df.sex, device=df.device, device_group=df.device.apply(device_group),
                 strat_fold=df.strat_fold, superclasses=sup.apply("+".join),
                 nonsinus_rhythm=rhy.apply("|".join), ectopy=ect.apply("|".join),
                 noise_any=df[["baseline_drift", "static_noise", "burst_noise", "electrodes_problems"]].notna().any(axis=1).astype(int),
                 baseline_drift=df.baseline_drift.notna().astype(int), static_noise=df.static_noise.notna().astype(int),
                 burst_noise=df.burst_noise.notna().astype(int), electrodes_problems=df.electrodes_problems.notna().astype(int))
meta = pd.DataFrame(meta_cols); meta.index.name = "ecg_id"
meta.to_csv(SPLITS / "record_metadata.csv")

def make(name, normal_mask):
    rows = []
    for subset, folds in [("train", range(1, 9)), ("val", [9]), ("test", [10])]:
        inf = df.strat_fold.isin(folds)
        n = df.index[inf & normal_mask]; a = df.index[inf & anom] if subset != "train" else []
        rows += [(i, subset, 0) for i in n] + [(i, subset, 1) for i in a]
    s = pd.DataFrame(rows, columns=["ecg_id", "subset", "label"]).sort_values(["subset", "ecg_id"])
    s.to_csv(SPLITS / f"{name}.csv", index=False)
    return s.groupby(["subset", "label"]).size().unstack(fill_value=0)

summ = {}
summ["S1"] = make("S1", pure)
s2_norm = pure & (rhy.apply(len) == 0) & (ect.apply(len) == 0)
summ["S2"] = make("S2", s2_norm)

# S0 test from released arrays
if (RAW / "S0_test_mapping.csv").exists():       # produced by s0_test_ids.py (needs the released MCF arrays)
    m = pd.read_csv(RAW / "S0_test_mapping.csv")
    s0t = pd.DataFrame(dict(ecg_id=m.ecg_id, subset="test", label=m.label, released_row=m.row))
    s0t.to_csv(SPLITS / "S0_test.csv", index=False)
else:                                             # otherwise use the released split file
    s0t = pd.read_csv(SPLITS / "S0_test.csv")
print({k: v.to_dict() for k, v in summ.items()})
json.dump(dict(nonsinus_rhythm_codes=nonsinus, ectopy_codes=ECTOPY,
               counts={k: {f"{a}": {str(b): int(c) for b, c in v.loc[a].items()} for a in v.index} for k, v in summ.items()},
               S0_test=dict(n=len(s0t), n_anom=int(s0t.label.sum()))),
          open(TABLES / "3_split_counts.json", "w"), indent=2)
