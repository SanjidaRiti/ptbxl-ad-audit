"""1b age-only AUC, 1c device shift, 1d rhythm/ectopy codes inside the normal class.
Released-rule test set (fold 10, NORM-first rule) evaluated at both extremes of the hash ambiguity."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import *
from stats import auroc, auprc

df, scp = load_meta()
df["sup"] = df.scp_codes.apply(lambda c: superclasses(c, scp))
df["age_c"] = df.age.where(df.age < 300, 90)          # >89 stored as 300 (v1.0.2+)
df["dev"] = df.device.apply(device_group)
has_sup = df.sup.apply(len) > 0
pure_norm = df.sup.apply(lambda s: s == ["NORM"])
amb = df.sup.apply(lambda s: "NORM" in s and len(s) > 1)

out = {}
test = df[(df.strat_fold == 10) & has_sup].copy()
for name, amb_label in [("ambiguous_as_normal", 0), ("ambiguous_as_anomalous", 1)]:
    y = np.where(pure_norm[test.index], 0, 1); y[amb[test.index].values] = amb_label
    a = test.age_c.values
    out[f"age_only_{name}"] = dict(n=len(y), n_anom=int(y.sum()), auroc=auroc(y, a), auprc=auprc(y, a))
    # device probe: P(anomalous | device family) fitted on folds 1-9 (labels), applied to fold 10
    tr = df[(df.strat_fold != 10) & has_sup]
    ytr = np.where(pure_norm[tr.index], 0, 1); ytr[amb[tr.index].values] = amb_label
    rate = pd.Series(ytr, index=tr.index).groupby(tr.dev).mean()
    sdev = test.dev.map(rate).fillna(ytr.mean()).values
    out[f"device_probe_{name}"] = dict(auroc=auroc(y, sdev), auprc=auprc(y, sdev), anomaly_rate_by_device_train=rate.round(3).to_dict())
    out[f"age_plus_device_rank_{name}"] = dict(auroc=auroc(y, pd.Series(a).rank().values + pd.Series(sdev).rank().values))

# Age distribution tables
test["label_amb_anom"] = np.where(pure_norm[test.index], 0, 1)
age_tab = test.groupby("label_amb_anom").age_c.describe()
age_tab.to_csv(TABLES / "1b_age_by_label_test.csv")

# 1c device shift: device x fold-split x label
df["split"] = np.where(df.strat_fold == 10, "test(f10)", np.where(df.strat_fold == 9, "f9", "train(f1-8)"))
df["lab"] = np.where(pure_norm, "NORM-only", np.where(amb, "NORM+other", np.where(has_sup, "abnormal", "no-superclass")))
dev_tab = pd.crosstab([df.dev], [df.split, df.lab])
dev_tab.to_csv(TABLES / "1c_device_by_split_label.csv")
dev_rate = df[has_sup].groupby("dev").apply(lambda g: pd.Series(dict(n=len(g), frac_norm_only=(g.lab == "NORM-only").mean(),
             median_age=g.age_c.median(), year_min=g.recording_date.str[:4].min(), year_max=g.recording_date.str[:4].max())))
dev_rate.to_csv(TABLES / "1c_device_normal_rate.csv")
print(dev_rate)
# year confound
df["year"] = df.recording_date.str[:4].astype(int)
yr = pd.crosstab(df.year, df.dev)
yr.to_csv(TABLES / "1c_device_by_year.csv")

# 1d: codes inside the normal class. Training normals under the released rule = NORM-first (any of 445 amb + pure)
sr = df[pure_norm]
code_counts = {}
for codes in sr.scp_codes:
    for k, v in codes.items():
        code_counts[k] = code_counts.get(k, 0) + 1
cc = pd.Series(code_counts).sort_values(ascending=False).rename("n_records").to_frame()
cc["frac_of_pure_NORM"] = cc.n_records / len(sr)
cc["scp_description"] = scp.reindex(cc.index).description
cc["statement_category"] = scp.reindex(cc.index).apply(lambda r: "rhythm" if r.rhythm == 1 else ("form" if r.form == 1 else "diagnostic"), axis=1)
cc.to_csv(TABLES / "1d_codes_in_pure_NORM.csv")
rhy = sr.scp_codes.apply(lambda c: any(k in RHYTHM_NONSINUS for k in c))
ect = sr.scp_codes.apply(lambda c: any(k in ECTOPY for k in c))
noise = sr[["baseline_drift", "static_noise", "burst_noise", "electrodes_problems"]].notna().any(axis=1)
out["1d_normal_class"] = dict(
    n_pure_NORM=int(len(sr)), n_NORM_plus_other=int(amb.sum()),
    n_pure_NORM_with_nonsinus_rhythm=int(rhy.sum()), n_pure_NORM_with_ectopy=int(ect.sum()),
    n_pure_NORM_rhythm_or_ectopy=int((rhy | ect).sum()),
    by_split={s: dict(rhythm_or_ectopy=int((rhy | ect)[sr.strat_fold.map(lambda f: s == ("test" if f == 10 else ("val" if f == 9 else "train")))].sum()))
              for s in ["train", "val", "test"]},
    pure_NORM_with_noise_annotation=int(noise.sum()),
    pure_NORM_with_extra_beats_field=int(sr.extra_beats.notna().sum()),
    pure_NORM_pacemaker_field=int(sr.pacemaker.notna().sum()),
    top_nonsinus_rhythm_codes={k: int(code_counts.get(k, 0)) for k in RHYTHM_NONSINUS + ECTOPY if code_counts.get(k, 0)})
json.dump(out, open(TABLES / "1bcd_confounds.json", "w"), indent=2, default=str)
print(json.dumps(out, indent=1, default=str))
print(age_tab)
print(cc.head(25))
