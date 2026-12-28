"""Second matching pass for benchmark ECGs that are not raw PTB-XL: match on ECGAD-filtered lead II,
then verify by re-filtering all 12 leads of the candidate record."""
import json, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd, wfdb, heartpy as hp
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import *
warnings.filterwarnings("ignore")

def ecgad_filter(x):
    return np.stack([hp.filter_signal(hp.filter_signal(hp.filter_signal(x[:, l], sample_rate=500, filtertype="highpass", cutoff=1),
                     sample_rate=500, cutoff=35, filtertype="notch"), sample_rate=500, filtertype="lowpass", cutoff=25) for l in range(12)], 1)

per = pd.read_csv(RAW / "1g_benchmark_per_record.csv")
fp = np.load(RAW / "fingerprints_500hz.npz"); F = fp["filtII_1000_1064"].astype(np.float64)
Fz = (F - F.mean(1, keepdims=True)) / (F.std(1, keepdims=True) + 1e-9)
X = np.load(EXTERNAL / "ECGAD_drive/benchmark/benchmark_data.npy", mmap_mode="r")
df, scp = load_meta()
per["preprocessing"] = np.where(per.match_maxabs_err < 1e-3, "raw", "?")
for r in per[per.preprocessing == "?"].itertuples():
    q = np.asarray(X[r.idx]); s = q[1000:1064, 1]; s = (s - s.mean()) / s.std()
    c = Fz @ s / 64; j = int(np.argmax(c)); eid = int(fp["ecg_id"][j])
    y = ecgad_filter(wfdb.rdsamp(str(PTBXL / df.loc[eid, "filename_hr"]))[0])
    err = float(np.abs(y - q).max())
    per.loc[r.Index, ["ecg_id", "match_maxabs_err"]] = [eid, err]
    per.loc[r.Index, "preprocessing"] = "ecgad_filtered" if err < 1e-6 else f"unmatched(corr={c[j]:.3f})"
ids = per.ecg_id.astype(int)
per["strat_fold"] = df.loc[ids, "strat_fold"].values
per["scp_codes"] = df.loc[ids, "scp_codes"].astype(str).values
per["superclasses"] = ["+".join(superclasses(df.loc[i, "scp_codes"], scp)) for i in ids]
per["age"] = df.loc[ids, "age"].values; per["device"] = df.loc[ids, "device"].values
per.to_csv(RAW / "1g_benchmark_per_record.csv", index=False)
per[["idx", "ecg_id", "labelled", "preprocessing"]].to_csv(SPLITS / "localization_benchmark_ids.csv", index=False)
s = dict(preprocessing_by_labelled=pd.crosstab(per.preprocessing, per.labelled).to_dict(),
         n_unique_ids=int(ids.nunique()), duplicate_ids=per[ids.duplicated(keep=False)][["idx", "ecg_id", "labelled"]].values.tolist(),
         folds=per.strat_fold.value_counts().sort_index().to_dict(),
         n_in_training_folds_1to9=int((per.strat_fold != 10).sum()),
         superclasses_labelled=per[per.labelled].superclasses.value_counts().to_dict(),
         superclasses_unlabelled=per[~per.labelled].superclasses.value_counts().to_dict(),
         unlabelled_records_preprocessing=per[~per.labelled].preprocessing.value_counts().to_dict())
json.dump(s, open(TABLES / "1g_benchmark_ids.json", "w"), indent=2, default=str)
print(json.dumps(s, indent=1, default=str))
