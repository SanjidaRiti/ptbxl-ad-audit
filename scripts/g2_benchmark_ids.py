"""Map the 400 localization-benchmark ECGs to PTB-XL ecg_ids and describe labelled vs unlabelled."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import *

fp = np.load(RAW / "fingerprints_500hz.npz")
X = np.load(EXTERNAL / "ECGAD_drive/benchmark/benchmark_data.npy", mmap_mode="r")
per = pd.read_csv(RAW / "1g_benchmark_per_record.csv")
ref = fp["raw_1000_1032"].reshape(len(fp["ecg_id"]), -1)
ids, dist = [], []
for i in range(len(X)):
    q = np.asarray(X[i, 1000:1032, :], np.float32).reshape(-1)
    d = np.abs(ref - q).max(1); j = int(np.argmin(d))
    ids.append(int(fp["ecg_id"][j])); dist.append(float(d[j]))
per["ecg_id"] = ids; per["match_maxabs_err"] = dist
df, scp = load_meta()
per["strat_fold"] = df.loc[ids, "strat_fold"].values
per["scp_codes"] = df.loc[ids, "scp_codes"].astype(str).values
per["superclasses"] = ["+".join(superclasses(df.loc[i, "scp_codes"], scp)) for i in ids]
per["labelled"] = per.n_pos_points_scored_region > 0
per.to_csv(RAW / "1g_benchmark_per_record.csv", index=False)
per[["idx", "ecg_id"]].to_csv(SPLITS / "localization_benchmark_ids.csv", index=False)
s = dict(n_exact_matches=int((per.match_maxabs_err < 1e-3).sum()), n_unique_ids=int(per.ecg_id.nunique()),
         folds=per.strat_fold.value_counts().sort_index().to_dict(),
         superclasses_labelled=per[per.labelled].superclasses.value_counts().to_dict(),
         superclasses_unlabelled=per[~per.labelled].superclasses.value_counts().to_dict())
json.dump(s, open(TABLES / "1g_benchmark_ids.json", "w"), indent=2, default=int)
print(json.dumps(s, indent=1, default=int))
