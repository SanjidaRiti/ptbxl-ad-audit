"""Map released train.npy to ecg_ids; finish S0 split file; quantify heartpy exclusion and label rule."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import *
from match import match_filtered

X = np.load(EXTERNAL / "ECGAD_drive/data/train.npy", mmap_mode="r")
print(X.shape, float(np.min(X[:50])), float(np.max(X[:50])))
ids, corr, scale = match_filtered(X)
df, scp = load_meta()
m = pd.DataFrame(dict(row=np.arange(len(X)), ecg_id=ids, corr=corr))
m["strat_fold"] = df.loc[ids, "strat_fold"].values
sup = [superclasses(df.loc[i, "scp_codes"], scp) for i in ids]
m["superclasses"] = ["+".join(s) for s in sup]
m.to_csv(RAW / "S0_train_mapping.csv", index=False)
te = pd.read_csv(SPLITS / "S0_test.csv")
s0 = pd.concat([pd.DataFrame(dict(ecg_id=m.ecg_id, subset="train", label=0, released_row=m.row)), te])
s0.to_csv(SPLITS / "S0.csv", index=False)

meta = pd.read_csv(SPLITS / "record_metadata.csv", index_col=0)
cand = meta[(meta.strat_fold != 10) & (meta.superclasses.fillna("").str.contains("NORM"))]
pure_tr = cand.index[cand.superclasses == "NORM"]; amb_tr = cand.index[cand.superclasses != "NORM"]
got = set(m.ecg_id)
ci = pd.read_csv(RAW / "cache_index.csv", index_col="ecg_id") if (RAW / "cache_index.csv").exists() else None
s = dict(n=len(m), n_corr_gt_0p9999=int((m["corr"] > 0.9999).sum()), n_unique=int(m.ecg_id.nunique()),
         folds=m.strat_fold.value_counts().sort_index().to_dict(),
         superclasses=m.superclasses.value_counts().to_dict(),
         pure_norm_train_folds_v103=len(pure_tr), pure_norm_included=int(len(got & set(pure_tr))),
         ambiguous_train_folds_v103=len(amb_tr), ambiguous_included=int(len(got & set(amb_tr))),
         pure_norm_excluded_ids=sorted(set(pure_tr) - got)[:50],
         n_pure_norm_excluded=len(set(pure_tr) - got),
         S1_val_fold9_normals_in_S0_train=int(m.strat_fold.eq(9).sum()))
if ci is not None:
    exc = sorted(set(pure_tr) - got)
    s["excluded_pure_norm_heartpy_ok_minmax"] = ci.reindex(exc).heartpy_ok_minmax.value_counts(dropna=False).to_dict()
json.dump(s, open(TABLES / "S0_train_mapping.json", "w"), indent=2, default=str)
print(json.dumps({k: v for k, v in s.items() if k != "pure_norm_excluded_ids"}, indent=1, default=str))
