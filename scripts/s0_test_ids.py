"""Map released test.npy/label.npy to ecg_ids; compare with rule-based labels."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import *
from match import match_filtered

D = EXTERNAL / "ECGAD_drive/data"
T = np.load(D / "test.npy", mmap_mode="r"); L = np.load(D / "label.npy")
print(T.shape, T.dtype, L.shape, np.bincount(L.astype(int)))
ids, corr, scale = match_filtered(T)
df, scp = load_meta()
present = np.isin(ids, df.index)
out = pd.DataFrame(dict(row=np.arange(len(T)), ecg_id=ids, corr=corr, amp_ratio=scale, label=L.astype(int)))
out["matched"] = out["corr"] > 0.9999
out["strat_fold"] = df.loc[ids, "strat_fold"].values
sup = [superclasses(df.loc[i, "scp_codes"], scp) for i in ids]
out["superclasses"] = ["+".join(s) for s in sup]
out["pure_norm"] = [s == ["NORM"] for s in sup]
out["ambiguous"] = [("NORM" in s and len(s) > 1) for s in sup]
out.to_csv(RAW / "S0_test_mapping.csv", index=False)
mm = out[~out.matched]
s = dict(n=len(out), n_matched=int(out.matched.sum()), n_unique_ids=int(out[out.matched].ecg_id.nunique()),
         amp_ratio_quantiles=out.amp_ratio.quantile([0, .5, 1]).round(4).tolist(),
         value_range_first100=[float(np.min(T[:100])), float(np.max(T[:100]))],
         label_vs_rule=pd.crosstab(out.label, out.superclasses.where(~out.pure_norm & ~out.ambiguous, out.superclasses)).shape,
         label0_pure_norm=int(((out.label == 0) & out.pure_norm).sum()),
         label0_ambiguous=int(((out.label == 0) & out.ambiguous).sum()),
         label1_ambiguous=int(((out.label == 1) & out.ambiguous).sum()),
         label1_pure_norm=int(((out.label == 1) & out.pure_norm).sum()),
         label0_other=int(((out.label == 0) & ~out.pure_norm & ~out.ambiguous).sum()),
         folds=out.strat_fold.value_counts().to_dict(),
         unmatched_rows=mm[["row", "ecg_id", "corr", "label"]].values.tolist()[:20])
json.dump(s, open(TABLES / "S0_test_mapping.json", "w"), indent=2, default=str)
print(json.dumps(s, indent=1, default=str))
