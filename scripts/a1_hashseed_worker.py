"""Replicates the label rule of ECGAD data/preprocess.py (list(set(...))[0] == 'NORM') under the
current PYTHONHASHSEED and prints, as JSON, the train-normal and test-label assignment per ecg_id.
Signal-based exclusions (heartpy failure) are applied later; this isolates the hash dependence."""
import json, sys
sys.path.insert(0, sys.argv[1])
from common import load_meta
df, scp = load_meta()
agg = scp[scp.diagnostic == True]
out = {"train_norm": [], "test": {}}
for eid, row in df.iterrows():
    tmp = [agg.loc[k].diagnostic_class for k in row.scp_codes.keys() if k in agg.index]
    item = list(set(tmp))                      # exactly as in preprocess.py
    if len(item) == 0:                         # IndexError -> except -> record skipped
        continue
    if row.strat_fold != 10:
        if item[0] == "NORM":
            out["train_norm"].append(int(eid))
    else:
        out["test"][int(eid)] = 0 if item[0] == "NORM" else 1
print(json.dumps(out))
