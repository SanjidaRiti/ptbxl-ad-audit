"""Build ECGAD-filtered float32 cache for all records with a diagnostic superclass, and record
heartpy success (the ECGAD exclusion criterion) on lead II, before and after min-max normalisation."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import *
from preprocess import load_raw, ecgad_filter, minmax, rpeaks

df, _ = load_meta()
meta = pd.read_csv(SPLITS / "record_metadata.csv", index_col=0)
ids = meta.index[meta.superclasses.fillna("") != ""].values


def one(eid):
    x = ecgad_filter(load_raw(df.loc[eid, "filename_hr"]))
    p_raw, ok_raw = rpeaks(x[:, 1])
    p_mm, ok_mm = rpeaks(minmax(x)[:, 1])
    return x.astype(np.float32), ok_raw, ok_mm, len(p_raw)


cache = np.lib.format.open_memmap(RAW / "cache_ecgad_500hz.npy", mode="w+", dtype=np.float32, shape=(len(ids), 5000, 12))
info = []
B = 1024
for s in range(0, len(ids), B):
    res = Parallel(n_jobs=8)(delayed(one)(e) for e in ids[s:s + B])
    for k, r in enumerate(res):
        cache[s + k] = r[0]; info.append((ids[s + k], r[1], r[2], r[3]))
    print(s + len(res), flush=True)
cache.flush()
inf = pd.DataFrame(info, columns=["ecg_id", "heartpy_ok_filtered", "heartpy_ok_minmax", "n_peaks"])
inf["cache_row"] = np.arange(len(inf))
inf.to_csv(RAW / "cache_index.csv", index=False)
