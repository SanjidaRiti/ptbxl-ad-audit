"""Split loading and signal arrays for the local baselines."""
import numpy as np, pandas as pd
from common import SPLITS, RAW

_CI = None


def cache_index():
    global _CI
    if _CI is None:
        _CI = pd.read_csv(RAW / "cache_index.csv", index_col="ecg_id")
    return _CI


def load_split(name, seed=0):
    """Returns DataFrame ecg_id, subset in {train, val, test}, label. S0 has no validation fold: a fixed
    10% of its training normals (seeded by `seed`) is held out as 'val' (normals only)."""
    if name == "S0":
        s = pd.read_csv(SPLITS / "S0.csv")[["ecg_id", "subset", "label"]].copy()
        tr = s.index[s.subset == "train"]
        rng = np.random.default_rng(1000 + seed)
        s.loc[rng.choice(tr, int(0.1 * len(tr)), replace=False), "subset"] = "val"
        return s.reset_index(drop=True)
    return pd.read_csv(SPLITS / f"{name}.csv")


def signals(ecg_ids, filt="ecgad", norm="minmax", fs_out=100, cache=None):
    """(N, 12, T) float32. Default: cached ECGAD-filtered 500 Hz, crop 100:4900, average-pool to fs_out,
    per-lead normalisation."""
    from preprocess import NORMS, FILTERS, load_raw
    from common import load_meta
    k = 500 // fs_out
    if filt == "ecgad":
        C = np.load(RAW / "cache_ecgad_500hz.npy", mmap_mode="r") if cache is None else cache
        ci = cache_index()
        X = np.empty((len(ecg_ids), 5000, 12), np.float32)
        inc = np.isin(ecg_ids, ci.index)
        rows = ci.loc[np.asarray(ecg_ids)[inc], "cache_row"].values
        order = np.argsort(rows)
        tmp = np.empty((len(rows), 5000, 12), np.float32); tmp[order] = C[rows[order]]
        X[inc] = tmp
        if (~inc).any():                       # records not cached (no superclass in v1.0.3)
            from preprocess import ecgad_filter
            df, _ = load_meta()
            for i in np.where(~inc)[0]:
                X[i] = ecgad_filter(load_raw(df.loc[ecg_ids[i], "filename_hr"]))
    else:
        df, _ = load_meta()
        X = np.stack([FILTERS[filt](load_raw(df.loc[e, "filename_hr"])) for e in ecg_ids]).astype(np.float32)
    X = X[:, 100:4900]
    X = X.reshape(len(X), 4800 // k, k, 12).mean(2)
    X = np.stack([NORMS[norm](x) for x in X]) if norm != "none" else X
    return np.ascontiguousarray(X.transpose(0, 2, 1)).astype(np.float32)


def save_scores(method, split, seed, df, variant="default"):
    from common import RESULTS
    p = RESULTS / "scores" / f"{method}__{split}__{variant}__seed{seed}.csv"
    df[["ecg_id", "subset", "label", "score"]].to_csv(p, index=False)
    return p
