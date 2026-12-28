"""Step 2: score the released checkpoint on the released test set and localisation benchmark (CPU).
Variants: 'released' (exactly as test.py), 'test_minmax' (test global ECG min-max normalised as in training),
'bench_released' (PixelTestSet: min-max of benchmark_data), 'bench_normals_filtered' (raw normals ECGAD-filtered first)."""
import argparse, pickle, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import *
from mcf_eval import load_model, score_record
from preprocess import rpeaks, minmax, ecgad_filter

ap = argparse.ArgumentParser(); ap.add_argument("--variant", required=True, choices=["test_released", "test_minmax", "bench_released", "bench_normals_filtered", "val_normals"]); ap.add_argument("--threads", type=int, default=8)
a = ap.parse_args()
torch.set_num_threads(a.threads); dev = torch.device("cpu")
model = load_model(EXTERNAL / "ECGAD_drive/ckpt/mymodel.pt", dev)
D = EXTERNAL / "ECGAD_drive"
part = RAW / f"mcf_ckpt_{a.variant}.partial.pkl"
out = pickle.load(open(part, "rb")) if part.exists() else dict(variant=a.variant, comps=[], rpeak_ok=[], maps=None)
start = len(out["comps"]); print("resume from", start, flush=True)


def checkpoint(i):
    pickle.dump(out, open(part, "wb"))
if a.variant == "val_normals":
    import json
    from data import signals
    s1 = pd.read_csv(SPLITS / "S1.csv"); vn = sorted(s1[(s1.subset == "val") & (s1.label == 0)].ecg_id)[:100]
    C = np.load(RAW / "cache_ecgad_500hz.npy", mmap_mode="r"); ci = pd.read_csv(RAW / "cache_index.csv", index_col="ecg_id")
    pts = []
    for e in vn:
        x = minmax(np.asarray(C[ci.loc[e, "cache_row"]], np.float64)); r, ok = rpeaks(x[:, 1])
        pts.append(score_record(model, x, r, dev, want_map=True)[1].reshape(-1)[::7])
    pts = np.concatenate(pts)
    json.dump(dict(n_records=len(vn), ids=[int(v) for v in vn], note="in-sample for the released checkpoint (fold 9 in its training set)",
                   quantiles={str(k): float(np.percentile(pts, k)) for k in [90, 95, 99, 99.5]}),
              open(RAW / "mcf_ckpt_val_normal_map_quantiles.json", "w"), indent=1)
    sys.exit(0)
if a.variant.startswith("test"):
    X = np.load(D / "data/test.npy", mmap_mode="r")
    for i in range(start, len(X)):
        x = np.asarray(X[i])
        if a.variant == "test_minmax":
            x = minmax(x)
        r, ok = rpeaks(x[:, 1])
        c, _ = score_record(model, x, r, dev)
        out["comps"].append(c); out["rpeak_ok"].append(ok)
        if i % 100 == 0: print(i, time.strftime("%X"), flush=True); checkpoint(i)
else:
    X = np.load(D / "benchmark/benchmark_data.npy", mmap_mode="r")
    ids = pd.read_csv(SPLITS / "localization_benchmark_ids.csv")
    mp = RAW / f"mcf_ckpt_{a.variant}_maps.npy"
    maps = np.lib.format.open_memmap(mp, mode="r+" if mp.exists() else "w+", dtype=np.float32, shape=(len(X), 4800, 12))
    for i in range(start, len(X)):
        x = np.asarray(X[i])
        if a.variant == "bench_normals_filtered" and ids.preprocessing[i] == "raw":
            x = ecgad_filter(x)
        x = minmax(x)                                     # PixelTestSet normalisation
        r, ok = rpeaks(x[:, 1])
        c, m = score_record(model, x, r, dev, want_map=True)
        out["comps"].append(c); out["rpeak_ok"].append(ok); maps[i] = m
        if i % 25 == 0: print(i, time.strftime("%X"), flush=True); maps.flush(); checkpoint(i)
    maps.flush()
pickle.dump(out, open(RAW / f"mcf_ckpt_{a.variant}.pkl", "wb")); part.unlink(missing_ok=True)
print("done", a.variant)
