"""Step 4 local baselines: age-only, device-only probe, PCA, small conv AE (CPU), 5 seeds, splits S0/S1/S2."""
import argparse, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.decomposition import PCA
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import *
from data import load_split, signals, save_scores
from ae import AE, train_ae, err_ae, recon_ae

ap = argparse.ArgumentParser()
ap.add_argument("--methods", default="age,device,pca,ae"); ap.add_argument("--splits", default="S0,S1,S2")
ap.add_argument("--seeds", default="0,1,2,3,4"); ap.add_argument("--filt", default="ecgad"); ap.add_argument("--norm", default="minmax")
ap.add_argument("--variant", default="default"); ap.add_argument("--threads", type=int, default=6); ap.add_argument("--bench", action="store_true")
a = ap.parse_args(); torch.set_num_threads(a.threads)
meta = pd.read_csv(SPLITS / "record_metadata.csv", index_col=0)
seeds = [int(s) for s in a.seeds.split(",")]


log = []
if a.bench:
    import json
    from bench_local import bench_inputs, to_map
    from localization import evaluate_maps
    BENCH = {v: bench_inputs(v) for v in ["released", "normals_filtered"]}
    S1v = pd.read_csv(SPLITS / "S1.csv"); VN = sorted(S1v[(S1v.subset == "val") & (S1v.label == 0)].ecg_id)[:100]
    XVN = signals(np.array(VN), a.filt, a.norm)


def bench_eval(method, split, seed, recon):
    """recon: function (N,12,960)->(N,12,960) reconstruction. Threshold = 99th pct of val-normal map points."""
    if not a.bench:
        return
    q = float(np.percentile(to_map((recon(XVN) - XVN) ** 2).reshape(-1)[::7], 99))
    res = {}
    for v, Xb in BENCH.items():
        maps = to_map((recon(Xb) - Xb) ** 2)
        r, per = evaluate_maps(maps, thr=q, n_boot=300)
        res[v] = r
        per.to_csv(RAW / f"bench_per_record__{method}__{split}__{v}__seed{seed}.csv", index=False)
        if seed == 0 and split == "S1":
            np.save(RAW / f"bench_maps__{method}__S1__{v}__seed0.npy", maps.astype(np.float16))
    json.dump(dict(threshold_val_p99=q, **res), open(RESULTS / "scores" / f"bench__{method}__{split}__{a.variant}__seed{seed}.json", "w"), indent=1)
for split in a.splits.split(","):
    for seed in seeds:
        s = load_split(split, seed)
        tr = s[s.subset == "train"]; ev = s[s.subset != "train"].copy()
        valn = ev[(ev.subset == "val") & (ev.label == 0)]
        if "age" in a.methods and seed == seeds[0]:
            ev["score"] = meta.loc[ev.ecg_id, "age"].values; save_scores("age_only", split, 0, ev, a.variant)
        if "device" in a.methods and seed == seeds[0]:
            f9 = meta[(meta.strat_fold == 9) & (meta.superclasses.fillna("") != "")]
            rate = (f9.superclasses != "NORM").groupby(f9.device_group).mean()
            ev["score"] = meta.loc[ev.ecg_id, "device_group"].map(rate).values; save_scores("device_only", split, 0, ev, a.variant)
        if not ({"pca", "ae"} & set(a.methods.split(","))):
            continue
        t0 = time.time(); n_log = len(log)
        Xtr = signals(tr.ecg_id.values, a.filt, a.norm); Xev = signals(ev.ecg_id.values, a.filt, a.norm)
        Xva = Xev[((ev.subset == "val") & (ev.label == 0)).values]
        if "pca" in a.methods and seed == seeds[0]:               # deterministic: one run
            p = PCA(n_components=0.95, svd_solver="full").fit(Xtr.reshape(len(Xtr), -1))
            Z = Xev.reshape(len(Xev), -1)
            ev["score"] = ((p.inverse_transform(p.transform(Z)) - Z) ** 2).mean(1); save_scores("pca", split, 0, ev, a.variant)
            bench_eval("pca", split, 0, lambda X: p.inverse_transform(p.transform(X.reshape(len(X), -1))).reshape(X.shape).astype(np.float32))
            log.append(dict(split=split, method="pca", seed=0, n_components=int(p.n_components_), secs=time.time() - t0))
        done = (RESULTS / "scores" / f"small_ae__{split}__{a.variant}__seed{seed}.csv").exists()
        if "ae" in a.methods and not done:
            m, info = train_ae(Xtr, Xva, seed)
            ev["score"] = err_ae(m, Xev); save_scores("small_ae", split, seed, ev, a.variant)
            bench_eval("small_ae", split, seed, lambda X: recon_ae(m, X))
            log.append(dict(split=split, method="small_ae", seed=seed, epochs=info["epochs"], best_val_normal_mse=info["best_val_normal_mse"], secs=time.time() - t0))
        print(log[-1] if log else (split, seed), flush=True)
        if len(log) > n_log:
            lp = RAW / f"local_baselines_log__{a.variant}.csv"
            pd.DataFrame(log[n_log:]).to_csv(lp, mode="a", header=not lp.exists(), index=False)
