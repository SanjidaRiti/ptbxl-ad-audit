"""Step 6 (local methods, split S1): NSTDB noise, filter and normalisation sensitivity for PCA and the small AE.

variants written to results/scores/<method>__S1__<variant>__seed<k>.csv
  noise_<t>_<snr>dB   models trained on the default pipeline; test = noisy, val = clean   (PCA; AE seeds 0-4)
  filt_<f>            whole pipeline re-run with another filter                              (PCA; AE seeds 0-2)
  norm_zscore         per-lead z-score instead of min-max                                    (PCA; AE seeds 0-2)
Resumable: existing score files are skipped."""
import argparse, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from joblib import Parallel, delayed
from sklearn.decomposition import PCA
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import *
from data import load_split, signals, save_scores
from ae import AE, train_ae, err_ae
from preprocess import ecgad_filter, load_raw, NORMS
from nstdb_noise import add_noise, TYPES, SNRS

ap = argparse.ArgumentParser(); ap.add_argument("--threads", type=int, default=6)
ap.add_argument("--parts", default="noise,filt,norm")
a = ap.parse_args(); torch.set_num_threads(a.threads)
MODELS = RAW / "models"; MODELS.mkdir(exist_ok=True)
df, _ = load_meta()
sp = load_split("S1"); tr = sp[sp.subset == "train"]; ev = sp[sp.subset != "train"].reset_index(drop=True)
te_mask = (ev.subset == "test").values; valn_mask = ((ev.subset == "val") & (ev.label == 0)).values
log = lambda *x: print(time.strftime("%H:%M"), *x, flush=True)


def done(method, variant, seed):
    return (RESULTS / "scores" / f"{method}__S1__{variant}__seed{seed}.csv").exists()


def fit_pca(Xtr):
    return PCA(n_components=0.95, svd_solver="full").fit(Xtr.reshape(len(Xtr), -1))


def pca_err(p, X):
    Z = X.reshape(len(X), -1); return ((p.inverse_transform(p.transform(Z)) - Z) ** 2).mean(1)


def noisy_ds(e, t, snr):
    """Raw + NSTDB noise -> ECGAD filter -> crop 100:4900 -> 100 Hz -> per-lead min-max (default pipeline)."""
    x = ecgad_filter(add_noise(load_raw(df.loc[e, "filename_hr"]), e, t, snr, EXTERNAL / "nstdb"))[100:4900]
    x = x.reshape(960, 5, 12).mean(1)
    return NORMS["minmax"](x).T.astype(np.float32)


def run_variant(variant, Xtr, Xev, seeds, X_test_override=None):
    """Train PCA + AE on (Xtr, val normals of Xev); score Xev (optionally replacing test rows)."""
    Xs = Xev.copy()
    if X_test_override is not None:
        Xs[te_mask] = X_test_override
    if not done("pca", variant, 0):
        p = fit_pca(Xtr); d = ev.copy(); d["score"] = pca_err(p, Xs); save_scores("pca", "S1", 0, d, variant); log("pca", variant)
    for s in seeds:
        if done("small_ae", variant, s): continue
        m, info = train_ae(Xtr, Xev[valn_mask], s)
        d = ev.copy(); d["score"] = err_ae(m, Xs); save_scores("small_ae", "S1", s, d, variant)
        log("small_ae", variant, "seed", s, "epochs", info["epochs"])


parts = a.parts.split(",")
if "noise" in parts:
    Xtr = signals(tr.ecg_id.values); Xev = signals(ev.ecg_id.values)
    te_ids = ev.ecg_id.values[te_mask]
    noisy = {}
    for t in TYPES:
        for snr in SNRS:
            f = RAW / f"ds_noise_{t}_{snr}dB.npy"
            if not f.exists():
                np.save(f, np.stack(Parallel(n_jobs=8, batch_size=32)(delayed(noisy_ds)(e, t, snr) for e in te_ids)))
            noisy[(t, snr)] = np.load(f); log("noisy test set ready", t, snr)
    # PCA once, AE seeds 0-4 trained once each (weights saved), then all 9 noise conditions
    if not all(done("pca", f"noise_{t}_{snr}dB", 0) for t in TYPES for snr in SNRS):
        p = fit_pca(Xtr)
        for (t, snr), Xn in noisy.items():
            Xs = Xev.copy(); Xs[te_mask] = Xn; d = ev.copy(); d["score"] = pca_err(p, Xs)
            save_scores("pca", "S1", 0, d, f"noise_{t}_{snr}dB")
        log("pca noise done")
    for s in range(5):
        if all(done("small_ae", f"noise_{t}_{snr}dB", s) for t in TYPES for snr in SNRS): continue
        wf = MODELS / f"small_ae__S1__default__seed{s}.pt"
        m = AE()
        if wf.exists():
            m.load_state_dict(torch.load(wf))
        else:
            m, _ = train_ae(Xtr, Xev[valn_mask], s); torch.save(m.state_dict(), wf)
        clean = pd.read_csv(RESULTS / "scores" / f"small_ae__S1__default__seed{s}.csv")
        log(f"AE seed {s} retrained; max |score diff| vs original run = {np.abs(err_ae(m, Xev) - clean.score.values).max():.2e}")
        for (t, snr), Xn in noisy.items():
            Xs = Xev.copy(); Xs[te_mask] = Xn; d = ev.copy(); d["score"] = err_ae(m, Xs)
            save_scores("small_ae", "S1", s, d, f"noise_{t}_{snr}dB")
        log("AE noise done seed", s)

if "filt" in parts:
    for f in ["diag_0.5-40", "diag_0.05-150"]:
        cache = RAW / f"ds_S1_{f}.npz"
        if not cache.exists():
            ids = np.concatenate([tr.ecg_id.values, ev.ecg_id.values])
            X = np.stack(Parallel(n_jobs=8, batch_size=32)(delayed(lambda e: signals(np.array([e]), f, "minmax")[0])(e) for e in ids))
            np.savez(cache, X=X)
        X = np.load(cache)["X"]; run_variant(f"filt_{f}", X[:len(tr)], X[len(tr):], [0, 1, 2])

if "norm" in parts:
    run_variant("norm_zscore", signals(tr.ecg_id.values, norm="zscore"), signals(ev.ecg_id.values, norm="zscore"), [0, 1, 2])
log("ALL DONE")
