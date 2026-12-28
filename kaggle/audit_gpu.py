"""PTB-XL anomaly-detection audit: GPU training + scoring of MCF (Jiang et al. 2023), TSRNet (Bui et al. 2024)
and STAE (Daci et al., Sensors 2026; official code github.com/ECGAI-Research/STAE @ 5b0a414).

One process = one (method, split, seed, filter). Faithful to the authors' code with these deliberate changes:
  * no checkpoint selection on test: train a fixed 50 epochs and keep the final model;
  * full seeding (python, numpy, torch) - the original code leaves the CPU RNG unseeded;
  * R-peaks precomputed once per record (heartpy is deterministic, so this is identical to doing it per epoch);
  * evaluation on our fixed split files (val + test), both normalisation protocols:
      'released'   = test global ECG not normalised (as in the released code/data),
      'consistent' = test global ECG min-max normalised like training;
  * localisation maps on the 400-ECG benchmark (MCF exactly as test.py; TSRNet analogously).

Usage (Kaggle):  python audit_gpu.py --method mcf --split S1 --seed 0 --ptbxl <PTB-XL 1.0.3 root> --pkg <audit-pkg dir>
"""
import argparse, copy, json, math, os, random, sys, time, warnings
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn.functional as F
import wfdb, heartpy as hp
from scipy.signal import butter, filtfilt, stft
from scipy.ndimage import gaussian_filter
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--method", choices=["mcf", "tsrnet", "stae"])
ap.add_argument("--split", choices=["S0", "S1", "S2"])
ap.add_argument("--seed", type=int)
ap.add_argument("--prep", action="store_true", help="CPU-only: build the preprocessing cache for --filt and exit")
ap.add_argument("--cache", default=None, help="cache root (default: search /kaggle/input/**/cache/<filt>)")
ap.add_argument("--filt", default="ecgad", choices=["ecgad", "diag_0.5-40", "diag_0.05-150"])
ap.add_argument("--ptbxl", required=True); ap.add_argument("--pkg", required=True)
ap.add_argument("--out", default="/kaggle/working/out"); ap.add_argument("--epochs", type=int, default=50)
ap.add_argument("--gpu", type=int, default=0); ap.add_argument("--workers", type=int, default=4)
ap.add_argument("--track", type=int, default=0, help="score val+test every N epochs (audit of checkpoint selection)")
ap.add_argument("--noise", action="store_true", help="also score NSTDB-noised test sets (bw/em/ma x 12/6/0 dB)")
ap.add_argument("--no_bench", action="store_true"); ap.add_argument("--smoke", action="store_true", help="tiny run to test the pipeline")
A = ap.parse_args()
assert A.prep or (A.method and A.split and A.seed is not None), "--method, --split, --seed required unless --prep"
PKG, ROOT = Path(A.pkg), Path(A.ptbxl)
OUT = Path(A.out) / ("prep" if A.prep else f"{A.method}__{A.split}__{A.filt}__seed{A.seed}"); OUT.mkdir(parents=True, exist_ok=True)
DEV = torch.device(f"cuda:{A.gpu}" if torch.cuda.is_available() else "cpu")
FS = 500
SEED = A.seed if A.seed is not None else 0
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
log = open(OUT / "log.txt", "a")


def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); log.write(s + "\n"); log.flush()


# ----------------------------------------------------------------------------- preprocessing
def ecgad_filter(x):
    out = np.empty_like(x)
    for l in range(x.shape[1]):
        y = hp.filter_signal(x[:, l], sample_rate=FS, filtertype="highpass", cutoff=1)
        y = hp.filter_signal(y, sample_rate=FS, cutoff=35, filtertype="notch")
        out[:, l] = hp.filter_signal(y, sample_rate=FS, filtertype="lowpass", cutoff=25)
    return out


def bandpass(x, lo, hi, order=2):
    b, a = butter(order, lo / (FS / 2), "high"); y = filtfilt(b, a, x, axis=0)
    b, a = butter(order, hi / (FS / 2), "low"); return filtfilt(b, a, y, axis=0)


FILTERS = {"ecgad": ecgad_filter, "diag_0.5-40": lambda x: bandpass(x, 0.5, 40), "diag_0.05-150": lambda x: bandpass(x, 0.05, 150)}


def minmax(x):
    mn, mx = x.min(0, keepdims=True), x.max(0, keepdims=True)
    return 2 * (x - mn) / (mx - mn + 1e-12) - 1


def fallback_rpeaks(lead):
    from scipy.signal import find_peaks
    y = bandpass(lead[:, None], 5, 20)[:, 0]
    env = np.convolve(np.diff(y, prepend=y[0]) ** 2, np.ones(60) / 60, mode="same")
    cand, _ = find_peaks(env, height=0.3 * np.percentile(env, 99), distance=int(0.3 * FS))
    w = int(0.08 * FS)
    return np.array([max(0, c - w) + int(np.argmax(np.abs(lead[max(0, c - w):c + w]))) for c in cand], int)


def rpeaks(lead):
    try:
        wd, _ = hp.process(lead, float(FS)); return np.asarray(wd["peaklist"]), True
    except Exception:
        return fallback_rpeaks(lead), False


def load_one(fn):
    x = wfdb.rdsamp(str(ROOT / fn))[0].astype(np.float64)
    y = FILTERS[A.filt](x)
    r_mm, ok_mm = rpeaks(minmax(y)[:, 1]); r_raw, ok_raw = rpeaks(y[:, 1])
    return y.astype(np.float32), r_mm, r_raw, ok_mm and ok_raw


def noisy_one(job):
    """NSTDB noise added to the raw record, then this run's filter; R-peaks for the released protocol."""
    sys.path.insert(0, str(PKG)); from nstdb_noise import add_noise
    e, fn, t, snr = job
    x = add_noise(wfdb.rdsamp(str(ROOT / fn))[0].astype(np.float64), e, t, snr, PKG / "nstdb")
    y = FILTERS[A.filt](x)
    return y.astype(np.float32), rpeaks(y[:, 1])[0]


# ----------------------------------------------------------------------------- data
db = pd.read_csv(ROOT / "ptbxl_database.csv", index_col="ecg_id")
assert len(db) == 21799, "expects PTB-XL v1.0.3 (21799 records)"
if A.prep:
    sp = None
elif A.split == "S0":
    sp = pd.read_csv(PKG / "splits/S0.csv")[["ecg_id", "subset", "label"]]      # released train (no val) + released test
else:
    sp = pd.read_csv(PKG / f"splits/{A.split}.csv")
def smoke_subset(d):
    return pd.concat([d[d.subset == "train"].head(96), d[d.subset != "train"].groupby(["subset", "label"]).head(16)])


if A.smoke and sp is not None:
    sp = smoke_subset(sp)
SIG, R_MM, R_RAW, OK, tr_ids, ev = {}, {}, {}, {}, None, None
NOISE_CACHE = None


def find_cache():
    import glob as _g
    roots = [A.cache] if A.cache else sorted(_g.glob("/kaggle/input/**/cache", recursive=True))
    for r in roots:
        if r and (Path(r) / A.filt / "index.csv").exists():
            return Path(r) / A.filt
    return None


def build_cache():
    """--prep: filter every record used by any split (+ noisy S1 test sets for the default filter) once."""
    import pickle
    sps = {k: pd.read_csv(PKG / f"splits/{k}.csv") for k in ["S0", "S1", "S2"]}
    if A.smoke: sps = {"S1": smoke_subset(sps["S1"])}
    ids = sorted(set(sps["S1"].ecg_id)) if A.filt != "ecgad" else sorted(set().union(*[set(d.ecg_id) for d in sps.values()]))
    C = OUT / "cache" / A.filt; C.mkdir(parents=True, exist_ok=True); t0 = time.time()
    mm = np.lib.format.open_memmap(C / "signals.npy", mode="w+", dtype=np.float32, shape=(len(ids), 5000, 12))
    peaks = {}
    with Pool(A.workers) as pool:
        for i, r in enumerate(pool.imap(load_one, [db.loc[e, "filename_hr"] for e in ids], chunksize=16)):
            mm[i] = r[0]; peaks[ids[i]] = (r[1], r[2], r[3])
            if i % 1000 == 0: P(f"[prep {A.filt}] {i}/{len(ids)} {time.time() - t0:.0f}s")
    mm.flush(); pickle.dump(peaks, open(C / "rpeaks.pkl", "wb"))
    pd.DataFrame(dict(ecg_id=ids, row=np.arange(len(ids)))).to_csv(C / "index.csv", index=False)
    P(f"[prep {A.filt}] signals done: {len(ids)} records {time.time() - t0:.0f}s")
    if A.filt != "ecgad": return
    sys.path.insert(0, str(PKG)); from nstdb_noise import TYPES, SNRS
    te = sorted(set(sps["S1"][sps["S1"].subset == "test"].ecg_id))
    pd.DataFrame(dict(ecg_id=te, row=np.arange(len(te)))).to_csv(C / "noise_index.csv", index=False)
    for t in TYPES:
        for snr in SNRS:
            mm = np.lib.format.open_memmap(C / f"noise_{t}_{snr}dB.npy", mode="w+", dtype=np.float32, shape=(len(te), 5000, 12))
            pk = []
            with Pool(A.workers) as pool:
                for i, (x, r) in enumerate(pool.imap(noisy_one, [(e, db.loc[e, "filename_hr"], t, snr) for e in te], chunksize=16)):
                    mm[i] = x; pk.append(r)
            mm.flush(); pickle.dump(pk, open(C / f"noise_{t}_{snr}dB_rpeaks.pkl", "wb"))
            P(f"[prep noise {t} {snr} dB] done {time.time() - t0:.0f}s")


def load_data():
    """Filtered signals + R-peaks: from the prep cache if attached, else computed here (spawn-safe)."""
    global tr_ids, ev, NOISE_CACHE
    import pickle
    uniq = sp.ecg_id.unique(); t0 = time.time(); C = find_cache()
    if C is not None:
        idx = pd.read_csv(C / "index.csv").set_index("ecg_id").row
        mm = np.load(C / "signals.npy", mmap_mode="r"); pk = pickle.load(open(C / "rpeaks.pkl", "rb"))
        missing = [e for e in uniq if e not in idx.index]
        assert not missing, f"cache lacks {len(missing)} records"
        for e in uniq:
            SIG[e] = np.asarray(mm[idx[e]]); R_MM[e], R_RAW[e], OK[e] = pk[e]
        if (C / "noise_index.csv").exists(): NOISE_CACHE = C
        P(f"loaded {len(uniq)} records from cache {C} in {time.time() - t0:.0f}s")
    else:
        with Pool(A.workers) as pool:
            res = pool.map(load_one, [db.loc[e, "filename_hr"] for e in uniq], chunksize=32)
        for e, r in zip(uniq, res):
            SIG[e], R_MM[e], R_RAW[e], OK[e] = r
        P(f"loaded {len(uniq)} records in {time.time() - t0:.0f}s (no cache)")
    P(f"heartpy failures {sum(not v for v in OK.values())}")
    tr_ids = sp[sp.subset == "train"].ecg_id.values                              # duplicates kept for S0 (as released)
    ev = sp[sp.subset != "train"].reset_index(drop=True)


def valid_beats(r):
    return [int(v) for v in r if 200 < v < 4800 - 400]


# ----------------------------------------------------------------------------- models
def import_method():
    if A.method == "mcf":
        sys.path.insert(0, str(PKG / "ECGAD")); from model import MCF
        return MCF(enc_in=12, hidden=50)
    if A.method == "stae":
        sys.path.insert(0, str(PKG / "STAE")); from lib.STAE import STAE
        return STAE(enc_in=12)
    sys.path.insert(0, str(PKG / "TSRNet")); from lib.TSRNet import TSRNet
    return TSRNet(enc_in=12)


# authors' optimiser settings and epoch loops: MCF range(1, E+1); TSRNet and STAE range(0, E+1) (51 epochs)
HP = {"mcf": dict(lr=1e-4, wd=1e-5, first_epoch=1), "tsrnet": dict(lr=1e-4, wd=1e-5, first_epoch=0),
      "stae": dict(lr=5e-5, wd=1e-4, first_epoch=0)}


def generate_trend(ecg):
    avg = torch.full((1, 1, 10), 0.1, device=ecg.device); dif = torch.tensor([-1.0, 1.0], device=ecg.device).view(1, 1, 2)
    outs = [F.pad(F.conv1d(F.conv1d(ecg[:, :, i:i + 1].transpose(1, -1), avg), dif), (5, 5)).transpose(1, -1) for i in range(ecg.shape[-1])]
    res = torch.cat(outs, -1)
    mn = res.amin(dim=(1, 2), keepdim=True); mx = res.amax(dim=(1, 2), keepdim=True)
    return 2 * (res - mn) / (mx - mn) - 1


def minmax_t(x):
    mn = x.amin(1, keepdim=True); mx = x.amax(1, keepdim=True)
    return 2 * (x - mn) / (mx - mn) - 1


def spectrogram(x):  # x (4800, 12) -> (63, 78, 12), as TSRNet dataloader
    _, _, Z = stft(x.transpose(1, 0), fs=500, window="hann", nperseg=125)
    return np.abs(Z).transpose(1, 2, 0).astype(np.float32)


class TrainDS(torch.utils.data.Dataset):
    def __init__(s, ids):
        s.ids = [e for e in ids if (A.method != "mcf" or len(valid_beats(R_MM[e])) > 0)]
        s.X = {e: minmax(SIG[e].astype(np.float64)).astype(np.float32) for e in set(s.ids)}
        s.R = {e: valid_beats(R_MM[e]) for e in set(s.ids)}

    def __len__(s):
        return len(s.ids)

    def __getitem__(s, i):
        e = s.ids[i]; x = s.X[e]
        if A.method == "mcf":                       # dataloader.TrainSet: random beat with 200 < R < 4400
            r = random.choice(s.R[e])
            beat = minmax(x[r - 140:r + 340].astype(np.float64)).astype(np.float32)
            return beat, x[100:4900]
        g = x[100:4900]
        return g, spectrogram(g)


def seed_worker(wid):
    s = torch.initial_seed() % 2 ** 32; np.random.seed(s); random.seed(s)


def train(model):
    ds = TrainDS(tr_ids)
    g = torch.Generator(); g.manual_seed(A.seed)
    dl = torch.utils.data.DataLoader(ds, batch_size=32, shuffle=True, num_workers=A.workers, pin_memory=True,
                                     worker_init_fn=seed_worker, generator=g, persistent_workers=True)
    hp_ = HP[A.method]
    opt = torch.optim.AdamW(model.parameters(), lr=hp_["lr"], weight_decay=hp_["wd"])
    hist = []
    for ep in range(hp_["first_epoch"], A.epochs + 1):
        lr = hp_["lr"] * 0.5 * (1. + math.cos(math.pi * ep / A.epochs))      # adjust_learning_rate (called before each epoch)
        for pg in opt.param_groups: pg["lr"] = lr
        model.train(); tot, n, t0 = 0.0, 0, time.time()
        for b in dl:
            if A.method == "mcf":
                loc, glo = b[0].to(DEV).float(), b[1].to(DEV).float()
                trend = generate_trend(glo); bs, Ll, _ = loc.shape; Lg = glo.shape[1]
                mask = torch.zeros((bs, Lg, 1), dtype=torch.bool, device=DEV); pl = Lg // 100
                for j in random.sample(range(0, 100), 30): mask[:, j * pl:(j + 1) * pl] = 1
                mg = torch.mul(glo, ~mask)
                cl = Ll * 30 // 100; ci = random.randint(1, Ll - cl - 2)
                ml = loc.clone(); ml[:, ci:ci + cl, :] = 0
                (gg, gv), (gl, lv), gt = model(mg, ml, trend)
                loss = (torch.mean(torch.exp(-gv) * (gg - glo) ** 2) + torch.mean(gv) +
                        torch.mean(torch.exp(-lv) * (gl - loc) ** 2) + torch.mean(lv) + torch.mean((gt - glo) ** 2))
            else:
                t, s = b[0].to(DEV).float(), b[1].to(DEV).float()
                bs, Lt, _ = t.shape
                mask = torch.zeros((bs, Lt, 1), dtype=torch.bool, device=DEV); pl = Lt // 100
                for j in random.sample(range(0, 100), 30): mask[:, j * pl:(j + 1) * pl] = 1
                mt = torch.mul(t, ~mask)
                _, fd, td, _ = s.shape
                ms = torch.zeros((bs, fd, td, 1), dtype=torch.bool, device=DEV)
                for j in random.sample(range(0, 66), 20): ms[:, :, j:j + 1, :] = 1
                gt_, tv = model(mt, torch.mul(s, ~ms))
                loss = torch.mean(torch.exp(-tv) * (gt_ - t) ** 2 + (1e-10 if A.method == "stae" else 0)) + torch.mean(tv)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(b[0]); n += len(b[0])
        hist.append(tot / n); P(f"epoch {ep} loss {tot / n:.5f} lr {lr:.2e} {time.time() - t0:.0f}s")
        if A.track and ep > 0 and ep % A.track == 0 and ep < A.epochs:
            track_epoch(model, ep)
    torch.save({"model_state_dict": model.state_dict()}, OUT / "final.pt")
    json.dump(hist, open(OUT / "train_loss.json", "w"))


# ----------------------------------------------------------------------------- scoring
@torch.no_grad()
def score_mcf(model, x, r, want_map=False, chunk=24):
    ori = torch.as_tensor(x, dtype=torch.float32, device=DEV)[None]; g = ori[:, 100:4900]; trend = generate_trend(g)
    beats = valid_beats(r)
    if not beats: return np.zeros((0, 3, 5), np.float32), None
    loc = minmax_t(torch.stack([ori[0, v - 140:v + 340] for v in beats])); M, J = len(beats), 3
    gm = []
    for j in range(J):
        m = torch.zeros((4800, 1), dtype=torch.bool, device=DEV)
        for k in range(30): c = 48 * j + 160 * k; m[c:c + 48] = 1
        gm.append(m)
    mg = torch.stack([g[0] * ~gm[j] for j in range(J)])
    ml = loc.clone().unsqueeze(1).repeat(1, J, 1, 1)
    for j in range(J): ml[:, j, [20, 70, 120, 170, 220][j % 5]:[20, 70, 120, 170, 220][j % 5] + 100, :] = 0
    G = mg.unsqueeze(0).expand(M, J, 4800, 12).reshape(M * J, 4800, 12); L = ml.reshape(M * J, 480, 12)
    T = trend.expand(M * J, 4800, 12)
    o = [model(G[s:s + chunk], L[s:s + chunk], T[s:s + chunk]) for s in range(0, M * J, chunk)]
    gg = torch.cat([q[0][0] for q in o]); gv = torch.cat([q[0][1] for q in o]); gl = torch.cat([q[1][0] for q in o])
    lv = torch.cat([q[1][1] for q in o]); gt = torch.cat([q[2] for q in o])
    ge = (gg - g) ** 2; le = (gl - loc.repeat_interleave(J, 0)) ** 2; te = (gt - g) ** 2
    comp = torch.stack([(torch.exp(-gv) * ge).mean((1, 2)), (torch.exp(-lv) * le).mean((1, 2)), te.mean((1, 2)),
                        ge.mean((1, 2)), le.mean((1, 2))], -1).view(M, J, 5).cpu().numpy()
    amap = None
    if want_map:
        glob = ((torch.exp(-gv) * ge + te).view(M, J, 4800, 12).sum(1) / 3).mean(0)
        la = torch.zeros((5000, 12), device=DEV); lw = (torch.exp(-lv) * le).view(M, J, 480, 12).sum(1)
        for bi, v in enumerate(beats): la[v - 140:v + 340] += lw[bi]
        amap = (glob + (la / 3)[100:4900]).cpu().numpy()
        for l in range(12): amap[:, l] = gaussian_filter(amap[:, l], sigma=15)
    return comp, amap


@torch.no_grad()
def score_tsr(model, x, r, want_map=False):
    """TSRNet test.py: 3 deterministic masks; score = mean exp(-var)*err (all points) and peak-based variant
    (only points within +-240 of valid R-peaks, the published 'Peak-based Error')."""
    g = x[100:4900]; t = torch.as_tensor(g, device=DEV)[None]
    s = torch.as_tensor(spectrogram(g), device=DEV)[None]
    pk = torch.zeros((4800, 12), dtype=torch.bool, device=DEV)
    for v in valid_beats(r): pk[max(0, v - 240):v + 240] = 1
    full, peak, raw, maps = [], [], [], []
    for j in range(3):
        m = torch.zeros((1, 4800, 1), dtype=torch.bool, device=DEV)
        for k in range(30): c = 48 * j + 160 * k; m[:, c:c + 48] = 1
        ms = torch.zeros((1, 63, s.shape[2], 1), dtype=torch.bool, device=DEV)
        for k in range(20): c = 1 * j + (66 // 20) * k; ms[:, :, c:c + 1] = 1
        gt_, tv = model(torch.mul(t, ~m), torch.mul(s, ~ms))
        e = torch.exp(-tv) * (gt_ - t) ** 2
        full.append(float(e.mean())); raw.append(float(((gt_ - t) ** 2).mean()))
        peak.append(float((e[0] * pk).sum() / pk.sum()) if pk.any() else float(e.mean()))
        if want_map: maps.append(e[0])
    amap = None
    if want_map:
        amap = torch.stack(maps).mean(0).cpu().numpy()
        for l in range(12): amap[:, l] = gaussian_filter(amap[:, l], sigma=15)
    return np.array([np.mean(full), np.mean(peak), np.mean(raw)]), amap


def score_eval(model, proto):
    """Score val+test under one normalisation protocol. Returns (DataFrame, per-beat comps for MCF)."""
    model.eval(); rows, comps = [], {}
    for i, rr in ev.iterrows():
        e = rr.ecg_id; x = SIG[e].astype(np.float64)
        if proto == "consistent": x = minmax(x)
        r = R_RAW[e] if proto == "released" else R_MM[e]
        if A.method == "mcf":
            c, _ = score_mcf(model, x, r); comps[i] = c
            sc = float((c[:, :, 0] + c[:, :, 1] + c[:, :, 2]).mean(1).mean()) if len(c) else np.nan
            rows.append(dict(ecg_id=e, subset=rr.subset, label=rr.label, score=sc, n_beats=len(c)))
        else:
            v, _ = score_tsr(model, x.astype(np.float32), r)
            main = v[0] if A.method == "stae" else v[1]
            rows.append(dict(ecg_id=e, subset=rr.subset, label=rr.label, score=main, score_full=v[0], score_peak=v[1], score_noweight=v[2]))
    return pd.DataFrame(rows), comps


def auroc_of(d, subset):
    g = d[(d.subset == subset) & d.score.notna()]
    return float(roc_auc_score(g.label, g.score))


def run_eval(model):
    for proto in ["released", "consistent"]:
        t0 = time.time(); d, comps = score_eval(model, proto)
        d.to_csv(OUT / f"scores_{proto}.csv", index=False)
        if A.method == "mcf": np.save(OUT / f"comps_{proto}.npy", np.array([comps[i] for i in range(len(ev))], dtype=object), allow_pickle=True)
        P(f"[{proto}] test AUROC {auroc_of(d, 'test'):.4f}  n={int((d.subset == 'test').sum())}  {time.time() - t0:.0f}s")


def track_epoch(model, ep):
    """--track: score val+test (released protocol) at this epoch. Saved for the audit only: the main result
    is the final epoch; val-selected and test-selected (authors' practice) are reported as separate variants."""
    t0 = time.time(); d, _ = score_eval(model, "released"); model.train()
    d.to_csv(OUT / f"scores_epoch{ep:03d}.csv", index=False)
    tr = json.load(open(OUT / "tracking.json")) if (OUT / "tracking.json").exists() else []
    va = auroc_of(d, "val") if (d.subset == "val").any() else None          # S0 has no validation fold
    tr.append(dict(epoch=ep, val_auroc=va, test_auroc=auroc_of(d, "test"), secs=time.time() - t0))
    json.dump(tr, open(OUT / "tracking.json", "w"), indent=1)
    P(f"[track epoch {ep}] val AUROC {va if va is None else round(va, 4)}  test AUROC {tr[-1]['test_auroc']:.4f}  {time.time() - t0:.0f}s")


def val_normal_quantiles(model, n=100):
    """Point-score quantiles on maps of n fixed fold-9 normal ECGs (S1 validation normals), used as the
    label-free localisation threshold (in-sample for S0 runs, whose training set contains fold 9)."""
    s1 = pd.read_csv(PKG / "splits/S1.csv"); vn = sorted(s1[(s1.subset == "val") & (s1.label == 0)].ecg_id)
    vn = [e for e in vn if e in SIG][: (8 if A.smoke else n)]
    pts = []
    for e in vn:
        x = minmax(SIG[e].astype(np.float64)); r = R_MM[e]
        m = score_mcf(model, x, r, True)[1] if A.method == "mcf" else score_tsr(model, x.astype(np.float32), r, True)[1]
        if m is not None: pts.append(m.reshape(-1)[::7])
    pts = np.concatenate(pts)
    q = {str(k): float(np.percentile(pts, k)) for k in [90, 95, 99, 99.5]}
    json.dump(dict(n_records=len(vn), quantiles=q, ids=[int(v) for v in vn]), open(OUT / "val_normal_map_quantiles.json", "w"))
    return q


def run_noise(model):
    """Test set only, released protocol (test global ECG not normalised), validation kept clean."""
    sys.path.insert(0, str(PKG)); from nstdb_noise import TYPES, SNRS
    model.eval(); te = ev[ev.subset == "test"].reset_index(drop=True)
    for t in TYPES:
        for snr in SNRS:
            f = OUT / f"scores_noise_{t}_{snr}dB.csv"
            if f.exists(): continue
            t0 = time.time()
            if NOISE_CACHE is not None:
                import pickle
                ni = pd.read_csv(NOISE_CACHE / "noise_index.csv").set_index("ecg_id").row
                mmn = np.load(NOISE_CACHE / f"noise_{t}_{snr}dB.npy", mmap_mode="r")
                pkn = pickle.load(open(NOISE_CACHE / f"noise_{t}_{snr}dB_rpeaks.pkl", "rb"))
                res = [(np.asarray(mmn[ni[e]]), pkn[ni[e]]) for e in te.ecg_id]
            else:
                with Pool(A.workers) as pool:
                    res = pool.map(noisy_one, [(e, db.loc[e, "filename_hr"], t, snr) for e in te.ecg_id], chunksize=16)
            rows = []
            for (i, rr), (x, r) in zip(te.iterrows(), res):
                x = x.astype(np.float64)
                if A.method == "mcf":
                    c, _ = score_mcf(model, x, r)
                    sc = float((c[:, :, 0] + c[:, :, 1] + c[:, :, 2]).mean(1).mean()) if len(c) else np.nan
                else:
                    v, _ = score_tsr(model, x.astype(np.float32), r); sc = v[0] if A.method == "stae" else v[1]
                rows.append(dict(ecg_id=rr.ecg_id, subset="test", label=rr.label, score=sc))
            d = pd.DataFrame(rows); d.to_csv(f, index=False); d = d[d.score.notna()]
            P(f"[noise {t} {snr} dB] test AUROC {roc_auc_score(d.label, d.score):.4f}  {time.time() - t0:.0f}s")


def run_bench(model):
    """Localisation benchmark: as released (PixelTestSet min-max) and with the 208 raw normals ECGAD-filtered first."""
    X = np.load(PKG / "benchmark/benchmark_data.npy", mmap_mode="r"); Y = np.load(PKG / "benchmark/benchmark_label.npy", mmap_mode="r")
    ids = pd.read_csv(PKG / "splits/localization_benchmark_ids.csv")
    idx = np.array([0, 1, 208, 209]) if A.smoke else np.arange(len(X))
    X, Y, ids = X[idx], Y[idx], ids.iloc[idx].reset_index(drop=True)
    for variant in ["released", "normals_filtered"]:
        maps = np.zeros((len(X), 4800, 12), np.float16)
        for i in range(len(X)):
            x = np.asarray(X[i], np.float64)
            if variant == "normals_filtered" and ids.preprocessing[i] == "raw": x = ecgad_filter(x)
            x = minmax(x); r, _ = rpeaks(x[:, 1])
            maps[i] = (score_mcf(model, x, r, True)[1] if A.method == "mcf" else score_tsr(model, x.astype(np.float32), r, True)[1])
        y = np.asarray(Y[:, 100:4900, :])
        pooled = roc_auc_score(y.reshape(-1), maps.astype(np.float32).reshape(-1))
        lab = y.reshape(len(y), -1).sum(1) > 0
        per = [roc_auc_score(y[i].reshape(-1), maps[i].astype(np.float32).reshape(-1)) for i in np.where(lab)[0]]
        np.save(OUT / f"bench_maps_{variant}.npy", maps)
        json.dump(dict(pooled_point_auc=pooled, per_record_auc_mean=float(np.mean(per)), per_record_auc=per),
                  open(OUT / f"bench_{variant}.json", "w"))
        P(f"[bench {variant}] pooled {pooled:.4f} per-record mean {np.mean(per):.4f}")


if __name__ == "__main__":
    if A.prep:
        build_cache(); P("DONE"); sys.exit(0)
    load_data()
    model = import_method().to(DEV)
    P(f"{A.method} {A.split} seed {A.seed} filt {A.filt} device {DEV} params {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M "
      f"train {len(tr_ids)} eval {len(ev)}")
    if (OUT / "final.pt").exists():
        model.load_state_dict(torch.load(OUT / "final.pt", map_location=DEV)["model_state_dict"]); P("loaded existing final.pt")
    else:
        train(model)
    if not (OUT / "scores_consistent.csv").exists(): run_eval(model)
    if A.noise: run_noise(model)
    if not A.no_bench and A.filt == "ecgad" and not (OUT / "bench_normals_filtered.json").exists():
        val_normal_quantiles(model); run_bench(model)
    P("DONE")
