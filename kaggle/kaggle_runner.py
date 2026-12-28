"""Kaggle notebook runner for the GPU part of the audit (MCF, TSRNet, STAE).
Paste into ONE notebook cell (Accelerator: GPU T4 x2, Internet: On) and use Save Version -> Save & Run All.
Inputs to attach: PTB-XL v1.0.3 (records500 + ptbxl_database.csv), the code package built by
scripts/build_kaggle_package.sh, and the output of kaggle/kaggle_prep.py (preprocessing cache).

Set SESSION below to 1..5; together the five blocks are exactly the runs reported in the paper.
Jobs are shared between the two GPUs; finished jobs are skipped, so a block can be re-run safely.
"""
import glob, os, subprocess, sys, time
from pathlib import Path

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "heartpy==1.2.7", "wfdb"], check=True)

PKG = Path(glob.glob("/kaggle/input/**/audit_gpu.py", recursive=True)[0]).parent
PTB = Path([p for p in glob.glob("/kaggle/input/**/ptbxl_database.csv", recursive=True)
            if os.path.isdir(os.path.join(os.path.dirname(p), "records500"))][0]).parent
CACHE = sorted(glob.glob("/kaggle/input/**/cache/ecgad/index.csv", recursive=True))
print("package:", PKG, "\nPTB-XL :", PTB, "\ncache  :", CACHE[0] if CACHE else "NOT FOUND (jobs will filter on the fly, ~40 min each)", flush=True)

# ---- jobs: SESSION = 1..5 ------------------------------------------------------------------------------
# 1: S1 seed 0 (+ NSTDB noise, + localisation)   2: S1 seeds 1-2 (+ checkpoint tracking; noise on seed 1), S0 seed 0
# 3: S0 seeds 1-2, S2 seeds 0-2                  4: S1 seeds 3-4 (+ tracking)   5: alternative filters, S1 seeds 0-2
SESSION = 1


def J(m, split, seed, noise=False, track=False, bench=True, filt="ecgad"):
    return dict(m=m, split=split, seed=seed, noise=noise, track=track, bench=bench, filt=filt)


TS = ("tsrnet", "stae")                      # long jobs first in each block, MCF (short) fills the gaps
PLAN = {
    1: [J(m, "S1", 0, noise=True) for m in TS] + [J("mcf", "S1", 0, noise=True)],
    2: [J(m, "S1", 1, noise=True, track=True) for m in TS] + [J(m, "S1", 2, track=True) for m in TS]
       + [J(m, "S0", 0, track=True, bench=False) for m in TS]
       + [J("mcf", "S1", 1, noise=True, track=True), J("mcf", "S1", 2, track=True), J("mcf", "S0", 0, track=True, bench=False)],
    3: [J(m, sp, sd, bench=False) for sp, sd in [("S0", 1), ("S0", 2), ("S2", 0), ("S2", 1)] for m in TS]
       + [J("mcf", sp, sd, bench=False) for sp, sd in [("S0", 1), ("S0", 2), ("S2", 0), ("S2", 1)]]
       + [J(m, "S2", 2, bench=False) for m in TS + ("mcf",)],
    4: [J(m, "S1", sd, track=True) for sd in (3, 4) for m in TS]
       + [J("mcf", "S1", sd, track=True) for sd in (3, 4)],
    5: [J(m, "S1", sd, bench=False, filt=f) for f in ("diag_0.5-40", "diag_0.05-150") for sd in (0, 1, 2) for m in TS + ("mcf",)],
}
JOBS = PLAN[SESSION]

import torch
n_gpu = max(1, torch.cuda.device_count())
OUT = "/kaggle/working/out"


def name_of(j):
    return f"{j['m']}__{j['split']}__{j['filt']}__{j['seed']}"


def cmd(j, gpu):
    return ([sys.executable, str(PKG / "audit_gpu.py"), "--method", j["m"], "--split", j["split"], "--seed", str(j["seed"]),
             "--filt", j["filt"], "--ptbxl", str(PTB), "--pkg", str(PKG), "--out", OUT, "--gpu", str(gpu), "--workers", "2"]
            + (["--noise"] if j["noise"] else []) + (["--track", "10"] if j["track"] else []) + ([] if j["bench"] else ["--no_bench"]))


queue, running, t0, last = list(JOBS), {g: None for g in range(n_gpu)}, time.time(), 0
while queue or any(v is not None for v in running.values()):
    for g in range(n_gpu):
        if running[g] is not None and running[g][0].poll() is not None:
            p, name = running[g]
            print(f"[gpu{g}] finished {name} rc={p.returncode} at {(time.time() - t0) / 60:.0f} min", flush=True); running[g] = None
        if running[g] is None and queue:
            job = queue.pop(0); name = name_of(job)
            print(f"[gpu{g}] start {name} at {(time.time() - t0) / 60:.0f} min", flush=True)
            running[g] = (subprocess.Popen(cmd(job, g), stdout=open(f"/kaggle/working/{name}.stdout", "a"), stderr=subprocess.STDOUT), name)
    if time.time() - last >= 600:                                   # progress every 10 min (visible in the version log)
        last = time.time()
        for v in running.values():
            if v is None: continue
            m, s, f, seed = v[1].split("__")
            lf = Path(OUT) / f"{m}__{s}__{f}__seed{seed}" / "log.txt"
            tail = lf.read_text().strip().splitlines()[-1:] if lf.exists() else ["(starting)"]
            print(f"  {(time.time() - t0) / 60:5.0f} min | {v[1]}: {(tail or [''])[0][:110]}", flush=True)
    time.sleep(20)

subprocess.run(["bash", "-c", "cd /kaggle/working && tail -n 3 out/*/log.txt; zip -qr audit_results.zip out *.stdout -x 'out/*/final.pt'"])
print("zip:", os.path.getsize("/kaggle/working/audit_results.zip") / 1e6, "MB")
