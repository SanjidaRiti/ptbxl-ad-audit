"""Kaggle status cell: what has been done so far in /kaggle/working/out. Safe to run any time (read-only)."""
import glob, json, os, subprocess, time
from pathlib import Path

OUT = Path("/kaggle/working/out")
STEPS = [("final.pt", "trained"), ("scores_released.csv", "scored (released)"), ("scores_consistent.csv", "scored (consistent)"),
         ("scores_noise_ma_0dB.csv", "noise tests (S1 only)"), ("bench_normals_filtered.json", "localisation")]

print(time.strftime("%H:%M:%S"), "| GPUs:")
print(subprocess.run("nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader", shell=True,
                     capture_output=True, text=True).stdout or "  (no GPU)")
procs = subprocess.run("pgrep -af audit_gpu.py | grep -v pgrep", shell=True, capture_output=True, text=True).stdout
print("running jobs:\n" + ("".join("  " + l.split("--method ")[1][:40] + "\n" for l in procs.splitlines() if "--method" in l) or "  (none)\n"))

if not OUT.exists():
    print("No /kaggle/working/out folder: nothing has been saved in THIS session.")
else:
    for d in sorted(OUT.iterdir()):
        done = [lab for f, lab in STEPS if (d / f).exists()]
        log = (d / "log.txt").read_text().strip().splitlines() if (d / "log.txt").exists() else []
        epochs = [l for l in log if l.startswith("epoch")]
        print(f"== {d.name}")
        print(f"   epochs logged: {len(epochs)}" + (f"  (last: {epochs[-1]})" if epochs else ""))
        print(f"   finished steps: {', '.join(done) if done else 'none yet'}")
        res = [l for l in log if "AUROC" in l or "pooled" in l]
        for l in res[-6:]: print("   " + l)
        if log and log[-1] == "DONE": print("   -> JOB COMPLETE")
for f in sorted(glob.glob("/kaggle/working/*.stdout")):
    t = Path(f).read_text().strip().splitlines()
    err = [l for l in t if "Error" in l or "Traceback" in l]
    if err: print(f"!! {Path(f).name}: {err[-1][:200]}")
