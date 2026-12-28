"""Kaggle CPU-only notebook (Accelerator: None, Internet: On). Builds the preprocessing cache ONCE:
filtered signals + R-peaks for every split record, and the 9 NSTDB-noised S1 test sets.
Output: /kaggle/working/prep/cache/<filter>/ (~13 GB). Uses no GPU quota."""
import glob, os, subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "heartpy==1.2.7", "wfdb"], check=True)
PKG = os.path.dirname(glob.glob("/kaggle/input/**/audit_gpu.py", recursive=True)[0])
PTB = [os.path.dirname(p) for p in glob.glob("/kaggle/input/**/ptbxl_database.csv", recursive=True)
       if os.path.isdir(os.path.join(os.path.dirname(p), "records500"))][0]
print("package:", PKG, "\nPTB-XL :", PTB, flush=True)
for f in ["ecgad", "diag_0.5-40", "diag_0.05-150"]:
    subprocess.run([sys.executable, f"{PKG}/audit_gpu.py", "--prep", "--filt", f, "--ptbxl", PTB, "--pkg", PKG,
                    "--out", "/kaggle/working", "--workers", str(os.cpu_count())], check=True)
subprocess.run("du -sh /kaggle/working/prep/cache/*", shell=True)
