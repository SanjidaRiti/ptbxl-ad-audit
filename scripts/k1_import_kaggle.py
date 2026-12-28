"""Import Kaggle job outputs (results/kaggle/<session>/out/<method>__<split>__<filt>__seed<k>/) into results/scores/
naming: <method>__<split>__<variant>__seed<k>.csv with variant =
  default            authors' protocol (test global ECG not normalised)    [filt ecgad]
  norm_consistent    test normalised like training                         [filt ecgad]
  filt_<f>           alternative filter, authors' protocol
  noise_<t>_<snr>dB  NSTDB-noised test (val = clean validation scores)"""
import glob, re, sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import RESULTS

n = 0
for d in sorted(glob.glob(str(RESULTS / "kaggle/*/out/*__*__*__seed*"))):
    m, split, filt, seed = re.match(r"(\w+)__(S\d)__(.+)__seed(\d+)", Path(d).name).groups()
    if not (Path(d) / "scores_released.csv").exists():
        print("incomplete:", d); continue
    base = "default" if filt == "ecgad" else f"filt_{filt}"
    rel = pd.read_csv(Path(d) / "scores_released.csv")
    rel.to_csv(RESULTS / f"scores/{m}__{split}__{base}__seed{seed}.csv", index=False); n += 1
    if filt == "ecgad" and (Path(d) / "scores_consistent.csv").exists():
        pd.read_csv(Path(d) / "scores_consistent.csv").to_csv(RESULTS / f"scores/{m}__{split}__norm_consistent__seed{seed}.csv", index=False); n += 1
    val = rel[rel.subset == "val"]
    for f in glob.glob(str(Path(d) / "scores_noise_*.csv")):
        t, snr = re.search(r"noise_(\w+)_(\d+)dB", f).groups()
        pd.concat([val, pd.read_csv(f)]).to_csv(RESULTS / f"scores/{m}__{split}__noise_{t}_{snr}dB__seed{seed}.csv", index=False); n += 1
print("imported", n, "score files")
