"""Detection AUROC of the released MCF checkpoint on the released test set (S0), for the score as coded (mean over beats)
and as described in the MCF paper (sum over beats). Run m1_reproduce_checkpoint.py --variant test_released first.
Output: results/tables/2_checkpoint_detection.csv"""
import pickle, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import *
from mcf_eval import AGGREGATIONS
from protocol import stratified_bootstrap_ci

comps = pickle.load(open(RAW / "mcf_ckpt_test_released.pkl", "rb"))["comps"]
y = np.load(EXTERNAL / "ECGAD_drive/data/label.npy").astype(int)
assert len(comps) == len(y), "incomplete run of m1_reproduce_checkpoint.py --variant test_released"
rows = []
for name, label in [("jiang_mean", "mean over beats (released code)"), ("paper_sum_beats", "sum over beats (MCF paper)")]:
    s = np.array([AGGREGATIONS[name](c) if len(c) else np.nan for c in comps]); ok = np.isfinite(s)
    auc, lo, hi = stratified_bootstrap_ci(y[ok], s[ok])
    rows.append(dict(score=label, n=int(ok.sum()), auroc=auc, ci_low=lo, ci_high=hi))
t = pd.DataFrame(rows); t.to_csv(TABLES / "2_checkpoint_detection.csv", index=False); print(t.round(3).to_string(index=False))
