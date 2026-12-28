"""Step 5 localisation metrics on the 400-ECG benchmark (scored window 100:4900)."""
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from common import EXTERNAL, RAW

FOCAL_MAX_FRAC = 0.20   # focal subset: labelled ECGs with < 20 % of scored points positive


def labels():
    Y = np.load(EXTERNAL / "ECGAD_drive/benchmark/benchmark_label.npy", mmap_mode="r")
    return np.asarray(Y[:, 100:4900, :], np.uint8)


def dice(pred, y):
    s = pred.sum() + y.sum()
    return 2 * (pred & y).sum() / s if s else 1.0


def best_dice(m, y, n_thr=50):
    qs = np.quantile(m, np.linspace(0.5, 0.999, n_thr))
    return max(dice(m > q, y) for q in qs)


def evaluate_maps(maps, thr=None, n_boot=1000, seed=0):
    """maps: (400, 4800, 12). thr: label-free threshold (from validation normals). Returns dict + per-record table."""
    Y = labels(); maps = np.asarray(maps, np.float32)
    pos = Y.reshape(len(Y), -1).sum(1); lab = pos > 0; frac = pos / Y[0].size
    out = dict(pooled_auc_all400=roc_auc_score(Y.reshape(-1), maps.reshape(-1)))
    li = np.where(lab)[0]
    out["pooled_auc_labelled190"] = roc_auc_score(Y[li].reshape(-1), maps[li].reshape(-1))
    rows = []
    for i in li:
        y, m = Y[i].reshape(-1).astype(bool), maps[i].reshape(-1)
        r = dict(idx=int(i), frac_pos=float(frac[i]), focal=bool(frac[i] < FOCAL_MAX_FRAC),
                 auc=roc_auc_score(y, m) if not y.all() else np.nan, best_dice=best_dice(m, y))
        if thr is not None:
            r["dice_valthr"] = dice(m > thr, y)
        rows.append(r)
    per = pd.DataFrame(rows)
    rng = np.random.default_rng(seed)
    for col in [c for c in ["auc", "dice_valthr", "best_dice"] if c in per]:
        for sub, d in [("all", per), ("focal", per[per.focal])]:
            v = d[col].dropna().values; bs = [rng.choice(v, len(v)).mean() for _ in range(n_boot)]
            out[f"per_record_{col}_{sub}"] = float(v.mean())
            out[f"per_record_{col}_{sub}_lo"], out[f"per_record_{col}_{sub}_hi"] = map(float, np.percentile(bs, [2.5, 97.5]))
    out["n_labelled"] = int(lab.sum()); out["n_focal"] = int(per.focal.sum())
    out["n_all_points_positive_excluded_from_auc"] = int(per.auc.isna().sum())
    # how much of the pooled AUC comes from comparing points across records: record-level mean-score AUC
    rec_score = maps.reshape(len(maps), -1).mean(1)
    out["record_level_auc_meanmap_labelled_vs_unlabelled"] = roc_auc_score(lab.astype(int), rec_score)
    return out, per
