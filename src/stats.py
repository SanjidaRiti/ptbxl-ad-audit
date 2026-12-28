"""AUROC/AUPRC with bootstrap CIs."""
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score


def boot_ci(y, s, metric=roc_auc_score, n=2000, seed=0):
    y = np.asarray(y); s = np.asarray(s)
    rng = np.random.default_rng(seed)
    est = metric(y, s); vals = []
    idx_pos = np.where(y == 1)[0]; idx_neg = np.where(y == 0)[0]
    for _ in range(n):  # stratified bootstrap keeps class balance
        b = np.concatenate([rng.choice(idx_pos, len(idx_pos)), rng.choice(idx_neg, len(idx_neg))])
        vals.append(metric(y[b], s[b]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(est), float(lo), float(hi)


def auroc(y, s, **k):
    return boot_ci(y, s, roc_auc_score, **k)


def auprc(y, s, **k):
    return boot_ci(y, s, average_precision_score, **k)


def seed_ci(values):
    """Mean and t-based 95% CI across seeds."""
    from scipy import stats
    v = np.asarray(values, float)
    m = v.mean()
    if len(v) < 2:
        return float(m), float("nan"), float("nan")
    h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return float(m), float(m - h), float(m + h)
