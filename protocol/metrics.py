"""Metrics of the proposed evaluation protocol.

All functions take plain arrays: y (1 = anomalous, 0 = normal), s (anomaly score, higher = more anomalous) and, where
needed, age (years, ages above 89 pooled as 90).
"""
import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score


def _age_groups(age, y, idx):
    """Per age value: (normal indices, anomalous indices, k = min of both); ages in increasing order."""
    a, l = age[idx], y[idx]
    out = []
    for v in np.unique(a):
        n, p = idx[(a == v) & (l == 0)], idx[(a == v) & (l == 1)]
        k = min(len(n), len(p))
        if k:
            out.append((n, p, k))
    return out


def _matched_draw(groups, rng):
    return np.concatenate([np.concatenate([rng.choice(n, k, replace=False), rng.choice(p, k, replace=False)])
                           for n, p, k in groups])


def age_matched_auroc(y, s, age, n_draws=200, seed=0):
    """Age-matched AUROC (Eq. 1 of the paper).

    Within each age, k = min(#normal, #anomalous) records of each class are drawn without replacement; the AUROC is
    computed on the union of all ages and averaged over n_draws draws. Both classes then have the same age distribution,
    so any score that depends on age alone obtains exactly 0.5. Any other discrete strata can be passed instead of age
    (e.g. strings that combine age and sex) for joint matching.
    Returns (age-matched AUROC, number of normal/anomalous pairs per draw).
    """
    y, s, age = np.asarray(y), np.asarray(s, float), np.asarray(age)
    groups = _age_groups(age, y, np.arange(len(y)))
    rng = np.random.default_rng(seed)
    aucs = [roc_auc_score(y[i], s[i]) for i in (_matched_draw(groups, rng) for _ in range(n_draws))]
    return float(np.mean(aucs)), int(sum(k for *_, k in groups))


def stratified_bootstrap_ci(y, s, metric=roc_auc_score, n_boot=1000, seed=0):
    """Point estimate and 95% percentile interval of a metric under a class-stratified bootstrap of records."""
    y, s = np.asarray(y), np.asarray(s, float)
    rng = np.random.default_rng(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    vals = []
    for _ in range(n_boot):
        b = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        vals.append(metric(y[b], s[b]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(metric(y, s)), float(lo), float(hi)


def seed_ci(values):
    """Mean over training seeds with a t-based 95% confidence interval (nan interval for a single value)."""
    v = np.asarray(values, float)
    if len(v) < 2:
        return float(v.mean()), float("nan"), float("nan")
    h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return float(v.mean()), float(v.mean() - h), float(v.mean() + h)


def operating_point(val_normal_scores, y_test, s_test, percentile=95):
    """Label-free threshold = given percentile of validation-normal scores; returns (threshold, false-alarm rate on
    test normals, sensitivity on test anomalies)."""
    thr = float(np.nanpercentile(val_normal_scores, percentile))
    y, s = np.asarray(y_test), np.asarray(s_test, float)
    return thr, float((s[y == 0] > thr).mean()), float((s[y == 1] > thr).mean())


def covariate_adjusted_auc(y, s, strata):
    """Empirical covariate-adjusted AUC at exact covariate value (cf. Janes and Pepe, Biometrika 2009): the mean over
    anomalous records of the probability that a normal record of the same stratum scores lower (ties count 1/2)."""
    y, s, strata = np.asarray(y), np.asarray(s, float), np.asarray(strata)
    auc, w = [], []
    for v in np.unique(strata):
        k = strata == v
        if 0 < y[k].sum() < k.sum():
            auc.append(roc_auc_score(y[k], s[k])); w.append(y[k].sum())
    return float(np.average(auc, weights=w))


def _aucs(y, S):
    """AUROC of every row of S (runs x records)."""
    r = stats.rankdata(S, axis=1); p = int((y == 1).sum()); n = len(y) - p
    return (r[:, y == 1].sum(1) - p * (p + 1) / 2) / (p * n)


def _fast_matched(idx, code, y, rng):
    """One matched draw from the (possibly repeated) records idx: min(#normal, #anomalous) of each class per stratum."""
    idx = rng.permutation(idx); key = code[idx] * 2 + y[idx]
    o = np.argsort(key, kind="stable"); ks = key[o]
    first = np.r_[0, np.flatnonzero(np.diff(ks)) + 1]
    pos = np.arange(len(ks)) - np.repeat(first, np.diff(np.r_[first, len(ks)]))
    k = np.bincount(key, minlength=2 * (code.max() + 1)).reshape(-1, 2).min(1)
    return idx[o][pos < k[code[idx][o]]]


def paired_bootstrap(y, strata, runs_a, runs_b, patients, n_boot=2000, seed=0):
    """Paired comparison of two methods evaluated on the same test records, with a patient-level cluster bootstrap.

    runs_a, runs_b: lists of score arrays (one per training seed), all aligned with y. The statistic is the difference
    of seed-averaged AUROCs. Patients are resampled with replacement and contribute all their records (the same
    patients for every seed of both methods); one matched draw on strata (e.g. age) is taken from each sample.
    Returns {'standard', 'matched', 'reduction': (diff, lo, hi, p)} with two-sided bootstrap p-values, where
    'reduction' = standard difference - matched difference.
    """
    y = np.asarray(y).astype(int); code = np.unique(np.asarray(strata), return_inverse=True)[1]
    S = np.array([np.asarray(r, float) for r in list(runs_a) + list(runs_b)]); na = len(runs_a)
    diff = lambda i: (lambda a: a[:na].mean() - a[na:].mean())(_aucs(y[i], S[:, i]))
    inv = np.unique(np.asarray(patients), return_inverse=True)[1]
    members = np.split(np.argsort(inv, kind="stable"), np.cumsum(np.bincount(inv))[:-1])
    rng = np.random.default_rng(seed); d = np.empty((n_boot, 2))
    for b in range(n_boot):
        idx = np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))])
        d[b] = diff(idx), diff(_fast_matched(idx, code, y, rng))
    out = {}
    for kind, v in [("standard", d[:, 0]), ("matched", d[:, 1]), ("reduction", d[:, 0] - d[:, 1])]:
        obs = diff(np.arange(len(y))) if kind == "standard" else v.mean()
        p = max(min(1.0, 2 * min((v <= 0).mean(), (v >= 0).mean())), 1 / n_boot)
        out[kind] = (float(obs), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)), float(p))
    return out


def holm(pvalues):
    """Holm-Bonferroni adjusted p-values (same order as the input)."""
    p = np.asarray(pvalues, float); order = np.argsort(p); adj = np.empty_like(p); run = 0.0
    for i, j in enumerate(order):
        run = max(run, min(1.0, (len(p) - i) * p[j])); adj[j] = run
    return adj
