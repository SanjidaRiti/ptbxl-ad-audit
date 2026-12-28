"""Evaluate an ECG anomaly detector on PTB-XL under the proposed protocol.

Input: one CSV per training seed with columns `ecg_id` and `score` (higher = more anomalous) for the validation and
test records of the chosen split (other columns are ignored). Validation scores are used only for the operating point.

    python evaluate.py --split S1 --scores my_seed0.csv my_seed1.csv my_seed2.csv
    python evaluate.py --split S1 --scores my_seed*.csv --compare baseline_seed*.csv

Reports AUROC, age-matched AUROC, joint age-and-sex-matched AUROC, covariate-adjusted AUC at exact age, AUPRC (mean over seeds with t-based 95% CI, or stratified bootstrap CI for a single
run), false-alarm rate and sensitivity at the 95th percentile of validation-normal scores, the age-only reference score,
and paired tests with a patient-level bootstrap (Holm-corrected) against the age-only score and, optionally, against another method.
"""
import argparse
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from protocol import (load_split, age_matched_auroc, stratified_bootstrap_ci, seed_ci, operating_point,
                      covariate_adjusted_auc, paired_bootstrap, holm)


def read_runs(paths, split):
    runs = []
    for p in paths:
        d = pd.read_csv(p)
        if not {"ecg_id", "score"} <= set(d.columns):
            raise SystemExit(f"{p}: needs columns ecg_id and score")
        d = d[["ecg_id", "score"]].drop_duplicates()                   # identical repeats are harmless
        if d.ecg_id.duplicated().any():
            raise SystemExit(f"{p}: {int(d.ecg_id.duplicated().sum())} records have several different scores; give one per record")
        d["score"] = pd.to_numeric(d.score, errors="coerce").replace([np.inf, -np.inf], np.nan)
        runs.append(split.merge(d[["ecg_id", "score"]], on="ecg_id", how="left"))
        te = runs[-1][runs[-1].subset == "test"]; missing = int(te.score.isna().sum())
        if te[te.score.notna()].label.nunique() < 2:
            raise SystemExit(f"{p}: no scores for normal and anomalous test records of this split; check ecg_id and --split")
        if missing:
            print(f"WARNING: {p}: {missing} of {len(te)} test records have no valid score and are excluded; "
                  "results are not comparable with methods scored on all records")
    return runs


def summary(runs, n_boot):
    rows = []
    for i, r in enumerate(runs):
        te = r[(r.subset == "test") & r.score.notna()]
        va = r[(r.subset == "val") & (r.label == 0) & r.score.notna()]
        am, pairs = age_matched_auroc(te.label.values, te.score.values, te.age.values, seed=i)
        age_sex = (te.age.astype(int).astype(str) + "|" + te.sex.astype(str)).values
        row = dict(auroc=roc_auc_score(te.label, te.score), age_matched_auroc=am,
                   age_sex_matched_auroc=age_matched_auroc(te.label.values, te.score.values, age_sex, seed=i)[0],
                   age_adjusted_auc=covariate_adjusted_auc(te.label.values, te.score.values, te.age.values),
                   auprc=average_precision_score(te.label, te.score), pairs=pairs, n_test=len(te))
        if len(va):
            _, row["false_alarm_rate"], row["sensitivity"] = operating_point(va.score, te.label, te.score)
        if len(runs) == 1:
            _, row["auroc_lo"], row["auroc_hi"] = stratified_bootstrap_ci(te.label, te.score, n_boot=n_boot)
        rows.append(row)
    per = pd.DataFrame(rows)
    out = {}
    for c in ["auroc", "age_matched_auroc", "age_sex_matched_auroc", "age_adjusted_auc", "auprc", "false_alarm_rate", "sensitivity"]:
        if c in per:
            out[c] = seed_ci(per[c].values)
    if len(runs) == 1:
        out["auroc"] = (per.auroc[0], per.auroc_lo[0], per.auroc_hi[0])
    return out, per


def fmt(t):
    m, lo, hi = t
    return f"{m:.3f}" + (f" [{lo:.3f}, {hi:.3f}]" if np.isfinite(lo) else "")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="S1", choices=["S0_test", "S1", "S2"])
    ap.add_argument("--scores", nargs="+", required=True, help="score CSV, one per training seed")
    ap.add_argument("--compare", nargs="*", default=[], help="score CSVs of a second method for a paired test")
    ap.add_argument("--n_boot", type=int, default=2000)
    a = ap.parse_args()

    split = load_split(a.split)
    A = read_runs(a.scores, split)
    res, per = summary(A, min(a.n_boot, 1000))
    te = split[split.subset == "test"]
    print(f"split {a.split}: {len(te)} test records ({int(te.label.sum())} anomalous), {len(A)} run(s)\n")
    for k, v in res.items():
        print(f"  {k:22s} {fmt(v)}")
    age_ref = roc_auc_score(te.label, te.age)
    print(f"  {'age-only reference':20s} AUROC {age_ref:.3f}, age-matched 0.500 (by construction)")

    # paired tests on the records scored by every run
    ids = set(te.ecg_id)
    for r in A:
        ids &= set(r[(r.subset == "test") & r.score.notna()].ecg_id)
    comps = [("age-only", [te.set_index("ecg_id").age])]
    if a.compare:
        B = read_runs(a.compare, split)
        for r in B:
            ids &= set(r[(r.subset == "test") & r.score.notna()].ecg_id)
        comps.append(("compare", [r.set_index("ecg_id").score for r in B]))
    ids = sorted(ids); t = te.set_index("ecg_id").loc[ids]
    runs_a = [r.set_index("ecg_id").score.loc[ids].values for r in A]
    lines = []
    for name, runs_b in comps:
        res_p = paired_bootstrap(t.label.values, t.age.values, runs_a, [s.loc[ids].values for s in runs_b],
                                 t.patient_id.values, n_boot=a.n_boot)
        for kind, (d, lo, hi, p) in res_p.items():
            lines.append((f"vs {name}", kind, d, lo, hi, p))
    adj = np.empty(len(lines))                                       # Holm within each metric, as in the paper
    for kind in {l[1] for l in lines}:
        k = [i for i, l in enumerate(lines) if l[1] == kind]; adj[k] = holm([lines[i][-1] for i in k])
    print(f"\npaired bootstrap ({a.n_boot} replicates, {t.patient_id.nunique()} patients, {len(ids)} records), difference of seed-averaged AUROC:")
    for (name, kind, d, lo, hi, p), ph in zip(lines, adj):
        print(f"  {name:12s} {kind:12s} {d:+.3f} [{lo:+.3f}, {hi:+.3f}]  p={p:.4f}  Holm p={ph:.4f}")


if __name__ == "__main__":
    main()
