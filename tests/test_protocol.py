"""Quick checks without PTB-XL signals. Run: python tests/test_protocol.py"""
import glob, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from protocol import load_split, age_matched_auroc, covariate_adjusted_auc, paired_bootstrap


def test_splits():
    for name, n in [("S1", 2158), ("S2", 2025)]:
        s = load_split(name); assert (s.subset == "test").sum() == n and s.notna().all().all()
        assert (s[s.subset == "train"].label == 0).all() and s.groupby("patient_id").subset.nunique().max() == 1


def test_age_only_is_chance():
    t = load_split("S1"); t = t[t.subset == "test"]
    assert abs(age_matched_auroc(t.label, t.age, t.age)[0] - 0.5) < 1e-9
    assert abs(covariate_adjusted_auc(t.label, t.age, t.age) - 0.5) < 1e-9


def test_published_scores():
    t = load_split("S1"); t = t[t.subset == "test"].set_index("ecg_id")
    runs = [pd.read_csv(f, index_col="ecg_id").score.loc[t.index].values for f in sorted(glob.glob(str(ROOT / "scores/mcf__S1__default__seed*.csv")))]
    ok = np.isfinite(runs).all(0); t = t[ok]; runs = [r[ok] for r in runs]
    assert len(runs) == 5
    assert round(np.mean([age_matched_auroc(t.label, r, t.age, seed=i)[0] for i, r in enumerate(runs)]), 3) == 0.784
    d = paired_bootstrap(t.label, t.age, runs, [t.age.values], t.patient_id, n_boot=100)
    assert round(d["standard"][0], 3) == 0.064 and d["matched"][1] > 0



def test_bad_score_files_are_rejected():
    import tempfile
    from evaluate import read_runs
    good = pd.read_csv(ROOT / "scores/mcf__S1__default__seed0.csv")
    for bad in [pd.concat([good, good.head(5).assign(score=9.0)]), good.assign(ecg_id=good.ecg_id + 10**6), good.rename(columns={"score": "s"})]:
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "bad.csv"; bad.to_csv(f, index=False)
            try: read_runs([f], load_split("S1"))
            except SystemExit: continue
        raise AssertionError("bad file accepted")


def test_released_split_keeps_its_repeated_record():
    from evaluate import read_runs
    r = read_runs([ROOT / "scores/mcf__S0__default__seed0.csv"], load_split("S0_test"))[0]
    assert len(r) == 2160 and r.score.notna().all() and (r.ecg_id == 2507).sum() == 2


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"): f(); print("ok", k)
