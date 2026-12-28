# An Audit of the PTB-XL ECG Anomaly Detection Benchmark

Official code for

> **Is It the Heart or the Age? An Audit of the PTB-XL ECG Anomaly Detection Benchmark with an Age-Matched Evaluation Protocol**

This repository provides

* **fixed record-level splits** of PTB-XL v1.0.3 for unsupervised ECG anomaly detection (`splits/`);
* the **evaluation protocol**, including the **age-matched AUROC**, as a small Python package (`protocol/`) and a
  command-line tool (`evaluate.py`) to evaluate any detector;
* the **anomaly scores** of every method and seed behind the paper (`scores/`);
* the code to **re-run the experiments**: the audit of the released benchmark, the reference baselines, and the
  training of MCF, TSRNet and STAE with their official code.

## Main results (split S1)

| Method | Seeds | AUROC [95% CI] | Age-matched AUROC [95% CI] | Published AUROC |
|---|---|---|---|---|
| MCF | 5 | 0.832 [0.812, 0.853] | 0.784 [0.762, 0.806] | 0.860 |
| TSRNet | 5 | 0.806 [0.775, 0.837] | 0.771 [0.740, 0.802] | 0.860 |
| STAE | 5 | 0.621 [0.535, 0.707] | 0.605 [0.533, 0.678] | 0.872 |
| STAE, tuned on validation data | 5 | 0.718 [0.635, 0.802] | 0.689 [0.609, 0.770] | 0.872 |
| Small autoencoder | 5 | 0.776 [0.770, 0.781] | 0.723 [0.719, 0.726] | – |
| PCA | 1 | 0.727 [0.706, 0.748] | 0.700 | – |
| **Age only (no ECG)** | 1 | **0.768** [0.748, 0.788] | **0.500** | – |

Patient age alone matches a small autoencoder under the standard AUROC and drops to chance under the age-matched AUROC.
Any row can be recomputed without PTB-XL or a GPU, for example:

```bash
pip install -r requirements.txt
python evaluate.py --split S1 --scores scores/mcf__S1__default__seed*.csv --compare scores/tsrnet__S1__default__seed*.csv
```

## Repository structure

```
splits/      record lists of S0, S1, S2, localization benchmark IDs, record metadata
protocol/    metrics and statistics (age-matched AUROC, patient-level bootstrap, ...)
evaluate.py  evaluate any detector from its score files
scores/      per-record scores behind the paper
scripts/     audit and baseline experiments (CPU)
kaggle/      training of MCF, TSRNet and STAE (GPU)
setup/       download of PTB-XL, NSTDB and the audited code
src/         shared code used by scripts/
tests/       quick checks: python tests/test_protocol.py
```

---

## Evaluate your method

```bash
pip install -r requirements.txt
```

Write one CSV per training seed with columns `ecg_id` (PTB-XL record ID) and `score` (higher = more anomalous) for
the validation and test records of a split, then run

```bash
python evaluate.py --split S1 --scores my_seed0.csv my_seed1.csv my_seed2.csv
python evaluate.py --split S1 --scores my_seed*.csv --compare other_method_seed*.csv   # paired test
```

The tool reports AUROC, age-matched AUROC, joint age-and-sex-matched AUROC, covariate-adjusted AUC and AUPRC (mean over seeds with a t-based 95% CI, or a stratified bootstrap
CI for a single run), the false-alarm rate and sensitivity at the 95th percentile of validation-normal scores, the
age-only reference score, and paired tests (patient-level bootstrap, Holm correction) against the age-only score and, optionally,
another method.

The metrics can also be used directly:

```python
from protocol import load_split, age_matched_auroc

split = load_split("S1")                    # ecg_id, subset, label, age, sex, device_group, patient_id
test = split[split.subset == "test"]
auc_age, n_pairs = age_matched_auroc(test.label, my_scores, test.age)
```

## Protocol

* **Labels**: a record is *normal* if its set of PTB-XL diagnostic superclasses is exactly {NORM} and *anomalous* if
  it contains any other superclass; records without a diagnostic superclass are excluded.
* **Splits** (`splits/*.csv`, columns `ecg_id, subset, label`):

  | Split | Train (normals only) | Validation (normal / anomalous) | Test (normal / anomalous) |
  |---|---|---|---|
  | **S1** (recommended) | folds 1–8: 7,243 | fold 9: 914 / 1,232 | fold 10: 912 / 1,246 |
  | **S2** (S1 without normals that carry a non-sinus rhythm or ectopy statement) | 6,245 | 794 / 1,232 | 779 / 1,246 |
  | **S0** (split of the arrays released with MCF) | 8,157 unique | – | 912 / 1,248 (`S0_test.csv`) |

  `splits/record_metadata.csv` holds the patient ID, age (ages above 89 pooled as 90), sex, device and rhythm/ectopy codes per record;
  `splits/localization_benchmark_ids.csv` maps the 400 ECGs of the MCF localization benchmark to PTB-XL IDs.
* **Model selection**: no selection on test data. Report the final-epoch model, choose thresholds on validation data.
* **Age-matched AUROC**: within each year of age, min(#normal, #anomalous) records of each class are drawn without
  replacement; the AUROC is averaged over 200 draws. Any score that depends on age alone obtains exactly 0.5. Report it
  next to the standard AUROC.
* **Uncertainty**: several training seeds with 95% CIs; paired bootstrap between methods that resamples patients, not records
  (2,000 replicates; 20,000 for the key comparisons of the paper, `--n_boot 20000`).

---

## Re-running the experiments

### Inputs (not redistributed)

```bash
./setup/fetch_external.sh
```

downloads PTB-XL v1.0.3 into `data/ptb-xl-1.0.3/`, the MIT-BIH Noise Stress Test Database records `bw`, `em`, `ma`
into `external/nstdb/`, and the code of the audited methods into `external/`, pinned to the commits used:

| Method | Repository | Commit |
|---|---|---|
| MCF (Jiang et al., MICCAI 2023) | https://github.com/MediaBrain-SJTU/ECGAD | `2048598a4d9a0643174fae92f386d5af5a6db668` |
| TSRNet (Bui et al., ISBI 2024) | https://github.com/UARK-AICV/TSRNet | `944e90994a8afe68024b697869c8fc17361a5f16` |
| STAE (Daci et al., Sensors 2026) | https://github.com/ECGAI-Research/STAE | `5b0a414149f490b5ee5898feaf1b860818e4d707` |

The arrays, checkpoint and localization benchmark released with MCF are downloaded by hand from the links in the
ECGAD README and placed in `external/ECGAD_drive/{data,ckpt,benchmark}/`. Other locations can be set with the
environment variables `PTBXL_DIR` and `EXTERNAL_DIR`.

### Scripts

Run from the repository root; outputs are written to `results/`. All steps run on a CPU except the GPU training.

| Purpose | Script |
|---|---|
| Recover the record IDs of the released MCF arrays (split S0) | `scripts/f0_fingerprints.py`, `s0_train_ids.py`, `s0_test_ids.py` |
| Build splits S1, S2 and the record metadata | `scripts/s1_build_splits.py` |
| Dependence of the released labelling rule on the Python hash seed | `scripts/a1_hashseed_sweep.py` |
| Age, device and rhythm confounds | `scripts/b1_confounds.py` |
| Frequency response of the released filter chain | `scripts/e1_filter_response.py` |
| Labels and record IDs of the localization benchmark | `scripts/g1_benchmark_labels.py`, `g2_benchmark_ids.py`, `g3_benchmark_ids_full.py` |
| Evaluate the released MCF checkpoint | `scripts/m0_check_equivalence.py`, `m1_reproduce_checkpoint.py`, `m2_checkpoint_localization.py`, `m3_checkpoint_detection.py` |
| Reference baselines: PCA, small autoencoder, age-only, device-only | `scripts/c1_build_cache.py`, `l1_local_baselines.py` |
| Noise, filter and normalization sensitivity of the baselines | `scripts/l2_sensitivity.py` |
| Training and scoring of MCF, TSRNet and STAE (GPU, Kaggle) | `kaggle/` (see `kaggle/README.md`) |
| Validation-based tuning of STAE (GPU, Kaggle) | `kaggle/kaggle_runner_stae_tuning.py` |
| Records kept and diagnostic mix after age matching | `scripts/p1_matching_composition.py` |
| Import the Kaggle outputs as score files | `scripts/k1_import_kaggle.py` |

Score files are written to `results/scores/<method>__<split>__<condition>__seed<k>.csv` and can be passed directly
to `evaluate.py`.

Several scripts use the output of earlier ones, so run them in this order:

```bash
python scripts/c1_build_cache.py             # filtered signals of all records, 5 GB
python scripts/f0_fingerprints.py
python scripts/s0_train_ids.py
python scripts/s0_test_ids.py
python scripts/g1_benchmark_labels.py
python scripts/g2_benchmark_ids.py
python scripts/g3_benchmark_ids_full.py
python scripts/s1_build_splits.py
python scripts/a1_hashseed_sweep.py
python scripts/b1_confounds.py
python scripts/e1_filter_response.py
python scripts/p1_matching_composition.py

python scripts/m0_check_equivalence.py       # released MCF checkpoint
for v in val_normals bench_released bench_normals_filtered test_released; do
  python scripts/m1_reproduce_checkpoint.py --variant $v
done
python scripts/m2_checkpoint_localization.py
python scripts/m3_checkpoint_detection.py    # AUROC 0.860 as coded, 0.824 as described in the MCF paper

python scripts/l1_local_baselines.py --bench # reference baselines, several hours on a CPU
python scripts/l2_sensitivity.py             # several hours on a CPU
```

`splits/` already contains the output of the split and ID scripts; re-running them writes the same files.

**What to expect.** The metrics, splits and audit measurements are deterministic. Retrained networks can differ slightly
from the released scores between machines, library versions and GPUs, so compare them with the confidence intervals over
seeds. The released `scores/` give the numbers of the detection table exactly.

### Notes

* Record 2507 appears twice in the test arrays released with MCF; S0 keeps this repeat so that it matches them.
* Deep models are trained with the authors' code and hyper-parameters for a fixed number of epochs, and the final
  model is kept (the released codebases select the checkpoint with the best test AUROC).
* Only STAE was also tuned (learning rate and number of epochs, on the S1 validation set). The best setting, learning rate
  5e-5 and 20 epochs, was retrained with five new seeds. The other methods were not tuned, so the tuned row is not a
  like-for-like comparison with them.
* Where HeartPy fails to detect R-peaks, a simple fallback detector is used instead of discarding the record, so all
  methods are evaluated on the same test records.
* Intended for research on evaluation methods; not a medical device and not for clinical decisions.
* Tested with Python 3.9 (`requirements.txt`); GPU runs on Kaggle (2 × NVIDIA T4).

## Licences

* Code in this repository: MIT (`LICENSE`).
* PTB-XL is distributed by PhysioNet under CC BY 4.0; the split files and record metadata are derived from it.
  The MIT-BIH Noise Stress Test Database is distributed by PhysioNet.
* MCF/ECGAD is MIT-licensed. TSRNet and STAE carry no licence file, so their code is not included here and is
  fetched from the original repositories.

## Citation

The paper describing this work is under revision; citation details will be added here after publication. Until then,
please cite this repository:

> Sanjida Akter and Shamim Al Mamun, "PTB-XL ECG anomaly detection audit: splits and age-matched evaluation protocol",
> GitHub, 2026. https://github.com/SanjidaRiti/ptbxl-ad-audit

Please also cite PTB-XL, PhysioNet and the methods you evaluate. Questions and problems: please open an issue.
