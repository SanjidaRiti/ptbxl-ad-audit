# Anomaly scores behind the paper

* `<method>__<split>__default__seed<k>.csv`: `ecg_id, score` for the evaluated records (validation and test; S0 has no
  validation part). Methods: `mcf`, `tsrnet`, `stae`, `small_ae`, `pca`, `age_only`, `device_only`. Higher = more anomalous.
* `stae__S1__tuned__seed<k>.csv`: STAE retrained with the setting selected on the S1 validation set (learning rate 5e-5,
  20 epochs; new seeds 10 to 14), same columns.
* `stae_tuning_validation.csv`: validation AUROC of all 48 settings of that search (six learning rates, eight training
  lengths, two seeds). The test set was not scored during the search.
* `S1_test_sensitivity.csv.gz`: S1 test scores under other conditions, one column per run named
  `<method>__<condition>__seed<k>`. Conditions: `noise_{bw,em,ma}_{12,6,0}dB` (baseline wander, electrode motion, muscle
  artefact), `filt_diag_0.5-40`, `filt_diag_0.05-150`, `norm_consistent` (deep models: test signals normalized like the
  training signals) and `norm_zscore` (PCA and autoencoder: per-lead z-scores).

Noise runs of the deep models use seeds 0 and 1; compare them with the clean scores of the same seeds. Empty scores mean
that a method could not score the record.
