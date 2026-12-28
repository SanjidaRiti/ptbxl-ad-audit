"""Evaluation protocol for unsupervised ECG anomaly detection on PTB-XL (fixed splits + age-matched AUROC)."""
from .splits import load_split, SPLITS_DIR
from .metrics import (age_matched_auroc, stratified_bootstrap_ci, seed_ci, operating_point,
                      covariate_adjusted_auc, paired_bootstrap, holm)

__all__ = ["load_split", "SPLITS_DIR", "age_matched_auroc", "stratified_bootstrap_ci", "seed_ci",
           "operating_point", "covariate_adjusted_auc", "paired_bootstrap", "holm"]
