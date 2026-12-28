"""Fixed record-level splits of PTB-XL v1.0.3 (identified by ecg_id)."""
from pathlib import Path
import pandas as pd

SPLITS_DIR = Path(__file__).resolve().parents[1] / "splits"
AGE_CAP = 90          # PTB-XL stores ages above 89 as 300; they are pooled as 90


def load_split(name="S1"):
    """Return the split as a DataFrame with columns ecg_id, subset ('train'/'val'/'test'), label (0 normal, 1 anomalous),
    age (years, ages above 89 pooled as 90), sex (PTB-XL coding), device_group and patient_id.

    S1: normal = diagnostic superclass set exactly {NORM}; anomalous = any other superclass; folds 1-8 train (normals
        only), fold 9 validation, fold 10 test.
    S2: as S1, without normals that carry a non-sinus rhythm or ectopy statement.
    S0: the split of the arrays released with MCF (Jiang et al., MICCAI 2023); its test part is S0_test.csv.
    """
    f = SPLITS_DIR / ("S0_test.csv" if name == "S0_test" else f"{name}.csv")
    s = pd.read_csv(f)[["ecg_id", "subset", "label"]]
    meta = pd.read_csv(SPLITS_DIR / "record_metadata.csv", index_col="ecg_id")
    s["age"] = meta.loc[s.ecg_id, "age"].clip(upper=AGE_CAP).values
    for c in ["sex", "device_group", "patient_id"]:
        s[c] = meta.loc[s.ecg_id, c].values
    return s
