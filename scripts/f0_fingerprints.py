"""Fingerprint every PTB-XL 500 Hz record: raw samples and ECGAD-filtered lead II samples,
used to map released .npy arrays (no IDs) back to ecg_ids."""
import sys
from pathlib import Path
import numpy as np, wfdb, heartpy as hp
from joblib import Parallel, delayed
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import PTBXL, load_meta, RAW


def one(eid, fn):
    x = wfdb.rdsamp(str(PTBXL / fn))[0]
    ii = x[:, 1]
    f = hp.filter_signal(hp.filter_signal(hp.filter_signal(ii, sample_rate=500, filtertype="highpass", cutoff=1),
                         sample_rate=500, cutoff=35, filtertype="notch"), sample_rate=500, filtertype="lowpass", cutoff=25)
    return eid, x[1000:1032, :].astype(np.float32), f[1000:1064].astype(np.float32)


df, _ = load_meta()
res = Parallel(n_jobs=8, batch_size=64)(delayed(one)(e, fn) for e, fn in zip(df.index, df.filename_hr))
ids = np.array([r[0] for r in res]); raw = np.stack([r[1] for r in res]); filt = np.stack([r[2] for r in res])
np.savez_compressed(RAW / "fingerprints_500hz.npz", ecg_id=ids, raw_1000_1032=raw, filtII_1000_1064=filt)
print(ids.shape, raw.shape, filt.shape)
