"""Map released ECGAD arrays (no IDs) back to PTB-XL ecg_ids via filtered lead-II fingerprints."""
import numpy as np
from common import RAW


def match_filtered(arr, offset=1000, chunk=512):
    """arr: (N, 5000, 12) memmap. Returns ecg_id, correlation, and amplitude ratio per row (shift 0).
    Uses lead II samples 1000:1064, z-scored so that min-max normalised arrays also match."""
    fp = np.load(RAW / "fingerprints_500hz.npz")
    F = fp["filtII_1000_1064"].astype(np.float64)
    Fc = F - F.mean(1, keepdims=True)
    Fz = Fc / (np.linalg.norm(Fc, axis=1, keepdims=True) + 1e-12)
    ids, corr, scale = [], [], []
    for s in range(0, len(arr), chunk):
        Q = np.asarray(arr[s:s + chunk, offset:offset + 64, 1], np.float64)
        Qc = Q - Q.mean(1, keepdims=True)
        Qz = Qc / (np.linalg.norm(Qc, axis=1, keepdims=True) + 1e-12)
        C = Qz @ Fz.T
        j = C.argmax(1)
        ids += fp["ecg_id"][j].tolist(); corr += C[np.arange(len(j)), j].tolist()
        scale += (np.linalg.norm(Qc, axis=1) / (np.linalg.norm(Fc[j], axis=1) + 1e-12)).tolist()
    return np.array(ids), np.array(corr), np.array(scale)
