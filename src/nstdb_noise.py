"""NSTDB noise injection, shared by local and Kaggle runs (copied verbatim into the Kaggle package).

Protocol
  * noise records: MIT-BIH NSTDB bw (baseline wander), em (electrode motion), ma (muscle artefact),
    360 Hz, 2 channels, resampled to 500 Hz (polyphase 25/18);
  * noise is added to the RAW 500 Hz PTB-XL record (before any method's preprocessing);
  * segment: 10 s starting at an offset drawn from rng(seed=[ecg_id, type index]); identical for every SNR,
    method and training seed, so only the scale changes across SNR levels;
  * lead l receives NSTDB channel l % 2 (same time offset, i.e. noise is correlated across leads);
  * SNR per lead: P_signal = variance of the clean lead after a 0.5-40 Hz band-pass (Butterworth-2, zero phase),
    P_noise = variance of the noise segment; noise scaled to SNR = 10 log10(P_signal / P_noise_scaled).
"""
from pathlib import Path
import numpy as np
from scipy.signal import butter, filtfilt, resample_poly

TYPES = ["bw", "em", "ma"]
SNRS = [12, 6, 0]
FS = 500
_NOISE = {}


def load(nstdb_dir):
    import wfdb
    if not _NOISE:
        for t in TYPES:
            x = wfdb.rdsamp(str(Path(nstdb_dir) / t))[0]
            _NOISE[t] = resample_poly(x, 25, 18, axis=0)            # 360 Hz -> 500 Hz
    return _NOISE


def _signal_power(raw):
    b, a = butter(2, 0.5 / (FS / 2), "high"); y = filtfilt(b, a, raw, axis=0)
    b, a = butter(2, 40 / (FS / 2), "low"); y = filtfilt(b, a, y, axis=0)
    return y.var(0)


def add_noise(raw, ecg_id, ntype, snr_db, nstdb_dir):
    """raw: (5000, 12) mV. Returns raw + scaled NSTDB noise."""
    N = load(nstdb_dir)[ntype]
    rng = np.random.default_rng([int(ecg_id), TYPES.index(ntype)])
    o = int(rng.integers(0, len(N) - len(raw)))
    seg = N[o:o + len(raw)][:, [l % 2 for l in range(raw.shape[1])]]
    seg = seg - seg.mean(0)
    k = np.sqrt(_signal_power(raw) / (seg.var(0) * 10 ** (snr_db / 10) + 1e-12))
    return raw + k * seg
