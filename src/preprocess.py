"""Signal loading and preprocessing variants."""
import warnings
import numpy as np, wfdb, heartpy as hp
from scipy.signal import butter, filtfilt, iirnotch
from common import PTBXL

warnings.filterwarnings("ignore")
FS = 500


def load_raw(filename_hr):
    return wfdb.rdsamp(str(PTBXL / filename_hr))[0].astype(np.float64)  # (5000, 12) mV


def ecgad_filter(x):
    """Exact ECGAD chain via heartpy (HP 1 Hz, 'notch' 35 Hz Q=0.005, LP 25 Hz; all filtfilt)."""
    out = np.empty_like(x)
    for l in range(x.shape[1]):
        y = hp.filter_signal(x[:, l], sample_rate=FS, filtertype="highpass", cutoff=1)
        y = hp.filter_signal(y, sample_rate=FS, cutoff=35, filtertype="notch")
        out[:, l] = hp.filter_signal(y, sample_rate=FS, filtertype="lowpass", cutoff=25)
    return out


def bandpass(x, lo=None, hi=None, notch=None, order=2):
    y = x
    if lo:
        b, a = butter(order, lo / (FS / 2), "high"); y = filtfilt(b, a, y, axis=0)
    if notch:
        b, a = iirnotch(notch, Q=30, fs=FS); y = filtfilt(b, a, y, axis=0)
    if hi:
        b, a = butter(order, hi / (FS / 2), "low"); y = filtfilt(b, a, y, axis=0)
    return y


FILTERS = {
    "ecgad": ecgad_filter,                                  # 1-25 Hz (notch is a no-op)
    "none": lambda x: x - np.median(x, 0),
    "diag_0.5-40": lambda x: bandpass(x, 0.5, 40),
    "diag_0.05-150": lambda x: bandpass(x, 0.05, 150),
    "bp_0.67-40_notch50": lambda x: bandpass(x, 0.67, 40, notch=50),
}


def minmax(x):
    """Per-lead min-max to [-1, 1] (ECGAD normalisation)."""
    mn, mx = x.min(0, keepdims=True), x.max(0, keepdims=True)
    return 2 * (x - mn) / (mx - mn + 1e-12) - 1


def zscore(x):
    return (x - x.mean(0, keepdims=True)) / (x.std(0, keepdims=True) + 1e-8)


NORMS = {"minmax": minmax, "zscore": zscore, "none": lambda x: x}


def fallback_rpeaks(lead):
    """Simple energy-envelope R-peak detector (scipy) used only when heartpy fails."""
    from scipy.signal import find_peaks
    y = bandpass(lead[:, None], 5, 20)[:, 0]
    env = np.convolve(np.diff(y, prepend=y[0]) ** 2, np.ones(60) / 60, mode="same")
    cand, _ = find_peaks(env, height=0.3 * np.percentile(env, 99), distance=int(0.3 * FS))
    w = int(0.08 * FS)  # snap to the largest |signal| within +-80 ms
    return np.array([max(0, c - w) + int(np.argmax(np.abs(lead[max(0, c - w):c + w]))) for c in cand], int)


def rpeaks(lead):
    """R-peak indices. Returns (peaks, ok). heartpy failure -> scipy fallback (ok=False flags it)."""
    try:
        wd, _ = hp.process(lead, float(FS))
        return np.asarray(wd["peaklist"]), True
    except Exception:
        return fallback_rpeaks(lead), False
