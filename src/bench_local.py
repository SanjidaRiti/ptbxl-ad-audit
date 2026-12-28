"""Benchmark inputs and maps for local (100 Hz) baselines."""
import numpy as np, pandas as pd
from scipy.ndimage import gaussian_filter1d
from common import EXTERNAL, SPLITS
from preprocess import ecgad_filter, minmax


def bench_inputs(variant="released", fs_out=100):
    """(400, 12, 960): PixelTestSet min-max of benchmark_data (optionally ECGAD-filter the 208 raw normals),
    crop 100:4900, average-pool to 100 Hz, per-lead min-max (same pipeline as training)."""
    X = np.load(EXTERNAL / "ECGAD_drive/benchmark/benchmark_data.npy", mmap_mode="r")
    ids = pd.read_csv(SPLITS / "localization_benchmark_ids.csv")
    k = 500 // fs_out; out = []
    for i in range(len(X)):
        x = np.asarray(X[i], np.float64)
        if variant == "normals_filtered" and ids.preprocessing[i] == "raw":
            x = ecgad_filter(x)
        x = minmax(x)[100:4900].reshape(4800 // k, k, 12).mean(1)
        out.append(minmax(x).T)
    return np.stack(out).astype(np.float32)


def to_map(err, sigma=15):
    """err (N, 12, 960) -> (N, 4800, 12) on the 500 Hz grid, Gaussian-smoothed like ECGAD."""
    m = np.repeat(err, 5, axis=2).transpose(0, 2, 1)
    return gaussian_filter1d(m, sigma, axis=1).astype(np.float32)


def amplitude_map(variant="released"):
    """Naive reference: |x| after min-max (no model)."""
    X = np.load(EXTERNAL / "ECGAD_drive/benchmark/benchmark_data.npy", mmap_mode="r")
    ids = pd.read_csv(SPLITS / "localization_benchmark_ids.csv"); out = []
    for i in range(len(X)):
        x = np.asarray(X[i], np.float64)
        if variant == "normals_filtered" and ids.preprocessing[i] == "raw":
            x = ecgad_filter(x)
        out.append(gaussian_filter1d(np.abs(minmax(x))[100:4900], 15, axis=0))
    return np.stack(out).astype(np.float32)
