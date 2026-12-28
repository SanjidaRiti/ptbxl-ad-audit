"""1e: Frequency response of the ECGAD preprocessing chain (heartpy: Butterworth order 2 HP 1 Hz,
iirnotch 35 Hz with Q=0.005, Butterworth order 2 LP 25 Hz; each applied with filtfilt => |H|^2)."""
import json, sys
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.signal import butter, iirnotch, freqz, filtfilt
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import TABLES, FIGS, PTBXL
import wfdb, heartpy as hp

fs = 500
filters = {"HP 1 Hz (Butter-2)": butter(2, 1 / (fs / 2), "high"),
           "Notch 35 Hz, Q=0.005": iirnotch(35, Q=0.005, fs=fs),
           "LP 25 Hz (Butter-2)": butter(2, 25 / (fs / 2), "low"),
           "Notch 35 Hz, Q=30 (conventional)": iirnotch(35, Q=30, fs=fs)}
w = np.linspace(0.01, fs / 2, 20000)
H = {k: np.abs(freqz(b, a, worN=w, fs=fs)[1]) ** 2 for k, (b, a) in filters.items()}  # filtfilt -> squared
chain = H["HP 1 Hz (Butter-2)"] * H["Notch 35 Hz, Q=0.005"] * H["LP 25 Hz (Butter-2)"]
chain_no_notch = H["HP 1 Hz (Butter-2)"] * H["LP 25 Hz (Butter-2)"]
db = lambda x: 10 * np.log10(np.maximum(x, 1e-12)) * 1  # |H|^2 already power
probe = [0.5, 1, 2, 5, 10, 15, 20, 25, 30, 35, 40, 50, 60, 100]
tab = {f"{f} Hz": dict(chain_dB=round(float(db(np.interp(f, w, chain))), 2),
                      notch_only_dB=round(float(db(np.interp(f, w, H["Notch 35 Hz, Q=0.005"]))), 2),
                      chain_without_notch_dB=round(float(db(np.interp(f, w, chain_no_notch))), 2)) for f in probe}
b, a = filters["Notch 35 Hz, Q=0.005"]
# effective passband of chain: -3 dB points
above = w[db(chain) > db(chain).max() - 3]
summary = dict(notch_coefficients=dict(b=b.tolist(), a=a.tolist()), notch_bandwidth_Hz=35 / 0.005,
               chain_peak_gain_dB=float(db(chain).max()), chain_peak_freq_Hz=float(w[np.argmax(chain)]),
               chain_minus3dB_band_Hz=[float(above.min()), float(above.max())], response=tab)

# Empirical: energy retained on real ECGs, and QRS amplitude
df_ids = [1, 2, 3, 100, 1000, 5000, 10000, 15000, 20000, 21000]
ratios = []
for i in df_ids:
    folder = f"{(i // 1000) * 1000:05d}"
    rec = PTBXL / "records500" / folder / f"{i:05d}_hr"
    if not Path(str(rec) + ".hea").exists():
        continue
    x = wfdb.rdsamp(str(rec))[0][:, 1]
    y = hp.filter_signal(hp.filter_signal(hp.filter_signal(x, sample_rate=500, filtertype="highpass", cutoff=1),
                         sample_rate=500, cutoff=35, filtertype="notch"), sample_rate=500, filtertype="lowpass", cutoff=25)
    y2 = hp.filter_signal(hp.filter_signal(x, sample_rate=500, filtertype="highpass", cutoff=1), sample_rate=500, filtertype="lowpass", cutoff=25)
    ratios.append(dict(ecg_id=i, peak_to_peak_raw=float(np.ptp(x)), p2p_chain=float(np.ptp(y)), p2p_without_notch=float(np.ptp(y2))))
summary["empirical_lead_II"] = ratios
summary["median_p2p_ratio_chain_vs_no_notch"] = float(np.median([r["p2p_chain"] / r["p2p_without_notch"] for r in ratios]))
json.dump(summary, open(TABLES / "1e_filter_response.json", "w"), indent=2)
print(json.dumps({k: v for k, v in summary.items() if k != "notch_coefficients"}, indent=1))

fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
for k in ["HP 1 Hz (Butter-2)", "Notch 35 Hz, Q=0.005", "LP 25 Hz (Butter-2)"]:
    ax[0].semilogx(w, db(H[k]), label=k)
ax[0].semilogx(w, db(H["Notch 35 Hz, Q=30 (conventional)"]), "--", c="grey", label="Notch 35 Hz, Q=30 (for reference)")
ax[0].semilogx(w, db(chain), "k", lw=2, label="ECGAD chain (product)")
ax[0].set(xlabel="Frequency (Hz)", ylabel="Gain (dB, zero-phase)", ylim=(-60, 3), title="Filter responses (filtfilt)")
ax[0].axvline(35, c="r", lw=.5); ax[0].legend(fontsize=7); ax[0].grid(alpha=.3)
x = wfdb.rdsamp(str(PTBXL / "records500/00000/00001_hr"))[0][:2000, 1]; t = np.arange(len(x)) / fs
y = hp.filter_signal(hp.filter_signal(hp.filter_signal(x, sample_rate=500, filtertype="highpass", cutoff=1), sample_rate=500, cutoff=35, filtertype="notch"), sample_rate=500, filtertype="lowpass", cutoff=25)
ax[1].plot(t, x - x.mean(), lw=.8, label="raw (mean removed)"); ax[1].plot(t, y, lw=.8, label="ECGAD filtered")
ax[1].set(xlabel="Time (s)", ylabel="mV", title="ecg_id 1, lead II"); ax[1].legend(fontsize=7)
plt.tight_layout(); plt.savefig(FIGS / "1e_filter_response.png", dpi=200); plt.savefig(FIGS / "1e_filter_response.pdf")
