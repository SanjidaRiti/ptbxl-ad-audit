"""1g: How many of the 400 localization ECGs carry any point-level label."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import EXTERNAL, TABLES, RAW

B = EXTERNAL / "ECGAD_drive/benchmark"
X = np.load(B / "benchmark_data.npy", mmap_mode="r"); Y = np.load(B / "benchmark_label.npy", mmap_mode="r")
print(X.shape, X.dtype, Y.shape, Y.dtype, np.unique(Y[:20]))
Yc = np.asarray(Y[:, 100:4900, :])                       # region scored by test.py
pos = Yc.reshape(len(Yc), -1).sum(1)
pos_full = np.asarray(Y).reshape(len(Y), -1).sum(1)
frac = pos / Yc[0].size
leads = (Yc.sum(1) > 0).sum(1)
per = pd.DataFrame(dict(idx=np.arange(len(Y)), n_pos_points_scored_region=pos, n_pos_points_full=pos_full,
                        frac_pos=frac, n_leads_labelled=leads,
                        all_leads_identical=[bool((Yc[i] == Yc[i][:, :1]).all()) for i in range(len(Yc))]))
per.to_csv(RAW / "1g_benchmark_per_record.csv", index=False)
lab = per[per.n_pos_points_scored_region > 0]
s = dict(n_records=int(len(Y)), unique_label_values=np.unique(Y).tolist(),
         n_with_any_label=int((pos_full > 0).sum()), n_with_label_in_scored_window=int((pos > 0).sum()),
         n_without_label=int((pos == 0).sum()),
         pooled_positive_fraction=float(Yc.mean()),
         positive_fraction_among_labelled=dict(median=float(lab.frac_pos.median()), q10=float(lab.frac_pos.quantile(.1)), q90=float(lab.frac_pos.quantile(.9))),
         n_labelled_records_with_all_12_leads_same=int(lab.all_leads_identical.sum()),
         n_leads_labelled_distribution=lab.n_leads_labelled.value_counts().sort_index().to_dict(),
         n_whole_record_labelled_ge90pct=int((lab.frac_pos >= .9).sum()),
         n_focal_lt20pct=int((lab.frac_pos < .2).sum()),
         data_value_range=[float(np.min(X)), float(np.max(X))])
json.dump(s, open(TABLES / "1g_benchmark_labels.json", "w"), indent=2, default=int)
print(json.dumps(s, indent=1, default=int))
