"""Step 2/5: localisation metrics of the released checkpoint (both benchmark variants) + amplitude reference."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import *
from localization import evaluate_maps
from bench_local import amplitude_map

thr = json.load(open(RAW / "mcf_ckpt_val_normal_map_quantiles.json"))["quantiles"]["99"]
res = {}
for v in ["released", "normals_filtered"]:
    maps = np.load(RAW / f"mcf_ckpt_bench_{v}_maps.npy", mmap_mode="r")
    r, per = evaluate_maps(maps, thr=thr); res[f"mcf_checkpoint__{v}"] = r
    per.to_csv(RAW / f"bench_per_record__mcf_checkpoint__{v}.csv", index=False)
    r2, per2 = evaluate_maps(amplitude_map(v)); res[f"amplitude_reference__{v}"] = r2
json.dump(dict(threshold_val_p99=thr, **res), open(TABLES / "2_checkpoint_localization.json", "w"), indent=1)
for k, r in res.items():
    print(f"{k:38s} pooled400 {r['pooled_auc_all400']:.4f} pooled190 {r['pooled_auc_labelled190']:.4f} per-rec {r['per_record_auc_all']:.4f} "
          f"focal {r['per_record_auc_focal']:.4f} dice@thr {r.get('per_record_dice_valthr_all', float('nan')):.3f} bestdice {r['per_record_best_dice_all']:.3f} "
          f"rec-level {r['record_level_auc_meanmap_labelled_vs_unlabelled']:.3f}")
