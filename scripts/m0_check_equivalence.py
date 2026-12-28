"""Check batched mcf_eval.score_record == literal port of ECGAD detection_test loop (CPU)."""
import copy, sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import EXTERNAL
from mcf_eval import load_model, score_record, generate_trend, minmax_t
from preprocess import rpeaks

dev = torch.device("cpu"); torch.set_num_threads(8)
model = load_model(EXTERNAL / "ECGAD_drive/ckpt/mymodel.pt", dev)
T = np.load(EXTERNAL / "ECGAD_drive/data/test.npy", mmap_mode="r")
for i in [0, 1, 1500]:
    x = np.asarray(T[i]); r, ok = rpeaks(x[:, 1])
    t0 = time.time(); comp, _ = score_record(model, x, r, dev); t1 = time.time()
    # literal port
    ori = torch.tensor(x, dtype=torch.float32)[None]; g = ori[:, 100:4900]; trend = generate_trend(g)
    res = []
    with torch.no_grad():
        for rv in r:
            if 200 < rv < 4400:
                loc = minmax_t(ori[:, rv - 140:rv + 340]); inst = []
                for j in range(3):
                    mask = torch.zeros((1, 4800, 1), dtype=torch.bool)
                    for k in range(30):
                        c = 48 * j + 160 * k; mask[:, c:c + 48] = 1
                    mgl = torch.mul(copy.deepcopy(g), ~mask)
                    mlo = copy.deepcopy(loc); ci = [20, 70, 120, 170, 220][j % 5]; mlo[:, ci:ci + 100, :] = 0
                    (gg, gv), (gl, lv), gt = model(mgl, mlo, trend)
                    inst.append(float(torch.mean(torch.exp(-gv) * (gg - g) ** 2) + torch.mean(torch.exp(-lv) * (gl - loc) ** 2) + torch.mean((gt - g) ** 2)))
                res.append(np.mean(inst))
    t2 = time.time()
    a = np.mean(res); b = (comp[:, :, 0] + comp[:, :, 1] + comp[:, :, 2]).mean(1).mean()
    print(f"rec {i}: literal {a:.6f} batched {b:.6f} reldiff {abs(a-b)/a:.2e}  beats {len(res)}  t_batched {t1-t0:.2f}s t_literal {t2-t1:.2f}s")
