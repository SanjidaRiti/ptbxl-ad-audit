"""Device-agnostic re-implementation of ECGAD test.py scoring (detection_test / localization_test),
batched per record (identical in eval mode), saving per-beat score components."""
import copy, sys
import numpy as np, torch, torch.nn.functional as F
from scipy.ndimage import gaussian_filter
from common import EXTERNAL
sys.path.insert(0, str(EXTERNAL / "ECGAD"))
from model import MCF  # noqa: E402

MASK_RATIO = 30
CUTIDX = [20, 70, 120, 170, 220]


def load_model(path, device):
    m = MCF(enc_in=12, hidden=50).to(device)
    m.load_state_dict(torch.load(path, map_location=device)["model_state_dict"])
    return m.eval()


def generate_trend(ecg):
    """utils.generate_trend without .cuda(): 10-pt moving average, then [-1, 1] difference kernel
    (kernel_size=4 conv whose weight is replaced by a length-2 kernel), padded 5/5, then min-max over
    the whole (time x lead) block per sample."""
    dev = ecg.device
    avg = torch.full((1, 1, 10), 0.1, device=dev)
    dif = torch.tensor([-1.0, 1.0], device=dev).view(1, 1, 2)
    outs = []
    for i in range(ecg.shape[-1]):
        r = F.conv1d(ecg[:, :, i:i + 1].transpose(1, -1), avg)
        r = F.conv1d(r, dif)
        outs.append(F.pad(r, (5, 5)).transpose(1, -1))
    res = torch.cat(outs, -1)
    mn = res.amin(dim=(1, 2), keepdim=True); mx = res.amax(dim=(1, 2), keepdim=True)
    return 2 * (res - mn) / (mx - mn) - 1


def minmax_t(x):  # utils.normalize on (B, T, 12)
    mn = x.amin(1, keepdim=True); mx = x.amax(1, keepdim=True)
    return 2 * (x - mn) / (mx - mn) - 1


def global_masks(device):
    pi = 4800 // MASK_RATIO
    ms = []
    for j in range(100 // MASK_RATIO):
        m = torch.zeros((4800, 1), dtype=torch.bool, device=device)
        for k in range(MASK_RATIO):
            c = 48 * j + pi * k; m[c:c + 48] = 1
        ms.append(m)
    return ms


@torch.no_grad()
def score_record(model, x, r_index, device, want_map=False, chunk=3):
    """x: (5000, 12) array as stored in test.npy; r_index: R-peak indices (heartpy on lead II).
    Returns per-beat components (n_beats, n_masks, 5): [l_global_w, l_local_w, l_trend, mse_global, mse_local]
    and optionally the localisation map (4800, 12) exactly as localization_test."""
    ori = torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)[None]
    g = ori[:, 100:4900]
    trend = generate_trend(g)
    beats = [int(r) for r in r_index if 200 < r < 4800 - 400]
    if not beats:
        return np.zeros((0, 3, 5), np.float32), None
    loc = minmax_t(torch.stack([ori[0, r - 140:r + 340] for r in beats]))          # (M, 480, 12)
    gm = global_masks(device); J = len(gm); M = len(beats)
    mg = torch.stack([g[0] * ~gm[j] for j in range(J)])                              # (J, 4800, 12)
    ml = loc.clone().unsqueeze(1).repeat(1, J, 1, 1)                                  # (M, J, 480, 12)
    for j in range(J):
        ml[:, j, CUTIDX[j % 5]:CUTIDX[j % 5] + 100, :] = 0
    G = mg.unsqueeze(0).expand(M, J, 4800, 12).reshape(M * J, 4800, 12)
    L = ml.reshape(M * J, 480, 12)
    T = trend.expand(M * J, 4800, 12)
    outs = [model(G[s:s + chunk], L[s:s + chunk], T[s:s + chunk]) for s in range(0, M * J, chunk)]
    gg = torch.cat([o[0][0] for o in outs]); gv = torch.cat([o[0][1] for o in outs])
    gl = torch.cat([o[1][0] for o in outs]); lv = torch.cat([o[1][1] for o in outs]); gt = torch.cat([o[2] for o in outs])
    ge = (gg - g) ** 2; le = (gl - loc.repeat_interleave(J, 0)) ** 2; te = (gt - g) ** 2
    comp = torch.stack([(torch.exp(-gv) * ge).mean((1, 2)), (torch.exp(-lv) * le).mean((1, 2)), te.mean((1, 2)),
                        ge.mean((1, 2)), le.mean((1, 2))], -1).view(M, J, 5).cpu().numpy()
    amap = None
    if want_map:
        sub = (torch.exp(-gv) * ge + te).view(M, J, 4800, 12).sum(1) / 3               # per beat
        glob = sub.mean(0)                                                                 # / valid_rpeak_cnt
        local_all = torch.zeros((5000, 12), device=device)
        lw = (torch.exp(-lv) * le).view(M, J, 480, 12).sum(1)
        for b, r in enumerate(beats):
            local_all[r - 140:r + 340] += lw[b]
        amap = (glob + (local_all / 3)[100:4900]).cpu().numpy()
        for l in range(12):
            amap[:, l] = gaussian_filter(amap[:, l], sigma=15)
    return comp, amap


AGGREGATIONS = {
    "jiang_mean": lambda c: (c[:, :, 0] + c[:, :, 1] + c[:, :, 2]).mean(1).mean(),   # as test.py
    "paper_sum_beats": lambda c: (c[:, :, 0] + c[:, :, 1] + c[:, :, 2]).mean(1).sum(),
    "max_beat": lambda c: (c[:, :, 0] + c[:, :, 1] + c[:, :, 2]).mean(1).max(),
    "median_beat": lambda c: np.median((c[:, :, 0] + c[:, :, 1] + c[:, :, 2]).mean(1)),
    "no_uncertainty": lambda c: (c[:, :, 3] + c[:, :, 4] + c[:, :, 2]).mean(1).mean(),
    "global_only": lambda c: c[:, :, 0].mean(),
    "local_only": lambda c: c[:, :, 1].mean(),
    "trend_only": lambda c: c[:, :, 2].mean(),
}
