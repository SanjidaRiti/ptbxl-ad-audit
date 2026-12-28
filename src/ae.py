"""Small 1-D conv autoencoder used for the local baseline (shared by l1/l2 scripts)."""
import numpy as np, torch, torch.nn as nn


class AE(nn.Module):
    """Small 1-D conv autoencoder (12 x 960 -> 64 x 60 bottleneck), ~0.2M params."""
    def __init__(s):
        super().__init__()
        c = [12, 32, 64, 64, 64]
        s.enc = nn.Sequential(*[m for i in range(4) for m in (nn.Conv1d(c[i], c[i + 1], 7, 2, 3), nn.BatchNorm1d(c[i + 1]), nn.LeakyReLU(0.2))])
        s.dec = nn.Sequential(*[m for i in range(4, 0, -1) for m in (nn.ConvTranspose1d(c[i], c[i - 1] if i > 1 else 32, 8, 2, 3),
                                (nn.BatchNorm1d(c[i - 1] if i > 1 else 32)), nn.LeakyReLU(0.2))], nn.Conv1d(32, 12, 7, 1, 3))
    def forward(s, x):
        return s.dec(s.enc(x))


def train_ae(Xtr, Xva, seed, max_epochs=60, patience=8):
    torch.manual_seed(seed); np.random.seed(seed)
    m = AE(); opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-5)
    Xtr_t, Xva_t = torch.from_numpy(Xtr), torch.from_numpy(Xva)
    best, best_state, bad, hist = np.inf, None, 0, []
    g = torch.Generator().manual_seed(seed)
    for ep in range(max_epochs):
        m.train()
        for idx in torch.randperm(len(Xtr_t), generator=g).split(64):
            loss = ((m(Xtr_t[idx]) - Xtr_t[idx]) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
        vl = float(err_ae(m, Xva).mean()); hist.append(vl)          # validation NORMALS only
        if vl < best - 1e-5:
            best, bad, best_state = vl, 0, {k: v.clone() for k, v in m.state_dict().items()}
        else:
            bad += 1
            if bad >= patience: break
    m.load_state_dict(best_state)
    return m, dict(epochs=ep + 1, best_val_normal_mse=best, history=hist)


@torch.no_grad()
def err_ae(m, X):
    m.eval()
    return np.concatenate([((m(torch.from_numpy(X[i:i + 256])) - torch.from_numpy(X[i:i + 256])) ** 2).mean((1, 2)).numpy()
                           for i in range(0, len(X), 256)])


@torch.no_grad()
def recon_ae(m, X):
    m.eval()
    return np.concatenate([m(torch.from_numpy(X[i:i + 256])).numpy() for i in range(0, len(X), 256)])
