"""Validation-based tuning of STAE. Paste into one Kaggle cell (GPU T4 x2, Internet on; inputs as in kaggle/README.md) and run with
Save Version -> Save & Run All. About 5 h. Output: stae_tuning_results.zip

Plan (fixed before running):
  Stage 1  6 learning rates x 2 seeds, 20-epoch cosine schedule, validation AUROC after 1,2,3,5,7,10,15,20 epochs.
           The test set is NOT scored. Winner = (learning rate, epochs) with the highest validation AUROC averaged over both seeds.
  Stage 2  The winner is retrained with 5 new seeds (10-14) and only these runs are scored on the test set, once.
"""
import glob, json, os, subprocess, sys, time
from pathlib import Path

SMOKE = os.environ.get("STAE_SMOKE") == "1"                 # local pipeline test only
WORK = Path(os.environ.get("STAE_WORK", "/kaggle/working"))
LRS = [1e-5, 2e-5, 5e-5, 1e-4, 2e-4, 5e-4]                  # 5e-5 = authors' setting; weight decay stays at the authors' 1e-4
SEARCH_SEEDS, FINAL_SEEDS = [0, 1], [10, 11, 12, 13, 14]
EPOCHS, CHECK = 20, [1, 2, 3, 5, 7, 10, 15, 20]
if SMOKE: LRS, FINAL_SEEDS, EPOCHS, CHECK = [5e-5, 2e-4], [10, 11], 2, [1, 2]

WORKER = r'''
import json, math, random, sys, time
from pathlib import Path
cfg = json.loads(sys.argv[1]) if sys.argv[1].startswith("{") else None
if cfg:                                                     # main process (data-loader workers inherit the rewritten argv)
    sys.path.insert(0, cfg["pkg"])
    sys.argv = ["audit_gpu.py", "--method", "stae", "--split", "S1", "--seed", str(cfg["seed"]), "--ptbxl", cfg["ptb"],
                "--pkg", cfg["pkg"], "--out", cfg["out"], "--gpu", str(cfg["gpu"]), "--workers", "2"] + (["--smoke"] if cfg["smoke"] else [])
import numpy as np, torch
import audit_gpu as G


def main():
    out = Path(cfg["out"]); G.load_data()
    if cfg["stage"] == 1:                                   # the test set is dropped here, so it cannot be scored
        G.ev = G.ev[G.ev.subset == "val"].reset_index(drop=True)
    ds = G.TrainDS(G.tr_ids); g = torch.Generator(); g.manual_seed(cfg["seed"])
    dl = torch.utils.data.DataLoader(ds, batch_size=32, shuffle=True, num_workers=2, pin_memory=True,
                                     worker_init_fn=G.seed_worker, generator=g, persistent_workers=True)
    model = G.import_method().to(G.DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=G.HP["stae"]["wd"])
    val = {}
    for ep in range(cfg["stop"]):                           # same loss, masking and schedule form as audit_gpu.train
        lr = cfg["lr"] * 0.5 * (1 + math.cos(math.pi * ep / cfg["epochs"]))
        for pg in opt.param_groups: pg["lr"] = lr
        model.train(); tot = n = 0; t0 = time.time()
        for b in dl:
            t, s = b[0].to(G.DEV).float(), b[1].to(G.DEV).float(); bs, Lt, _ = t.shape
            mask = torch.zeros((bs, Lt, 1), dtype=torch.bool, device=G.DEV); pl = Lt // 100
            for j in random.sample(range(0, 100), 30): mask[:, j * pl:(j + 1) * pl] = 1
            _, fd, td, _ = s.shape; ms = torch.zeros((bs, fd, td, 1), dtype=torch.bool, device=G.DEV)
            for j in random.sample(range(0, 66), 20): ms[:, :, j:j + 1, :] = 1
            o, v = model(torch.mul(t, ~mask), torch.mul(s, ~ms))
            loss = torch.mean(torch.exp(-v) * (o - t) ** 2 + 1e-10) + torch.mean(v)
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * bs; n += bs
        G.P(f"epoch {ep + 1}/{cfg['stop']} loss {tot / n:.5f} lr {lr:.2e} {time.time() - t0:.0f}s")
        if not math.isfinite(tot):
            G.P("diverged"); break
        if cfg["stage"] == 1 and ep + 1 in cfg["check"]:
            d, _ = G.score_eval(model, "released"); d.to_csv(out / f"val_epoch{ep + 1:02d}.csv", index=False)
            assert set(d.subset) == {"val"}
            val[ep + 1] = G.auroc_of(d, "val") if d.score.notna().all() else None
            G.P(f"[val] epochs {ep + 1} AUROC {val[ep + 1]}")
    res = dict(cfg, val=val)
    if cfg["stage"] == 2:
        d, _ = G.score_eval(model, "released"); d.to_csv(out / "scores_released.csv", index=False)
        torch.save(model.state_dict(), out / "final.pt")
        res.update(val_auroc=G.auroc_of(d, "val"), test_auroc=G.auroc_of(d, "test")); G.P(f"val {res['val_auroc']:.4f} test {res['test_auroc']:.4f}")
    json.dump(res, open(out / "result.json", "w"), indent=1)


if __name__ == "__main__":
    main()
'''


def run_queue(jobs, n_gpu, worker):
    """Each GPU takes the next job; finished jobs are skipped on a re-run. A failed job is reported, not hidden."""
    queue = [j for j in jobs if not (Path(j["out"]) / "result.json").exists()]; running = {}; t0 = last = time.time()
    while queue or running:
        for g in range(n_gpu):
            if g in running and running[g][0].poll() is not None:
                p, j = running.pop(g); print(f"[gpu{g}] {Path(j['out']).name} rc={p.returncode} at {(time.time() - t0) / 60:.0f} min", flush=True)
                if p.returncode: print(open(f"{j['out']}.stdout").read()[-2500:], flush=True)
            if g not in running and queue:
                j = dict(queue.pop(0), gpu=g); Path(j["out"]).mkdir(parents=True, exist_ok=True)
                running[g] = (subprocess.Popen([sys.executable, str(worker), json.dumps(j)], stdout=open(f"{j['out']}.stdout", "w"), stderr=subprocess.STDOUT), j)
        if time.time() - last > 600:
            last = time.time()
            for g, (_, j) in running.items():
                tail = open(f"{j['out']}.stdout").read().strip().splitlines()[-1:]; print(f"  {(last - t0) / 60:.0f} min gpu{g} {Path(j['out']).name}: {tail}", flush=True)
        time.sleep(1 if SMOKE else 10)
    return [json.load(open(Path(j["out"]) / "result.json")) for j in jobs if (Path(j["out"]) / "result.json").exists()]


def run():
    if not SMOKE: subprocess.run([sys.executable, "-m", "pip", "install", "-q", "heartpy==1.2.7", "wfdb"], check=True)
    pkg = os.environ.get("STAE_PKG") or str(Path(glob.glob("/kaggle/input/**/audit_gpu.py", recursive=True)[0]).parent)
    ptb = os.environ.get("STAE_PTB") or [os.path.dirname(p) for p in glob.glob("/kaggle/input/**/ptbxl_database.csv", recursive=True)
                                       if os.path.isdir(os.path.join(os.path.dirname(p), "records500"))][0]
    if not SMOKE: assert glob.glob("/kaggle/input/**/cache/ecgad/index.csv", recursive=True), "Attach the prep notebook's output (cache not found)"
    import torch
    n_gpu = torch.cuda.device_count(); print("GPUs:", n_gpu, "| package:", pkg, "| PTB-XL:", ptb, flush=True)
    assert n_gpu or SMOKE, "Turn on the GPU T4 x2 accelerator"
    n_gpu = max(1, n_gpu); worker = WORK / "stae_tune_worker.py"; worker.write_text(WORKER); T = WORK / "stae_tuning"
    base = dict(pkg=pkg, ptb=ptb, smoke=SMOKE, epochs=EPOCHS, check=CHECK)
    s1 = run_queue([dict(base, stage=1, lr=lr, seed=s, stop=EPOCHS, out=str(T / f"search_lr{lr:.0e}_seed{s}")) for lr in LRS for s in SEARCH_SEEDS], n_gpu, worker)
    grid = []
    for lr in LRS:
        r = [q for q in s1 if q["lr"] == lr]
        for e in CHECK:
            v = [q["val"].get(str(e)) for q in r]
            if len(v) == len(SEARCH_SEEDS) and all(x is not None for x in v): grid.append(dict(lr=lr, epochs=e, val_auroc=sum(v) / len(v), per_seed=v))
    best = max(grid, key=lambda q: q["val_auroc"]); json.dump(dict(grid=grid, best=best), open(T / "selection.json", "w"), indent=1)
    for q in sorted(grid, key=lambda q: -q["val_auroc"])[:10]: print(q, flush=True)
    print("SELECTED:", best, flush=True)
    s2 = run_queue([dict(base, stage=2, lr=best["lr"], seed=s, stop=best["epochs"], out=str(T / f"final_seed{s}")) for s in FINAL_SEEDS], n_gpu, worker)
    json.dump(s2, open(T / "final.json", "w"), indent=1)
    te = [q["test_auroc"] for q in s2]; print(f"FINAL test AUROC, {len(te)} seeds: mean {sum(te) / len(te):.4f}", [round(x, 4) for x in te], flush=True)
    subprocess.run(f"cd '{WORK}' && zip -qr stae_tuning_results.zip stae_tuning -x '*/final.pt'", shell=True, check=True)
    print("DONE: download stae_tuning_results.zip", flush=True)


run()
