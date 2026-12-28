# GPU part on Kaggle: MCF, TSRNet, STAE

Each job trains one method on one split with one seed (authors' code and hyper-parameters, fixed number of
epochs, final model kept), then scores the validation and test sets, the NSTDB-noised test sets and the
localization benchmark.

## Setup (once)

1. Build the code package locally and upload `build/kaggle-pkg/` (or the zip) as a private Kaggle Dataset:
   ```bash
   ./setup/fetch_external.sh          # code of the three methods + NSTDB
   ./setup/build_kaggle_package.sh    # needs external/ECGAD_drive/benchmark/ (see main README)
   ```
2. Attach a copy of **PTB-XL v1.0.3** (`ptbxl_database.csv`, `scp_statements.csv`, `records500/`) as a second input.
   The script refuses other versions.
3. **Preprocessing cache** (CPU notebook, no GPU): run `kaggle_prep.py` in a notebook with the two inputs attached.
   It writes filtered signals and R-peaks for the three filter settings to `/kaggle/working/prep/cache/`.

## Training runs

1. New notebook: Accelerator **GPU T4 x2**, Internet **On**; attach the code package, PTB-XL and the output of the
   preprocessing notebook.
2. Paste `kaggle_runner.py` into one cell, set `SESSION` (1–5) and use **Save Version → Save & Run All**.

| SESSION | Jobs (each for MCF, TSRNet and STAE) |
|---|---|
| 1 | S1 seed 0, with NSTDB noise and localization |
| 2 | S1 seeds 1–2 with checkpoint tracking (noise on seed 1), S0 seed 0 with tracking |
| 3 | S0 seeds 1–2, S2 seeds 0–2 |
| 4 | S1 seeds 3–4 with checkpoint tracking |
| 5 | S1 seeds 0–2 with the 0.5–40 Hz and 0.05–150 Hz filters |

3. Download `audit_results.zip` from the notebook output, unzip it into `results/kaggle/<any-name>/`, and run
   ```bash
   python scripts/k1_import_kaggle.py
   python evaluate.py --split S1 --scores results/scores/mcf__S1__default__seed*.csv
   ```

`kaggle_status.py` can be run in a separate cell at any time to see which jobs have finished.
