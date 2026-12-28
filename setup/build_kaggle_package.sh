#!/usr/bin/env bash
# Assemble the Kaggle code package (upload the resulting folder or zip as a private Kaggle Dataset).
# Recreates exactly the file list of the package used for the paper. Run setup/fetch_external.sh first and
# put the released MCF benchmark in external/ECGAD_drive/benchmark/.
set -euo pipefail
cd "$(dirname "$0")/.."
P=build/kaggle-pkg; rm -rf "$P"; mkdir -p "$P"/{ECGAD,TSRNet/lib,STAE/lib,benchmark,nstdb,splits}
cp kaggle/audit_gpu.py src/nstdb_noise.py "$P/"
cp external/ECGAD/LICENSE external/ECGAD/model.py "$P/ECGAD/"
cp external/TSRNet/utils.py "$P/TSRNet/"; cp external/TSRNet/lib/{TSRNet.py,TSRNet_time.py,TSRNet_spec.py,modules.py} "$P/TSRNet/lib/"
cp external/STAE/utils.py "$P/STAE/";     cp external/STAE/lib/{STAE.py,modules.py} "$P/STAE/lib/"
python3 - "$P" <<'PY'   # stored compactly, exactly as in the package used for the paper (float32 data, uint8 labels)
import sys, numpy as np
d = "external/ECGAD_drive/benchmark"
np.save(f"{sys.argv[1]}/benchmark/benchmark_data.npy", np.load(f"{d}/benchmark_data.npy").astype(np.float32))
np.save(f"{sys.argv[1]}/benchmark/benchmark_label.npy", np.load(f"{d}/benchmark_label.npy").astype(np.uint8))
PY
cp external/nstdb/{bw,em,ma}.{hea,dat} "$P/nstdb/"
cp splits/{S0,S0_test,S1,S2,record_metadata,localization_benchmark_ids}.csv "$P/splits/"
(cd build && rm -f kaggle-pkg.zip && zip -qr kaggle-pkg.zip kaggle-pkg)
echo "built build/kaggle-pkg/ and build/kaggle-pkg.zip"
