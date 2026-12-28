#!/usr/bin/env bash
# Fetch everything this repository does NOT redistribute, into data/ and external/.
#   - the three published codebases, pinned to the exact commits audited in the paper
#   - PTB-XL v1.0.3 (PhysioNet, CC BY 4.0, ~3 GB)
#   - MIT-BIH Noise Stress Test Database records bw, em, ma (PhysioNet)
# The released MCF data, checkpoint and localisation benchmark must be downloaded by hand (Google Drive), see README.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p external data

clone() {  # url dir commit
  if [ ! -d "external/$2/.git" ]; then git clone -q "$1" "external/$2"; fi
  git -C "external/$2" checkout -q "$3"
  echo "external/$2 @ $(git -C "external/$2" rev-parse --short HEAD)"
}
clone https://github.com/MediaBrain-SJTU/ECGAD.git  ECGAD  2048598a4d9a0643174fae92f386d5af5a6db668
clone https://github.com/UARK-AICV/TSRNet.git       TSRNet 944e90994a8afe68024b697869c8fc17361a5f16
clone https://github.com/ECGAI-Research/STAE.git    STAE   5b0a414149f490b5ee5898feaf1b860818e4d707

if [ ! -f data/ptb-xl-1.0.3/ptbxl_database.csv ]; then
  echo "Downloading PTB-XL v1.0.3 (ZIP, ~1.7 GB; if this fails, download it from https://physionet.org/content/ptb-xl/1.0.3/)"
  Z=ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3
  curl -L --fail -C - -o "data/$Z.zip" "https://physionet.org/static/published-projects/ptb-xl/$Z.zip"
  unzip -q "data/$Z.zip" -d data && mv "data/$Z" data/ptb-xl-1.0.3 && rm "data/$Z.zip"
fi

mkdir -p external/nstdb
for r in bw em ma; do for ext in hea dat; do
  [ -f "external/nstdb/$r.$ext" ] || curl -sL --fail -o "external/nstdb/$r.$ext" "https://physionet.org/files/nstdb/1.0.0/$r.$ext"
done; done
( cd external/nstdb && shasum -a 256 -c ../../setup/nstdb_sha256.txt )
echo "Done. Now place the MCF release files in external/ECGAD_drive/ (see README)."
