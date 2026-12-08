#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p work
exec 8>work/.gpu-train.lock
flock -n 8
py="${RANKLAB_PYTHON:-${RANK_PYTHON:-${PYTHON:-python3}}}"
export RANK_PYTHON="$py"
bash scripts/prepare_data.sh
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"
export PYTHONUNBUFFERED=1
"$py" -m ranklab.references
"$py" -m ranklab.run
