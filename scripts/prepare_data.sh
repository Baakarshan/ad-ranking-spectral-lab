#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=""
export RANK_PYTHON="${RANK_PYTHON:-.venv/bin/python}"
export OMP_NUM_THREADS="${RANK_CPU_THREADS:-4}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
mkdir -p work logs
exec 8>work/.ctr-panel.lock
flock 8
if [[ ! -e work/panels && ! -L work/panels && -d /dev/shm ]]; then
    mkdir -p /dev/shm/study-ctr-panels
    ln -s /dev/shm/study-ctr-panels work/panels
elif [[ -L work/panels ]]; then
    mkdir -p "$(readlink work/panels)"
fi
bash scripts/prefetch.sh
run() {
    local domain=$1
    { date -u; git rev-parse HEAD; printf 'CPU prepare %s\n' "$domain"; } >>"logs/data-$domain.log"
    "$RANK_PYTHON" -u -m ranklab.dataset "$domain" 2>&1 | tee -a "logs/data-$domain.log"
}
run taobao &
a=$!
run kuai &
b=$!
status=0
wait "$a" || status=$?
wait "$b" || status=$?
exit "$status"
