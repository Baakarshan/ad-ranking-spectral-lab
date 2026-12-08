#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p work
exec 9>work/.ctr-prefetch.lock
flock 9
"${RANK_PYTHON:-python3}" -m ranklab.prefetch
