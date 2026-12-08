#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p work
exec 9>work/.prefetch.lock
flock 9
pin=e7a191f4f9095790771edff2541b508071649aeb
if [[ ! -d work/upstream/.git ]]; then
  git clone --depth 1 --branch v0.7.2 https://github.com/salmon1802/UniRank.git work/upstream
fi
[[ "$(git -C work/upstream rev-parse HEAD)" == "$pin" ]]
python3 -m ranklab.prefetch
