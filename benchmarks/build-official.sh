#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source env.sh
export CUDA_VISIBLE_DEVICES=
commit=060c9188beec3a8b62b33a3bfa6d5d2d44975fab
if [[ ! -d build/dao-fa2/.git ]]; then
  git clone --depth 1 --branch v2.8.3 --recurse-submodules --shallow-submodules \
    https://github.com/Dao-AILab/flash-attention.git build/dao-fa2
fi
test "$(git -C build/dao-fa2 rev-parse HEAD)" = "$commit"
cd build/dao-fa2
FLASH_ATTENTION_FORCE_BUILD=TRUE FLASH_ATTN_CUDA_ARCHS=120 NVCC_THREADS=1 \
  python setup.py build_ext --inplace
