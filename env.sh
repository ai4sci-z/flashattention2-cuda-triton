#!/usr/bin/env bash
# Source from Bash before building or running the project.
project2_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export PATH="$project2_root/.venv/bin:$CUDA_HOME/bin:$PATH"
export PYTHONPATH="$project2_root/src${PYTHONPATH:+:$PYTHONPATH}"
export TRITON_CACHE_DIR="$project2_root/build/triton"
export MAX_JOBS="${MAX_JOBS:-4}"
project2_headers="$project2_root/build/python-dev/root/usr/include"
if [[ -d "$project2_headers/python3.12" ]]; then
  export CPATH="$project2_headers/python3.12:$project2_headers${CPATH:+:$CPATH}"
fi
# A sourced environment hides devices unless the caller has already assigned them.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-}"
unset project2_root project2_headers
