#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
profile_pythonpath="${PYTHONPATH-}"
source env.sh
# Preserve an explicitly selected isolated ablation import ahead of main/src.
if [[ -n "$profile_pythonpath" ]]; then export PYTHONPATH="$profile_pythonpath"; fi
unset profile_pythonpath
: "${CUDA_VISIBLE_DEVICES:?Set CUDA_VISIBLE_DEVICES to a GPU index}"
backend="${1:?Expected cuda or triton}"
heads="${2:-32}"
if (( $# >= 2 )); then shift 2; else shift 1; fi
case "$backend" in
 cuda) pattern='forward' ;;
 triton) pattern='_fwd' ;;
 *) exit 2 ;;
esac
metrics=gpu__time_duration.sum,l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum,lts__t_sector_hit_rate.pct,smsp__warp_issue_stalled_math_pipe_throttle_per_warp_active.pct,smsp__warp_issue_stalled_wait_per_warp_active.pct,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct,smsp__warp_issue_stalled_barrier_per_warp_active.pct,launch__registers_per_thread,sm__warps_active.avg.pct_of_peak_sustained_active,sm__throughput.avg.pct_of_peak_sustained_elapsed,sm__cycles_active.avg.pct_of_peak_sustained_elapsed
exec ncu --clock-control none --profile-from-start off --metrics "$metrics" --kernel-name-base function \
 --kernel-name "regex:$pattern" --launch-count 1 --csv \
 python profiling/acceptance_capture.py "$backend" "$heads" "$@"
