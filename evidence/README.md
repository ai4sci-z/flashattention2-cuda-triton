# Experiment records

These records cover causal FP16 attention on an NVIDIA RTX PRO 6000 Blackwell Server Edition with PyTorch `2.13.0+cu130`. Unless a record specifies otherwise, Q, K and V each have shape `[1, 32, 4096, 128]` in `[batch, heads, tokens, head dimension]` order.

| Record | Contents |
| --- | --- |
| [CUDA forward](cuda-forward.jsonl) | Ten paired timing rounds across the CUDA, upstream FlashAttention-2 and eager PyTorch baselines |
| [Triton configuration sweep](triton-autotune.jsonl) | Six candidates, including one shared memory resource rejection |
| [Triton fast timing](triton-fast.jsonl) | Separate forward and forward plus backward run with the selected configuration |
| [Memory sweep](memory.jsonl) | Incremental peak allocation across four lengths, four backends and two modes |
| [CUDA correctness](cuda-target-correctness.jsonl) | Per-head and aggregate error statistics for three seeds at the target shape |
| [CUDA precision diagnostic](cuda-precision-diagnostic.jsonl) | Six inference workloads with error counts bucketed by reference magnitude |
| [CUDA swizzle ablation](cuda-swizzle.json) | Nsight Compute counters for the swizzled and row-major shared memory layouts |

## CUDA forward timing

The archived forward timings correspond to the `cuda-fast-baseline` tag. The CUDA and Triton implementations on `main` include later changes.

Each round timed the same input shape on all three backends. There are two sets of five rounds. For each backend, one sample is the time for 12 CUDA Graph replays divided by 12, and each reported median uses 101 samples after a 1,000 ms graph warmup. `cv` is the sample standard deviation divided by the mean. The allocation fields in these logs come from a separate eager call.

| Backend | Range of the ten round medians |
| --- | ---: |
| CUDA | 0.560–0.571 ms |
| Upstream FlashAttention-2 (`dao-fa2`, `flash-attn` 2.8.3) | 0.491–0.493 ms |
| Eager PyTorch (`naive`, explicit scores, causal mask and softmax) | 7.959–7.964 ms |

At this fixed workload, the CUDA path delivered **86.31–87.74%** of upstream throughput and was **13.95–14.22×** as fast as the naive implementation. Both ranges are calculated from paired medians: the comparator's latency divided by the CUDA latency within each round. The CUDA measurement is for inference; its speculative FP16 path can dispatch a fallback.

## Triton configuration sweep

On Triton `3.7.1`, five of six fast forward configurations completed timing, with 31 samples per candidate. The best measured tile was **128 query rows × 64 key rows**, with 8 warps and 3 stages, at **0.774448 ms**. The 64 × 128 tile with 8 warps and 2 stages requested 114,688 bytes of shared memory, exceeding the reported 101,376 byte limit. A separate run using the selected tile measured **0.774027 ms** forward and **3.480544 ms** for forward plus backward together. These timings apply to Triton's `fast` mode.

## Peak allocated memory

The memory sweep measured extra PyTorch allocation during one eager call. Input tensors and the upstream gradient were allocated before the baseline measurement. The timed samples in this record use eager CUDA events with two warmup calls and no graph. The naive rows were collected in a separate pass using the same explicit score and softmax implementation as the timing benchmark.

| Backend | 4K forward | 4K forward + backward |
| --- | ---: | ---: |
| CUDA | 32.002 MiB | 131 MiB |
| Triton `exact` | 34 MiB | 131 MiB |
| Upstream FlashAttention-2 | 32.500 MiB | 193.000 MiB |
| Naive PyTorch | 2,096 MiB | 4,176 MiB |

## Numerical error

The target test compares `O`, `dQ`, `dK`, `dV` and a separate inference output against PyTorch SDPA's math backend evaluated in FP64, with expected outputs and input gradients rounded to FP16. The tested componentwise tolerance is:

- If `|ref| ≤ 0.02`, require `|actual − ref| ≤ 2e−5`.
- Otherwise, require `|actual − ref| / |ref| ≤ 1e−3`.

All three seeds (`41`, `2026`, `9421`) had zero violations at this shape. Across the target test, the largest error in the near-zero bucket was `1.526e−5`; the largest relative error outside that bucket was `9.766e−4`.

The separate two-head, 4K inference diagnostic found **1,588 of 1,048,576** nonzero reference values with relative error above `1e−3` (about 0.151%). The largest relative error was `1.5` and the largest absolute error was `2.441e−4`; no element violated the split tolerance. Every reference value in that case was nonzero. This diagnostic used a different workload and did not record a hash for the loaded CUDA extension.

## Swizzle ablation

Same shape and seed, with one forward call profiled per layout. Nsight Compute captured the first matched CUDA forward kernel (pass 1).

| Counter | Row major | Swizzled |
| --- | ---: | ---: |
| `ldmatrix` shared memory bank conflicts (`LDSM` in SASS) | 478,937,088 | 0 |
| Aggregate shared memory bank conflicts | 479,440,937 | 331,766 |

The swizzle removed the measured `ldmatrix` conflicts and reduced the aggregate count by about 99.93% for this capture. The two counters have different scopes and can be collected in separate replay passes, so they should not be subtracted to attribute the remaining conflicts.

## Reproduce

Use the [archived CUDA procedure](../docs/reproduce.md#archived-cuda-fast-path) to run the paired forward timing and the split tolerance test from `cuda-fast-baseline`. See the [Triton and memory procedure](../docs/reproduce.md#triton-tuning-and-memory-measurements) for the configuration sweep and eager allocation checks. To match the archived memory grouping, run with `--backends cuda triton dao-fa2` and `--backends naive` in separate invocations.

To run the remaining historical checks, start from the `main` checkout and keep the recorded assets available alongside a separate baseline checkout:

```bash
evidence_dir="$PWD/evidence"
git worktree add --detach ../flashattention2-cuda-fast-baseline cuda-fast-baseline
cd ../flashattention2-cuda-fast-baseline
```

Complete the [environment setup](../docs/reproduce.md#environment) from that checkout, including selecting a GPU and sourcing `env.sh`. Run the separate Triton fast measurement and six-workload precision diagnostic there:

```bash
FA2_TRITON_MODE=fast python benchmarks/compare.py --backends triton \
  --length 4096 --heads 32 --dim 128 --causal --modes fwd fwd+bwd \
  --repeats 31 --graph-replays 12 --warmup-ms 1000

python "$evidence_dir/diagnose_precision.py" --backend cuda
```

For the bank conflict counters, use Nsight Compute (`ncu`) with access to GPU performance counters. From the same baseline checkout:

```bash
mkdir -p artifacts
python benchmarks/prepare_ablation.py --variant no-swizzle
metrics=$(python -c 'import json, sys; print(",".join(json.load(open(sys.argv[1]))["swizzled"]))' \
  "$evidence_dir/cuda-swizzle.json")
profile_forward() {
  ncu --clock-control none --cache-control none --profile-from-start off \
    --metrics "$metrics" --kernel-name-base function --kernel-name 'regex:forward' \
    --launch-count 1 --csv python profiling/acceptance_capture.py cuda 32
}
profile_forward > artifacts/swizzled.csv
PYTHONPATH="$PWD/build/ablation-no-swizzle/src:$PYTHONPATH" \
  profile_forward > artifacts/row-major.csv
```
