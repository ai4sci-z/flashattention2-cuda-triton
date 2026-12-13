# Reproduction

## Environment

The archived runs used Linux on an NVIDIA RTX PRO 6000 Blackwell Server Edition. The CUDA extension and the supplied upstream build script compile for Blackwell `sm_120`. Use an SM120 GPU, a driver compatible with CUDA 13, a CUDA 13 toolkit with `nvcc`, a supported host C++ compiler, and Python 3.12 with its development headers. The [environment lock](../requirements.lock) records PyTorch `2.13.0+cu130`, Triton `3.7.1`, Ninja, and the other Python dependencies. GPU counters require Nsight Compute and access to the device's performance counters.

From the repository root in Bash:

```bash
python3.12 -m venv .venv
export CUDA_VISIBLE_DEVICES=0  # choose a GPU index on your machine
# Set CUDA_HOME first if the toolkit is outside /usr/local/cuda.
source env.sh
python -m pip install -r requirements.lock
mkdir -p artifacts build
```

Install the headers that match your Python. On a Debian based system with packaged Python 3.12, `bash prepare-python-headers.sh` can extract the matching headers into `build/` when the system headers are missing. Run `source env.sh` again after that step.

## Archived CUDA fast path

Run the historical commands from the `cuda-fast-baseline` tag. Use a fresh clone or worktree for this version so build products cannot carry over between versions. Repeat the environment setup from its root. The extension is compiled on its first use through `torch.utils.cpp_extension.load`.

```bash
git switch --detach cuda-fast-baseline
```

Build the upstream Dao-AILab FlashAttention `v2.8.3` comparator and time the three backends with the same inputs:

```bash
bash benchmarks/build-official.sh
python benchmarks/compare.py \
  --backends cuda dao-fa2 naive --length 4096 --heads 32 --dim 128 \
  --causal --modes fwd --repeats 101 --graph-replays 12 --warmup-ms 1000 \
  > artifacts/forward-timing.jsonl
```

The input shape is `[1, 32, 4096, 128]` (`[B, H, N, D]`), with FP16 inputs and a causal mask. The script times the public wrapper with CUDA events after warmup and divides each event interval by the number of CUDA Graph replays. `naive` explicitly forms the score tensor. Compute the paired ratios as `median_ms(dao-fa2) / median_ms(cuda)` and `median_ms(naive) / median_ms(cuda)` within each run. Hardware, clocks and warmup can change the observed latency.

Check the same shape against the independent PyTorch SDPA MATH FP64 reference, rounded to FP16 for output comparison:

```bash
for seed in 9421 41 2026; do
  python tests/check_target_shape.py cuda --seed "$seed" \
    > "artifacts/target-${seed}.jsonl"
done
```

The target checker runs forward with and without gradients and checks `dQ`, `dK`, and `dV`. With `r` the reference, it uses absolute error `<= 2e-5` at `|r| <= 0.02` and relative error `<= 1e-3` elsewhere. Check the `O_inference` rows for the forward path that is timed above.

## Triton tuning and memory measurements

The candidate script times six explicitly selected fast Triton configurations, each in its own process. The fast mode and the default FP64 mode are distinct:

```bash
python profiling/acceptance_autotune.py --all --repeats 31 --graph-replays 12 \
  --warmup-ms 1000 > artifacts/triton-tuning.jsonl
```

For the sequence length sweep, make the locally built upstream comparator available on the import path:

```bash
PYTHONPATH="$PWD/build/dao-fa2:$PYTHONPATH" python benchmarks/acceptance_memory.py \
  --backends cuda triton dao-fa2 naive --lengths 1024 2048 4096 8192 --repeats 9 \
  > artifacts/memory.jsonl
```

This measures eager execution and reports extra peak memory above already allocated inputs and upstream gradients. At longer lengths the explicit score matrix can require several GiB. Record any out of memory result separately from timing data.

## Profiling

```bash
bash profiling/capture.sh cuda 32 > artifacts/cuda-profile.csv
python benchmarks/prepare_ablation.py --variant no-swizzle
PYTHONPATH="$PWD/build/ablation-no-swizzle/src:$PYTHONPATH" \
  bash profiling/capture.sh cuda 32 > artifacts/cuda-no-swizzle-profile.csv
```

The capture script matches the first forward kernel after warmup and captures aggregate shared memory conflicts along with timing and stall counters. Capture the retry kernel separately for a complete profile. The archived matrix load comparison uses `sm__sass_l1tex_data_bank_conflicts_pipe_lsu_mem_shared_op_ldsm.sum`. If available in your Nsight Compute version, use it together with `l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum`. Profiler replay timings are separate from the unprofiled benchmark.
