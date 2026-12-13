# Architecture

The [Python API](../src/fa2/__init__.py) dispatches to independent CUDA C++ and
Triton backends. Both compute scaled dot product attention. Each backend computes
score tiles, updates the softmax statistics for each query, and accumulates the
weighted values. Kernels reuse tile storage as they advance through the keys, so
there is no full attention matrix in global memory. The autograd adapter saves the
backend's row statistics and dispatches its first order backward pass.

## Tensor layout

`attention(q, k, v, *, backend, causal=False, scale=None)` takes FP16 tensors
on one NVIDIA GPU:

| Tensor | Shape |
| --- | --- |
| `q`, output | `[batch, query_heads, query_length, head_dim]` |
| `k`, `v` | `[batch, kv_heads, kv_length, head_dim]` |

Supported head dimensions are 32, 64, and 128. For grouped query attention
(GQA), `query_heads` is a multiple of `kv_heads`, and each consecutive group of
query heads shares one pair of key and value heads. Causal attention requires
equal query and key lengths, with query position `i` attending to positions 0
through `i`. Noncausal attention supports different query and key lengths. The
default scale is `1 / sqrt(head_dim)`. Custom scales must be finite.

`attention_varlen` takes tensors in `[tokens, heads, head_dim]` layout and
cumulative sequence offsets. It slices the batch into sequences, calls the
dense API for each sequence, then concatenates the outputs. The public API
supports first order gradients with respect to Q, K, and V.

## CUDA backend

The [dispatch code](../csrc/attention.cu) selects the optimized inference path
for causal, equal length inputs with head dimension 128, sequence lengths
that are multiples of 64, and the default scale. The Q, K, and V tensors must
have `requires_grad=False` for this path.

The [forward kernel](../csrc/register_forward.cuh) handles 64 query positions
per thread block and streams through groups of 32 key and value positions. It
keeps query fragments in registers, uses `mma.sync` with FP32 accumulation,
and pipelines the K/V loads through two shared memory buffers using `cp.async`.
An XOR address swizzle spreads matrix fragment loads across shared memory
banks. The fast path marks tiles whose normalization or accumulation checks
fail, then [recomputes those tiles](../csrc/spec_exact_tile.cuh) in FP64.

Training and other supported shapes or scales use the
[general CUDA kernels](../csrc/exact_attention.cuh). They use FP64 softmax and
accumulation, save the row maxima and denominators for training, and recompute
attention probabilities during backward. Backward computes the softmax
correction and query gradient together, then computes the key and value
gradients in a second pass.

## Triton backend

The default `FA2_TRITON_MODE=exact` uses [Triton kernels](../src/fa2/triton/exact.py)
with FP64 softmax and accumulation. Backward reconstructs the probabilities
from the saved row statistics. It computes the query gradient and row correction
in one pass and the key and value gradients in a separate pass, reducing over
all contributing query heads for GQA.

Setting `FA2_TRITON_MODE=fast` selects a Tensor Core implementation using
`tl.dot`. Its forward autotuner evaluates tile sizes, warp counts, and pipeline
stages. A single query and single key use the direct result `output = v`, with
zero Q and K gradients and a sum over query heads for the V gradient in GQA.
The saved forward state selects the matching backward implementation.

The archived 4K CUDA forward results were collected with the original
CUDA snapshot. The current source includes later changes to the general CUDA
and Triton paths. Use the input shapes and backend modes in the benchmark
records when comparing a new run. General FP64 paths and training have separate
performance characteristics.
