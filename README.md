# FlashAttention-2: CUDA and Triton

A PyTorch operator with independent CUDA and Triton implementations of tiled scaled dot product attention. Both backends use online softmax over key and value tiles, so they do not store the full sequence by sequence score matrix in GPU memory. The API supports causal attention, grouped query attention, packed sequences, and first order gradients.

## Quick start

Set up the [CUDA 13 and Python environment](docs/reproduce.md#environment), then run from the repository root:

```bash
export CUDA_VISIBLE_DEVICES=0
source env.sh
python - <<'PY'
import torch
from fa2 import attention

q, k, v = (torch.randn(1, 32, 4096, 128, device="cuda", dtype=torch.float16)
           for _ in range(3))
out = attention(q, k, v, causal=True, backend="cuda")
print(out.shape)  # torch.Size([1, 32, 4096, 128])
PY
```

Select `backend="triton"` for the Triton implementation. It defaults to FP64 internal accumulation with FP16 inputs and outputs; `FA2_TRITON_MODE=fast` selects the explicitly tuned Tensor Core path. The [architecture notes](docs/architecture.md) describe tensor layout, kernel dispatch, and backward.

## Archived CUDA benchmark

Ten paired runs of FP16 causal forward at `[1, 32, 4096, 128]` on an NVIDIA RTX PRO 6000 Blackwell Server Edition:

| Backend | Range of median latency |
| --- | ---: |
| CUDA fast path | 0.560–0.571 ms |
| Dao-AILab FlashAttention `v2.8.3` | 0.491–0.493 ms |
| Explicit PyTorch attention | 7.959–7.964 ms |

By paired median latency, the CUDA path reached **86.31–87.74%** of the Dao-AILab comparator's speed and **13.95–14.22×** the speed of explicit PyTorch attention. These are archived inference measurements from `cuda-fast-baseline`. See the [samples and numerical results](evidence/README.md) and the [commands to reproduce them](docs/reproduce.md). `main` contains subsequent changes to the general CUDA and Triton kernels.

The CUDA fast path uses register held query fragments, Tensor Core matrix multiply, two shared memory buffers, and a swizzled layout for matrix loads. Tiles flagged by the numerical checks are recomputed in FP64. Three tested seeds passed the split absolute and relative tolerance for the timed inference output. A separate pure relative check found violations near zero; the evidence records the two criteria separately.

## Reference

[FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning](https://arxiv.org/abs/2307.08691), Tri Dao.
