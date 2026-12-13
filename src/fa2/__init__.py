import importlib
import math

import torch
from torch.autograd.function import once_differentiable


class _Attention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, causal, scale, backend):
        impl = importlib.import_module("." + backend, __package__)
        result = impl.forward(q, k, v, causal, scale)
        o, lse = result[:2]
        ctx.save_for_backward(q, k, v, result[2] if len(result) == 3 else o, lse)
        ctx.config = causal, scale, impl
        return o

    @staticmethod
    @once_differentiable
    def backward(ctx, do):
        causal, scale, impl = ctx.config
        with torch.cuda.device(do.device):
            grads = impl.backward(*ctx.saved_tensors, do.contiguous(), causal, scale)
        return (*grads, None, None, None)


def _contiguous(t):
    t = t.contiguous()
    return t.clone() if t.data_ptr() % 16 else t


def attention(q, k, v, *, causal=False, backend, scale=None):
    """Compute attention on tensors with layout [B, H, N, D]."""
    if backend not in {"cuda", "triton"}:
        raise ValueError("backend must be cuda or triton")
    if q.ndim != 4 or k.ndim != 4 or k.shape != v.shape:
        raise ValueError("expected [B,H,N,D] with matching K/V shapes")
    b, h, nq, d = q.shape
    bk, hk, nk, dk = k.shape
    if min(b, h, hk, nq, nk) < 1 or b != bk or d != dk or h % hk:
        raise ValueError("incompatible Q/K/V shapes or head counts")
    if d not in (32, 64, 128):
        raise ValueError("supported head dimensions: 32, 64, 128")
    if causal and nq != nk:
        raise ValueError("causal attention requires equal query and KV lengths")
    if not q.is_cuda or q.dtype != torch.float16 or any(
        t.device != q.device or t.dtype != q.dtype for t in (k, v)
    ):
        raise ValueError("Q/K/V must be FP16 on the same CUDA device")
    scale = d ** -0.5 if scale is None else float(scale)
    if not math.isfinite(scale):
        raise ValueError("scale must be finite")
    with torch.cuda.device(q.device):
        return _Attention.apply(_contiguous(q), _contiguous(k), _contiguous(v),
                                causal, scale, backend)


def attention_varlen(q, k, v, *, cu_seqlens_q, cu_seqlens_k, max_seqlen_q,
                     max_seqlen_k, causal=False, backend, scale=None):
    """Compute packed attention, with one launch per sequence."""
    if q.ndim != 3 or k.ndim != 3 or v.shape != k.shape:
        raise ValueError("expected packed [tokens,H,D] inputs")
    def bounds(offsets, total, maximum):
        if isinstance(offsets, torch.Tensor):
            if offsets.ndim != 1 or offsets.dtype not in (torch.int32, torch.int64):
                raise ValueError("offsets must be one-dimensional integer tensors")
            offsets = offsets.tolist()
        pairs = list(zip(offsets, offsets[1:]))
        if (not pairs or offsets[0] != 0 or offsets[-1] != total or
            any(not isinstance(a, int) or not isinstance(b, int) or
                not 0 < b - a <= maximum for a, b in pairs)):
            raise ValueError("invalid sequence offsets or maximum length")
        return pairs

    left = bounds(cu_seqlens_q, len(q), max_seqlen_q)
    right = bounds(cu_seqlens_k, len(k), max_seqlen_k)
    if len(left) != len(right):
        raise ValueError("query and KV batches must contain the same number of sequences")
    outputs = []
    for (a, b), (c, d) in zip(left, right):
        inputs = [t[i:j].transpose(0, 1).unsqueeze(0)
                  for t, i, j in ((q,a,b),(k,c,d),(v,c,d))]
        out = attention(*inputs, causal=causal, backend=backend, scale=scale)
        outputs.append(out.squeeze(0).transpose(0,1))
    return torch.cat(outputs)
