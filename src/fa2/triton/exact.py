"""FP64 tiled attention and independent recomputation backward in Triton.

No score/probability matrix of shape Nq*Nk is allocated. Each program owns one
query row (forward/delta/dQ) or one KV row (dK/dV), with T*D temporary registers.
This mode prioritizes numerical fidelity over Tensor Core throughput; the
original implementation remains in ``fast_forward`` / ``fast_backward``.
"""
import torch
import triton as tr
import triton.language as tl
from triton.language.extra.cuda import libdevice


@tr.jit
def _exact_fwd(Q, K, V, O, Maximum, Denominator,
               H: tl.constexpr, HK: tl.constexpr, LQ: tl.constexpr,
               LK: tl.constexpr, D: tl.constexpr, SCALE: tl.constexpr,
               CAUSAL: tl.constexpr, T: tl.constexpr):
    row, head = tl.program_id(0), tl.program_id(1)
    kh = (head // H) * HK + (head % H) // (H // HK)
    d = tl.arange(0, D)
    q = tl.load(Q + (head * LQ + row) * D + d).to(tl.float32)
    scale = tl.full((), SCALE, tl.float64)
    maximum = tl.full((), -float("inf"), tl.float64)
    denominator = tl.full((), 0.0, tl.float64)
    accum = tl.full((D,), 0.0, tl.float64)
    end = tl.minimum(LK, row + 1) if CAUSAL else LK
    for start in range(0, end, T):
        key = start + tl.arange(0, T)
        offsets = (kh * LK + key[:, None]) * D + d[None, :]
        k = tl.load(K + offsets, key[:, None] < end, 0).to(tl.float32)
        v = tl.load(V + offsets, key[:, None] < end, 0).to(tl.float32)
        scores = tl.sum((k.to(tl.float32) * q[None, :].to(tl.float32)).to(tl.float64), 1) * scale
        scores = tl.where(key < end, scores, -float("inf"))
        next_maximum = tl.maximum(maximum, tl.max(scores, 0))
        alpha = libdevice.exp(maximum - next_maximum)
        p = libdevice.exp(scores - next_maximum)
        denominator = denominator * alpha + tl.sum(p, 0)
        accum = accum * alpha + tl.sum(p[:, None] * v.to(tl.float64), 0)
        maximum = next_maximum
    tl.store(O + (head * LQ + row) * D + d, (accum / denominator).to(tl.float32))
    tl.store(Maximum + head * LQ + row, maximum)
    tl.store(Denominator + head * LQ + row, denominator)


@tr.jit
def _exact_delta(Q, K, V, DO, Maximum, Denominator, Delta,
                 H: tl.constexpr, HK: tl.constexpr, LQ: tl.constexpr,
                 LK: tl.constexpr, D: tl.constexpr, SCALE: tl.constexpr,
                 CAUSAL: tl.constexpr, T: tl.constexpr):
    row, head = tl.program_id(0), tl.program_id(1)
    kh = (head // H) * HK + (head % H) // (H // HK)
    d = tl.arange(0, D)
    q = tl.load(Q + (head * LQ + row) * D + d).to(tl.float32)
    do = tl.load(DO + (head * LQ + row) * D + d).to(tl.float32)
    maximum = tl.load(Maximum + head * LQ + row)
    denominator = tl.load(Denominator + head * LQ + row)
    scale = tl.full((), SCALE, tl.float64)
    delta = tl.full((), 0.0, tl.float64)
    end = tl.minimum(LK, row + 1) if CAUSAL else LK
    for start in range(0, end, T):
        key = start + tl.arange(0, T)
        offsets = (kh * LK + key[:, None]) * D + d[None, :]
        k = tl.load(K + offsets, key[:, None] < end, 0).to(tl.float32)
        v = tl.load(V + offsets, key[:, None] < end, 0).to(tl.float32)
        scores = tl.sum((k.to(tl.float32) * q[None, :].to(tl.float32)).to(tl.float64), 1) * scale
        p = libdevice.exp(tl.where(key < end, scores - maximum, -float("inf"))) / denominator
        dp = tl.sum((v.to(tl.float32) * do[None, :].to(tl.float32)).to(tl.float64), 1)
        delta += tl.sum(p * dp, 0)
    tl.store(Delta + head * LQ + row, delta)


@tr.jit
def _exact_dq_delta(Q, K, V, DO, Maximum, Denominator, Delta, DQ,
              H: tl.constexpr, HK: tl.constexpr, LQ: tl.constexpr,
              LK: tl.constexpr, D: tl.constexpr, SCALE: tl.constexpr,
              CAUSAL: tl.constexpr, T: tl.constexpr):
    row, head = tl.program_id(0), tl.program_id(1)
    kh = (head // H) * HK + (head % H) // (H // HK)
    d = tl.arange(0, D)
    q = tl.load(Q + (head * LQ + row) * D + d).to(tl.float32)
    do = tl.load(DO + (head * LQ + row) * D + d).to(tl.float32)
    maximum = tl.load(Maximum + head * LQ + row)
    denominator = tl.load(Denominator + head * LQ + row)
    scale = tl.full((), SCALE, tl.float64)
    weighted_dp_k = tl.full((D,), 0.0, tl.float64)
    weighted_k = tl.full((D,), 0.0, tl.float64)
    delta = tl.full((), 0.0, tl.float64)
    end = tl.minimum(LK, row + 1) if CAUSAL else LK
    for start in range(0, end, T):
        key = start + tl.arange(0, T)
        offsets = (kh * LK + key[:, None]) * D + d[None, :]
        k = tl.load(K + offsets, key[:, None] < end, 0).to(tl.float32)
        v = tl.load(V + offsets, key[:, None] < end, 0).to(tl.float32)
        scores = tl.sum((k.to(tl.float32) * q[None, :].to(tl.float32)).to(tl.float64), 1) * scale
        p = libdevice.exp(tl.where(key < end, scores - maximum, -float("inf"))) / denominator
        dp = tl.sum((v.to(tl.float32) * do[None, :].to(tl.float32)).to(tl.float64), 1)
        pdp = p * dp
        delta += tl.sum(pdp, 0)
        weighted_dp_k += tl.sum(pdp[:, None] * k.to(tl.float64).to(tl.float64), 0)
        weighted_k += tl.sum(p[:, None] * k.to(tl.float64), 0)
    tl.store(Delta + head * LQ + row, delta)
    tl.store(DQ + (head * LQ + row) * D + d, ((weighted_dp_k-delta*weighted_k)*scale).to(tl.float32))


@tr.jit
def _exact_dkdv(Q, K, V, DO, Maximum, Denominator, Delta, DK, DV,
                H: tl.constexpr, HK: tl.constexpr, LQ: tl.constexpr,
                LK: tl.constexpr, D: tl.constexpr, SCALE: tl.constexpr,
                CAUSAL: tl.constexpr, T: tl.constexpr):
    key, kh = tl.program_id(0), tl.program_id(1)
    ratio: tl.constexpr = H // HK
    d = tl.arange(0, D)
    k = tl.load(K + (kh * LK + key) * D + d).to(tl.float32)
    v = tl.load(V + (kh * LK + key) * D + d).to(tl.float32)
    scale = tl.full((), SCALE, tl.float64)
    dk = tl.full((D,), 0.0, tl.float64)
    dv = tl.full((D,), 0.0, tl.float64)
    start_row = key if CAUSAL else 0
    for group in range(ratio):
        # kh is flattened B*HK; preserve its batch offset when expanding
        # each KV head into its group of query heads.
        head = (kh // HK) * H + (kh % HK) * ratio + group
        for start in range(start_row, LQ, T):
            row = start + tl.arange(0, T)
            offsets = (head * LQ + row[:, None]) * D + d[None, :]
            q = tl.load(Q + offsets, row[:, None] < LQ, 0).to(tl.float32)
            do = tl.load(DO + offsets, row[:, None] < LQ, 0).to(tl.float32)
            maximum = tl.load(Maximum + head * LQ + row, row < LQ, 0)
            denominator = tl.load(Denominator + head * LQ + row, row < LQ, 1)
            delta = tl.load(Delta + head * LQ + row, row < LQ, 0)
            valid = row < LQ
            if CAUSAL:
                valid = valid & (row >= key)
            scores = tl.sum((q.to(tl.float32) * k[None, :].to(tl.float32)).to(tl.float64), 1) * scale
            p = libdevice.exp(tl.where(valid, scores - maximum, -float("inf"))) / denominator
            dp = tl.sum((do.to(tl.float32) * v[None, :].to(tl.float32)).to(tl.float64), 1)
            ds = p * (dp - delta) * scale
            dk += tl.sum(ds[:, None] * q.to(tl.float64), 0)
            dv += tl.sum(p[:, None] * do.to(tl.float64), 0)
    tl.store(DK + (kh * LK + key) * D + d, dk.to(tl.float32))
    tl.store(DV + (kh * LK + key) * D + d, dv.to(tl.float32))


def forward(q, k, v, causal, scale):
    batch, h, lq, d = q.shape
    hk, lk = k.shape[1:3]
    o = torch.empty_like(q)
    maximum = torch.empty(q.shape[:-1], device=q.device, dtype=torch.float64)
    denominator = torch.empty_like(maximum)
    _exact_fwd[(lq, batch * h)](
        q, k, v, o, maximum, denominator, h, hk, lq, lk, d,
        scale, causal, 128, num_warps=4, enable_fp_fusion=True)
    # _Attention saves result[2] as its `o` backward argument. For this mode it
    # carries denominator; maximum travels in the existing `lse` argument.
    return o, maximum, denominator


def backward(q, k, v, denominator, maximum, do, causal, scale):
    batch, h, lq, d = q.shape
    hk, lk = k.shape[1:3]
    delta = torch.empty_like(maximum)
    dq, dk, dv = (torch.empty_like(x) for x in (q, k, v))
    shared = (h, hk, lq, lk, d, scale, causal, 128)
    _exact_dq_delta[(lq, batch * h)](
        q, k, v, do, maximum, denominator, delta, dq, *shared,
        num_warps=4, enable_fp_fusion=False)
    _exact_dkdv[(lk, batch * hk)](
        q, k, v, do, maximum, denominator, delta, dk, dv, *shared,
        num_warps=4, enable_fp_fusion=True)
    return dq, dk, dv
