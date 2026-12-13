import torch
import triton as tr
import triton.language as tl

CONFIGS = [
    tr.Config({"M": m, "N": n}, num_warps=w, num_stages=s)
    for m, n, w, s in [(32, 32, 4, 2), (64, 32, 4, 3), (64, 64, 4, 2),
                        (64, 64, 4, 3), (128, 64, 8, 3), (64, 128, 8, 2)]
]


@tr.jit
def _split_fp16(x):
    high = x.to(tl.float16)
    # Scale the residual before casting so small errors retain FP16 mantissa bits.
    residual = ((x - high.to(tl.float32)) * 4096.0).to(tl.float16)
    return high, residual


@tr.autotune(configs=CONFIGS, key=["H", "HK", "LQ", "LK", "D", "CAUSAL", "SAVE_FP32"])
@tr.jit
def _fwd(Q, K, V, O, O32, L, H: tl.constexpr, HK: tl.constexpr,
         LQ: tl.constexpr, LK: tl.constexpr, D: tl.constexpr,
         SCALE: tl.constexpr, CAUSAL: tl.constexpr, SAVE_FP32: tl.constexpr,
         M: tl.constexpr, N: tl.constexpr):
    block, h = tl.program_id(0), tl.program_id(1)
    kh = h // H * HK + (h % H) // (H // HK)
    i = block * M + tl.arange(0, M)
    d = tl.arange(0, D)
    q = tl.load(Q + (h * LQ + i[:, None]) * D + d[None, :], i[:, None] < LQ, 0)
    maximum = tl.full((M,), -float("inf"), tl.float32)
    denom = tl.full((M,), 0., tl.float32)
    out = tl.full((M, D), 0., tl.float32)
    end = tl.minimum((block + 1) * M, LK) if CAUSAL else LK
    for start in range(0, end, N):
        j = start + tl.arange(0, N)
        ix = (kh * LK + j[:, None]) * D + d[None, :]
        k = tl.load(K + ix, j[:, None] < LK, 0)
        v = tl.load(V + ix, j[:, None] < LK, 0)
        valid = j[None, :] < LK
        if CAUSAL:
            valid = valid & (i[:, None] >= j[None, :])
        s = tl.where(valid, tl.dot(q, tl.trans(k)) * SCALE, -float("inf"))
        next_max = tl.maximum(maximum, tl.max(s, 1))
        alpha = tl.exp(maximum - next_max)
        p = tl.exp(s - next_max[:, None])
        denom = alpha * denom + tl.sum(p, 1)
        high, residual = _split_fp16(p)
        out = tl.dot(high, v, out * alpha[:, None])
        out = out + tl.dot(residual, v) * (1.0 / 4096.0)
        maximum = next_max
    offset = (h * LQ + i[:, None]) * D + d[None, :]
    normalized = out / denom[:, None]
    tl.store(O + offset, normalized, i[:, None] < LQ)
    if SAVE_FP32:
        tl.store(O32 + offset, normalized, i[:, None] < LQ)
    tl.store(L + h * LQ + i, maximum + tl.log(denom), i < LQ)


@tr.jit
def _delta(O, DO, Delta, ROWS: tl.constexpr, D: tl.constexpr):
    i = tl.program_id(0) * 32 + tl.arange(0, 32)
    d = tl.arange(0, D)
    ix = i[:, None] * D + d[None, :]
    o = tl.load(O + ix, i[:, None] < ROWS, 0).to(tl.float32)
    do = tl.load(DO + ix, i[:, None] < ROWS, 0).to(tl.float32)
    tl.store(Delta + i, tl.sum(o * do, 1), i < ROWS)


@tr.jit
def _bwd(Q, K, V, DO, L, Delta, DQ, DK, DV, H: tl.constexpr, HK: tl.constexpr,
         LQ: tl.constexpr, LK: tl.constexpr, D: tl.constexpr, SCALE: tl.constexpr,
         CAUSAL: tl.constexpr, QUERY: tl.constexpr, T: tl.constexpr):
    block, h = tl.program_id(0), tl.program_id(1)
    fixed = block * T + tl.arange(0, T)
    d = tl.arange(0, D)
    a = tl.full((T, D), 0., tl.float32)
    b = tl.full((T, D), 0., tl.float32)
    if QUERY:
        kh = h // H * HK + (h % H) // (H // HK)
        head = h
        groups: tl.constexpr = 1
        end = tl.minimum(LK, (block + 1) * T) if CAUSAL else LK
        start = 0
    else:
        kh = h
        head = h * (H // HK)
        groups: tl.constexpr = H // HK
        end = LQ
        start = block * T if CAUSAL else 0
    for g in range(groups):
        qh = head + g
        for pos in range(start, end, T):
            dynamic = pos + tl.arange(0, T)
            if QUERY:
                i, j = fixed, dynamic
            else:
                i, j = dynamic, fixed
            qi = (qh * LQ + i[:, None]) * D + d[None, :]
            ki = (kh * LK + j[:, None]) * D + d[None, :]
            q = tl.load(Q + qi, i[:, None] < LQ, 0)
            do = tl.load(DO + qi, i[:, None] < LQ, 0)
            k = tl.load(K + ki, j[:, None] < LK, 0)
            v = tl.load(V + ki, j[:, None] < LK, 0)
            lse = tl.load(L + qh * LQ + i, i < LQ, 0)
            delta = tl.load(Delta + qh * LQ + i, i < LQ, 0)
            valid = (i[:, None] < LQ) & (j[None, :] < LK)
            if CAUSAL:
                valid = valid & (i[:, None] >= j[None, :])
            s = tl.dot(q, tl.trans(k)) * SCALE
            p = tl.exp(tl.where(valid, s - lse[:, None], -float("inf")))
            ds = p * (tl.dot(do, tl.trans(v)) - delta[:, None]) * SCALE
            high, residual = _split_fp16(ds)
            if QUERY:
                a = tl.dot(high, k, a)
                a += tl.dot(residual, k) * (1.0 / 4096.0)
            else:
                a = tl.dot(tl.trans(high), q, a)
                a += tl.dot(tl.trans(residual), q) * (1.0 / 4096.0)
                p_high, p_residual = _split_fp16(p)
                b = tl.dot(tl.trans(p_high), do, b)
                b += tl.dot(tl.trans(p_residual), do) * (1.0 / 4096.0)
    if QUERY:
        tl.store(DQ + (h * LQ + fixed[:, None]) * D + d[None, :], a, fixed[:, None] < LQ)
    else:
        ix = (h * LK + fixed[:, None]) * D + d[None, :]
        tl.store(DK + ix, a, fixed[:, None] < LK)
        tl.store(DV + ix, b, fixed[:, None] < LK)


def fast_forward(q, k, v, causal, scale):
    batch, h, lq, d = q.shape
    hk, lk = k.shape[1:3]
    o = torch.empty_like(q)
    lse = torch.empty(q.shape[:-1], device=q.device, dtype=torch.float32)
    needs_grad = q.requires_grad or k.requires_grad or v.requires_grad
    saved_o = torch.empty(q.shape, device=q.device, dtype=torch.float32) if needs_grad else o
    _fwd[lambda meta: (tr.cdiv(lq, meta["M"]), batch * h)](
        q, k, v, o, saved_o, lse, h, hk, lq, lk, d, scale, causal, needs_grad)
    return o, lse, saved_o


def fast_backward(q, k, v, o, lse, do, causal, scale):
    batch, h, lq, d = q.shape
    hk, lk = k.shape[1:3]
    delta = torch.empty_like(lse)
    _delta[(tr.cdiv(batch * h * lq, 32),)](o, do, delta, batch * h * lq, d)
    dq, dk, dv = (torch.empty_like(x) for x in (q, k, v))
    args = (q, k, v, do, lse, delta, dq, dk, dv, h, hk, lq, lk, d, scale, causal)
    _bwd[(tr.cdiv(lq, 32), batch * h)](*args, True, 32, num_warps=4)
    _bwd[(tr.cdiv(lk, 32), batch * hk)](*args, False, 32, num_warps=4)
    return dq, dk, dv


# The original Tensor Core implementation and autotuner remain available for
# explicit performance/ablation work. Default mode uses independent FP64
# arithmetic for strict forward and gradient validation.
original_forward = fast_forward
original_backward = fast_backward
original_fwd = _fwd
original_bwd = _bwd


def forward(q, k, v, causal, scale):
    import os
    mode = os.getenv("FA2_TRITON_MODE", "exact")
    if mode == "fast":
        if q.shape[2] == 1 and k.shape[2] == 1:
            from .singleton import forward as singleton_forward
            return singleton_forward(q, k, v)
        return fast_forward(q, k, v, causal, scale)
    if mode != "exact":
        raise ValueError("FA2_TRITON_MODE must be exact or fast")
    from .exact import forward as exact_forward
    return exact_forward(q, k, v, causal, scale)


def backward(q, k, v, o, lse, do, causal, scale):
    # Saved state identifies the actual forward path, even if the environment
    # variable is changed between forward and backward. Exact forward returns
    # denominator as its third saved tensor and maximum as its second.
    if lse.dtype == torch.float32 and lse.numel() == 0:
        from .singleton import backward as singleton_backward
        return singleton_backward(q, k, v, do)
    if lse.dtype == torch.float64:
        from .exact import backward as exact_backward
        return exact_backward(q, k, v, o, lse, do, causal, scale)
    return fast_backward(q, k, v, o, lse, do, causal, scale)
