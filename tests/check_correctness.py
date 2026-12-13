import argparse
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.functional import scaled_dot_product_attention as sdpa
from fa2 import attention, attention_varlen


def compare(out, ref, inputs, case, rtol, near_zero_atol):
    grad = torch.randn_like(out)
    got = (out, *torch.autograd.grad(out, inputs, grad))
    want = (ref, *torch.autograd.grad(ref, inputs, grad))
    failures = 0
    print(case, flush=True)
    for name, actual, expected in zip(("O", "dQ", "dK", "dV"), got, want):
        diff = (actual.float() - expected.float()).abs()
        magnitude = expected.float().abs()
        near = magnitude <= near_zero_atol / rtol
        near_errors = diff[near]
        relative_errors = diff[~near] / magnitude[~near]
        near_failures = torch.count_nonzero(near_errors > near_zero_atol).item()
        relative_failures = torch.count_nonzero(relative_errors > rtol).item()
        failures += near_failures + relative_failures
        relative_l2 = (diff.norm() / magnitude.norm().clamp_min(
            2e-6 * expected.numel() ** 0.5 / rtol
        )).item()
        max_absolute = diff.max().item()
        max_near = near_errors.max().item() if near_errors.numel() else 0.
        max_relative = relative_errors.max().item() if relative_errors.numel() else 0.
        print(
            f"  {name} L2={relative_l2:.6g} abs_max={max_absolute:.6g} "
            f"near_abs_max={max_near:.6g} near_failures={near_failures}/{near_errors.numel()} "
            f"far_rel_max={max_relative:.6g} far_failures={relative_failures}/{relative_errors.numel()}",
            flush=True,
        )
        assert relative_l2 < rtol, (case, name, relative_l2)
        torch.testing.assert_close(actual, expected, atol=3e-3, rtol=3e-3)
    return failures


def tensors(shapes):
    return tuple(torch.randn(shape, dtype=torch.float16, device="cuda", requires_grad=True)
                 for shape in shapes)


def reference(q,k,v,causal,scale):
    with sdpa_kernel(SDPBackend.MATH):
        g = q.shape[-3] // k.shape[-3]
        return sdpa(q.double(), k.double().repeat_interleave(g, dim=-3),
                    v.double().repeat_interleave(g, dim=-3), is_causal=causal,
                    scale=scale).to(q.dtype)


def run(backend, rtol, near_zero_atol):
    print(
        f"SDPA MATH FP64 reference rounded to FP16. Near-zero |ref| <= {near_zero_atol / rtol:g} "
        f"uses absolute tolerance {near_zero_atol:g}. Other elements use relative tolerance {rtol:g}.",
        flush=True,
    )
    failures = 0
    torch.manual_seed(41)
    for b,h,hk,n,m,d,c,scale in [(1,2,2,17,17,32,False,None),
        (2,8,2,131,131,64,True,None),(2,4,1,67,91,128,False,.07),
        (1,4,4,257,257,128,True,None),(1,2,1,1,1,32,True,None),
        (1,4,2,4096,4096,128,True,None)]:
        q,k,v = inputs = tensors([(b,h,n,d),(b,hk,m,d),(b,hk,m,d)])
        failures += compare(
            attention(*inputs,causal=c,backend=backend,scale=scale),
            reference(*inputs,c,scale), inputs, (b,h,hk,n,m,d,c), rtol, near_zero_atol,
        )
    q,k,v = inputs = tensors([(95,8,64),(95,2,64),(95,2,64)])
    bounds = [0,3,37,95]
    out = attention_varlen(*inputs,cu_seqlens_q=bounds,cu_seqlens_k=bounds,
                           max_seqlen_q=58,max_seqlen_k=58,causal=True,backend=backend)
    ref = torch.cat([reference(*(t[a:b].transpose(0,1) for t in inputs),True,None)
                     .transpose(0,1) for a,b in zip(bounds,bounds[1:])])
    failures += compare(out, ref, inputs, "packed causal GQA", rtol, near_zero_atol)
    print(f"Elementwise tolerance violations: {failures}", flush=True)
    return failures


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("backend",choices=["cuda","triton"])
    parser.add_argument("--near-zero-atol", type=float, default=2e-5)
    parser.add_argument("--strict", action="store_true", help="fail on any elementwise violation")
    args = parser.parse_args()
    if not 0 < args.near_zero_atol < float("inf"):
        parser.error("--near-zero-atol must be positive and finite")
    failures = run(args.backend, 1e-3, args.near_zero_atol)
    if args.strict and failures:
        raise SystemExit(1)
