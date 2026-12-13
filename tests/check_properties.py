#!/usr/bin/env python3
"""Mathematical property checks for the independent Project2 attention API.

This suite is additive: it does not replace the SDPA acceptance tests. Run it
under an assigned single-GPU lock. --validate-only imports no torch/CUDA modules.
"""
import argparse
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import sys

PROPERTIES = [
    "single-token", "zero-scale", "kv-permutation", "gqa-head-permutation",
    "causal-prefix", "value-scaling", "qk-reciprocal", "layout", "stream",
]


def emit(value):
    print(json.dumps(value, ensure_ascii=False, allow_nan=False), flush=True)


def number(value):
    value = float(value)
    return value if math.isfinite(value) else None


class Checks:
    def __init__(self, args):
        self.args = args
        self.checks = 0
        self.failed = 0
        self.violations = 0
        self.property = None
        self.repeat = None

    def check(self, name, actual, expected, *, exact=False, atol=None, rtol=None):
        import torch
        actual, expected = actual.detach().double(), expected.detach().double()
        if actual.shape != expected.shape:
            raise AssertionError((name, tuple(actual.shape), tuple(expected.shape)))
        finite = torch.isfinite(actual) & torch.isfinite(expected)
        diff = (actual - expected).abs()
        mag = expected.abs()
        atol = self.args.atol if atol is None else atol
        rtol = self.args.rtol if rtol is None else rtol
        threshold = atol / rtol
        relative = diff / mag.clamp_min(1e-300)
        if exact:
            bad = (~finite) | (diff != 0)
        else:
            bad = (~finite) | torch.where(mag <= threshold, diff > atol, relative > rtol)
        failures = int(bad.sum())
        self.checks += 1
        self.failed += failures > 0
        self.violations += failures
        nz = finite & (mag > 0)
        emit(dict(kind="measurement", property=self.property, repeat=self.repeat,
                  name=name, shape=list(actual.shape), count=actual.numel(),
                  exact=exact, near_zero_threshold=threshold,
                  near_absolute_tolerance=0.0 if exact else atol,
                  far_relative_tolerance=0.0 if exact else rtol,
                  nonfinite=int((~finite).sum()), violations=failures,
                  max_absolute=number(diff[finite].max()) if bool(finite.any()) else None,
                  max_nonzero_relative=number(relative[nz].max()) if bool(nz.any()) else None,
                  relative_l2=number(torch.linalg.vector_norm(diff[finite]) /
                                     torch.linalg.vector_norm(expected[finite]).clamp_min(1e-300)),
                  pure_relative_ge_1e_3=int(((relative >= 1e-3) & nz).sum()),
                  passed=failures == 0))


def random_tensor(shape, *, quantized=False):
    import torch
    if quantized:
        return torch.randint(-16, 17, shape, device="cuda").half() * (1 / 16)
    return torch.randn(shape, device="cuda", dtype=torch.float16)


def inputs(b=1, h=4, hk=2, nq=65, nk=None, d=64, quantized=False):
    nk = nq if nk is None else nk
    return tuple(random_tensor(shape, quantized=quantized) for shape in
                 [(b, h, nq, d), (b, hk, nk, d), (b, hk, nk, d)])


def run(qkv, args, *, causal=False, scale=None, do=None):
    import torch
    from fa2 import attention
    needs_grad = do is not None
    leaves = tuple(x.detach().requires_grad_(needs_grad) for x in qkv)
    o = attention(*leaves, backend=args.backend, causal=causal, scale=scale)
    if not needs_grad:
        return (o.detach(),)
    gradients = torch.autograd.grad(o, leaves, do)
    return (o.detach(), *(x.detach() for x in gradients))


def compare_tuple(checks, label, actual, expected, *, exact=False):
    for name, a, e in zip(["O", "dQ", "dK", "dV"], actual, expected):
        checks.check(label + "/" + name, a, e, exact=exact)


def single_token(args, checks):
    import torch
    qkv = inputs(b=2, h=4, hk=2, nq=1, d=128)
    q, k, v = qkv
    do = random_tensor(q.shape)
    expected_o = v.repeat_interleave(2, dim=1)
    expected_dv = do.double().reshape(2, 2, 2, 1, 128).sum(2).half()
    want = (expected_o, torch.zeros_like(q), torch.zeros_like(k), expected_dv)
    for causal in [False, True]:
        for scale in [None, 0.0, -0.25]:
            got = run(qkv, args, causal=causal, scale=scale, do=do)
            compare_tuple(checks, f"causal{causal}-scale{scale}", got, want, exact=True)


def zero_scale(args, checks):
    import torch
    for causal in [False, True]:
        qkv = inputs(b=2, h=4, hk=2, nq=17, nk=17 if causal else 23, d=64)
        q, k, v = qkv
        do = random_tensor(q.shape)
        b, h, nq, d = q.shape
        hk, nk = k.shape[1:3]
        if causal:
            weights = torch.arange(1, nq + 1, device="cuda", dtype=torch.float64)
            prefix = v.double().cumsum(2) / weights[None, None, :, None]
            o = prefix.repeat_interleave(h // hk, dim=1).half()
            weighted = do.double() / weights[None, None, :, None]
            dv_qheads = weighted.flip(2).cumsum(2).flip(2)
        else:
            o = v.double().mean(2, keepdim=True).repeat_interleave(h // hk, dim=1)
            o = o.expand(b, h, nq, d).half()
            dv_qheads = do.double().sum(2, keepdim=True).expand(b, h, nk, d) / nk
        dv = dv_qheads.reshape(b, hk, h // hk, nk, d).sum(2).half()
        got = run(qkv, args, causal=causal, scale=0.0, do=do)
        checks.check(f"causal{causal}/O", got[0], o)
        checks.check(f"causal{causal}/dQ", got[1], torch.zeros_like(q), exact=True)
        checks.check(f"causal{causal}/dK", got[2], torch.zeros_like(k), exact=True)
        checks.check(f"causal{causal}/dV", got[3], dv)


def kv_permutation(args, checks):
    import torch
    qkv = inputs(b=2, h=4, hk=2, nq=29, nk=37, d=64)
    q, k, v = qkv
    do = random_tensor(q.shape)
    perm = torch.randperm(k.shape[2], device="cuda")
    inv = torch.argsort(perm)
    for grad in [False, True]:
        first = run(qkv, args, do=do if grad else None)
        second = run((q, k[:, :, perm], v[:, :, perm]), args, do=do if grad else None)
        want = (first[0], first[1], first[2][:, :, perm], first[3][:, :, perm]) if grad else first
        compare_tuple(checks, f"grad{grad}", second, want)


def gqa_head_permutation(args, checks):
    import torch
    qkv = inputs(b=2, h=4, hk=2, nq=65, d=64)
    q, k, v = qkv
    do = random_tensor(q.shape)
    for name, qp, kp in [("groups", [2, 3, 0, 1], [1, 0]),
                         ("within-group", [1, 0, 3, 2], [0, 1])]:
        for grad in [False, True]:
            first = run(qkv, args, causal=True, do=do if grad else None)
            second = run((q[:, qp], k[:, kp], v[:, kp]), args,
                         causal=True, do=do[:, qp] if grad else None)
            want = (first[0][:, qp], first[1][:, qp], first[2][:, kp], first[3][:, kp]) if grad else (first[0][:, qp],)
            compare_tuple(checks, f"{name}/grad{grad}", second, want)


def causal_prefix(args, checks):
    import torch
    # N128/D128 inference exercises the automatic CUDA Tensor Core fast path.
    qkv = inputs(h=4, hk=2, nq=128, d=128)
    cut = 41
    changed = tuple(x.clone() for x in qkv)
    for x in changed:
        x[:, :, cut:] = random_tensor(x[:, :, cut:].shape) * 4
    do = random_tensor(qkv[0].shape)
    do[:, :, cut:] = 0
    for grad in [False, True]:
        first = run(qkv, args, causal=True, do=do if grad else None)
        second = run(changed, args, causal=True, do=do if grad else None)
        checks.check(f"grad{grad}/prefix-O", second[0][:, :, :cut], first[0][:, :, :cut])
        if grad:
            for name, a, e in zip(["dQ", "dK", "dV"], second[1:], first[1:]):
                checks.check(f"grad{grad}/{name}-unchanged", a, e)
                checks.check(f"grad{grad}/{name}-future-zero", a[:, :, cut:], torch.zeros_like(a[:, :, cut:]), exact=True)


def value_scaling(args, checks):
    qkv = inputs(h=4, hk=2, nq=128, d=128, quantized=True)
    q, k, v = qkv
    do = random_tensor(q.shape, quantized=True)
    for multiplier in [2.0, -1.0]:
        for grad in [False, True]:
            first = run(qkv, args, causal=True, do=do if grad else None)
            second = run((q, k, v * multiplier), args, causal=True, do=do if grad else None)
            want = (first[0] * multiplier, first[1] * multiplier,
                    first[2] * multiplier, first[3]) if grad else (first[0] * multiplier,)
            compare_tuple(checks, f"factor{multiplier}/grad{grad}", second, want)


def qk_reciprocal(args, checks):
    qkv = inputs(h=4, hk=2, nq=128, d=128, quantized=True)
    q, k, v = qkv
    do = random_tensor(q.shape, quantized=True)
    for grad in [False, True]:
        first = run(qkv, args, causal=True, do=do if grad else None)
        second = run((q * 2, k * .5, v), args, causal=True, do=do if grad else None)
        want = (first[0], first[1] * .5, first[2] * 2, first[3]) if grad else first
        compare_tuple(checks, f"grad{grad}", second, want)


def layout(args, checks):
    import torch
    qkv = inputs(h=4, hk=2, nq=67, d=64)
    do = random_tensor(qkv[0].shape)
    def strided(x):
        # Preserve values while giving the last dimension stride 2.
        p = torch.empty((*x.shape[:-1], x.shape[-1] * 2), dtype=x.dtype, device=x.device)
        p[..., ::2] = x
        return p[..., ::2]
    def misaligned(x):
        p = torch.empty(x.numel() + 1, dtype=x.dtype, device=x.device)
        p[1:] = x.flatten()
        return p[1:].view_as(x)
    first = run(qkv, args, causal=True, do=do)
    for name, transform in [("strided", strided), ("misaligned", misaligned)]:
        changed = tuple(transform(x) for x in qkv)
        emit(dict(kind="layout", property=checks.property, name=name,
                  input_strides=[list(x.stride()) for x in changed],
                  pointer_mod16=[x.data_ptr() % 16 for x in changed],
                  upstream_stride=list(strided(do).stride())))
        second = run(changed, args, causal=True, do=strided(do))
        compare_tuple(checks, name, second, first)


def stream(args, checks):
    import torch
    qkv = inputs(h=4, hk=2, nq=128, d=128)
    do = random_tensor(qkv[0].shape)
    for grad in [False, True]:
        first = run(qkv, args, causal=True, do=do if grad else None)
        work = torch.cuda.Stream()
        work.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(work):
            second = run(qkv, args, causal=True, do=do if grad else None)
        torch.cuda.current_stream().wait_stream(work)
        compare_tuple(checks, f"grad{grad}", second, first)


FUNCTIONS = dict(zip(PROPERTIES, [single_token, zero_scale, kv_permutation,
                 gqa_head_permutation, causal_prefix, value_scaling,
                 qk_reciprocal, layout, stream]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=["cuda", "triton"], default="cuda")
    p.add_argument("--mode", choices=["exact", "fast"], default="exact")
    p.add_argument("--project-root", type=Path)
    p.add_argument("--seed", type=int, default=3011)
    p.add_argument("--case", action="append", choices=PROPERTIES)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--atol", type=float, default=2e-5)
    p.add_argument("--rtol", type=float, default=1e-3)
    p.add_argument("--validate-only", action="store_true")
    args = p.parse_args()
    if args.repeats < 1 or not 0 < args.atol < float("inf") or not 0 < args.rtol < float("inf"):
        p.error("repeats and finite tolerances must be positive")
    selected = args.case or PROPERTIES
    if args.validate_only:
        emit(dict(kind="validation", passed=True, GPU_used=False, backend=args.backend,
                  mode=args.mode, properties=selected, repeats=args.repeats,
                  mathematical_checks="analytic outputs/gradients and attention invariances; no SDPA call"))
        return
    if args.project_root:
        sys.path.insert(0, str(args.project_root.resolve() / "src"))
    os.environ["FA2_TRITON_MODE"] = args.mode
    import torch
    import fa2
    module = importlib.import_module("fa2." + args.backend)
    root = next(x for x in Path(fa2.__file__).resolve().parents if (x / "src/fa2").is_dir())
    sources = [x for folder in [root / "src", root / "csrc"] for x in folder.rglob("*")
               if x.is_file() and "__pycache__" not in x.parts]
    emit(dict(kind="metadata", backend=args.backend,
              mode=args.mode if args.backend == "triton" else None,
              project_root=str(root), imported_module=str(module.__file__),
              source_sha256={str(x.relative_to(root)):hashlib.sha256(x.read_bytes()).hexdigest() for x in sources},
              script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              torch=torch.__version__, GPU=torch.cuda.get_device_name(0),
              CUDA_VISIBLE_DEVICES=os.getenv("CUDA_VISIBLE_DEVICES"), seed=args.seed,
              properties=selected, repeats=args.repeats,
              scope="Property checks with raw errors. They do not establish universal precision, timing or higher-order autograd support."))
    checks = Checks(args)
    for repeat in range(args.repeats):
        for index, name in enumerate(selected):
            checks.repeat, checks.property = repeat, name
            torch.manual_seed(args.seed + repeat * 1000 + index)
            emit(dict(kind="property_begin", property=name, repeat=repeat))
            FUNCTIONS[name](args, checks)
            torch.cuda.synchronize()
    emit(dict(kind="summary", property_count=len(selected), repeats=args.repeats,
              tensor_measurements=checks.checks, failed_measurements=checks.failed,
              elementwise_violations=checks.violations, passed=checks.failed == 0))
    if checks.failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
