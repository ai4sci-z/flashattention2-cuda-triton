#!/usr/bin/env python3
"""Report literal relative error and the existing split tolerance independently.

This is a follow-up diagnostic, not a replacement for the frozen acceptance
tests. No GPU or third-party modules are touched by --validate-only.
"""
import argparse
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import sys


CASES = [
    dict(name="small", B=1, H=2, HK=2, N=128, D=128, amp=1., vamp=1., seed=2901),
    dict(name="tail-gqa", B=1, H=4, HK=1, N=131, D=64, amp=1., vamp=1., seed=2902),
    dict(name="amp16-small", B=1, H=4, HK=4, N=512, D=128, amp=16., vamp=1., seed=2704),
    dict(name="v32-small", B=1, H=4, HK=1, N=512, D=128, amp=1., vamp=32., seed=2705),
    dict(name="4k", B=1, H=2, HK=2, N=4096, D=128, amp=1., vamp=1., seed=2706),
    dict(name="amp16-4k", B=1, H=2, HK=2, N=4096, D=128, amp=16., vamp=1., seed=2708),
]
EDGES = [0., 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, .02, .1, 1., 10., float("inf")]


def emit(record):
    print(json.dumps(record, ensure_ascii=False, allow_nan=False), flush=True)


def finite_number(number):
    number = float(number)
    return number if math.isfinite(number) else None


def describe(actual, reference, name, examples):
    import torch
    # Half inputs are exactly representable in FP64; ratios are computed in FP64.
    actual = actual.detach().double()
    reference = reference.detach().double()
    finite = torch.isfinite(actual) & torch.isfinite(reference)
    diff = (actual - reference).abs()
    magnitude = reference.abs()
    nonzero = finite & (magnitude > 0)
    relative = torch.where(nonzero, diff / magnitude.clamp_min(1e-300), 0.)
    near = magnitude <= .02
    split_bad = finite & torch.where(near, diff > 2e-5, relative > 1e-3)
    literal_bad = nonzero & (relative >= 1e-3)
    result = dict(kind="tensor", tensor=name, count=actual.numel(),
                  nonfinite=int((~finite).sum()),
                  reference_zero_count=int((finite & (magnitude == 0)).sum()),
                  reference_zero_nonzero_actual=int((finite & (magnitude == 0) & (diff != 0)).sum()),
                  nonzero_count=int(nonzero.sum()),
                  pure_relative_ge_1e_3=int(literal_bad.sum()),
                  pure_relative_gt_1e_3=int((nonzero & (relative > 1e-3)).sum()),
                  split_violations=int(split_bad.sum()) + int((~finite).sum()),
                  max_absolute=finite_number(diff[finite].max()) if finite.any() else None,
                  max_nonzero_relative=finite_number(relative[nonzero].max()) if nonzero.any() else None,
                  relative_l2=finite_number(torch.linalg.vector_norm(diff[finite]) /
                                           torch.linalg.vector_norm(reference[finite]).clamp_min(1e-300)),
                  buckets=[])
    for lo, hi in zip(EDGES, EDGES[1:]):
        mask = nonzero & (magnitude > lo) & (magnitude <= hi)
        count = int(mask.sum())
        result["buckets"].append(dict(reference_abs_gt=lo,
                                      reference_abs_le=None if math.isinf(hi) else hi,
                                      count=count,
                                      pure_relative_ge_1e_3=int((literal_bad & mask).sum()),
                                      split_violations=int((split_bad & mask).sum()),
                                      max_relative=finite_number(relative[mask].max()) if count else None,
                                      max_absolute=finite_number(diff[mask].max()) if count else None))
    if examples:
        # Highest relative errors, including exact coordinates, are auditable.
        indices = torch.nonzero(literal_bad.flatten(), as_tuple=False).flatten()
        if indices.numel():
            top = torch.topk(relative.flatten()[indices], min(examples, indices.numel())).indices
            flat = indices[top]
            result["largest_relative_examples"] = [
                dict(flat_index=int(i), actual=float(actual.flatten()[i]),
                     reference=float(reference.flatten()[i]),
                     absolute=float(diff.flatten()[i]), relative=float(relative.flatten()[i]))
                for i in flat.cpu().tolist()
            ]
    return result


def run_case(case, backend, grads, examples):
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from torch.nn.functional import scaled_dot_product_attention as sdpa
    from fa2 import attention
    torch.manual_seed(case["seed"])
    b, h, hk, n, d = (case[k] for k in ["B", "H", "HK", "N", "D"])
    shapes = [(b, h, n, d), (b, hk, n, d), (b, hk, n, d)]
    q, k, v = [
        (torch.randn(shape, dtype=torch.float16, device="cuda") * scale)
        .contiguous().requires_grad_(grads)
        for shape, scale in zip(shapes, [case["amp"], case["amp"], case["vamp"]])
    ]
    out = attention(q, k, v, backend=backend, causal=True)
    do = torch.randn_like(out) if grads else None
    got = (out, *torch.autograd.grad(out, (q, k, v), do)) if grads else (out,)
    # Head-by-head reference avoids a full H*N*N reference workspace.
    ref_o = torch.empty_like(out)
    ref_dq = torch.empty_like(q, dtype=torch.float64) if grads else None
    ref_dk = torch.zeros_like(k, dtype=torch.float64) if grads else None
    ref_dv = torch.zeros_like(v, dtype=torch.float64) if grads else None
    for batch in range(b):
        for head in range(h):
            kvhead = head // (h // hk)
            qr = q[batch:batch+1, head:head+1].detach().double().requires_grad_(grads)
            kr = k[batch:batch+1, kvhead:kvhead+1].detach().double().requires_grad_(grads)
            vr = v[batch:batch+1, kvhead:kvhead+1].detach().double().requires_grad_(grads)
            with sdpa_kernel(SDPBackend.MATH):
                ref = sdpa(qr, kr, vr, is_causal=True).half()
            ref_o[batch:batch+1, head:head+1] = ref.detach()
            if grads:
                rq, rk, rv = torch.autograd.grad(ref, (qr, kr, vr), do[batch:batch+1, head:head+1])
                ref_dq[batch:batch+1, head:head+1] = rq
                ref_dk[batch:batch+1, kvhead:kvhead+1] += rk
                ref_dv[batch:batch+1, kvhead:kvhead+1] += rv
            del qr, kr, vr, ref
    refs = (ref_o, ref_dq.half(), ref_dk.half(), ref_dv.half()) if grads else (ref_o,)
    for name, actual, expected in zip(["O", "dQ", "dK", "dV"], got, refs):
        emit(dict(case=case["name"], **describe(actual, expected, name, examples)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["cuda", "triton"], default="cuda")
    parser.add_argument("--mode", choices=["exact", "fast"], default="exact", help="Triton mode")
    parser.add_argument("--project-root", type=Path, help="Explicit source root; added before importing fa2")
    parser.add_argument("--case", action="append", choices=[c["name"] for c in CASES])
    parser.add_argument("--grads", action="store_true", help="Training dispatch; differs from CUDA inference fast path")
    parser.add_argument("--examples", type=int, default=8)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    cases = [c for c in CASES if not args.case or c["name"] in args.case]
    if args.examples < 0:
        parser.error("--examples must be nonnegative")
    if args.validate_only:
        emit(dict(validation_passed=True, GPU_used=False, cases=cases, mode=args.mode,
                  backend=args.backend, grads=args.grads,
                  pure_relative_rule="abs(error)/abs(reference)<1e-3 for every nonzero reference",
                  split_rule="abs(ref)<=.02:abs(error)<=2e-5; otherwise relative<=1e-3"))
        return
    if args.project_root:
        sys.path.insert(0, str(args.project_root.resolve() / "src"))
    os.environ["FA2_TRITON_MODE"] = args.mode
    import torch
    impl = importlib.import_module("fa2." + args.backend)
    root = next(p for p in Path(impl.__file__).resolve().parents if (p / "src/fa2").is_dir())
    files = [p for folder in [root/"src", root/"csrc"] for p in folder.rglob("*")
             if p.is_file() and "__pycache__" not in p.parts]
    emit(dict(kind="metadata", backend=args.backend, mode=args.mode if args.backend == "triton" else None,
              project_root=str(root), module=str(impl.__file__), script=str(Path(__file__).resolve()),
              script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              sha256={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
              gpu=torch.cuda.get_device_name(0), torch=torch.__version__, grads=args.grads,
              CUDA_VISIBLE_DEVICES=os.getenv("CUDA_VISIBLE_DEVICES"),
              reference="SDPA MATH FP64; O and accumulated input gradients rounded to FP16",
              limits="Inference-only CUDA uses a different dispatch from --grads. Diagnostic only, not a timing run."))
    for case in cases:
        emit(dict(kind="case_begin", **case))
        run_case(case, args.backend, args.grads, args.examples)
        torch.cuda.synchronize()
    emit(dict(kind="complete", cases=len(cases), GPU_used=True))


if __name__ == "__main__":
    main()
