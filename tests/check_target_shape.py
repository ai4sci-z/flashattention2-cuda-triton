"""Strict numerical check of the exact 4K performance configuration.

The implementation receives the complete 32-head tensor. Only the independent
SDPA MATH FP64 reference is evaluated one head at a time to bound its memory.
"""

import argparse
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import subprocess

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.functional import scaled_dot_product_attention as sdpa

from fa2 import attention


RTOL = 1e-3
ATOL = 2e-5
SHAPE = (1, 32, 4096, 128)


def source_digest(backend):
    """Hash inputs beside the imported backend, including isolated experiments."""
    module = importlib.import_module("fa2." + backend)
    entry = Path(module.__file__).resolve()
    # CUDA has src/fa2/cuda.py; Triton has src/fa2/triton/__init__.py.
    package = entry.parent if backend == "cuda" else entry.parent.parent
    root = package.parent.parent
    paths = [package / "__init__.py", entry]
    if backend == "cuda":
        paths.extend(sorted((root / "csrc").glob("*")))
    else:
        paths.extend(sorted(entry.parent.rglob("*.py")))
    return {
        "root": str(root),
        "imported_module": str(entry),
        "sha256": {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
                   for path in dict.fromkeys(paths) if path.is_file()},
    }


def loaded_artifact_digest(backend):
    """Record the extension actually used; this does not launch a GPU kernel."""
    if backend != "cuda":
        return {}
    module = importlib.import_module("fa2.cuda")
    extension = module._extension()
    binary = Path(extension.__file__).resolve()
    paths = [binary, binary.parent / "build.ninja"]
    return {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in paths if path.is_file()}


def errors(actual, expected):
    actual, expected = actual.float(), expected.float()
    diff = (actual - expected).abs()
    magnitude = expected.abs()
    near = magnitude <= ATOL / RTOL
    far = ~near
    nonfinite = ~(torch.isfinite(actual) & torch.isfinite(expected))
    near_fail = near & ((diff > ATOL) | nonfinite)
    far_fail = far & ((diff > RTOL * magnitude) | nonfinite)
    return {
        "near_count": int(near.sum()), "far_count": int(far.sum()),
        "near_failures": int(near_fail.sum()), "far_failures": int(far_fail.sum()),
        "nonfinite": int(nonfinite.sum()),
        "abs_max": float(diff.max()),
        "near_abs_max": float(diff[near].max()) if bool(near.any()) else 0.0,
        "far_rel_max": float((diff[far] / magnitude[far]).max()) if bool(far.any()) else 0.0,
        "squared_error": float((actual.double() - expected.double()).square().sum()),
        "squared_reference": float(expected.double().square().sum()),
    }


def run(backend, seed):
    torch.manual_seed(seed)
    inputs = tuple(torch.randn(SHAPE, device="cuda", dtype=torch.float16,
                               requires_grad=True) for _ in range(3))
    do = torch.randn_like(inputs[0])
    out = attention(*inputs, causal=True, backend=backend)
    gradients = torch.autograd.grad(out, inputs, do)
    with torch.no_grad():
        inference_out = attention(*(t.detach() for t in inputs), causal=True, backend=backend)
    actual = (out.detach(), *gradients, inference_out)
    names = ("O", "dQ", "dK", "dV", "O_inference")
    totals = {name: {"near_count": 0, "far_count": 0, "near_failures": 0,
                     "far_failures": 0, "nonfinite": 0, "abs_max": 0.0,
                     "near_abs_max": 0.0, "far_rel_max": 0.0,
                     "squared_error": 0.0, "squared_reference": 0.0} for name in names}
    for head in range(SHAPE[1]):
        reference_inputs = tuple(t[:, head:head+1].detach().requires_grad_(True) for t in inputs)
        with sdpa_kernel(SDPBackend.MATH):
            reference_out = sdpa(*(t.double() for t in reference_inputs), is_causal=True).half()
        reference_gradients = torch.autograd.grad(reference_out, reference_inputs, do[:, head:head+1])
        expected = (reference_out.detach(), *reference_gradients, reference_out.detach())
        for name, got, want in zip(names, actual, expected):
            stats = errors(got[:, head:head+1], want)
            print(json.dumps({"head": head, "tensor": name, **stats}), flush=True)
            for key, value in stats.items():
                if key.endswith("_max"):
                    totals[name][key] = max(totals[name][key], value)
                else:
                    totals[name][key] += value
        del reference_out, reference_gradients, reference_inputs, expected
    violations = 0
    for name, stats in totals.items():
        violations += stats["near_failures"] + stats["far_failures"]
        stats["relative_l2"] = math.sqrt(stats["squared_error"] / max(stats["squared_reference"], 1e-300))
        print(json.dumps({"summary": name, **stats}), flush=True)
    print(json.dumps({"elementwise_violations": violations, "passed": violations == 0}), flush=True)
    return violations


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("cuda", "triton"))
    parser.add_argument("--seed", type=int, default=9421)
    args = parser.parse_args()
    print(json.dumps({"shape": SHAPE, "causal": True, "dtype": "fp16", "seed": args.seed,
                      "backend": args.backend, "variant": os.getenv("FA2_CUDA_VARIANT", "swizzle"),
                      "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
                      "rtol": RTOL, "near_zero_atol": ATOL, "threshold": ATOL / RTOL,
                      "reference": "SDPA MATH FP64, output and input gradients rounded to FP16",
                      "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                      "source_provenance": source_digest(args.backend),
                      "runtime_selectors": {key: value for key, value in sorted(os.environ.items())
                                            if key.startswith(("FA2_", "P2_"))},
                      "cuda_visible_devices": os.getenv("CUDA_VISIBLE_DEVICES")}), flush=True)
    violations = run(args.backend, args.seed)
    print(json.dumps({"loaded_artifact_sha256": loaded_artifact_digest(args.backend)}), flush=True)
    raise SystemExit(1 if violations else 0)
