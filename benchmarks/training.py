"""Measure one backend's training forward and forward+backward separately.

Source/protocol attribution is emitted before CUDA-event measurements. Peak
memory is sampled in a separate call before finite-check temporaries exist.
"""
import argparse
import gc
import hashlib
import importlib
import json
import os
from pathlib import Path
import statistics

import torch
from fa2 import attention

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--backend", choices=("cuda", "triton"), required=True)
parser.add_argument("--length", type=int, default=4096)
parser.add_argument("--heads", type=int, default=32)
parser.add_argument("--repeats", type=int, default=5)
args = parser.parse_args()
if min(args.length, args.heads) < 1 or args.repeats < 2:
    parser.error("positive shape dimensions and at least two samples required")
impl = importlib.import_module("fa2." + args.backend)
entry = Path(impl.__file__).resolve()
root = next(p for p in entry.parents if (p / "src/fa2").is_dir())
files = [p for folder in ("src", "csrc") for p in (root / folder).rglob("*")
         if p.is_file() and "__pycache__" not in p.parts]
ext = impl._extension() if args.backend == "cuda" else None
print(json.dumps({
    "kind": "metadata", "args": vars(args), "root": str(root),
    "source_sha256": {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in files},
    "binary_sha256": hashlib.sha256(Path(ext.__file__).read_bytes()).hexdigest() if ext else None,
    "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    "GPU": torch.cuda.get_device_name(0), "CUDA_VISIBLE_DEVICES": os.getenv("CUDA_VISIBLE_DEVICES"),
    "triton_mode": os.getenv("FA2_TRITON_MODE", "exact"), "seed": 9421,
    "shape": [1, args.heads, args.length, 128],
    "protocol": "2 warmups; eager CUDA-event medians; memory from separate execution, before finite checks"
}), flush=True)
torch.manual_seed(9421)
qkv = tuple(torch.randn(1, args.heads, args.length, 128, device="cuda",
                        dtype=torch.float16, requires_grad=True) for _ in range(3))
do = torch.randn_like(qkv[0])
for mode in ("training-forward", "fwd+bwd"):
    def step():
        out = attention(*qkv, backend=args.backend, causal=True)
        return (out, *torch.autograd.grad(out, qkv, do)) if mode == "fwd+bwd" else (out,)
    for _ in range(2):
        result = step()
        del result
    torch.cuda.synchronize()
    gc.collect()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    result = step()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - base
    del result
    times = []
    for _ in range(args.repeats):
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        begin.record()
        result = step()
        end.record()
        end.synchronize()
        times.append(begin.elapsed_time(end))
        del result
    result = step()
    finite = all(bool(x.isfinite().all()) for x in result)
    del result
    print(json.dumps({
        "kind": "measurement", "mode": mode, "median_ms": statistics.median(times),
        "cv": statistics.stdev(times) / statistics.mean(times), "samples_ms": times,
        "peak_extra_mib": peak / 2**20, "finite": finite
    }), flush=True)
