import argparse
import hashlib
import importlib
from pathlib import Path
import json
import os
import statistics
import time
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.functional import scaled_dot_product_attention as sdpa
from fa2 import attention


def naive(q, k, v, causal):
    scores = (q @ k.transpose(-1, -2)) * (q.shape[-1] ** -0.5)
    if causal:
        mask = torch.ones(scores.shape[-2:], dtype=torch.bool, device=q.device).tril_()
        scores = scores.masked_fill(~mask, -torch.inf)
    return scores.softmax(-1) @ v


def measure(fn, inputs, backward, count, graph_replays, warmup_ms=0):
    q, k, v = inputs
    grad = torch.randn_like(q)
    def step():
        out = fn(q, k, v)
        if backward:
            torch.autograd.grad(out, inputs, grad)

    for _ in range(6):
        step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    step()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - base
    run = step
    if graph_replays > 1:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            step()
        run = graph.replay
        for _ in range(6):
            run()
        torch.cuda.synchronize()
    if warmup_ms:
        deadline = time.monotonic() + warmup_ms / 1000
        while time.monotonic() < deadline:
            for _ in range(16):
                run()
            torch.cuda.synchronize()
    pairs = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
             for _ in range(count)]
    for start, finish in pairs:
        start.record()
        for _ in range(graph_replays):
            run()
        finish.record()
    torch.cuda.synchronize()
    times = [start.elapsed_time(finish) / graph_replays for start, finish in pairs]
    return {"median_ms": statistics.median(times),
            "cv": statistics.stdev(times) / statistics.mean(times),
            "peak_extra_mib": peak / 2**20, "samples_ms": times}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--backends", nargs="+", default=["cuda", "triton", "naive", "torch-flash", "dao-fa2"])
    p.add_argument("--length", type=int, default=4096)
    p.add_argument("--heads", type=int, default=32)
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--repeats", type=int, default=31)
    p.add_argument("--causal", action="store_true")
    p.add_argument("--graph-replays", type=int, default=1,
                   help="CUDA graph replays per sample; 1 measures eager execution")
    p.add_argument("--warmup-ms", type=int, default=0)
    p.add_argument("--modes", nargs="+", choices=("fwd", "fwd+bwd"), default=["fwd", "fwd+bwd"])
    args = p.parse_args()
    if args.repeats < 2 or args.graph_replays < 1:
        p.error("requires at least two samples and one replay")
    official_path = Path(__file__).resolve().parents[1] / "build" / "dao-fa2"
    if official_path.is_dir():
        import sys
        sys.path.insert(0, str(official_path))
    from fa2.cuda import _extension
    extension = _extension() if "cuda" in args.backends else None
    implementation = importlib.import_module("fa2.cuda" if "cuda" in args.backends else "fa2.triton")
    imported_module = Path(implementation.__file__).resolve()
    project = next(p for p in imported_module.parents if (p / "src/fa2").is_dir())
    source_files = [p for folder in ("src", "csrc") for p in (project / folder).rglob("*")
                    if p.is_file() and "__pycache__" not in p.parts]
    provenance = {"implementation_root": str(project), "imported_module": str(imported_module),
                  "source_sha256": {str(p.relative_to(project)): hashlib.sha256(p.read_bytes()).hexdigest()
                                  for p in source_files},
                  "cuda_extension": str(extension.__file__) if extension else None,
                  "cuda_extension_sha256": hashlib.sha256(Path(extension.__file__).read_bytes()).hexdigest() if extension else None,
                  "triton_mode": os.getenv("FA2_TRITON_MODE", "exact")}
    if "dao-fa2" in args.backends:
        official_module = importlib.import_module("flash_attn")
        provenance["official_module"] = str(Path(official_module.__file__).resolve())
        provenance["official_version"] = official_module.__version__
    torch.manual_seed(9421)
    print(json.dumps({"GPU": torch.cuda.get_device_name(0), "torch": torch.__version__,
                      "dtype": "fp16", "batch": 1, "cuda_variant": "automatic spec-fp16 / fp64 fallback", "provenance": provenance, **vars(args)}), flush=True)
    for mode in args.modes:
        shape = (1, args.heads, args.length, args.dim)
        qkv = tuple(torch.randn(shape, dtype=torch.half, device="cuda",
                                requires_grad=mode != "fwd") for _ in range(3))
        for name in args.backends:
            def fn(q, k, v):
                if name == "naive":
                    return naive(q, k, v, args.causal)
                if name == "torch-flash":
                    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                        return sdpa(q, k, v, is_causal=args.causal)
                if name == "dao-fa2":
                    from flash_attn import flash_attn_func
                    return flash_attn_func(*(t.transpose(1,2) for t in (q,k,v)),
                                           causal=args.causal).transpose(1,2)
                return attention(q,k,v,backend=name,causal=args.causal)
            try:
                result = measure(fn, qkv, mode != "fwd", args.repeats, args.graph_replays, args.warmup_ms)
            except (RuntimeError, ImportError) as exc:
                if name == "dao-fa2":
                    raise RuntimeError("Required Dao FA2 comparator unavailable") from exc
                if name not in {"torch-flash", "dao-fa2"}:
                    raise
                result = {"unavailable": str(exc)}
            if name == "triton":
                from fa2.triton import _fwd
                config = getattr(_fwd, "best_config", None)
                result["triton_mode"] = os.getenv("FA2_TRITON_MODE", "exact")
                if config is not None:
                    result["autotune"] = {**config.kwargs, "num_warps": config.num_warps,
                                          "num_stages": config.num_stages}
            print(json.dumps({"mode": mode, "backend": name, **result}), flush=True)
