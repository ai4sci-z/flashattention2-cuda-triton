import argparse

import torch

from fa2 import attention

parser = argparse.ArgumentParser()
parser.add_argument("backend", choices=("cuda", "triton"))
parser.add_argument("heads", type=int)
parser.add_argument("--triton-config", type=int, choices=range(6))
args = parser.parse_args()
if args.triton_config is not None and args.backend != "triton":
    parser.error("--triton-config requires the Triton backend")
torch.manual_seed(9421)
qkv = [torch.randn((1, args.heads, 4096, 128), device="cuda", dtype=torch.half)
       for _ in range(3)]
if args.triton_config is not None:
    from fa2.triton import _fwd, CONFIGS
    _fwd.configs = [CONFIGS[args.triton_config]]
for _ in range(6):
    attention(*qkv, causal=True, backend=args.backend)
torch.cuda.synchronize()
if args.backend == "triton":
    from fa2.triton import _fwd
    print(_fwd.best_config, flush=True)
torch.cuda.profiler.start()
attention(*qkv, causal=True, backend=args.backend)
torch.cuda.synchronize()
torch.cuda.profiler.stop()
