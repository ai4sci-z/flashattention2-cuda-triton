import os
from functools import lru_cache
from pathlib import Path

from torch.utils.cpp_extension import load


@lru_cache(maxsize=1)
def _extension():
    project = Path(__file__).resolve().parents[2]
    build = project / "build" / "cuda"
    build.mkdir(parents=True, exist_ok=True)
    return load(name="project2_round6_cuda", sources=[
        str(project / "csrc" / name) for name in ("bindings.cpp", "attention.cu")
    ], build_directory=str(build), extra_cuda_cflags=["-O3", "-lineinfo", "-arch=sm_120"])


def forward(*args):
    return _extension().precise_forward(*args)


def backward(*args):
    return _extension().backward(*args)
