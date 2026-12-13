# FlashAttention-2: CUDA and Triton

A PyTorch extension with CUDA and Triton implementations of tiled scaled dot product attention on NVIDIA GPUs. Both backends compute softmax while streaming key and value tiles, without storing a full attention score matrix.

This tag contains the CUDA fast path used for the archived Blackwell benchmarks. See [reproduction](docs/reproduce.md) for the locked environment, timing commands, and numerical checks.
