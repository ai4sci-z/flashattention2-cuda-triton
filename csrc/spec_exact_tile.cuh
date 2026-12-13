#pragma once
#include <cuda_fp16.h>
#include <math_constants.h>
// Same physical grid/Order4 mapping as the immutable speculative first pass.
namespace spec_exact {
using half_t = __half;
__device__ double score(const half_t* q, const half_t* k, int d, double scale) {
    if (scale == 0.0) return 0.0;
    double value = 0.0;
    for (int x = 0; x < d; ++x)
        value = fma((double)__half2float(q[x]), (double)__half2float(k[x]), value);
    return value * scale;
}

template<int D>
__global__ void forward_tiles(const half_t* q, const half_t* k, const half_t* v,
                             half_t* output, int h, int hk, int nq, int nk,
                             bool causal, double scale, const unsigned char* flags) {
    const int linear = blockIdx.y * gridDim.x + blockIdx.x;
    if (!flags[linear]) return;
    const int heads = gridDim.y;
    const int head = linear % heads, qblock = gridDim.x - 1 - linear / heads;
    const int lane = threadIdx.x;
    for (int row = qblock * 64; row < min(nq, (qblock + 1) * 64); ++row) {
    const half_t* q_base = q;
    const half_t* k_base = k;
    const half_t* v_base = v;
    const int kh = head / h * hk + (head % h) / (h / hk);
    q += (head * nq + row) * D;
    k += kh * nk * D;
    v += kh * nk * D;
    __shared__ double scores[128], tile_max[128], tile_sum[128], running_max, running_sum;
    double accum[D / 128 + (D % 128 != 0)] = {};
    if (!lane) { running_max = -CUDART_INF; running_sum = 0.0; }
    __syncthreads();
    const int end = causal ? min(nk, row + 1) : nk;
    for (int base = 0; base < end; base += 128) {
        const int key = base + lane;
        const double z = key < end ? score(q, k + key * D, D, scale) : -CUDART_INF;
        scores[lane] = z;
        tile_max[lane] = z;
        __syncthreads();
        for (int stride = 64; stride; stride >>= 1) {
            if (lane < stride) tile_max[lane] = fmax(tile_max[lane], tile_max[lane + stride]);
            __syncthreads();
        }
        const double old_max = running_max;
        const double next_max = fmax(old_max, tile_max[0]);
        const double alpha = exp(old_max - next_max);
        const double weight = key < end ? exp(z - next_max) : 0.0;
        tile_sum[lane] = weight;
        scores[lane] = weight;
        __syncthreads();
        for (int stride = 64; stride; stride >>= 1) {
            if (lane < stride) tile_sum[lane] += tile_sum[lane + stride];
            __syncthreads();
        }
        for (int x = lane, ix = 0; x < D; x += 128, ++ix) {
            double value = accum[ix] * alpha;
            for (int j = 0; j < min(128, end - base); ++j)
                value = fma(scores[j],
                            (double)__half2float(v[(base + j) * D + x]), value);
            accum[ix] = value;
        }
        // Every thread has read the prior running statistics before replacement.
        __syncthreads();
        if (!lane) {
            running_sum = running_sum * alpha + tile_sum[0];
            running_max = next_max;
        }
        __syncthreads();
    }
    for (int x = lane, ix = 0; x < D; x += 128, ++ix)
        output[(head * nq + row) * D + x] = __double2half(accum[ix] / running_sum);

    __syncthreads();
    q = q_base; k = k_base; v = v_base;
    }

}
} // namespace spec_exact
