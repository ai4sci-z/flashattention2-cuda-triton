#pragma once

// Correctness-first fallback for nonpositive scales and amplified-QK training.
// All intermediates are row-sized or block-local; there is no N-by-N allocation.
namespace exact_attention {

// Match PyTorch FP64 -> FP32 -> FP16 storage conversion. Internal arithmetic
// remains FP64; this final double rounding is part of reference compatibility.
__device__ __forceinline__ half_t reference_half(double value) {
    return __float2half_rn(__double2float_rn(value));
}


// Finite FP16 products fit exactly in FP32 (at most 22 significant bits).
// Explicit rounded FP32 multiply prevents promotion back to slow FP64 multiply.
__device__ __forceinline__ double half_product(half_t a, half_t b) {
    return (double)__fmul_rn(__half2float(a), __half2float(b));
}


__device__ __forceinline__ double score(const half_t* q, const half_t* k, int d, double scale) {
    if (scale == 0.0) return 0.0;
    double value = 0.0;
    #pragma unroll 8
    for (int x = 0; x < d; ++x)
        value += half_product(q[x], k[x]);
    return value * scale;
}

template<int D, bool Training>
__global__ void forward_kernel(const half_t* q, const half_t* k, const half_t* v,
                               half_t* output, double* maximum, double* denominator,
                               int h, int hk, int nq, int nk, bool causal, double scale) {
    const int row = blockIdx.x, head = blockIdx.y, lane = threadIdx.x;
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
        output[(head * nq + row) * D + x] = reference_half(accum[ix] / running_sum);
    if constexpr (Training) {
        if (!lane) {
            maximum[head * nq + row] = running_max;
            denominator[head * nq + row] = running_sum;
        }
    }
}

// Recompute delta = sum_j P_ij * dP_ij directly in FP64. This avoids
// cancellation against rounded saved O and reconstructing from rounded LSE.
template<int D>
__global__ void delta_kernel(const half_t* q, const half_t* k, const half_t* v,
                             const half_t* grad, const double* maximum,
                             const double* denominator, double* delta,
                             int h, int hk, int nq, int nk, bool causal, double scale) {
    const int row = blockIdx.x, head = blockIdx.y, lane = threadIdx.x;
    const int kh = head / h * hk + (head % h) / (h / hk);
    const half_t* qi = q + (head * nq + row) * D;
    const half_t* gi = grad + (head * nq + row) * D;
    k += kh * nk * D; v += kh * nk * D;
    const double m = maximum[head * nq + row], den = denominator[head * nq + row];
    const int end = causal ? min(nk, row + 1) : nk;
    double value = 0.0;
    for (int key = lane; key < end; key += 128) {
        const double p = exp(score(qi, k + key * D, D, scale) - m) / den;
        double dp = 0.0;
        for (int x = 0; x < D; ++x)
            dp += half_product(gi[x], v[key * D + x]);
        value = fma(p, dp, value);
    }
    __shared__ double values[128];
    values[lane] = value;
    __syncthreads();
    for (int stride = 64; stride; stride >>= 1) {
        if (lane < stride) values[lane] += values[lane + stride];
        __syncthreads();
    }
    if (!lane) delta[head * nq + row] = values[0];
}


// Combine delta and dQ without materializing attention probabilities.  FP16
// scalar products are exact FP32; nonlinear and weighted arithmetic stay FP64.
template<int D>
__global__ void fused_query_kernel(const half_t* q, const half_t* k, const half_t* v,
                                  const half_t* grad, const double* maximum,
                                  const double* denominator, double* delta, half_t* dq,
                                  int h, int hk, int nq, int nk, bool causal, double scale) {
    const int row = blockIdx.x, head = blockIdx.y, lane = threadIdx.x;
    const int kh = head / h * hk + (head % h) / (h / hk);
    const half_t* qi = q + (head * nq + row) * D;
    const half_t* gi = grad + (head * nq + row) * D;
    k += kh * nk * D; v += kh * nk * D;
    const double m = maximum[head * nq + row], den = denominator[head * nq + row];
    const int end = causal ? min(nk, row + 1) : nk;
    __shared__ double probs[128], products[128], values[128];
    double first[D / 128 + (D % 128 != 0)] = {};
    double second[D / 128 + (D % 128 != 0)] = {};
    double dlocal = 0.0;
    for (int base = 0; base < end; base += 128) {
        const int key = base + lane;
        double p = 0.0, dp = 0.0;
        if (key < end) {
            p = exp(score(qi, k + key * D, D, scale) - m) / den;
            #pragma unroll 8
            for (int x = 0; x < D; ++x)
                dp += half_product(gi[x], v[key * D + x]);
            dlocal = fma(p, dp, dlocal);
        }
        probs[lane] = p; products[lane] = p * dp;
        __syncthreads();
        for (int x = lane, ix = 0; x < D; x += 128, ++ix) {
            for (int j = 0; j < min(128, end - base); ++j) {
                const double kval = (double)__half2float(k[(base+j)*D+x]);
                first[ix] = fma(products[j], kval, first[ix]);
                second[ix] = fma(probs[j], kval, second[ix]);
            }
        }
        __syncthreads();
    }
    values[lane] = dlocal;
    __syncthreads();
    for (int stride=64; stride; stride >>= 1) {
        if (lane < stride) values[lane] += values[lane+stride];
        __syncthreads();
    }
    const double del = values[0];
    if (!lane) delta[head*nq+row] = del;
    for (int x=lane,ix=0; x<D; x+=128,++ix) {
        const double value = (end == 1 || scale == 0.0) ? 0.0 :
                             (first[ix] - del * second[ix]) * scale;
        dq[(head*nq+row)*D+x] = reference_half(value);
    }
}

template<int D, bool Query>
__global__ void backward_kernel(const half_t* q, const half_t* k, const half_t* v,
                                const half_t* grad, const double* maximum,
                                const double* denominator, const double* delta,
                                half_t* dq, half_t* dk, half_t* dv,
                                int h, int hk, int nq, int nk, bool causal, double scale) {
    const int fixed = blockIdx.x, head = blockIdx.y, lane = threadIdx.x;
    const int ratio = h / hk;
    const int kh = Query ? head / h * hk + (head % h) / ratio : head;
    const half_t* ki = k + (kh * nk + (Query ? 0 : fixed)) * D;
    const half_t* vi = v + (kh * nk + (Query ? 0 : fixed)) * D;
    __shared__ double probs[128], dscores[128];
    double first[D / 128 + (D % 128 != 0)] = {};
    double second[D / 128 + (D % 128 != 0)] = {};
    for (int g = 0; g < (Query ? 1 : ratio); ++g) {
        const int qh = Query ? head : (head / hk) * h + (head % hk) * ratio + g;
        const int end = Query ? (causal ? min(nk, fixed + 1) : nk) : nq;
        const int start = !Query && causal ? fixed : 0;
        for (int base = start; base < end; base += 128) {
            const int pos = base + lane;
            const int row = Query ? fixed : pos, key = Query ? pos : fixed;
            if (pos < end) {
                const half_t* qi = q + (qh * nq + row) * D;
                const half_t* kj = Query ? k + (kh * nk + key) * D : ki;
                const half_t* vj = Query ? v + (kh * nk + key) * D : vi;
                const half_t* gi = grad + (qh * nq + row) * D;
                const double p = exp(score(qi, kj, D, scale) - maximum[qh * nq + row])
                               / denominator[qh * nq + row];
                double dp = 0.0;
                #pragma unroll 8
            for (int x = 0; x < D; ++x)
                    dp += half_product(gi[x], vj[x]);
                probs[lane] = p;
                dscores[lane] = scale == 0.0 ? 0.0 : p * (dp - delta[qh * nq + row]) * scale;
            } else { probs[lane] = 0.0; dscores[lane] = 0.0; }
            __syncthreads();
            for (int x = lane, ix = 0; x < D; x += 128, ++ix) {
                for (int j = 0; j < min(128, end - base); ++j) {
                    const int moving = base + j;
                    if constexpr (Query) {
                        first[ix] = fma(dscores[j], (double)__half2float(k[(kh * nk + moving) * D + x]), first[ix]);
                    } else {
                        first[ix] = fma(dscores[j], (double)__half2float(q[(qh * nq + moving) * D + x]), first[ix]);
                        second[ix] = fma(probs[j], (double)__half2float(grad[(qh * nq + moving) * D + x]), second[ix]);
                    }
                }
            }
            __syncthreads();
        }
    }
    const int limit = Query ? nq : nk;
    for (int x = lane, ix = 0; x < D; x += 128, ++ix) {
        const int idx = (head * limit + fixed) * D + x;
        if constexpr (Query) dq[idx] = reference_half(first[ix]);
        else {
            dk[idx] = reference_half(first[ix]);
            dv[idx] = reference_half(second[ix]);
        }
    }
}

template<int D, bool Training>
void launch_forward(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
                    at::Tensor& output, at::Tensor& maximum, at::Tensor& denominator,
                    bool causal, double scale) {
    forward_kernel<D,Training><<<dim3(q.size(2),q.size(0)*q.size(1)),128,0,
        c10::cuda::getCurrentCUDAStream()>>>(in(q),in(k),in(v),out(output),
        Training ? maximum.data_ptr<double>() : nullptr,
        Training ? denominator.data_ptr<double>() : nullptr,
        q.size(1),k.size(1),q.size(2),k.size(2),causal,scale);
}

template<int D>
void launch_backward(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
                     const at::Tensor& grad, const at::Tensor& maximum,
                     const at::Tensor& denominator, at::Tensor& delta,
                     at::Tensor& dq, at::Tensor& dk, at::Tensor& dv, bool causal, double scale) {
    const auto stream = c10::cuda::getCurrentCUDAStream();
    fused_query_kernel<D><<<dim3(q.size(2),q.size(0)*q.size(1)),128,0,stream>>>(
        in(q),in(k),in(v),in(grad),maximum.data_ptr<double>(),denominator.data_ptr<double>(),
        delta.data_ptr<double>(),out(dq),q.size(1),k.size(1),q.size(2),k.size(2),causal,scale);
    backward_kernel<D,false><<<dim3(k.size(2),k.size(0)*k.size(1)),128,0,stream>>>(
        in(q),in(k),in(v),in(grad),maximum.data_ptr<double>(),denominator.data_ptr<double>(),
        delta.data_ptr<double>(),out(dq),out(dk),out(dv),
        q.size(1),k.size(1),q.size(2),k.size(2),causal,scale);
}
} // namespace exact_attention
