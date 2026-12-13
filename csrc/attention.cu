#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
#include <math_constants.h>
#include <mma.h>
#include <tuple>
#include <cstdlib>
#include <cstring>
#include "register_forward.cuh"

using half_t = __half;
using namespace nvcuda;
constexpr int T = 16;

template <bool ColumnMajor = false>
__device__ void scores(const half_t* a, const half_t* b, float* out, int d) {
    wmma::fragment<wmma::accumulator, T, T, T, float> product;
    wmma::fill_fragment(product, 0.f);
    for (int x = 0; x < d; x += T) {
        wmma::fragment<wmma::matrix_a, T, T, T, half_t, wmma::row_major> left;
        wmma::fragment<wmma::matrix_b, T, T, T, half_t, wmma::col_major> right;
        wmma::load_matrix_sync(left, a + x, d);
        wmma::load_matrix_sync(right, b + x, d);
        wmma::mma_sync(product, left, right, product);
    }
    wmma::store_matrix_sync(out, product, T, ColumnMajor ? wmma::mem_col_major : wmma::mem_row_major);
}

template<bool TransposeA>
__device__ void accumulate(const half_t* weights, const half_t* values,
                           float* out, int d, bool rescale, const float* alpha) {
    for (int x = 0; x < d; x += T) {
        wmma::fragment<wmma::accumulator, T, T, T, float> product;
        wmma::fragment<wmma::matrix_a, T, T, T, half_t,
            std::conditional_t<TransposeA, wmma::col_major, wmma::row_major>> left;
        wmma::fragment<wmma::matrix_b, T, T, T, half_t, wmma::row_major> right;
        if (rescale) {
            for (int u = threadIdx.x%32; u < T*T; u += 32)
                out[(u/T)*d + x + u%T] *= alpha[u/T];
            __syncwarp();
        }
        wmma::load_matrix_sync(product, out + x, d, wmma::mem_row_major);
        wmma::load_matrix_sync(left, weights, T);
        wmma::load_matrix_sync(right, values + x, d);
        wmma::mma_sync(product, left, right, product);
        wmma::store_matrix_sync(out + x, product, d, wmma::mem_row_major);
    }
}

__device__ void load_tile(half_t* dst, const half_t* src, int base, int limit, int d) {
    for (int u = threadIdx.x%32; u < T*d; u += 32)
        dst[u] = base + u/d < limit ? src[base*d + u] : __float2half(0);
}

template<bool Swizzle>
__device__ int key_row(int row) {
    // XOR the low row bits with the high bits. This is its own inverse.
    if constexpr (Swizzle) return row ^ ((row >> 2) & 3);
    return row;
}

template<int D, bool Async, bool Swizzle>
__device__ void stage_kv(half_t* ks, half_t* vs, const half_t* k, const half_t* v,
                         int base, int count) {
    constexpr int vector_elements = 8;
    for (int u = (threadIdx.x % 32)*vector_elements; u < T*D; u += 32*vector_elements) {
        const int row = u/D;
        const int offset = key_row<Swizzle>(row)*D + u%D;
        const int bytes = base+row < count ? 16 : 0;
        const int source = bytes ? base*D + u : 0;
        if constexpr (Async) {
            auto copy = [bytes](half_t* dst, const half_t* src) {
                const unsigned shared = __cvta_generic_to_shared(dst);
                asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;"
                    :: "r"(shared), "l"(src), "r"(bytes) : "memory");
            };
            copy(ks+offset, k+source);
            copy(vs+offset, v+source);
        } else {
            const uint4 zero = {0,0,0,0};
            *reinterpret_cast<uint4*>(ks+offset) = bytes ? *reinterpret_cast<const uint4*>(k+source) : zero;
            *reinterpret_cast<uint4*>(vs+offset) = bytes ? *reinterpret_cast<const uint4*>(v+source) : zero;
        }
    }
    if constexpr (Async) asm volatile("cp.async.commit_group;" ::: "memory");
}

template<int D, bool Async>
struct ForwardTile {
    alignas(32) half_t qs[T*D], ks[Async ? 2 : 1][T*D], vs[Async ? 2 : 1][T*D], p[T*T];
    alignas(32) float s[T*T], out[T*D], maximum[T], sum[T], alpha[T];
};

template<int D>
__device__ void scalar_scores(const half_t* q, const half_t* k, float* score) {
    for (int cell = threadIdx.x % 32; cell < T*T; cell += 32) {
        const int row = cell/T, col = cell%T;
        float acc = 0.f;
        for (int x = 0; x < D; ++x)
            acc = fmaf(__half2float(q[row*D+x]), __half2float(k[col*D+x]), acc);
        score[cell] = acc;
    }
}

template<int D>
__device__ void scalar_accumulate(const half_t* p, const half_t* v, float* out,
                                  const float* alpha) {
    for (int element = threadIdx.x % 32; element < T*D; element += 32) {
        const int row = element/D, dim = element%D;
        float acc = out[element] * alpha[row];
        for (int key = 0; key < T; ++key)
            acc = fmaf(__half2float(p[row*T+key]), __half2float(v[key*D+dim]), acc);
        out[element] = acc;
    }
}

template<int D, int Warps, bool Async, bool Swizzle, bool Scalar = false>
__global__ void forward_kernel(const half_t* q, const half_t* k, const half_t* v,
                               half_t* o, float* lse, int h, int hk, int nq, int nk,
                               bool causal, float scale) {
    extern __shared__ __align__(32) unsigned char storage[];
    auto* tiles = reinterpret_cast<ForwardTile<D,Async>*>(storage);
    const int warp = threadIdx.x/32, lane = threadIdx.x%32, head = blockIdx.y;
    const int i = (blockIdx.x*Warps+warp)*T;
    if (i >= nq) return;
    auto& tile = tiles[warp];
    auto& [qs, ks, vs, p, s, out, maximum, sum, alpha] = tile;
    const int kh = head/h*hk + (head%h)/(h/hk);
    q += head*nq*D; k += kh*nk*D; v += kh*nk*D; o += head*nq*D;
    lse += head*nq;
    load_tile(qs, q, i, nq, D);
    for (int u = lane; u < T*D; u += 32) out[u] = 0.f;
    if (lane < T) { maximum[lane] = -CUDART_INF_F; sum[lane] = 0.f; }
    const int end = causal ? min(nk, i+T) : nk;
    int buffer = 0;
    if constexpr (Async) stage_kv<D,true,Swizzle>(ks[0],vs[0],k,v,0,nk);
    for (int j = 0; j < end; j += T) {
        if constexpr (Async) {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            if (j+T < end)
                stage_kv<D,true,Swizzle>(ks[buffer^1],vs[buffer^1],k,v,j+T,nk);
        } else {
            stage_kv<D,false,Swizzle>(ks[0],vs[0],k,v,j,nk);
        }
        __syncwarp();
        static_assert(!Scalar || !Swizzle);
        if constexpr (Scalar) scalar_scores<D>(qs, ks[buffer], s);
        else scores<Swizzle>(qs, ks[buffer], s, D);
        __syncwarp();
        if (lane < T) {
            float m = maximum[lane];
            for (int n = 0; n < T; ++n) {
                const int position = j+key_row<Swizzle>(n);
                const bool valid = position < nk && (!causal || position <= i+lane);
                s[Swizzle ? n*T+lane : lane*T+n] = valid ? s[Swizzle ? n*T+lane : lane*T+n]*scale : -CUDART_INF_F;
                m = fmaxf(m, s[Swizzle ? n*T+lane : lane*T+n]);
            }
            alpha[lane] = expf(maximum[lane]-m);
            float total = sum[lane]*alpha[lane];
            for (int n = 0; n < T; ++n) {
                const float w = expf(s[Swizzle ? n*T+lane : lane*T+n]-m);
                p[Swizzle ? n*T+lane : lane*T+n] = __float2half(w);
                total += w;
            }
            maximum[lane] = m;
            sum[lane] = total;
        }
        __syncwarp();
        if constexpr (Scalar) scalar_accumulate<D>(p, vs[buffer], out, alpha);
        else accumulate<Swizzle>(p, vs[buffer], out, D, true, alpha);
        if constexpr (Async) buffer ^= 1;
        __syncwarp();
    }
    for (int u = lane; u < T*D; u += 32)
        if (i+u/D < nq) o[i*D+u] = __float2half(out[u]/sum[u/D]);
    if (lane < T && i+lane < nq) lse[i+lane] = maximum[lane]+logf(sum[lane]);
}

template<typename Output>
__global__ void delta_kernel(const Output* o, const half_t* grad, float* delta,
                             int rows, int d) {
    const int row = blockIdx.x*(blockDim.x/32)+threadIdx.x/32;
    if (row >= rows) return;
    const int lane = threadIdx.x%32;
    float val = 0;
    for (int x=lane; x<d; x+=32) {
        float value;
        if constexpr (std::is_same_v<Output,half_t>) value=__half2float(o[row*d+x]);
        else value=o[row*d+x];
        val += value*__half2float(grad[row*d+x]);
    }
    for (int offset=16; offset>0; offset/=2)
        val += __shfl_down_sync(0xffffffff, val, offset);
    if (!lane) delta[row] = val;
}

template<int D, bool QUERY, bool Compensated=false>
__global__ void backward_kernel(const half_t* q, const half_t* k, const half_t* v,
                                const half_t* grad, const float* lse, const float* delta,
                                half_t* dq, half_t* dk, half_t* dv,
                                int h, int hk, int nq, int nk, bool causal, float scale) {
    __shared__ __align__(32) half_t qs[T*D], ks[T*D], vs[T*D], gs[T*D], p[T*T], ds[T*T];
    __shared__ __align__(32) half_t p_low[Compensated && !QUERY ? T*T : 1];
    __shared__ __align__(32) half_t ds_low[Compensated ? T*T : 1];
    __shared__ __align__(32) float s[T*T], dp[T*T], a[T*D], b[T*D];
    extern __shared__ __align__(32) float residuals[];
    float* da=residuals;
    float* db=residuals+T*D;
    const int fixed = blockIdx.x*T, head = blockIdx.y, lane = threadIdx.x;
    const int ratio = h/hk;
    const int kh = QUERY ? head/h*hk + (head%h)/ratio : head;
    for (int u=lane; u<T*D; u+=32) {
        a[u]=0;
        if (!QUERY) b[u]=0;
        if constexpr (Compensated) {
            da[u]=0;
            if constexpr (!QUERY) db[u]=0;
        }
    }
    if (QUERY) {
        load_tile(qs,q+head*nq*D,fixed,nq,D);
        load_tile(gs,grad+head*nq*D,fixed,nq,D);
    } else {
        load_tile(ks,k+kh*nk*D,fixed,nk,D);
        load_tile(vs,v+kh*nk*D,fixed,nk,D);
    }
    const int start = !QUERY && causal ? fixed : 0;
    const int end = QUERY ? (causal ? min(nk,fixed+T) : nk) : nq;
    for (int g=0; g<(QUERY ? 1 : ratio); ++g) {
        const int qh = QUERY ? head : head*ratio+g;
        for (int pos=start; pos<end; pos+=T) {
            const int i=QUERY ? fixed : pos, j=QUERY ? pos : fixed;
            if (QUERY) {
                load_tile(ks,k+kh*nk*D,j,nk,D);
                load_tile(vs,v+kh*nk*D,j,nk,D);
            } else {
                load_tile(qs,q+qh*nq*D,i,nq,D);
                load_tile(gs,grad+qh*nq*D,i,nq,D);
            }
            __syncwarp();
            scores(qs,ks,s,D);
            scores(gs,vs,dp,D);
            __syncwarp();
            for (int u=lane; u<T*T; u+=32) {
                const int row=i+u/T, col=j+u%T;
                const bool valid=row<nq && col<nk && (!causal || col<=row);
                const float prob=valid ? expf(s[u]*scale-lse[qh*nq+row]) : 0.f;
                const float centered=valid ? dp[u]-delta[qh*nq+row] : 0.f;
                const float dscore=prob*centered*scale;
                ds[u]=__float2half_rn(dscore);
                if (!QUERY) p[u]=__float2half_rn(prob);
                if constexpr (Compensated) {
                    constexpr float correction_scale=2048.f;
                    ds_low[u]=__float2half_rn((dscore-__half2float(ds[u]))*correction_scale);
                    if (!QUERY)
                        p_low[u]=__float2half_rn((prob-__half2float(p[u]))*correction_scale);
                }
            }
            __syncwarp();
            if (QUERY) {
                accumulate<false>(ds,ks,a,D,false,nullptr);
                if constexpr (Compensated) accumulate<false>(ds_low,ks,da,D,false,nullptr);
            } else {
                accumulate<true>(ds,qs,a,D,false,nullptr);
                accumulate<true>(p,gs,b,D,false,nullptr);
                if constexpr (Compensated) {
                    accumulate<true>(ds_low,qs,da,D,false,nullptr);
                    accumulate<true>(p_low,gs,db,D,false,nullptr);
                }
            }
            __syncwarp();
        }
    }
    const int limit=QUERY ? nq : nk;
    for(int u=lane; u<T*D; u+=32) {
        if (fixed+u/D >= limit) continue;
        const int ix=(head*limit+fixed)*D+u;
        const float first = Compensated ? a[u]+da[u]*(1.f/2048.f) : a[u];
        if (QUERY) dq[ix]=__float2half(first);
        else {
            dk[ix]=__float2half(first);
            dv[ix]=__float2half(Compensated ? b[u]+db[u]*(1.f/2048.f) : b[u]);
        }
    }
}

const half_t* in(const at::Tensor& t) {
    return reinterpret_cast<const half_t*>(t.data_ptr<at::Half>());
}
half_t* out(at::Tensor& t) {
    return reinterpret_cast<half_t*>(t.data_ptr<at::Half>());
}
int blocks(int n) { return (n+T-1)/T; }

#include "exact_attention.cuh"

template<int D, int Warps, bool Async, bool Swizzle, bool Scalar = false>
void enqueue_forward(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
                     at::Tensor& o, at::Tensor& lse, bool causal, float scale) {
    const int blocks_x = (blocks(q.size(2))+Warps-1)/Warps;
    constexpr int shared_bytes = Warps*sizeof(ForwardTile<D,Async>);
    if constexpr (shared_bytes > 48*1024) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(forward_kernel<D,Warps,Async,Swizzle,Scalar>,
                       cudaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes));
    }
    forward_kernel<D,Warps,Async,Swizzle,Scalar><<<dim3(blocks_x,q.size(0)*q.size(1)),32*Warps,shared_bytes,
                        c10::cuda::getCurrentCUDAStream()>>>(
        in(q),in(k),in(v),out(o),lse.data_ptr<float>(),q.size(1),k.size(1),
        q.size(2),k.size(2),causal,scale);
}

template<int D>
void launch_forward(const at::Tensor& q,const at::Tensor& k,const at::Tensor& v,
                    at::Tensor& o,at::Tensor& lse,bool causal,float scale) {
    enqueue_forward<D,2,false,true>(q,k,v,o,lse,causal,scale);
}

template<int D, bool QUERY, bool Compensated=false>
void launch_backward(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
                     const at::Tensor& grad, const at::Tensor& lse, const at::Tensor& delta,
                     at::Tensor& dq, at::Tensor& dk, at::Tensor& dv, bool causal, float scale) {
    const auto& grid = QUERY ? q : k;
    constexpr int dynamic_bytes=Compensated ? (QUERY ? 1 : 2)*T*D*sizeof(float) : 0;
    auto kernel=backward_kernel<D,QUERY,Compensated>;
    if constexpr (Compensated && D == 128 && !QUERY)
        C10_CUDA_CHECK(cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,dynamic_bytes));
    kernel<<<dim3(blocks(grid.size(2)),grid.size(0)*grid.size(1)),32,dynamic_bytes,
             c10::cuda::getCurrentCUDAStream()>>>(
        in(q),in(k),in(v),in(grad),lse.data_ptr<float>(),delta.data_ptr<float>(),
        out(dq),out(dk),out(dv),q.size(1),k.size(1),q.size(2),k.size(2),causal,scale);
}

std::tuple<at::Tensor,at::Tensor> forward(const at::Tensor& q, const at::Tensor& k,
                                         const at::Tensor& v, bool causal, double scale) {
    auto o=at::empty_like(q);
    auto lse=at::empty({q.size(0),q.size(1),q.size(2)},q.options().dtype(at::kFloat));
    switch (q.size(3)) {
        case 32: launch_forward<32>(q,k,v,o,lse,causal,scale); break;
        case 64: launch_forward<64>(q,k,v,o,lse,causal,scale); break;
        case 128: launch_forward<128>(q,k,v,o,lse,causal,scale); break;
        default: TORCH_CHECK(false,"unsupported head dimension");
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {o,lse};
}

template<int D>
void launch_precise_forward(const at::Tensor& q,const at::Tensor& k,const at::Tensor& v,
 at::Tensor& o,at::Tensor& lse,at::Tensor& saved,bool causal,double scale) {
 TORCH_CHECK(scale>0.f,"positive scale required for experiment");
 const char* c=std::getenv("P2_PIPE_TREE");
 const int cfg=c?std::atoi(c):0;
 const bool training=saved.numel()!=0;
 if constexpr(D==128) {
  if(causal && q.size(2)%64==0 && k.size(2)%64==0) {
   if(training) return registers::launch<D,4,32,false,true,false,true,true,true,true,false,false,4,3,4,true>(q,k,v,o,lse,scale,saved.data_ptr<float>());
   // All inference cases retain the same compensated arithmetic and deferred sum.
   return registers::launch_spec<D>(q,k,v,o,lse,scale);

   return registers::launch<D,4,32,true,true,false,true,true,true,true,false,false,4,3,4,false,true>(q,k,v,o,lse,scale,nullptr);
  }
 }
 if(causal) registers::launch<D,4,64,false,true,false,false,true,true>(q,k,v,o,lse,scale,training?saved.data_ptr<float>():nullptr);
 else registers::launch<D,4,64,false,false,false,false,true,true>(q,k,v,o,lse,scale,training?saved.data_ptr<float>():nullptr);
}

std::tuple<at::Tensor,at::Tensor,at::Tensor> precise_forward(const at::Tensor& q,const at::Tensor& k,
 const at::Tensor& v,bool causal,double scale) {
 bool train=q.requires_grad() || k.requires_grad() || v.requires_grad();
 auto o=at::empty_like(q);
 const double default_scale=1.0/std::sqrt((double)q.size(3));
 const bool fast_inference=!train && causal && q.size(3)==128 &&
     q.size(2)==k.size(2) && q.size(2)%64==0 && scale>0.0 &&
     std::abs(scale-default_scale)<=default_scale*1e-12;
 if (!fast_inference) {
  auto options=q.options().dtype(at::kDouble);
  auto maximum=train?at::empty({q.size(0),q.size(1),q.size(2)},options):at::empty({0},options);
  auto denominator=at::empty_like(maximum);
  const auto launch=[&](auto width) {
   if(train) exact_attention::launch_forward<decltype(width)::value,true>(q,k,v,o,maximum,denominator,causal,scale);
   else exact_attention::launch_forward<decltype(width)::value,false>(q,k,v,o,maximum,denominator,causal,scale);
  };
  switch(q.size(3)) {
   case 32:launch(std::integral_constant<int,32>{});break;
   case 64:launch(std::integral_constant<int,64>{});break;
   case 128:launch(std::integral_constant<int,128>{});break;
   default:TORCH_CHECK(false,"unsupported head dimension");
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  // The existing autograd adapter stores result[2] as o and result[1] as lse.
  return {o,maximum,denominator};
 }
 auto lse=train?at::empty({q.size(0),q.size(1),q.size(2)},q.options().dtype(at::kFloat)):at::empty({0},q.options().dtype(at::kFloat));
 auto saved=train?at::empty_like(q,q.options().dtype(at::kFloat)):at::empty({0},q.options().dtype(at::kFloat));
 switch(q.size(3)) {
  case 32:launch_precise_forward<32>(q,k,v,o,lse,saved,causal,scale);break;
  case 64:launch_precise_forward<64>(q,k,v,o,lse,saved,causal,scale);break;
  case 128:launch_precise_forward<128>(q,k,v,o,lse,saved,causal,scale);break;
 }
 C10_CUDA_KERNEL_LAUNCH_CHECK();
 return {o,lse,saved};
}

std::tuple<at::Tensor,at::Tensor,at::Tensor> backward(const at::Tensor& q,
        const at::Tensor& k,const at::Tensor& v,const at::Tensor& o,const at::Tensor& lse,
        const at::Tensor& grad,bool causal,double scale) {
    if (o.scalar_type()==at::kDouble && lse.scalar_type()==at::kDouble) {
        auto delta=at::empty_like(lse);
        auto dq=at::empty_like(q),dk=at::empty_like(k),dv=at::empty_like(v);
        const auto run=[&](auto width) {
            exact_attention::launch_backward<decltype(width)::value>(q,k,v,grad,lse,o,delta,dq,dk,dv,causal,scale);
        };
        switch(q.size(3)) {
            case 32:run(std::integral_constant<int,32>{});break;
            case 64:run(std::integral_constant<int,64>{});break;
            case 128:run(std::integral_constant<int,128>{});break;
            default:TORCH_CHECK(false,"unsupported head dimension");
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return {dq,dk,dv};
    }
    auto delta=at::empty_like(lse);
    auto dq=at::empty_like(q),dk=at::empty_like(k),dv=at::empty_like(v);
    const int rows=lse.numel();
    const auto stream=c10::cuda::getCurrentCUDAStream();
    const bool compensated=o.scalar_type()==at::kFloat;
    if (compensated)
        delta_kernel<<<(rows+3)/4,128,0,stream>>>(o.data_ptr<float>(),in(grad),delta.data_ptr<float>(),rows,q.size(3));
    else
        delta_kernel<<<(rows+3)/4,128,0,stream>>>(in(o),in(grad),delta.data_ptr<float>(),rows,q.size(3));
    const auto run=[&](auto width) {
        if (compensated) {
            launch_backward<decltype(width)::value,true,true>(q,k,v,grad,lse,delta,dq,dk,dv,causal,scale);
            launch_backward<decltype(width)::value,false,true>(q,k,v,grad,lse,delta,dq,dk,dv,causal,scale);
        } else {
            launch_backward<decltype(width)::value,true>(q,k,v,grad,lse,delta,dq,dk,dv,causal,scale);
            launch_backward<decltype(width)::value,false>(q,k,v,grad,lse,delta,dq,dk,dv,causal,scale);
        }
    };
    switch (q.size(3)) {
        case 32: run(std::integral_constant<int,32>{}); break;
        case 64: run(std::integral_constant<int,64>{}); break;
        case 128: run(std::integral_constant<int,128>{}); break;
        default: TORCH_CHECK(false,"unsupported head dimension");
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dq,dk,dv};
}
