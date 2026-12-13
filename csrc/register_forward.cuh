#pragma once

#include <cuda_fp16.h>
#include <math_constants.h>
#include <stdint.h>
#include "spec_exact_tile.cuh"

namespace registers {
using Half = __half;
struct AFragment { unsigned x[4]; };
struct BFragment { unsigned x[2]; };
struct Accumulator { float x[4]; };

__device__ __forceinline__ unsigned address(const void* p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}

template<int D>
__device__ __forceinline__ int swizzled(int row, int col) {
    return row*D + (col ^ ((row % (D < 64 ? D/8 : 8))*8));
}

template<int D>
__device__ __forceinline__ AFragment load_a(const Half* tile, int lane, int col) {
    const unsigned ptr = address(tile + swizzled<D>(lane%16,col+lane/16*8));
    AFragment f;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(f.x[0]), "=r"(f.x[1]), "=r"(f.x[2]), "=r"(f.x[3]) : "r"(ptr));
    return f;
}

template<int D, bool Transpose>
__device__ __forceinline__ BFragment load_b(const Half* tile, int row, int col, int lane) {
    const unsigned ptr = address(tile + swizzled<D>(row+(Transpose ? lane%16 : lane%8),
                                               col+(Transpose ? 0 : lane/8%2*8)));
    BFragment f;
    if constexpr (Transpose)
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
            : "=r"(f.x[0]), "=r"(f.x[1]) : "r"(ptr));
    else
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
            : "=r"(f.x[0]), "=r"(f.x[1]) : "r"(ptr));
    return f;
}

template<int D, bool Transpose>
__device__ __forceinline__ AFragment load_b_pair(const Half* tile, int row, int col, int lane) {
    const int r = row + (Transpose ? lane%16 : lane%8 + lane/16*8);
    const int c = col + (Transpose ? lane/16*8 : lane/8%2*8);
    const unsigned ptr = address(tile + swizzled<D>(r,c));
    AFragment f;
    if constexpr (Transpose)
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
            : "=r"(f.x[0]), "=r"(f.x[1]), "=r"(f.x[2]), "=r"(f.x[3]) : "r"(ptr));
    else
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
            : "=r"(f.x[0]), "=r"(f.x[1]), "=r"(f.x[2]), "=r"(f.x[3]) : "r"(ptr));
    return f;
}

__device__ __forceinline__ void mma(Accumulator& c, const AFragment& a, const BFragment& b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c.x[0]), "+f"(c.x[1]), "+f"(c.x[2]), "+f"(c.x[3])
        : "r"(a.x[0]), "r"(a.x[1]), "r"(a.x[2]), "r"(a.x[3]), "r"(b.x[0]), "r"(b.x[1]));
}

__device__ __forceinline__ unsigned packed(float a, float b) {
    unsigned result;
    asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(result) : "f"(a), "f"(b));
    return result;
}

__device__ __forceinline__ unsigned long long pairbits(float x,float y) {
 unsigned long long a;
 asm("mov.b64 %0, {%1,%2};" : "=l"(a) : "f"(x),"f"(y));return a;
}
__device__ __forceinline__ void pairadd(float& x,float& y,float a,float b) {
 unsigned long long out;auto lhs=pairbits(x,y),rhs=pairbits(a,b);
 asm("add.rn.f32x2 %0, %1, %2;" : "=l"(out) : "l"(lhs),"l"(rhs));
 asm("mov.b64 {%0,%1}, %2;" : "=f"(x),"=f"(y) : "l"(out));
}
__device__ __forceinline__ unsigned pairresidual(float x,float y,unsigned h) {
 float a=__half2float(__ushort_as_half(h&65535)),b=__half2float(__ushort_as_half(h>>16));
 unsigned long long out;auto lhs=pairbits(x,y),rhs=pairbits(a,b);
 asm("sub.rn.f32x2 %0, %1, %2;" : "=l"(out) : "l"(lhs),"l"(rhs));
 asm("mov.b64 {%0,%1}, %2;" : "=f"(a),"=f"(b) : "l"(out));
 return packed(a,b);
}
template<int D, int Rows, int Threads, bool Full=false,bool Paired=false,bool CacheAll=false,int Order=0,int MinBlocks=1,int Margin=0,bool Save=true,bool Defer=false,bool Static=false,int Pack=0>
__device__ __forceinline__ void load_async(Half* shared, const Half* global, int start, int count) {
    #pragma unroll
    for (int vec=threadIdx.x; vec<Rows*D/8; vec+=Threads) {
        const int row = vec/(D/8), col = vec%(D/8)*8;
        const int bytes = start+row < count ? 16 : 0;
        const auto* src = global+(bytes ? (start+row)*D+col : 0);
        const unsigned dst = address(shared+swizzled<D>(row,col));
        if constexpr (Full) {
            if constexpr (CacheAll)
                asm volatile("cp.async.ca.shared.global [%0], [%1], 16;"
                    :: "r"(dst), "l"(global+(start+row)*D+col) : "memory");
            else
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                    :: "r"(dst), "l"(global+(start+row)*D+col) : "memory");
        } else {
            if constexpr (CacheAll)
                asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;"
                    :: "r"(dst), "l"(src), "r"(bytes) : "memory");
            else
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                    :: "r"(dst), "l"(src), "r"(bytes) : "memory");
        }
    }
}

__device__ __forceinline__ float fast_exp2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float warp_max(float x) {
    x=fmaxf(x,__shfl_xor_sync(0xffffffff,x,1));
    return fmaxf(x,__shfl_xor_sync(0xffffffff,x,2));
}

__device__ __forceinline__ float warp_sum(float x) {
    x+=__shfl_xor_sync(0xffffffff,x,1);
    return x+__shfl_xor_sync(0xffffffff,x,2);
}

template<int D,int Warps,int N,bool Pipeline,bool Causal,bool SkipRescale=false,bool Full=false,bool Paired=false,bool Compensated=false,bool Direct=false,bool Scaled=false,bool CacheAll=false,int Order=0,int MinBlocks=1,int Margin=0,bool Save=true,bool Defer=false,bool Static=false,int Pack=0,int Prefetch=0,int Tree=0,int FixedLength=0,int Pass=0>
__global__ void __launch_bounds__(32*Warps,MinBlocks)
forward(const Half* q, const Half* k, const Half* v, Half* o, float* lse, float* saved_o,
        int h, int hk, int nq, int nk, float scale,unsigned char* flags=nullptr) {
    if constexpr(Pass==2) if(!flags[blockIdx.y*gridDim.x+blockIdx.x]) return;
    static_assert(Prefetch==0 || Prefetch==1, "unsupported prefetch mode");
    if constexpr(FixedLength) {nq=FixedLength;nk=FixedLength;}
    constexpr int M=16*Warps, Stages=(Pipeline || Prefetch==1)?2:1, Threads=32*Warps;
    constexpr int qr=16*Warps, kr=2*N*Stages;
    Half* sh;
    if constexpr(Static) {
        asm volatile(".pragma \"enable_smem_spilling\";" ::: "memory");
        __shared__ __align__(128) Half fixed[(qr>kr?qr:kr)*D];
        sh=fixed;
    } else {
        extern __shared__ __align__(128) unsigned char buffer[];
        sh=reinterpret_cast<Half*>(buffer);
    }
    int head=blockIdx.y,qblock=blockIdx.x;
    if constexpr(Order==1) qblock=gridDim.x-1-qblock;
    if constexpr(Order==2) qblock=qblock%2==0?qblock/2:gridDim.x-1-qblock/2;
    if constexpr(Order==3) {const int linear=blockIdx.y*gridDim.x+blockIdx.x;head=linear%(gridDim.y);qblock=linear/gridDim.y;}
    if constexpr(Order==4) {const int linear=blockIdx.y*gridDim.x+blockIdx.x;head=linear%(gridDim.y);qblock=gridDim.x-1-linear/gridDim.y;}
    if constexpr(Order==5) {const int linear=blockIdx.y*gridDim.x+blockIdx.x;head=linear%(gridDim.y);qblock=linear/gridDim.y;qblock=qblock%2==0?qblock/2:gridDim.x-1-qblock/2;}
    const int kv_head=head/h*hk + head%h/(h/hk);
    q+=head*nq*D; o+=head*nq*D; if constexpr(Save) if(lse) lse+=head*nq;
    if constexpr (Compensated && Save) { if (saved_o) saved_o+=head*nq*D; }
    k+=kv_head*nk*D; v+=kv_head*nk*D;
    const int block=qblock*M, warp=threadIdx.x/32, lane=threadIdx.x%32;
    const int first=block+warp*16+lane/4;
    load_async<D,M,Threads,Full,false,CacheAll>(sh,q,block,nq);
    asm volatile("cp.async.commit_group; cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    AFragment query[D/16];
    #pragma unroll
    for (int d=0;d<D/16;++d) query[d]=load_a<D>(sh+warp*16*D,lane,d*16);
    __syncthreads();

    Accumulator output[D/8]{};
    float m0=Pass==1?2.f:-CUDART_INF_F,m1=m0,l0=0,l1=0;
    float threshold0=-CUDART_INF_F,threshold1=-CUDART_INF_F;
    const float factor=scale*1.4426950408889634f;
    const int end=Causal ? min(nk,block+M) : nk;
    if constexpr (Prefetch==1) {
        // Prime both operands. Later iterations inherit readiness from the
        // wait and CTA barrier at the end of the preceding iteration.
        load_async<D,N,Threads,Full,false,CacheAll>(sh,k,0,nk);
        load_async<D,N,Threads,Full,false,CacheAll>(sh+N*D,v,0,nk);
        asm volatile("cp.async.commit_group; cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
    } else if constexpr (Pipeline) {
        load_async<D,N,Threads,Full,false,CacheAll>(sh,k,0,nk);
        load_async<D,N,Threads,Full,false,CacheAll>(sh+N*D,v,0,nk);
        asm volatile("cp.async.commit_group;" ::: "memory");
    }
    for (int j=0;j<end;j+=N) {
        Half* ks=sh + (j/N%Stages)*2*N*D;
        Half* vs=ks+N*D;
        if constexpr (Prefetch==1) {
            // Fetch next K under this iteration's QK, softmax, and PV work.
            if (j+N<end) {
                Half* next=sh+((j/N+1)%Stages)*2*N*D;
                load_async<D,N,Threads,Full,false,CacheAll>(next,k,j+N,nk);
                asm volatile("cp.async.commit_group;" ::: "memory");
            }
        } else {
            if constexpr (!Pipeline) {
                load_async<D,N,Threads,Full,false,CacheAll>(ks,k,j,nk);
                load_async<D,N,Threads,Full,false,CacheAll>(vs,v,j,nk);
                asm volatile("cp.async.commit_group;" ::: "memory");
            }
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
            if constexpr (Pipeline) {
                if (j+N<end) {
                    Half* next=sh+((j/N+1)%Stages)*2*N*D;
                    load_async<D,N,Threads,Full,false,CacheAll>(next,k,j+N,nk);
                    load_async<D,N,Threads,Full,false,CacheAll>(next+N*D,v,j+N,nk);
                    asm volatile("cp.async.commit_group;" ::: "memory");
                }
            }
        }
        Accumulator scores[N/8]{};
        #pragma unroll
        for(int d=0;d<D/16;++d) {
            #pragma unroll
            for(int n=0;n<N/8;n+=Paired?2:1) {
                if constexpr (Paired) {
                    const auto pair=load_b_pair<D,false>(ks,n*8,d*16,lane);
                    mma(scores[n],query[d],BFragment{{pair.x[0],pair.x[1]}});
                    mma(scores[n+1],query[d],BFragment{{pair.x[2],pair.x[3]}});
                } else {
                    mma(scores[n],query[d],load_b<D,false>(ks,n*8,d*16,lane));
                }
            }
        }
        const bool masked = (!Full && j+N>nk) || (Causal && j+N>block);
        float p0=-CUDART_INF_F,p1=-CUDART_INF_F;
        if(masked) {
          #pragma unroll
          for(int n=0;n<N/8;++n) {
            const int col=j+n*8+(lane%4)*2;
            auto& x=scores[n].x;
            #pragma unroll
            for(int u=0;u<4;++u) {
              const int c=col+u%2;
              const int row=first+u/2*8;
              if((!Full && c>=nk) || (Causal && c>row)) x[u]=-CUDART_INF_F;
            }
          }
        }
        if constexpr(Pass!=1 && (!(Tree&1) || N!=32)) {
          #pragma unroll
          for(int n=0;n<N/8;++n) {
            auto& x=scores[n].x;
            p0=fmaxf(p0,fmaxf(x[0],x[1]));p1=fmaxf(p1,fmaxf(x[2],x[3]));
          }
        }
        if constexpr(Pass!=1 && (Tree&1) && !(Tree&4) && N==32) {
          p0=fmaxf(fmaxf(fmaxf(scores[0].x[0],scores[0].x[1]),fmaxf(scores[1].x[0],scores[1].x[1])),
                    fmaxf(fmaxf(scores[2].x[0],scores[2].x[1]),fmaxf(scores[3].x[0],scores[3].x[1])));
          p1=fmaxf(fmaxf(fmaxf(scores[0].x[2],scores[0].x[3]),fmaxf(scores[1].x[2],scores[1].x[3])),
                    fmaxf(fmaxf(scores[2].x[2],scores[2].x[3]),fmaxf(scores[3].x[2],scores[3].x[3])));
        }
        float a0=1.f,a1=1.f;
        bool changed=false;
        if constexpr(Pass!=1) {
        changed=true;
        if constexpr((Tree&4) && N==32) {
          bool trigger=false;
          #pragma unroll
          for(int n=0;n<N/8;++n) {
            auto& x=scores[n].x;
            trigger = trigger || x[0]>threshold0 || x[1]>threshold0 || x[2]>threshold1 || x[3]>threshold1;
          }
          changed=__any_sync(0xffffffff,trigger);
        } else if constexpr(Margin) changed=__any_sync(0xffffffff,p0*factor>m0+Margin || p1*factor>m1+Margin);
        if(changed) {
          if constexpr((Tree&4) && N==32) {
            p0=fmaxf(fmaxf(fmaxf(scores[0].x[0],scores[0].x[1]),fmaxf(scores[1].x[0],scores[1].x[1])),
                      fmaxf(fmaxf(scores[2].x[0],scores[2].x[1]),fmaxf(scores[3].x[0],scores[3].x[1])));
            p1=fmaxf(fmaxf(fmaxf(scores[0].x[2],scores[0].x[3]),fmaxf(scores[1].x[2],scores[1].x[3])),
                      fmaxf(fmaxf(scores[2].x[2],scores[2].x[3]),fmaxf(scores[3].x[2],scores[3].x[3])));
          }
          p0=fmaxf(m0,warp_max(p0)*factor);p1=fmaxf(m1,warp_max(p1)*factor);
          a0=fast_exp2(m0-p0);a1=fast_exp2(m1-p1);m0=p0;m1=p1;
          if constexpr((Tree&4) && N==32) {threshold0=(m0+Margin)/factor;threshold1=(m1+Margin)/factor;}
        }
        } // Stable max update only
        float sum0=0,sum1=0;
        #pragma unroll
        for(int n=0;n<N/8;++n) {
            auto& x=scores[n].x;
            x[0]=fast_exp2(fmaf(x[0],factor,-m0)); x[1]=fast_exp2(fmaf(x[1],factor,-m0));
            x[2]=fast_exp2(fmaf(x[2],factor,-m1)); x[3]=fast_exp2(fmaf(x[3],factor,-m1));
            if constexpr(!(Tree&2) || N!=32) {sum0+=x[0]+x[1]; sum1+=x[2]+x[3];}
        }
        if constexpr((Tree&2) && N==32) {
          sum0=((scores[0].x[0]+scores[0].x[1])+(scores[1].x[0]+scores[1].x[1]))+
               ((scores[2].x[0]+scores[2].x[1])+(scores[3].x[0]+scores[3].x[1]));
          sum1=((scores[0].x[2]+scores[0].x[3])+(scores[1].x[2]+scores[1].x[3]))+
               ((scores[2].x[2]+scores[2].x[3])+(scores[3].x[2]+scores[3].x[3]));
        }
        l0=l0*a0+(Defer?sum0:warp_sum(sum0)); l1=l1*a1+(Defer?sum1:warp_sum(sum1));
        // Once a row has seen enough keys its maximum changes infrequently.
        // All lanes must still participate in each matrix multiply below.
        if constexpr(Pass!=1) if ((Margin && changed) || (!Margin && (!SkipRescale || !__all_sync(0xffffffff, a0==1.f && a1==1.f)))) {
            #pragma unroll
            for(int d=0;d<D/8;++d) {
                output[d].x[0]*=a0; output[d].x[1]*=a0;
                output[d].x[2]*=a1; output[d].x[3]*=a1;
            }
        }
        if constexpr (Prefetch==1) {
            // Delay next V until QK and softmax have consumed current K.
            // The independent V transfer then overlaps current compensated PV.
            if (j+N<end) {
                Half* next=sh+((j/N+1)%Stages)*2*N*D;
                load_async<D,N,Threads,Full,false,CacheAll>(next+N*D,v,j+N,nk);
                asm volatile("cp.async.commit_group;" ::: "memory");
            }
        }
        #pragma unroll
        for(int key=0;key<N/16;++key) {
            auto& left=scores[key*2].x;
            auto& right=scores[key*2+1].x;
            constexpr float high_scale = Scaled ? 2048.f : 1.f;
            AFragment p{{packed(left[0]*high_scale,left[1]*high_scale),
                         packed(left[2]*high_scale,left[3]*high_scale),
                         packed(right[0]*high_scale,right[1]*high_scale),
                         packed(right[2]*high_scale,right[3]*high_scale)}};
            AFragment correction{};
            if constexpr (Compensated) {
                auto residual = [](float a, float b,unsigned high) {
                    if constexpr(Direct && !Scaled) {
                      if constexpr(Pack==1) {
                        unsigned lo;
                        asm("{ .reg .b16 h0,h1; .reg .f32 a0,a1,r0,r1; .reg .b64 xy,ab,rr; "
                            "mov.b32 {h0,h1},%3; cvt.f32.f16 a0,h0; cvt.f32.f16 a1,h1; "
                            "mov.b64 xy,{%1,%2}; mov.b64 ab,{a0,a1}; sub.rn.f32x2 rr,xy,ab; "
                            "mov.b64 {r0,r1},rr; cvt.rn.f16x2.f32 %0,r1,r0; }"
                            : "=r"(lo):"f"(a),"f"(b),"r"(high));
                        return lo;
                      } else return pairresidual(a,b,high);
                    }
                    const float ar = __half2float(__float2half_rn(a));
                    const float br = __half2float(__float2half_rn(b));
                    constexpr float correction_scale = (Direct && !Scaled) ? 1.f : 2048.f;
                    return packed((a-ar)*correction_scale,(b-br)*correction_scale);
                };
                correction = AFragment{{residual(left[0],left[1],p.x[0]),residual(left[2],left[3],p.x[1]),
                     residual(right[0],right[1],p.x[2]),residual(right[2],right[3],p.x[3])}};
            }
            #pragma unroll
            for(int d=0;d<D/8;d+=Paired?2:1) {
                if constexpr (Paired) {
                    const auto pair=load_b_pair<D,true>(vs,key*16,d*8,lane);
                    const BFragment first_v{{pair.x[0],pair.x[1]}}, second_v{{pair.x[2],pair.x[3]}};
                    mma(output[d],p,first_v);
                    mma(output[d+1],p,second_v);
                    if constexpr (Compensated && Direct) {
                        mma(output[d],correction,first_v);
                        mma(output[d+1],correction,second_v);
                    } else if constexpr (Compensated) {
                        Accumulator first_c{}, second_c{};
                        mma(first_c,correction,first_v);
                        mma(second_c,correction,second_v);
                        #pragma unroll
                        for (int u=0;u<4;++u) {
                            output[d].x[u]+=first_c.x[u]*(1.f/2048.f);
                            output[d+1].x[u]+=second_c.x[u]*(1.f/2048.f);
                        }
                    }
                } else {
                    const auto values=load_b<D,true>(vs,key*16,d*8,lane);
                    mma(output[d],p,values);
                    if constexpr (Compensated && Direct) {
                        mma(output[d],correction,values);
                    } else if constexpr (Compensated) {
                        Accumulator extra{};
                        mma(extra,correction,values);
                        #pragma unroll
                        for (int u=0;u<4;++u) output[d].x[u]+=extra.x[u]*(1.f/2048.f);
                    }
                }
            }
        }
        if constexpr (Prefetch==1)
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        if constexpr(!Pipeline) __syncthreads();
    }
    if constexpr(Defer) {l0=warp_sum(l0);l1=warp_sum(l1);}
    if constexpr(Pass==1) {
      bool unsafe=!(l0>=0.001f && l1>=0.001f && l0<1048576.f && l1<1048576.f);
      #pragma unroll
      for(int d=0;d<D/8;++d) {
        #pragma unroll
        for(int u=0;u<4;++u) unsafe=unsafe || !isfinite(output[d].x[u]);
      }
      const bool retry=__syncthreads_or(unsafe);
      if(threadIdx.x==0) flags[blockIdx.y*gridDim.x+blockIdx.x]=retry;
    }
    constexpr float final_scale = Scaled ? (1.f/2048.f) : 1.f;
    const float r0=final_scale/l0, r1=final_scale/l1;
    #pragma unroll
    for(int d=0;d<D/8;++d) {
        const int col=d*8+lane%4*2;
        const auto& x=output[d].x;
        if(first<nq) *reinterpret_cast<unsigned*>(o+first*D+col)=packed(x[0]*r0,x[1]*r0);
        if(first+8<nq) *reinterpret_cast<unsigned*>(o+(first+8)*D+col)=packed(x[2]*r1,x[3]*r1);
        if constexpr (Compensated && Save) if (saved_o) {
            if (first<nq) *reinterpret_cast<float2*>(saved_o+first*D+col)=make_float2(x[0]*r0,x[1]*r0);
            if (first+8<nq) *reinterpret_cast<float2*>(saved_o+(first+8)*D+col)=make_float2(x[2]*r1,x[3]*r1);
        }
    }
    if(Save && lse && lane%4==0) {
        if(first<nq) lse[first]=m0*0.6931471805599453f+logf(l0);
        if(first+8<nq) lse[first+8]=m1*0.6931471805599453f+logf(l1);
    }
}

template<int D,int W,int N,bool P,bool C,bool Skip,bool Full=false,bool Paired=false,bool Compensated=false,bool Direct=false,bool Scaled=false,bool CacheAll=false,int Order=0,int MinBlocks=1,int Margin=0,bool Save=true,bool Defer=false,bool Static=false,int Pack=0,int Prefetch=0,int Tree=0,int FixedLength=0,int Pass=0>
void launch(const at::Tensor& q,const at::Tensor& k,const at::Tensor& v,
            at::Tensor& o,at::Tensor& lse,float scale,float* saved_o=nullptr) {
    constexpr int needed_q=16*W, needed_kv=2*N*((P || Prefetch==1)?2:1);
    constexpr int bytes = D*sizeof(Half)*(needed_q>needed_kv?needed_q:needed_kv);
    auto kernel=forward<D,W,N,P,C,Skip,Full,Paired,Compensated,Direct,Scaled,CacheAll,Order,MinBlocks,Margin,Save,Defer,Static,Pack,Prefetch,Tree,FixedLength,Pass>;
    if constexpr (!Static && bytes>48*1024)
        C10_CUDA_CHECK(cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes));
    kernel<<<dim3((q.size(2)+needed_q-1)/needed_q,q.size(0)*q.size(1)),32*W,Static?0:bytes,
             c10::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const Half*>(q.data_ptr<at::Half>()),
        reinterpret_cast<const Half*>(k.data_ptr<at::Half>()),
        reinterpret_cast<const Half*>(v.data_ptr<at::Half>()),
        reinterpret_cast<Half*>(o.data_ptr<at::Half>()),lse.data_ptr<float>(),saved_o,
        q.size(1),k.size(1),q.size(2),k.size(2),scale,nullptr);
}

template<int D>
void launch_spec(const at::Tensor& q,const at::Tensor& k,const at::Tensor& v,at::Tensor& o,at::Tensor& lse,double scale) {
 constexpr int W=4,N=32,bytes=2*N*2*D*sizeof(Half);
 const dim3 grid((q.size(2)+63)/64,q.size(0)*q.size(1));
 auto flags=at::empty({static_cast<long>(grid.x)*grid.y},q.options().dtype(at::kByte));
 auto first=forward<D,W,N,true,true,false,true,true,true,true,false,false,4,3,4,false,true,false,0,0,7,0,1>;

 const auto stream=c10::cuda::getCurrentCUDAStream();
 first<<<grid,128,bytes,stream>>>(reinterpret_cast<const Half*>(q.data_ptr<at::Half>()),reinterpret_cast<const Half*>(k.data_ptr<at::Half>()),reinterpret_cast<const Half*>(v.data_ptr<at::Half>()),reinterpret_cast<Half*>(o.data_ptr<at::Half>()),nullptr,nullptr,q.size(1),k.size(1),q.size(2),k.size(2),scale,flags.data_ptr<unsigned char>());
 spec_exact::forward_tiles<D><<<grid,128,0,stream>>>(reinterpret_cast<const Half*>(q.data_ptr<at::Half>()),reinterpret_cast<const Half*>(k.data_ptr<at::Half>()),reinterpret_cast<const Half*>(v.data_ptr<at::Half>()),reinterpret_cast<Half*>(o.data_ptr<at::Half>()),q.size(1),k.size(1),q.size(2),k.size(2),true,(double)scale,flags.data_ptr<unsigned char>());
}

template<int D,int W,int N,bool P,bool Skip=false>
void dispatch(const at::Tensor& q,const at::Tensor& k,const at::Tensor& v,
              at::Tensor& o,at::Tensor& lse,bool causal,float scale) {
    if(causal) launch<D,W,N,P,true,Skip>(q,k,v,o,lse,scale);
    else launch<D,W,N,P,false,Skip>(q,k,v,o,lse,scale);
}
}  // namespace registers
