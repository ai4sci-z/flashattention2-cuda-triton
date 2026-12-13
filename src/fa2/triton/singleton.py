"""Analytical attention for one query and one KV position.

For finite Q/K/V and finite scale, softmax has exactly one member: O=V,
dQ=dK=0 and dV=sum of dO over Q heads sharing that KV head. This explicit
shape specialization avoids numerical cancellation in the generic backward.
"""
import torch
import triton as tr
import triton.language as tl


@tr.jit
def _singleton_fwd(V,O,H:tl.constexpr,HK:tl.constexpr,D:tl.constexpr):
    head=tl.program_id(0)
    kh=(head//H)*HK+(head%H)//(H//HK)
    d=tl.arange(0,D)
    tl.store(O+head*D+d,tl.load(V+kh*D+d))


@tr.jit
def _singleton_bwd(DO,DQ,DK,DV,H:tl.constexpr,HK:tl.constexpr,D:tl.constexpr):
    head=tl.program_id(0)
    d=tl.arange(0,D)
    tl.store(DQ+head*D+d,tl.full((D,),0,tl.float16))
    group:tl.constexpr=H//HK
    if head%H%group==0:
        kh=(head//H)*HK+(head%H)//group
        accum=tl.full((D,),0,tl.float64)
        for g in range(group):
            accum += tl.load(DO+(head+g)*D+d).to(tl.float64)
        tl.store(DK+kh*D+d,tl.full((D,),0,tl.float16))
        tl.store(DV+kh*D+d,accum)


def forward(q,k,v):
    b,h,_,d=q.shape
    hk=k.shape[1]
    o=torch.empty_like(q)
    _singleton_fwd[(b*h,)](v,o,h,hk,d,num_warps=4)
    # Existing adapter stores third tensor as `o` and second as `lse`.
    # Empty FP32 state is a unique saved-path tag: generic fast LSE is nonempty,
    # exact LSE is FP64. Backward does not depend on mutable environment mode.
    state=torch.empty((0,),device=q.device,dtype=torch.float32)
    return o,state,state


def backward(q,k,v,do):
    b,h,_,d=q.shape
    hk=k.shape[1]
    dq,dk,dv=(torch.empty_like(x) for x in (q,k,v))
    _singleton_bwd[(b*h,)](do,dq,dk,dv,h,hk,d,num_warps=4)
    return dq,dk,dv
