"""Seeded FP64 SDPA regression across numerical ranges and attention branches."""
import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.functional import scaled_dot_product_attention as sdpa
from fa2 import attention, attention_varlen

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--backend", choices=["cuda", "triton"], required=True)
p.add_argument("--mode", choices=["exact", "fast"], default="exact")
p.add_argument("--seed", type=int, default=6041)
p.add_argument("--cases", type=int, default=40)
a = p.parse_args()
if a.cases < 1:
    p.error("--cases must be positive")
os.environ["FA2_TRITON_MODE"] = a.mode
torch.manual_seed(a.seed)
entry = Path(importlib.import_module("fa2." + a.backend).__file__).resolve()
root = next(x for x in entry.parents if (x/"src/fa2").is_dir())
def emit(x):
    print(json.dumps(x, allow_nan=False), flush=True)
emit({"kind":"metadata","backend":a.backend,"mode":a.mode,"seed":a.seed,
      "GPU":torch.cuda.get_device_name(),"CUDA_VISIBLE_DEVICES":os.getenv("CUDA_VISIBLE_DEVICES"),
      "source_sha256":{str(f.relative_to(root)):hashlib.sha256(f.read_bytes()).hexdigest()
                       for d in ["src","csrc"] for f in (root/d).rglob("*")
                       if f.is_file() and "__pycache__" not in f.parts},
      "script_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
      "reference":"SDPA MATH FP64 output/gradient rounded toFP16; GQA gradients accumulated before rounding",
      "tolerance":"|reference|<=.02 abs<=2e-5; otherwise relative<=1e-3; pure relative separately counted"})
cases = []
for i in range(a.cases):
    b = [1,2,3][i%3]
    h,hk = [(1,1),(3,1),(6,2),(8,1),(6,3),(4,4)][i%6]
    d = [32,64,128][(i//3)%3]
    nq = [1,2,7,17,31,33,65,127,129,257][i%10]
    causal = i%2 == 0
    nk = nq if causal else [3,11,37,67,131][i%5]
    scale = [None,0.,-.125,.03,1.,-2.,1e-6,8.][i%8]
    amp = [1.,4.,16.,.0625][(i//4)%4]
    vamp = [1.,32.,.03125][i%3]
    cases.append((b,h,hk,nq,nk,d,causal,scale,amp,vamp))
failures=0
for index,(b,h,hk,nq,nk,d,causal,scale,amp,vamp) in enumerate(cases):
    torch.manual_seed(a.seed+index)
    values=[torch.randn(shape,device="cuda",dtype=torch.float16)*factor for shape,factor in
            [((b,h,nq,d),amp),((b,hk,nk,d),amp),((b,hk,nk,d),vamp)]]
    if index%3==0:
        values=[x.transpose(-1,-2).contiguous().transpose(-1,-2) for x in values]
    q,k,v=[x.detach().requires_grad_() for x in values]
    do=torch.randn_like(q)
    out=attention(q,k,v,backend=a.backend,causal=causal,scale=scale)
    got=(out,*torch.autograd.grad(out,(q,k,v),do))
    qr,kr,vr=[x.detach().double().requires_grad_() for x in values]
    with sdpa_kernel(SDPBackend.MATH):
        ref=sdpa(qr,kr.repeat_interleave(h//hk,1),vr.repeat_interleave(h//hk,1),is_causal=causal,scale=scale).half()
    want=(ref,*(x.half() for x in torch.autograd.grad(ref,(qr,kr,vr),do)))
    emit({"kind":"case","index":index,"B":b,"H":h,"HK":hk,"NQ":nq,"NK":nk,"D":d,
          "causal":causal,"scale":scale,"amp":amp,"vamp":vamp,"strides":[list(x.stride()) for x in values]})
    for name,g,r in zip(["O","dQ","dK","dV"],got,want):
        gf,rf=g.detach().double(),r.detach().double()
        diff=(gf-rf).abs();mag=rf.abs();finite=torch.isfinite(gf)&torch.isfinite(rf)
        bad=(~finite)|torch.where(mag<=.02,diff>2e-5,diff>mag*1e-3)
        pure=finite&(mag>0)&(diff>=mag*1e-3)
        count=int(bad.sum());failures+=count
        emit({"kind":"measurement","index":index,"tensor":name,"violations":count,
              "nonfinite":int((~finite).sum()),"pure_relative_ge_1e_3":int(pure.sum()),
              "abs_max":float(diff[finite].max()) if bool(finite.any()) else None,"passed":count==0})
emit({"kind":"summary","cases":len(cases),"measurements":4*len(cases),"violations":failures,"passed":failures==0})
if failures:raise SystemExit(1)
