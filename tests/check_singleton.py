#!/usr/bin/env python3
"""Extended analytical singleton and mixed packed API checks for candidate."""
import hashlib,importlib,json,os
from pathlib import Path
import torch
from torch.nn.attention import SDPBackend,sdpa_kernel
from torch.nn.functional import scaled_dot_product_attention as sdpa
from fa2 import attention,attention_varlen

os.environ['FA2_TRITON_MODE']='fast'
impl=importlib.import_module('fa2.triton')
root=next(x for x in Path(impl.__file__).resolve().parents if (x/'src/fa2').is_dir())
checks=0;failures=0

def emit(x):print(json.dumps(x,allow_nan=False),flush=True)
def check(name,a,e,exact=True):
 global checks,failures
 diff=(a.double()-e.double()).abs();mag=e.double().abs()
 finite=torch.isfinite(a)&torch.isfinite(e)
 bad=(~finite)|(diff!=0) if exact else (~finite)|torch.where(mag<=.02,diff>2e-5,diff/mag.clamp_min(1e-300)>1e-3)
 n=int(bad.sum());checks+=1;failures+=n
 emit(dict(kind='measurement',name=name,shape=list(a.shape),exact=exact,violations=n,
           nonfinite=int((~finite).sum()),max_abs=float(diff.detach().max()),passed=n==0))

emit(dict(kind='metadata',root=str(root),module=str(impl.__file__),mode=os.environ.get('FA2_TRITON_MODE'),GPU=torch.cuda.get_device_name(0),CUDA_VISIBLE_DEVICES=os.getenv('CUDA_VISIBLE_DEVICES'),seed=3031,
 source_sha256={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for folder in (root/'src',root/'csrc') for p in folder.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix in ('.py','.cpp','.cu','.cuh')},script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
torch.manual_seed(3031)
shapes=[(1,1,1,32),(2,4,2,64),(3,3,1,128),(2,6,2,32),
        (3,24,8,64),(1,32,1,128),(2,16,2,128),(3,8,1,32),
        (1,3,3,64),(2,6,3,128),(3,32,1,64),(1,24,8,128)]
for index,(b,h,hk,d) in enumerate(shapes):
 for causal in [False,True]:
  scale=[None,0.,-.25,.13][index%4]
  q=torch.randn((b,h,1,d),device='cuda',dtype=torch.half,requires_grad=True)
  k=torch.randn((b,hk,1,d),device='cuda',dtype=torch.half,requires_grad=True)
  v=torch.randn_like(k,requires_grad=True);do=torch.randn_like(q)
  o=attention(q,k,v,backend='triton',causal=causal,scale=scale)
  dq,dk,dv=torch.autograd.grad(o,(q,k,v),do)
  expected_dv=do.double().reshape(b,hk,h//hk,1,d).sum(2).half()
  label=f'singleton-{index}-causal{causal}-scale{scale}'
  emit(dict(kind='case',name=label,B=b,H=h,HK=hk,D=d,ratio=h//hk,scale=scale,causal=causal))
  for name,a,e in [('O',o,v.repeat_interleave(h//hk,1)),('dQ',dq,torch.zeros_like(q)),('dK',dk,torch.zeros_like(k)),('dV',dv,expected_dv)]:check(label+'/'+name,a,e)

for index,(d,h,hk,bounds,causal,scale) in enumerate([
 (64,6,2,[0,1,18,19,38],True,None),
 (128,8,1,[0,1,65,66,83],True,None),
 (32,3,1,[0,1,8,9,20],False,-.13),
 (128,4,2,[0,1,18,19,36],False,0.),
]):
 n=bounds[-1]
 q=torch.randn((n,h,d),device='cuda',dtype=torch.half,requires_grad=True)
 k=torch.randn((n,hk,d),device='cuda',dtype=torch.half,requires_grad=True)
 v=torch.randn_like(k,requires_grad=True);do=torch.randn_like(q)
 o=attention_varlen(q,k,v,cu_seqlens_q=bounds,cu_seqlens_k=bounds,max_seqlen_q=max(b-a for a,b in zip(bounds,bounds[1:])),max_seqlen_k=max(b-a for a,b in zip(bounds,bounds[1:])),backend='triton',causal=causal,scale=scale)
 got=(o,*torch.autograd.grad(o,(q,k,v),do))
 qr,kr,vr=(x.detach().double().requires_grad_() for x in (q,k,v))
 pieces=[]
 with sdpa_kernel(SDPBackend.MATH):
  for a,b in zip(bounds,bounds[1:]):
   pieces.append(sdpa(qr[a:b].transpose(0,1),kr[a:b].repeat_interleave(h//hk,1).transpose(0,1),vr[a:b].repeat_interleave(h//hk,1).transpose(0,1),is_causal=causal,scale=scale).transpose(0,1))
 ref=torch.cat(pieces).half();grads=torch.autograd.grad(ref,(qr,kr,vr),do)
 expected=(ref,*(x.half() for x in grads))
 label=f'packed-mixed-{index}'
 emit(dict(kind='case',name=label,bounds=bounds,H=h,HK=hk,D=d,scale=scale,causal=causal))
 for name,a,e in zip(['O','dQ','dK','dV'],got,expected):check(label+'/'+name,a,e,exact=False)
# Test saved singleton path remains chosen when mutable mode changes.
mode_checks=[]
for begin,end in [('fast','exact'),('exact','fast')]:
 os.environ['FA2_TRITON_MODE']=begin
 q=torch.randn((2,8,1,128),device='cuda',dtype=torch.half,requires_grad=True)
 k=torch.randn((2,2,1,128),device='cuda',dtype=torch.half,requires_grad=True)
 v=torch.randn_like(k,requires_grad=True)
 do=torch.randn_like(q)
 o=attention(q,k,v,backend='triton',causal=True)
 os.environ['FA2_TRITON_MODE']=end
 dq,dk,dv=torch.autograd.grad(o,(q,k,v),do)
 expected=do.double().reshape(2,2,4,1,128).sum(2).half()
 item={'forward_mode':begin,'backward_environment':end,'Oexact':torch.equal(o,v.repeat_interleave(4,1)),'dQzero':bool((dq==0).all()),'dKzero':bool((dk==0).all()),'dVexact':torch.equal(dv,expected)}
 item['passed']=all(item[x] for x in ['Oexact','dQzero','dKzero','dVexact']);mode_checks.append(item)
 print(json.dumps(item),flush=True)
assert all(x['passed'] for x in mode_checks)
print(json.dumps({'summary':'singleton_saved_state_mode_switch','passed':True,'checks':len(mode_checks)}))

torch.cuda.synchronize()
emit(dict(kind='summary',singleton_cases=24,packed_cases=4,measurements=checks,mode_checks=len(mode_checks),violations=failures,passed=failures==0))
if failures:raise SystemExit(1)
