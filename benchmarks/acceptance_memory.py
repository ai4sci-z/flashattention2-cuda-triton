import argparse,gc,hashlib,importlib,json,os,pathlib,statistics,time
import torch
from fa2 import attention
from torch.nn.attention import SDPBackend,sdpa_kernel
from torch.nn.functional import scaled_dot_product_attention as sdpa

from compare import naive as explicit_attention
def naive(q,k,v):
    return explicit_attention(q,k,v,True)
p=argparse.ArgumentParser();p.add_argument('--backends',nargs='+',default=['cuda','triton','dao-fa2','naive']);p.add_argument('--lengths',nargs='+',type=int,default=[1024,2048,4096,8192]);p.add_argument('--repeats',type=int,default=9);a=p.parse_args()
files=[f for d in ['src','csrc','benchmarks','tests'] for f in pathlib.Path(d).rglob('*') if f.is_file()and'__pycache__'not in str(f)]
print(json.dumps({'kind':'metadata','gpu':torch.cuda.get_device_name(),'torch':torch.__version__,'args':vars(a),'shape':'B1,Hq32,Hkv32,D128,causal,FP16','triton_mode':os.getenv('FA2_TRITON_MODE','exact'),'sha256':{str(f):hashlib.sha256(f.read_bytes()).hexdigest()for f in files}}),flush=True)
for n in a.lengths:
 for name in a.backends:
  for bwd in [False,True]:
   torch.manual_seed(9421);xs=tuple(torch.randn(1,32,n,128,device='cuda',dtype=torch.float16,requires_grad=bwd) for _ in range(3));grad=torch.randn_like(xs[0])
   def fn():
    if name=='naive':out=naive(*xs)
    elif name=='dao-fa2':
     from flash_attn import flash_attn_func
     out=flash_attn_func(*(t.transpose(1,2)for t in xs),causal=True).transpose(1,2)
    else:out=attention(*xs,causal=True,backend=name)
    if bwd:torch.autograd.grad(out,xs,grad)
   for _ in range(2):fn()
   torch.cuda.synchronize();gc.collect();torch.cuda.reset_peak_memory_stats();base=torch.cuda.memory_allocated();fn();torch.cuda.synchronize();peak=torch.cuda.max_memory_allocated()-base
   times=[]
   for _ in range(a.repeats):
    start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True);start.record();fn();end.record();end.synchronize();times.append(start.elapsed_time(end))
   print(json.dumps({'kind':'measurement','backend':name,'mode':'fwd+bwd'if bwd else'fwd','length':n,'median_ms':statistics.median(times),'cv':statistics.stdev(times)/statistics.mean(times),'peak_extra_bytes':peak,'peak_extra_mib':peak/2**20,'samples_ms':times,'timing':'eager CUDA events; two warmups; no graph; input/upstream excluded from memory'}),flush=True)
   del xs,grad;gc.collect();torch.cuda.empty_cache()
