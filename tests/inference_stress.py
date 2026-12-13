"""Strict inference stress for selected fast CUDA branch; emits raw JSONL."""
import argparse,hashlib,json,math,os,pathlib,sys
p=argparse.ArgumentParser();p.add_argument('--validate-only',action='store_true');p.add_argument('--backend',choices=['cuda','triton'],default='cuda');p.add_argument('--case',action='append');a=p.parse_args()
cases=[{'name':f'n{n}-amp{amp}-gqa{h}:{hk}-v{vamp}','B':b,'H':h,'HK':hk,'N':n,'D':128,'amp':amp,'vamp':vamp,'seed':2701+i} for i,(b,h,hk,n,amp,vamp) in enumerate([(1,4,4,512,1.,1.),(1,4,1,512,1.,1.),(2,4,1,512,4.,1.),(1,4,4,512,16.,1.),(1,4,4,512,1.,32.),(1,2,2,4096,1.,1.),(1,2,1,4096,4.,1.),(1,2,2,4096,16.,1.),(1,2,1,4096,1.,32.)])]
if a.case:cases=[c for c in cases if c['name'] in a.case]
if a.validate_only:
 assert cases and all(c['H']%c['HK']==0 and c['N']%64==0 and c['D']==128 for c in cases)
 print(json.dumps({'cases':cases,'validation_passed':True,'GPU_used':False}));raise SystemExit(0)
import torch
from torch.nn.attention import sdpa_kernel,SDPBackend
from torch.nn.functional import scaled_dot_product_attention as sdpa
from fa2 import attention
import importlib
impl=importlib.import_module('fa2.'+a.backend);root=next(p for p in pathlib.Path(impl.__file__).resolve().parents if (p/'src/fa2').is_dir())
files=[f for folder in [root/'src',root/'csrc'] if folder.exists() for f in folder.rglob('*') if f.is_file() and '__pycache__' not in f.parts]
print(json.dumps({'kind':'metadata','dtype':'FP16','causal':True,'near_zero_threshold':.02,'near_abs_tolerance':2e-5,'far_relative_tolerance':1e-3,'backend':a.backend,'root':str(root),'runtime':{k:v for k,v in os.environ.items() if k.startswith(('P2_','FA2_')) or k=='CUDA_VISIBLE_DEVICES'},'sha256':{str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in files}}),flush=True)
violations=0
for c in cases:
 torch.manual_seed(c['seed']);shape=(c['B'],c['H'],c['N'],c['D']);kvshape=(c['B'],c['HK'],c['N'],c['D'])
 q=(torch.randn(shape,device='cuda',dtype=torch.float16)*c['amp']).contiguous();k=(torch.randn(kvshape,device='cuda',dtype=torch.float16)*c['amp']).contiguous();v=(torch.randn(kvshape,device='cuda',dtype=torch.float16)*c['vamp']).contiguous()
 with torch.no_grad():got=attention(q,k,v,backend=a.backend,causal=True)
 total=0;max_abs=0.;near_max=0.;far_max=0.;nonfinite=0
 for b in range(c['B']):
  for h in range(c['H']):
   kh=h//(c['H']//c['HK'])
   with sdpa_kernel(SDPBackend.MATH):ref=sdpa(q[b:b+1,h:h+1].double(),k[b:b+1,kh:kh+1].double(),v[b:b+1,kh:kh+1].double(),is_causal=True).half()
   actual=got[b:b+1,h:h+1];diff=(actual.float()-ref.float()).abs();mag=ref.float().abs();finite=torch.isfinite(actual)&torch.isfinite(ref);near=mag<=.02;far=~near
   nf=int((~finite).sum());bad=int(((diff>2e-5)&near&finite).sum())+int(((diff>mag*1e-3)&far&finite).sum())+nf
   total+=bad;nonfinite+=nf;max_abs=max(max_abs,float(diff.max()));near_max=max(near_max,float(diff[near].max()) if near.any() else 0.);far_max=max(far_max,float((diff[far]/mag[far]).max()) if far.any() else 0.)
 violations+=total;print(json.dumps({'kind':'case',**c,'violations':total,'nonfinite':nonfinite,'abs_max':max_abs,'near_abs_max':near_max,'far_rel_max':far_max,'passed':total==0}),flush=True)
print(json.dumps({'kind':'summary','total_violations':violations,'passed':violations==0}),flush=True)
raise SystemExit(bool(violations))
