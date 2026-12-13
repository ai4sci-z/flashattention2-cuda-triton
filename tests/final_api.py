"""Strict public dense/packed API coverage for selected build. Raw JSONL only."""
import argparse,hashlib,json,math,os,pathlib,sys
parser=argparse.ArgumentParser();parser.add_argument('backend',choices=['cuda','triton']);parser.add_argument('--validate-only',action='store_true');args=parser.parse_args()
dense=[dict(name=f'dense-{i}',B=b,H=h,HK=hk,N=n,NK=nk,D=d,causal=c,scale=scale,layout=layout)
 for i,(b,h,hk,n,nk,d,c,scale,layout) in enumerate([
  (1,2,2,17,17,32,False,None,'contiguous'),
  (2,4,1,67,91,64,False,.07,'noncontiguous'),
  (2,4,2,131,131,128,True,None,'misaligned'),
  (1,4,1,64,64,128,True,None,'contiguous'),
  (2,4,2,128,128,128,True,None,'noncontiguous'),
  (1,2,1,65,65,128,True,0.,'misaligned'),
  (1,4,2,37,53,32,False,-.125,'contiguous'),
  (1,4,4,33,33,64,True,2.,'noncontiguous')])]
packed=[dict(name='packed-causal-gqa-fast-and-tail',H=4,HK=2,D=128,causal=True,scale=None,qlens=[1,17,64,128],klens=[1,17,64,128],offset_kind='cuda_int32'),
 dict(name='packed-unequal-gqa',H=4,HK=1,D=64,causal=False,scale=.125,qlens=[1,9,33],klens=[7,13,41],offset_kind='list'),
 dict(name='packed-causal-custom-scale',H=4,HK=1,D=32,causal=True,scale=-.25,qlens=[3,31,67],klens=[3,31,67],offset_kind='cpu_int64')]
if args.validate_only:
 assert all(c['H']%c['HK']==0 and c['D'] in (32,64,128) for c in dense+packed)
 assert all(not c['causal'] or c['N']==c['NK'] for c in dense)
 assert all(not c['causal'] or c['qlens']==c['klens'] for c in packed)
 print(json.dumps({'GPU_used':False,'dense':dense,'packed':packed,'graph_replay_states':['clean','amp16','clean','amp4','v32','amp16','clean'],'validation_passed':True}));raise SystemExit(0)
import torch,importlib
from torch.nn.attention import sdpa_kernel,SDPBackend
from torch.nn.functional import scaled_dot_product_attention as sdpa
from fa2 import attention,attention_varlen
impl=importlib.import_module('fa2.'+args.backend);root=next(p for p in pathlib.Path(impl.__file__).resolve().parents if (p/'src/fa2').is_dir())
source=[p for d in (root/'src',root/'csrc') if d.exists() for p in d.rglob('*') if p.is_file() and '__pycache__' not in p.parts]
binary=[]
if args.backend=='cuda':
 ext=impl._extension();binary=[pathlib.Path(ext.__file__)]
print(json.dumps({'kind':'metadata','backend':args.backend,'root':str(root),'torch':torch.__version__,'device':torch.cuda.get_device_name(),
 'near_zero_threshold':.02,'near_zero_atol':2e-5,'far_rtol':1e-3,'reference':'FP64 PyTorch SDPA MATH, rounded to FP16',
 'runtime':{k:v for k,v in os.environ.items() if k.startswith(('FA2_','P2_')) or k=='CUDA_VISIBLE_DEVICES'},
 'sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in source+binary}}),flush=True)
total=0
def check(name,actual,ref):
 global total
 diff=(actual.float()-ref.float()).abs();mag=ref.float().abs();finite=torch.isfinite(actual)&torch.isfinite(ref);near=mag<=.02
 bad=((diff>2e-5)&near&finite)|((diff>mag*1e-3)&~near&finite)|~finite
 violations=int(bad.sum());total+=violations
 print(json.dumps({'kind':'measurement','name':name,'elements':actual.numel(),'violations':violations,'nonfinite':int((~finite).sum()),
  'abs_max':float(diff.max()),'near_abs_max':float(diff[near].max()) if near.any() else 0.,
  'far_rel_max':float((diff[~near]/mag[~near]).max()) if (~near).any() else 0.,'passed':violations==0}),flush=True)
def reference(q,k,v,causal,scale):
 g=q.shape[-3]//k.shape[-3]
 with sdpa_kernel(SDPBackend.MATH):return sdpa(q,k.repeat_interleave(g,-3),v.repeat_interleave(g,-3),is_causal=causal,scale=scale)
def make(shape,layout):
 if layout=='noncontiguous':return torch.randn((*shape[:-1],shape[-1]+3),device='cuda',dtype=torch.float16)[...,:shape[-1]].requires_grad_(True)
 if layout=='misaligned':return torch.randn(math.prod(shape)+1,device='cuda',dtype=torch.float16)[1:].view(shape).requires_grad_(True)
 return torch.randn(shape,device='cuda',dtype=torch.float16,requires_grad=True)
def exercise(c,inputs,ref_fn,got_fn):
 refs=tuple(t.detach().double().requires_grad_(True) for t in inputs)
 ref=ref_fn(refs).half();out=got_fn(inputs);grad=torch.randn_like(out)
 check(c['name']+'/O',out,ref)
 actual_grads=torch.autograd.grad(out,inputs,grad);ref_grads=torch.autograd.grad(ref,refs,grad)
 for name,a,r in zip(('dQ','dK','dV'),actual_grads,ref_grads):check(c['name']+'/'+name,a,r.half())
 with torch.no_grad():inference=got_fn(tuple(t.detach() for t in inputs))
 check(c['name']+'/O_inference',inference,ref.detach())
for index,c in enumerate(dense):
 torch.manual_seed(3500+index)
 shapes=((c['B'],c['H'],c['N'],c['D']),(c['B'],c['HK'],c['NK'],c['D']),(c['B'],c['HK'],c['NK'],c['D']))
 inputs=tuple(make(s,c['layout']) for s in shapes)
 print(json.dumps({'kind':'case',**c,'ptr_mod16':[x.data_ptr()%16 for x in inputs],'contiguous':[x.is_contiguous() for x in inputs]}),flush=True)
 exercise(c,inputs,lambda ts:reference(*ts,c['causal'],c['scale']),lambda ts:attention(*ts,backend=args.backend,causal=c['causal'],scale=c['scale']))
for index,c in enumerate(packed):
 torch.manual_seed(3600+index);qoffset=[0];koffset=[0]
 for n in c['qlens']:qoffset.append(qoffset[-1]+n)
 for n in c['klens']:koffset.append(koffset[-1]+n)
 inputs=tuple(make(s,'contiguous') for s in ((qoffset[-1],c['H'],c['D']),(koffset[-1],c['HK'],c['D']),(koffset[-1],c['HK'],c['D'])))
 offsetq,offsetk=qoffset,koffset
 if c['offset_kind']!='list':
  device='cuda' if c['offset_kind']=='cuda_int32' else 'cpu';dtype=torch.int32 if device=='cuda' else torch.int64
  offsetq=torch.tensor(qoffset,device=device,dtype=dtype);offsetk=torch.tensor(koffset,device=device,dtype=dtype)
 print(json.dumps({'kind':'case',**c}),flush=True)
 def ref_fn(ts):
  parts=[]
  for a,b,l,r in zip(qoffset,qoffset[1:],koffset,koffset[1:]):
   x=[t[i:j].transpose(0,1).unsqueeze(0) for t,i,j in ((ts[0],a,b),(ts[1],l,r),(ts[2],l,r))]
   parts.append(reference(*x,c['causal'],c['scale']).squeeze(0).transpose(0,1))
  return torch.cat(parts)
 def got_fn(ts):return attention_varlen(*ts,cu_seqlens_q=offsetq,cu_seqlens_k=offsetk,max_seqlen_q=max(c['qlens']),max_seqlen_k=max(c['klens']),backend=args.backend,causal=c['causal'],scale=c['scale'])
 exercise(c,inputs,ref_fn,got_fn)
# One captured allocation/flag storage is reused while inputs switch repeatedly
# between ordinary and amplified QK. This detects stale retry flags in graphs.
torch.manual_seed(3701)
q0=torch.randn((1,2,128,128),device='cuda',dtype=torch.float16)
k0=torch.randn((1,1,128,128),device='cuda',dtype=torch.float16);v0=torch.randn_like(k0)
static=(q0.clone(),k0.clone(),v0.clone());stream=torch.cuda.Stream()
stream.wait_stream(torch.cuda.current_stream())
with torch.no_grad(),torch.cuda.stream(stream):
 for _ in range(3):warm=attention(*static,backend=args.backend,causal=True)
torch.cuda.current_stream().wait_stream(stream);torch.cuda.synchronize()
graph=torch.cuda.CUDAGraph()
with torch.no_grad(),torch.cuda.graph(graph):captured=attention(*static,backend=args.backend,causal=True)
states=[('clean0',1.,1.),('amp16a',16.,1.),('clean1',1.,1.),('amp4',4.,1.),('v32',1.,32.),('amp16b',16.,1.),('clean2',1.,1.)]
for name,amp,vamp in states:
 current=(q0*amp,k0*amp,v0*vamp)
 for target,value in zip(static,current):target.copy_(value)
 graph.replay();torch.cuda.synchronize()
 with torch.no_grad():ref=reference(*(x.double() for x in current),True,None).half()
 check('graph-reused-flags/'+name,captured,ref)
# Validation errors must be explicit before attempting to dispatch a kernel.
cpu=lambda shape,dtype=torch.float16:torch.zeros(shape,dtype=dtype)
invalid=[('unknown-backend',lambda:attention(cpu((1,1,1,32)),cpu((1,1,1,32)),cpu((1,1,1,32)),backend='unknown')),
 ('empty-sequence',lambda:attention(cpu((1,1,0,32)),cpu((1,1,0,32)),cpu((1,1,0,32)),backend=args.backend)),
 ('bad-head-group',lambda:attention(cpu((1,3,1,32)),cpu((1,2,1,32)),cpu((1,2,1,32)),backend=args.backend)),
 ('bad-dimension',lambda:attention(cpu((1,1,1,48)),cpu((1,1,1,48)),cpu((1,1,1,48)),backend=args.backend)),
 ('causal-unequal',lambda:attention(cpu((1,1,2,32)),cpu((1,1,3,32)),cpu((1,1,3,32)),backend=args.backend,causal=True)),
 ('cpu-inputs',lambda:attention(cpu((1,1,1,32)),cpu((1,1,1,32)),cpu((1,1,1,32)),backend=args.backend)),
 ('bad-offsets',lambda:attention_varlen(cpu((5,2,32)),cpu((5,1,32)),cpu((5,1,32)),cu_seqlens_q=[0,3,2,5],cu_seqlens_k=[0,3,2,5],max_seqlen_q=5,max_seqlen_k=5,backend=args.backend)),
 ('zero-packed-segment',lambda:attention_varlen(cpu((5,2,32)),cpu((5,1,32)),cpu((5,1,32)),cu_seqlens_q=[0,0,5],cu_seqlens_k=[0,0,5],max_seqlen_q=5,max_seqlen_k=5,backend=args.backend)),
 ('infinite-scale',lambda:attention(q0,k0,v0,backend=args.backend,scale=float('inf'))),
 ('nan-scale',lambda:attention(q0,k0,v0,backend=args.backend,scale=float('nan'))),
 ('wrong-dtype',lambda:attention(q0.float(),k0.float(),v0.float(),backend=args.backend))]
for name,invoke in invalid:
 try:invoke()
 except ValueError as error:print(json.dumps({'kind':'invalid','name':name,'passed':True,'exception':str(error)}),flush=True)
 else:
  total+=1;print(json.dumps({'kind':'invalid','name':name,'passed':False}),flush=True)
print(json.dumps({'kind':'summary','cases':len(dense)+len(packed),'measurements':5*(len(dense)+len(packed))+len(states),'invalid_cases':len(invalid),'total_violations':total,'passed':total==0}),flush=True)
raise SystemExit(bool(total))
