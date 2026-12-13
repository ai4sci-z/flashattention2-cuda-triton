"""Profile the actual public wrapper; warmup/metadata are outside capture range."""
import argparse,hashlib,importlib,json,os,pathlib
parser=argparse.ArgumentParser()
parser.add_argument('backend',choices=['cuda','triton'])
parser.add_argument('heads',nargs='?',type=int,default=32)
parser.add_argument('--triton-mode',choices=['fast','exact'],default='exact')
parser.add_argument('--triton-config',type=int,choices=range(6))
parser.add_argument('--validate-only',action='store_true')
args=parser.parse_args()
if args.heads<1:parser.error('heads must be positive')
if args.triton_config is not None and (args.backend!='triton' or args.triton_mode!='fast'):
 parser.error('--triton-config requires triton --triton-mode fast')
shape=(1,args.heads,4096,128)
if args.validate_only:
 print(json.dumps({'kind':'cpu_validation','shape':shape,'args':vars(args),'GPU_used':False,'validated':True}));raise SystemExit(0)
os.environ['FA2_TRITON_MODE']=args.triton_mode
import torch
import triton
from fa2 import attention
impl=importlib.import_module('fa2.'+args.backend)
module_file=pathlib.Path(impl.__file__).resolve()
root=next(p for p in module_file.parents if (p/'src/fa2').is_dir())
files=[p for d in (root/'src/fa2',root/'csrc') if d.exists() for p in d.rglob('*')
       if p.is_file() and p.suffix in ('.py','.cu','.cuh','.cpp')]
binary=[]
if args.backend=='cuda':
 ext=impl._extension();binary.append(pathlib.Path(ext.__file__).resolve())
 ninja=binary[0].parent/'build.ninja'
 if ninja.exists():binary.append(ninja)
elif args.triton_mode=='fast' and args.triton_config is not None:
 impl._fwd.configs=[impl.CONFIGS[args.triton_config]]
torch.manual_seed(9421)
qkv=tuple(torch.randn(shape,device='cuda',dtype=torch.float16) for _ in range(3))
warmups=1 if args.backend=='triton' and args.triton_mode=='exact' else 6
with torch.no_grad():
 for _ in range(warmups):attention(*qkv,causal=True,backend=args.backend)
torch.cuda.synchronize()
config=getattr(getattr(impl,'_fwd',None),'best_config',None) if args.backend=='triton' and args.triton_mode=='fast' else None
metadata={'kind':'profile_metadata','backend':args.backend,'shape':shape,'dtype':'FP16','causal':True,
 'scale':128**-.5,'seed':9421,'input_requires_grad':False,'imported_module':str(module_file),'root':str(root),
 'torch':torch.__version__,'triton':triton.__version__,'gpu':torch.cuda.get_device_name(),
 'device_capability':torch.cuda.get_device_capability(),'warmup_calls':warmups,'profiled_public_wrapper_calls':1,
 'triton_mode':args.triton_mode if args.backend=='triton' else None,'forced_triton_config_index':args.triton_config,
 'selected_triton_config':({**config.kwargs,'num_warps':config.num_warps,'num_stages':config.num_stages} if config else None),
 'runtime':{k:v for k,v in os.environ.items() if k.startswith(('FA2_','P2_')) or k=='CUDA_VISIBLE_DEVICES'},
 'sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files+binary},
 'scope':'Nsight replay metrics are separate from unprofiled timing. First matched CUDA kernel is Pass1; retry kernel must be profiled separately for complete breakdown.'}
print(json.dumps(metadata),flush=True)
torch.cuda.profiler.start()
with torch.no_grad():out=attention(*qkv,causal=True,backend=args.backend)
torch.cuda.synchronize()
torch.cuda.profiler.stop()
print(json.dumps({'kind':'profile_complete','backend':args.backend,'output_shape':list(out.shape),'finite':bool(torch.isfinite(out).all())}),flush=True)
