"""Fresh-process controlled timings for the six retained Triton fast configs."""
import argparse,hashlib,importlib.util,json,os,pathlib,subprocess,sys
parser=argparse.ArgumentParser();parser.add_argument('--config',type=int,choices=range(6))
parser.add_argument('--all',action='store_true');parser.add_argument('--validate-only',action='store_true')
parser.add_argument('--repeats',type=int,default=31);parser.add_argument('--graph-replays',type=int,default=12)
parser.add_argument('--warmup-ms',type=int,default=1000);args=parser.parse_args()
configs=[dict(M=m,N=n,num_warps=w,num_stages=s) for m,n,w,s in [(32,32,4,2),(64,32,4,3),(64,64,4,2),(64,64,4,3),(128,64,8,3),(64,128,8,2)]]
if args.repeats<2 or args.graph_replays<2 or args.warmup_ms<0:parser.error('invalid timing arguments')
if args.validate_only:
 print(json.dumps({'kind':'cpu_validation','configs':configs,'shape':[1,32,4096,128],'GPU_used':False,'validated':True}));raise SystemExit(0)
if args.all:
 if args.config is not None:parser.error('choose --all or --config')
 for index in range(6):
  command=[sys.executable,str(pathlib.Path(__file__).resolve()),'--config',str(index),'--repeats',str(args.repeats),'--graph-replays',str(args.graph_replays),'--warmup-ms',str(args.warmup_ms)]
  subprocess.run(command,check=True,env=os.environ.copy())
 raise SystemExit(0)
if args.config is None:parser.error('--config or --all required')
os.environ['FA2_TRITON_MODE']='fast'
import torch,triton
from fa2 import attention
import fa2.triton as impl
module_file=pathlib.Path(impl.__file__).resolve();root=next(p for p in module_file.parents if (p/'src/fa2').is_dir())
selected=impl.CONFIGS[args.config];impl._fwd.configs=[selected]
measure_path=pathlib.Path(__file__).resolve().parents[1]/'benchmarks/compare.py'
spec=importlib.util.spec_from_file_location('p2_acceptance_measure',measure_path);measure_module=importlib.util.module_from_spec(spec);spec.loader.exec_module(measure_module)
files=[p for p in (root/'src/fa2').rglob('*.py') if '__pycache__' not in p.parts]+[measure_path,pathlib.Path(__file__).resolve()]
print(json.dumps({'kind':'autotune_candidate_metadata','config_index':args.config,'requested_config':configs[args.config],
 'shape':[1,32,4096,128],'dtype':'FP16','causal':True,'seed':9421,'mode':'fast','GPU':torch.cuda.get_device_name(),
 'torch':torch.__version__,'triton':triton.__version__,'root':str(root),'pid':os.getpid(),'args':vars(args),
 'runtime':{k:v for k,v in os.environ.items() if k.startswith(('FA2_','P2_')) or k=='CUDA_VISIBLE_DEVICES'},
 'sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
 'scope':'Fast Triton experiment only. Strict default exact-path correctness is not attributed to this performance mode.'}),flush=True)
torch.manual_seed(9421);qkv=tuple(torch.randn((1,32,4096,128),device='cuda',dtype=torch.float16) for _ in range(3))
def fn(q,k,v):return attention(q,k,v,backend='triton',causal=True)
try:
 result=measure_module.measure(fn,qkv,False,args.repeats,args.graph_replays,args.warmup_ms)
except triton.runtime.errors.OutOfResources as error:
 print(json.dumps({'kind':'autotune_candidate_rejected','backend':'triton','mode':'fast','config_index':args.config,
  'requested_config':configs[args.config],'reason_type':'OutOfResources','reason':str(error),
  'timing_available':False}),flush=True)
 raise SystemExit(0)
config=impl._fwd.best_config
print(json.dumps({'kind':'autotune_candidate_measurement','backend':'triton','mode':'fast','config_index':args.config,
 'selected_config':{**config.kwargs,'num_warps':config.num_warps,'num_stages':config.num_stages},**result}),flush=True)
