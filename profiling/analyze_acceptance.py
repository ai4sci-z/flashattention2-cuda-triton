"""Summarize raw Nsight CSV without discarding metric units or provenance."""
import argparse,csv,hashlib,io,json,pathlib
parser=argparse.ArgumentParser();parser.add_argument('inputs',nargs='+');parser.add_argument('--output',required=True);args=parser.parse_args()
results=[]
for filename in args.inputs:
 path=pathlib.Path(filename);raw=path.read_text();metadata=[];headers=None;measurements=[]
 for line in raw.splitlines():
  try:
   item=json.loads(line)
   if isinstance(item,dict) and item.get('kind'):metadata.append(item)
  except json.JSONDecodeError:pass
 # NCU omits trailing optional rule columns in metric rows. Parse only the
 # CSV header onward; JSON provenance is retained separately above.
 lines=raw.splitlines();header_start=next((i for i,l in enumerate(lines) if l.startswith('"ID",') and '"Metric Name"' in l),None)
 if header_start is None:raise SystemExit(f'No NCU metric header found: {path}')
 for row in csv.reader(io.StringIO('\n'.join(lines[header_start:]))):
  if 'Metric Name' in row and 'Metric Value' in row:
   headers=row;continue
  if headers is None or len(row)>len(headers) or len(row)<=headers.index('Metric Value'):continue
  row=row+['']*(len(headers)-len(row))
  data=dict(zip(headers,row))
  if not data.get('Metric Name') or data.get('Metric Name')=='Metric Name':continue
  value=data['Metric Value'];numeric=None
  try:numeric=float(value.replace(',','').replace('%',''))
  except ValueError:pass
  measurements.append({'kernel':data.get('Kernel Name',data.get('Kernel','')),'id':data.get('ID'),
   'metric':data['Metric Name'],'unit':data.get('Metric Unit'),'raw_value':value,'numeric_value':numeric})
 if not measurements:raise SystemExit(f'No metric rows found: {path}')
 results.append({'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'metadata':metadata,'metrics':measurements})
out=pathlib.Path(args.output);out.parent.mkdir(parents=True,exist_ok=True)
out.write_text(json.dumps({'kind':'profile_summary','scope':'Profiler replay metrics, not unprofiled full-operator timings. Units retained exactly; each file must be matched to its profile_metadata root/hash/mode.','inputs':results},indent=2))
print(json.dumps({'files':len(results),'metric_rows':sum(len(r['metrics']) for r in results),'output':str(out)}))
