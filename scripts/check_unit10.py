"""Portable simulation checker. References enter only after independent runs."""
import argparse,csv,hashlib,json,math,os,shutil,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def rows(path):
 with path.open() as f:return list(csv.DictReader(f))
def values(path):
 r=rows(path);v={x['key']:float(x['value']) for x in r}
 if len(v)!=len(r) or not v or not all(math.isfinite(x) for x in v.values()):raise ValueError('simulation key inventory/nonfinite')
 return v
def exact(key):
 return (key.startswith(('state','gamma_state','poisson_state','start','end','fingerprint')) or key in {'index','college','offer','full_count','observed','n','replicate','uniform_draws','n0','n1','sum0','sum1','full_sum0','full_sum1'} or key.endswith(('_valid','_reject','_cover','/attempted','/valid','/failures','/rejections','/covered','/available','/first_grid_n')) or key in {'simulation/cases','simulation/colleges','simulation/replicates'})
def close(a,b,key):
 if not math.isfinite(a) or not math.isfinite(b):raise ValueError('nonfinite simulation comparison '+key)
 if exact(key):
  if a!=b or not a.is_integer():raise ValueError('simulation integer differs '+key+': '+repr(a)+' '+repr(b))
 elif not math.isclose(a,b,rel_tol=1e-6 if '/se_' in key or key.endswith(('/se','_se')) else 1e-8,abs_tol=1e-9):raise ValueError('simulation numerical differs '+key+': '+repr(a)+' '+repr(b))
def compare(a,b):
 if set(a)!=set(b):raise ValueError('simulation summary key inventory')
 for k in a:close(float(a[k]),float(b[k]),k)
def compare_table(a,b):
 x,y=rows(a),rows(b)
 if not x or len(x)!=len(y) or list(x[0])!=list(y[0]):raise ValueError('simulation table row/schema inventory '+str(a))
 for i,(r,s) in enumerate(zip(x,y)):
  for k in r:
   if k in {'case_id','law'} or r[k]=='' or s[k]=='':
    if r[k]!=s[k]:raise ValueError('simulation raw/blank differs '+str(i)+' '+k)
   else:close(float(r[k]),float(s[k]),k)
def execute(out,base_r=False,root=ROOT):
 if out.exists():raise ValueError('fresh simulation output directory required')
 from verify_companion import boundary
 boundary(root);contract=json.loads((root/'ordinary/model-specs/unit10-contract.json').read_text());settings={r['key']:float(r['value']) for r in rows(root/'ordinary/model-specs/unit10-settings.csv')}
 if settings!=contract['settings']:raise ValueError('simulation human/machine contract differs')
 out.mkdir(parents=True);sandbox=out/'inputs/model-specs';sandbox.mkdir(parents=True)
 for name in ['unit10-contract.json','unit10-settings.csv','unit10-cases.csv']:shutil.copy2(root/'ordinary/model-specs'/name,sandbox/name)
 outputs=[];runs=[];rscript=shutil.which('Rscript');env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
 if base_r and not rscript:raise ValueError('actual base R required')
 for label,filename in [('numpy','unit10_numpy.py'),('stdlib','unit10_stdlib.py'),('base_r','unit10_base_r.R')]:
  if label=='base_r' and not base_r:continue
  output=out/('unit10_'+label+'.csv');cmd=([rscript,'--vanilla'] if label=='base_r' else [sys.executable])+[str(root/'ordinary/source'/filename),str(sandbox.parent),str(output)];start=time.monotonic();p=subprocess.run(cmd,env=env,capture_output=True,text=True,timeout=240);log=out/(label+'.log');log.write_text(p.stdout+p.stderr)
  if p.returncode or 'UNIT10_'+label.upper()+'_OK' not in p.stdout:raise ValueError('simulation route failed; inspect '+str(log))
  if outputs:
   compare(values(outputs[0]),values(output))
   for suffix in ['vectors','fixture','replicates','draws']:compare_table(outputs[0].with_name(outputs[0].stem+'_'+suffix+'.csv'),output.with_name(output.stem+'_'+suffix+'.csv'))
  outputs.append(output);runs.append({'route':label,'command':cmd,'exit_code':p.returncode,'seconds':round(time.monotonic()-start,3),'log':log.name,'log_sha256':hashlib.sha256(log.read_bytes()).hexdigest()});print('MODEL_BASED_ROUTE_OK unit10 route='+label,flush=True)
 # No checking reference exists inside any analyzer input directory.
 reference=root/'ordinary/expected-results';compare(values(reference/'unit10.csv'),values(outputs[0]))
 for suffix in ['vectors','fixture']:compare_table(reference/('unit10-'+suffix+'.csv'),outputs[0].with_name(outputs[0].stem+'_'+suffix+'.csv'))
 v=values(outputs[0]);rr=rows(outputs[0].with_name(outputs[0].stem+'_replicates.csv'));draws=rows(outputs[0].with_name(outputs[0].stem+'_draws.csv'))
 if len(rr)!=int(v['simulation/cases']*v['simulation/replicates']) or any(float(x['uniform_draws'])>settings['uniform_budget'] for x in draws):raise ValueError('simulation repetition/budget inventory')
 report={'status':'success','case':'unit10','routes':len(outputs),'summary_keys':len(v),'cases':int(v['simulation/cases']),'replicates_per_case':int(v['simulation/replicates']),'replicate_rows':len(rr),'vectors':1000,'complete_tiny_fixture_rows':16,'draw_audit_rows':len(draws),'analyzer_root_excludes_expected_hidden':True,'hypothetical_study_not_world_draw':True,'runs':runs,'outputs':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.glob('*.csv')},'remote_ci_claimed':False}
 (out/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(('MODEL_BASED_CASE_OK' if base_r else 'MODEL_BASED_NUMERIC_OK')+' unit10 paths='+str(len(outputs)),flush=True);return report
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--base-r',action='store_true');p.add_argument('--numeric',action='store_true');p.add_argument('--outdir',type=Path,required=True);a=p.parse_args()
 try:execute(a.outdir.resolve(),a.base_r)
 except (ValueError,OSError,subprocess.SubprocessError) as e:sys.exit('UNIT10_CHECK_ERROR '+str(e))
