"""Independent-route ordinal checker; expected values are read only after fitting."""
import argparse,csv,hashlib,json,math,os,shutil,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def values(path):
 with path.open() as stream:rows=list(csv.DictReader(stream))
 v={r['key']:float(r['value']) for r in rows}
 if len(rows)!=len(v) or not all(math.isfinite(x) for x in v.values()):raise ValueError('duplicate/nonfinite ordinal keys')
 return v
def close(a,b,key):
 if not math.isclose(a,b,rel_tol=1e-6 if '/se_' in key else 1e-8,abs_tol=1e-9):raise ValueError('ordinal disagreement '+key+': '+repr(a)+' '+repr(b))
def compare(a,b):
 if set(a)!=set(b):raise ValueError('ordinal output key inventory')
 for k in a:
  if k.startswith('n/') or k.endswith(('/n','/item_n','/high_n','/responded','_df')):
   if a[k]!=b[k]:raise ValueError('ordinal integer mismatch '+k)
  else:close(a[k],b[k],k)
def rows(path):
 with path.open() as stream:return list(csv.DictReader(stream))
def tables(a,b):
 x,y=rows(a),rows(b)
 if len(x)!=len(y) or not x or list(x[0])!=list(y[0]):raise ValueError('ordinal audit row/schema differs')
 for left,right in zip(x,y):
  for key in left:
   if key in {'student_id','college_id','mode','st2_raw'} or left[key]=='' or right[key]=='':
    if left[key]!=right[key]:raise ValueError('ordinal raw/blank field differs '+key)
   else:close(float(left[key]),float(right[key]),key)
def preserve(root,path):
 b={r['student_id']:r for r in rows(root/'ordinary/data/anchor_baseline.csv')};f={r['student_id']:r for r in rows(root/'ordinary/data/anchor_followup.csv') if r['wave_month']=='3'};audit=rows(path)
 if [r['student_id'] for r in audit]!=sorted(b):raise ValueError('ordinal complete roster inventory')
 for r in audit:
  sid=r['student_id']
  if any(r[k]!=b[sid][k] for k in ['college_id','offer']) or any(r[k]!=f[sid][k] for k in ['responded','mode']) or r['st2_raw']!=f[sid]['st2']:raise ValueError('ordinal raw row changed')
  included=int(f[sid]['responded']=='1' and bool(f[sid]['st2']))
  if int(r['fit_included'])!=included:raise ValueError('ordinal inclusion changed')
  pp=[r['prob'+str(j)] for j in range(1,6)]
  if included:
   if any(float(p)<0 or float(p)>1 for p in pp) or not math.isclose(sum(map(float,pp)),1,abs_tol=1e-12):raise ValueError('invalid ordinal prediction')
  elif any(pp):raise ValueError('excluded row incorrectly labeled fitted')
def execute(out,base_r=False,root=ROOT):
 if out.exists():raise ValueError('fresh ordinal output directory required')
 out.mkdir(parents=True);sandbox=out/'inputs';sandbox.mkdir()
 for name in ['data','model-specs']:shutil.copytree(root/'ordinary'/name,sandbox/name)
 runs=[];outputs=[];env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1');rscript=shutil.which('Rscript')
 if base_r and not rscript:raise ValueError('actual R required')
 for route,filename in [('numpy','unit05_numpy.py'),('stdlib','unit05_stdlib.py'),('base_r','unit05_base_r.R')]:
  if route=='base_r' and not base_r:continue
  path=out/('unit05_'+route+'.csv');cmd=([rscript,'--vanilla'] if route=='base_r' else [sys.executable])+[str(root/'ordinary/source'/filename),str(sandbox),str(path)];start=time.monotonic();p=subprocess.run(cmd,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=120);log=out/(route+'.log');log.write_text(p.stdout)
  if p.returncode or 'UNIT05_'+route.upper()+'_OK' not in p.stdout:raise ValueError('ordinal route failed; inspect '+str(log))
  v=values(path)
  if outputs:compare(values(outputs[0]),v)
  for suffix in ['people','groups']:
   audit=path.with_name(path.stem+'_'+suffix+'.csv')
   if not audit.is_file():raise ValueError('missing ordinal audit '+suffix)
   if outputs:tables(outputs[0].with_name(outputs[0].stem+'_'+suffix+'.csv'),audit)
  preserve(root,path.with_name(path.stem+'_people.csv'));outputs.append(path);runs.append({'route':route,'command':cmd,'seconds':round(time.monotonic()-start,3),'exit_code':p.returncode,'log':log.name,'log_sha256':hashlib.sha256(log.read_bytes()).hexdigest()});print('MODEL_BASED_ROUTE_OK unit05 route='+route,flush=True)
 compare(values(root/'ordinary/expected-results/unit05.csv'),values(outputs[0]))
 tables(root/'ordinary/expected-results/unit05-groups.csv',outputs[0].with_name(outputs[0].stem+'_groups.csv'))
 # Closed-form intercept-only fixture, independent of every optimizer.
 v=values(outputs[0]);expected=[math.log(p/(1-p)) for p in [.1,.3,.7,.9]];ll=4*sum(n*math.log(n/10) for n in [1,2,4,2,1])
 for kind,slopes in [('additive',2),('group',3)]:
  close(v[f'fixture/{kind}/loglik'],ll,'hand fixture ll')
  for j,t in enumerate(expected+[0.]*slopes):close(v[f'fixture/{kind}/parameter{j}'],t,'hand fixture parameter')
 report={'status':'success','case':'unit05','routes':len(outputs),'summary_keys':len(v),'people':len(rows(outputs[0].with_name(outputs[0].stem+'_people.csv'))),'group_category_rows':20,'selected_item_n':int(v['n/item']),'analyzer_root_excludes_expected_hidden':True,'closed_form_fixture_verified':True,'runs':runs,'outputs':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.glob('*.csv')},'remote_ci_claimed':False}
 (out/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(('MODEL_BASED_CASE_OK' if base_r else 'MODEL_BASED_NUMERIC_OK')+' unit05 paths='+str(len(outputs)),flush=True);return report
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--base-r',action='store_true');p.add_argument('--numeric',action='store_true');p.add_argument('--outdir',type=Path,required=True);a=p.parse_args()
 try:execute(a.outdir.resolve(),a.base_r)
 except (ValueError,OSError,subprocess.SubprocessError) as e:sys.exit('UNIT05_CHECK_ERROR '+str(e))
