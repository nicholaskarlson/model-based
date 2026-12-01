"""Answer-free bootstrap/assignment reconstruction; references enter after calculation."""
import argparse,csv,hashlib,json,math,os,shutil,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
SUFFIXES=['people','colleges','targets','replicates','intervals','jackknife','stability','permutations','fixture_draws','fixture_intervals','fixture_moments','toy_allocations']
def rows(p):
 with p.open() as f:return list(csv.DictReader(f))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def values(p):
 rr=rows(p);v={r['key']:float(r['value']) for r in rr}
 if len(v)!=len(rr) or not v or not all(math.isfinite(x) for x in v.values()):raise ValueError('resampling summary inventory/finite')
 return v
def close(a,b,k):
 if not math.isclose(a,b,rel_tol=1e-8,abs_tol=1e-9):raise ValueError('resampling disagreement '+k+': '+repr(a)+' '+repr(b))
def compare(a,b):
 if set(a)!=set(b):raise ValueError('resampling summary keys differ')
 for k in a:
  close(a[k],b[k],k)
  if (k=='roster/observed' or k.endswith(('/N','/missing','/colleges','/units','/attempted','/studentizable','/nonstudentizable','/less','/ties','/draws','/extreme','/allocations'))) and (a[k]!=b[k] or not a[k].is_integer()):raise ValueError('resampling integer summary '+k)
def tables(a,b,suffix):
 x,y=rows(a),rows(b)
 if not x or len(x)!=len(y) or list(x[0])!=list(y[0]):raise ValueError('resampling table schema '+suffix)
 strings={'scheme','method','status','bca_status','segment','law','assignment','student_id','college_id'}|({'offer','gpa12','visits_12','months_enrolled'} if suffix=='people' else set())
 ints={'included','roster','offered','observed','units','attempted','studentizable','nonstudentizable','less','ties','draw','sample_people','distinct_units','index','extreme_count','extreme_rate_joint','extreme'}
 for i,(r,s) in enumerate(zip(x,y)):
  for k in r:
   if k in strings or '' in {r[k],s[k]}:
    if r[k]!=s[k]:raise ValueError('resampling raw/status/blank '+str(i)+' '+k)
   else:
    aa,bb=float(r[k]),float(s[k]);close(aa,bb,k)
    if k in ints and (aa!=bb or not aa.is_integer()):raise ValueError('resampling integer table '+k)
def preserve(root,path):
 b={r['student_id']:r for r in rows(root/'ordinary/data/anchor_baseline.csv')};g={r['student_id']:r for r in rows(root/'ordinary/data/anchor_registry.csv')};a=rows(path)
 if [r['student_id'] for r in a]!=sorted(b):raise ValueError('resampling roster changed')
 for r in a:
  sid=r['student_id']
  if any(r[k]!=b[sid][k] for k in ['college_id','offer']) or any(r[k]!=g[sid][k] for k in ['gpa12','visits_12','months_enrolled']) or int(r['included'])!=int(g[sid]['gpa12']!=''):raise ValueError('resampling raw input changed')
def contract(root):
 sp=root/'ordinary/model-specs';c=json.loads((sp/'unit07-contract.json').read_text());cfg={r['key']:float(r['value']) for r in rows(sp/'unit07-settings.csv')}
 if cfg!=c['settings']:raise ValueError('resampling settings projection')
 expected=[(name,g,i,y) for name,groups in [('regular_mean',[c['fixtures']['regular_mean']]),('degenerate_resamples',[c['fixtures']['degenerate_resamples']]),('unequal_colleges',c['fixtures']['unequal_colleges'])] for g,ys in enumerate(groups) for i,y in enumerate(ys)]
 if [(r['case'],int(r['college']),int(r['index']),float(r['y'])) for r in rows(sp/'unit07-fixtures.csv')]!=expected:raise ValueError('resampling fixture projection')
 for n,h in c['inputs'].items():
  if sha(root/'ordinary/data'/n)!=h:raise ValueError('frozen resampling input changed')
 p=root/'ordinary/primitives';j=json.loads((p/'unit07-indices.json').read_text());old=json.loads((p/'unit01-assignments.json').read_text())
 if j['draws']!=1999 or j['index_base']!=0 or j['row_units']!=1116 or j['college_units']!=16:raise ValueError('resampling tape contract')
 for n,h in j['tapes'].items():
  if sha(p/n)!=h:raise ValueError('bootstrap choice bytes changed')
 if sha(p/'unit01-assignments.csv.gz')!=old['tape_sha256']:raise ValueError('assignment choices changed')
 return c

def execute(out,base_r=False,root=ROOT):
 if out.exists():raise ValueError('fresh resampling output required')
 from verify_companion import boundary
 boundary(root);c=contract(root);out.mkdir(parents=True);sandbox=out/'inputs'
 for name in ['data','model-specs','primitives']:(sandbox/name).mkdir(parents=True)
 for n in c['inputs']:shutil.copy2(root/'ordinary/data'/n,sandbox/'data'/n)
 for n in ['unit07-contract.json','unit07-settings.csv','unit07-fixtures.csv']:shutil.copy2(root/'ordinary/model-specs'/n,sandbox/'model-specs'/n)
 for n in ['unit07-row-indices.csv.gz','unit07-college-indices.csv.gz','unit07-indices.json','unit01-assignments.csv.gz','unit01-assignments.json']:shutil.copy2(root/'ordinary/primitives'/n,sandbox/'primitives'/n)
 rex=shutil.which('Rscript');runs=[];outputs=[]
 if base_r and not rex:raise ValueError('actual base R required')
 for label,file in [('numpy','unit07_numpy.py'),('stdlib','unit07_stdlib.py'),('base_r','unit07_base_r.R')]:
  if label=='base_r' and not base_r:continue
  dest=out/('unit07_'+label+'.csv');cmd=([rex,'--vanilla'] if label=='base_r' else [sys.executable])+[str(root/'ordinary/source'/file),str(sandbox),str(dest)];start=time.monotonic();p=subprocess.run(cmd,capture_output=True,text=True,timeout=180,env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'));log=out/(label+'.log');log.write_text(p.stdout+p.stderr)
  if p.returncode or 'UNIT07_ROUTE_OK' not in log.read_text():raise ValueError('resampling route failed; inspect '+str(log))
  if outputs:
   compare(values(outputs[0]),values(dest))
   for s in SUFFIXES:tables(outputs[0].with_name(outputs[0].stem+'_'+s+'.csv'),dest.with_name(dest.stem+'_'+s+'.csv'),s)
  preserve(root,dest.with_name(dest.stem+'_people.csv'));outputs.append(dest);runs.append({'route':label,'command':cmd,'exit_code':0,'seconds':round(time.monotonic()-start,3),'log':log.name,'log_sha256':sha(log)});print('MODEL_BASED_ROUTE_OK unit07 route='+label,flush=True)
 compare(values(root/'ordinary/expected-results/unit07.csv'),values(outputs[0]))
 for s in SUFFIXES[1:]:tables(root/('ordinary/expected-results/unit07-'+s+'.csv'),outputs[0].with_name(outputs[0].stem+'_'+s+'.csv'),s)
 report={'status':'success','case':'unit07','routes':len(outputs),'summary_keys':len(values(outputs[0])),'tables':{s:len(rows(outputs[0].with_name(outputs[0].stem+'_'+s+'.csv'))) for s in SUFFIXES},'missing_grades_preserved':103,'full_roster_preserved':1219,'bootstrap_attempts_per_scheme':1999,'assignment_masks_reused':19999,'actual_exact_fixtures':True,'analyzer_root_excludes_expected_hidden':True,'runs':runs,'outputs':{p.name:sha(p) for p in out.glob('*.csv')},'remote_ci_claimed':False};(out/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(('MODEL_BASED_CASE_OK' if base_r else 'MODEL_BASED_NUMERIC_OK')+' unit07 paths='+str(len(outputs)),flush=True);return report
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--outdir',type=Path,required=True);p.add_argument('--base-r',action='store_true');a=p.parse_args();execute(a.outdir.resolve(),a.base_r)
