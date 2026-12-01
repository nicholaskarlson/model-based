"""Independent count routes; checking references enter after answer-free calculation."""
import argparse,csv,hashlib,json,math,os,shutil,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
SUFFIXES=['people','arms','coefficients','covariance','standardized','joint','diagnostics','profile','fixtures','boundary','hypothetical']
def rows(path):
 with path.open() as f:return list(csv.DictReader(f))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def close(a,b,key):
 if not math.isfinite(a) or not math.isfinite(b) or not math.isclose(a,b,rel_tol=1e-8,abs_tol=1e-9):raise ValueError('count disagreement '+key+': '+repr(a)+' '+repr(b))
def values(p):
 r=rows(p);v={a['key']:float(a['value']) for a in r}
 if len(v)!=len(r) or not v or not all(math.isfinite(x) for x in v.values()):raise ValueError('count summary inventory/nonfinite')
 return v
def compare(a,b):
 if set(a)!=set(b):raise ValueError('count summary keys differ')
 for k in a:
  close(a[k],b[k],k)
  if k.endswith(('/N','/n','/colleges','/visits','/zeros','/df','/parameters','/offer')) and (a[k]!=b[k] or not a[k].is_integer()):raise ValueError('count integer summary differs '+k)
def tables(a,b,suffix):
 x,y=rows(a),rows(b)
 if len(x)!=len(y) or not x or list(x[0])!=list(y[0]):raise ValueError('count table inventory '+suffix)
 strings={'student_id','college_id','model','kind','term','row','column','quantity','scale','case','status'}|({'offer','part_time','first_gen','prior_grade','months_enrolled','visits_12'} if suffix=='people' else set())
 ints={'offer','part_time','first_gen','n','N','visits','zeros','tail','bin','q','stratum'}
 for i,(r,s) in enumerate(zip(x,y)):
  for k in r:
   if k in strings or '' in {r[k],s[k]}:
    if r[k]!=s[k]:raise ValueError('count raw/blank changed '+suffix+' '+str(i)+' '+k)
   else:
    close(float(r[k]),float(s[k]),suffix+' '+str(i)+' '+k)
    if k in ints and not (suffix=='profile' and k in {'offer','part_time','first_gen'}) and (float(r[k])!=float(s[k]) or not float(r[k]).is_integer()):raise ValueError('count integer table differs '+k)
def preserve(root,path):
 b={r['student_id']:r for r in rows(root/'ordinary/data/anchor_baseline.csv')};p={r['student_id']:r for r in rows(root/'ordinary/data/anchor_participants.csv')};g={r['student_id']:r for r in rows(root/'ordinary/data/anchor_registry.csv')};a=rows(path)
 if [r['student_id'] for r in a]!=sorted(b):raise ValueError('count original roster changed')
 for r in a:
  s=r['student_id']
  if any(r[k]!=b[s][k] for k in ['college_id','offer']) or any(r[k]!=p[s][k] for k in ['part_time','first_gen','prior_grade']) or any(r[k]!=g[s][k] for k in ['months_enrolled','visits_12']):raise ValueError('count raw input changed')
  if any(not math.isfinite(float(r[k])) for k in r if k.endswith(('_mu','_residual','_pzero','_ptail'))):raise ValueError('count audit nonfinite')
def contract(root):
 s=root/'ordinary/model-specs';c=json.loads((s/'unit06-contract.json').read_text());st={r['key']:float(r['value']) for r in rows(s/'unit06-settings.csv')}
 if st!=c['settings']:raise ValueError('count settings projection changed')
 expected=[(name,i,z,t,y) for name,zz,tt,yy in [('regular',[0,0,1,1],[1,2,1,2],[0,2,2,4]),('elasticity',[0]*4,[1,1,4,4],[0,2,6,10]),('poisson_boundary',[0]*4,[1]*4,[1]*4)] for i,(z,t,y) in enumerate(zip(zz,tt,yy))]
 if [(r['case'],int(r['index']),int(r['offer']),float(r['exposure']),int(r['y'])) for r in rows(s/'unit06-fixtures.csv')]!=expected:raise ValueError('count fixtures projection changed')
 if [(int(r['stratum']),float(r['mass']),float(r['mu'])) for r in rows(s/'unit06-hypothetical.csv')]!=[(0,.5,.5),(1,.5,3.5)]:raise ValueError('count hypothetical projection changed')
 for n,h in c['inputs'].items():
  if sha(root/'ordinary/data'/n)!=h:raise ValueError('frozen count input changed')
 return c
def execute(out,base_r=False,root=ROOT):
 if out.exists():raise ValueError('fresh count output required')
 from verify_companion import boundary
 boundary(root);c=contract(root);out.mkdir(parents=True);sandbox=out/'inputs';(sandbox/'data').mkdir(parents=True);(sandbox/'model-specs').mkdir()
 for n in c['inputs']:shutil.copy2(root/'ordinary/data'/n,sandbox/'data'/n)
 for n in ['unit06-contract.json','unit06-settings.csv','unit06-fixtures.csv','unit06-hypothetical.csv']:shutil.copy2(root/'ordinary/model-specs'/n,sandbox/'model-specs'/n)
 rex=shutil.which('Rscript');outputs=[];runs=[]
 if base_r and not rex:raise ValueError('actual base R required')
 for label in ['numpy','stdlib','base_r']:
  if label=='base_r' and not base_r:continue
  dest=out/('unit06_'+label+'.csv');cmd=([rex,'--vanilla'] if label=='base_r' else [sys.executable])+[str(root/'ordinary/source'/('unit06_'+label+('.R' if label=='base_r' else '.py'))),str(sandbox),str(dest)];start=time.monotonic();p=subprocess.run(cmd,capture_output=True,text=True,timeout=180,env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'));log=out/(label+'.log');log.write_text(p.stdout+p.stderr)
  if p.returncode or 'UNIT06_ROUTE_OK' not in p.stdout:raise ValueError('count route failed; inspect '+str(log))
  if outputs:
   compare(values(outputs[0]),values(dest))
   for suffix in SUFFIXES:tables(outputs[0].with_name(outputs[0].stem+'_'+suffix+'.csv'),dest.with_name(dest.stem+'_'+suffix+'.csv'),suffix)
  preserve(root,dest.with_name(dest.stem+'_people.csv'));outputs.append(dest);runs.append({'route':label,'command':cmd,'exit_code':p.returncode,'seconds':round(time.monotonic()-start,3),'log':log.name,'log_sha256':sha(log)});print('MODEL_BASED_ROUTE_OK unit06 route='+label,flush=True)
 compare(values(root/'ordinary/expected-results/unit06.csv'),values(outputs[0]))
 for suffix in SUFFIXES[1:]:tables(root/('ordinary/expected-results/unit06-'+suffix+'.csv'),outputs[0].with_name(outputs[0].stem+'_'+suffix+'.csv'),suffix)
 report={'status':'success','case':'unit06','routes':len(outputs),'summary_keys':len(values(outputs[0])),'tables':{s:len(rows(outputs[0].with_name(outputs[0].stem+'_'+s+'.csv'))) for s in SUFFIXES},'full_original_roster_preserved':1219,'analyzer_root_excludes_expected_hidden':True,'profile_and_poisson_boundary_checks':True,'runs':runs,'outputs':{p.name:sha(p) for p in out.glob('*.csv')},'remote_ci_claimed':False};(out/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(('MODEL_BASED_CASE_OK' if base_r else 'MODEL_BASED_NUMERIC_OK')+' unit06 paths='+str(len(outputs)),flush=True);return report
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--base-r',action='store_true');p.add_argument('--numeric',action='store_true');p.add_argument('--outdir',type=Path,required=True);a=p.parse_args();execute(a.outdir.resolve(),a.base_r)
