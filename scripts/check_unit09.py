"""Three answer-free multiplicity reconstructions, complete tables and raw audits."""
import argparse,csv,hashlib,json,math,os,shutil,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
SUFFIXES=['people','endpoints','coefficients','cluster_scores','covariance','fixtures','laws','states']
STRINGS={'endpoint','other','student_id','college_id','offer','raw','term','case','law','method','state'}
INTS={'n','missing','included','df','rank','m','m0','states','R','V','S'}
def rows(p):
 with p.open(newline='') as f:return list(csv.DictReader(f))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def close(a,b,key):
 if not math.isfinite(a) or not math.isfinite(b) or not math.isclose(a,b,rel_tol=1e-8,abs_tol=1e-9):raise ValueError('multiplicity numerical mismatch '+key+': '+repr(a)+' '+repr(b))
def values(p):
 rr=rows(p);v={r['key']:float(r['value']) for r in rr}
 if not v or len(v)!=len(rr) or not all(math.isfinite(x) for x in v.values()):raise ValueError('summary inventory')
 return v
def compare(a,b):
 if set(a)!=set(b):raise ValueError('summary keys')
 for k in a:
  close(a[k],b[k],k)
  if k.rsplit('/',1)[-1] in INTS or '/reject_' in k or k.endswith('/index'):
   if a[k]!=b[k] or not a[k].is_integer():raise ValueError('integer summary '+k)
def tables(a,b,suffix):
 x,y=rows(a),rows(b)
 if not x or len(x)!=len(y) or list(x[0])!=list(y[0]):raise ValueError('table inventory '+suffix)
 for i,(r,s) in enumerate(zip(x,y)):
  for k in r:
   if k in STRINGS or '' in {r[k],s[k]}:
    if r[k]!=s[k]:raise ValueError('raw/status/blank mismatch '+suffix+str(i)+k)
   else:
    aa,bb=float(r[k]),float(s[k]);close(aa,bb,suffix+str(i)+k)
    if k in INTS or k.startswith('reject_'):
     if aa!=bb or not aa.is_integer():raise ValueError('integer table '+k)
def preserve(root,out):
 B={r['student_id']:r for r in rows(root/'ordinary/data/anchor_baseline.csv')};G={r['student_id']:r for r in rows(root/'ordinary/data/anchor_registry.csv')};F={r['student_id']:r for r in rows(root/'ordinary/data/anchor_followup.csv') if r['wave_month']=='3'};eps=['wb'+str(i)+'_m3' for i in range(1,6)]+['gpa12'];rr=rows(out.with_name(out.stem+'_people.csv'))
 if [(r['endpoint'],r['student_id']) for r in rr]!=[(ep,s) for ep in eps for s in sorted(B)]:raise ValueError('raw family roster')
 for r in rr:
  ep=r['endpoint'];s=r['student_id'];raw=G[s]['gpa12'] if ep=='gpa12' else F[s][ep[:3]]
  if r['raw']!=raw or r['college_id']!=B[s]['college_id'] or r['offer']!=B[s]['offer'] or int(r['included'])!=int(raw!=''):raise ValueError('raw family preservation')
  if raw=='':
   if r['score']!='':raise ValueError('missing score invented')
  else:close(float(r['score']),6-float(raw) if ep=='wb4_m3' else float(raw),'key once')
 endpoints=rows(out.with_name(out.stem+'_endpoints.csv'));scores=rows(out.with_name(out.stem+'_cluster_scores.csv'));cov=rows(out.with_name(out.stem+'_covariance.csv'))
 if len(endpoints)!=6 or len(cov)!=36 or len(scores)!=96:raise ValueError('family audit inventory')
 for ep in endpoints:
  u=[float(x['influence']) for x in scores if x['endpoint']==ep['endpoint']];close(sum(x*x for x in u),float(ep['se'])**2,'score variance')
  if int(ep['n'])+int(ep['missing'])!=1219:raise ValueError('endpoint denominator')
  if ep['endpoint']=='gpa12' and int(ep['missing'])!=103:raise ValueError('grade blanks lost')
 states=rows(out.with_name(out.stem+'_states.csv'));laws=rows(out.with_name(out.stem+'_laws.csv'))
 if len(states)!=2580 or len(laws)!=15:raise ValueError('exact law inventory')
 for r in laws:
  ss=[s for s in states if s['law']==r['law'] and s['method']==r['method']];close(sum(float(s['probability']) for s in ss),1.,'probability mass')
  close(sum(float(s['probability'])*float(s['FDP']) for s in ss),float(r['FDR']),'FDR states')
  close(sum(float(s['probability'])*int(float(s['V'])>0) for s in ss),float(r['FWER']),'FWER states')
def contract(root):
 c=json.loads((root/'ordinary/model-specs/unit09-contract.json').read_text())
 for n,h in c['inputs'].items():
  if sha(root/'ordinary/data'/n)!=h:raise ValueError('frozen raw input changed')
 return c
def execute(out,base_r=False,root=ROOT):
 from verify_companion import boundary
 boundary(root);c=contract(root)
 if out.exists():raise ValueError('fresh multiplicity output required')
 out.mkdir(parents=True);sandbox=out/'inputs';(sandbox/'data').mkdir(parents=True);(sandbox/'model-specs').mkdir()
 for n in c['inputs']:shutil.copy2(root/'ordinary/data'/n,sandbox/'data'/n)
 for n in ['unit09-contract.json','unit09-fixtures.csv']:shutil.copy2(root/'ordinary/model-specs'/n,sandbox/'model-specs'/n)
 rex=shutil.which('Rscript');runs=[];outputs=[]
 if base_r and not rex:raise ValueError('actual base R required')
 for label,file in [('numpy','unit09_numpy.py'),('stdlib','unit09_stdlib.py'),('base_r','unit09_base_r.R')]:
  if label=='base_r' and not base_r:continue
  dest=out/('unit09_'+label+'.csv');cmd=([rex,'--vanilla'] if label=='base_r' else [sys.executable])+[str(root/'ordinary/source'/file),str(sandbox),str(dest)];start=time.monotonic();p=subprocess.run(cmd,capture_output=True,text=True,timeout=180,env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'));log=out/(label+'.log');log.write_text(p.stdout+p.stderr)
  if p.returncode or 'UNIT09_ROUTE_OK' not in log.read_text():raise ValueError('multiplicity route failed; inspect '+str(log))
  if outputs:
   compare(values(outputs[0]),values(dest))
   for s in SUFFIXES:tables(outputs[0].with_name(outputs[0].stem+'_'+s+'.csv'),dest.with_name(dest.stem+'_'+s+'.csv'),s)
  preserve(root,dest);outputs.append(dest);runs.append({'route':label,'command':cmd,'exit_code':0,'seconds':round(time.monotonic()-start,3),'log':log.name,'log_sha256':sha(log)});print('MODEL_BASED_ROUTE_OK unit09 route='+label,flush=True)
 compare(values(root/'ordinary/expected-results/unit09.csv'),values(outputs[0]))
 for s in SUFFIXES:tables(root/('ordinary/expected-results/unit09-'+s+'.csv'),outputs[0].with_name(outputs[0].stem+'_'+s+'.csv'),s)
 report={'status':'success','case':'unit09','routes':len(outputs),'summary_keys':len(values(outputs[0])),'tables':{s:len(rows(outputs[0].with_name(outputs[0].stem+'_'+s+'.csv'))) for s in SUFFIXES},'raw_roster_per_endpoint':1219,'family':6,'missing_grades_preserved':103,'exact_laws':3,'exact_joint_states':516,'analyzer_root_excludes_expected_hidden':True,'runs':runs,'outputs':{p.name:sha(p) for p in out.glob('*.csv')},'remote_ci_claimed':False};(out/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(('MODEL_BASED_CASE_OK' if base_r else 'MODEL_BASED_NUMERIC_OK')+' unit09 paths='+str(len(outputs)),flush=True);return report
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--outdir',type=Path,required=True);p.add_argument('--base-r',action='store_true');a=p.parse_args();execute(a.outdir.resolve(),a.base_r)
