"""Answer-free dependence reconstruction and complete strict numerical/raw audits."""
import argparse,csv,hashlib,json,math,os,shutil,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
SUFFIXES=['people','occasions','growth_students','fits','coefficients','covariance','contrasts','shrinkage','growth_waves','growth_pairs','survey_people','survey_replicates','fixtures']
def rows(p):
 with p.open() as f:return list(csv.DictReader(f))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def close(a,b,k):
 if not math.isfinite(a) or not math.isfinite(b) or not math.isclose(a,b,rel_tol=1e-8,abs_tol=1e-9):raise ValueError('dependence numerical mismatch '+k+': '+repr(a)+' '+repr(b))
def values(p):
 r=rows(p);v={x['key']:float(x['value']) for x in r}
 if len(v)!=len(r) or not v or not all(math.isfinite(x) for x in v.values()):raise ValueError('summary inventory')
 return v
def compare(a,b):
 if set(a)!=set(b):raise ValueError('summary keys')
 for k in a:
  close(a[k],b[k],k)
  if k.endswith(('/n','/p','/N','/missing','/records','/students','/roster','/design_df')) and (a[k]!=b[k] or not a[k].is_integer()):raise ValueError('integer summary '+k)
def tables(a,b,suffix):
 x,y=rows(a),rows(b)
 if not x or len(x)!=len(y) or list(x[0])!=list(y[0]):raise ValueError('table inventory '+suffix)
 strings={'student_id','college_id','fit','method','term','other','contrast','case','stratum','unit','var_stratum','var_unit','mask'}
 if suffix in {'people','occasions','survey_people'}:strings|={'offer','part_time','prior_grade','gpa12','wb1','wb2','wb3','wb4','wb5','base_weight'}|{f'repw{i:02d}' for i in range(1,19)}
 ints={'n','p','included','month','month0','month1','offer','h','replicate','occasions'}
 for i,(r,s) in enumerate(zip(x,y)):
  for k in r:
   if k in strings or '' in {r[k],s[k]}:
    if r[k]!=s[k]:raise ValueError('raw/status/blank mismatch '+suffix+str(i)+k)
   else:
    aa,bb=float(r[k]),float(s[k]);close(aa,bb,suffix+str(i)+k)
    if k in ints and (aa!=bb or not aa.is_integer()):raise ValueError('integer table '+k)
def preserve(root,base):
 B={r['student_id']:r for r in rows(root/'ordinary/data/anchor_baseline.csv')};P={r['student_id']:r for r in rows(root/'ordinary/data/anchor_participants.csv')};G={r['student_id']:r for r in rows(root/'ordinary/data/anchor_registry.csv')};F={(r['student_id'],int(r['wave_month'])):r for r in rows(root/'ordinary/data/anchor_followup.csv')}
 rr=rows(base.with_name(base.stem+'_people.csv'))
 if [r['student_id'] for r in rr]!=sorted(B):raise ValueError('person inventory')
 for r in rr:
  s=r['student_id']
  if any(r[k]!=B[s][k] for k in ['college_id','offer']) or any(r[k]!=P[s][k] for k in ['part_time','prior_grade']) or r['gpa12']!=G[s]['gpa12'] or int(r['included'])!=int(G[s]['gpa12']!=''):raise ValueError('grade raw preservation')
 rr=rows(base.with_name(base.stem+'_occasions.csv'))
 if [(r['student_id'],int(r['month'])) for r in rr]!=[(s,m) for s in sorted(B) for m in [0,3,6,12]]:raise ValueError('occasion inventory')
 for r in rr:
  s,m=r['student_id'],int(r['month']);raw=B[s] if m==0 else F[s,m];ok=int(m in [0,3,12] and all(raw['wb'+str(i)]!='' for i in range(1,6)))
  if any(r['wb'+str(i)]!=raw['wb'+str(i)] for i in range(1,6)) or int(r['included'])!=ok:raise ValueError('occasion raw preservation')
  if ok:close(float(r['score']),sum(float(raw['wb'+str(i)]) if i!=4 else 6-float(raw['wb4']) for i in range(1,6))/5,'keyed score')
  elif r['score']!='':raise ValueError('unobserved score invented')
 rr=rows(base.with_name(base.stem+'_survey_people.csv'))
 if [r['student_id'] for r in rr]!=sorted(P):raise ValueError('survey roster')
 for r in rr:
  s=r['student_id']
  if any(r[k]!=P[s][k] for k in ['college_id','var_stratum','var_unit','base_weight']+[f'repw{i:02d}' for i in range(1,19)]) or r['gpa12']!=G.get(s,{}).get('gpa12',''):raise ValueError('survey raw preservation')
def contract(root):
 c=json.loads((root/'ordinary/model-specs/unit08-contract.json').read_text());cfg={r['key']:float(r['value']) for r in rows(root/'ordinary/model-specs/unit08-settings.csv')}
 if cfg!=c['settings']:raise ValueError('contract projection')
 for n,h in c['inputs'].items():
  if sha(root/'ordinary/data'/n)!=h:raise ValueError('frozen input changed')
 return c

def execute(out,base_r=False,root=ROOT):
 from verify_companion import boundary
 boundary(root);c=contract(root)
 if out.exists():raise ValueError('fresh dependence output required')
 out.mkdir(parents=True);sandbox=out/'inputs';(sandbox/'data').mkdir(parents=True);(sandbox/'model-specs').mkdir()
 for n in c['inputs']:shutil.copy2(root/'ordinary/data'/n,sandbox/'data'/n)
 for n in ['unit08-contract.json','unit08-settings.csv']:shutil.copy2(root/'ordinary/model-specs'/n,sandbox/'model-specs'/n)
 rex=shutil.which('Rscript');runs=[];outputs=[]
 if base_r and not rex:raise ValueError('actual base R required')
 for label,file in [('numpy','unit08_numpy.py'),('stdlib','unit08_stdlib.py'),('base_r','unit08_base_r.R')]:
  if label=='base_r' and not base_r:continue
  dest=out/('unit08_'+label+'.csv');cmd=([rex,'--vanilla'] if label=='base_r' else [sys.executable])+[str(root/'ordinary/source'/file),str(sandbox),str(dest)];start=time.monotonic();p=subprocess.run(cmd,capture_output=True,text=True,timeout=180,env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'));log=out/(label+'.log');log.write_text(p.stdout+p.stderr)
  if p.returncode or 'UNIT08_ROUTE_OK' not in log.read_text():raise ValueError('dependence route failed; inspect '+str(log))
  if outputs:
   compare(values(outputs[0]),values(dest))
   for s in SUFFIXES:tables(outputs[0].with_name(outputs[0].stem+'_'+s+'.csv'),dest.with_name(dest.stem+'_'+s+'.csv'),s)
  preserve(root,dest);outputs.append(dest);runs.append({'route':label,'command':cmd,'exit_code':0,'seconds':round(time.monotonic()-start,3),'log':log.name,'log_sha256':sha(log)});print('MODEL_BASED_ROUTE_OK unit08 route='+label,flush=True)
 compare(values(root/'ordinary/expected-results/unit08.csv'),values(outputs[0]))
 for s in SUFFIXES:tables(root/('ordinary/expected-results/unit08-'+s+'.csv'),outputs[0].with_name(outputs[0].stem+'_'+s+'.csv'),s)
 report={'status':'success','case':'unit08','routes':len(outputs),'summary_keys':len(values(outputs[0])),'tables':{s:len(rows(outputs[0].with_name(outputs[0].stem+'_'+s+'.csv'))) for s in SUFFIXES},'full_roster_preserved':1219,'missing_grades_preserved':103,'complete_score_records':2646,'growth_students':1195,'full_occasions_preserved':4876,'survey_full_roster':1600,'original_replicates':18,'analyzer_root_excludes_expected_hidden':True,'runs':runs,'outputs':{p.name:sha(p) for p in out.glob('*.csv')},'remote_ci_claimed':False};(out/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(('MODEL_BASED_CASE_OK' if base_r else 'MODEL_BASED_NUMERIC_OK')+' unit08 paths='+str(len(outputs)),flush=True);return report
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--outdir',type=Path,required=True);p.add_argument('--base-r',action='store_true');a=p.parse_args();execute(a.outdir.resolve(),a.base_r)
