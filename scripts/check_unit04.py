"""Independent binary routes; accepted references enter only after answer-free fitting."""
import argparse,csv,hashlib,json,math,os,shutil,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
SUFFIXES=['people','arms','coefficients','covariance','standardized','curves','calibration','certificate','fixtures','separation','hypothetical']
def rows(p):
    with p.open() as f:return list(csv.DictReader(f))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def values(p):
    r=rows(p);v={x['key']:float(x['value']) for x in r}
    if len(v)!=len(r) or not v or not all(math.isfinite(x) for x in v.values()):raise ValueError('duplicate/nonfinite binary summaries')
    return v
def close(a,b,key):
    if not math.isfinite(a) or not math.isfinite(b) or not math.isclose(a,b,rel_tol=1e-8,abs_tol=1e-9):raise ValueError('binary disagreement '+key+': '+repr(a)+' '+repr(b))
def compare(a,b):
    if set(a)!=set(b):raise ValueError('binary key inventory')
    for k in a:
        close(a[k],b[k],k)
        if k.endswith(('/n','/N','/k','/known','/unknown','/offer','/w','/strict','/tied','/mixed_profiles','/certificate_rank')) and (a[k]!=b[k] or not a[k].is_integer()):raise ValueError('binary integer differs '+k)
def tables(a,b,suffix):
    x,y=rows(a),rows(b)
    if len(x)!=len(y) or not x or list(x[0])!=list(y[0]):raise ValueError('binary table inventory '+suffix)
    strings={'student_id','college_id','model','term','kind','row','column','population','quantity','scale','case','status'}|({'offer','part_time','first_gen','prior_grade','outcome_known','withdrawal_label'} if suffix=='people' else set())
    integers={'included','n','index','N','bin','profile','known','w','unknown','events','strict','tied','stratum','part_time','first_gen'}
    for i,(r,s) in enumerate(zip(x,y)):
        for k in r:
            if k=='x_values':
                aa,bb=r[k].split(';'),s[k].split(';')
                if len(aa)!=len(bb):raise ValueError('binary certificate dimensions')
                for v,w in zip(aa,bb):close(float(v),float(w),k)
            elif k in strings or '' in {r[k],s[k]}:
                if r[k]!=s[k]:raise ValueError('binary raw/blank changed '+str(i)+' '+k)
            else:
                close(float(r[k]),float(s[k]),k)
                if k in integers and (float(r[k])!=float(s[k]) or not float(r[k]).is_integer()):raise ValueError('binary integer table differs '+k)
def preserve(root,path):
    b={r['student_id']:r for r in rows(root/'ordinary/data/anchor_baseline.csv')};p={r['student_id']:r for r in rows(root/'ordinary/data/anchor_participants.csv')};g={r['student_id']:r for r in rows(root/'ordinary/data/anchor_observed_registry.csv')};a=rows(path)
    if [r['student_id'] for r in a]!=sorted(b):raise ValueError('binary randomized roster changed')
    for r in a:
        sid=r['student_id']
        if any(r[k]!=b[sid][k] for k in ['college_id','offer']) or any(r[k]!=p[sid][k] for k in ['part_time','prior_grade','first_gen']) or any(r[k]!=g[sid][k] for k in ['outcome_known','withdrawal_label']) or int(r['included'])!=int(g[sid]['outcome_known']):raise ValueError('binary input/inclusion changed')
        if r['included']=='0' and (r['withdrawal_label']!='' or any(r[k]!='' for k in r if k.endswith('_residual'))):raise ValueError('unknown label/residual supplied')
    if sum(r['withdrawal_label']=='' for r in a)!=11:raise ValueError('eleven unknowns required')
def contract(root):
    s=root/'ordinary/model-specs';c=json.loads((s/'unit04-contract.json').read_text());st={r['key']:float(r['value']) for r in rows(s/'unit04-settings.csv')}
    if st!=c['settings']:raise ValueError('binary contract/settings projection changed')
    fixtures=rows(s/'unit04-fixtures.csv');expected=[('regular',0,y) for y in [1,1]+[0]*8]+[('regular',1,y) for y in [1]*4+[0]*6]+[('complete',x,y) for x,y in zip([-2,-1,1,2],[0,0,1,1])]+[('quasi',x,y) for x,y in zip([-1,0,0,1],[0,0,1,1])]
    if [(r['case'],float(r['x']),int(r['y'])) for r in fixtures]!=expected:raise ValueError('binary fixture projection changed')
    hyp=rows(s/'unit04-hypothetical.csv')
    if [(int(r['stratum']),float(r['mass']),float(r['risk_control']),float(r['conditional_or'])) for r in hyp]!=[(i,c['hypothetical']['stratum_masses'][i],c['hypothetical']['risk_control'][i],c['hypothetical']['conditional_odds_ratio']) for i in range(2)]:raise ValueError('binary hypothetical projection changed')
    for name,h in c['inputs'].items():
        if sha(root/'ordinary/data'/name)!=h:raise ValueError('frozen binary input changed')
    return c
def execute(out,base_r=False,root=ROOT):
    if out.exists():raise ValueError('fresh binary output required')
    from verify_companion import boundary
    boundary(root);c=contract(root);out.mkdir(parents=True);sandbox=out/'inputs';(sandbox/'data').mkdir(parents=True);(sandbox/'model-specs').mkdir()
    for n in c['inputs']:shutil.copy2(root/'ordinary/data'/n,sandbox/'data'/n)
    for n in ['unit04-contract.json','unit04-settings.csv','unit04-fixtures.csv','unit04-hypothetical.csv']:shutil.copy2(root/'ordinary/model-specs'/n,sandbox/'model-specs'/n)
    rex=shutil.which('Rscript');runs=[];outputs=[]
    if base_r and not rex:raise ValueError('actual base R required')
    for label,file in [('numpy','unit04_numpy.py'),('stdlib','unit04_stdlib.py'),('base_r','unit04_base_r.R')]:
        if label=='base_r' and not base_r:continue
        dest=out/('unit04_'+label+'.csv');cmd=([rex,'--vanilla'] if label=='base_r' else [sys.executable])+[str(root/'ordinary/source'/file),str(sandbox),str(dest)];start=time.monotonic();p=subprocess.run(cmd,capture_output=True,text=True,timeout=180,env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'));log=out/(label+'.log');log.write_text(p.stdout+p.stderr)
        if p.returncode or 'UNIT04_'+label.upper()+'_OK' not in log.read_text():raise ValueError('binary route failed; inspect '+str(log))
        if outputs:
            compare(values(outputs[0]),values(dest))
            for suffix in SUFFIXES:tables(outputs[0].with_name(outputs[0].stem+'_'+suffix+'.csv'),dest.with_name(dest.stem+'_'+suffix+'.csv'),suffix)
        preserve(root,dest.with_name(dest.stem+'_people.csv'));outputs.append(dest);runs.append({'route':label,'command':cmd,'exit_code':p.returncode,'seconds':round(time.monotonic()-start,3),'log':log.name,'log_sha256':sha(log)});print('MODEL_BASED_ROUTE_OK unit04 route='+label,flush=True)
    compare(values(root/'ordinary/expected-results/unit04.csv'),values(outputs[0]))
    for suffix in SUFFIXES[1:]:tables(root/('ordinary/expected-results/unit04-'+suffix+'.csv'),outputs[0].with_name(outputs[0].stem+'_'+suffix+'.csv'),suffix)
    report={'status':'success','case':'unit04','routes':len(outputs),'summary_keys':len(values(outputs[0])),'tables':{s:len(rows(outputs[0].with_name(outputs[0].stem+'_'+s+'.csv'))) for s in SUFFIXES},'unknown_labels_preserved':11,'finite_MLE_certificates':True,'exact_separation_fixtures':True,'analyzer_root_excludes_expected_hidden':True,'runs':runs,'outputs':{p.name:sha(p) for p in out.glob('*.csv')},'remote_ci_claimed':False};(out/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(('MODEL_BASED_CASE_OK' if base_r else 'MODEL_BASED_NUMERIC_OK')+' unit04 paths='+str(len(outputs)),flush=True);return report
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--base-r',action='store_true');p.add_argument('--numeric',action='store_true');p.add_argument('--outdir',type=Path,required=True);a=p.parse_args();execute(a.outdir.resolve(),a.base_r)
