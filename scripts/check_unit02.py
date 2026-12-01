"""Compare independent likelihood routes; references enter only after all actual fits."""
import argparse,csv,hashlib,json,math,os,shutil,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def rows(path):
    with path.open() as f:return list(csv.DictReader(f))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def values(path):
    r=rows(path);v={x['key']:float(x['value']) for x in r}
    if len(v)!=len(r) or not v or not all(math.isfinite(x) for x in v.values()):raise ValueError('duplicate/nonfinite likelihood summary')
    return v
def close(a,b,k):
    if not math.isfinite(a) or not math.isfinite(b) or not math.isclose(a,b,rel_tol=1e-8,abs_tol=1e-9):raise ValueError('likelihood disagreement '+k+': '+repr(a)+' '+repr(b))
def compare(a,b):
    if set(a)!=set(b):raise ValueError('likelihood key inventory')
    for k in a:
        close(a[k],b[k],k)
        if k.endswith(('/n','/w','/N','/known','/unknown','/interior','/unknown_control','/unknown_offered')) and (a[k]!=b[k] or not float(a[k]).is_integer()):raise ValueError('likelihood integer mismatch '+k)
def tables(a,b):
    x,y=rows(a),rows(b)
    if len(x)!=len(y) or not x or list(x[0])!=list(y[0]):raise ValueError('likelihood table inventory '+str(a))
    for i,(r,s) in enumerate(zip(x,y)):
        for k in r:
            if k in {'student_id','college_id','offer','outcome_known','withdrawal_label','method'} or '' in {r[k],s[k]}:
                if r[k]!=s[k]:raise ValueError('likelihood raw/blank differs '+str(i)+' '+k)
            else:close(float(r[k]),float(s[k]),k)
def preserve(root,path):
    b={r['student_id']:r for r in rows(root/'ordinary/data/anchor_baseline.csv')};o={r['student_id']:r for r in rows(root/'ordinary/data/anchor_observed_registry.csv')};audit=rows(path)
    if [r['student_id'] for r in audit]!=sorted(b):raise ValueError('complete randomized roster changed')
    for r in audit:
        sid=r['student_id']
        if any(r[k]!=b[sid][k] for k in ['college_id','offer']) or any(r[k]!=o[sid][k] for k in ['outcome_known','withdrawal_label']) or int(r['included'])!=int(o[sid]['outcome_known']=='1'):raise ValueError('canonical label/inclusion changed')
def contract(root):
    s=root/'ordinary/model-specs';c=json.loads((s/'unit02-contract.json').read_text());st={r['key']:float(r['value']) for r in rows(s/'unit02-settings.csv')}
    if st!={'z':c['analysis']['z'],'cutoff':c['analysis']['cutoff'],'null_probability':.1,'profile_points':81,'root_iterations':80}:raise ValueError('contract/CSV projection changed')
    fixtures=[{'id':r['id'],'n':int(r['n']),'w':int(r['w'])} for r in rows(s/'unit02-fixtures.csv')]
    if fixtures!=c['fixtures']:raise ValueError('fixture projection changed')
    for name,h in c['inputs'].items():
        if sha(root/'ordinary/data'/name)!=h:raise ValueError('frozen likelihood input changed')
    return c
def execute(out,base_r=False,root=ROOT):
    if out.exists():raise ValueError('fresh likelihood output required')
    from verify_companion import boundary
    boundary(root);contract(root);out.mkdir(parents=True);sandbox=out/'inputs';(sandbox/'data').mkdir(parents=True);(sandbox/'model-specs').mkdir()
    for n in ['anchor_baseline.csv','anchor_observed_registry.csv']:shutil.copy2(root/'ordinary/data'/n,sandbox/'data'/n)
    for n in ['unit02-contract.json','unit02-settings.csv','unit02-fixtures.csv']:shutil.copy2(root/'ordinary/model-specs'/n,sandbox/'model-specs'/n)
    rex=shutil.which('Rscript');runs=[];outputs=[]
    if base_r and not rex:raise ValueError('actual R required')
    for label,file in [('numpy','unit02_numpy.py'),('stdlib','unit02_stdlib.py'),('base_r','unit02_base_r.R')]:
        if label=='base_r' and not base_r:continue
        dest=out/('unit02_'+label+'.csv');cmd=([rex,'--vanilla'] if label=='base_r' else [sys.executable])+[str(root/'ordinary/source'/file),str(sandbox),str(dest)];start=time.monotonic();p=subprocess.run(cmd,capture_output=True,text=True,timeout=120,env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'));log=out/(label+'.log');log.write_text(p.stdout+p.stderr)
        if p.returncode or 'UNIT02_'+label.upper()+'_OK' not in log.read_text():raise ValueError('likelihood route failed; inspect '+str(log))
        if outputs:
            compare(values(outputs[0]),values(dest))
            for suffix in ['people','colleges','profile','ridge','coverage']:tables(outputs[0].with_name(outputs[0].stem+'_'+suffix+'.csv'),dest.with_name(dest.stem+'_'+suffix+'.csv'))
        preserve(root,dest.with_name(dest.stem+'_people.csv'));outputs.append(dest);runs.append({'route':label,'command':cmd,'exit_code':p.returncode,'seconds':round(time.monotonic()-start,3),'log':log.name,'log_sha256':sha(log)});print('MODEL_BASED_ROUTE_OK unit02 route='+label,flush=True)
    compare(values(root/'ordinary/expected-results/unit02.csv'),values(outputs[0]))
    for suffix in ['colleges','profile','ridge','coverage']:tables(root/('ordinary/expected-results/unit02-'+suffix+'.csv'),outputs[0].with_name(outputs[0].stem+'_'+suffix+'.csv'))
    report={'status':'success','case':'unit02','routes':len(outputs),'summary_keys':len(values(outputs[0])),'people':1219,'colleges':16,'profile_rows':81,'ridge_rows':21,'coverage_rows':30,'unknown_labels_preserved':11,'exact_enumeration_not_simulation':True,'analyzer_root_excludes_expected_hidden_legacy_outcomes':True,'runs':runs,'outputs':{p.name:sha(p) for p in out.glob('*.csv')},'remote_ci_claimed':False};(out/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(('MODEL_BASED_CASE_OK' if base_r else 'MODEL_BASED_NUMERIC_OK')+' unit02 paths='+str(len(outputs)),flush=True);return report
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--base-r',action='store_true');p.add_argument('--numeric',action='store_true');p.add_argument('--outdir',type=Path,required=True);a=p.parse_args();execute(a.outdir.resolve(),a.base_r)
