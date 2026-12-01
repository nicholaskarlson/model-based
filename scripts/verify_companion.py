"""Standalone catalog verifier. Reference tables are checker inputs only."""
import argparse, csv, hashlib, json, math, os, shutil, subprocess, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
CATALOG={"unit01":("unit01_numpy.py","unit01_stdlib.py","unit01_base_r.R"),"unit02":("unit02_numpy.py","unit02_stdlib.py","unit02_base_r.R"),"unit03":("unit03_numpy.py","unit03_stdlib.py","unit03_base_r.R"),"unit04":("unit04_numpy.py","unit04_stdlib.py","unit04_base_r.R"),"unit05":("unit05_numpy.py","unit05_stdlib.py","unit05_base_r.R"),"unit06":("unit06_numpy.py","unit06_stdlib.py","unit06_base_r.R"),"unit07":("unit07_numpy.py","unit07_stdlib.py","unit07_base_r.R"),"unit08":("unit08_numpy.py","unit08_stdlib.py","unit08_base_r.R"),"unit09":("unit09_numpy.py","unit09_stdlib.py","unit09_base_r.R"),"unit10":("unit10_numpy.py","unit10_stdlib.py","unit10_base_r.R")}

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read_values(p):
    rows=list(csv.DictReader(p.open()))
    if len({r["key"] for r in rows})!=len(rows):raise ValueError("duplicate output keys")
    v={r["key"]:float(r["value"]) for r in rows}
    if not all(math.isfinite(x) for x in v.values()):raise ValueError("nonfinite output")
    return v

def close(a,b,key):
    rt=1e-6 if "/se_" in key or key.endswith("/se") else 1e-8
    if not math.isclose(a,b,rel_tol=rt,abs_tol=1e-9):
        raise ValueError(f"numerical mismatch {key}: {a:.17g} versus {b:.17g}")

def compare(a,b):
    if set(a)!=set(b):raise ValueError("missing/extra numerical output keys")
    for k in a:
        if k.endswith(("/n","/visits","/extreme","/draws")) or k in {"n","colleges"}:
            if a[k]!=b[k]:raise ValueError("integer output differs "+k)
        else:close(a[k],b[k],k)

def compare_table(a,b):
    x=list(csv.DictReader(a.open()));y=list(csv.DictReader(b.open()))
    if len(x)!=len(y) or not x or list(x[0])!=list(y[0]):raise ValueError("row schema/inventory differs")
    strings={"student_id","college_id","months_enrolled"}
    for i,(r,s) in enumerate(zip(x,y)):
        for k in r:
            if k in strings:
                if r[k]!=s[k]:raise ValueError(f"raw/ID preservation differs row {i} {k}")
            else:close(float(r[k]),float(s[k]),k)

def preserve(root,path):
    people=list(csv.DictReader(path.open()))
    raw={r["student_id"]:r for r in csv.DictReader((root/"ordinary/data/anchor_registry.csv").open())}
    b={r["student_id"]:r for r in csv.DictReader((root/"ordinary/data/anchor_baseline.csv").open())}
    if [r["student_id"] for r in people]!=sorted(raw):raise ValueError("person inventory/order")
    for r in people:
        s=r["student_id"]
        if r["months_enrolled"]!=raw[s]["months_enrolled"] or int(r["visits_12"])!=int(raw[s]["visits_12"]) or r["college_id"]!=b[s]["college_id"] or r["offer"]!=b[s]["offer"]:
            raise ValueError("original ID/design/data changed")

def boundary(root=ROOT):
    manifest=root/"EXPORT_MANIFEST.json"
    if not manifest.is_file():return {"standalone":False}
    m=json.loads(manifest.read_text())
    if m["catalog"]!=list(CATALOG) or m["repository"]!="nicholaskarlson/model-based" or m["private_content_included"]:
        raise ValueError("public identity/catalog boundary")
    files={p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file() and not any(x in {"build",".git","__pycache__"} for x in p.relative_to(root).parts)}
    if files!=set(m["files"])|{"EXPORT_MANIFEST.json","SHA256SUMS"}:raise ValueError("unknown/missing export file")
    for name,h in m["files"].items():
        if Path(name).is_absolute() or ".." in Path(name).parts or sha(root/name)!=h:raise ValueError("export bytes changed "+name)
    sums={line.split(None,1)[1]:line.split()[0] for line in (root/"SHA256SUMS").read_text().splitlines()}
    if set(sums)!=files-{"SHA256SUMS"}:raise ValueError("export checksum inventory")
    for name,h in sums.items():
        if sha(root/name)!=h:raise ValueError("export checksum mismatch")
    return {"standalone":True,"files":len(m["files"])}

def execute_unit01(out,base_r=False,root=ROOT):
    if out.exists():raise ValueError("choose a fresh output directory")
    if not (3,10)<=sys.version_info[:2]<=(3,12):raise ValueError("Python 3.10-3.12 required")
    import numpy as np
    if np.__version__!="1.26.4":raise ValueError("NumPy 1.26.4 required")
    boundary_report=boundary(root)
    rex=shutil.which("Rscript")
    if base_r and not rex:raise ValueError("actual Rscript required; no three-route success inferred")
    out.mkdir(parents=True);env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1")
    # Analyzer root contains only raw inputs/specifications/primitives. No answers.
    sandbox=out/"inputs";sandbox.mkdir()
    for name in ("data","model-specs","primitives"):shutil.copytree(root/"ordinary"/name,sandbox/name)
    runs=[];outputs=[]
    for label,filename in zip(["numpy","stdlib","base_r"],CATALOG["unit01"]):
        if label=="base_r" and not base_r:continue
        output=out/f"unit01_{label}.csv";script=root/"ordinary/source"/filename
        command=([rex,"--vanilla"] if label=="base_r" else [sys.executable])+[str(script),str(sandbox),str(output)]
        start=time.monotonic()
        result=subprocess.run(command,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=180)
        log=out/f"{label}.log";log.write_text(result.stdout)
        expected="UNIT01_"+label.upper()+"_OK"
        if result.returncode!=0 or expected not in result.stdout:raise ValueError(f"{label} failed; inspect {log}")
        values=read_values(output)
        if outputs:compare(read_values(outputs[0]),values)
        for suffix in ("people","colleges"):
            p=output.with_name(output.stem+"_"+suffix+".csv")
            if not p.is_file():raise ValueError("missing audit table "+suffix)
            if outputs:compare_table(outputs[0].with_name(outputs[0].stem+"_"+suffix+".csv"),p)
        preserve(root,output.with_name(output.stem+"_people.csv"))
        outputs.append(output);runs.append({"route":label,"command":command,"exit_code":result.returncode,"log":log.name,"log_sha256":sha(log),"seconds":round(time.monotonic()-start,3)})
        print("MODEL_BASED_ROUTE_OK unit01 route="+label,flush=True)
    reference=root/"ordinary/expected-results/unit01.csv"
    if not reference.exists():raise ValueError("missing accepted checking reference")
    compare(read_values(reference),read_values(outputs[0]))
    report={"status":"success","catalog":["unit01"],"cases":1,"routes":len(outputs),"boundary":boundary_report,
            "summary_keys":len(read_values(reference)),"people":1219,"colleges":16,"analyzer_root_excludes_expected_hidden":True,
            "runs":runs,"outputs":{p.name:sha(p) for p in out.glob("*.csv")},"remote_ci_claimed":False}
    (out/"report.json").write_text(json.dumps(report,indent=2)+"\n")
    marker="MODEL_BASED_CASE_OK" if base_r else "MODEL_BASED_NUMERIC_OK"
    print(marker+" unit01 paths="+str(len(outputs)),flush=True)
    return report

def execute(out,base_r=False,root=ROOT,case=None):
    from check_unit05 import execute as ordinal
    from check_unit02 import execute as likelihood
    from check_unit03 import execute as misspecification
    from check_unit04 import execute as binary
    from check_unit06 import execute as counts
    from check_unit07 import execute as resampling
    from check_unit08 import execute as dependence
    from check_unit09 import execute as multiplicity
    from check_unit10 import execute as simulation
    cases={'unit01':execute_unit01,'unit02':likelihood,'unit03':misspecification,'unit04':binary,'unit05':ordinal,'unit06':counts,'unit07':resampling,'unit08':dependence,'unit09':multiplicity,'unit10':simulation}
    if case is not None:return cases[case](out,base_r,root)
    if out.exists():raise ValueError('fresh full-catalog output required')
    out.mkdir(parents=True)
    reports={name:runner(out/name,base_r,root) for name,runner in cases.items()}
    report={'status':'success','catalog':list(CATALOG),'cases':len(reports),'routes':3 if base_r else 2,'summary_keys':sum(r['summary_keys'] for r in reports.values()),'case_reports':reports,'remote_ci_claimed':False}
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    return report

def main():
    p=argparse.ArgumentParser();p.add_argument("--case",choices=list(CATALOG),default=None)
    p.add_argument("--base-r",action="store_true");p.add_argument("--numeric",action="store_true")
    p.add_argument("--boundary-only",action="store_true");p.add_argument("--outdir",type=Path,default=ROOT/"build/unit01")
    a=p.parse_args()
    if a.boundary_only:print("MODEL_BASED_BOUNDARY_OK",json.dumps(boundary()));return
    execute(a.outdir.resolve(),a.base_r,case=a.case)
if __name__=="__main__":
    try:main()
    except (ValueError,OSError,subprocess.SubprocessError) as e:sys.exit("MODEL_BASED_ERROR "+str(e))
