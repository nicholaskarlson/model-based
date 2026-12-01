"""Input validation and report assembly only; no fitted answers enter analyzers.

The Python routes share this I/O layer. Regression, cluster scores, t tails,
adjustments and exact-law enumeration are supplied by separate numeric engines.
"""
import csv,json,math,sys
from pathlib import Path
METHODS=('none','bonferroni','holm','bh','by')
ENDPOINTS=tuple('wb'+str(i)+'_m3' for i in range(1,6))+('gpa12',)
COLLEGES=tuple('TC'+str(i).zfill(2) for i in (1,2,4,7,11,12,15,17,21,23,25,30,31,33,35,36))
def need(x,m):
 if not x:raise ValueError(m)
def read(p):
 with p.open(newline='') as f:return list(csv.DictReader(f))
def load(root):
 c=json.loads((root/'model-specs/unit09-contract.json').read_text())
 need(tuple(x['endpoint'] for x in c['family'])==ENDPOINTS,'family inventory')
 need(c['settings']['alpha']==.05 and c['settings']['df']==15 and c['settings']['parameters']==17,'frozen settings')
 B=read(root/'data/anchor_baseline.csv');R=read(root/'data/anchor_registry.csv');F=read(root/'data/anchor_followup.csv')
 b={r['student_id']:r for r in B};g={r['student_id']:r for r in R};f={(r['student_id'],r['wave_month']):r for r in F}
 need(len(b)==len(B)==1219 and len(g)==len(R)==1219 and set(g)==set(b),'baseline/registry IDs')
 need(len(f)==len(F)==3*1219 and set(f)=={(s,str(m)) for s in b for m in (3,6,12)},'followup ID/wave inventory')
 need({r['college_id'] for r in B}==set(COLLEGES) and all(r['offer'] in {'0','1'} for r in B),'college/offer design')
 people=[];data={}
 for spec in c['family']:
  ep=spec['endpoint'];rr=[]
  for s in sorted(b):
   source=f[s,'3'] if spec['source']=='followup' else g[s];raw=source[spec['column']]
   if raw!='':
    y=float(raw);lo,hi=spec['range'];need(math.isfinite(y) and lo<=y<=hi,'raw endpoint range')
    if spec['source']=='followup':need(y.is_integer(),'ordinal raw endpoint')
    y=6-y if spec['key']=='6-raw' else y
   else:y=None
   row={'endpoint':ep,'student_id':s,'college_id':b[s]['college_id'],'offer':b[s]['offer'],'raw':raw,'included':int(y is not None),'score':'' if y is None else y}
   people.append(row)
   if y is not None:rr.append((s,b[s]['college_id'],int(b[s]['offer']),y))
  need(all({r[2] for r in rr if r[1]==cg}=={0,1} for cg in COLLEGES),'lost endpoint college/offer cell')
  need(len(rr)>17,'endpoint residual df');data[ep]=rr
 return c,people,data
def write(p,rows):
 need(bool(rows),'empty report')
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def deliver(root,out,engine):
 c,people,data=load(root);alpha=c['settings']['alpha'];m=len(ENDPOINTS);summary={};endpoint=[];coef=[];scores=[];influences={}
 q=engine.critical(alpha);qb=engine.critical(alpha/m)
 for ep in ENDPOINTS:
  rr=data[ep];z=engine.fit(rr);beta=z['beta'];se=z['se'];n=len(rr);p=engine.tail(abs(beta/se))
  need(math.isfinite(beta) and math.isfinite(se) and se>0 and math.isfinite(p) and 0<=p<=1,'finite endpoint inference')
  endpoint.append(dict(endpoint=ep,n=n,missing=1219-n,estimate=beta,se=se,t=beta/se,df=15,p=p,ordinary_lower=beta-q*se,ordinary_upper=beta+q*se,bonferroni_lower=beta-qb*se,bonferroni_upper=beta+qb*se))
  for term,value in zip(list(COLLEGES)+['offer'],z['coefficients']):coef.append(dict(endpoint=ep,term=term,estimate=value))
  influences[ep]=z['influences']
  for cg,v in zip(COLLEGES,z['influences']):scores.append(dict(endpoint=ep,college_id=cg,influence=v))
  for k,v in endpoint[-1].items():
   if k!='endpoint':summary['unit09/endpoint/'+ep+'/'+k]=v
  summary['unit09/endpoint/'+ep+'/cr1_multiplier']=z['multiplier'];summary['unit09/endpoint/'+ep+'/max_score']=z['max_score']
 pv=[r['p'] for r in endpoint];adjusted=engine.adjust(pv)
 order=sorted(range(m),key=lambda i:(pv[i],ENDPOINTS[i]));ranks={j:i+1 for i,j in enumerate(order)}
 for i,row in enumerate(endpoint):
  row['rank']=ranks[i]
  for method in METHODS:
   row['adjusted_'+method]=adjusted[method][i];row['reject_'+method]=int(adjusted[method][i]<=alpha)
   summary['unit09/endpoint/'+row['endpoint']+'/adjusted_'+method]=adjusted[method][i]
   summary['unit09/endpoint/'+row['endpoint']+'/reject_'+method]=row['reject_'+method]
 covariance=[]
 for a in ENDPOINTS:
  for b in ENDPOINTS:
   cv=engine.cross(influences[a],influences[b]);sa=next(r['se'] for r in endpoint if r['endpoint']==a);sb=next(r['se'] for r in endpoint if r['endpoint']==b)
   covariance.append(dict(endpoint=a,other=b,covariance=cv,correlation=cv/(sa*sb)))
 selected=endpoint[order[0]]
 for k in ['p','estimate','se','ordinary_lower','ordinary_upper','bonferroni_lower','bonferroni_upper']:summary['unit09/selected/'+k]=selected[k]
 summary.update({'unit09/family/m':m,'unit09/family/alpha':alpha,'unit09/family/critical_ordinary':q,'unit09/family/critical_bonferroni':qb,'unit09/family/harmonic':sum(1/i for i in range(1,m+1)),'unit09/selected/index':order[0]+1})
 for method in METHODS:summary['unit09/family/reject_'+method]=sum(r['reject_'+method] for r in endpoint)
 fixtures=[];fr=read(root/'model-specs/unit09-fixtures.csv')
 for case in dict.fromkeys(r['case'] for r in fr):
  rows=[r for r in fr if r['case']==case];ids=[r['endpoint'] for r in rows];need(len(set(ids))==len(ids),'duplicate endpoint fixture');pp=[float(r['p']) for r in rows];adj=engine.adjust(pp)
  for i,r in enumerate(rows):
   row=dict(case=case,endpoint=r['endpoint'],p=pp[i])
   for meth in METHODS:row[meth]=adj[meth][i];row['reject_'+meth]=int(adj[meth][i]<=alpha)
   fixtures.append(row)
 laws,states=engine.exact(alpha)
 for row in laws:
  for k,v in row.items():
   if k not in {'law','method'} and v!='':summary['unit09/exact/'+row['law']+'/'+row['method']+'/'+k]=v
 out.parent.mkdir(parents=True,exist_ok=True);write(out,[dict(key=k,value=v) for k,v in sorted(summary.items())])
 for suffix,rows in [('people',people),('endpoints',endpoint),('coefficients',coef),('cluster_scores',scores),('covariance',covariance),('fixtures',fixtures),('laws',laws),('states',states)]:write(out.with_name(out.stem+'_'+suffix+'.csv'),rows)
 print('UNIT09_ROUTE_OK engine='+engine.__name__+' selected='+selected['endpoint']+' summaries='+str(len(summary)),flush=True)
