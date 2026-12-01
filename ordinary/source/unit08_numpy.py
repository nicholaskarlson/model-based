"""Array block GLS, direct small covariance inverses and projected Newton fitting."""
import csv,math,sys
from pathlib import Path
import numpy as np
def dot(a,b):return float(np.dot(a,b))
def scale(a,s):return (np.asarray(a)*s).tolist()
def prepare(blocks,p):
 out=[]
 for b in blocks:
  X=np.array([r['x'] for r in b['rows']],float);y=np.array([r['y'] for r in b['rows']],float);t=np.array([r['t'] for r in b['rows']],float);out.append((X,y,t,b['college']))
 return out

def profile(pre,p,lam,kind):
 C=np.zeros((p,p));d=np.zeros(p);yy=0.;ld=0.;n=0;parts=[];aux=[]
 for X,y,t,cg in pre:
  nn=len(y);n+=nn;one=np.ones(nn)
  if nn>3:K=np.eye(nn)-lam[0]/(1+lam[0]*nn)*np.ones((nn,nn));logdet=math.log1p(lam[0]*nn)
  else:
   V=np.eye(nn)+lam[0]*np.outer(one,one)+lam[1]*np.outer(t,t);sg,logdet=np.linalg.slogdet(V)
   if sg!=1:raise ValueError('block covariance')
   K=np.linalg.solve(V,np.eye(nn))
  cc=X.T@K@X;dd=X.T@K@y;C+=cc;d+=dd;yy+=float(y@K@y);ld+=logdet;parts.append((list(range(p)),cc.tolist(),dd.tolist(),None,None,None,None,cg));aux.append((X,y,K,one,t))
 sg,ldc=np.linalg.slogdet(C)
 if sg!=1 or np.linalg.eigvalsh(C)[0]<=1e-12:raise ValueError('rank/information')
 inv=np.linalg.solve(C,np.eye(p));beta=np.linalg.solve(C,d);q=yy-float(beta@d);df=n-p if kind=='REML' else n
 if q<=0:raise ValueError('zero variance')
 g=np.zeros(2)
 for X,y,K,one,t in aux:
  res=y-X@beta
  for j,z in enumerate([one,t]):
   kz=K@z;v=X.T@kz;g[j]+=float(z@kz)-df/q*float(res@kz)**2-(float(v@inv@v) if kind=='REML' else 0.)
 return dict(objective=df*math.log(q/df)+ld+(ldc if kind=='REML' else 0),beta=beta.tolist(),inverse=inv.tolist(),sigma=q/df,score=g.tolist(),parts=parts)

def estimate(blocks,p,dims,kind):
 pre=prepare(blocks,p);n=sum(len(b['rows']) for b in blocks);cand=[]
 def ev(v):return profile(pre,p,list(v),kind)
 x=np.zeros(2);cand.append((x.copy(),ev(x)))
 for j in range(dims):
  z=ev(x)
  if z['score'][j]>=0:continue
  lo=0.;hi=100.;test=x.copy();test[j]=hi
  if ev(test)['score'][j]<0:raise ValueError('upper variance solution')
  for _ in range(65):
   test[j]=(lo+hi)/2
   if ev(test)['score'][j]>0:hi=test[j]
   else:lo=test[j]
  cand.append((test.copy(),ev(test)))
 if dims==2:
  for start in [[.1,.1],[1.,1.],[4.,.25]]:
   x=np.array(start,float)
   for _ in range(100):
    z=ev(x);g=np.array(z['score']);pg=g.copy();pg[(x==0)&(g>0)]=0
    if np.max(np.abs(pg))/n<2e-13:break
    H=np.zeros((2,2))
    for j in range(2):
     step=1e-4*max(1,x[j]);a=x.copy();b=x.copy();a[j]=max(0,x[j]-step);b[j]+=step;H[:,j]=(np.array(ev(b)['score'])-np.array(ev(a)['score']))/(b[j]-a[j])
    H=(H+H.T)/2;small=np.linalg.eigvalsh(H)[0]
    if small<=0:H+=np.eye(2)*(1-small)
    direction=np.linalg.solve(H,g);alpha=1.
    for _ in range(35):
     trial=np.clip(x-alpha*direction,0,100);q=ev(trial)
     if q['objective']<=z['objective']+1e-10 and np.any(trial!=x):break
     alpha/=2
    else:break
    x=trial
   z=ev(x);g=np.array(z['score']);pg=g.copy();pg[(x==0)&(g>0)]=0
   if np.max(np.abs(pg))/n<1e-8:cand.append((x.copy(),z))
 x,z=min(cand,key=lambda v:v[1]['objective'])
 for j in range(dims):
  if x[j]>=99.999 or (x[j]>0 and abs(z['score'][j])/n>1e-8) or (x[j]==0 and z['score'][j]<-n*1e-8):raise ValueError('variance KKT check')
 z['lambda']=x.tolist();return z

def robust(blocks,z,p):
 scores={};beta=np.array(z['beta'])
 for ix,C,d,a,b,c,e,cg in z['parts']:scores[cg]=scores.get(cg,np.zeros(p))+np.array(d)-np.array(C)@beta
 S=np.array(list(scores.values()));A=np.array(z['inverse']);n=sum(len(b['rows']) for b in blocks);G=len(scores)
 return (G/(G-1)*(n-1)/(n-p)*(A@S.T@S@A)).tolist()
def rowcov(rows,z):
 X=np.array([r['x'] for r in rows]);y=np.array([r['y'] for r in rows]);res=y-X@np.array(z['beta']);A=np.array(z['inverse']);n,p=X.shape;S=X*res[:,None];return (n/(n-p)*A@S.T@S@A).tolist()
def contrast(beta,v,w,c):
 c=np.array(c);return float(c@beta),math.sqrt(float(c@v@c)),math.sqrt(max(0,float(c@w@c)))
def survey(pp,G):
 units={}
 for r in pp:units.setdefault(r['var_stratum'],set()).add(r['var_unit'])
 if len(units)!=6 or sum(map(len,units.values()))!=18:raise ValueError('variance structure')
 people=[{k:r[k] for k in ['student_id','college_id','var_stratum','var_unit','base_weight']+[f'repw{i:02d}' for i in range(1,19)]}|dict(gpa12=G.get(r['student_id'],{}).get('gpa12',''),included=int(G.get(r['student_id'],{}).get('gpa12','')!='')) for r in pp];W=np.array([[float(r['base_weight'])]+[float(r[f'repw{i:02d}']) for i in range(1,19)] for r in people]);inc=np.array([r['included']==1 for r in people]);Y=np.array([float(r['gpa12']) if r['included'] else 0. for r in people]);w=W[:,0]
 if not np.all(np.isfinite(W)) or np.min(w)<=0 or np.min(W)<0:raise ValueError('weight domain')
 total=W[inc].sum(axis=0);means=(W[inc].T@Y[inc])/total;mu=float(means[0]);rr=[];scalev=[]
 for j in range(1,19):
  omitted={(people[i]['var_stratum'],people[i]['var_unit']) for i in np.flatnonzero(W[:,j]==0)}
  if len(omitted)!=1:raise ValueError('deleted unit')
  st,un=next(iter(omitted));h=len(units[st]);mult=np.array([0. if (r['var_stratum'],r['var_unit'])==(st,un) else h/(h-1) if r['var_stratum']==st else 1. for r in people]);expected=w*mult
  if not np.all(np.isclose(W[:,j],expected,rtol=1e-7,atol=1e-6)):raise ValueError('replicate weight pattern')
  sc=(h-1)/h;scalev.append(sc);rr.append(dict(replicate=j,stratum=st,unit=un,h=h,estimate=float(means[j]),rscale=sc,contribution=sc*(float(means[j])-mu)**2))
 variance=float(np.array(scalev)@((means[1:]-mu)**2));sw=float(total[0]);allw=float(w.sum());N=int(inc.sum());iid=float(N/(N-1)*np.sum((w[inc]*(Y[inc]-mu)/sw)**2));se=math.sqrt(variance)
 return dict(people=sorted(people,key=lambda r:r['student_id']),replicates=rr,estimate=mu,se=se,lower=mu-1.959963984540054*se,upper=mu+1.959963984540054*se,iid_se=math.sqrt(iid),variance_ratio=variance/iid,kish_n=sw**2/float(w[inc]@w[inc]),observed_fraction=sw/allw,roster_lower=mu*sw/allw,roster_upper=(mu*sw+4*(allw-sw))/allw,design_df=12.)

def read(p):
 with p.open() as f:return list(csv.DictReader(f))
def need(q,m):
 if not q:raise ValueError(m)
def write(p,r):
 need(bool(r),'empty output');p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(r[0]),lineterminator="\n");w.writeheader();w.writerows(r)
def run(root,out):
 cfg={r['key']:float(r['value']) for r in read(root/'model-specs/unit08-settings.csv')};need(cfg=={'z':1.959963984540054,'t15':2.131449545559323,'upper':100.,'score':1e-8,'absolute':1e-9,'relative':1e-8},'settings changed')
 b=read(root/'data/anchor_baseline.csv');pp=read(root/'data/anchor_participants.csv');g=read(root/'data/anchor_registry.csv');f=read(root/'data/anchor_followup.csv')
 for rr in [b,pp,g]:need(len({r['student_id'] for r in rr})==len(rr),'duplicate student')
 need(len(b)==1219 and len(pp)==1600 and len(g)==1219 and len(f)==3657,'roster counts')
 B={r['student_id']:r for r in b};P={r['student_id']:r for r in pp};G={r['student_id']:r for r in g};need(set(B)==set(G)=={s for s in P if P[s]['responded_baseline']=='1'},'respondent join')
 F={(r['student_id'],int(r['wave_month'])):r for r in f};need(len(F)==len(f) and set(F)=={(s,t) for s in B for t in [3,6,12]},'occasion inventory')
 colleges=sorted({r['college_id'] for r in b});need(len(colleges)==16,'colleges');people=[];occasions=[];growth=[];grade=[];students=[]
 for s in sorted(B):
  x,p,y=B[s],P[s],G[s];need(x['college_id']==p['college_id'] and x['offer'] in {'0','1'},'college/offer');cg=colleges.index(x['college_id']);off=int(x['offer']);need(p['part_time'] in {'0','1'} and 0<=float(p['prior_grade'])<=4,'covariate')
  inc=int(y['gpa12']!='');people.append(dict(student_id=s,college_id=x['college_id'],offer=x['offer'],part_time=p['part_time'],prior_grade=p['prior_grade'],gpa12=y['gpa12'],included=inc))
  if inc:
   v=float(y['gpa12']);need(0<=v<=4 and y['exit_type']!='consent_withdrawn','grade/consent');grade.append(dict(student=s,college=x['college_id'],x=[1.,float(p['part_time']),float(p['prior_grade'])-3],y=v,t=0.))
  obs=[]
  for month in [0,3,6,12]:
   rr=x if month==0 else F[s,month];raw=[rr['wb'+str(k)] for k in range(1,6)];need(all(v=='' or v in {'1','2','3','4','5'} for v in raw),'item range');ok=int(month in [0,3,12] and all(v!='' for v in raw));score=(sum(float(v) if i!=3 else 6-float(v) for i,v in enumerate(raw))/5) if ok else '';occasions.append(dict(student_id=s,college_id=x['college_id'],offer=x['offer'],month=month,wb1=raw[0],wb2=raw[1],wb3=raw[2],wb4=raw[3],wb5=raw[4],included=ok,score=score))
   if ok:
    t=month/12;v=[0.]*16+[float(off),t,off*t];v[cg]=1.;rec=dict(student=s,college=x['college_id'],x=v,y=score,t=t,month=month,offer=off);growth.append(rec);obs.append(month)
  students.append(dict(student_id=s,college_id=x['college_id'],occasions=len(obs),mask=';'.join(map(str,obs))))
 need(len(grade)==1116 and len(growth)==2646 and sum(r['occasions']>0 for r in students)==1195,'declared analysis inventory')
 tables={'people':people,'occasions':occasions,'growth_students':students,'fits':[],'coefficients':[],'covariance':[],'contrasts':[],'shrinkage':[],'growth_waves':[],'growth_pairs':[],'survey_people':[],'survey_replicates':[],'fixtures':[]};vals={'roster/N':1219,'roster/missing':103,'growth/records':2646,'growth/students':1195,'survey/roster':1600};models={}
 def put(k,v):need(math.isfinite(v),'nonfinite summary '+k);vals[k]=float(v)
 def group(data,unit):
  out=[]
  for key in sorted({r[unit] for r in data}):
   rr=[r for r in data if r[unit]==key];out.append(dict(id=key,college=rr[0]['college'],rows=rr))
  return out
 def savefit(name,data,blocks,dims,kind,terms):
  z=estimate(blocks,len(terms),dims,kind);models[name]=(z,data,blocks);n=len(data);p=len(terms);sig=z['sigma'];beta=z['beta'];inv=z['inverse'];model=scale(inv,sig);rob=robust(blocks,z,p);z['model_cov']=model;z['robust_cov']=rob
  row=dict(fit=name,method=kind,n=n,p=p,lambda0=z['lambda'][0],lambda1=z['lambda'][1],residual=sig,tau0=sig*z['lambda'][0],tau1=sig*z['lambda'][1],loglik=-.5*(z['objective']+(n-p if kind=='REML' else n)*(1+math.log(2*math.pi))),score0=z['score'][0]/n,score1=z['score'][1]/n);row['aic']=2*(p+1+dims)-2*row['loglik'] if kind=='ML' else 0.;tables['fits'].append(row)
  for k,v in row.items():
   if isinstance(v,(float,int)):put('fit/'+name+'/'+k,v)
  for i,t in enumerate(terms):
   se=math.sqrt(model[i][i]);sc=math.sqrt(max(0,rob[i][i]));tables['coefficients'].append(dict(fit=name,term=t,estimate=beta[i],model_se=se,cr1_se=sc));put('coef/'+name+'/'+t+'/estimate',beta[i]);put('coef/'+name+'/'+t+'/model_se',se);put('coef/'+name+'/'+t+'/cr1_se',sc)
   for j,u in enumerate(terms):tables['covariance'].append(dict(fit=name,term=t,other=u,model=model[i][j],cr1=rob[i][j]))
  if name.startswith('growth'):
   for label,t in [('baseline',0.),('annual_change',None),('month12',1.)]:
    c=[0.]*p
    if t is None:c[18]=1.
    else:c[16]=1.;c[18]=t
    v=contrast(beta,model,rob,c);tables['contrasts'].append(dict(fit=name,contrast=label,estimate=v[0],model_se=v[1],cr1_se=v[2],model_lower=v[0]-cfg['z']*v[1],model_upper=v[0]+cfg['z']*v[1],cr1_lower=v[0]-cfg['t15']*v[2],cr1_upper=v[0]+cfg['t15']*v[2]))
    for k,q in zip(['estimate','model_se','cr1_se'],v):put('contrast/'+name+'/'+label+'/'+k,q)
  return z
 gb=group(grade,'college');gg=group(growth,'student');terms=['intercept','part_time','prior_centered'];ols=savefit('grade_ols',grade,gb,0,'REML',terms);hc=rowcov(grade,ols);put('grade/part_time/hc1_se',math.sqrt(hc[1][1]));put('grade/prior_centered/hc1_se',math.sqrt(hc[2][2]));put('grade/part_time/cr1_lower',ols['beta'][1]-cfg['t15']*math.sqrt(ols['robust_cov'][1][1]));put('grade/part_time/cr1_upper',ols['beta'][1]+cfg['t15']*math.sqrt(ols['robust_cov'][1][1]));
 for kind in ['ML','REML']:savefit('grade_ri_'+kind,grade,gb,1,kind,terms)
 terms=['college_'+c for c in colleges]+['offer','time','offer_time']
 for cov,d in [('independent',0),('ri',1),('ris',2)]:
  for kind in ['ML','REML']:savefit('growth_'+cov+'_'+kind,growth,gg,d,kind,terms)
 z=models['grade_ri_REML'][0];put('grade/icc',z['lambda'][0]/(1+z['lambda'][0]))
 for bl in gb:
  rr=bl['rows'];res=[r['y']-dot(r['x'],z['beta']) for r in rr];sh=z['lambda'][0]*len(rr)/(1+z['lambda'][0]*len(rr));tables['shrinkage'].append(dict(college_id=bl['id'],n=len(rr),raw_mean=sum(res)/len(rr),factor=sh,conditional_intercept=sh*sum(res)/len(rr)))
 z=models['growth_ris_REML'][0]
 for month in [0,3,12]:
  for arm in [0,1]:
   rr=[r for r in growth if r['month']==month and r['offer']==arm];obs=sum(r['y'] for r in rr)/len(rr);fit=sum(dot(r['x'],z['beta']) for r in rr)/len(rr);tables['growth_waves'].append(dict(month=month,offer=arm,n=len(rr),observed=obs,fitted=fit,residual=obs-fit))
 for a,bm in [(0,3),(0,12),(3,12)]:
  products=[]
  for bl in gg:
   d={r['month']:r for r in bl['rows']}
   if a in d and bm in d:products.append((d[a]['y']-dot(d[a]['x'],z['beta']))*(d[bm]['y']-dot(d[bm]['x'],z['beta'])))
  tables['growth_pairs'].append(dict(month0=a,month1=bm,n=len(products),product=sum(products)/len(products),working_covariance=z['sigma']*(z['lambda'][0]+z['lambda'][1]*a*bm/144)))
 sv=survey(pp,G);tables['survey_people']=sv.pop('people');tables['survey_replicates']=sv.pop('replicates')
 for k,v in sv.items():put('survey/'+k,v)
 # Separate declared arithmetic fixtures, not new World samples.
 fixturegroups=[[0.,2.,1.],[3.,5.,4.],[6.,8.,7.]]
 for name,groups in [('balanced',fixturegroups),('zero',[[0.,2.],[0.,2.],[0.,2.]])]:
  bb=[dict(id=str(i),college=str(i),rows=[dict(x=[1.],y=y,t=0.) for y in ys]) for i,ys in enumerate(groups)];z=estimate(bb,1,1,'REML');tables['fixtures'].append(dict(case=name,estimate=z['beta'][0],residual=z['sigma'],tau0=z['sigma']*z['lambda'][0]))
 for s,rr in tables.items():write(out.with_name(out.stem+'_'+s+'.csv'),rr)
 write(out,[dict(key=k,value=vals[k]) for k in sorted(vals)]);print('UNIT08_ROUTE_OK')
if __name__=='__main__':
 try:run(Path(sys.argv[1]),Path(sys.argv[2]))
 except Exception as e:sys.exit('UNIT08_ERROR '+str(e))
