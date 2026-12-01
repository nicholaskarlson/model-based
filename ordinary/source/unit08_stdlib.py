"""Scalar sufficient statistics, Woodbury blocks and independently solved profiles."""
import csv,math,sys
from pathlib import Path
def dot(a,b):return sum(x*y for x,y in zip(a,b))
def zeros(n):return [[0.]*n for _ in range(n)]
def scale(a,s):return [[x*s for x in r] for r in a]
def inverse(a):
 n=len(a);l=zeros(n)
 for i in range(n):
  for j in range(i+1):
   v=a[i][j]-sum(l[i][k]*l[j][k] for k in range(j))
   if i==j:
    if v<=1e-12:raise ValueError('rank/positive information')
    l[i][j]=math.sqrt(v)
   else:l[i][j]=v/l[j][j]
 inv=zeros(n)
 for j in range(n):
  u=[0.]*n
  for i in range(n):u[i]=((1. if i==j else 0.)-sum(l[i][k]*u[k] for k in range(i)))/l[i][i]
  v=[0.]*n
  for i in reversed(range(n)):v[i]=(u[i]-sum(l[k][i]*v[k] for k in range(i+1,n)))/l[i][i]
  for i in range(n):inv[i][j]=v[i]
 return inv,2*sum(math.log(l[i][i]) for i in range(n))
def prepare(blocks,p):
 out=[]
 for bl in blocks:
  rr=bl['rows'];ix=[i for i in range(p) if any(r['x'][i]!=0 for r in rr)];xx=[[r['x'][i] for i in ix] for r in rr];ys=[r['y'] for r in rr];ts=[r['t'] for r in rr];k=len(ix);n=len(rr);u0=[sum(x[j] for x in xx) for j in range(k)];u1=[sum(x[j]*t for x,t in zip(xx,ts)) for j in range(k)]
  out.append(dict(ix=ix,n=n,st=sum(ts),stt=dot(ts,ts),u0=u0,u1=u1,v0=sum(ys),v1=dot(ys,ts),yy=dot(ys,ys),xx=[[sum(x[i]*x[j] for x in xx) for j in range(k)] for i in range(k)],xy=[sum(x[i]*y for x,y in zip(xx,ys)) for i in range(k)],college=bl['college']))
 return out

def profile(pre,p,lam,kind):
 C=zeros(p);d=[0.]*p;yy=0.;ld=0.;parts=[];tr=[0.,0.];n=0
 for z in pre:
  a,b=lam;n+=z['n'];nn,st,stt=z['n'],z['st'],z['stt'];det=(1+a*nn)*(1+b*stt)-a*b*st*st
  if det<=0:raise ValueError('nonpositive block')
  h00=a*(1+b*stt)/det;h01=-a*b*st/det;h11=b*(1+a*nn)/det;u,v=z['u0'],z['u1'];v0,v1=z['v0'],z['v1'];ix=z['ix'];k=len(ix)
  cc=[[z['xx'][i][j]-h00*u[i]*u[j]-h01*(u[i]*v[j]+v[i]*u[j])-h11*v[i]*v[j] for j in range(k)] for i in range(k)];dd=[z['xy'][i]-h00*u[i]*v0-h01*(u[i]*v1+v[i]*v0)-h11*v[i]*v1 for i in range(k)]
  yy+=z['yy']-h00*v0*v0-2*h01*v0*v1-h11*v1*v1;ld+=math.log(det)
  for i,j in enumerate(ix):
   d[j]+=dd[i]
   for j2,l in enumerate(ix):C[j][l]+=cc[i][j2]
  a0=[u[i]*(1-h00*nn-h01*st)+v[i]*(-h01*nn-h11*st) for i in range(k)];a1=[u[i]*(-h00*st-h01*stt)+v[i]*(1-h01*st-h11*stt) for i in range(k)]
  e0=v0*(1-h00*nn-h01*st)+v1*(-h01*nn-h11*st);e1=v0*(-h00*st-h01*stt)+v1*(1-h01*st-h11*stt);tr[0]+=nn-h00*nn*nn-2*h01*nn*st-h11*st*st;tr[1]+=stt-h00*st*st-2*h01*st*stt-h11*stt*stt
  parts.append((ix,cc,dd,a0,a1,e0,e1,z['college']))
 inv,ldc=inverse(C);beta=[dot(row,d) for row in inv];q=yy-dot(beta,d);df=n-p if kind=='REML' else n
 if q<=0:raise ValueError('zero residual variance')
 obj=df*math.log(q/df)+ld+(ldc if kind=='REML' else 0);g=[]
 for j in range(2):
  ss=0.;corr=0.
  for ix,cc,dd,a0,a1,e0,e1,cg in parts:
   aa=a0 if j==0 else a1;ee=e0 if j==0 else e1;ss+=(ee-dot(aa,[beta[i] for i in ix]))**2
   if kind=='REML':corr+=sum(aa[i]*inv[ix[i]][ix[k]]*aa[k] for i in range(len(ix)) for k in range(len(ix)))
  g.append(tr[j]-corr-df/q*ss)
 return dict(objective=obj,beta=beta,inverse=inv,sigma=q/df,score=g,parts=parts,lambda_=lam)

def estimate(blocks,p,dims,kind):
 pre=prepare(blocks,p);n=sum(z['n'] for z in pre);candidates=[]
 def ev(x):return profile(pre,p,x,kind)
 def one(j,base):
  # Fixed scalar bracket, derivative bisection, exact zero face.
  x=base[:];x[j]=0.;a=ev(x)
  if a['score'][j]>=0:return x,a
  x[j]=100.;b=ev(x)
  if b['score'][j]<0:raise ValueError('variance upper bound')
  lo=0.;hi=100.
  for _ in range(70):
   mid=(lo+hi)/2;x[j]=mid;z=ev(x)
   if z['score'][j]>0:hi=mid
   else:lo=mid
  return x[:],ev(x)
 candidates.append(([0.,0.],ev([0.,0.])))
 if dims>=1:candidates.append(one(0,[0.,0.]))
 if dims==2:
  candidates.append(one(1,[0.,0.]))
  for initial in [[.1,.1],[1.,1.],[4.,.25]]:
   x=initial[:]
   for it in range(100):
    z=ev(x);g=z['score']
    if max(abs(v)/n for v in g)<2e-13:break
    H=[]
    for j in range(2):
     h=1e-4*max(1,x[j]);lo=x[:];hi=x[:];lo[j]=max(0,x[j]-h);hi[j]+=h;gl=ev(lo)['score'];gh=ev(hi)['score'];H.append([(gh[k]-gl[k])/(hi[j]-lo[j]) for k in range(2)])
    h00,h10=H[0];h01,h11=H[1];cross=(h01+h10)/2;det=h00*h11-cross*cross
    step=[(h11*g[0]-cross*g[1])/det,(h00*g[1]-cross*g[0])/det] if det>0 and h00>0 else [g[j]/max(1,abs(H[j][j])) for j in range(2)]
    alpha=1.
    for _ in range(35):
     q=[max(0.,min(100.,x[j]-alpha*step[j])) for j in range(2)];zz=ev(q)
     if zz['objective']<=z['objective']+1e-10 and q!=x:break
     alpha/=2
    else:break
    x=q
   z=ev(x)
   if all((x[j]==0 and z['score'][j]>=-n*1e-8) or (x[j]>0 and abs(z['score'][j])/n<1e-8) for j in range(2)):candidates.append((x,z))
 x,z=min(candidates,key=lambda q:q[1]['objective'])
 for j in range(dims):
  if x[j]>=99.999 or (x[j]>0 and abs(z['score'][j])/n>1e-8) or (x[j]==0 and z['score'][j]<-n*1e-8):raise ValueError('unresolved variance optimum')
 z['lambda']=x;return z

def robust(blocks,z,p):
 scores={}
 for ix,C,d,a,b,c,e,cg in z['parts']:
  v=scores.setdefault(cg,[0.]*p)
  for i,j in enumerate(ix):v[j]+=d[i]-sum(C[i][k]*z['beta'][ix[k]] for k in range(len(ix)))
 meat=[[sum(v[i]*v[j] for v in scores.values()) for j in range(p)] for i in range(p)];inv=z['inverse'];n=sum(len(b['rows']) for b in blocks);G=len(scores);f=G/(G-1)*(n-1)/(n-p)
 return [[f*sum(inv[i][k]*meat[k][l]*inv[j][l] for k in range(p) for l in range(p)) for j in range(p)] for i in range(p)]
def rowcov(rows,z):
 p=len(z['beta']);n=len(rows);scores=[[x*(r['y']-dot(r['x'],z['beta'])) for x in r['x']] for r in rows];m=[[sum(v[i]*v[j] for v in scores) for j in range(p)] for i in range(p)];inv=z['inverse'];return [[n/(n-p)*sum(inv[i][k]*m[k][l]*inv[j][l] for k in range(p) for l in range(p)) for j in range(p)] for i in range(p)]
def contrast(beta,v,w,c):return dot(beta,c),math.sqrt(sum(c[i]*v[i][j]*c[j] for i in range(len(c)) for j in range(len(c)))),math.sqrt(max(0,sum(c[i]*w[i][j]*c[j] for i in range(len(c)) for j in range(len(c)))))
def survey(pp,G):
 units={};people=[]
 for r in pp:
  units.setdefault(r['var_stratum'],set()).add(r['var_unit']);w=float(r['base_weight'])
  if not math.isfinite(w) or w<=0:raise ValueError('weight')
  v=G.get(r['student_id'],{}).get('gpa12','');people.append({k:r[k] for k in ['student_id','college_id','var_stratum','var_unit','base_weight']+[f'repw{i:02d}' for i in range(1,19)]}|dict(gpa12=v,included=int(v!='')))
 if len(units)!=6 or sum(map(len,units.values()))!=18:raise ValueError('variance design')
 inc=[r for r in people if r['included']];sw=sum(float(r['base_weight']) for r in inc);allw=sum(float(r['base_weight']) for r in people);mu=sum(float(r['base_weight'])*float(r['gpa12']) for r in inc)/sw;rr=[];variance=0.
 for j in range(1,19):
  k=f'repw{j:02d}';deleted={(r['var_stratum'],r['var_unit']) for r in people if float(r[k])==0}
  if len(deleted)!=1:raise ValueError('replicate deletion')
  st,un=next(iter(deleted));h=len(units[st])
  for r in people:
   expected=0. if (r['var_stratum'],r['var_unit'])==(st,un) else float(r['base_weight'])*(h/(h-1) if r['var_stratum']==st else 1.)
   if not math.isclose(float(r[k]),expected,rel_tol=1e-7,abs_tol=1e-6):raise ValueError('replicate inflation')
  rm=sum(float(r[k])*float(r['gpa12']) for r in inc)/sum(float(r[k]) for r in inc);v=(h-1)/h*(rm-mu)**2;variance+=v;rr.append(dict(replicate=j,stratum=st,unit=un,h=h,estimate=rm,rscale=(h-1)/h,contribution=v))
 iid=len(inc)/(len(inc)-1)*sum((float(r['base_weight'])*(float(r['gpa12'])-mu)/sw)**2 for r in inc);se=math.sqrt(variance)
 return dict(people=sorted(people,key=lambda r:r['student_id']),replicates=rr,estimate=mu,se=se,lower=mu-1.959963984540054*se,upper=mu+1.959963984540054*se,iid_se=math.sqrt(iid),variance_ratio=variance/iid,kish_n=sw**2/sum(float(r['base_weight'])**2 for r in inc),observed_fraction=sw/allw,roster_lower=mu*sw/allw,roster_upper=(mu*sw+4*(allw-sw))/allw,design_df=12.)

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
