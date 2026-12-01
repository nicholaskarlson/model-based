"""Independent scalar coordinate score roots, pivoted inversions and explicit delta algebra."""
import csv,json,math,sys
from pathlib import Path
Z=1.959963984540054
MODELS={'unadjusted':['intercept','offer'],'adjusted':['intercept','offer','prior_centered','part_time','first_gen'],'interaction':['intercept','offer','prior_centered','part_time','first_gen','offer_part_time']}
def need(ok,msg):
 if not ok:raise ValueError(msg)
def rows(p):
 with p.open() as f:return list(csv.DictReader(f))
def write(p,rr):
 with p.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rr[0]),lineterminator='\n');w.writeheader();w.writerows(rr)
def dot(a,b):return math.fsum(x*y for x,y in zip(a,b))
def mv(A,b):return [dot(r,b) for r in A]
def mm(A,B):return [[dot(r,col) for col in zip(*B)] for r in A]
def inv(A,floor=1e-12):
 n=len(A);scale=max(abs(v) for r in A for v in r);need(scale>0 and math.isfinite(scale),'singular information/rank');a=[list(map(float,r))+[float(i==j) for j in range(n)] for i,r in enumerate(A)]
 for j in range(n):
  k=max(range(j,n),key=lambda i:abs(a[i][j]));need(abs(a[k][j])>floor*scale,'singular information/rank');a[j],a[k]=a[k],a[j];d=a[j][j];a[j]=[v/d for v in a[j]]
  for i in range(n):
   if i!=j:
    d=a[i][j];a[i]=[v-d*w for v,w in zip(a[i],a[j])]
 return [r[n:] for r in a]
def sigmoid(t):
 a=math.exp(-abs(t));return 1/(1+a) if t>=0 else a/(1+a)
def softplus(t):return max(t,0)+math.log1p(math.exp(-abs(t)))
def objective(b,X,y):
 eta=[dot(r,b) for r in X];p=[sigmoid(t) for t in eta];g=[math.fsum(r[j]*(yy-pp) for r,yy,pp in zip(X,y,p)) for j in range(len(b))];H=[[math.fsum(pp*(1-pp)*r[i]*r[j] for r,pp in zip(X,p)) for j in range(len(b))] for i in range(len(b))];return math.fsum(yy*t-softplus(t) for yy,t in zip(y,eta)),g,H,p
def certificate(X,y):
 grouped={}
 for x,a in zip(X,y):
  key=tuple(x)
  if key not in grouped:grouped[key]=[0,0]
  grouped[key][int(a)]+=1
 mixed=[x for x,c in sorted(grouped.items()) if min(c)>0];k=len(X[0]);need(len(mixed)>=k,'finite MLE certificate unavailable; separation/rank requires assessment');A=[[math.fsum(r[i]*r[j] for r in mixed) for j in range(k)] for i in range(k)]
 try:inv(A)
 except ValueError:raise ValueError('finite MLE certificate unavailable; separation/rank requires assessment')
 return len(mixed),k

def fit(X,y,start=0.):
 n=len(y);k=len(X[0]);need(len(X)==n and n>k and all(len(r)==k for r in X) and all(math.isfinite(v) for r in X for v in r) and all(v in (0,1) for v in y),'invalid binary fit input');mixed,rank=certificate(X,y);b=[float(start)]*k;eta=[dot(r,b) for r in X];cols=list(zip(*X))
 for iteration in range(120):
  for j,col in enumerate(cols):
   base=[t-b[j]*a for t,a in zip(eta,col)]
   def score(value):return math.fsum(a*(yy-sigmoid(t+value*a)) for a,yy,t in zip(col,y,base))
   lo,hi=-60.,60.;need(score(lo)>0 and score(hi)<0,'coordinate coefficient guard exhausted')
   for _ in range(56):
    middle=(lo+hi)/2
    if score(middle)>0:lo=middle
    else:hi=middle
   b[j]=(lo+hi)/2;eta=[t+b[j]*a for t,a in zip(base,col)]
  ll,g,H,p=objective(b,X,y)
  if max(map(abs,g))/n<=1e-11:break
 else:raise ValueError('logistic coordinate iteration budget exhausted')
 ll,g,H,p=objective(b,X,y);need(max(map(abs,g))/n<=1e-11 and max(map(abs,b))<60,'invalid logistic solution');V=inv(H);hc0=mm(mm(V,[[math.fsum((yy-pp)**2*r[i]*r[j] for r,yy,pp in zip(X,y,p)) for j in range(k)] for i in range(k)]),V);hc=[[v*n/(n-k) for v in r] for r in hc0];need(all(V[i][i]>0 and hc[i][i]>0 for i in range(k)),'nonpositive covariance')
 # A scalar Jacobi rotation independently obtains the minimum information eigenvalue.
 a=[r.copy() for r in H]
 for _ in range(100*k*k):
  i,j=max(((i,j) for i in range(k) for j in range(i+1,k)),key=lambda ij:abs(a[ij[0]][ij[1]]));v=a[i][j]
  if abs(v)<1e-13:break
  angle=.5*math.atan2(2*v,a[j][j]-a[i][i]);c=math.cos(angle);s=math.sin(angle);ai,aj=a[i][i],a[j][j];a[i][i]=c*c*ai-2*s*c*v+s*s*aj;a[j][j]=s*s*ai+2*s*c*v+c*c*aj;a[i][j]=a[j][i]=0.
  for l in range(k):
   if l not in (i,j):
    u,w=a[l][i],a[l][j];a[l][i]=a[i][l]=c*u-s*w;a[l][j]=a[j][l]=s*u+c*w
 mineig=min(a[i][i] for i in range(k));need(mineig>1e-10,'nonpositive information');return {'beta':b,'model':V,'hc1':hc,'ll':ll,'score':max(map(abs,g))/n,'information_min':mineig,'p':p,'mixed':mixed,'rank':rank}
def design(z,x,p,g,model):
 a=[1.,float(z)]
 if model!='unadjusted':a.extend([x,float(p),float(g)])
 if model=='interaction':a.append(z*p)
 return a

def load(root):
 c=json.loads((root/'model-specs/unit04-contract.json').read_text());raw=[rows(root/'data'/n) for n in ['anchor_baseline.csv','anchor_participants.csv','anchor_observed_registry.csv']]
 for rr in raw:need(len(rr)==len({r['student_id'] for r in rr}) and all(r['student_id'] for r in rr),'duplicate/blank ID')
 b,p,o=[{r['student_id']:r for r in rr} for rr in raw];need(set(b)=={s for s,r in p.items() if r['responded_baseline']=='1'}=={s for s,r in o.items() if r['responded_baseline']=='1'} and set(p)==set(o),'respondent/ID join mismatch')
 for q in raw[2]:
  known,label,exit=q['outcome_known'],q['withdrawal_label'],q['exit_type'];t=float(q['exit_month']);need(q['cohort']=='anchor' and q['offer'] in ['0','1'] and q['responded_baseline'] in ['0','1'] and known in ['0','1'],'invalid observation flag');need(math.isfinite(t) and 0<t<=12 and (exit!='none' or t==12),'invalid endpoint horizon');need((known=='0' and label=='' and exit=='consent_withdrawn') or (known=='1' and label in ['0','1'] and ((exit=='withdrawal' and label=='1') or (exit in ['none','transfer'] and label=='0'))),'contradictory canonical label')
 out=[]
 for sid in sorted(b):
  a,d,q=b[sid],p[sid],o[sid];need(a['college_id']==d['college_id'] and a['college_id'] and a['offer']==q['offer'] and d['part_time'] in ['0','1'] and d['first_gen'] in ['0','1'],'design/covariate join mismatch');prior=float(d['prior_grade']);need(math.isfinite(prior) and 0<=prior<=4,'invalid prior grade');out.append({'student_id':sid,'college_id':a['college_id'],'offer':a['offer'],'part_time':d['part_time'],'first_gen':d['first_gen'],'prior_grade':d['prior_grade'],'outcome_known':q['outcome_known'],'withdrawal_label':q['withdrawal_label'],'included':int(q['outcome_known']=='1')})
 need(len({r['college_id'] for r in out})==16,'sixteen colleges required');return c,out

def standardized(b,V,X0,X1):
 need(len(X0)>0 and len(X0)==len(X1) and all(len(r)==len(b) and all(math.isfinite(t) for t in r) for r in X0+X1),'invalid standardization population');p0=[sigmoid(dot(r,b)) for r in X0];p1=[sigmoid(dot(r,b)) for r in X1];N=len(p0);q0=math.fsum(p0)/N;q1=math.fsum(p1)/N;g0=[math.fsum(p*(1-p)*r[j] for r,p in zip(X0,p0))/N for j in range(len(b))];g1=[math.fsum(p*(1-p)*r[j] for r,p in zip(X1,p1))/N for j in range(len(b))];need(0<q0<1 and 0<q1<1,'boundary standardized risk');specs=[('risk0',math.log(q0/(1-q0)),[v/(q0*(1-q0)) for v in g0],'logit'),('risk1',math.log(q1/(1-q1)),[v/(q1*(1-q1)) for v in g1],'logit'),('rd',q1-q0,[a-b for a,b in zip(g1,g0)],'identity'),('rr',math.log(q1/q0),[a/q1-b/q0 for a,b in zip(g1,g0)],'log'),('marginal_or',math.log(q1/(1-q1))-math.log(q0/(1-q0)),[a/(q1*(1-q1))-b/(q0*(1-q0)) for a,b in zip(g1,g0)],'log')];out=[]
 for name,theta,grad,scale in specs:
  v=dot(grad,mv(V,grad));need(math.isfinite(v) and v>0,'nonpositive delta variance');se=math.sqrt(v);fun=sigmoid if scale=='logit' else math.exp if scale=='log' else (lambda t:t);out.append({'quantity':name,'scale':scale,'estimate':fun(theta),'work_estimate':theta,'se_work':se,'lower':fun(theta-Z*se),'upper':fun(theta+Z*se)})
 return out,{'risk0':q0,'risk1':q1,'cov_risks':dot(g0,mv(V,g1)),'var_risk0':dot(g0,mv(V,g0)),'var_risk1':dot(g1,mv(V,g1))}

def fixtures(root):
 rr=rows(root/'model-specs/unit04-fixtures.csv');values={};audit=[];path=[]
 for case in ['regular','complete','quasi']:
  a=[r for r in rr if r['case']==case];x=[float(r['x']) for r in a];y=[float(r['y']) for r in a];X=[[1.,t] for t in x]
  if case=='regular':
   f=fit(X,y);b0,b1=f['beta'];ll=f['ll'];status='finite_mle';strict=tied=0
   for key,v in [('intercept',b0),('slope',b1),('or',math.exp(b1)),('loglik',ll)]:values['fixture/regular/'+key]=v
  else:
   margins=[(2*a-1)*b for a,b in zip(y,x)];need(min(margins)>=0 and max(margins)>0,'invalid separation direction');strict=sum(t>0 for t in margins);tied=sum(t==0 for t in margins);need((case=='complete' and tied==0) or (case=='quasi' and tied>0 and any(t==0 and a==0 for t,a in zip(x,y)) and any(t==0 and a==1 for t,a in zip(x,y))),'invalid separation class');b0=b1='';status=case+'_separation';ll=0. if case=='complete' else -2*math.log(2)
   try:fit(X,y)
   except ValueError:pass
   else:raise ValueError('separated fixture accepted finite MLE')
   for slope in [0.,1.,2.,4.,8.,16.,32.,64.]:path.append({'case':case,'slope':slope,'loglik':objective([0.,slope],X,y)[0],'supremum':ll})
   for key,v in [('strict',strict),('tied',tied),('supremum',ll)]:values['fixture/'+case+'/'+key]=v
  audit.append({'case':case,'status':status,'intercept':b0,'slope':b1,'strict':strict,'tied':tied,'loglik_or_supremum':ll})
 hyp=[]
 for a in rows(root/'model-specs/unit04-hypothetical.csv'):
  p=float(a['risk_control']);OR=float(a['conditional_or']);mass=float(a['mass']);need(0<p<1 and OR>0 and mass>0,'invalid hypothetical law');p1=sigmoid(math.log(p/(1-p))+math.log(OR));hyp.append({'stratum':int(a['stratum']),'mass':mass,'risk0':p,'risk1':p1,'conditional_or':OR,'rd':p1-p,'rr':p1/p})
 need(abs(sum(r['mass'] for r in hyp)-1)<1e-12,'invalid hypothetical masses');q0=math.fsum(r['mass']*r['risk0'] for r in hyp);q1=math.fsum(r['mass']*r['risk1'] for r in hyp);values.update({'hypothetical/risk0':q0,'hypothetical/risk1':q1,'hypothetical/rd':q1-q0,'hypothetical/rr':q1/q0,'hypothetical/marginal_or':q1/(1-q1)/(q0/(1-q0)),'hypothetical/rd_interaction':hyp[1]['rd']-hyp[0]['rd']});return values,audit,path,hyp

def main(root,out):
 c,people=load(root);known=[i for i,r in enumerate(people) if r['included']];z=[int(r['offer']) for r in people];xs=[float(r['prior_grade'])-3 for r in people];pt=[int(r['part_time']) for r in people];fg=[int(r['first_gen']) for r in people];y=[int(people[i]['withdrawal_label']) for i in known];n=len(y);v={'roster/N':len(people),'roster/known':n,'roster/unknown':len(people)-n};arms=[];co=[];cov=[];std=[];curves=[];cal=[];cert=[];fits={}
 for arm in [0,1]:
  N=sum(t==arm for t in z);nn=sum(z[i]==arm for i in known);w=sum(r['offer']==str(arm) and r['withdrawal_label']=='1' for r in people);u=N-nn;r={'offer':arm,'N':N,'known':nn,'w':w,'unknown':u,'known_risk':w/nn,'bound_lower':w/N,'bound_upper':(w+u)/N};arms.append(r)
  for key,value in r.items():v['arm/'+str(arm)+'/'+key]=value
 v['raw/known_rd']=arms[1]['known_risk']-arms[0]['known_risk'];v['raw/rd_bound_lower']=arms[1]['bound_lower']-arms[0]['bound_upper'];v['raw/rd_bound_upper']=arms[1]['bound_upper']-arms[0]['bound_lower']
 for model,names in MODELS.items():
  X=[design(z[i],xs[i],pt[i],fg[i],model) for i in range(len(people))];XX=[X[i] for i in known];f=fit(XX,y);b=f['beta'];k=len(b);fits[model]=f
  for start in [.5,-.5]:
   second=fit(XX,y,start)['beta'];need(all(math.isclose(a,t,rel_tol=1e-8,abs_tol=1e-9) for a,t in zip(b,second)),'multiple-start disagreement')
  stats={'n':n,'k':k,'loglik':f['ll'],'deviance':-2*f['ll'],'score_residual':f['score'],'information_min':f['information_min'],'mixed_profiles':f['mixed'],'certificate_rank':f['rank'],'min_probability':min(f['p']),'max_probability':max(f['p'])}
  for key,value in stats.items():v['model/'+model+'/'+key]=value
  for j,a in enumerate(sorted(set(tuple(r) for r in XX))):
   ids=[i for i,row in enumerate(XX) if tuple(row)==a];nn=len(ids);w=sum(y[i] for i in ids)
   if 0<w<nn:cert.append({'model':model,'profile':j,'x_values':';'.join(format(t,'.17g') for t in a),'known':nn,'w':w})
  for j,term in enumerate(names):
   r={'model':model,'term':term,'estimate':b[j],'se_model':math.sqrt(f['model'][j][j]),'se_hc1':math.sqrt(f['hc1'][j][j])};co.append(r)
   for key,value in r.items():
    if key not in {'model','term'}:v['coefficient/'+model+'/'+term+'/'+key]=value
  for kind in ['model','hc1']:
   V=f[kind]
   for i in range(k):
    for j in range(k):cov.append({'model':model,'kind':kind,'row':names[i],'column':names[j],'value':V[i][j]})
   for pop,ids in [('all',list(range(len(people)))),('full_time',[i for i,t in enumerate(pt) if t==0]),('part_time',[i for i,t in enumerate(pt) if t==1])]:
    X0=[design(0,xs[i],pt[i],fg[i],model) for i in ids];X1=[design(1,xs[i],pt[i],fg[i],model) for i in ids];ss,joint=standardized(b,V,X0,X1)
    for row in ss:
     std.append({'model':model,'population':pop,'kind':kind,'N':len(ids),**row})
     for key in ['estimate','se_work','lower','upper']:v['standardized/'+model+'/'+pop+'/'+kind+'/'+row['quantity']+'/'+key]=row[key]
    for key,value in joint.items():v['joint/'+model+'/'+pop+'/'+kind+'/'+key]=value
   for group in [0,1]:
    a=[0.]*k;a[1]=1
    if model=='interaction':a[5]=group
    estimate=dot(a,b);se=math.sqrt(dot(a,mv(V,a)));prefix='conditional/'+model+'/'+str(group)+'/'+kind+'/'
    for key,value in [('log_or',estimate),('se',se),('or',math.exp(estimate)),('lower',math.exp(estimate-Z*se)),('upper',math.exp(estimate+Z*se))]:v[prefix+key]=value
  for group in [0,1]:
   for j in range(41):
    prior=2+.05*j;p0=sigmoid(dot(design(0,prior-3,group,0,model),b));p1=sigmoid(dot(design(1,prior-3,group,0,model),b));curves.append({'model':model,'part_time':group,'first_gen':0,'index':j,'prior_grade':prior,'risk0':p0,'risk1':p1,'rd':p1-p0,'rr':p1/p0,'conditional_or':p1/(1-p1)/(p0/(1-p0))})
  for ib,(lo,hi) in enumerate([(0,.1),(.1,.2),(.2,1.0000001)]):
   ids=[i for i,p in enumerate(f['p']) if lo<=p<hi];nn=len(ids);w=sum(y[i] for i in ids);expected=math.fsum(f['p'][i] for i in ids);cal.append({'model':model,'bin':ib,'n':nn,'events':w,'expected':expected,'observed_risk':w/nn if nn else '','predicted_risk':expected/nn if nn else ''})
  for i,r in enumerate(people):
   pp=sigmoid(dot(X[i],b));r[model+'_fitted']=pp;r[model+'_residual']=int(r['withdrawal_label'])-pp if r['included'] else '';r[model+'_p0']=sigmoid(dot(design(0,xs[i],pt[i],fg[i],model),b));r[model+'_p1']=sigmoid(dot(design(1,xs[i],pt[i],fg[i],model),b))
 lr=2*(fits['interaction']['ll']-fits['adjusted']['ll']);need(lr>=-1e-9,'nested likelihood decreased');lr=max(0.,lr);f=fits['interaction'];wald=f['beta'][5]**2/f['hc1'][5][5];v.update({'diagnostic/interaction_lr':lr,'diagnostic/interaction_lr_p':math.erfc(math.sqrt(lr/2)),'diagnostic/interaction_hc1_wald':wald,'diagnostic/interaction_hc1_p':math.erfc(math.sqrt(wald/2))});h,fa,pa,ha=fixtures(root);v.update(h);need(all(math.isfinite(t) for t in v.values()),'nonfinite binary output');out.parent.mkdir(parents=True,exist_ok=True);write(out,[{'key':k,'value':format(float(t),'.17g')} for k,t in sorted(v.items())])
 for suffix,rr in [('people',people),('arms',arms),('coefficients',co),('covariance',cov),('standardized',std),('curves',curves),('calibration',cal),('certificate',cert),('fixtures',fa),('separation',pa),('hypothetical',ha)]:write(out.with_name(out.stem+'_'+suffix+'.csv'),rr)
 print('UNIT04_STDLIB_OK keys='+str(len(v))+' people='+str(len(people)))
if __name__=='__main__':
 try:main(Path(sys.argv[1]),Path(sys.argv[2]))
 except (ValueError,KeyError,OSError,OverflowError,ZeroDivisionError) as e:sys.exit('UNIT04_STDLIB_ERROR '+str(e))
