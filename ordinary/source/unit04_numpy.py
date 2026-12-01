"""Independent array Newton logistic likelihood, joint delta inference and separation certificates."""
import csv,json,math,sys
from pathlib import Path
import numpy as np
Z=1.959963984540054
MODELS={'unadjusted':['intercept','offer'],'adjusted':['intercept','offer','prior_centered','part_time','first_gen'],'interaction':['intercept','offer','prior_centered','part_time','first_gen','offer_part_time']}
def need(ok,msg):
 if not ok:raise ValueError(msg)
def rows(p):
 with p.open() as f:return list(csv.DictReader(f))
def write(p,rr):
 with p.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rr[0]),lineterminator='\n');w.writeheader();w.writerows(rr)
def expit(x):
 x=np.asarray(x,float);a=np.exp(-np.abs(x));return np.where(x>=0,1/(1+a),a/(1+a))
def objective(b,X,y):
 eta=X@b;p=expit(eta);ll=float(y@eta-np.sum(np.logaddexp(0,eta)));score=X.T@(y-p);H=X.T@((p*(1-p))[:,None]*X);return ll,score,H,p
def certificate(X,y):
 X=np.asarray(X,float);y=np.asarray(y,float);unique,ix=np.unique(X,axis=0,return_inverse=True);counts=np.bincount(ix);w=np.bincount(ix,weights=y);mixed=(w>0)&(w<counts);rank=int(np.linalg.matrix_rank(unique[mixed],tol=1e-10)) if np.any(mixed) else 0
 need(rank==X.shape[1],'finite MLE certificate unavailable; separation/rank requires assessment');return int(np.sum(mixed)),rank

def fit(X,y,start=0.):
 X=np.asarray(X,float);y=np.asarray(y,float);need(X.ndim==2 and len(y)==len(X) and len(X)>X.shape[1] and np.all(np.isfinite(X)) and np.all(np.isfinite(y)) and np.all((y==0)|(y==1)),'invalid binary fit input');mixed,rank=certificate(X,y);n,k=X.shape;b=np.full(k,start,dtype=float)
 for iteration in range(120):
  ll,g,H,p=objective(b,X,y)
  if max(abs(g))/n<=1e-11:break
  need(np.min(np.linalg.eigvalsh(H))>1e-10,'singular/nonpositive information');step=np.linalg.solve(H,g);rate=1.
  for _ in range(45):
   trial=b+rate*step
   if max(abs(trial))<=60 and objective(trial,X,y)[0]>=ll-1e-12:break
   rate/=2
  else:raise ValueError('Newton line search exhausted')
  b=trial
 else:raise ValueError('logistic iteration budget exhausted')
 ll,g,H,p=objective(b,X,y);need(max(abs(g))/n<=1e-11 and np.min(np.linalg.eigvalsh(H))>1e-10 and max(abs(b))<60,'invalid logistic solution');V=np.linalg.inv(H);scores=X*(y-p)[:,None];hc=V@(scores.T@scores)@V*n/(n-k);need(np.all(np.diag(hc)>0),'nonpositive sandwich covariance');return {'beta':b,'model':V,'hc1':hc,'ll':ll,'score':float(max(abs(g))/n),'information_min':float(np.min(np.linalg.eigvalsh(H))),'p':p,'mixed':mixed,'rank':rank}
def design(z,x,p,g,model):
 z,x,p,g=np.broadcast_arrays(np.atleast_1d(z).astype(float),np.atleast_1d(x).astype(float),np.atleast_1d(p).astype(float),np.atleast_1d(g).astype(float));cols=[np.ones_like(z),z]
 if model!='unadjusted':cols+=[x,p,g]
 if model=='interaction':cols+=[z*p]
 return np.column_stack(cols)
def load(root):
 c=json.loads((root/'model-specs/unit04-contract.json').read_text());bb=rows(root/'data/anchor_baseline.csv');pp=rows(root/'data/anchor_participants.csv');oo=rows(root/'data/anchor_observed_registry.csv')
 for rr in [bb,pp,oo]:need(len({r['student_id'] for r in rr})==len(rr) and all(r['student_id'] for r in rr),'duplicate/blank ID')
 b,p,o=[{r['student_id']:r for r in rr} for rr in [bb,pp,oo]];need(set(b)=={s for s,r in p.items() if r['responded_baseline']=='1'}=={s for s,r in o.items() if r['responded_baseline']=='1'} and set(p)==set(o),'respondent/ID join mismatch')
 for q in oo:
  known,label,exit=q['outcome_known'],q['withdrawal_label'],q['exit_type'];t=float(q['exit_month']);need(q['cohort']=='anchor' and q['offer'] in {'0','1'} and q['responded_baseline'] in {'0','1'} and known in {'0','1'},'invalid observation flag');need(math.isfinite(t) and 0<t<=12 and (exit!='none' or t==12),'invalid endpoint horizon');need((known=='0' and label=='' and exit=='consent_withdrawn') or (known=='1' and label in {'0','1'} and ((exit=='withdrawal' and label=='1') or (exit in {'none','transfer'} and label=='0'))),'contradictory canonical label')
 people=[]
 for sid in sorted(b):
  a,d,q=b[sid],p[sid],o[sid];need(a['college_id']==d['college_id'] and a['college_id'] and a['offer']==q['offer'] and d['part_time'] in {'0','1'} and d['first_gen'] in {'0','1'},'design/covariate join mismatch');x=float(d['prior_grade']);need(math.isfinite(x) and 0<=x<=4,'invalid prior grade');people.append({'student_id':sid,'college_id':a['college_id'],'offer':a['offer'],'part_time':d['part_time'],'first_gen':d['first_gen'],'prior_grade':d['prior_grade'],'outcome_known':q['outcome_known'],'withdrawal_label':q['withdrawal_label'],'included':int(q['outcome_known']=='1')})
 need(len({r['college_id'] for r in people})==16,'sixteen colleges required');return c,people

def standardized(b,V,X0,X1):
 X0=np.asarray(X0,float);X1=np.asarray(X1,float);need(len(X0)>0 and X0.shape==X1.shape and np.all(np.isfinite(X0)) and np.all(np.isfinite(X1)),'invalid standardization population');p0=expit(X0@b);p1=expit(X1@b);q0=float(np.mean(p0));q1=float(np.mean(p1));g0=np.mean(X0*(p0*(1-p0))[:,None],axis=0);g1=np.mean(X1*(p1*(1-p1))[:,None],axis=0)
 need(0<q0<1 and 0<q1<1,'boundary standardized risk');result=[]
 specs=[('risk0',math.log(q0/(1-q0)),g0/(q0*(1-q0)),'logit'),('risk1',math.log(q1/(1-q1)),g1/(q1*(1-q1)),'logit'),('rd',q1-q0,g1-g0,'identity'),('rr',math.log(q1/q0),g1/q1-g0/q0,'log'),('marginal_or',math.log(q1/(1-q1))-math.log(q0/(1-q0)),g1/(q1*(1-q1))-g0/(q0*(1-q0)),'log')]
 for name,theta,grad,scale in specs:
  variance=float(grad@V@grad);need(variance>0 and math.isfinite(variance),'nonpositive delta variance');se=math.sqrt(variance);inv=(lambda t:float(expit(t))) if scale=='logit' else math.exp if scale=='log' else (lambda t:t);result.append({'quantity':name,'scale':scale,'estimate':inv(theta),'work_estimate':theta,'se_work':se,'lower':inv(theta-Z*se),'upper':inv(theta+Z*se)})
 return result,{'risk0':q0,'risk1':q1,'cov_risks':float(g0@V@g1),'var_risk0':float(g0@V@g0),'var_risk1':float(g1@V@g1)}

def fixtures(root):
 rr=rows(root/'model-specs/unit04-fixtures.csv');values={};audit=[];path=[]
 for case in ['regular','complete','quasi']:
  a=[r for r in rr if r['case']==case];x=np.array([float(r['x']) for r in a]);y=np.array([float(r['y']) for r in a]);X=np.column_stack([np.ones(len(x)),x])
  if case=='regular':
   f=fit(X,y);status='finite_mle';b0,b1=f['beta'];ll=f['ll'];strict=tied=0
   for key,v in [('intercept',b0),('slope',b1),('or',math.exp(b1)),('loglik',ll)]:values['fixture/regular/'+key]=float(v)
  else:
   margins=(2*y-1)*x;need(np.min(margins)>=0 and np.max(margins)>0,'invalid separation direction');strict=int(sum(margins>0));tied=int(sum(margins==0));need((case=='complete' and tied==0) or (case=='quasi' and tied>0 and np.any((x==0)&(y==0)) and np.any((x==0)&(y==1))),'invalid separation class');status=case+'_separation';b0=b1='';ll=0. if case=='complete' else -2*math.log(2)
   try:fit(X,y)
   except ValueError:pass
   else:raise ValueError('separated fixture accepted finite MLE')
   for slope in [0.,1.,2.,4.,8.,16.,32.,64.]:path.append({'case':case,'slope':slope,'loglik':objective(np.array([0.,slope]),X,y)[0],'supremum':ll})
   values['fixture/'+case+'/strict']=strict;values['fixture/'+case+'/tied']=tied;values['fixture/'+case+'/supremum']=ll
  audit.append({'case':case,'status':status,'intercept':b0,'slope':b1,'strict':strict,'tied':tied,'loglik_or_supremum':ll})
 hypot=[];masses=[];p0=[];p1=[]
 for a in rows(root/'model-specs/unit04-hypothetical.csv'):
  p=float(a['risk_control']);OR=float(a['conditional_or']);w=float(a['mass']);need(0<p<1 and OR>0 and w>0,'invalid hypothetical law');pp=OR*p/(1-p+OR*p);hypot.append({'stratum':int(a['stratum']),'mass':w,'risk0':p,'risk1':pp,'conditional_or':OR,'rd':pp-p,'rr':pp/p});masses.append(w);p0.append(p);p1.append(pp)
 need(abs(sum(masses)-1)<1e-12,'invalid hypothetical masses');q0=float(np.dot(masses,p0));q1=float(np.dot(masses,p1));values.update({'hypothetical/risk0':q0,'hypothetical/risk1':q1,'hypothetical/rd':q1-q0,'hypothetical/rr':q1/q0,'hypothetical/marginal_or':q1/(1-q1)/(q0/(1-q0)),'hypothetical/rd_interaction':hypot[1]['rd']-hypot[0]['rd']})
 return values,audit,path,hypot

def main(root,out):
 c,people=load(root);known=np.array([r['included'] for r in people],bool);z=np.array([int(r['offer']) for r in people]);x=np.array([float(r['prior_grade'])-3 for r in people]);pt=np.array([int(r['part_time']) for r in people]);fg=np.array([int(r['first_gen']) for r in people]);y=np.array([int(r['withdrawal_label']) for r in people if r['included']],float);n=len(y);values={'roster/N':len(people),'roster/known':n,'roster/unknown':len(people)-n};arms=[];co=[];cov=[];std=[];curves=[];cal=[];cert=[];fits={}
 for arm in [0,1]:
  mask=z==arm;N=int(sum(mask));nn=int(sum(mask&known));w=sum(r['offer']==str(arm) and r['withdrawal_label']=='1' for r in people);u=N-nn;r={'offer':arm,'N':N,'known':nn,'w':w,'unknown':u,'known_risk':w/nn,'bound_lower':w/N,'bound_upper':(w+u)/N};arms.append(r)
  for k,v in r.items():values['arm/'+str(arm)+'/'+k]=v
 values['raw/known_rd']=arms[1]['known_risk']-arms[0]['known_risk'];values['raw/rd_bound_lower']=arms[1]['bound_lower']-arms[0]['bound_upper'];values['raw/rd_bound_upper']=arms[1]['bound_upper']-arms[0]['bound_lower']
 for model,names in MODELS.items():
  X=design(z,x,pt,fg,model);f=fit(X[known],y);b=f['beta'];k=len(b);fits[model]=f
  for start in [.5,-.5]:need(np.allclose(b,fit(X[known],y,start)['beta'],rtol=1e-8,atol=1e-9),'multiple-start disagreement')
  for key,v in {'n':n,'k':k,'loglik':f['ll'],'deviance':-2*f['ll'],'score_residual':f['score'],'information_min':f['information_min'],'mixed_profiles':f['mixed'],'certificate_rank':f['rank'],'min_probability':min(f['p']),'max_probability':max(f['p'])}.items():values['model/'+model+'/'+key]=float(v)
  unique=np.unique(X[known],axis=0)
  for j,a in enumerate(unique):
   mask=np.all(X[known]==a,axis=1);w=int(sum(y[mask]));nn=int(sum(mask))
   if 0<w<nn:cert.append({'model':model,'profile':j,'x_values':';'.join(format(v,'.17g') for v in a),'known':nn,'w':w})
  for j,term in enumerate(names):
   r={'model':model,'term':term,'estimate':float(b[j]),'se_model':math.sqrt(f['model'][j,j]),'se_hc1':math.sqrt(f['hc1'][j,j])};co.append(r)
   for key,v in r.items():
    if key not in {'model','term'}:values['coefficient/'+model+'/'+term+'/'+key]=v
  for kind in ['model','hc1']:
   V=f[kind]
   for i in range(k):
    for j in range(k):cov.append({'model':model,'kind':kind,'row':names[i],'column':names[j],'value':float(V[i,j])})
   for pop,mask in [('all',np.ones(len(people),bool)),('full_time',pt==0),('part_time',pt==1)]:
    X0=design(np.zeros(sum(mask)),x[mask],pt[mask],fg[mask],model);X1=design(np.ones(sum(mask)),x[mask],pt[mask],fg[mask],model);ss,joint=standardized(b,V,X0,X1)
    for row in ss:
     std.append({'model':model,'population':pop,'kind':kind,'N':int(sum(mask)),**row})
     for key in ['estimate','se_work','lower','upper']:values['standardized/'+model+'/'+pop+'/'+kind+'/'+row['quantity']+'/'+key]=row[key]
    for key,v in joint.items():values['joint/'+model+'/'+pop+'/'+kind+'/'+key]=v
   for group in [0,1]:
    a=np.zeros(k);a[1]=1
    if model=='interaction':a[5]=group
    est=float(a@b);se=math.sqrt(float(a@V@a));prefix='conditional/'+model+'/'+str(group)+'/'+kind+'/'
    for key,v in [('log_or',est),('se',se),('or',math.exp(est)),('lower',math.exp(est-Z*se)),('upper',math.exp(est+Z*se))]:values[prefix+key]=v
  for group in [0,1]:
   for j in range(41):
    prior=2+.05*j;p0=float(expit(design([0],[prior-3],[group],[0],model)@b)[0]);p1=float(expit(design([1],[prior-3],[group],[0],model)@b)[0]);curves.append({'model':model,'part_time':group,'first_gen':0,'index':j,'prior_grade':prior,'risk0':p0,'risk1':p1,'rd':p1-p0,'rr':p1/p0,'conditional_or':p1/(1-p1)/(p0/(1-p0))})
  for ib,(lo,hi) in enumerate([(0,.1),(.1,.2),(.2,1.0000001)]):
   mask=(f['p']>=lo)&(f['p']<hi);nn=int(sum(mask));w=int(sum(y[mask]));expected=float(sum(f['p'][mask]));cal.append({'model':model,'bin':ib,'n':nn,'events':w,'expected':expected,'observed_risk':w/nn if nn else '', 'predicted_risk':expected/nn if nn else ''})
  pfull=expit(X@b)
  for i,r in enumerate(people):r[model+'_fitted']=float(pfull[i]);r[model+'_residual']=float(int(r['withdrawal_label'])-pfull[i]) if r['included'] else '';r[model+'_p0']=float(expit(design([0],[x[i]],[pt[i]],[fg[i]],model)@b)[0]);r[model+'_p1']=float(expit(design([1],[x[i]],[pt[i]],[fg[i]],model)@b)[0])
 lr=2*(fits['interaction']['ll']-fits['adjusted']['ll']);need(lr>=-1e-9,'nested likelihood decreased');lr=max(0.,lr);f=fits['interaction'];wald=f['beta'][5]**2/f['hc1'][5,5];values.update({'diagnostic/interaction_lr':lr,'diagnostic/interaction_lr_p':math.erfc(math.sqrt(lr/2)),'diagnostic/interaction_hc1_wald':float(wald),'diagnostic/interaction_hc1_p':math.erfc(math.sqrt(wald/2))})
 v,fa,pa,ha=fixtures(root);values.update(v);need(all(math.isfinite(v) for v in values.values()),'nonfinite binary output');out.parent.mkdir(parents=True,exist_ok=True);write(out,[{'key':k,'value':format(float(v),'.17g')} for k,v in sorted(values.items())])
 for suffix,rr in [('people',people),('arms',arms),('coefficients',co),('covariance',cov),('standardized',std),('curves',curves),('calibration',cal),('certificate',cert),('fixtures',fa),('separation',pa),('hypothetical',ha)]:write(out.with_name(out.stem+'_'+suffix+'.csv'),rr)
 print('UNIT04_NUMPY_OK keys='+str(len(values))+' people='+str(len(people)))
if __name__=='__main__':
 try:main(Path(sys.argv[1]),Path(sys.argv[2]))
 except (ValueError,KeyError,OSError,OverflowError,np.linalg.LinAlgError) as e:sys.exit('UNIT04_NUMPY_ERROR '+str(e))
