"""Independent array Poisson/NB2 likelihood and joint delta calculations."""
import csv,json,math,sys
from pathlib import Path
import numpy as np
Z=1.959963984540054
MODELS={'unadjusted':['intercept','offer'],'adjusted':['intercept','offer','prior_centered','part_time','first_gen'],'elasticity':['intercept','offer','prior_centered','part_time','first_gen','log_exposure_12']}
NODES,WEIGHTS=np.polynomial.legendre.leggauss(64)
def ttail(x,df):
 a=abs(x);u=(NODES+1)*a/2;c=math.exp(math.lgamma((df+1)/2)-math.lgamma(df/2))/math.sqrt(df*math.pi);return float(max(0,min(1,1-a*np.dot(WEIGHTS,c*np.exp(-(df+1)/2*np.log1p(u*u/df))))))
def tcrit(df):
 lo,hi=0.,8.
 for _ in range(55):
  mid=(lo+hi)/2
  if ttail(mid,df)>.05:lo=mid
  else:hi=mid
 return (lo+hi)/2
def need(ok,msg):
 if not ok:raise ValueError(msg)
def rows(p):
 with p.open() as f:return list(csv.DictReader(f))
def write(p,rr):
 with p.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rr[0]),lineterminator='\n');w.writeheader();w.writerows(rr)
def load(root):
 c=json.loads((root/'model-specs/unit06-contract.json').read_text());rr=[rows(root/'data'/n) for n in ['anchor_baseline.csv','anchor_participants.csv','anchor_registry.csv']]
 for a in rr:need(len({r['student_id'] for r in a})==len(a) and all(r['student_id'] for r in a),'duplicate/blank ID')
 b,p,g=[{r['student_id']:r for r in a} for a in rr];need(set(b)==set(g)=={s for s,r in p.items() if r['responded_baseline']=='1'},'respondent/ID join mismatch');people=[]
 for sid in sorted(b):
  a,d,q=b[sid],p[sid],g[sid];need(a['college_id']==d['college_id'] and a['college_id'] and a['offer'] in {'0','1'} and d['part_time'] in {'0','1'} and d['first_gen'] in {'0','1'},'invalid design/covariate join');x=float(d['prior_grade']);t=float(q['months_enrolled']);y=float(q['visits_12']);need(math.isfinite(x) and 0<=x<=4 and math.isfinite(t) and 0<t<=12 and math.isfinite(y) and y>=0 and y.is_integer() and y<=10000,'invalid count/exposure/covariate');people.append({'student_id':sid,'college_id':a['college_id'],'offer':a['offer'],'part_time':d['part_time'],'first_gen':d['first_gen'],'prior_grade':d['prior_grade'],'months_enrolled':q['months_enrolled'],'visits_12':q['visits_12']})
 need(len({r['college_id'] for r in people})==16 and {r['offer'] for r in people}=={'0','1'},'sixteen colleges and both arms required');return c,people
def design(r,model,z=None,t=None):
 zz=float(r['offer']) if z is None else z;tt=float(r['months_enrolled']) if t is None else t;x=[1.,zz]
 if model!='unadjusted':x += [float(r['prior_grade'])-3,float(r['part_time']),float(r['first_gen'])]
 if model=='elasticity':x += [math.log(tt/12)]
 return x
def validate(X,y,t):
 X=np.asarray(X,float);y=np.asarray(y,float);t=np.asarray(t,float);need(X.ndim==2 and y.shape==t.shape==(len(X),) and len(X)>X.shape[1] and np.all(np.isfinite(X)) and np.all(np.isfinite(y)) and np.all(np.isfinite(t)) and np.all(t>0) and np.all(y>=0) and np.all(y==np.floor(y)),'invalid count fit input');need(np.linalg.matrix_rank(X[y>0],tol=1e-10)==X.shape[1],'finite mean certificate unavailable/rank');return X,y,t
def evaluate(b,X,y,t,q=None):
 X=np.asarray(X,float);y=np.asarray(y,float);t=np.asarray(t,float);b=np.asarray(b,float);mu=t*np.exp(X@b);need(np.all(np.isfinite(mu)) and np.all(mu>0),'invalid fitted means')
 if q is None:
  scores=X*(y-mu)[:,None];H=X.T@(mu[:,None]*X);ll=float(np.sum(y*np.log(mu)-mu-np.array([math.lgamma(v+1) for v in y])));return ll,np.sum(scores,axis=0),H,mu,scores
 theta=math.exp(q);den=theta+mu;js=np.arange(int(max(y)))[None,:];mask=js<y[:,None];d1=np.sum(mask/(theta+js),axis=1);d2=-np.sum(mask/(theta+js)**2,axis=1);d=d1-np.log1p(mu/theta)+1-(theta+y)/den;dd=d2+1/theta-1/den+(y-mu)/den**2;a=theta*(y-mu)/den;w=theta*mu*(theta+y)/den**2;cross=theta*mu*(y-mu)/den**2;k=X.shape[1];H=np.zeros((k+1,k+1));H[:k,:k]=X.T@(w[:,None]*X);H[:k,k]=H[k,:k]=-X.T@cross;H[k,k]=-np.sum(theta*d+theta**2*dd);scores=np.column_stack([X*a[:,None],theta*d]);ll=float(np.sum(np.sum(mask*np.log1p(js/theta),axis=1)-np.array([math.lgamma(v+1) for v in y])+y*np.log(mu)-(theta+y)*np.log1p(mu/theta)));return ll,np.sum(scores,axis=0),H,mu,scores

def nuisance(X,y,t,q=None,start=None):
 X,y,t=validate(X,y,t);k=X.shape[1];b=np.zeros(k) if start is None else np.array(start,float)
 if start is None:b[0]=math.log(sum(y)/sum(t))
 for _ in range(120):
  ll,g,H,mu,S=evaluate(b,X,y,t,q);g=g[:k];H=H[:k,:k]
  if max(abs(g))/len(y)<1e-12:break
  need(min(np.linalg.eigvalsh(H))>1e-10,'nonpositive information');step=np.linalg.solve(H,g);rate=1.
  for _ in range(45):
   v=b+rate*step
   if max(abs(v))<40 and evaluate(v,X,y,t,q)[0]>=ll-1e-11:break
   rate/=2
  else:raise ValueError('mean line search exhausted')
  b=v
 else:raise ValueError('mean iteration budget exhausted')
 return b

def finish(b,X,y,t,q=None):
 X,y,t=validate(X,y,t);ll,g,H,mu,S=evaluate(b,X,y,t,q);need(max(abs(g))/len(y)<=1e-10 and min(np.linalg.eigvalsh(H))>1e-10,'invalid final score/information');V=np.linalg.inv(H);n=len(y);k=len(g);hc=V@(S.T@S)@V*n/(n-k);need(np.all(np.diag(hc)>0),'nonpositive row covariance');var=mu if q is None else mu+mu**2/math.exp(q);phi=float(np.sum((y-mu)**2/var)/(n-k));need(phi>0,'zero conditional dispersion');return {'b':list(np.r_[b,q] if q is not None else b),'model':V.tolist(),'hc1':hc.tolist(),'quasi':(V*phi).tolist(),'phi':phi,'ll':ll,'score':float(max(abs(g))/n),'info_min':float(min(np.linalg.eigvalsh(H))),'mu':mu.tolist(),'df':n-k,'theta':'' if q is None else math.exp(q)}
def pois(X,y,t):return finish(nuisance(X,y,t),X,y,t)
def profile(X,y,t,q):
 b=nuisance(X,y,t,q);ll,g,H,mu,S=evaluate(b,X,y,t,q);return {'b':list(b),'ll':ll,'q_score':float(g[-1])}
def nb(X,y,t):
 X,y,t=validate(X,y,t);initial=nuisance(X,y,t);solutions=[]
 for q0 in [-1.,0.,1.]:
  par=np.r_[initial,q0]
  for _ in range(120):
   ll,g,H,mu,S=evaluate(par[:-1],X,y,t,par[-1])
   if max(abs(g))/len(y)<1e-12:break
   ridge=0.
   for _ in range(20):
    try:A=H+np.eye(len(par))*ridge;np.linalg.cholesky(A);step=np.linalg.solve(A,g);break
    except np.linalg.LinAlgError:ridge=1e-6 if ridge==0 else ridge*10
   else:raise ValueError('NB no ascent direction')
   if max(abs(step))>2:step*=2/max(abs(step))
   rate=1.
   for _ in range(45):
    v=par+rate*step
    if -8<v[-1]<8 and max(abs(v[:-1]))<40 and evaluate(v[:-1],X,y,t,v[-1])[0]>=ll-1e-11:break
    rate/=2
   else:raise ValueError('NB boundary/line search exhausted')
   par=v
  else:raise ValueError('NB iteration budget exhausted')
  need(-7.999<par[-1]<7.999,'NB finite interior unavailable');solutions.append(par)
 for p in solutions[1:]:need(np.allclose(p,solutions[0],rtol=1e-8,atol=1e-9),'NB multiple-start disagreement')
 p=solutions[0];return finish(p[:-1],X,y,t,p[-1])
def standardized(b,V,X0,X1,critical):
 b=np.asarray(b,float);V=np.asarray(V,float);X0=np.asarray(X0,float);X1=np.asarray(X1,float);k=X0.shape[1];r0=np.exp(X0@b[:k]);r1=np.exp(X1@b[:k]);q0=float(np.mean(r0));q1=float(np.mean(r1));g0=np.r_[np.mean(X0*r0[:,None],axis=0),np.zeros(len(b)-k)];g1=np.r_[np.mean(X1*r1[:,None],axis=0),np.zeros(len(b)-k)];out=[]
 for name,theta,grad,scale in [('rate0',math.log(q0),g0/q0,'log'),('rate1',math.log(q1),g1/q1,'log'),('rd',q1-q0,g1-g0,'identity'),('rr',math.log(q1/q0),g1/q1-g0/q0,'log'),('count_diff12',12*(q1-q0),12*(g1-g0),'identity')]:
  variance=float(grad@V@grad);need(variance>0 and math.isfinite(variance),'nonpositive delta variance');se=math.sqrt(variance);fn=math.exp if scale=='log' else float;out.append({'quantity':name,'scale':scale,'estimate':fn(theta),'work_estimate':theta,'se_work':se,'lower':fn(theta-critical*se),'upper':fn(theta+critical*se)})
 return out,{'rate0':q0,'rate1':q1,'cov_rates':float(g0@V@g1),'var_rate0':float(g0@V@g0),'var_rate1':float(g1@V@g1)}
def probabilities(mu,theta=''):
 a=np.asarray(mu,float);p=np.exp(-a) if theta=='' else np.exp(-theta*np.log1p(a/theta));zero=p.copy();total=p.copy()
 for j in range(1,6):p=p*a/j if theta=='' else p*(theta+j-1)*a/(j*(theta+a));total+=p
 tail=1-total;need(min(tail)>-1e-12 and max(tail)<1+1e-12,'invalid count probabilities');return zero.tolist(),np.maximum(0,np.minimum(1,tail)).tolist()
def fixtures(root):
 rr=rows(root/'model-specs/unit06-fixtures.csv');v={};audit=[];path=[]
 for case in ['regular','elasticity','poisson_boundary']:
  a=[r for r in rr if r['case']==case];y=[int(r['y']) for r in a];t=[float(r['exposure']) for r in a];X=[[1.,float(r['offer'])] for r in a] if case=='regular' else [[1.,math.log(tt)] for tt in t] if case=='elasticity' else [[1.]]*4
  if case=='poisson_boundary':
   bb=nuisance(X,y,t);f={'b':bb,'ll':evaluate(bb,X,y,t)[0]}
  else:f=pois(X,y,t)
  if case=='poisson_boundary':
   try:nb(X,y,t)
   except ValueError:pass
   else:raise ValueError('Poisson-boundary fixture accepted finite NB2')
   for q in [-4.,-2.,0.,2.,4.,6.,8.]:path.append({'q':q,'theta':math.exp(q),'loglik':profile(X,y,t,q)['ll'],'poisson_supremum':-4.})
   audit.append({'case':case,'status':'poisson_boundary','intercept':f['b'][0],'slope':'','finite_theta':'','loglik':f['ll']});v['fixture/boundary/poisson_loglik']=f['ll']
  else:
   audit.append({'case':case,'status':'finite_poisson','intercept':f['b'][0],'slope':f['b'][1],'finite_theta':'','loglik':f['ll']})
   for key,x in [('intercept',f['b'][0]),('slope',f['b'][1]),('loglik',f['ll'])]:v['fixture/'+case+'/'+key]=x
  if case=='regular':v['fixture/regular/irr']=math.exp(f['b'][1]);v['fixture/regular/aggregate_rate0']=sum(y[:2])/sum(t[:2]);v['fixture/regular/mean_individual_rate0']=sum(yy/tt for yy,tt in zip(y[:2],t[:2]))/2
 hyp=[]
 for r in rows(root/'model-specs/unit06-hypothetical.csv'):
  m=float(r['mu']);w=float(r['mass']);need(m>0 and w>0,'invalid hypothetical law');hyp.append({'stratum':int(r['stratum']),'mass':w,'mu':m,'pzero':math.exp(-m)})
 need(abs(sum(r['mass'] for r in hyp)-1)<1e-12,'hypothetical masses');mean=sum(r['mass']*r['mu'] for r in hyp);variance=mean+sum(r['mass']*(r['mu']-mean)**2 for r in hyp)
 v.update({'hypothetical/mean':mean,'hypothetical/variance':variance,'hypothetical/variance_mean_ratio':variance/mean,'hypothetical/zero_share':sum(r['mass']*r['pzero'] for r in hyp),'hypothetical/poisson_at_mean_zero':math.exp(-mean)})
 return v,audit,path,hyp

def main(root,out):
 c,people=load(root);y=[int(r['visits_12']) for r in people];t=[float(r['months_enrolled']) for r in people];n=len(y);mean=sum(y)/n;v={'roster/N':n,'roster/colleges':len({r['college_id'] for r in people}),'raw/visits':sum(y),'raw/months':sum(t),'raw/mean_count':mean,'raw/sample_variance':sum((a-mean)**2 for a in y)/(n-1),'raw/zero_share':sum(a==0 for a in y)/n};v['raw/variance_mean_ratio']=v['raw/sample_variance']/mean;arms=[];coeff=[];cov=[];std=[];joint=[];diag=[];profiles=[];fits={}
 for arm in [0,1]:
  ids=[i for i,r in enumerate(people) if int(r['offer'])==arm];yy=sum(y[i] for i in ids);tt=sum(t[i] for i in ids);row={'offer':arm,'n':len(ids),'visits':yy,'months':tt,'mean_count':yy/len(ids),'aggregate_rate':yy/tt,'mean_individual_rate':sum(y[i]/t[i] for i in ids)/len(ids),'zeros':sum(y[i]==0 for i in ids)};arms.append(row)
  for k,a in row.items():v['arm/'+str(arm)+'/'+k]=a
 v['raw/count_difference']=arms[1]['mean_count']-arms[0]['mean_count'];v['raw/rate_difference']=arms[1]['aggregate_rate']-arms[0]['aggregate_rate'];v['raw/rate_ratio']=arms[1]['aggregate_rate']/arms[0]['aggregate_rate']
 for name,model,family in [('poisson_unadjusted','unadjusted','poisson'),('poisson_adjusted','adjusted','poisson'),('poisson_elasticity','elasticity','poisson'),('nb_adjusted','adjusted','nb2')]:
  X=[design(r,model) for r in people];f=nb(X,y,t) if family=='nb2' else pois(X,y,t);fits[name]=f;b=f['b'];terms=MODELS[model]+(['logtheta'] if family=='nb2' else []);k=len(b)
  for key in ['ll','phi','score','info_min','df']:v['model/'+name+'/'+key]=f[key]
  v['model/'+name+'/parameters']=k
  if family=='nb2':v['model/'+name+'/theta']=f['theta']
  pzero,ptail=probabilities(f['mu'],f['theta']);v['model/'+name+'/expected_zeros']=sum(pzero);v['model/'+name+'/expected_tail']=sum(ptail)
  for i,r in enumerate(people):
   r[name+'_mu']=f['mu'][i];r[name+'_residual']=y[i]-f['mu'][i];r[name+'_pzero']=pzero[i];r[name+'_ptail']=ptail[i]
  for kind in (['model','hc1'] if family=='nb2' else ['model','quasi','hc1']):
   V=f[kind];critical=tcrit(f['df']) if kind=='quasi' else Z
   for j,term in enumerate(terms):
    se=math.sqrt(V[j][j]);coeff.append({'model':name,'kind':kind,'term':term,'estimate':b[j],'se':se,'lower':b[j]-critical*se,'upper':b[j]+critical*se})
   for i in range(k):
    for j in range(k):cov.append({'model':name,'kind':kind,'row':terms[i],'column':terms[j],'value':V[i][j]})
   se=math.sqrt(V[1][1]);prefix='offer/'+name+'/'+kind+'/'
   for key,a in [('log_irr',b[1]),('se',se),('irr',math.exp(b[1])),('lower',math.exp(b[1]-critical*se)),('upper',math.exp(b[1]+critical*se)),('p',ttail(b[1]/se,f['df']) if kind=='quasi' else math.erfc(abs(b[1]/se)/math.sqrt(2)))]:v[prefix+key]=a
   X0=[design(r,model,0,12.) for r in people];X1=[design(r,model,1,12.) for r in people];ss,jj=standardized(b,V,X0,X1,critical)
   for row in ss:
    std.append({'model':name,'kind':kind,'N':n,**row})
    for key in ['estimate','se_work','lower','upper']:v['standardized/'+name+'/'+kind+'/'+row['quantity']+'/'+key]=row[key]
   joint.append({'model':name,'kind':kind,**jj})
  for group in [0,1]:
   for bin,(lo,hi) in enumerate([(0.,6.),(6.,10.),(10.,12.)]):
    ids=[i for i,r in enumerate(people) if int(r['part_time'])==group and lo<t[i]<=hi];nn=len(ids);zz=sum(y[i]==0 for i in ids);tail=sum(y[i]>=6 for i in ids);ez=sum(pzero[i] for i in ids);et=sum(ptail[i] for i in ids);diag.append({'model':name,'part_time':group,'bin':bin,'lower_exposure':lo,'upper_exposure':hi,'n':nn,'zeros':zz,'expected_zeros':ez,'tail':tail,'expected_tail':et,'observed_zero':zz/nn if nn else '', 'fitted_zero':ez/nn if nn else '', 'observed_tail':tail/nn if nn else '', 'fitted_tail':et/nn if nn else '', 'observed_mean':sum(y[i] for i in ids)/nn if nn else '', 'fitted_mean':sum(f['mu'][i] for i in ids)/nn if nn else '', 'residual_mean':sum(y[i]-f['mu'][i] for i in ids)/nn if nn else ''})
 X=[design(r,'adjusted') for r in people];f=fits['nb_adjusted']
 for q in range(-8,9):
  pr=profile(X,y,t,float(q));need(pr['ll']<=f['ll']+1e-7,'profile grid exceeds accepted NB fit');profiles.append({'q':q,'theta':math.exp(q),'loglik':pr['ll'],'q_score':pr['q_score'],**{term:a for term,a in zip(MODELS['adjusted'],pr['b'])}})
 e=fits['poisson_elasticity'];se=math.sqrt(e['hc1'][-1][-1]);v.update({'diagnostic/exposure_extra':e['b'][-1],'diagnostic/exposure_total_elasticity':1+e['b'][-1],'diagnostic/exposure_lower':1+e['b'][-1]-Z*se,'diagnostic/exposure_upper':1+e['b'][-1]+Z*se,'diagnostic/exposure_hc1_p':math.erfc(abs(e['b'][-1]/se)/math.sqrt(2)),'diagnostic/nb_vs_poisson_2ll':2*(f['ll']-fits['poisson_adjusted']['ll'])})
 fv,fa,pa,ha=fixtures(root);v.update(fv);need(all(math.isfinite(a) for a in v.values()),'nonfinite count output');out.parent.mkdir(parents=True,exist_ok=True);write(out,[{'key':k,'value':format(float(a),'.17g')} for k,a in sorted(v.items())])
 for suffix,rr in [('people',people),('arms',arms),('coefficients',coeff),('covariance',cov),('standardized',std),('joint',joint),('diagnostics',diag),('profile',profiles),('fixtures',fa),('boundary',pa),('hypothetical',ha)]:write(out.with_name(out.stem+'_'+suffix+'.csv'),rr)
 print('UNIT06_ROUTE_OK keys='+str(len(v))+' people='+str(n))
if __name__=='__main__':
 try:main(Path(sys.argv[1]),Path(sys.argv[2]))
 except (ValueError,KeyError,OSError,OverflowError,ArithmeticError) as e:sys.exit('UNIT06_ERROR '+str(e))
