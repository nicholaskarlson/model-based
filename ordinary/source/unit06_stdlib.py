"""Independent scalar nuisance/profile scores and pivoted matrix inversions."""
import csv,json,math,sys
from pathlib import Path
Z=1.959963984540054
MODELS={'unadjusted':['intercept','offer'],'adjusted':['intercept','offer','prior_centered','part_time','first_gen'],'elasticity':['intercept','offer','prior_centered','part_time','first_gen','log_exposure_12']}
def need(ok,msg):
 if not ok:raise ValueError(msg)
def rows(p):
 with p.open() as f:return list(csv.DictReader(f))
def write(p,rr):
 with p.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rr[0]),lineterminator='\n');w.writeheader();w.writerows(rr)
def dot(a,b):return math.fsum(x*y for x,y in zip(a,b))
def mm(A,B):return [[dot(r,c) for c in zip(*B)] for r in A]
def inv(A):
 n=len(A);scale=max(abs(x) for r in A for x in r);need(scale>0,'singular information');a=[list(r)+[float(i==j) for j in range(n)] for i,r in enumerate(A)]
 for j in range(n):
  k=max(range(j,n),key=lambda i:abs(a[i][j]));need(abs(a[k][j])>1e-12*scale,'singular information');a[j],a[k]=a[k],a[j];d=a[j][j];a[j]=[x/d for x in a[j]]
  for i in range(n):
   if i!=j:
    d=a[i][j];a[i]=[x-d*y for x,y in zip(a[i],a[j])]
 return [r[n:] for r in a]
def eigen_min(A):
 a=[list(r) for r in A];n=len(a)
 for _ in range(100*n*n):
  if n==1:return a[0][0]
  i,j=max(((i,j) for i in range(n) for j in range(i+1,n)),key=lambda p:abs(a[p[0]][p[1]]))
  if abs(a[i][j])<1e-12:break
  theta=.5*math.atan2(2*a[i][j],a[j][j]-a[i][i]);c=math.cos(theta);s=math.sin(theta);ai,aj,aij=a[i][i],a[j][j],a[i][j];a[i][i]=c*c*ai-2*s*c*aij+s*s*aj;a[j][j]=s*s*ai+2*s*c*aij+c*c*aj;a[i][j]=a[j][i]=0.
  for k in range(n):
   if k not in {i,j}:x,y=a[k][i],a[k][j];a[k][i]=a[i][k]=c*x-s*y;a[k][j]=a[j][k]=s*x+c*y
 return min(a[i][i] for i in range(n))
def beta_cf(a,b,x):
 qab=a+b;qap=a+1;qam=a-1;c=1.;d=1-qab*x/qap;d=1/(d if abs(d)>1e-300 else 1e-300);h=d
 for m in range(1,301):
  m2=2*m;aa=m*(b-m)*x/((qam+m2)*(a+m2));d=1+aa*d;d=d if abs(d)>1e-300 else 1e-300;c=1+aa/c;c=c if abs(c)>1e-300 else 1e-300;d=1/d;h*=d*c;aa=-(a+m)*(qab+m)*x/((a+m2)*(qap+m2));d=1+aa*d;d=d if abs(d)>1e-300 else 1e-300;c=1+aa/c;c=c if abs(c)>1e-300 else 1e-300;d=1/d;delta=d*c;h*=delta
  if abs(delta-1)<3e-14:return h
 raise ValueError('beta fraction exhausted')
def ibeta(a,b,x):
 if x<=0:return 0.
 if x>=1:return 1.
 bt=math.exp(math.lgamma(a+b)-math.lgamma(a)-math.lgamma(b)+a*math.log(x)+b*math.log1p(-x));return bt*beta_cf(a,b,x)/a if x<(a+1)/(a+b+2) else 1-bt*beta_cf(b,a,1-x)/b
def ttail(x,df):return ibeta(df/2,.5,df/(df+x*x))
def tcrit(df):
 lo,hi=0.,8.
 for _ in range(55):
  mid=(lo+hi)/2
  if ttail(mid,df)>.05:lo=mid
  else:hi=mid
 return (lo+hi)/2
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
 X=[list(map(float,r)) for r in X];y=list(map(float,y));t=list(map(float,t));k=len(X[0]);need(len(y)==len(t)==len(X)>k and all(len(r)==k and all(math.isfinite(x) for x in r) for r in X) and all(math.isfinite(a) and a>=0 and a.is_integer() for a in y) and all(math.isfinite(a) and a>0 for a in t),'invalid count fit input');A=[[math.fsum(r[i]*r[j] for r,a in zip(X,y) if a>0) for j in range(k)] for i in range(k)]
 try:inv(A)
 except ValueError:raise ValueError('finite mean certificate unavailable/rank')
 return X,y,t
def evaluate(b,X,y,t,q=None):
 k=len(b);d=k+int(q is not None);H=[[0.]*d for _ in range(d)];scores=[];mus=[];ll=[];theta=math.exp(q) if q is not None else None
 for r,a,e in zip(X,y,t):
  mu=e*math.exp(dot(r,b));need(math.isfinite(mu) and mu>0,'invalid fitted mean');mus.append(mu)
  if q is None:ll.append(a*math.log(mu)-mu-math.lgamma(a+1));s=[x*(a-mu) for x in r];weight=mu
  else:
   den=theta+mu;d1=math.fsum(1/(theta+j) for j in range(int(a)));d2=-math.fsum(1/(theta+j)**2 for j in range(int(a)));u=d1-math.log1p(mu/theta)+1-(theta+a)/den;uu=d2+1/theta-1/den+(a-mu)/den**2;ll.append(math.fsum(math.log1p(j/theta) for j in range(int(a)))-math.lgamma(a+1)+a*math.log(mu)-(theta+a)*math.log1p(mu/theta));s=[x*theta*(a-mu)/den for x in r]+[theta*u];weight=theta*mu*(theta+a)/den**2;cross=theta*mu*(a-mu)/den**2
   H[k][k]-=theta*u+theta**2*uu
   for i in range(k):H[i][k]-=r[i]*cross;H[k][i]=H[i][k]
  scores.append(s)
  for i in range(k):
   for j in range(k):H[i][j]+=r[i]*r[j]*weight
 g=[math.fsum(s[j] for s in scores) for j in range(d)];return math.fsum(ll),g,H,mus,scores

def nuisance(X,y,t,q=None,start=None):
 X,y,t=validate(X,y,t);k=len(X[0]);b=[0.]*k if start is None else list(start)
 if start is None:b[0]=math.log(math.fsum(y)/math.fsum(t))
 for _ in range(120):
  ll,g,H,mu,S=evaluate(b,X,y,t,q);g=g[:k];A=[r[:k] for r in H[:k]]
  if max(map(abs,g))/len(y)<1e-12:return b
  step=[dot(r,g) for r in inv(A)];rate=1.
  for _ in range(45):
   v=[a+rate*d for a,d in zip(b,step)]
   if max(map(abs,v))<40 and evaluate(v,X,y,t,q)[0]>=ll-1e-11:break
   rate/=2
  else:raise ValueError('scalar nuisance line search exhausted')
  b=v
 raise ValueError('scalar nuisance iteration exhausted')
def finish(b,X,y,t,q=None):
 X,y,t=validate(X,y,t);ll,g,H,mu,S=evaluate(b,X,y,t,q);ev=eigen_min(H);need(max(map(abs,g))/len(y)<=1e-10 and ev>1e-10,'invalid final score/information');V=inv(H);n=len(y);k=len(g);meat=[[math.fsum(s[i]*s[j] for s in S) for j in range(k)] for i in range(k)];hc=[[a*n/(n-k) for a in r] for r in mm(mm(V,meat),V)];need(all(hc[i][i]>0 for i in range(k)),'nonpositive row covariance');variance=[m if q is None else m+m*m/math.exp(q) for m in mu];phi=math.fsum((a-m)**2/w for a,m,w in zip(y,mu,variance))/(n-k);need(phi>0,'zero conditional dispersion');return {'b':list(b)+([] if q is None else [q]),'model':V,'hc1':hc,'quasi':[[a*phi for a in r] for r in V],'phi':phi,'ll':ll,'score':max(map(abs,g))/n,'info_min':ev,'mu':mu,'df':n-k,'theta':'' if q is None else math.exp(q)}
def pois(X,y,t):return finish(nuisance(X,y,t),X,y,t)
def profile(X,y,t,q):
 b=nuisance(X,y,t,q);ll,g,H,mu,S=evaluate(b,X,y,t,q);return {'b':b,'ll':ll,'q_score':g[-1]}
def nb(X,y,t):
 X,y,t=validate(X,y,t);lo,hi=-8.,8.;a=profile(X,y,t,lo);c=profile(X,y,t,hi);need(a['q_score']>0 and c['q_score']<0,'NB finite interior unavailable/Poisson boundary')
 for _ in range(46):
  q=(lo+hi)/2;p=profile(X,y,t,q)
  if p['q_score']>0:lo=q
  else:hi=q
 q=(lo+hi)/2;p=profile(X,y,t,q);f=finish(p['b'],X,y,t,q)
 # Independent nuisance solves from all three fixed starts at the accepted profile.
 for start in [-1.,0.,1.]:
  b=nuisance(X,y,t,q,[start]*len(X[0]));need(all(math.isclose(a,c,rel_tol=1e-8,abs_tol=1e-9) for a,c in zip(b,p['b'])),'scalar start disagreement')
 return f
def standardized(b,V,X0,X1,critical):
 need(len(X0)==len(X1)>0,'invalid standardization population');k=len(X0[0]);a=[math.exp(dot(r,b[:k])) for r in X0];c=[math.exp(dot(r,b[:k])) for r in X1];q0=math.fsum(a)/len(a);q1=math.fsum(c)/len(c);g0=[math.fsum(v*r[j] for v,r in zip(a,X0))/len(a) for j in range(k)]+[0.]*(len(b)-k);g1=[math.fsum(v*r[j] for v,r in zip(c,X1))/len(c) for j in range(k)]+[0.]*(len(b)-k);out=[]
 for name,theta,grad,scale in [('rate0',math.log(q0),[x/q0 for x in g0],'log'),('rate1',math.log(q1),[x/q1 for x in g1],'log'),('rd',q1-q0,[x-y for x,y in zip(g1,g0)],'identity'),('rr',math.log(q1/q0),[x/q1-y/q0 for x,y in zip(g1,g0)],'log'),('count_diff12',12*(q1-q0),[12*(x-y) for x,y in zip(g1,g0)],'identity')]:
  variance=dot(grad,[dot(r,grad) for r in V]);need(variance>0 and math.isfinite(variance),'nonpositive delta variance');se=math.sqrt(variance);fn=math.exp if scale=='log' else float;out.append({'quantity':name,'scale':scale,'estimate':fn(theta),'work_estimate':theta,'se_work':se,'lower':fn(theta-critical*se),'upper':fn(theta+critical*se)})
 return out,{'rate0':q0,'rate1':q1,'cov_rates':dot(g0,[dot(r,g1) for r in V]),'var_rate0':dot(g0,[dot(r,g0) for r in V]),'var_rate1':dot(g1,[dot(r,g1) for r in V])}
def probabilities(mu,theta=''):
 zero=[];tail=[]
 for m in mu:
  p=math.exp(-m) if theta=='' else math.exp(-theta*math.log1p(m/theta));zero.append(p);ps=[p]
  for j in range(1,6):p=p*m/j if theta=='' else p*(theta+j-1)*m/(j*(theta+m));ps.append(p)
  a=1-math.fsum(ps);need(-1e-12<a<1+1e-12,'invalid tail probability');tail.append(max(0,min(1,a)))
 return zero,tail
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
