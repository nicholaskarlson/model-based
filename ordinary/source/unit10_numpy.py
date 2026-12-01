"""NumPy planning route: independent MRG32k3a, samplers and array analyses."""
import csv,math,sys
from pathlib import Path
import numpy as np
M1=4294967087;M2=4294944443
A1=np.array([[0,1,0],[0,0,1],[M1-810728,1403580,0]],dtype=np.int64)
A2=np.array([[0,1,0],[0,0,1],[M2-1370589,0,527612]],dtype=np.int64)
def need(x,msg):
 if not x:raise ValueError(msg)
def mulmat(a,b,m):
 # 16-bit decomposition keeps every product and sum safely in int64.
 products=((((a[:,:,None]//65536)*b[None,:,:])%m)*65536+(a[:,:,None]%65536)*b[None,:,:])%m
 return np.sum(products,axis=1)%m
def jump_matrix(a,m):
 a=a.copy()
 for _ in range(76):a=mulmat(a,a,m)
 return a
J1=jump_matrix(A1,M1);J2=jump_matrix(A2,M2)
def advance(s):
 return [int(x) for x in np.concatenate((mulmat(J1,np.array(s[:3],dtype=np.int64)[:,None],M1).ravel(),mulmat(J2,np.array(s[3:],dtype=np.int64)[:,None],M2).ravel()))]
class RNG:
 def __init__(self,seed,budget=1000000):
  need(len(seed)==6 and all(float(x).is_integer() for x in seed),'six integer seeds required');self.s=list(map(int,seed));need(all(0<=x<m for x,m in zip(self.s,[M1]*3+[M2]*3)) and any(self.s[:3]) and any(self.s[3:]),'invalid MRG seed');self.draws=0;self.budget=budget
 def uniform(self):
  need(self.draws<self.budget,'uniform budget exhausted');a,b,c,d,e,f=self.s;p=(1403580*b-810728*a)%M1;q=(527612*f-1370589*d)%M2;self.s=[b,c,p,e,f,q];self.draws+=1;v=p-q
  if v<=0:v+=M1
  return v/(M1+1)
 def gamma(self,k):
  need(math.isfinite(k) and k>0,'invalid Gamma shape')
  if k<1:return self.gamma(k+1)*self.uniform()**(1/k)
  d=k-1/3;c=1/math.sqrt(9*d)
  for _ in range(10000):
   x=math.sqrt(-2*math.log(self.uniform()))*math.cos(2*math.pi*self.uniform());v=1+c*x
   if v<=0:continue
   v=v*v*v;u=self.uniform()
   if u<1-.0331*x**4 or math.log(u)<.5*x*x+d*(1-v+math.log(v)):return d*v
  raise ValueError('Gamma rejection budget')
def poisson_one(mu,u):
 need(math.isfinite(mu) and mu>=0 and 0<u<1,'invalid Poisson input')
 if mu==0:return 0
 if mu<=64:
  p=math.exp(-mu);cdf=p;k=0
  while u>cdf:
   k+=1;need(k<10000,'Poisson iteration budget');p*=mu/k;cdf+=p
  return k
 k=int(math.floor(mu));p=math.exp(-mu+k*math.log(mu)-math.lgamma(k+1));term=p;cdf=p;j=k
 while j>0:
  term*=j/mu;j-=1;cdf+=term
  need(k-j<10000,'Poisson lower-tail budget')
 if u<=cdf:
  while k>0 and u<=cdf-p:cdf-=p;p*=k/mu;k-=1
 else:
  while u>cdf:k+=1;p*=mu/k;cdf+=p;need(k-int(mu)<10000,'Poisson upper-tail budget')
 return k
def poisson(mu,u):
 mu=np.asarray(mu,dtype=float);u=np.asarray(u,dtype=float);need(mu.shape==u.shape and np.all(np.isfinite(mu)) and np.all(mu>=0) and np.all((u>0)&(u<1)),'invalid Poisson arrays')
 result=np.zeros(mu.size,dtype=np.int64);big=mu>64;small=~big;p=np.exp(-mu[small]);cdf=p.copy();uu=u[small];out=np.zeros(len(uu),dtype=np.int64);step=0
 while np.any(uu>cdf):
  step+=1;need(step<10000,'Poisson array budget');active=uu>cdf;out[active]+=1;p[active]*=mu[small][active]/out[active];cdf[active]+=p[active]
 result[small]=out
 for i in np.flatnonzero(big):result[i]=poisson_one(float(mu[i]),float(u[i]))
 return result
SET_KEYS='schema replicates colleges base_mean person_shape college_shape effect_ratio alpha z_critical t_critical mc_z mcar_probability selection_intercept selection_frailty selection_offer seed0 seed1 seed2 seed3 seed4 seed5 jump_squarings reserved_substreams vector_length uniform_budget sampler_max_steps planning_power'.split()
def read_inputs(root):
 with (root/'model-specs/unit10-settings.csv').open() as f:rows=list(csv.DictReader(f))
 c={r['key']:float(r['value']) for r in rows};need(len(rows)==len(c) and set(c)==set(SET_KEYS) and all(math.isfinite(v) for v in c.values()),'settings inventory/finite values')
 for key in ['schema','replicates','colleges','jump_squarings','reserved_substreams','vector_length','uniform_budget','sampler_max_steps']+[f'seed{i}' for i in range(6)]:need(c[key].is_integer(),'integer setting '+key)
 need(c['schema']==1 and 1<=c['replicates']<=5000 and c['colleges']==16 and c['jump_squarings']==76 and c['reserved_substreams']==5 and c['vector_length']==1000 and c['sampler_max_steps']==10000 and c['uniform_budget']==1000000,'unsupported planning size/settings')
 need(c['base_mean']>0 and c['person_shape']>0 and c['college_shape']>0 and c['effect_ratio']>1 and 0<c['mcar_probability']<1 and 0<c['alpha']<1 and 0<c['planning_power']<1 and c['z_critical']>0 and c['t_critical']>0 and c['mc_z']>0,'invalid planning parameters');RNG([c[f'seed{i}'] for i in range(6)])
 with (root/'model-specs/unit10-cases.csv').open() as f:cases=list(csv.DictReader(f))
 need(cases and len({r['case_id'] for r in cases})==len(cases),'case inventory')
 for r in cases:
  n=float(r['n']);rr=float(r['ratio']);need(n.is_integer() and 32<=n<=16384 and n%32==0 and r['law'] in ['independent','clustered','mcar','selective'] and rr in [1,c['effect_ratio']],'invalid planning case');r['n']=int(n);r['ratio']=rr
 for n in {r['n'] for r in cases}:
  need({(r['law'],r['ratio']) for r in cases if r['n']==n}=={(l,t) for l in ['independent','clustered','mcar','selective'] for t in [1,c['effect_ratio']]},'incomplete law/effect grid')
 return c,cases
def primitives(seed,j,m,c):
 rng=RNG(seed,int(c['uniform_budget']));a=[];g=[];uc=[];uo=[]
 for _ in range(j):
  aa=rng.gamma(c['college_shape'])/c['college_shape']
  for _ in range(m):a.append(aa);g.append(rng.gamma(c['person_shape'])/c['person_shape']);uc.append(rng.uniform());uo.append(rng.uniform())
 return np.array(a),np.array(g),np.array(uc),np.array(uo),rng

def analyze(y,observed,j,m,c):
 n=j*m;z=np.tile(np.arange(m)%2,j);col=np.repeat(np.arange(j),m);ns=[];ss=[]
 for arm in [0,1]:
  mask=observed&(z==arm);ns.append(np.bincount(col[mask],minlength=j));ss.append(np.bincount(col[mask],weights=y[mask],minlength=j))
 d=[float(ss[1][k]/ns[1][k]-ss[0][k]/ns[0][k]) if ns[1][k] and ns[0][k] else '' for k in range(j)];total=[int(x.sum()) for x in ss];obsn=[int(x.sum()) for x in ns];fits={}
 if all(x!='' for x in d):
  estimate=float(np.mean(d));se=float(np.std(d,ddof=1)/math.sqrt(j))
  if se>0:fits['planned']=(estimate,se,estimate/se,estimate-c['t_critical']*se,estimate+c['t_critical']*se)
 if min(total)>0 and min(obsn)>0:
  estimate=math.log((total[1]/obsn[1])/(total[0]/obsn[0]));se=math.sqrt(1/total[1]+1/total[0]);fits['poisson']=(estimate,se,estimate/se,estimate-c['z_critical']*se,estimate+c['z_critical']*se)
 return obsn,total,d,fits

def wilson(k,n,z):
 p=k/n;den=1+z*z/n;center=(p+z*z/(2*n))/den;half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den;return center-half,center+half

def summarize(rows,c,cases):
 v={'simulation/replicates':c['replicates'],'simulation/cases':len(cases),'simulation/colleges':c['colleges'],'analytic/independent_var0':c['base_mean']+c['base_mean']**2/c['person_shape'],'analytic/clustered_var0':c['base_mean']+c['base_mean']**2*((1+1/c['person_shape'])*(1+1/c['college_shape'])-1)}
 v['analytic/clustered_icc0']=c['base_mean']**2/c['college_shape']/v['analytic/clustered_var0']
 for case in cases:
  rr=[r for r in rows if r['case_id']==case['case_id']];n=len(rr);need(n==c['replicates'],'replicate inventory')
  for method in ['planned','poisson']:
   pre=case['case_id']+'/'+method+'/';valid=[r for r in rr if r[method+'_valid']];need(valid,'no valid analyses');fail=n-len(valid);k=sum(r[method+'_reject'] for r in rr);cover=sum(r[method+'_cover'] for r in rr);p=k/n;pc=cover/n;lo,hi=wilson(k,n,c['mc_z']);cl,ch=wilson(cover,n,c['mc_z']);truth=c['base_mean']*(case['ratio']-1) if method=='planned' else math.log(case['ratio']);est=np.array([r[method+'_estimate'] for r in valid]);se=np.array([r[method+'_se'] for r in valid])
   out={'attempted':n,'valid':len(valid),'failures':fail,'rejections':k,'covered':cover,'rate':p,'mcse':math.sqrt(p*(1-p)/n),'ci_lower':lo,'ci_upper':hi,'failure_upper':(k+fail)/n,'conditional_rate':k/len(valid),'coverage':pc,'coverage_mcse':math.sqrt(pc*(1-pc)/n),'coverage_lower':cl,'coverage_upper':ch,'coverage_failure_upper':(cover+fail)/n,'conditional_coverage':cover/len(valid),'mean_estimate':float(est.mean()),'bias':float((est-truth).mean()),'rmse':float(np.sqrt(np.mean((est-truth)**2))),'mean_se':float(se.mean())};v.update({pre+k:x for k,x in out.items()})
  diff=np.array([r['poisson_reject']-r['planned_reject'] for r in rr]);v[case['case_id']+'/paired/rejection_difference']=float(diff.mean());v[case['case_id']+'/paired/se_difference']=float(diff.std(ddof=1)/math.sqrt(n)) if n>1 else 0.
 for law in ['independent','clustered','mcar']:
  selected=0
  for n in sorted({r['n'] for r in cases}):
   alt=next(r for r in cases if r['n']==n and r['law']==law and r['ratio']!=1);null=next(r for r in cases if r['n']==n and r['law']==law and r['ratio']==1);ap=alt['case_id']+'/planned/';npref=null['case_id']+'/planned/'
   if v[ap+'ci_lower']>=c['planning_power'] and v[npref+'ci_lower']<=c['alpha']<=v[npref+'ci_upper']:selected=n;break
  v['planning/'+law+'/available']=int(selected>0);v['planning/'+law+'/first_grid_n']=selected
 return v

def write_csv(path,rows):
 with path.open('x',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)

def run(root,output):
 c,cases=read_inputs(root);need(not any(output.with_name(output.stem+s+'.csv').exists() for s in ['', '_vectors','_fixture','_replicates','_draws']),'fresh output files required');output.parent.mkdir(parents=True,exist_ok=True);seed=[int(c[f'seed{i}']) for i in range(6)];blocks=[seed]
 for _ in range(int(c['reserved_substreams'])+int(c['replicates'])):blocks.append(advance(blocks[-1]))
 # Each published vector family has its own reserved substream.
 ru,rg,rp=[RNG(blocks[k]) for k in [0,1,2]];vectors=[]
 for i in range(1000):
  u=ru.uniform();row={'index':i+1,'uniform':u,**{'state'+str(j):s for j,s in enumerate(ru.s)}}
  for k,label in [(.7,'gamma07'),(1.,'gamma1'),(8.,'gamma8')]:row[label]=rg.gamma(k)
  for mu,label in [(0.,'poisson0'),(.2,'poisson02'),(2.5,'poisson25'),(64.,'poisson64'),(80.,'poisson80')]:row[label]=poisson_one(mu,rp.uniform()) if mu else 0
  row.update({'gamma_state'+str(j):s for j,s in enumerate(rg.s)});row.update({'poisson_state'+str(j):s for j,s in enumerate(rp.s)});vectors.append(row)
 write_csv(output.with_name(output.stem+'_vectors.csv'),vectors)
 fixture=[];a,g,u,o,_=primitives(blocks[3],2,4,c);z=np.tile(np.arange(4)%2,2)
 for law,ratio in [('clustered',1.15),('selective',1.)]:
  y=poisson(c['base_mean']*ratio**z*a*g,u);obs=np.ones(8,dtype=bool) if law=='clustered' else o<1/(1+np.exp(-(c['selection_intercept']-c['selection_frailty']*g-c['selection_offer']*z)))
  for i in range(8):fixture.append({'law':law,'index':i+1,'college':i//4+1,'offer':int(z[i]),'college_factor':float(a[i]),'person_factor':float(g[i]),'count_uniform':float(u[i]),'observation_uniform':float(o[i]),'full_count':int(y[i]),'observed':int(obs[i])})
 write_csv(output.with_name(output.stem+'_fixture.csv'),fixture)
 rows=[];draws=[];j=int(c['colleges'])
 for n in sorted({r['n'] for r in cases}):
  m=n//j;z=np.tile(np.arange(m)%2,j);pow1=np.array([pow(65599,n-1-i,2147483647) for i in range(n)],dtype=np.int64);pow2=np.array([pow(65599,n-1-i,2147483629) for i in range(n)],dtype=np.int64)
  for b in range(int(c['replicates'])):
   a,g,u,o,rng=primitives(blocks[5+b],j,m,c);draws.append({'n':n,'replicate':b+1,'uniform_draws':rng.draws,**{'start'+str(k):s for k,s in enumerate(blocks[5+b])},**{'end'+str(k):s for k,s in enumerate(rng.s)}});data={}
   for clustered in [False,True]:
    for ratio in [1.,c['effect_ratio']]:data[(clustered,ratio)]=poisson(c['base_mean']*ratio**z*(a if clustered else 1)*g,u)
   for case in [x for x in cases if x['n']==n]:
    y=data[(case['law']!='independent',case['ratio'])];obs=np.ones(n,dtype=bool)
    if case['law']=='mcar':obs=o<c['mcar_probability']
    elif case['law']=='selective':obs=o<1/(1+np.exp(-(c['selection_intercept']-c['selection_frailty']*g-c['selection_offer']*z)))
    obsn,total,d,fits=analyze(y,obs,j,m,c);tokens=4*y+2*obs.astype(np.int64)+z;h1=int(np.sum((tokens*pow1)%2147483647)%2147483647);h2=int(np.sum((tokens*pow2)%2147483629)%2147483629);row={'case_id':case['case_id'],'replicate':b+1,'n0':obsn[0],'n1':obsn[1],'sum0':total[0],'sum1':total[1],'full_sum0':int(y[z==0].sum()),'full_sum1':int(y[z==1].sum()),'fingerprint1':h1,'fingerprint2':h2,**{'college_difference'+str(k+1):d[k] for k in range(j)}}
    for method in ['planned','poisson']:
     fit=fits.get(method);crit=c['t_critical'] if method=='planned' else c['z_critical'];truth=c['base_mean']*(case['ratio']-1) if method=='planned' else math.log(case['ratio']);row[method+'_valid']=int(fit is not None)
     for key,val in zip(['estimate','se','statistic','lower','upper'],fit or ['']*5):row[method+'_'+key]=val
     row[method+'_reject']=int(fit is not None and abs(fit[2])>crit);row[method+'_cover']=int(fit is not None and fit[3]<=truth<=fit[4])
    rows.append(row)
   if (b+1)%100==0:print('UNIT10_NUMPY_PROGRESS n='+str(n)+' replicates='+str(b+1),flush=True)
 write_csv(output.with_name(output.stem+'_replicates.csv'),rows);write_csv(output.with_name(output.stem+'_draws.csv'),draws);v=summarize(rows,c,cases);write_csv(output,[{'key':k,'value':v[k]} for k in sorted(v)]);print('UNIT10_NUMPY_OK keys='+str(len(v)),flush=True);return v
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
