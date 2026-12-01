"""Scalar Python planning route; no NumPy and no shared simulation engine."""
import csv,math,sys
from pathlib import Path
MOD=(4294967087,4294944443)
def demand(ok,message):
 if not ok:raise ValueError(message)
def multiply(left,right,mod):return [[sum(left[i][k]*right[k][j] for k in range(3))%mod for j in range(len(right[0]))] for i in range(3)]
def matrices():
 result=[]
 for initial,mod in zip([[[0,1,0],[0,0,1],[-810728,1403580,0]],[[0,1,0],[0,0,1],[-1370589,0,527612]]],MOD):
  a=[[x%mod for x in row] for row in initial]
  for _ in range(76):a=multiply(a,a,mod)
  result.append(a)
 return result
JUMPS=matrices()
def next_block(seed):
 answer=[]
 for h,mod in enumerate(MOD):answer.extend(row[0] for row in multiply(JUMPS[h],[[int(seed[3*h+k])] for k in range(3)],mod))
 return answer
class Stream:
 def __init__(self,seed,budget=1000000):
  demand(len(seed)==6 and all(math.isfinite(float(x)) and float(x).is_integer() for x in seed),'six integer seeds');self.state=[int(x) for x in seed];demand(all(0<=x<MOD[i//3] for i,x in enumerate(self.state)) and any(self.state[:3]) and any(self.state[3:]),'invalid seed');self.used=0;self.limit=budget
 def draw(self):
  if self.used>=self.limit:raise ValueError('uniform budget exhausted')
  s=self.state;x=(1403580*s[1]-810728*s[0])%MOD[0];y=(527612*s[5]-1370589*s[3])%MOD[1];s[:]=[s[1],s[2],x,s[4],s[5],y];self.used+=1;integer=x-y
  return (integer if integer>0 else integer+MOD[0])/(MOD[0]+1)
 def gamma(self,shape):
  demand(math.isfinite(shape) and shape>0,'Gamma shape')
  if shape<1:
   boosted=self.gamma(shape+1);return boosted*math.exp(math.log(self.draw())/shape)
  center=shape-1/3;scale=1/math.sqrt(9*center)
  for attempt in range(10000):
   first=self.draw();second=self.draw();normal=math.sqrt(-2*math.log(first))*math.cos(2*math.pi*second);base=1+scale*normal
   if base<=0:continue
   cubic=base*base*base;uniform=self.draw();squeeze=1-.0331*(normal*normal)**2
   if uniform<squeeze:return center*cubic
   if math.log(uniform)<normal*normal/2+center*(1-cubic+math.log(cubic)):return center*cubic
  raise ValueError('Gamma rejection budget')
def inverse_poisson(mean,uniform):
 demand(math.isfinite(mean) and mean>=0 and 0<uniform<1,'Poisson arguments')
 if mean==0:return 0
 if mean<=64:
  mass=math.exp(-mean);cumulative=mass
  for value in range(10000):
   if uniform<=cumulative:return value
   mass=mass*mean/(value+1);cumulative+=mass
  raise ValueError('Poisson inversion budget')
 mode=math.floor(mean);mass=math.exp(mode*math.log(mean)-mean-math.lgamma(mode+1));cdf=mass;descending=mass
 for distance in range(mode):
  demand(distance<10000,'Poisson CDF budget');descending=descending*(mode-distance)/mean;cdf+=descending
 value=mode
 if uniform>cdf:
  for _ in range(10000):
   value+=1;mass=mass*mean/value;cdf+=mass
   if uniform<=cdf:return value
 else:
  for _ in range(10000):
   if value==0 or uniform>cdf-mass:return value
   cdf-=mass;mass=mass*value/mean;value-=1
 raise ValueError('Poisson locating budget')
KEYS=set('schema replicates colleges base_mean person_shape college_shape effect_ratio alpha z_critical t_critical mc_z mcar_probability selection_intercept selection_frailty selection_offer seed0 seed1 seed2 seed3 seed4 seed5 jump_squarings reserved_substreams vector_length uniform_budget sampler_max_steps planning_power'.split())
def inputs(root):
 with (root/'model-specs/unit10-settings.csv').open() as f:items=list(csv.DictReader(f))
 pars={x['key']:float(x['value']) for x in items};demand(len(items)==len(pars) and set(pars)==KEYS and all(math.isfinite(x) for x in pars.values()),'settings inventory or finite value')
 for k in ['schema','replicates','colleges','jump_squarings','reserved_substreams','vector_length','uniform_budget','sampler_max_steps']+[f'seed{i}' for i in range(6)]:demand(pars[k].is_integer(),'integer setting')
 demand(pars['schema']==1 and 1<=pars['replicates']<=5000 and pars['colleges']==16 and pars['jump_squarings']==76 and pars['reserved_substreams']==5 and pars['vector_length']==1000 and pars['uniform_budget']==1000000 and pars['sampler_max_steps']==10000,'unsupported simulation settings')
 demand(all(pars[k]>0 for k in ['base_mean','person_shape','college_shape','z_critical','t_critical','mc_z']) and pars['effect_ratio']>1 and all(0<pars[k]<1 for k in ['mcar_probability','alpha','planning_power']),'parameter domain');Stream([pars[f'seed{i}'] for i in range(6)])
 with (root/'model-specs/unit10-cases.csv').open() as f:grid=list(csv.DictReader(f))
 demand(grid and len({x['case_id'] for x in grid})==len(grid),'unique cases')
 for row in grid:
  n=float(row['n']);ratio=float(row['ratio']);demand(n.is_integer() and 32<=n<=16384 and n%32==0 and row['law'] in ['independent','clustered','mcar','selective'] and ratio in [1,pars['effect_ratio']],'case domain');row['n']=int(n);row['ratio']=ratio
 for n in {r['n'] for r in grid}:demand({(r['law'],r['ratio']) for r in grid if r['n']==n}=={(l,t) for l in ['independent','clustered','mcar','selective'] for t in [1,pars['effect_ratio']]},'incomplete grid')
 return pars,grid

def make_primitives(seed,colleges,size,p):
 stream=Stream(seed,int(p['uniform_budget']));data=[]
 for college in range(colleges):
  factor=stream.gamma(p['college_shape'])/p['college_shape']
  for person in range(size):data.append((factor,stream.gamma(p['person_shape'])/p['person_shape'],stream.draw(),stream.draw()))
 return data,stream

def fit_counts(counts,observed,j,m,p):
 numbers=[[0,0] for _ in range(j)];sums=[[0,0] for _ in range(j)]
 for index,(value,keep) in enumerate(zip(counts,observed)):
  if keep:
   college=index//m;arm=index%2;numbers[college][arm]+=1;sums[college][arm]+=value
 differences=[s[1]/k[1]-s[0]/k[0] if min(k)>0 else '' for s,k in zip(sums,numbers)];fits={}
 if all(x!='' for x in differences):
  average=sum(differences)/j;variance=sum((x-average)**2 for x in differences)/(j-1);se=math.sqrt(variance/j)
  if se>0:fits['planned']=[average,se,average/se,average-p['t_critical']*se,average+p['t_critical']*se]
 n=[sum(x[k] for x in numbers) for k in range(2)];s=[sum(x[k] for x in sums) for k in range(2)]
 if min(n)>0 and min(s)>0:
  logratio=math.log(s[1]/n[1])-math.log(s[0]/n[0]);se=math.sqrt(1/s[0]+1/s[1]);fits['poisson']=[logratio,se,logratio/se,logratio-p['z_critical']*se,logratio+p['z_critical']*se]
 return n,s,differences,fits

def interval(k,n,z):
 p=k/n;zsq=z*z;denominator=n+zsq;center=(k+zsq/2)/denominator;radius=z*math.sqrt(n*p*(1-p)+zsq/4)/denominator;return center-radius,center+radius

def summaries(allrows,p,grid):
 mu=p['base_mean'];v={'simulation/replicates':p['replicates'],'simulation/cases':len(grid),'simulation/colleges':p['colleges'],'analytic/independent_var0':mu+mu*mu/p['person_shape'],'analytic/clustered_var0':mu+mu*mu*(1/p['person_shape']+1/p['college_shape']+1/(p['person_shape']*p['college_shape']))};v['analytic/clustered_icc0']=mu*mu/p['college_shape']/v['analytic/clustered_var0']
 for case in grid:
  rows=[r for r in allrows if r['case_id']==case['case_id']];b=len(rows);demand(b==p['replicates'],'replicate inventory')
  for method in ['planned','poisson']:
   good=[r for r in rows if r[method+'_valid']];ng=len(good);demand(ng>0,'no valid analyses');bad=b-ng;reject=sum(r[method+'_reject'] for r in rows);cover=sum(r[method+'_cover'] for r in rows);rate=reject/b;coverage=cover/b;low,high=interval(reject,b,p['mc_z']);cl,ch=interval(cover,b,p['mc_z']);truth=mu*(case['ratio']-1) if method=='planned' else math.log(case['ratio']);estimates=[r[method+'_estimate'] for r in good]
   out={'attempted':b,'valid':ng,'failures':bad,'rejections':reject,'covered':cover,'rate':rate,'mcse':math.sqrt(rate*(1-rate)/b),'ci_lower':low,'ci_upper':high,'failure_upper':(reject+bad)/b,'conditional_rate':reject/ng,'coverage':coverage,'coverage_mcse':math.sqrt(coverage*(1-coverage)/b),'coverage_lower':cl,'coverage_upper':ch,'coverage_failure_upper':(cover+bad)/b,'conditional_coverage':cover/ng,'mean_estimate':sum(estimates)/ng,'bias':sum(x-truth for x in estimates)/ng,'rmse':math.sqrt(sum((x-truth)**2 for x in estimates)/ng),'mean_se':sum(r[method+'_se'] for r in good)/ng};v.update({case['case_id']+'/'+method+'/'+k:x for k,x in out.items()})
  differences=[r['poisson_reject']-r['planned_reject'] for r in rows];mean=sum(differences)/b;v[case['case_id']+'/paired/rejection_difference']=mean;v[case['case_id']+'/paired/se_difference']=math.sqrt(sum((x-mean)**2 for x in differences)/(b*(b-1))) if b>1 else 0
 for law in ['independent','clustered','mcar']:
  chosen=0
  for n in sorted({x['n'] for x in grid}):
   null=next(x['case_id'] for x in grid if x['n']==n and x['law']==law and x['ratio']==1)+'/planned/';alt=next(x['case_id'] for x in grid if x['n']==n and x['law']==law and x['ratio']!=1)+'/planned/'
   if v[alt+'ci_lower']>=p['planning_power'] and v[null+'ci_lower']<=p['alpha']<=v[null+'ci_upper']:chosen=n;break
  v['planning/'+law+'/available']=int(chosen>0);v['planning/'+law+'/first_grid_n']=chosen
 return v

def store(path,records):
 with path.open('x',newline='') as f:w=csv.DictWriter(f,fieldnames=list(records[0]),lineterminator='\n');w.writeheader();w.writerows(records)

def run(root,destination):
 p,grid=inputs(root);demand(not any(destination.with_name(destination.stem+x+'.csv').exists() for x in ['', '_vectors','_fixture','_replicates','_draws']),'fresh output files required');destination.parent.mkdir(parents=True,exist_ok=True);seeds=[[int(p[f'seed{i}']) for i in range(6)]]
 for _ in range(5+int(p['replicates'])):seeds.append(next_block(seeds[-1]))
 uniform,gamma,poisson=[Stream(seeds[i]) for i in range(3)];vectors=[]
 for index in range(1000):
  value=uniform.draw();row={'index':index+1,'uniform':value};row.update({'state'+str(i):x for i,x in enumerate(uniform.state)})
  for shape,name in [(.7,'gamma07'),(1.,'gamma1'),(8.,'gamma8')]:row[name]=gamma.gamma(shape)
  for mean,name in [(0.,'poisson0'),(.2,'poisson02'),(2.5,'poisson25'),(64.,'poisson64'),(80.,'poisson80')]:row[name]=inverse_poisson(mean,poisson.draw()) if mean else 0
  row.update({'gamma_state'+str(i):x for i,x in enumerate(gamma.state)});row.update({'poisson_state'+str(i):x for i,x in enumerate(poisson.state)});vectors.append(row)
 store(destination.with_name(destination.stem+'_vectors.csv'),vectors)
 tiny,_=make_primitives(seeds[3],2,4,p);fixture=[]
 for law,ratio in [('clustered',1.15),('selective',1.)]:
  for i,(a,g,u,o) in enumerate(tiny):
   z=i%2;y=inverse_poisson(p['base_mean']*ratio**z*a*g,u);observed=1 if law=='clustered' else int(o<1/(1+math.exp(-(p['selection_intercept']-p['selection_frailty']*g-p['selection_offer']*z))));fixture.append({'law':law,'index':i+1,'college':i//4+1,'offer':z,'college_factor':a,'person_factor':g,'count_uniform':u,'observation_uniform':o,'full_count':y,'observed':observed})
 store(destination.with_name(destination.stem+'_fixture.csv'),fixture);allrows=[];draws=[];j=int(p['colleges'])
 for n in sorted({x['n'] for x in grid}):
  m=n//j;weights=[[pow(65599,n-1-i,mod) for i in range(n)] for mod in [2147483647,2147483629]]
  for b in range(int(p['replicates'])):
   raw,stream=make_primitives(seeds[5+b],j,m,p);draws.append({'n':n,'replicate':b+1,'uniform_draws':stream.used,**{'start'+str(k):x for k,x in enumerate(seeds[5+b])},**{'end'+str(k):x for k,x in enumerate(stream.state)}});counts={}
   for clustered in [False,True]:
    for ratio in [1.,p['effect_ratio']]:counts[(clustered,ratio)]=[inverse_poisson(p['base_mean']*ratio**(i%2)*(a if clustered else 1)*g,u) for i,(a,g,u,o) in enumerate(raw)]
   for case in [x for x in grid if x['n']==n]:
    y=counts[(case['law']!='independent',case['ratio'])]
    if case['law']=='mcar':obs=[o<p['mcar_probability'] for a,g,u,o in raw]
    elif case['law']=='selective':obs=[o<1/(1+math.exp(-(p['selection_intercept']-p['selection_frailty']*g-p['selection_offer']*(i%2)))) for i,(a,g,u,o) in enumerate(raw)]
    else:obs=[True]*n
    obsn,sums,d,fits=fit_counts(y,obs,j,m,p);tokens=[4*value+2*int(keep)+i%2 for i,(value,keep) in enumerate(zip(y,obs))];hashes=[sum((token*w)%mod for token,w in zip(tokens,ws))%mod for ws,mod in zip(weights,[2147483647,2147483629])];row={'case_id':case['case_id'],'replicate':b+1,'n0':obsn[0],'n1':obsn[1],'sum0':sums[0],'sum1':sums[1],'full_sum0':sum(y[::2]),'full_sum1':sum(y[1::2]),'fingerprint1':hashes[0],'fingerprint2':hashes[1],**{'college_difference'+str(k+1):d[k] for k in range(j)}}
    for method in ['planned','poisson']:
     result=fits.get(method);truth=p['base_mean']*(case['ratio']-1) if method=='planned' else math.log(case['ratio']);threshold=p['t_critical'] if method=='planned' else p['z_critical'];row[method+'_valid']=int(result is not None)
     for key,x in zip(['estimate','se','statistic','lower','upper'],result or ['']*5):row[method+'_'+key]=x
     row[method+'_reject']=int(result is not None and abs(result[2])>threshold);row[method+'_cover']=int(result is not None and result[3]<=truth<=result[4])
    allrows.append(row)
   if (b+1)%100==0:print('UNIT10_STDLIB_PROGRESS n='+str(n)+' replicates='+str(b+1),flush=True)
 store(destination.with_name(destination.stem+'_replicates.csv'),allrows);store(destination.with_name(destination.stem+'_draws.csv'),draws);v=summaries(allrows,p,grid);store(destination,[{'key':k,'value':v[k]} for k in sorted(v)]);print('UNIT10_STDLIB_OK keys='+str(len(v)),flush=True);return v
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
