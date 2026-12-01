"""Independent array means, centered moments, interpolation and assignment dot products."""
import numpy as np
import math

def average(x):return float(np.mean(x))
def sample_sd(x):return float(np.std(x,ddof=1))
def quantile(x,p):
 a=np.sort(np.asarray(x,dtype=float));h=(len(a)-1)*p;i=int(np.floor(h));j=min(i+1,len(a)-1);return float(a[i]+(h-i)*(a[j]-a[i]))
def norm(x):return .5*math.erfc(-x/math.sqrt(2))
def invnorm(p):
 if not 0<p<1:raise ValueError('normal probability')
 lo,hi=-9.,9.
 for _ in range(64):
  mid=(lo+hi)/2
  if norm(mid)<p:lo=mid
  else:hi=mid
 return (lo+hi)/2
def estimate(kind,n,s):
 n=np.asarray(n,float);s=np.asarray(s,float);m=len(s)
 if m<2 or len(n)!=m or np.any(n<=0) or not np.all(np.isfinite(s)):raise ValueError('sampling units')
 if kind in {'row','college_equal'}:
  a=s/n;v=float(np.mean(a));se=float(np.std(a,ddof=1)/np.sqrt(m));return v,se
 v=float(np.sum(s)/np.sum(n));se=float(np.sqrt(m/(m-1)*np.sum((s-v*n)**2))/np.sum(n));return v,se
def draw_statistics(kind,n,s,indices):
 a=np.array(indices,int);nn=np.array(n,float)[a];ss=np.array(s,float)[a];m=a.shape[1]
 if kind in {'row','college_equal'}:
  q=ss/nn;v=np.mean(q,axis=1);se=np.std(q,axis=1,ddof=1)/math.sqrt(m)
 else:
  N=np.sum(nn,axis=1);v=np.sum(ss,axis=1)/N;se=np.sqrt(m/(m-1)*np.sum((ss-v[:,None]*nn)**2,axis=1))/N
 return [(float(vv),float(ee)) for vv,ee in zip(v,se)]
def jackknife(kind,n,s):
 n=np.array(n,float);s=np.array(s,float)
 if kind in {'row','college_equal'}:
  q=s/n;return list((np.sum(q)-q)/(len(q)-1))
 return list((np.sum(s)-s)/(np.sum(n)-n))
def assignment_statistics(y,t,a,groups,off):
 y=np.array(y,float);t=np.array(t,float);a=np.array(a,int);d=0.
 for ix,k in zip(groups,off):
  ix=np.array(ix,int)
  if int(a[ix].sum())!=k:raise ValueError('college offer total')
  v=float(a[ix]@y[ix]);d+=len(ix)/len(y)*(v/k-(float(y[ix].sum())-v)/(len(ix)-k))
 s1=float(a@y);e1=float(a@t);S=float(y.sum());T=float(t.sum())
 if not 0<s1<S or not 0<e1<T:raise ValueError('rate statistic undefined')
 return d,math.log((s1/e1)/((S-s1)/(T-e1)))

import csv,gzip,itertools,json,math,sys
from pathlib import Path

def need(x,msg):
 if not x:raise ValueError(msg)
def rows(p):
 with p.open() as f:return list(csv.DictReader(f))
def write(p,rr):
 need(bool(rr),'empty output')
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rr[0]),lineterminator='\n');w.writeheader();w.writerows(rr)
def load(root):
 c=json.loads((root/'model-specs/unit07-contract.json').read_text());cfg={r['key']:float(r['value']) for r in rows(root/'model-specs/unit07-settings.csv')};need(cfg==c['settings'],'settings projection')
 need(cfg['bootstrap_draws']==1999 and cfg['permutations']==19999 and cfg['people']==1219 and cfg['observed_grades']==1116 and cfg['colleges']==16 and cfg['alpha']==.05 and cfg['tie_tolerance']==1e-12,'fixed budget/settings')
 b=rows(root/'data/anchor_baseline.csv');p=rows(root/'data/anchor_participants.csv');g=rows(root/'data/anchor_registry.csv')
 for a in [b,p,g]:need(len({r['student_id'] for r in a})==len(a),'duplicate ID')
 bd={r['student_id']:r for r in b};pd={r['student_id']:r for r in p};gd={r['student_id']:r for r in g};need(set(bd)==set(gd)=={k for k,v in pd.items() if v['responded_baseline']=='1'},'respondent join')
 people=[]
 for sid in sorted(bd):
  a,v,y=bd[sid],pd[sid],gd[sid];need(a['college_id']==v['college_id'] and a['offer'] in {'0','1'},'college/offer')
  obs=int(y['gpa12']!='')
  if obs:need(math.isfinite(float(y['gpa12'])) and 0<=float(y['gpa12'])<=4 and y['exit_type']!='consent_withdrawn','grade/consent')
  count=float(y['visits_12']);t=float(y['months_enrolled']);need(math.isfinite(count) and count.is_integer() and 0<=count<=10000 and math.isfinite(t) and 0<t<=12,'count/exposure')
  people.append({'student_id':sid,'college_id':a['college_id'],'offer':a['offer'],'gpa12':y['gpa12'],'visits_12':y['visits_12'],'months_enrolled':y['months_enrolled'],'included':obs})
 need(len(people)==1219 and sum(r['included'] for r in people)==1116,'roster/observed count')
 ids=sorted({r['college_id'] for r in people});need(len(ids)==16,'sixteen colleges')
 colleges=[]
 for cid in ids:
  rr=[r for r in people if r['college_id']==cid];gg=[float(r['gpa12']) for r in rr if r['included']];n1=sum(r['offer']=='1' for r in rr);need(len(gg)>1 and 1<n1<len(rr)-1,'empty college/arm')
  colleges.append({'college_id':cid,'roster':len(rr),'offered':n1,'observed':len(gg),'grade_sum':sum(gg),'grade_mean':sum(gg)/len(gg)})
 return cfg,people,colleges

def tape(root,name,n,B):
 out=[]
 with gzip.open(root/'primitives'/('unit07-'+name+'-indices.csv.gz'),'rt') as f:
  reader=csv.DictReader(f);need(reader.fieldnames==['draw_id','indices'],'bootstrap tape schema')
  for b,r in enumerate(reader,1):
   need(r['draw_id']==str(b),'bootstrap draw sequence');a=r['indices'].split(';');need(len(a)==n and all(x.isdigit() and str(int(x))==x and 0<=int(x)<n for x in a),'bootstrap index domain');out.append([int(x) for x in a])
 need(len(out)==B,'bootstrap attempted budget');return out

def intervals(name,theta,se,reps,jack):
 B=len(reps);vv=[r['estimate'] for r in reps];need(all(math.isfinite(x) for x in vv),'nonfinite bootstrap statistic');p=.025;q=.975
 lo,hi=quantile(vv,p),quantile(vv,q);res=[]
 def add(method,l,u,status='available',pl='',pu=''):
  res.append({'scheme':name,'method':method,'estimate':theta,'lower':l,'upper':u,'status':status,'prob_lower':pl,'prob_upper':pu})
 if se>0:add('analytic_normal',theta-1.959963984540054*se,theta+1.959963984540054*se)
 else:add('analytic_normal','','','nonpositive_original_se')
 add('percentile',lo,hi,pl=p,pu=q);add('basic',2*theta-hi,2*theta-lo,pl=p,pu=q)
 valid=sum(r['studentizable'] for r in reps)
 if se>0 and valid==B:
  piv=[r['pivot'] for r in reps];add('studentized',theta-quantile(piv,q)*se,theta-quantile(piv,p)*se,pl=p,pu=q)
 else:add('studentized','','','nonpositive_se_retained')
 less=sum(x<theta-1e-12 for x in vv);ties=sum(abs(x-theta)<=1e-12 for x in vv);prop=(less+.5*ties)/B;acc='';z0='';pl='';pu='';status='available'
 center=sum(jack)/len(jack);d=[center-x for x in jack];v=sum(x*x for x in d)
 if v<=0:status='zero_jackknife_variation'
 else:acc=sum(x*x*x for x in d)/(6*v**1.5)
 if not 0<prop<1:status='bias_probability_boundary'
 else:z0=invnorm(prop)
 if status=='available':
  den=[1-acc*(z0+invnorm(a)) for a in [p,q]]
  if min(den)<=0:status='bca_denominator_boundary'
  else:
   pl,pu=[norm(z0+(z0+invnorm(a))/dd) for a,dd in zip([p,q],den)]
   if not 1/B<=pl<pu<=1-1/B:status='bca_unresolved_tail'
 if status=='available':add('bca',quantile(vv,pl),quantile(vv,pu),pl=pl,pu=pu)
 else:add('bca','','',status,pl,pu)
 return res,{'attempted':B,'studentizable':valid,'nonstudentizable':B-valid,'less':less,'ties':ties,'bias_probability':prop,'z0':z0,'acceleration':acc,'bca_status':status,'bca_p_lower':pl,'bca_p_upper':pu},d

def replicas(kind,nn,ss,indices):
 vals=draw_statistics(kind,nn,ss,indices);theta,se=estimate(kind,nn,ss);rr=[]
 for b,((v,s),ix) in enumerate(zip(vals,indices),1):
  ok=int(math.isfinite(s) and s>0);rr.append({'scheme':kind,'draw':b,'estimate':v,'se':s,'studentizable':ok,'pivot':(v-theta)/s if ok else '', 'sample_people':int(sum(nn[i] for i in ix)),'distinct_units':len(set(ix))})
 return rr

def permutation(root,people,colleges,cfg):
 y=[int(float(r['visits_12'])) for r in people];t=[float(r['months_enrolled']) for r in people];z=[int(r['offer']) for r in people];groups=[[i for i,r in enumerate(people) if r['college_id']==c['college_id']] for c in colleges];off=[c['offered'] for c in colleges]
 def stat(a):return assignment_statistics(y,t,a,groups,off)
 observed=stat(z);rr=[];ext=[0,0]
 with gzip.open(root/'primitives/unit01-assignments.csv.gz','rt') as f:
  reader=csv.DictReader(f);need(reader.fieldnames==['draw_id','assignment'],'assignment schema')
  for b,row in enumerate(reader,1):
   a=row['assignment'];need(row['draw_id']==str(b) and len(a)==len(y) and not(set(a)-{'0','1'}),'assignment domain');v=stat([int(k) for k in a]);flags=[int(abs(x)>=abs(o)-cfg['tie_tolerance']) for x,o in zip(v,observed)]
   for k in range(2):ext[k]+=flags[k]
   rr.append({'draw':b,'count':v[0],'log_rate_ratio':v[1],'extreme_count':flags[0],'extreme_rate_joint':flags[1]})
 need(len(rr)==19999,'assignment budget');out={}
 for k,name in enumerate(['count','rate_joint']):
  v={'observed':observed[k],'draws':len(rr),'extreme':ext[k],'p':(ext[k]+1)/(len(rr)+1),'mcse':math.sqrt((ext[k]/len(rr))*(1-ext[k]/len(rr))/len(rr))};out.update({'permutation/'+name+'/'+a:b for a,b in v.items()})
 return rr,out

def fixtures(root):
 f=rows(root/'model-specs/unit07-fixtures.csv');draws=[];ints=[];mom=[];out={}
 for name,kind in [('regular_mean','row'),('degenerate_resamples','row'),('unequal_colleges','college_pooled'),('unequal_colleges','college_equal')]:
  a=[r for r in f if r['case']==name];groups=[[float(r['y']) for r in a if r['college']==str(g)] for g in sorted({int(r['college']) for r in a})]
  if kind=='row':nn=[1]*len(groups[0]);ss=groups[0]
  else:nn=[len(g) for g in groups];ss=[sum(g) for g in groups]
  theta,se=estimate(kind,nn,ss);ix=list(itertools.product(range(len(nn)),repeat=len(nn)));rr=replicas(kind,nn,ss,ix);jack=jackknife(kind,nn,ss);label=name+'/'+kind
  for r in rr:r['scheme']=label
  ii,details,_=intervals(label,theta,se,rr,jack);draws+=rr;ints+=ii;vv=[r['estimate'] for r in rr];mean=sum(vv)/len(vv);var=sum((x-mean)**2 for x in vv)/len(vv)
  m={'scheme':label,'units':len(nn),'attempted':len(vv),'nonstudentizable':details['nonstudentizable'],'original':theta,'original_se':se,'exact_bootstrap_mean':mean,'exact_bootstrap_variance':var};mom.append(m)
  out.update({'fixture/'+label+'/'+k:v for k,v in m.items() if k!='scheme'})
 toy=[];yy=[0.,1.,2.,4.];z=[0,1,0,1];obs=1.5
 for law,assigns in [('within_college',[[a,1-a,b,1-b] for a in [0,1] for b in [0,1]]),('unrestricted',[[int(i in pair) for i in range(4)] for pair in itertools.combinations(range(4),2)])]:
  extreme=0
  for a in assigns:
   v=sum(x for x,b in zip(yy,a) if b)/2-sum(x for x,b in zip(yy,a) if not b)/2;k=int(abs(v)>=obs-1e-12);extreme+=k;toy.append({'law':law,'assignment':''.join(map(str,a)),'statistic':v,'extreme':k})
  out['fixture/permutation/'+law+'/allocations']=len(assigns);out['fixture/permutation/'+law+'/extreme']=extreme;out['fixture/permutation/'+law+'/exact_p']=extreme/len(assigns)
 return draws,ints,mom,toy,out

def main(root,out):
 cfg,people,colleges=load(root);grades=[float(r['gpa12']) for r in people if r['included']];rowix=tape(root,'row',1116,1999);colix=tape(root,'college',16,1999)
 values={'roster/N':1219,'roster/observed':1116,'roster/missing':103,'roster/colleges':16};targets=[];rep=[];ints=[];jacks=[];stable=[]
 for kind in ['row','college_pooled','college_equal']:
  nn=[1]*len(grades) if kind=='row' else [r['observed'] for r in colleges];ss=grades if kind=='row' else [r['grade_sum'] for r in colleges];ix=rowix if kind=='row' else colix;theta,se=estimate(kind,nn,ss);jack=jackknife(kind,nn,ss);rr=replicas(kind,nn,ss,ix);ii,details,d=intervals(kind,theta,se,rr,jack);vv=[r['estimate'] for r in rr];mean=average(vv);bootse=sample_sd(vv)
  tar={'scheme':kind,'units':len(nn),'estimate':theta,'analytic_se':se,'bootstrap_mean':mean,'bootstrap_bias':mean-theta,'bootstrap_se':bootse,**details};targets.append(tar);rep+=rr;ints+=ii;jacks += [{'scheme':kind,'index':i,'deleted_estimate':v,'influence':dd} for i,(v,dd) in enumerate(zip(jack,d))]
  for label,sub in [('all',rr),('first999',rr[:999]),('last1000',rr[999:])]:
   v=[r['estimate'] for r in sub];stable.append({'scheme':kind,'segment':label,'attempted':len(v),'bootstrap_se':sample_sd(v),'percentile_lower':quantile(v,.025),'percentile_upper':quantile(v,.975)})
  for k,v in tar.items():
   if k not in {'scheme','bca_status'} and v!='':values['bootstrap/'+kind+'/'+k]=v
  for r in ii:
   if r['status']=='available':
    for k in ['lower','upper']:values['interval/'+kind+'/'+r['method']+'/'+k]=r[k]
 pr,pv=permutation(root,people,colleges,cfg);values.update(pv);fd,fi,fm,toy,fv=fixtures(root);values.update(fv)
 tables={'people':people,'colleges':colleges,'targets':targets,'replicates':rep,'intervals':ints,'jackknife':jacks,'stability':stable,'permutations':pr,'fixture_draws':fd,'fixture_intervals':fi,'fixture_moments':fm,'toy_allocations':toy}
 write(out,[{'key':k,'value':v} for k,v in sorted(values.items())])
 for name,rr in tables.items():write(out.with_name(out.stem+'_'+name+'.csv'),rr)
 print('UNIT07_ROUTE_OK keys='+str(len(values))+' people=1219')
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]))
