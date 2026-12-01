"""Independent array/Newton ordinal analysis; ordinary inputs only."""
import csv,json,math,sys
from pathlib import Path
import numpy as np
Z95=1.959963984540054
X2=np.array([[0,0],[0,1],[1,0],[1,1]],float)
X3=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1]],float)
def require(x,s):
 if not x:raise ValueError(s)
def table(p):
 with p.open() as stream:return list(csv.DictReader(stream))
def data(root):
 b=table(root/'data/anchor_baseline.csv');p=table(root/'data/anchor_participants.csv');f=[r for r in table(root/'data/anchor_followup.csv') if r['wave_month']=='3']
 for rows in [b,p,f]:require(len({r['student_id'] for r in rows})==len(rows),'duplicate ID')
 frame={r['student_id']:r for r in p};wave={r['student_id']:r for r in f};require(set(wave)=={r['student_id'] for r in b},'missing wave ID')
 people=[];counts=np.zeros((4,5),int)
 for r in sorted(b,key=lambda r:r['student_id']):
  s=r['student_id'];require(s in frame and r['college_id']==frame[s]['college_id'],'college join');require(r['offer'] in ['0','1'],'invalid offer')
  w=wave[s];require(w['responded'] in ['0','1'],'response flag');observed=w['responded']=='1';require((observed and w['mode'] in ['online','paper']) or (not observed and not w['mode'] and not w['st2']),'response/mode consistency')
  raw=w['st2'];require(not raw or raw in ['1','2','3','4','5'],'invalid ordinal category')
  include=bool(observed and raw);g=2*int(r['offer'])+int(w['mode']=='paper')
  if include:counts[g,int(raw)-1]+=1
  people.append({'student_id':s,'college_id':r['college_id'],'offer':int(r['offer']),'responded':int(observed),'mode':w['mode'],'st2_raw':raw,'fit_included':int(include),'group':g})
 require(np.all(counts>0),'declared dense-cell pilot requires every cell positive; no automatic merging')
 return people,counts

def evaluate(t,C,X,hessian=True):
 d=len(t);require(np.all(np.isfinite(t)) and np.max(np.abs(t))<30 and np.min(np.diff(t[:4]))>1e-7,'threshold/parameter boundary')
 ll=0.;score=np.zeros(d);info=np.zeros((d,d));prob=[]
 for n,x in zip(C,X):
  a=t[:4]-float(x@t[4:]);F=1/(1+np.exp(-a));f=F*(1-F);fp=f*(1-2*F);q=np.r_[0.,F,1.];ps=np.diff(q);require(np.min(ps)>1e-13,'invalid category probabilities');prob.append(ps)
  for j in range(5):
   dp=np.zeros(d);D=np.zeros((d,d));upper=j<4;lower=j>0
   for k,sign in ([(j,1.)] if upper else [])+([(j-1,-1.)] if lower else []):
    dp[k]+=sign*f[k];dp[4:]-=sign*f[k]*x
    D[k,k]+=sign*fp[k];D[k,4:]-=sign*fp[k]*x;D[4:,k]-=sign*fp[k]*x;D[4:,4:]+=sign*fp[k]*np.outer(x,x)
   ll+=n[j]*math.log(ps[j]);score+=n[j]*dp/ps[j];info+=n[j]*(np.outer(dp,dp)/(ps[j]**2)-D/ps[j])
 return ll,score,info,np.array(prob)
def fit(C,X):
 cum=np.cumsum(C.sum(axis=0))[:4]/C.sum();alpha=np.log(cum/(1-cum));fits=[]
 for z,p in [(0.,0.),(.2,-.2),(-.2,.2)]:
  beta=np.array([z,p]) if X.shape[1]==2 else np.array([p,z,z+p]);t=np.r_[alpha,beta]
  for iteration in range(500):
   ll,g,H,pr=evaluate(t,C,X)
   if np.max(np.abs(g))<1e-9:break
   step=np.linalg.solve(H,g);require(float(step@g)>0,'nonascending Newton direction');scale=1.
   for _ in range(70):
    candidate=t+scale*step
    try:nextll=evaluate(candidate,C,X)[0]
    except ValueError:nextll=-math.inf
    if nextll>=ll-1e-12 and (nextll>=ll+1e-4*scale*float(step@g) or np.max(np.abs(g))<1e-5):break
    scale*=.5
   else:raise ValueError('ordinal line search failed')
   t=candidate
  else:raise ValueError('ordinal nonconvergence')
  ll,g,H,pr=evaluate(t,C,X);require(np.max(np.abs(g))<1e-7,'ordinal score not converged');require(np.min(np.linalg.eigvalsh(H))>1e-7,'nonpositive information')
  fits.append((ll,t,np.linalg.inv(H),pr))
 require(max(x[0] for x in fits)-min(x[0] for x in fits)<1e-8 and max(float(np.max(np.abs(x[1]-fits[0][1]))) for x in fits)<1e-7,'start disagreement')
 return max(fits,key=lambda f:f[0])
def tail9(v):
 x=max(0.,v)/2;a=.5;q=math.erfc(math.sqrt(x))
 for _ in range(4):
  q+=(math.exp(a*math.log(x)-x-math.lgamma(a+1)) if x else 0.);a+=1
 return min(1.,q)
def fixture(root):
 C=np.zeros((4,5),int)
 for r in table(root/'model-specs/unit05-fixture.csv'):C[2*int(r['offer'])+int(r['paper']),int(r['category'])-1]=int(r['count'])
 return C
def analyze(root,out):
 people,C=data(root);a=fit(C,X2);b=fit(C,X3);v={};names=['alpha1','alpha2','alpha3','alpha4','beta_offer','beta_paper']
 for label,res in [('additive',a),('group',b)]:
  ll,t,V,prob=res;v[label+'/loglik']=ll
  labels=names if label=='additive' else names[:4]+['shift_01','shift_10','shift_11']
  for j,name in enumerate(labels):
   v[label+'/'+name]=t[j];v[label+'/se_'+name]=math.sqrt(V[j,j])
  for j in range(len(t)):
   for k in range(len(t)):v[f'{label}/cov_{j}_{k}']=V[j,k]
  v[label+'/minimum_probability']=float(prob.min());v[label+'/minimum_threshold_gap']=float(np.diff(t[:4]).min())
 for j,name in [(4,'offer'),(5,'paper')]:
  t=a[1][j];se=math.sqrt(a[2][j,j]);v['additive/or_'+name]=math.exp(t);v['additive/or_'+name+'_lo']=math.exp(t-Z95*se);v['additive/or_'+name+'_hi']=math.exp(t+Z95*se);v['additive/p_'+name]=math.erfc(abs(t/se)/math.sqrt(2))
 sat=float(np.sum(C*np.log(C/C.sum(axis=1)[:,None])));d1=max(0.,2*(b[0]-a[0]));d9=max(0.,2*(sat-b[0]));v.update({'saturated/loglik':sat,'diagnostic/additivity_lr':d1,'diagnostic/additivity_p':math.erfc(math.sqrt(d1/2)),'diagnostic/additivity_df':1,'diagnostic/parallel_lr':d9,'diagnostic/parallel_p':tail9(d9),'diagnostic/parallel_df':9,'diagnostic/total_deviance':d1+d9})
 v['n/roster']=len(people);v['n/responded']=sum(r['responded'] for r in people);v['n/item']=int(C.sum());v['n/missing']=len(people)-int(C.sum());v['n/colleges']=len({r['college_id'] for r in people})
 for z in [0,1]:
  rows=[r for r in people if r['offer']==z];N=len(rows);ni=sum(r['fit_included'] for r in rows);high=sum(r['fit_included'] and int(r['st2_raw'])>=4 for r in rows)
  for key,value in {'n':N,'responded':sum(r['responded'] for r in rows),'item_n':ni,'high_n':high,'response_rate':sum(r['responded'] for r in rows)/N,'item_rate':ni/N,'observed_high':high/ni,'bound_lo':high/N,'bound_hi':(high+N-ni)/N}.items():v[f'arm{z}/'+key]=value
 v['bounds/diff_lo']=v['arm1/bound_lo']-v['arm0/bound_hi'];v['bounds/diff_hi']=v['arm1/bound_hi']-v['arm0/bound_lo']
 for z in [0,1]:
  for k in range(1,5):
   low0=C[2*z,:k].sum();high0=C[2*z,k:].sum();low1=C[2*z+1,:k].sum();high1=C[2*z+1,k:].sum();v[f'empirical/z{z}/k{k}/paper_or']=float(high1*low0/(low1*high0))
 weight=C[[1,3]].sum()/C.sum();grads=[]
 for z in [0,1]:
  mix=(1-weight)*a[3][2*z]+weight*a[3][2*z+1]
  for j,p in enumerate(mix,1):v[f'adjusted/z{z}/p{j}']=p
  v[f'adjusted/z{z}/high']=float(mix[3:].sum());grad=np.zeros(6)
  for paper,w in [(0,1-weight),(1,weight)]:
   eta=a[1][2]-a[1][4]*z-a[1][5]*paper;F=1/(1+math.exp(-eta));f=F*(1-F);grad[2]-=w*f;grad[4]+=w*f*z;grad[5]+=w*f*paper
  grads.append(grad)
 delta=v['adjusted/z1/high']-v['adjusted/z0/high'];G=grads[1]-grads[0];se=math.sqrt(float(G@a[2]@G));v.update({'adjusted/paper_weight':float(weight),'adjusted/high_difference':delta,'adjusted/se_high_difference':se,'adjusted/high_difference_lo':delta-Z95*se,'adjusted/high_difference_hi':delta+Z95*se})
 F=fixture(root)
 for label,X in [('additive',X2),('group',X3)]:
  fitf=fit(F,X);v['fixture/'+label+'/loglik']=fitf[0]
  for j,t in enumerate(fitf[1]):v[f'fixture/{label}/parameter{j}']=t
 def write(path,rows,fields=None):
  with path.open('w',newline='') as f:
   w=csv.DictWriter(f,fieldnames=fields or list(rows[0]));w.writeheader();w.writerows(rows)
 out.parent.mkdir(parents=True,exist_ok=True);write(out,[{'key':k,'value':format(float(x),'.17g')} for k,x in sorted(v.items())])
 audit=[]
 for r in people:
  row={k:x for k,x in r.items() if k!='group'}
  for j in range(5):row[f'prob{j+1}']=format(a[3][r['group'],j],'.17g') if r['fit_included'] else ''
  audit.append(row)
 write(out.with_name(out.stem+'_people.csv'),audit)
 groups=[]
 for g in range(4):
  for j in range(5):groups.append({'group':g,'offer':g//2,'paper':g%2,'category':j+1,'count':int(C[g,j]),'observed':C[g,j]/C[g].sum(),'fitted_additive':a[3][g,j],'fitted_group':b[3][g,j]})
 write(out.with_name(out.stem+'_groups.csv'),groups)
 print('UNIT05_NUMPY_OK')
if __name__=='__main__':
 try:analyze(Path(sys.argv[1]),Path(sys.argv[2]))
 except (ValueError,OSError,np.linalg.LinAlgError) as e:sys.exit('UNIT05_NUMPY_ERROR '+str(e))
