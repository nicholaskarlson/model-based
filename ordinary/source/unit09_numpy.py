"""Array QR regression, block score products and array order corrections."""
import itertools,math,sys
from pathlib import Path
import numpy as np
from unit09_io import COLLEGES,METHODS,deliver
def fit(rows):
 n=len(rows);X=np.array([[int(r[1]==c) for c in COLLEGES]+[r[2]] for r in rows],float);y=np.array([r[3] for r in rows]);Q,R=np.linalg.qr(X,mode='reduced')
 if np.min(np.abs(np.diag(R)))<=1e-12:raise ValueError('rank')
 b=np.linalg.solve(R,Q.T@y);A=np.linalg.solve(R,np.eye(17));A=A@A.T;e=y-X@b
 S=np.array([X[np.array([r[1]==c for r in rows])].T@e[np.array([r[1]==c for r in rows])] for c in COLLEGES]);mult=16/15*(n-1)/(n-17);u=S@A[:,16]*math.sqrt(mult);se=math.sqrt(float(u@u))
 if se<=1e-12:raise ValueError('nonpositive SE')
 return dict(beta=float(b[16]),se=se,coefficients=b.tolist(),influences=u.tolist(),multiplier=mult,max_score=float(np.max(np.abs(X.T@e))))
def tail(t):
 # Incomplete-beta continued fraction; independent of scalar angle integration.
 if not math.isfinite(t) or t<0:raise ValueError('t domain')
 if t==0:return 1.
 if t<1e-7:return 1-2*math.exp(math.lgamma(8)-math.lgamma(7.5)-.5*math.log(15*math.pi))*t
 if t>1e22:return 0.
 a=7.5;b=.5;x=15/(15+t*t)
 def cf(a,b,x):
  tiny=1e-300;c=1.;d=1-(a+b)*x/(a+1);d=1/max(tiny,d);h=d
  for m in range(1,401):
   aa=m*(b-m)*x/((a+2*m-1)*(a+2*m));d=1+aa*d;c=1+aa/c;d=1/(d if abs(d)>tiny else tiny);c=c if abs(c)>tiny else tiny;h*=d*c
   aa=-(a+m)*(a+b+m)*x/((a+2*m)*(a+2*m+1));d=1+aa*d;c=1+aa/c;d=1/(d if abs(d)>tiny else tiny);c=c if abs(c)>tiny else tiny;delta=d*c;h*=delta
   if abs(delta-1)<2e-15:return h
  raise ValueError('beta convergence')
 bt=math.exp(math.lgamma(a+b)-math.lgamma(a)-math.lgamma(b)+a*math.log(x)+b*math.log1p(-x))
 return bt*cf(a,b,x)/a if x<(a+1)/(a+b+2) else 1-bt*cf(b,a,1-x)/b
def critical(alpha):
 if not math.isfinite(alpha) or not 0<alpha<1:raise ValueError('alpha')
 lo=0.;hi=64.
 if tail(hi)>alpha:raise ValueError('t quantile bracket')
 for _ in range(65):
  mid=(lo+hi)/2
  if tail(mid)>alpha:lo=mid
  else:hi=mid
 return (lo+hi)/2
def adjust(p):
 x=np.asarray(p,dtype=float)
 if x.ndim!=1 or len(x)==0 or not np.all(np.isfinite(x)) or np.any(x<0) or np.any(x>1):raise ValueError('p-value vector')
 m=len(x);ix=np.argsort(x,kind='stable');ordered=x[ix];rank=np.arange(1,m+1);out={'none':x.tolist(),'bonferroni':np.minimum(1,m*x).tolist()}
 vals={'holm':np.maximum.accumulate((m-rank+1)*ordered),'bh':np.minimum.accumulate((m*ordered/rank)[::-1])[::-1]}
 vals['by']=sum(1/i for i in range(1,m+1))*vals['bh']
 for key,v in vals.items():
  q=np.empty(m);q[ix]=np.minimum(1,v);out[key]=q.tolist()
 return out
def cross(a,b):return float(np.dot(a,b))
def exact(alpha):
 if not 0<alpha<1:raise ValueError('alpha')
 null=np.array([.01,.04,.2,1.]);pn=np.array([.01,.03,.16,.8]);alt=np.array([.001,.02,.2,1.]);pa=np.array([.5,.3,.15,.05]);states=[];laws=[]
 for law in ['four_independent_nulls','two_null_two_alternative_independent','four_shared_nulls']:
  mixed=law.startswith('two');shared=law=='four_shared_nulls';grid=np.array(list(itertools.product(range(4),repeat=1 if shared else 4)));sums={meth:np.zeros(6) for meth in METHODS};mass=0.
  for choices in grid:
   choices=np.repeat(choices,4) if shared else choices;prob=float(pn[choices[0]]) if shared else float(np.prod([pa[k] if mixed and j>=2 else pn[k] for j,k in enumerate(choices)]));pp=[float(alt[k] if mixed and j>=2 else null[k]) for j,k in enumerate(choices)];mass+=prob;adj=adjust(pp);state=''.join(str(k) for k in choices)
   for meth in METHODS:
    reject=np.asarray(adj[meth])<=alpha;R=int(reject.sum());V=int(reject[:2].sum()) if mixed else R;S=R-V;fdp=V/max(R,1)
    sums[meth]+=prob*np.array([int(V>0),fdp,R,V,S/2 if mixed else 0,int(R==0)])
    states.append(dict(law=law,state=state,method=meth,probability=prob,p1=pp[0],p2=pp[1],p3=pp[2],p4=pp[3],R=R,V=V,S=S,FDP=fdp))
  if abs(mass-1)>1e-12:raise ValueError('exact probability mass')
  for meth in METHODS:
   v=sums[meth];laws.append(dict(law=law,method=meth,m=4,m0=2 if mixed else 4,states=len(grid),mass=mass,FWER=float(v[0]),FDR=float(v[1]),mean_R=float(v[2]),mean_V=float(v[3]),power_per_false_null=float(v[4]) if mixed else '',prob_no_rejections=float(v[5])))
 return laws,states
if __name__=='__main__':deliver(Path(sys.argv[1]),Path(sys.argv[2]),sys.modules[__name__])
