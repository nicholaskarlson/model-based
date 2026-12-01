"""Scalar within-college demeaning, angle integration and explicit step rules."""
import math,sys
from pathlib import Path
from unit09_io import COLLEGES,METHODS,deliver
def fit(rows):
 n=len(rows);means={}
 for c in COLLEGES:
  r=[x for x in rows if x[1]==c];means[c]=(sum(x[2] for x in r)/len(r),sum(x[3] for x in r)/len(r))
 den=sum((r[2]-means[r[1]][0])**2 for r in rows)
 if den<=1e-12:raise ValueError('rank')
 beta=sum((r[2]-means[r[1]][0])*(r[3]-means[r[1]][1]) for r in rows)/den;intercepts=[means[c][1]-beta*means[c][0] for c in COLLEGES];S={c:0. for c in COLLEGES};normal=[0.]*17
 for s,c,z,y in rows:
  e=y-(means[c][1]+beta*(z-means[c][0]));S[c]+=(z-means[c][0])*e;normal[COLLEGES.index(c)]+=e;normal[16]+=z*e
 mult=16/15*(n-1)/(n-17);u=[math.sqrt(mult)*S[c]/den for c in COLLEGES];se=math.sqrt(sum(x*x for x in u))
 if se<=1e-12:raise ValueError('nonpositive SE')
 return dict(beta=beta,se=se,coefficients=intercepts+[beta],influences=u,multiplier=mult,max_score=max(abs(x) for x in normal))
def tail(t):
 # t=sqrt(15)*tan(theta); transformed density proportional cos(theta)^14.
 if not math.isfinite(t) or t<0:raise ValueError('t domain')
 if t==0:return 1.
 theta=math.atan(t/math.sqrt(15));a=theta;b=math.pi/2;f=lambda x:math.cos(x)**14
 def sim(a,b,fa,fm,fb,S,eps,depth):
  m=(a+b)/2;l=(a+m)/2;r=(m+b)/2;fl=f(l);fr=f(r);L=(m-a)*(fa+4*fl+fm)/6;R=(b-m)*(fm+4*fr+fb)/6
  if abs(L+R-S)<=15*eps:return L+R+(L+R-S)/15
  if depth==0:raise ValueError('angle convergence')
  return sim(a,m,fa,fl,fm,L,eps/2,depth-1)+sim(m,b,fm,fr,fb,R,eps/2,depth-1)
 fa=f(a);fm=f((a+b)/2);fb=f(b);integral=sim(a,b,fa,fm,fb,(b-a)*(fa+4*fm+fb)/6,2e-14,24)
 constant=math.exp(math.lgamma(8)-math.lgamma(7.5)-.5*math.log(math.pi))
 return min(1.,max(0.,2*constant*integral))
def critical(alpha):
 if not math.isfinite(alpha) or not 0<alpha<1:raise ValueError('alpha')
 lo=0.;hi=64.
 if tail(hi)>alpha:raise ValueError('t bracket')
 for _ in range(65):
  mid=(lo+hi)/2
  if tail(mid)>alpha:lo=mid
  else:hi=mid
 return (lo+hi)/2
def adjust(p):
 p=list(p)
 if not p or not all(isinstance(x,(float,int)) and math.isfinite(x) and 0<=x<=1 for x in p):raise ValueError('p-value vector')
 m=len(p);order=sorted(range(m),key=lambda j:(p[j],j));out={meth:[0.]*m for meth in METHODS};largest=0.
 for i,j in enumerate(order):
  out['none'][j]=p[j];out['bonferroni'][j]=min(1.,m*p[j]);largest=max(largest,(m-i)*p[j]);out['holm'][j]=min(1.,largest)
 smallest=1.;h=sum(1/i for i in range(1,m+1))
 for i in range(m-1,-1,-1):
  j=order[i];smallest=min(smallest,m*p[j]/(i+1));out['bh'][j]=smallest;out['by'][j]=min(1.,h*smallest)
 return out
def cross(a,b):return sum(x*y for x,y in zip(a,b))
def exact(alpha):
 if not math.isfinite(alpha) or not 0<alpha<1:raise ValueError('alpha')
 null=[.01,.04,.2,1.];pn=[.01,.03,.16,.8];alt=[.001,.02,.2,1.];pa=[.5,.3,.15,.05];laws=[];states=[]
 for law in ['four_independent_nulls','two_null_two_alternative_independent','four_shared_nulls']:
  mixed=law.startswith('two');shared=law=='four_shared_nulls';N=4 if shared else 256;sums={meth:[0.]*6 for meth in METHODS};mass=0.
  for k in range(N):
   choices=[k]*4 if shared else [(k//(4**j))%4 for j in [3,2,1,0]];prob=1.;pp=[]
   for j,i in enumerate(choices):
    pp.append(alt[i] if mixed and j>=2 else null[i])
    if not shared or j==0:prob*=pa[i] if mixed and j>=2 else pn[i]
   mass+=prob;adj=adjust(pp)
   for meth in METHODS:
    flags=[v<=alpha for v in adj[meth]];R=sum(flags);V=sum(flags[:2]) if mixed else R;S=R-V;fdp=V/max(R,1)
    for j,v in enumerate([int(V>0),fdp,R,V,S/2 if mixed else 0,int(R==0)]):sums[meth][j]+=prob*v
    states.append(dict(law=law,state=''.join(str(i) for i in choices),method=meth,probability=prob,p1=pp[0],p2=pp[1],p3=pp[2],p4=pp[3],R=R,V=V,S=S,FDP=fdp))
  if abs(mass-1)>1e-12:raise ValueError('exact mass')
  for meth in METHODS:
   v=sums[meth];laws.append(dict(law=law,method=meth,m=4,m0=2 if mixed else 4,states=N,mass=mass,FWER=v[0],FDR=v[1],mean_R=v[2],mean_V=v[3],power_per_false_null=v[4] if mixed else '',prob_no_rejections=v[5]))
 return laws,states
if __name__=='__main__':deliver(Path(sys.argv[1]),Path(sys.argv[2]),sys.modules[__name__])
