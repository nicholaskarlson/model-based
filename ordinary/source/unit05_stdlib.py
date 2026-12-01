"""Independent scalar ordinal likelihood: log-gap BFGS and score-root refinement."""
import csv,json,math,sys
from pathlib import Path
X2=[[0.,0.],[0.,1.],[1.,0.],[1.,1.]]
X3=[[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]]
def need(b,s):
 if not b:raise ValueError(s)
def read(p):
 with p.open(newline='') as f:return list(csv.DictReader(f))
def load(root):
 baseline=read(root/'data/anchor_baseline.csv');frame=read(root/'data/anchor_participants.csv');follow=read(root/'data/anchor_followup.csv')
 B={};P={};F={}
 for rows,target in [(baseline,B),(frame,P)]:
  for row in rows:
   sid=row['student_id'];need(sid not in target,'duplicate ID');target[sid]=row
 for row in follow:
  if row['wave_month']!='3':continue
  sid=row['student_id'];need(sid not in F,'duplicate wave ID');F[sid]=row
 need(set(B)==set(F),'missing wave ID');C=[[0]*5 for _ in range(4)];persons=[]
 for sid in sorted(B):
  b=B[sid];w=F[sid];need(sid in P and b['college_id']==P[sid]['college_id'],'college mismatch');need(b['offer'] in ('0','1'),'offer invalid');need(w['responded'] in ('0','1'),'response invalid');responded=int(w['responded']);mode=w['mode'];raw=w['st2']
  need((responded==1 and mode in ('online','paper')) or (responded==0 and mode=='' and raw==''),'mode/response inconsistency');need(raw=='' or raw in ('1','2','3','4','5'),'category invalid');included=int(responded==1 and raw!='');z=int(b['offer']);group=2*z+int(mode=='paper')
  if included:C[group][int(raw)-1]+=1
  persons.append([sid,b['college_id'],z,responded,mode,raw,included,group])
 need(all(n>0 for row in C for n in row),'dense-cell pilot requires positive cells')
 return persons,C

def logistic(x):return 1/(1+math.exp(-x)) if x>=0 else math.exp(x)/(1+math.exp(x))
def natural(q):
 a=[q[0]]
 for i in range(1,4):a.append(a[-1]+math.exp(q[i]))
 return a+q[4:]
def objective(t,C,X):
 d=len(t);need(all(math.isfinite(v) and abs(v)<30 for v in t) and all(t[j+1]-t[j]>1e-7 for j in range(3)),'threshold boundary');ll=0.;score=[0.]*d;probs=[]
 for row,x in zip(C,X):
  shift=math.fsum(a*b for a,b in zip(x,t[4:]));cdf=[0.]+[logistic(a-shift) for a in t[:4]]+[1.];dens=[f*(1-f) for f in cdf];pp=[]
  for j,count in enumerate(row):
   p=cdf[j+1]-cdf[j];need(p>1e-13,'invalid probability');pp.append(p);ll+=count*math.log(p)
   if j<4:score[j]+=count*dens[j+1]/p
   if j>0:score[j-1]-=count*dens[j]/p
   for k,v in enumerate(x):score[4+k]-=count*v*(dens[j+1]-dens[j])/p
  probs.append(pp)
 return ll,score,probs

def solve(A,b):
 a=[list(row)+[v] for row,v in zip(A,b)];d=len(b)
 for j in range(d):
  k=max(range(j,d),key=lambda k:abs(a[k][j]));need(abs(a[k][j])>1e-10,'singular information');a[j],a[k]=a[k],a[j];pivot=a[j][j];a[j]=[v/pivot for v in a[j]]
  for k in range(d):
   if k!=j:
    h=a[k][j];a[k]=[u-h*v for u,v in zip(a[k],a[j])]
 return [row[-1] for row in a]
def information(t,C,X):
 d=len(t);H=[[0.]*d for _ in range(d)]
 for j in range(d):
  h=2e-5*max(1.,abs(t[j]));up=t[:];down=t[:];up[j]+=h;down[j]-=h;gu=objective(up,C,X)[1];gd=objective(down,C,X)[1]
  for k in range(d):H[k][j]=-(gu[k]-gd[k])/(2*h)
 return [[(H[j][k]+H[k][j])/2 for k in range(d)] for j in range(d)]
def transformed(q,C,X):
 t=natural(q);ll,g,_=objective(t,C,X);gq=[math.fsum(g[:4])]+[math.exp(q[j])*math.fsum(g[j:4]) for j in range(1,4)]+g[4:]
 return -ll,[-v for v in gq]
def fit(C,X):
 total=sum(map(sum,C));cum=[];run=0
 for j in range(4):run+=sum(row[j] for row in C);p=run/total;cum.append(math.log(p/(1-p)))
 qbase=[cum[0]]+[math.log(cum[j]-cum[j-1]) for j in range(1,4)];fits=[]
 for z,p in [(0,0),(.2,-.2),(-.2,.2)]:
  q=qbase+([z,p] if len(X[0])==2 else [p,z,z+p]);d=len(q);H=[[float(j==k) for k in range(d)] for j in range(d)]
  for it in range(500):
   f,g=transformed(q,C,X)
   if max(map(abs,g))<1e-6:break
   direction=[-math.fsum(h*v for h,v in zip(row,g)) for row in H];dg=math.fsum(a*b for a,b in zip(direction,g))
   if dg>=0:H=[[float(j==k) for k in range(d)] for j in range(d)];direction=[-v for v in g];dg=-math.fsum(v*v for v in g)
   step=1.
   for _ in range(70):
    nxt=[v+step*s for v,s in zip(q,direction)]
    try:nf,ng=transformed(nxt,C,X)
    except (ValueError,OverflowError):nf=math.inf
    if nf<=f+1e-4*step*dg:break
    step/=2
   else:break
   s=[a-b for a,b in zip(nxt,q)];y=[a-b for a,b in zip(ng,g)];sy=math.fsum(a*b for a,b in zip(s,y))
   if sy>1e-14:
    Hy=[math.fsum(a*b for a,b in zip(row,y)) for row in H];yHy=math.fsum(a*b for a,b in zip(y,Hy));H=[[H[j][k]+(1+yHy/sy)*s[j]*s[k]/sy-(s[j]*Hy[k]+Hy[j]*s[k])/sy for k in range(d)] for j in range(d)]
   q=nxt
  t=natural(q)
  # A separate natural-score root solve with a finite-difference Jacobian.
  for _ in range(30):
   ll,g,pr=objective(t,C,X)
   if max(map(abs,g))<1e-10:break
   H=information(t,C,X);change=solve(H,g);factor=1.
   for _ in range(60):
    candidate=[v+factor*s for v,s in zip(t,change)]
    try:nll=objective(candidate,C,X)[0]
    except ValueError:nll=-math.inf
    if nll>=ll-1e-10:break
    factor/=2
   else:raise ValueError('score root refinement failed')
   t=candidate
  ll,g,pr=objective(t,C,X);need(max(map(abs,g))<1e-7,'nonconverged score');H=information(t,C,X);V=[solve(H,[float(k==j) for k in range(d)]) for j in range(d)];V=list(map(list,zip(*V)))
  # Positive definiteness by independent scalar Cholesky.
  L=[[0.]*d for _ in range(d)]
  for j in range(d):
   for k in range(j+1):
    v=H[j][k]-math.fsum(L[j][h]*L[k][h] for h in range(k))
    if j==k:need(v>1e-7,'nonpositive information');L[j][k]=math.sqrt(v)
    else:L[j][k]=v/L[k][k]
  fits.append((ll,t,V,pr))
 need(max(f[0] for f in fits)-min(f[0] for f in fits)<1e-8 and max(abs(a-b) for f in fits for a,b in zip(f[1],fits[0][1]))<1e-7,'multistart disagreement')
 return max(fits,key=lambda f:f[0])
def chisq9(stat):
 x=max(0,stat)*.5;tail=math.erfc(math.sqrt(x));power=.5
 for j in range(4):
  if x>0:tail+=math.exp(power*math.log(x)-x)/math.gamma(power+1)
  power+=1
 return min(1.,tail)
def analyze(root,out):
 people,C=load(root);fits={'additive':fit(C,X2),'group':fit(C,X3)};S={};names=['alpha1','alpha2','alpha3','alpha4']
 for kind,(ll,t,V,pr) in fits.items():
  S[kind+'/loglik']=ll;labels=names+(['beta_offer','beta_paper'] if kind=='additive' else ['shift_01','shift_10','shift_11'])
  for i,label in enumerate(labels):S[kind+'/'+label]=t[i];S[kind+'/se_'+label]=math.sqrt(V[i][i])
  for i in range(len(t)):
   for j in range(len(t)):S[f'{kind}/cov_{i}_{j}']=V[i][j]
  S[kind+'/minimum_probability']=min(p for row in pr for p in row);S[kind+'/minimum_threshold_gap']=min(t[i+1]-t[i] for i in range(3))
 ll,t,V,pr=fits['additive'];z95=1.959963984540054
 for i,label in [(4,'offer'),(5,'paper')]:
  se=math.sqrt(V[i][i]);S['additive/or_'+label]=math.exp(t[i]);S['additive/or_'+label+'_lo']=math.exp(t[i]-z95*se);S['additive/or_'+label+'_hi']=math.exp(t[i]+z95*se);S['additive/p_'+label]=math.erfc(abs(t[i])/se/math.sqrt(2))
 sat=math.fsum(n*math.log(n/sum(row)) for row in C for n in row);one=max(0.,2*(fits['group'][0]-ll));nine=max(0.,2*(sat-fits['group'][0]));S.update({'saturated/loglik':sat,'diagnostic/additivity_lr':one,'diagnostic/additivity_p':math.erfc(math.sqrt(one/2)),'diagnostic/additivity_df':1,'diagnostic/parallel_lr':nine,'diagnostic/parallel_p':chisq9(nine),'diagnostic/parallel_df':9,'diagnostic/total_deviance':one+nine})
 S.update({'n/roster':len(people),'n/responded':sum(r[3] for r in people),'n/item':sum(map(sum,C)),'n/missing':len(people)-sum(map(sum,C)),'n/colleges':len({r[1] for r in people})})
 for z in range(2):
  arm=[r for r in people if r[2]==z];N=len(arm);nr=sum(r[3] for r in arm);ni=sum(r[6] for r in arm);hi=sum(r[6] and int(r[5])>=4 for r in arm)
  vals={'n':N,'responded':nr,'item_n':ni,'high_n':hi,'response_rate':nr/N,'item_rate':ni/N,'observed_high':hi/ni,'bound_lo':hi/N,'bound_hi':(hi+N-ni)/N}
  for key,val in vals.items():S[f'arm{z}/'+key]=val
 S['bounds/diff_lo']=S['arm1/bound_lo']-S['arm0/bound_hi'];S['bounds/diff_hi']=S['arm1/bound_hi']-S['arm0/bound_lo']
 for z in range(2):
  for k in range(1,5):
   online=C[2*z];paper=C[2*z+1];S[f'empirical/z{z}/k{k}/paper_or']=(sum(paper[k:])/sum(paper[:k]))/(sum(online[k:])/sum(online[:k]))
 weight=(sum(C[1])+sum(C[3]))/sum(map(sum,C));gradients=[];S['adjusted/paper_weight']=weight
 for z in range(2):
  dist=[(1-weight)*pr[2*z][j]+weight*pr[2*z+1][j] for j in range(5)]
  for j,p in enumerate(dist,1):S[f'adjusted/z{z}/p{j}']=p
  S[f'adjusted/z{z}/high']=sum(dist[3:]);g=[0.]*6
  for paper,w in [(0,1-weight),(1,weight)]:
   F=logistic(t[2]-t[4]*z-t[5]*paper);f=F*(1-F)*w;g[2]-=f;g[4]+=f*z;g[5]+=f*paper
  gradients.append(g)
 delta=S['adjusted/z1/high']-S['adjusted/z0/high'];G=[a-b for a,b in zip(gradients[1],gradients[0])];se=math.sqrt(math.fsum(G[i]*V[i][j]*G[j] for i in range(6) for j in range(6)));S.update({'adjusted/high_difference':delta,'adjusted/se_high_difference':se,'adjusted/high_difference_lo':delta-z95*se,'adjusted/high_difference_hi':delta+z95*se})
 F=[[0]*5 for _ in range(4)]
 for row in read(root/'model-specs/unit05-fixture.csv'):F[2*int(row['offer'])+int(row['paper'])][int(row['category'])-1]=int(row['count'])
 for name,X in [('additive',X2),('group',X3)]:
  llf,tf,_,_=fit(F,X);S['fixture/'+name+'/loglik']=llf
  for j,val in enumerate(tf):S[f'fixture/{name}/parameter{j}']=val
 def write(p,rows,fields):
  with p.open('w',newline='') as stream:w=csv.writer(stream);w.writerow(fields);w.writerows(rows)
 out.parent.mkdir(parents=True,exist_ok=True);write(out,[(k,format(v,'.17g')) for k,v in sorted(S.items())],['key','value'])
 rows=[]
 for person in people:rows.append(person[:7]+[format(p,'.17g') for p in pr[person[7]]] if person[6] else person[:7]+['']*5)
 write(out.with_name(out.stem+'_people.csv'),rows,['student_id','college_id','offer','responded','mode','st2_raw','fit_included']+['prob'+str(i) for i in range(1,6)])
 write(out.with_name(out.stem+'_groups.csv'),[[g,g//2,g%2,j+1,C[g][j],C[g][j]/sum(C[g]),pr[g][j],fits['group'][3][g][j]] for g in range(4) for j in range(5)],['group','offer','paper','category','count','observed','fitted_additive','fitted_group']);print('UNIT05_STDLIB_OK')
if __name__=='__main__':
 try:analyze(Path(sys.argv[1]),Path(sys.argv[2]))
 except (ValueError,OSError,OverflowError) as e:sys.exit('UNIT05_STDLIB_ERROR '+str(e))
