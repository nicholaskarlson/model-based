"""Independent array likelihoods, parallel LR inversion and safeguarded Newton profiling."""
import csv,json,math,sys
from pathlib import Path
import numpy as np
Z=1.959963984540054;C=3.841458820694124
def require(x,msg):
    if not x:raise ValueError(msg)
def loglik(w,n,p):
    w,n,p=np.broadcast_arrays(np.asarray(w,float),np.asarray(n,float),np.asarray(p,float))
    require(np.all(np.isfinite(w)&np.isfinite(n)&np.isfinite(p)&(n>0)&(w>=0)&(w<=n)&(w==np.floor(w))&(n==np.floor(n))&(p>=0)&(p<=1)),'invalid binomial input')
    with np.errstate(divide='ignore',invalid='ignore'):
        return np.where(w==0,0.,w*np.log(p))+np.where(n==w,0.,(n-w)*np.log1p(-p))
def intervals(w,n):
    w,n=np.broadcast_arrays(np.atleast_1d(w).astype(float),np.atleast_1d(n).astype(float));p=w/n;peak=loglik(w,n,p);se=np.sqrt(p*(1-p)/n)
    l=np.zeros_like(p);h=p.copy()
    for _ in range(80):
        m=(l+h)/2;outside=2*(peak-loglik(w,n,m))>C;l=np.where(outside,m,l);h=np.where(outside,h,m)
    lower=(l+h)/2;l=p.copy();h=np.ones_like(p)
    for _ in range(80):
        m=(l+h)/2;outside=2*(peak-loglik(w,n,m))>C;h=np.where(outside,m,h);l=np.where(outside,l,m)
    upper=(l+h)/2
    lower=np.where(w==0,0.,np.where(w==n,np.exp(-C/(2*n)),lower));upper=np.where(w==n,1.,np.where(w==0,-np.expm1(-C/(2*n)),upper))
    center=(p+C/(2*n))/(1+C/n);radius=Z*np.sqrt(p*(1-p)/n+C/(4*n*n))/(1+C/n)
    vals={'n':n,'w':w,'p':p,'se':se,'interior':((w>0)&(w<n)).astype(int),'loglik':peak,'wald_lower':p-Z*se,'wald_upper':p+Z*se,'score_lower':np.maximum(0,center-radius),'score_upper':np.minimum(1,center+radius),'lr_lower':lower,'lr_upper':upper,'score_at_null':w/.1-(n-w)/.9,'information_at_null':w/.1**2+(n-w)/.9**2,'score_stat':(w-.1*n)**2/(.09*n),'lr_stat':2*(peak-loglik(w,n,.1))}
    return [{k:float(v[i]) for k,v in vals.items()} for i in range(len(p))]
def profile(w0,n0,w1,n1,d):
    w=np.array([w0,w1],float);n=np.array([n0,n1],float)
    require(np.all((w>0)&(w<n)) and -1<d<1,'profile needs interior groups and feasible difference')
    lo,hi=max(0.,-d),min(1.,1-d);p=(lo+hi)/2
    for _ in range(100):
        pp=np.array([p,p+d]);g=float(np.sum(w/pp-(n-w)/(1-pp)));h=float(np.sum(w/pp**2+(n-w)/(1-pp)**2))
        if abs(g)/sum(n)<1e-13:break
        if g>0:lo=p
        else:hi=p
        nxt=p+g/h;p=nxt if lo<nxt<hi else (lo+hi)/2
    else:raise ValueError('profile Newton iteration limit')
    require(h>0 and abs(g)/sum(n)<1e-10,'nonpositive profile information or failed root')
    return float(np.sum(loglik(w,n,[p,p+d]))),p,g
def profiled(w0,n0,w1,n1):
    d=w1/n1-w0/n0;peak=float(np.sum(loglik([w0,w1],[n0,n1],[w0/n0,w1/n1])));limits=[]
    for left,right,lower in [(-1.,d,True),(d,1.,False)]:
        for _ in range(80):
            x=(left+right)/2;f=2*(peak-profile(w0,n0,w1,n1,x)[0])-C
            if (f>0)==lower:left=x
            else:right=x
        limits.append((left+right)/2)
    se=float(np.sqrt(w0/n0*(1-w0/n0)/n0+w1/n1*(1-w1/n1)/n1));summary={'difference':d,'loglik':peak,'se':se,'wald_lower':d-Z*se,'wald_upper':d+Z*se,'lr_lower':limits[0],'lr_upper':limits[1]};rows=[]
    for i in range(81):
        x=(i-40)/100;v,p,g=profile(w0,n0,w1,n1,x);q=w0/n0+x;valid=0<q<1
        rows.append({'delta':x,'nuisance_p0':p,'p1':p+x,'loglik':v,'lr':2*(peak-v),'score_residual':g,'plugin_valid':int(valid),'plugin_lr':2*(peak-float(np.sum(loglik([w0,w1],[n0,n1],[w0/n0,q])))) if valid else ''})
    return summary,rows
def read(path):
    with path.open() as f:return list(csv.DictReader(f))
def load(root):
    c=json.loads((root/'model-specs/unit02-contract.json').read_text());require(c['analysis']['z']==Z and c['analysis']['cutoff']==C and c['profile_grid']['points']==81,'changed likelihood settings')
    b=read(root/'data/anchor_baseline.csv');o=read(root/'data/anchor_observed_registry.csv')
    require(len({r['student_id'] for r in b})==len(b) and len({r['student_id'] for r in o})==len(o) and all(r['student_id'] for r in b+o),'duplicate/blank ID')
    lookup={r['student_id']:r for r in o};require({r['student_id'] for r in b}=={r['student_id'] for r in o if r['responded_baseline']=='1'},'baseline eligibility mismatch')
    for r in o:
        require(r['cohort']=='anchor' and all(r[k] in {'0','1'} for k in ['offer','responded_baseline','outcome_known']),'invalid observation/design flag')
        t=float(r['exit_month']);require(np.isfinite(t) and 0<t<=12,'invalid horizon');known=r['outcome_known']=='1';y=r['withdrawal_label'];e=r['exit_type']
        require((not known and y=='' and e=='consent_withdrawn') or (known and ((y=='1' and e=='withdrawal') or (y=='0' and e in {'none','transfer'}))),'contradictory label/exit policy')
        require(e!='none' or t==12,'incomplete no-exit horizon')
    people=[]
    for r in sorted(b,key=lambda x:x['student_id']):
        q=lookup[r['student_id']];require(r['offer']==q['offer'] and r['college_id'],'offer/college mismatch')
        people.append({'student_id':r['student_id'],'college_id':r['college_id'],'offer':r['offer'],'outcome_known':q['outcome_known'],'withdrawal_label':q['withdrawal_label'],'included':int(q['outcome_known']=='1')})
    return c,people
def enumeration():
    result=[]
    for n in [20,70]:
        k=np.arange(n+1);rs=intervals(k,n);coef=np.array([math.lgamma(n+1)-math.lgamma(int(i)+1)-math.lgamma(n-int(i)+1) for i in k])
        for p in [0.,.01,.1,.5,1.]:
            if p in [0,1]:mass=(k==int(n*p)).astype(float)
            else:mass=np.exp(coef+k*np.log(p)+(n-k)*np.log1p(-p))
            require(abs(float(np.sum(mass))-1)<1e-12,'binomial mass check')
            for method in ['wald','score','lr']:
                lo=np.array([r[method+'_lower'] for r in rs]);hi=np.array([r[method+'_upper'] for r in rs]);cover=float(np.sum(mass*((lo-1e-12<=p)&(p<=hi+1e-12))))
                result.append({'n':n,'p_true':p,'method':method,'coverage':cover,'mean_width':float(np.dot(mass,hi-lo)),'probability_sum':float(np.sum(mass))})
    return result
def write(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def main(root,out):
    c,people=load(root);ids=np.array([r['college_id'] for r in people]);included=np.array([r['included'] for r in people],bool);event=np.array([r['withdrawal_label']=='1' for r in people]);colleges=sorted(set(ids));require(len(colleges)==16,'sixteen colleges required')
    ns=np.array([np.sum((ids==x)&included) for x in colleges]);ws=np.array([np.sum((ids==x)&event) for x in colleges]);require(np.all(ns>0),'empty known college');groups=[];values={}
    for college,s in zip(colleges,intervals(ws,ns)):
        total=int(np.sum(ids==college));u=total-int(s['n']);s.update(N=total,unknown=u,bound_lower=s['w']/total,bound_upper=(s['w']+u)/total);groups.append({'college_id':college,**s});values.update({'college/'+college+'/'+k:v for k,v in s.items()})
    lookup={r['college_id']:r for r in groups};a,b=lookup['TC01'],lookup['TC02'];s,grid=profiled(a['w'],a['n'],b['w'],b['n']);values.update({'profile/'+k:v for k,v in s.items()})
    for row in grid:
        values['profile_grid/'+str(round(100*row['delta']))+'/lr']=row['lr'];values['profile_grid/'+str(round(100*row['delta']))+'/p0']=row['nuisance_p0']
    for f in c['fixtures']:values.update({'fixture/'+f['id']+'/'+k:v for k,v in intervals(f['w'],f['n'])[0].items()})
    total=len(people);w=int(np.sum(event));u=int(np.sum(~included));a=w/total;b=(total-w-u)/total;ridge=[]
    require(w>0 and total-w-u>0 and u>0,'selection ridge needs three positive cells')
    for i in range(21):
        p=(w+u*i/20)/total;r1=a/p;r0=b/(1-p);probs=np.array([p*r1,(1-p)*r0,1-p*r1-(1-p)*r0]);ll=float(np.dot([w,total-w-u,u],np.log(probs)))
        require(0<=r1<=1+1e-12 and 0<=r0<=1+1e-12 and np.all(probs>0),'invalid selection ridge')
        ridge.append({'index':i,'p_full':p,'r1':r1,'r0':r0,'prob_known1':probs[0],'prob_known0':probs[1],'prob_unknown':probs[2],'loglik':ll})
    values.update({'roster/N':total,'roster/known':total-u,'roster/w':w,'roster/unknown':u,'roster/unknown_control':sum(r['offer']=='0' and not r['included'] for r in people),'roster/unknown_offered':sum(r['offer']=='1' and not r['included'] for r in people),'roster/bound_lower':w/total,'roster/bound_upper':(w+u)/total,'ridge/loglik':ridge[0]['loglik']})
    cv=enumeration()
    for r in cv:
        for k in ['coverage','mean_width']:values['coverage/n'+str(r['n'])+'/p'+format(r['p_true'],'.2f')+'/'+r['method']+'/'+k]=r[k]
    require(all(np.isfinite(v) for v in values.values()),'nonfinite output');out.parent.mkdir(parents=True,exist_ok=True);write(out,[{'key':k,'value':format(float(v),'.17g')} for k,v in sorted(values.items())])
    for suffix,rows in [('people',people),('colleges',groups),('profile',grid),('ridge',ridge),('coverage',cv)]:write(out.with_name(out.stem+'_'+suffix+'.csv'),rows)
    print('UNIT02_NUMPY_OK keys='+str(len(values))+' people='+str(total))
if __name__=='__main__':
    try:main(Path(sys.argv[1]),Path(sys.argv[2]))
    except (ValueError,KeyError,OSError,OverflowError) as e:sys.exit('UNIT02_NUMPY_ERROR '+str(e))
