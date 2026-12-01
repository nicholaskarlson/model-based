"""Scalar binomial likelihood, monotone roots and exact enumeration; raw inputs only."""
import csv,json,math,sys
from pathlib import Path
Z=1.959963984540054;C=3.841458820694124
def need(x,m):
    if not x:raise ValueError(m)
def ll(w,n,p):
    need(n>0 and 0<=w<=n and int(n)==n and int(w)==w and math.isfinite(p) and 0<=p<=1,'invalid binomial input')
    if p==0:return 0. if w==0 else -math.inf
    if p==1:return 0. if w==n else -math.inf
    return w*math.log(p)+(n-w)*math.log1p(-p)
def score(w,n,p):
    need(0<p<1,'score needs interior probability');return w/p-(n-w)/(1-p)
def info(w,n,p):return w/p**2+(n-w)/(1-p)**2
def interval(w,n):
    ph=w/n;peak=ll(w,n,ph);se=math.sqrt(ph*(1-ph)/n)
    center=(ph+C/(2*n))/(1+C/n);radius=Z*math.sqrt(ph*(1-ph)/n+C/(4*n*n))/(1+C/n)
    if w==0:lo,hi=0.,-math.expm1(-C/(2*n))
    elif w==n:lo,hi=math.exp(-C/(2*n)),1.
    else:
        a,b=0.,ph
        for _ in range(80):
            m=(a+b)/2
            if 2*(peak-ll(w,n,m))>C:a=m
            else:b=m
        lo=(a+b)/2;a,b=ph,1.
        for _ in range(80):
            m=(a+b)/2
            if 2*(peak-ll(w,n,m))>C:b=m
            else:a=m
        hi=(a+b)/2
    return {'n':n,'w':w,'p':ph,'se':se,'interior':int(0<w<n),'loglik':peak,
            'wald_lower':ph-Z*se,'wald_upper':ph+Z*se,'score_lower':max(0.,center-radius),'score_upper':min(1.,center+radius),'lr_lower':lo,'lr_upper':hi,
            'score_at_null':score(w,n,.1),'information_at_null':info(w,n,.1),'score_stat':(w-.1*n)**2/(.1*.9*n),'lr_stat':2*(peak-ll(w,n,.1))}
def profile(w0,n0,w1,n1,d):
    need(0<w0<n0 and 0<w1<n1 and -1<d<1,'profile needs interior groups and feasible difference')
    a,b=max(0.,-d),min(1.,1-d)
    for _ in range(80):
        p=(a+b)/2;s=score(w0,n0,p)+score(w1,n1,p+d)
        if s>0:a=p
        else:b=p
    p=(a+b)/2;res=score(w0,n0,p)+score(w1,n1,p+d)
    need(abs(res)/(n0+n1)<1e-10,'profile nuisance root failed')
    return ll(w0,n0,p)+ll(w1,n1,p+d),p,res
def profile_result(w0,n0,w1,n1):
    d=w1/n1-w0/n0;peak=ll(w0,n0,w0/n0)+ll(w1,n1,w1/n1);ends=[]
    for a,b,lower in [(-1.,d,True),(d,1.,False)]:
        for _ in range(80):
            m=(a+b)/2;loss=2*(peak-profile(w0,n0,w1,n1,m)[0])
            if (loss>C)==lower:a=m
            else:b=m
        ends.append((a+b)/2)
    se=math.sqrt(w0/n0*(1-w0/n0)/n0+w1/n1*(1-w1/n1)/n1)
    v={'difference':d,'loglik':peak,'se':se,'wald_lower':d-Z*se,'wald_upper':d+Z*se,'lr_lower':ends[0],'lr_upper':ends[1]}
    grid=[]
    for i in range(81):
        x=(i-40)/100;vll,p,s=profile(w0,n0,w1,n1,x);plug=w0/n0+x;valid=0<plug<1
        grid.append({'delta':x,'nuisance_p0':p,'p1':p+x,'loglik':vll,'lr':2*(peak-vll),'score_residual':s,'plugin_valid':int(valid),'plugin_lr':2*(peak-ll(w0,n0,w0/n0)-ll(w1,n1,plug)) if valid else ''})
    return v,grid
def read(path):
    with path.open() as f:return list(csv.DictReader(f))
def inputs(root):
    cfg=json.loads((root/'model-specs/unit02-contract.json').read_text());need(cfg['analysis']['z']==Z and cfg['analysis']['cutoff']==C and cfg['profile_grid']['points']==81,'changed likelihood settings')
    b=read(root/'data/anchor_baseline.csv');o=read(root/'data/anchor_observed_registry.csv');bm={r['student_id']:r for r in b};om={r['student_id']:r for r in o}
    need(len(bm)==len(b) and len(om)==len(o) and '' not in bm and '' not in om,'duplicate/blank person ID')
    need(set(bm)=={r['student_id'] for r in o if r['responded_baseline']=='1'},'baseline eligibility/join mismatch')
    for r in o:
        need(r['cohort']=='anchor' and r['offer'] in {'0','1'} and r['responded_baseline'] in {'0','1'} and r['outcome_known'] in {'0','1'},'invalid observation/design flag')
        k,y,e=r['outcome_known'],r['withdrawal_label'],r['exit_type'];t=float(r['exit_month']);need(math.isfinite(t) and 0<t<=12,'invalid endpoint horizon')
        need((k=='0' and y=='' and e=='consent_withdrawn') or (k=='1' and y in {'0','1'} and ((e=='withdrawal' and y=='1') or (e in {'none','transfer'} and y=='0'))),'contradictory outcome/observation policy')
        need(e!='none' or t==12,'incomplete no-exit horizon')
    people=[]
    for sid,r in sorted(bm.items()):
        q=om[sid];need(r['offer']==q['offer'] and r['college_id']!='','offer/college join mismatch')
        people.append({'student_id':sid,'college_id':r['college_id'],'offer':r['offer'],'outcome_known':q['outcome_known'],'withdrawal_label':q['withdrawal_label'],'included':int(q['outcome_known']=='1')})
    return cfg,people
def ridge(w,non,u):
    n=w+non+u;need(n>0 and w>0 and non>0 and u>0,'selection ridge needs three positive observed cells');a,b=w/n,non/n;out=[]
    for i in range(21):
        p=(w+u*i/20)/n;r1=a/p;r0=b/(1-p);p1=p*r1;p0=(1-p)*r0;pu=1-p1-p0
        need(0<=r1<=1+1e-12 and 0<=r0<=1+1e-12 and pu>0,'invalid selection ridge')
        out.append({'index':i,'p_full':p,'r1':r1,'r0':r0,'prob_known1':p1,'prob_known0':p0,'prob_unknown':pu,'loglik':w*math.log(p1)+non*math.log(p0)+u*math.log(pu)})
    return out
def coverage():
    out=[]
    for n in [20,70]:
        intervals=[interval(w,n) for w in range(n+1)]
        for p in [0.,.01,.1,.5,1.]:
            masses=[(float(w==n) if p==1 else float(w==0) if p==0 else math.comb(n,w)*p**w*(1-p)**(n-w)) for w in range(n+1)]
            need(abs(sum(masses)-1)<1e-12,'binomial enumeration mass')
            for method in ['wald','score','lr']:
                cover=sum(m for m,r in zip(masses,intervals) if r[method+'_lower']-1e-12<=p<=r[method+'_upper']+1e-12)
                width=sum(m*(r[method+'_upper']-r[method+'_lower']) for m,r in zip(masses,intervals))
                out.append({'n':n,'p_true':p,'method':method,'coverage':cover,'mean_width':width,'probability_sum':sum(masses)})
    return out
def write(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def main(root,out):
    cfg,people=inputs(root);groups=[];v={}
    for college in sorted({r['college_id'] for r in people}):
        rr=[r for r in people if r['college_id']==college];n=sum(r['included'] for r in rr);w=sum(r['withdrawal_label']=='1' for r in rr);u=len(rr)-n;need(n>0,'empty known college')
        s=interval(w,n);s.update(N=len(rr),unknown=u,bound_lower=w/len(rr),bound_upper=(w+u)/len(rr));groups.append({'college_id':college,**s});v.update({'college/'+college+'/'+k:x for k,x in s.items()})
    need(len(groups)==16,'sixteen college inventory required');pair={r['college_id']:r for r in groups};a,b=pair['TC01'],pair['TC02'];s,grid=profile_result(a['w'],a['n'],b['w'],b['n']);v.update({'profile/'+k:x for k,x in s.items()})
    for row in grid:
        v['profile_grid/'+str(round(100*row['delta']))+'/lr']=row['lr'];v['profile_grid/'+str(round(100*row['delta']))+'/p0']=row['nuisance_p0']
    for f in cfg['fixtures']:v.update({'fixture/'+f['id']+'/'+k:x for k,x in interval(f['w'],f['n']).items()})
    w=sum(r['withdrawal_label']=='1' for r in people);u=sum(not r['included'] for r in people);n=len(people);ridge_rows=ridge(w,n-w-u,u)
    v.update({'roster/N':n,'roster/known':n-u,'roster/w':w,'roster/unknown':u,'roster/unknown_control':sum(r['offer']=='0' and not r['included'] for r in people),'roster/unknown_offered':sum(r['offer']=='1' and not r['included'] for r in people),'roster/bound_lower':w/n,'roster/bound_upper':(w+u)/n,'ridge/loglik':ridge_rows[0]['loglik']})
    cv=coverage()
    for r in cv:
        for key in ['coverage','mean_width']:v['coverage/n'+str(r['n'])+'/p'+format(r['p_true'],'.2f')+'/'+r['method']+'/'+key]=r[key]
    need(all(math.isfinite(float(x)) for x in v.values()),'nonfinite summary');out.parent.mkdir(parents=True,exist_ok=True)
    write(out,[{'key':k,'value':format(float(x),'.17g')} for k,x in sorted(v.items())])
    for suffix,rows in [('people',people),('colleges',groups),('profile',grid),('ridge',ridge_rows),('coverage',cv)]:write(out.with_name(out.stem+'_'+suffix+'.csv'),rows)
    print('UNIT02_STDLIB_OK keys='+str(len(v))+' people='+str(n))
if __name__=='__main__':
    try:main(Path(sys.argv[1]),Path(sys.argv[2]))
    except (ValueError,KeyError,OSError,OverflowError) as e:sys.exit('UNIT02_STDLIB_ERROR '+str(e))
