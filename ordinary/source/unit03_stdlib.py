"""Independent scalar normal equations with pivoted inversion and explicit score outer products."""
import csv,json,math,sys
from pathlib import Path
Z=1.959963984540054
MODELS={'group':['intercept','part_time'],'additive':['intercept','part_time','prior_centered'],'flexible':['intercept','part_time','prior_centered','prior_centered_squared','part_time_prior_centered']}
def need(ok,msg):
    if not ok:raise ValueError(msg)
def rows(p):
    with p.open() as f:return list(csv.DictReader(f))
def write(p,rr):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rr[0]),lineterminator='\n');w.writeheader();w.writerows(rr)
def dot(a,b):return math.fsum(x*y for x,y in zip(a,b))
def transpose(A):return [list(x) for x in zip(*A)]
def mm(A,B):return [[dot(row,col) for col in zip(*B)] for row in A]
def mv(A,b):return [dot(row,b) for row in A]
def inverse(A):
    n=len(A);need(n>0 and all(len(r)==n for r in A),'invalid square matrix');scale=max(abs(v) for r in A for v in r);need(scale>0 and math.isfinite(scale),'rank deficient model');a=[list(map(float,r))+[float(i==j) for j in range(n)] for i,r in enumerate(A)]
    for j in range(n):
        k=max(range(j,n),key=lambda i:abs(a[i][j]));need(abs(a[k][j])>1e-11*scale,'rank deficient model');a[j],a[k]=a[k],a[j];d=a[j][j];a[j]=[v/d for v in a[j]]
        for i in range(n):
            if i!=j:
                d=a[i][j];a[i]=[v-d*w for v,w in zip(a[i],a[j])]
    return [r[n:] for r in a]
def load(root):
    c=json.loads((root/'model-specs/unit03-contract.json').read_text());tabs=[rows(root/'data'/name) for name in ['anchor_baseline.csv','anchor_participants.csv','anchor_registry.csv']]
    for t in tabs:need(len(t)==len({r['student_id'] for r in t}),'duplicate ID')
    b,p,g=[{r['student_id']:r for r in t} for t in tabs];need(set(b)==set(g)=={s for s,r in p.items() if r['responded_baseline']=='1'},'missing ID/respondent join');people=[]
    for sid in sorted(b):
        d=p[sid];a=b[sid];r=g[sid];need(a['college_id']==d['college_id'] and a['offer'] in ['0','1'] and d['part_time'] in ['0','1'],'design/college mismatch');prior=float(d['prior_grade']);need(math.isfinite(prior) and 0<=prior<=4,'invalid prior grade');included=int(r['gpa12']!='')
        if included:need(math.isfinite(float(r['gpa12'])) and 0<=float(r['gpa12'])<=4,'invalid GPA')
        need(not(included and r['exit_type']=='consent_withdrawn'),'consent grade present');people.append({'student_id':sid,'college_id':a['college_id'],'offer':a['offer'],'part_time':d['part_time'],'prior_grade':d['prior_grade'],'gpa12':r['gpa12'],'included':included})
    need(len({r['college_id'] for r in people})==16,'sixteen colleges required');return c,people
def design(p,x,model):
    a=[1.,float(p)]
    if model!='group':a.append(x)
    if model=='flexible':a.extend([x*x,p*x])
    return a
def fit(X,y):
    n=len(y);k=len(X[0]);need(n>k and len(X)==n and all(len(r)==k for r in X) and all(math.isfinite(v) for r in X for v in r) and all(math.isfinite(v) for v in y),'invalid fit inputs');xt=transpose(X);A=[[dot(a,b) for b in xt] for a in xt];bread=inverse(A);beta=mv(bread,[dot(a,y) for a in xt]);fitted=[dot(r,beta) for r in X];e=[a-b for a,b in zip(y,fitted)];sse=dot(e,e);need(math.isfinite(sse) and sse>0,'zero/nonfinite residual variance');B=[[math.fsum(e[t]**2*X[t][i]*X[t][j] for t in range(n)) for j in range(k)] for i in range(k)];hc0=mm(mm(bread,B),bread);hc1=[[v*n/(n-k) for v in r] for r in hc0];classical=[[v*sse/(n-k) for v in r] for r in bread];need(all(hc1[i][i]>0 for i in range(k)),'nonpositive covariance');return {'beta':beta,'bread':bread,'classical':classical,'hc0':hc0,'hc1':hc1,'residual':e,'fitted':fitted,'leverage':[dot(r,mv(bread,r)) for r in X],'sse':sse,'score':max(abs(dot(a,e)) for a in xt)/n}
def contrast(beta,V,a):
    est=dot(a,beta);v=dot(a,mv(V,a));need(v>0 and math.isfinite(v),'nonpositive contrast variance');se=math.sqrt(v);return [est,se,est-Z*se,est+Z*se,math.erfc(abs(est/se)/math.sqrt(2))]
def mean(v):return math.fsum(v)/len(v)
def sd(v):return math.sqrt(math.fsum((t-mean(v))**2 for t in v)/(len(v)-1))
def population(xs,ws):
    need(len(xs)==len(ws) and all(w>0 and math.isfinite(w) for w in ws) and abs(sum(ws)-1)<1e-12,'invalid masses');X=[[1.,x] for x in xs];mu=[1+.4*x+.3*x*x for x in xs];v=[.04*(1+x*x) for x in xs];A=[[math.fsum(w*r[i]*r[j] for w,r in zip(ws,X)) for j in range(2)] for i in range(2)];Ai=inverse(A);b=mv(Ai,[math.fsum(w*r[j]*m for w,r,m in zip(ws,X,mu)) for j in range(2)]);e=[m-dot(r,b) for r,m in zip(X,mu)];B=[[math.fsum(w*(vv+ee*ee)*r[i]*r[j] for w,vv,ee,r in zip(ws,v,e,X)) for j in range(2)] for i in range(2)];sand=mm(mm(Ai,B),Ai);s2=math.fsum(w*(vv+ee*ee) for w,vv,ee in zip(ws,v,e));classic=[[s2*a for a in r] for r in Ai];Q=[[1.,x,x*x] for x in xs];QA=[[math.fsum(w*r[i]*r[j] for w,r in zip(ws,Q)) for j in range(3)] for i in range(3)];q=mv(inverse(QA),[math.fsum(w*r[j]*m for w,r,m in zip(ws,Q,mu)) for j in range(3)]);return b,sand,classic,q
def hypothetical(root):
    out={};law=[]
    for pop in ['balanced','shifted']:
        rr=[r for r in rows(root/'model-specs/unit03-populations.csv') if r['population']==pop];xs=[float(r['x']) for r in rr];ws=[float(r['mass']) for r in rr];b,V,C,q=population(xs,ws)
        for j in range(2):out['hypothetical/'+pop+'/beta'+str(j)]=b[j]
        for kind,M in [('sandwich',V),('classical',C)]:
            for i in range(2):
                for j in range(2):out['hypothetical/'+pop+'/'+kind+str(i)+str(j)]=M[i][j]
        out['hypothetical/'+pop+'/quadratic_at_zero']=q[0];out['hypothetical/'+pop+'/linear_bias_at_zero']=b[0]-1
        for x,w in zip(xs,ws):law.append({'population':pop,'x':x,'mass':w,'mean':1+.4*x+.3*x*x,'variance':.04*(1+x*x),'linear_fitted':b[0]+b[1]*x,'quadratic_fitted':q[0]+q[1]*x+q[2]*x*x})
    xs=[-1.,0.,1.,2.];X=[[1.,x] for x in xs];enum=[]
    for pattern in range(16):
        yy=[1+.4*x+.3*x*x+(-1 if not(pattern&(1<<(3-j))) else 1)*math.sqrt(.04*(1+x*x)) for j,x in enumerate(xs)];b=fit(X,yy)['beta'];enum.append({'pattern':pattern,'probability':1/16,'intercept':b[0],'slope':b[1]})
    vals=[r['intercept'] for r in enum];m=mean(vals);v=mean([(a-m)**2 for a in vals]);bias=m-1;table=[]
    for blocks in [1,4,25]:
        r={'blocks':blocks,'N':4*blocks,'true_at_zero':1.,'expected_intercept':m,'bias':bias,'variance':v/blocks,'mse':v/blocks+bias*bias};table.append(r)
        for k,a in r.items():out['fixed_design/m'+str(blocks)+'/'+k]=a
    return out,law,enum,table

def main(root,out):
    c,people=load(root);obs=[r for r in people if r['included']];p=[int(r['part_time']) for r in obs];xs=[float(r['prior_grade'])-3 for r in obs];y=[float(r['gpa12']) for r in obs];n=len(y);v={'roster/N':len(people),'roster/observed':n,'roster/missing':len(people)-n};co=[];cov=[];bins=[];curves=[];fits={}
    for g in [0,1]:
        ix=[j for j in range(n) if p[j]==g];a=[y[j] for j in ix];need(len(a)>5,'empty attendance group');N=sum(r['part_time']==str(g) for r in people);stats={'n':len(a),'roster':N,'missing':N-len(a),'mean':mean(a),'sd':sd(a),'ceiling':sum(t==4 for t in a),'prior_min':min(xs[j] for j in ix)+3,'prior_max':max(xs[j] for j in ix)+3};v.update({'group/'+str(g)+'/'+k:t for k,t in stats.items()})
    v['raw/difference']=mean([y[i] for i in range(n) if p[i]==1])-mean([y[i] for i in range(n) if p[i]==0]);v['raw/sd_ratio']=sd([y[i] for i in range(n) if p[i]==1])/sd([y[i] for i in range(n) if p[i]==0])
    for model,names in MODELS.items():
        X=[design(a,b,model) for a,b in zip(p,xs)];f=fit(X,y);fits[model]=f;beta=f['beta'];k=len(beta);a=[0.,1.]+[0.]*(k-2);av=a.copy()
        if model=='flexible':av[4]=mean(xs)
        stats={'n':n,'k':k,'df':n-k,'sse':f['sse'],'sigma_mle':math.sqrt(f['sse']/n),'s':math.sqrt(f['sse']/(n-k)),'max_leverage':max(f['leverage']),'score_residual':f['score']}
        for kind in ['classical','hc1']:
            for target,aa in [('at_center',a),('average',av)]:
                for key,t in zip(['estimate','se','lower','upper','p'],contrast(beta,f[kind],aa)):stats[target+'/'+kind+'/'+key]=t
        for j,name in enumerate(names):
            v['model/'+model+'/beta/'+name]=beta[j];r={'model':model,'term':name,'estimate':beta[j]}
            for kind in ['classical','hc0','hc1']:r['se_'+kind]=math.sqrt(f[kind][j][j])
            co.append(r)
        for kind in ['classical','hc0','hc1']:
            for i in range(k):
                for j in range(k):cov.append({'model':model,'kind':kind,'row':names[i],'column':names[j],'value':f[kind][i][j]})
        v.update({'model/'+model+'/'+key:t for key,t in stats.items()})
        for g in [0,1]:
            for ib,(lo,hi) in enumerate([(-math.inf,-.25),(-.25,.25),(.25,math.inf)]):
                ix=[i for i in range(n) if p[i]==g and lo<=xs[i]<hi];need(ix,'empty fixed prior bin');r={'model':model,'part_time':g,'bin':ib,'n':len(ix),'prior_mean':mean([xs[i] for i in ix])+3,'grade_mean':mean([y[i] for i in ix]),'residual_mean':mean([f['residual'][i] for i in ix]),'residual_rms':math.sqrt(mean([f['residual'][i]**2 for i in ix]))};bins.append(r)
                for key in ['n','residual_mean','residual_rms']:v['bin/'+model+'/'+str(g)+'/'+str(ib)+'/'+key]=r[key]
            for j in range(41):
                prior=2+.05*j;prediction=dot(design(g,prior-3,model),beta);gg=[xs[i]+3 for i in range(n) if p[i]==g];curves.append({'model':model,'part_time':g,'index':j,'prior_grade':prior,'fitted':prediction,'outside_prior_range':int(prior<min(gg) or prior>max(gg)),'outside_grade_range':int(not 0<=prediction<=4)})
    f=fits['flexible'];b=f['beta'][3:5];V=[r[3:5] for r in f['hc1'][3:5]];W=dot(b,mv(inverse(V),b));v.update({'diagnostic/joint_wald':W,'diagnostic/joint_df':2,'diagnostic/joint_p':math.exp(-W/2)})
    for i,r in enumerate(obs):
        for model,f in fits.items():
            for suffix,key in [('fitted','fitted'),('residual','residual'),('leverage','leverage')]:r[model+'_'+suffix]=f[key][i]
    for r in people:
        if not r['included']:
            for model in MODELS:
                for suffix in ['fitted','residual','leverage']:r[model+'_'+suffix]=''
    h,law,enum,bv=hypothetical(root);v.update(h);need(all(math.isfinite(t) for t in v.values()),'nonfinite output');out.parent.mkdir(parents=True,exist_ok=True);write(out,[{'key':key,'value':format(float(t),'.17g')} for key,t in sorted(v.items())])
    for suffix,rr in [('people',people),('coefficients',co),('covariance',cov),('bins',bins),('curves',curves),('law',law),('enumeration',enum),('biasvariance',bv)]:write(out.with_name(out.stem+'_'+suffix+'.csv'),rr)
    print('UNIT03_STDLIB_OK keys='+str(len(v))+' people='+str(len(people)))
if __name__=='__main__':
    try:main(Path(sys.argv[1]),Path(sys.argv[2]))
    except (ValueError,KeyError,OSError,OverflowError,ZeroDivisionError) as e:sys.exit('UNIT03_STDLIB_ERROR '+str(e))
