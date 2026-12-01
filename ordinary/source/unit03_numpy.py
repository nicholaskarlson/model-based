"""Independent array QR least squares, row sandwich and finite-law enumeration."""
import csv,itertools,json,math,sys
from pathlib import Path
import numpy as np
Z=1.959963984540054
MODELS={'group':['intercept','part_time'],'additive':['intercept','part_time','prior_centered'],'flexible':['intercept','part_time','prior_centered','prior_centered_squared','part_time_prior_centered']}
def require(ok,msg):
    if not ok:raise ValueError(msg)
def rows(p):
    with p.open() as f:return list(csv.DictReader(f))
def write(p,r):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(r[0]),lineterminator='\n');w.writeheader();w.writerows(r)
def load(root):
    c=json.loads((root/'model-specs/unit03-contract.json').read_text());b=rows(root/'data/anchor_baseline.csv');p=rows(root/'data/anchor_participants.csv');g=rows(root/'data/anchor_registry.csv')
    for tab in [b,p,g]:require(len({r['student_id'] for r in tab})==len(tab),'duplicate ID')
    bd={r['student_id']:r for r in b};pd={r['student_id']:r for r in p};gd={r['student_id']:r for r in g};require(set(bd)==set(gd)=={s for s,r in pd.items() if r['responded_baseline']=='1'},'missing ID/respondent join')
    people=[]
    for sid in sorted(bd):
        a,d,y=bd[sid],pd[sid],gd[sid];require(a['college_id']==d['college_id'] and a['offer'] in {'0','1'} and d['part_time'] in {'0','1'},'design/college mismatch')
        x=float(d['prior_grade']);require(math.isfinite(x) and 0<=x<=4,'invalid prior grade');obs=int(y['gpa12']!='')
        if obs:require(math.isfinite(float(y['gpa12'])) and 0<=float(y['gpa12'])<=4,'invalid GPA')
        require(not(y['exit_type']=='consent_withdrawn' and obs),'consent grade present')
        people.append({'student_id':sid,'college_id':a['college_id'],'offer':a['offer'],'part_time':d['part_time'],'prior_grade':d['prior_grade'],'gpa12':y['gpa12'],'included':obs})
    require(len({r['college_id'] for r in people})==16,'sixteen colleges required');return c,people
def design(p,x,model):
    p=np.asarray(p,float);x=np.asarray(x,float);cols=[np.ones_like(x),p]
    if model!='group':cols+=[x]
    if model=='flexible':cols+=[x*x,p*x]
    return np.column_stack(cols)
def fit(X,y):
    X=np.asarray(X,float);y=np.asarray(y,float);n,k=X.shape;require(n>k and np.all(np.isfinite(X)) and np.all(np.isfinite(y)),'invalid fit inputs')
    q,r=np.linalg.qr(X,mode='reduced');require(np.min(np.abs(np.diag(r)))>1e-11*np.max(np.abs(r)),'rank deficient model')
    beta=np.linalg.solve(r,q.T@y);ri=np.linalg.solve(r,np.eye(k));bread=ri@ri.T;res=y-X@beta;sse=float(res@res);require(sse>0 and math.isfinite(sse),'zero/nonfinite residual variance')
    hc0=bread@((X*res[:,None]).T@(X*res[:,None]))@bread;classical=bread*sse/(n-k);hc1=hc0*n/(n-k)
    require(np.all(np.diag(hc1)>0),'nonpositive covariance');return {'beta':beta,'bread':bread,'classical':classical,'hc0':hc0,'hc1':hc1,'residual':res,'fitted':X@beta,'leverage':np.sum(q*q,axis=1),'sse':sse,'score':float(np.max(np.abs(X.T@res))/n)}
def contrast(b,V,a):
    a=np.array(a,float);est=float(a@b);var=float(a@V@a);require(var>0 and math.isfinite(var),'nonpositive contrast variance');se=math.sqrt(var);return est,se,est-Z*se,est+Z*se,math.erfc(abs(est/se)/math.sqrt(2))
def population(x,mass):
    x=np.array(x,float);mass=np.array(mass,float);require(np.all(mass>0) and abs(sum(mass)-1)<1e-12,'invalid masses');mu=1+.4*x+.3*x*x;variance=.04*(1+x*x);X=np.column_stack([np.ones_like(x),x]);A=X.T@(mass[:,None]*X);Ai=np.linalg.inv(A);b=np.linalg.solve(A,X.T@(mass*mu));e=mu-X@b;B=X.T@((mass*(variance+e*e))[:,None]*X);sand=Ai@B@Ai;classic=float(mass@(variance+e*e))*Ai;Q=np.column_stack([np.ones_like(x),x,x*x]);quad=np.linalg.solve(Q.T@(mass[:,None]*Q),Q.T@(mass*mu));return b,sand,classic,quad

def hypothetical(root):
    out={};law=[]
    for name in ['balanced','shifted']:
        rr=[r for r in rows(root/'model-specs/unit03-populations.csv') if r['population']==name];x=np.array([float(r['x']) for r in rr]);w=np.array([float(r['mass']) for r in rr]);b,V,C,q=population(x,w)
        for j in range(2):out['hypothetical/'+name+'/beta'+str(j)]=float(b[j])
        for label,a in [('sandwich',V),('classical',C)]:
            for i in range(2):
                for j in range(2):out['hypothetical/'+name+'/'+label+str(i)+str(j)]=float(a[i,j])
        out['hypothetical/'+name+'/quadratic_at_zero']=float(q[0]);out['hypothetical/'+name+'/linear_bias_at_zero']=float(b[0]-1)
        for i in range(4):law.append({'population':name,'x':x[i],'mass':w[i],'mean':1+.4*x[i]+.3*x[i]**2,'variance':.04*(1+x[i]**2),'linear_fitted':float(b[0]+b[1]*x[i]),'quadratic_fitted':float(q[0]+q[1]*x[i]+q[2]*x[i]**2)})
    x=np.array([-1.,0.,1.,2.]);X=np.column_stack([np.ones(4),x]);mu=1+.4*x+.3*x*x;sd=np.sqrt(.04*(1+x*x));enum=[]
    for j,signs in enumerate(itertools.product([-1,1],repeat=4)):
        y=mu+sd*np.array(signs);b=np.linalg.lstsq(X,y,rcond=None)[0];enum.append({'pattern':j,'probability':1/16,'intercept':float(b[0]),'slope':float(b[1])})
    intercept=np.array([r['intercept'] for r in enum]);mean=float(np.mean(intercept));var=float(np.mean((intercept-mean)**2));bias=mean-1;table=[]
    for m in [1,4,25]:
        r={'blocks':m,'N':4*m,'true_at_zero':1.,'expected_intercept':mean,'bias':bias,'variance':var/m,'mse':var/m+bias*bias};table.append(r)
        for k,v in r.items():out['fixed_design/m'+str(m)+'/'+k]=v
    return out,law,enum,table

def main(root,out):
    c,people=load(root);obs=[r for r in people if r['included']];p=np.array([int(r['part_time']) for r in obs]);x=np.array([float(r['prior_grade'])-3 for r in obs]);y=np.array([float(r['gpa12']) for r in obs]);n=len(obs);values={'roster/N':len(people),'roster/observed':n,'roster/missing':len(people)-n};coef=[];cov=[];bins=[];curves=[];fits={}
    for g in [0,1]:
        a=y[p==g];require(len(a)>5,'empty attendance group');total=sum(r['part_time']==str(g) for r in people)
        vals={'n':len(a),'roster':total,'missing':total-len(a),'mean':float(np.mean(a)),'sd':float(np.std(a,ddof=1)),'ceiling':int(np.sum(a==4)),'prior_min':float(np.min(x[p==g])+3),'prior_max':float(np.max(x[p==g])+3)}
        values.update({'group/'+str(g)+'/'+k:v for k,v in vals.items()})
    values['raw/difference']=float(np.mean(y[p==1])-np.mean(y[p==0]));values['raw/sd_ratio']=float(np.std(y[p==1],ddof=1)/np.std(y[p==0],ddof=1))
    for model,names in MODELS.items():
        X=design(p,x,model);f=fit(X,y);fits[model]=f;b=f['beta'];k=len(b);a=[0.,1.]+([0.]*(k-2));average=a.copy()
        if model=='flexible':average[4]=float(np.mean(x))
        v={'n':n,'k':k,'df':n-k,'sse':f['sse'],'sigma_mle':math.sqrt(f['sse']/n),'s':math.sqrt(f['sse']/(n-k)),'max_leverage':float(max(f['leverage'])),'score_residual':f['score']}
        for label,V in [('classical',f['classical']),('hc1',f['hc1'])]:
            for target,aa in [('at_center',a),('average',average)]:
                r=contrast(b,V,aa)
                for key,val in zip(['estimate','se','lower','upper','p'],r):v[target+'/'+label+'/'+key]=val
        for j,name in enumerate(names):
            values['model/'+model+'/beta/'+name]=float(b[j]);r={'model':model,'term':name,'estimate':float(b[j])}
            for kind in ['classical','hc0','hc1']:r['se_'+kind]=math.sqrt(f[kind][j,j])
            coef.append(r)
        for kind in ['classical','hc0','hc1']:
            for i in range(k):
                for j in range(k):cov.append({'model':model,'kind':kind,'row':names[i],'column':names[j],'value':float(f[kind][i,j])})
        values.update({'model/'+model+'/'+key:val for key,val in v.items()})
        for g in [0,1]:
            for ib,(lo,hi) in enumerate([(-math.inf,-.25),(-.25,.25),(.25,math.inf)]):
                mask=(p==g)&(x>=lo)&(x<hi);require(np.sum(mask)>0,'empty fixed prior bin');r={'model':model,'part_time':g,'bin':ib,'n':int(np.sum(mask)),'prior_mean':float(np.mean(x[mask])+3),'grade_mean':float(np.mean(y[mask])),'residual_mean':float(np.mean(f['residual'][mask])),'residual_rms':float(np.sqrt(np.mean(f['residual'][mask]**2)))};bins.append(r)
                for key in ['n','residual_mean','residual_rms']:values['bin/'+model+'/'+str(g)+'/'+str(ib)+'/'+key]=r[key]
            for j in range(41):
                prior=2+.05*j;xx=design([g],[prior-3],model)[0];fitval=float(xx@b);curves.append({'model':model,'part_time':g,'index':j,'prior_grade':prior,'fitted':fitval,'outside_prior_range':int(prior<min(x[p==g])+3 or prior>max(x[p==g])+3),'outside_grade_range':int(not 0<=fitval<=4)})
    f=fits['flexible'];b=f['beta'][[3,4]];V=f['hc1'][np.ix_([3,4],[3,4])];W=float(b@np.linalg.solve(V,b));values.update({'diagnostic/joint_wald':W,'diagnostic/joint_df':2,'diagnostic/joint_p':math.exp(-W/2)})
    for i,r in enumerate(obs):
        for model,f in fits.items():r[model+'_fitted']=float(f['fitted'][i]);r[model+'_residual']=float(f['residual'][i]);r[model+'_leverage']=float(f['leverage'][i])
    for r in people:
        if not r['included']:
            for model in MODELS:
                for k in ['fitted','residual','leverage']:r[model+'_'+k]=''
    h,law,enum,bv=hypothetical(root);values.update(h);require(all(math.isfinite(v) for v in values.values()),'nonfinite output');out.parent.mkdir(parents=True,exist_ok=True);write(out,[{'key':k,'value':format(float(v),'.17g')} for k,v in sorted(values.items())])
    for suffix,rr in [('people',people),('coefficients',coef),('covariance',cov),('bins',bins),('curves',curves),('law',law),('enumeration',enum),('biasvariance',bv)]:write(out.with_name(out.stem+'_'+suffix+'.csv'),rr)
    print('UNIT03_NUMPY_OK keys='+str(len(values))+' people='+str(len(people)))
if __name__=='__main__':
    try:main(Path(sys.argv[1]),Path(sys.argv[2]))
    except (ValueError,KeyError,OSError,OverflowError,np.linalg.LinAlgError) as e:sys.exit('UNIT03_NUMPY_ERROR '+str(e))
