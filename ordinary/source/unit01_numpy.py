"""Independent array implementation, direct three-parameter NB2 Newton solver."""
import csv, gzip, math, sys
from pathlib import Path
import numpy as np

NODES,WEIGHTS=np.polynomial.legendre.leggauss(64)

def t_two_sided(x,df):
    a=abs(float(x));u=(NODES+1)*a/2
    c=math.exp(math.lgamma((df+1)/2)-math.lgamma(df/2))/math.sqrt(df*math.pi)
    integral=a/2*np.dot(WEIGHTS,c*np.exp(-(df+1)/2*np.log1p(u*u/df)))
    return float(max(0.,min(1.,1-2*integral)))

def quantile(df):
    bounds=[0.,8.]
    for _ in range(55):
        v=sum(bounds)/2;bounds[0 if t_two_sided(v,df)>.05 else 1]=v
    return sum(bounds)/2

def nb_evaluate(y,t,z,p):
    theta=np.exp(p[2]);mu=t*np.exp(p[z]);den=theta+mu
    # Integer count increments give digamma/trigamma differences without scipy.
    k=np.arange(int(y.max()))[None,:];present=k<y[:,None]
    d1=(present/(theta+k)).sum(axis=1);d2=-(present/(theta+k)**2).sum(axis=1)
    d=d1+np.log(theta/den)+1-(theta+y)/den
    dd=d2+1/theta-1/den+(y-mu)/den**2
    a=theta*(y-mu)/den;b=theta*mu*(theta+y)/den**2;cross=theta*mu*(y-mu)/den**2
    grad=np.array([a[z==0].sum(),a[z==1].sum(),theta*d.sum()])
    info=np.diag([b[z==0].sum(),b[z==1].sum(),-(theta*d+theta**2*dd).sum()])
    for j in (0,1):info[j,2]=info[2,j]=-cross[z==j].sum()
    loggamma=np.array([math.lgamma(float(v+theta))-math.lgamma(float(theta))-math.lgamma(float(v+1)) for v in y])
    ll=np.sum(loggamma+theta*np.log(theta/den)+y*np.log(mu/den))
    return float(ll),grad,info

def nb_fit(y,t,z,cfg):
    starts=np.array([np.log(y[z==g].sum()/t[z==g].sum()) for g in (0,1)])
    solutions=[]
    for q0 in (-1.,0.,1.):
        p=np.r_[starts,q0]
        for _ in range(int(cfg["max_iterations"])):
            ll,g,info=nb_evaluate(y,t,z,p)
            if np.max(np.abs(g))/len(y)<1e-12:break
            ridge=0.
            for trial in range(20):
                try:
                    mat=info+np.eye(3)*ridge;np.linalg.cholesky(mat);step=np.linalg.solve(mat,g);break
                except np.linalg.LinAlgError:ridge=1e-6 if ridge==0 else ridge*10
            else:raise ValueError("NB2 no ascent direction")
            if np.max(np.abs(step))>2:step*=2/np.max(np.abs(step))
            scale=1.
            for line in range(50):
                candidate=p+scale*step
                if cfg["logtheta_lower"]<candidate[2]<cfg["logtheta_upper"] and nb_evaluate(y,t,z,candidate)[0]>=ll-1e-11:
                    p=candidate;break
                scale/=2
            else:raise ValueError("NB2 line search failed")
            if np.max(np.abs(scale*step))<1e-12 and np.max(np.abs(g))/len(y)<cfg["score_limit"]:break
        else:raise ValueError("NB2 maximum iterations")
        ll,g,info=nb_evaluate(y,t,z,p)
        if np.max(np.abs(g))/len(y)>cfg["score_limit"]:raise ValueError("NB2 unconverged score")
        np.linalg.cholesky(info);cov=np.linalg.inv(info);contrast=np.array([-1.,1.,0.])
        se=np.sqrt(contrast@cov@contrast);solutions.append((p,ll,float(se)))
    if any(np.max(np.abs(x[0]-solutions[0][0]))>1e-7 for x in solutions):raise ValueError("NB2 starts disagree")
    return solutions[0]

def calculate(root):
    def read(n):
        with (root/"data"/n).open() as f:return list(csv.DictReader(f))
    with (root/"model-specs/unit01-settings.csv").open() as f:
        cfg={r["key"]:float(r["value"]) for r in csv.DictReader(f)}
    b=read("anchor_baseline.csv");r=read("anchor_registry.csv");p=read("anchor_participants.csv")
    for rows in (b,r,p):
        if len(np.unique([x["student_id"] for x in rows]))!=len(rows):raise ValueError("duplicate ID")
    b=sorted(b,key=lambda x:x["student_id"]);rr={x["student_id"]:x for x in r};pp={x["student_id"]:x for x in p}
    ids=np.array([x["student_id"] for x in b]);n=len(ids)
    if n!=cfg["population_n"] or set(ids)!=set(rr) or set(ids)!={x["student_id"] for x in p if x["responded_baseline"]=="1"}:raise ValueError("ID roster")
    if any(x["college_id"]!=pp[x["student_id"]]["college_id"] or x["offer"] not in ("0","1") for x in b):raise ValueError("college/offer join")
    college=np.array([x["college_id"] for x in b]);z=np.array([int(x["offer"]) for x in b])
    raw_y=[rr[s]["visits_12"] for s in ids];y=np.array(raw_y,dtype=float);t=np.array([rr[s]["months_enrolled"] for s in ids],dtype=float)
    if not np.isfinite(y).all() or np.any(y<0) or np.any(y!=np.floor(y)) or any(str(int(v))!=raw for v,raw in zip(y,raw_y)):raise ValueError("count support")
    if not np.isfinite(t).all() or np.any(t<=0):raise ValueError("exposure support")
    cells=[z==g for g in (0,1)];ns=np.array([a.sum() for a in cells]);sums=np.array([y[a].sum() for a in cells]);times=np.array([t[a].sum() for a in cells])
    if np.any(sums<=0):raise ValueError("all-zero arm")
    cc=np.unique(college)
    if len(cc)!=cfg["colleges_n"] or any(len(np.unique(z[college==c]))!=2 for c in cc):raise ValueError("college inventory")
    means=sums/ns;variances=np.array([y[a].var(ddof=1) for a in cells]);out={"n":n,"colleges":len(cc)}
    for g in (0,1):
        out.update({f"arm{g}/n":ns[g],f"arm{g}/visits":sums[g],f"arm{g}/months":times[g],f"arm{g}/mean":means[g],f"arm{g}/variance":variances[g],f"arm{g}/rate":sums[g]/times[g]})
    out.update({"descriptive/variance_mean":y.var(ddof=1)/y.mean(),"descriptive/zero_fraction":np.mean(y==0),"descriptive/top_tenth_share":np.sort(y)[-int(np.ceil(n/10)):].sum()/y.sum()})
    parts=variances/ns;se=np.sqrt(parts.sum());df=parts.sum()**2/np.sum(parts**2/(ns-1));diff=means[1]-means[0]
    out.update({"welch/difference":diff,"welch/se":se,"welch/df":df,"welch/p":t_two_sided(diff/se,df),"welch/lower":diff-quantile(df)*se,"welch/upper":diff+quantile(df)*se})
    colleges=[];d=0.;dv=0.;groups=[]
    for c in cc:
        ix=np.flatnonzero(college==c);g0=ix[z[ix]==0];g1=ix[z[ix]==1];n0,n1=len(g0),len(g1)
        delta=y[g1].mean()-y[g0].mean();w=len(ix)/n;d+=w*delta;dv+=w*w*(y[g1].var(ddof=1)/n1+y[g0].var(ddof=1)/n0)
        groups.append((ix,n1));colleges.append({"college_id":str(c),"n0":n0,"n1":n1,"sum0":y[g0].sum(),"sum1":y[g1].sum(),"difference":delta})
    q=1.959963984540054;dse=np.sqrt(dv)
    out.update({"design/difference":d,"design/neyman_se":dse,"design/normal_lower":d-q*dse,"design/normal_upper":d+q*dse});fitted={}
    for panel,exposure in [("count",np.ones(n)),("rate",t)]:
        es=np.array([exposure[a].sum() for a in cells]);rates=sums/es;mu=exposure*rates[z];fitted[panel]=mu
        beta=np.log(rates[1]/rates[0]);pse=np.sqrt(np.sum(1/sums));phi=np.sum((y-mu)**2/mu)/(n-2)
        hc=n/(n-2)*sum(np.sum((y[a]-mu[a])**2)/sums[g]**2 for g,a in enumerate(cells))
        ll=np.sum(y*np.log(mu)-mu-np.array([math.lgamma(v+1) for v in y]))
        out.update({f"{panel}/poisson/logratio":beta,f"{panel}/poisson/ratio":np.exp(beta),f"{panel}/poisson/loglik":ll,f"{panel}/pearson_dispersion":phi,f"{panel}/poisson/expected_zeros":np.exp(-mu).sum()})
        for method,s,crit,pv in [("poisson",pse,q,math.erfc(abs(beta/pse)/math.sqrt(2))),("quasi",pse*np.sqrt(phi),quantile(n-2),t_two_sided(beta/(pse*np.sqrt(phi)),n-2)),("hc1",np.sqrt(hc),q,math.erfc(abs(beta/np.sqrt(hc))/math.sqrt(2)))]:
            out.update({f"{panel}/{method}/se_logratio":s,f"{panel}/{method}/p":pv,f"{panel}/{method}/lower":np.exp(beta-crit*s),f"{panel}/{method}/upper":np.exp(beta+crit*s)})
        pars,ll,s=nb_fit(y,exposure,z,cfg);theta=np.exp(pars[2]);beta=pars[1]-pars[0];nbmu=exposure*np.exp(pars[z])
        out.update({f"{panel}/nb2/eta0":pars[0],f"{panel}/nb2/eta1":pars[1],f"{panel}/nb2/theta":theta,f"{panel}/nb2/loglik":ll,f"{panel}/nb2/logratio":beta,f"{panel}/nb2/ratio":np.exp(beta),f"{panel}/nb2/se_logratio":s,f"{panel}/nb2/p":math.erfc(abs(beta/s)/math.sqrt(2)),f"{panel}/nb2/lower":np.exp(beta-q*s),f"{panel}/nb2/upper":np.exp(beta+q*s),f"{panel}/nb2/expected_zeros":np.exp(theta*np.log(theta/(theta+nbmu))).sum()})
    extremes=np.zeros(2,dtype=int);observed_rate=math.log((sums[1]/times[1])/(sums[0]/times[0]));draws=0
    with gzip.open(root/"primitives/unit01-assignments.csv.gz","rt") as f:
        reader=csv.DictReader(f)
        while True:
            chunk=[]
            for _ in range(500):
                row=next(reader,None)
                if row is None:break
                draws+=1;a=row["assignment"]
                if row["draw_id"]!=str(draws) or len(a)!=n or set(a)-{"0","1"}:raise ValueError("assignment schema")
                chunk.append(a.encode())
            if not chunk:break
            a=np.frombuffer(b"".join(chunk),dtype=np.uint8).reshape(-1,n)-48
            stats=np.zeros(len(chunk))
            for ix,n1 in groups:
                if np.any(a[:,ix].sum(axis=1)!=n1):raise ValueError("college offer total")
                s1=a[:,ix]@y[ix];stats+=len(ix)/n*(s1/n1-(y[ix].sum()-s1)/(len(ix)-n1))
            s1=a@y;e1=a@t
            if np.any((s1<=0)|(s1>=y.sum())):raise ValueError("undefined rate statistic")
            rstats=np.log((s1/e1)/((y.sum()-s1)/(t.sum()-e1)))
            extremes[0]+=np.sum(np.abs(stats)>=abs(d)-cfg["tie_tolerance"]);extremes[1]+=np.sum(np.abs(rstats)>=abs(observed_rate)-cfg["tie_tolerance"])
    if draws!=cfg["permutations"]:raise ValueError("assignment draw count")
    for label,k in zip(["count","rate_joint"],extremes):
        out.update({f"permutation/{label}/extreme":k,f"permutation/{label}/draws":draws,f"permutation/{label}/p":(k+1)/(draws+1),f"permutation/{label}/mcse":np.sqrt((k/draws)*(1-k/draws)/draws)})
    toy=list(csv.DictReader((root/"model-specs/unit01-fixture.csv").read_text().splitlines()));ty=np.array([float(r["visits"]) for r in toy]);tx=np.array([float(r["months"]) for r in toy]);tz=np.array([int(r["offer"]) for r in toy])
    tm=np.array([ty[tz==g].mean() for g in (0,1)]);tr=np.array([ty[tz==g].sum()/tx[tz==g].sum() for g in (0,1)])
    masks=np.array([[int(i in pair) for i in range(4)] for pair in [(0,1),(0,2),(0,3),(1,2),(1,3),(2,3)]])
    stats=masks@ty/2-(1-masks)@ty/2
    out.update({"fixture/control_mean":tm[0],"fixture/offered_mean":tm[1],"fixture/mean_ratio":tm[1]/tm[0],"fixture/control_rate":tr[0],"fixture/offered_rate":tr[1],"fixture/rate_ratio":tr[1]/tr[0],"fixture/exact_permutation_p":np.mean(np.abs(stats)>=abs(tm[1]-tm[0]))})
    rawfiles={name:read(name) for name in ["anchor_participants.csv","anchor_baseline.csv","anchor_registry.csv","anchor_followup.csv","anchor_observed_registry.csv"]}
    for name,rows in rawfiles.items():out["readiness/rows/"+name]=len(rows)
    for m in [0,3,6,12]:
        rows=rawfiles["anchor_baseline.csv"] if m==0 else [r for r in rawfiles["anchor_followup.csv"] if r["wave_month"]==str(m)]
        answers=np.array([[r["wb"+str(j)] for j in range(1,6)] for r in rows])
        out["readiness/complete_wellbeing/"+str(m)]=np.all(answers!="",axis=1).sum()
        if m:out["readiness/followup_responded/"+str(m)]=np.sum(np.array([r["responded"] for r in rows])=="1")
    obs=rawfiles["anchor_observed_registry.csv"]
    for g in [0,1]:
        out["readiness/randomized_unknown_by_arm/"+str(g)]=np.sum(np.isin([r["student_id"] for r in obs],ids)&(np.array([r["offer"] for r in obs])==str(g))&(np.array([r["outcome_known"] for r in obs])=="0"))
    people=[{"student_id":str(s),"college_id":str(college[i]),"offer":int(z[i]),"visits_12":int(y[i]),"months_enrolled":rr[s]["months_enrolled"],"poisson_count_mu":float(fitted["count"][i]),"poisson_rate_mu":float(fitted["rate"][i])} for i,s in enumerate(ids)]
    return out,people,colleges

def write(path,result):
    values,people,colleges=result
    with path.open("w",newline="") as f:
        w=csv.writer(f);w.writerow(["key","value"]);w.writerows((k,format(float(v),".17g")) for k,v in sorted(values.items()))
    for suffix,rows in [("people",people),("colleges",colleges)]:
        with path.with_name(path.stem+"_"+suffix+".csv").open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader()
            for r in rows:w.writerow({k:format(float(v),".17g") if isinstance(v,(float,np.floating)) else v for k,v in r.items()})

if __name__=="__main__":
    write(Path(sys.argv[2]),calculate(Path(sys.argv[1])));print("UNIT01_NUMPY_OK")
