"""Independent scalar calculations. Reads only raw ordinary inputs and settings."""
import csv, gzip, itertools, math, sys
from pathlib import Path

def settings(root):
    with (root/"model-specs/unit01-settings.csv").open() as f:
        return {r["key"]:float(r["value"]) for r in csv.DictReader(f)}

def beta_cf(a,b,x):
    small=1e-300; c=1.; d=1-(a+b)*x/(a+1); d=1/max(abs(d),small)*(1 if d>=0 else -1); h=d
    for m in range(1,1001):
        aa=m*(b-m)*x/((a+2*m-1)*(a+2*m))
        d=1+aa*d; d=d if abs(d)>small else small
        c=1+aa/c; c=c if abs(c)>small else small; d=1/d; h*=d*c
        aa=-(a+m)*(a+b+m)*x/((a+2*m)*(a+2*m+1))
        d=1+aa*d; d=d if abs(d)>small else small
        c=1+aa/c; c=c if abs(c)>small else small; d=1/d; delta=d*c; h*=delta
        if abs(delta-1)<2e-15:return h
    raise ValueError("incomplete beta failed")

def ibeta(a,b,x):
    if x<=0:return 0.
    if x>=1:return 1.
    scale=math.exp(math.lgamma(a+b)-math.lgamma(a)-math.lgamma(b)+a*math.log(x)+b*math.log1p(-x))
    if x<(a+1)/(a+b+2):return scale*beta_cf(a,b,x)/a
    return 1-scale*beta_cf(b,a,1-x)/b

def ttail(t,df):
    return ibeta(df/2,.5,df/(df+t*t))

def tcrit(df):
    lo,hi=0.,8.
    for _ in range(60):
        mid=(lo+hi)/2
        if ttail(mid,df)>.05:lo=mid
        else:hi=mid
    return (lo+hi)/2

def inverse(a):
    n=len(a); aug=[list(row)+[float(i==j) for j in range(n)] for i,row in enumerate(a)]
    for j in range(n):
        k=max(range(j,n),key=lambda i:abs(aug[i][j]))
        if abs(aug[k][j])<1e-12:raise ValueError("singular information")
        aug[j],aug[k]=aug[k],aug[j]; scale=aug[j][j]; aug[j]=[x/scale for x in aug[j]]
        for i in range(n):
            if i!=j:
                f=aug[i][j];aug[i]=[x-f*y for x,y in zip(aug[i],aug[j])]
    return [r[n:] for r in aug]

def nb_terms(y, exposure, arm, pars):
    theta=math.exp(pars[2]); ll=0.;g=[0.,0.,0.];h=[[0.]*3 for _ in range(3)]
    for v,t,z in zip(y,exposure,arm):
        mu=t*math.exp(pars[z]);den=theta+mu
        ll+=math.lgamma(v+theta)-math.lgamma(theta)-math.lgamma(v+1)+theta*math.log(theta/den)+v*math.log(mu/den)
        d=sum(1/(theta+k) for k in range(v))+math.log(theta/den)+1-(theta+v)/den
        dd=-sum(1/(theta+k)**2 for k in range(v))+1/theta-1/den+(v-mu)/den**2
        g[z]+=theta*(v-mu)/den;g[2]+=theta*d
        h[z][z]-=theta*mu*(theta+v)/den**2
        cross=theta*mu*(v-mu)/den**2;h[z][2]+=cross;h[2][z]+=cross
        h[2][2]+=theta*d+theta*theta*dd
    return ll,g,h

def nb_profile(y,exposure,arm, cfg):
    groups=[[i for i,z in enumerate(arm) if z==g] for g in (0,1)]
    initial=[math.log(sum(y[i] for i in ids)/sum(exposure[i] for i in ids)) for ids in groups]
    def profile(q):
        theta=math.exp(q);eta=initial.copy()
        for z,ids in enumerate(groups):
            for _ in range(int(cfg["max_iterations"])):
                mus=[exposure[i]*math.exp(eta[z]) for i in ids]
                score=sum(theta*(y[i]-mu)/(theta+mu) for i,mu in zip(ids,mus))
                info=sum(theta*mu*(theta+y[i])/(theta+mu)**2 for i,mu in zip(ids,mus))
                step=score/info
                if abs(step)>2:step=math.copysign(2,step)
                eta[z]+=step
                if abs(step)<2e-13:break
            else:raise ValueError("profile nuisance did not converge")
        pars=eta+[q];ll,g,h=nb_terms(y,exposure,arm,pars)
        return ll,pars,g,h
    # Bracket the maximum, then solve the profile score rather than tuning to ll rounding.
    a,b=cfg["logtheta_lower"],cfg["logtheta_upper"];ratio=(math.sqrt(5)-1)/2
    x=b-ratio*(b-a);v=a+ratio*(b-a);fx=profile(x)[0];fv=profile(v)[0]
    for _ in range(38):
        if fx>fv:b,v,fv=v,x,fx;x=b-ratio*(b-a);fx=profile(x)[0]
        else:a,x,fx=x,v,fv;v=a+ratio*(b-a);fv=profile(v)[0]
    mid=(a+b)/2;a=max(cfg["logtheta_lower"],mid-.1);b=min(cfg["logtheta_upper"],mid+.1)
    if profile(a)[2][2]<=0 or profile(b)[2][2]>=0:raise ValueError("NB2 profile not interior/bracketed")
    for _ in range(50):
        q=(a+b)/2
        if profile(q)[2][2]>0:a=q
        else:b=q
    ll,pars,g,h=profile((a+b)/2)
    info=[[-x for x in row] for row in h]
    if info[0][0]<=0 or info[1][1]<=0 or info[2][2]-info[0][2]**2/info[0][0]-info[1][2]**2/info[1][1]<=0:
        raise ValueError("NB2 information not positive definite")
    cov=inverse(info);se=math.sqrt(cov[0][0]+cov[1][1]-2*cov[0][1])
    score=max(abs(x) for x in g)/len(y)
    if score>cfg["score_limit"]:raise ValueError("NB2 score not converged")
    return pars,ll,se,score

def load(root):
    def read(name):
        with (root/"data"/name).open() as f:return list(csv.DictReader(f))
    b=read("anchor_baseline.csv");r=read("anchor_registry.csv");p=read("anchor_participants.csv")
    cfg=settings(root)
    for rows in (b,r,p):
        if len({x["student_id"] for x in rows})!=len(rows):raise ValueError("duplicate IDs")
    bb={x["student_id"]:x for x in b};rr={x["student_id"]:x for x in r};pp={x["student_id"]:x for x in p}
    if set(bb)!=set(rr) or set(bb)!={x["student_id"] for x in p if x["responded_baseline"]=="1"}:raise ValueError("ID roster mismatch")
    if len(b)!=cfg["population_n"]:raise ValueError("population mismatch")
    ids=sorted(bb);college=[];arm=[];y=[];t=[]
    for sid in ids:
        x=bb[sid];z=rr[sid]
        if x["college_id"]!=pp[sid]["college_id"] or x["offer"] not in ("0","1"):raise ValueError("college/offer mismatch")
        try:v=int(z["visits_12"]);ex=float(z["months_enrolled"])
        except (ValueError,KeyError):raise ValueError("invalid count or exposure")
        if str(v)!=z["visits_12"] or v<0 or not math.isfinite(ex) or ex<=0:raise ValueError("invalid count or exposure")
        college.append(x["college_id"]);arm.append(int(x["offer"]));y.append(v);t.append(ex)
    if len(set(college))!=cfg["colleges_n"]:raise ValueError("college inventory")
    for c in set(college):
        if {arm[i] for i,v in enumerate(college) if v==c}!={0,1}:raise ValueError("empty college arm")
    if any(sum(v for v,z in zip(y,arm) if z==g)<=0 for g in (0,1)):raise ValueError("all-zero arm")
    return cfg,ids,college,arm,y,t,rr

def calculate(root):
    cfg,ids,college,z,y,t,raw=load(root);n=len(y);out={"n":n,"colleges":len(set(college))}
    groups=[[i for i,a in enumerate(z) if a==g] for g in (0,1)]
    means=[];variances=[];sums=[];times=[]
    for g,ii in enumerate(groups):
        s=sum(y[i] for i in ii);e=sum(t[i] for i in ii);m=s/len(ii);v=sum((y[i]-m)**2 for i in ii)/(len(ii)-1)
        means.append(m);variances.append(v);sums.append(s);times.append(e)
        out.update({f"arm{g}/n":len(ii),f"arm{g}/visits":s,f"arm{g}/months":e,f"arm{g}/mean":m,f"arm{g}/variance":v,f"arm{g}/rate":s/e})
    mean=sum(y)/n;out["descriptive/variance_mean"]=sum((v-mean)**2 for v in y)/(n-1)/mean
    out["descriptive/zero_fraction"]=y.count(0)/n
    out["descriptive/top_tenth_share"]=sum(sorted(y,reverse=True)[:math.ceil(n/10)])/sum(y)
    parts=[variances[g]/len(groups[g]) for g in (0,1)];wse=math.sqrt(sum(parts))
    df=sum(parts)**2/sum(parts[g]**2/(len(groups[g])-1) for g in (0,1));diff=means[1]-means[0];crit=tcrit(df)
    out.update({"welch/difference":diff,"welch/se":wse,"welch/df":df,"welch/p":ttail(diff/wse,df),"welch/lower":diff-crit*wse,"welch/upper":diff+crit*wse})
    colleges=[];design_diff=0.;design_var=0.
    for c in sorted(set(college)):
        ii=[i for i,v in enumerate(college) if v==c];cells=[[i for i in ii if z[i]==g] for g in (0,1)]
        m=[sum(y[i] for i in jj)/len(jj) for jj in cells]
        v=[sum((y[i]-m[g])**2 for i in cells[g])/(len(cells[g])-1) for g in (0,1)]
        w=len(ii)/n;design_diff+=w*(m[1]-m[0]);design_var+=w*w*sum(v[g]/len(cells[g]) for g in (0,1))
        colleges.append({"college_id":c,"n0":len(cells[0]),"n1":len(cells[1]),"sum0":sum(y[i] for i in cells[0]),"sum1":sum(y[i] for i in cells[1]),"difference":m[1]-m[0]})
    dse=math.sqrt(design_var);q=1.959963984540054
    out.update({"design/difference":design_diff,"design/neyman_se":dse,"design/normal_lower":design_diff-q*dse,"design/normal_upper":design_diff+q*dse})
    fitted={}
    for panel,exposure in [("count",[1.]*n),("rate",t)]:
        e=[sum(exposure[i] for i in ii) for ii in groups];rate=[sums[g]/e[g] for g in (0,1)]
        mu=[rate[z[i]]*exposure[i] for i in range(n)];fitted[panel]=mu
        logrr=math.log(rate[1]/rate[0]);pse=math.sqrt(1/sums[0]+1/sums[1])
        phi=sum((y[i]-mu[i])**2/mu[i] for i in range(n))/(n-2)
        hc=n/(n-2)*sum(sum((y[i]-mu[i])**2 for i in groups[g])/sums[g]**2 for g in (0,1))
        out[f"{panel}/poisson/logratio"]=logrr
        out[f"{panel}/poisson/ratio"]=math.exp(logrr)
        out[f"{panel}/poisson/loglik"]=sum(y[i]*math.log(mu[i])-mu[i]-math.lgamma(y[i]+1) for i in range(n))
        out[f"{panel}/pearson_dispersion"]=phi;out[f"{panel}/poisson/expected_zeros"]=sum(math.exp(-m) for m in mu)
        for method,se,quant,p in [("poisson",pse,q,math.erfc(abs(logrr/pse)/math.sqrt(2))),("quasi",pse*math.sqrt(phi),tcrit(n-2),ttail(logrr/(pse*math.sqrt(phi)),n-2)),("hc1",math.sqrt(hc),q,math.erfc(abs(logrr/math.sqrt(hc))/math.sqrt(2)))]:
            out.update({f"{panel}/{method}/se_logratio":se,f"{panel}/{method}/p":p,f"{panel}/{method}/lower":math.exp(logrr-quant*se),f"{panel}/{method}/upper":math.exp(logrr+quant*se)})
        pars,ll,se,score=nb_profile(y,exposure,z,cfg);beta=pars[1]-pars[0];theta=math.exp(pars[2])
        out.update({f"{panel}/nb2/eta0":pars[0],f"{panel}/nb2/eta1":pars[1],f"{panel}/nb2/theta":theta,f"{panel}/nb2/loglik":ll,f"{panel}/nb2/logratio":beta,f"{panel}/nb2/ratio":math.exp(beta),f"{panel}/nb2/se_logratio":se,f"{panel}/nb2/p":math.erfc(abs(beta/se)/math.sqrt(2)),f"{panel}/nb2/lower":math.exp(beta-q*se),f"{panel}/nb2/upper":math.exp(beta+q*se),f"{panel}/nb2/expected_zeros":sum((theta/(theta+exposure[i]*math.exp(pars[z[i]])))**theta for i in range(n))})
    extreme_count=extreme_rate=0;observed_rate=math.log((sums[1]/times[1])/(sums[0]/times[0]));draws=0
    cgroups=[([i for i,v in enumerate(college) if v==c],int(row["n1"])) for c,row in zip(sorted(set(college)),colleges)]
    with gzip.open(root/"primitives/unit01-assignments.csv.gz","rt") as f:
        reader=csv.DictReader(f)
        for d,row in enumerate(reader,1):
            a=row["assignment"]
            if row["draw_id"]!=str(d) or len(a)!=n or set(a)-{"0","1"}:raise ValueError("invalid assignment")
            stat=0.
            for ii,n1 in cgroups:
                if sum(a[i]=="1" for i in ii)!=n1:raise ValueError("assignment violates college totals")
                s1=sum(y[i] for i in ii if a[i]=="1");total=sum(y[i] for i in ii)
                stat+=len(ii)/n*(s1/n1-(total-s1)/(len(ii)-n1))
            s1=sum(y[i] for i in range(n) if a[i]=="1");e1=sum(t[i] for i in range(n) if a[i]=="1")
            if s1==0 or s1==sum(y):raise ValueError("undefined rate permutation statistic")
            rate_stat=math.log((s1/e1)/((sum(y)-s1)/(sum(t)-e1)))
            extreme_count+=abs(stat)>=abs(design_diff)-cfg["tie_tolerance"]
            extreme_rate+=abs(rate_stat)>=abs(observed_rate)-cfg["tie_tolerance"];draws=d
    if draws!=int(cfg["permutations"]):raise ValueError("assignment draw count mismatch")
    for name,k in [("count",extreme_count),("rate_joint",extreme_rate)]:
        out.update({f"permutation/{name}/extreme":k,f"permutation/{name}/draws":draws,f"permutation/{name}/p":(k+1)/(draws+1),f"permutation/{name}/mcse":math.sqrt((k/draws)*(1-k/draws)/draws)})
    toy=list(csv.DictReader((root/"model-specs/unit01-fixture.csv").read_text().splitlines()))
    ty=[int(r["visits"]) for r in toy];tx=[float(r["months"]) for r in toy];ta=[int(r["offer"]) for r in toy]
    tm=[sum(ty[i] for i in range(4) if ta[i]==g)/2 for g in (0,1)]
    tr=[sum(ty[i] for i in range(4) if ta[i]==g)/sum(tx[i] for i in range(4) if ta[i]==g) for g in (0,1)]
    stats=[sum(ty[i] for i in chosen)/2-sum(ty[i] for i in range(4) if i not in chosen)/2 for chosen in itertools.combinations(range(4),2)]
    out.update({"fixture/control_mean":tm[0],"fixture/offered_mean":tm[1],"fixture/mean_ratio":tm[1]/tm[0],"fixture/control_rate":tr[0],"fixture/offered_rate":tr[1],"fixture/rate_ratio":tr[1]/tr[0],"fixture/exact_permutation_p":sum(abs(s)>=abs(tm[1]-tm[0]) for s in stats)/len(stats)})
    files={name:list(csv.DictReader((root/"data"/name).read_text().splitlines())) for name in ["anchor_participants.csv","anchor_baseline.csv","anchor_registry.csv","anchor_followup.csv","anchor_observed_registry.csv"]}
    for name,rows in files.items():out["readiness/rows/"+name]=len(rows)
    for m in [0,3,6,12]:
        rows=files["anchor_baseline.csv"] if m==0 else [r for r in files["anchor_followup.csv"] if r["wave_month"]==str(m)]
        out["readiness/complete_wellbeing/"+str(m)]=sum(all(r["wb"+str(j)]!="" for j in range(1,6)) for r in rows)
        if m:out["readiness/followup_responded/"+str(m)]=sum(r["responded"]=="1" for r in rows)
    for g in [0,1]:
        out["readiness/randomized_unknown_by_arm/"+str(g)]=sum(r["student_id"] in set(ids) and r["offer"]==str(g) and r["outcome_known"]=="0" for r in files["anchor_observed_registry.csv"])
    people=[{"student_id":sid,"college_id":college[i],"offer":z[i],"visits_12":y[i],"months_enrolled":raw[sid]["months_enrolled"],"poisson_count_mu":fitted["count"][i],"poisson_rate_mu":fitted["rate"][i]} for i,sid in enumerate(ids)]
    return out,people,colleges

def write(path,result):
    out,people,colleges=result
    with path.open("w",newline="") as f:
        w=csv.writer(f);w.writerow(["key","value"]);w.writerows((k,format(float(v),".17g")) for k,v in sorted(out.items()))
    for suffix,rows in [("people",people),("colleges",colleges)]:
        with path.with_name(path.stem+"_"+suffix+".csv").open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader()
            for row in rows:w.writerow({k:format(v,".17g") if isinstance(v,float) else v for k,v in row.items()})

if __name__=="__main__":
    write(Path(sys.argv[2]),calculate(Path(sys.argv[1])));print("UNIT01_STDLIB_OK")
