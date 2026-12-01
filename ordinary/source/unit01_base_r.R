# Base R only. Independent likelihood, optimizer and reconstruction from raw CSVs.
a <- commandArgs(trailingOnly=TRUE); root <- a[1]; outpath <- a[2]
readraw <- function(n) read.csv(file.path(root,"data",n),colClasses="character",na.strings=NULL,check.names=FALSE)
settings <- read.csv(file.path(root,"model-specs","unit01-settings.csv"),stringsAsFactors=FALSE)
cfg <- setNames(as.numeric(settings$value),settings$key)
b <- readraw("anchor_baseline.csv"); r <- readraw("anchor_registry.csv"); p <- readraw("anchor_participants.csv")
stopifnot(!anyDuplicated(b$student_id),!anyDuplicated(r$student_id),!anyDuplicated(p$student_id),
          setequal(b$student_id,r$student_id),setequal(b$student_id,p$student_id[p$responded_baseline=="1"]))
b <- b[order(b$student_id),];r <- r[match(b$student_id,r$student_id),];pp <- p[match(b$student_id,p$student_id),]
stopifnot(all(b$college_id==pp$college_id),all(b$offer %in% c("0","1")))
n <- nrow(b);id <- b$student_id;college <- b$college_id;z <- as.integer(b$offer);y <- as.numeric(r$visits_12);tt <- as.numeric(r$months_enrolled)
stopifnot(n==cfg["population_n"],all(is.finite(y)),all(y>=0),all(y==floor(y)),all(as.character(y)==r$visits_12),
          all(is.finite(tt)),all(tt>0),length(unique(college))==cfg["colleges_n"])
groups <- lapply(0:1,function(g)which(z==g));ns <- vapply(groups,length,integer(1))
sy <- vapply(groups,function(i)sum(y[i]),numeric(1));st <- vapply(groups,function(i)sum(tt[i]),numeric(1))
stopifnot(all(sy>0));means <- sy/ns;vars <- vapply(groups,function(i)var(y[i]),numeric(1))
v <- c(n=n,colleges=length(unique(college)))
for(g in 0:1){
  xx <- c(n=ns[g+1],visits=sy[g+1],months=st[g+1],mean=means[g+1],variance=vars[g+1],rate=sy[g+1]/st[g+1])
  names(xx)<-paste0("arm",g,"/",names(xx));v<-c(v,xx)
}
v["descriptive/variance_mean"]<-var(y)/mean(y)
v["descriptive/zero_fraction"]<-mean(y==0)
v["descriptive/top_tenth_share"]<-sum(sort(y,decreasing=TRUE)[seq_len(ceiling(n/10))])/sum(y)
welch <- t.test(y[z==1],y[z==0],var.equal=FALSE,conf.level=.95)
v <- c(v,setNames(c(diff=means[2]-means[1],se=unname(welch$stderr),df=unname(welch$parameter),
                    p=welch$p.value,lower=welch$conf.int[1],upper=welch$conf.int[2]),
                  c("welch/difference","welch/se","welch/df","welch/p","welch/lower","welch/upper")))
cc<-sort(unique(college));cr<-list();dd<-0;vv<-0;cgroups<-list()
for(j in seq_along(cc)){
  ii<-which(college==cc[j]);i0<-ii[z[ii]==0];i1<-ii[z[ii]==1]
  stopifnot(length(i0)>1,length(i1)>1)
  delta<-mean(y[i1])-mean(y[i0]);w<-length(ii)/n;dd<-dd+w*delta
  vv<-vv+w*w*(var(y[i1])/length(i1)+var(y[i0])/length(i0))
  cr[[j]]<-data.frame(college_id=cc[j],n0=length(i0),n1=length(i1),sum0=sum(y[i0]),sum1=sum(y[i1]),difference=delta)
  cgroups[[j]]<-list(ix=ii,n1=length(i1))
}
colleges<-do.call(rbind,cr);q<-qnorm(.975);se<-sqrt(vv)
v["design/difference"]<-dd;v["design/neyman_se"]<-se;v["design/normal_lower"]<-dd-q*se;v["design/normal_upper"]<-dd+q*se

nb_eval <- function(par,exposure){
  theta<-exp(par[3]);mu<-exposure*exp(par[z+1]);den<-theta+mu
  ll<-sum(lgamma(y+theta)-lgamma(theta)-lgamma(y+1)+theta*log(theta/den)+y*log(mu/den))
  d<-digamma(y+theta)-digamma(theta)+log(theta/den)+1-(theta+y)/den
  d2<-trigamma(y+theta)-trigamma(theta)+1/theta-1/den+(y-mu)/den^2
  scoreeta<-theta*(y-mu)/den;h<-theta*mu*(theta+y)/den^2;cross<-theta*mu*(y-mu)/den^2
  grad<-c(sum(scoreeta[z==0]),sum(scoreeta[z==1]),sum(theta*d))
  info<-diag(c(sum(h[z==0]),sum(h[z==1]),-sum(theta*d+theta^2*d2)))
  info[1,3]<-info[3,1]<--sum(cross[z==0]);info[2,3]<-info[3,2]<--sum(cross[z==1])
  list(ll=ll,grad=grad,info=info)
}
nb_fit <- function(exposure){
  init<-vapply(groups,function(i)log(sum(y[i])/sum(exposure[i])),numeric(1));sol<-list()
  for(start in c(-1,0,1)){
    f<-function(par){
      if(any(!is.finite(par))||par[3]<=cfg["logtheta_lower"]||par[3]>=cfg["logtheta_upper"])return(1e100)
      -nb_eval(par,exposure)$ll
    }
    gr<-function(par)-nb_eval(par,exposure)$grad
    fit<-optim(c(init,start),f,gr,method="BFGS",control=list(maxit=cfg["max_iterations"],reltol=1e-12))
    stopifnot(fit$convergence==0);par<-fit$par
    for(k in 1:20){
      x<-nb_eval(par,exposure)
      stopifnot(min(eigen(x$info,symmetric=TRUE,only.values=TRUE)$values)>0)
      step<-as.vector(solve(x$info,x$grad));par<-par+step
      if(max(abs(step))<1e-12)break
    }
    x<-nb_eval(par,exposure);stopifnot(max(abs(x$grad))/n<cfg["score_limit"],
       par[3]>cfg["logtheta_lower"]+1e-5,par[3]<cfg["logtheta_upper"]-1e-5,
       min(eigen(x$info,symmetric=TRUE,only.values=TRUE)$values)>0)
    cov<-solve(x$info);se<-sqrt(cov[1,1]+cov[2,2]-2*cov[1,2])
    sol[[length(sol)+1]]<-list(par=par,ll=x$ll,se=se)
  }
  stopifnot(max(abs(sol[[1]]$par-sol[[2]]$par))<1e-7,max(abs(sol[[1]]$par-sol[[3]]$par))<1e-7)
  sol[[1]]
}
fits<-list()
for(panel in c("count","rate")){
  exposure<-if(panel=="count")rep(1,n) else tt
  # stats glm supplies an independent Poisson IRLS calculation, not a shared Python solver.
  fit<-glm(y~z+offset(log(exposure)),family=poisson(),control=glm.control(epsilon=1e-12,maxit=100))
  stopifnot(fit$converged,all(is.finite(coef(fit))))
  mu<-fitted(fit);fits[[panel]]<-mu;beta<-unname(coef(fit)[2]);pse<-sqrt(vcov(fit)[2,2])
  # Recompute Fisher information at the converged means rather than the previous IRLS iterate.
  pse<-sqrt(1/sum(mu[z==0])+1/sum(mu[z==1]))
  phi<-sum((y-mu)^2/mu)/(n-2)
  hc<-n/(n-2)*sum(vapply(1:2,function(g)sum((y[groups[[g]]]-mu[groups[[g]]])^2)/sy[g]^2,numeric(1)))
  v[paste0(panel,"/poisson/logratio")]<-beta;v[paste0(panel,"/poisson/ratio")]<-exp(beta)
  v[paste0(panel,"/poisson/loglik")]<-sum(dpois(y,mu,log=TRUE))
  v[paste0(panel,"/pearson_dispersion")]<-phi;v[paste0(panel,"/poisson/expected_zeros")]<-sum(dpois(0,mu))
  for(method in c("poisson","quasi","hc1")){
    s<-switch(method,poisson=pse,quasi=pse*sqrt(phi),hc1=sqrt(hc))
    crit<-if(method=="quasi")qt(.975,n-2) else q
    pv<-if(method=="quasi")2*pt(-abs(beta/s),n-2) else 2*pnorm(-abs(beta/s))
    x<-c(se_logratio=s,p=pv,lower=exp(beta-crit*s),upper=exp(beta+crit*s))
    names(x)<-paste0(panel,"/",method,"/",names(x));v<-c(v,x)
  }
  nf<-nb_fit(exposure);pars<-nf$par;theta<-exp(pars[3]);beta<-pars[2]-pars[1];s<-nf$se;nbmu<-exposure*exp(pars[z+1])
  x<-c(eta0=pars[1],eta1=pars[2],theta=theta,loglik=nf$ll,logratio=beta,ratio=exp(beta),se_logratio=s,
       p=2*pnorm(-abs(beta/s)),lower=exp(beta-q*s),upper=exp(beta+q*s),expected_zeros=sum((theta/(theta+nbmu))^theta))
  names(x)<-paste0(panel,"/nb2/",names(x));v<-c(v,x)
}
con<-gzfile(file.path(root,"primitives","unit01-assignments.csv.gz"),"rt")
stopifnot(readLines(con,n=1)=="draw_id,assignment")
draws<-0;extreme<-c(0,0);observed_rate<-log((sy[2]/st[2])/(sy[1]/st[1]))
repeat{
  lines<-readLines(con,n=500);if(length(lines)==0)break
  parts<-strsplit(lines,",",fixed=TRUE);numbers<-vapply(parts,function(x)as.integer(x[1]),integer(1))
  stopifnot(identical(numbers,as.integer(draws+seq_along(lines))))
  masks<-vapply(parts,function(x)x[2],character(1));stopifnot(all(nchar(masks)==n))
  chars<-unlist(strsplit(masks,"",fixed=TRUE),use.names=FALSE);stopifnot(all(chars %in% c("0","1")))
  mat<-matrix(as.numeric(chars),nrow=length(lines),byrow=TRUE);stat<-numeric(nrow(mat))
  for(group in cgroups){
    ix<-group$ix;n1<-group$n1;stopifnot(all(rowSums(mat[,ix,drop=FALSE])==n1))
    s1<-as.vector(mat[,ix,drop=FALSE]%*%y[ix])
    stat<-stat+length(ix)/n*(s1/n1-(sum(y[ix])-s1)/(length(ix)-n1))
  }
  s1<-as.vector(mat%*%y);e1<-as.vector(mat%*%tt);stopifnot(all(s1>0),all(s1<sum(y)))
  rate_stat<-log((s1/e1)/((sum(y)-s1)/(sum(tt)-e1)))
  extreme<-extreme+c(sum(abs(stat)>=abs(dd)-cfg["tie_tolerance"]),sum(abs(rate_stat)>=abs(observed_rate)-cfg["tie_tolerance"]))
  draws<-draws+length(lines)
}
close(con);stopifnot(draws==cfg["permutations"])
for(j in 1:2){
  label<-c("count","rate_joint")[j];k<-extreme[j]
  x<-c(extreme=k,draws=draws,p=(k+1)/(draws+1),mcse=sqrt((k/draws)*(1-k/draws)/draws))
  names(x)<-paste0("permutation/",label,"/",names(x));v<-c(v,x)
}
toy<-read.csv(file.path(root,"model-specs","unit01-fixture.csv"),stringsAsFactors=FALSE)
tm<-tapply(toy$visits,toy$offer,mean);tr<-tapply(toy$visits,toy$offer,sum)/tapply(toy$months,toy$offer,sum)
stats<-combn(1:4,2,FUN=function(i)mean(toy$visits[i])-mean(toy$visits[-i]))
v["fixture/control_mean"]<-tm[1];v["fixture/offered_mean"]<-tm[2];v["fixture/mean_ratio"]<-tm[2]/tm[1]
v["fixture/control_rate"]<-tr[1];v["fixture/offered_rate"]<-tr[2];v["fixture/rate_ratio"]<-tr[2]/tr[1]
v["fixture/exact_permutation_p"]<-mean(abs(stats)>=abs(tm[2]-tm[1]))
rawfiles<-lapply(c("anchor_participants.csv","anchor_baseline.csv","anchor_registry.csv","anchor_followup.csv","anchor_observed_registry.csv"),readraw)
names(rawfiles)<-c("anchor_participants.csv","anchor_baseline.csv","anchor_registry.csv","anchor_followup.csv","anchor_observed_registry.csv")
for(name in names(rawfiles))v[paste0("readiness/rows/",name)]<-nrow(rawfiles[[name]])
for(m in c(0,3,6,12)){
 rows<-if(m==0)rawfiles[["anchor_baseline.csv"]] else rawfiles[["anchor_followup.csv"]][rawfiles[["anchor_followup.csv"]]$wave_month==as.character(m),]
 v[paste0("readiness/complete_wellbeing/",m)]<-sum(rowSums(rows[,paste0("wb",1:5)]!="")==5)
 if(m>0)v[paste0("readiness/followup_responded/",m)]<-sum(rows$responded=="1")
}
obs<-rawfiles[["anchor_observed_registry.csv"]]
for(g in 0:1)v[paste0("readiness/randomized_unknown_by_arm/",g)]<-sum(obs$student_id %in% id & obs$offer==as.character(g) & obs$outcome_known=="0")
stopifnot(!anyDuplicated(names(v)),all(is.finite(v)));v<-v[order(names(v))]
writeLines(c("key,value",paste(names(v),sprintf("%.17g",v),sep=",")),outpath)
people<-data.frame(student_id=id,college_id=college,offer=z,visits_12=y,months_enrolled=r$months_enrolled,
                   poisson_count_mu=fits$count,poisson_rate_mu=fits$rate)
write_precise<-function(d,path){
  for(k in seq_along(d))if(is.numeric(d[[k]]))d[[k]]<-sprintf("%.17g",d[[k]])
  write.table(d,path,sep=",",row.names=FALSE,col.names=TRUE,quote=FALSE)
}
write_precise(people,sub("\\.csv$","_people.csv",outpath));write_precise(colleges,sub("\\.csv$","_colleges.csv",outpath))
cat("UNIT01_BASE_R_OK\n")
