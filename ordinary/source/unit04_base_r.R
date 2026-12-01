# Independent handwritten logistic objective, base nlm and analytic score refinement.
Z<-1.959963984540054
models<-list(unadjusted=c('intercept','offer'),adjusted=c('intercept','offer','prior_centered','part_time','first_gen'),interaction=c('intercept','offer','prior_centered','part_time','first_gen','offer_part_time'))
need<-function(ok,msg) if(!isTRUE(ok)) stop(msg,call.=FALSE)
rows<-function(path) read.csv(path,colClasses='character',check.names=FALSE,na.strings=NULL)
writeout<-function(path,rr) write.table(rr,path,sep=',',row.names=FALSE,col.names=TRUE,quote=FALSE,na='')
logistic<-function(t) {a<-exp(-abs(t));ifelse(t>=0,1/(1+a),a/(1+a))}
objective<-function(b,X,y) {
 eta<-as.vector(X%*%b);p<-logistic(eta);list(ll=sum(y*eta-pmax(eta,0)-log1p(exp(-abs(eta)))),score=as.vector(crossprod(X,y-p)),H=crossprod(X,(p*(1-p))*X),p=p)
}
certificate<-function(X,y) {
 u<-unique(as.data.frame(X));u<-u[do.call(order,u),,drop=FALSE];mixed<-logical(nrow(u))
 for(i in seq_len(nrow(u))) {mask<-rowSums(abs(sweep(X,2,as.numeric(u[i,]),'-')))==0;mixed[i]<-any(y[mask]==0)&&any(y[mask]==1)}
 rank<-if(any(mixed)) qr(as.matrix(u[mixed,,drop=FALSE]),tol=1e-10)$rank else 0L
 need(rank==ncol(X),'finite MLE certificate unavailable; separation/rank requires assessment');c(mixed=sum(mixed),rank=rank)
}
fit_binary<-function(X,y,start=0) {
 X<-as.matrix(X);n<-length(y);k<-ncol(X);need(nrow(X)==n&&n>k&&all(is.finite(X))&&all(y %in% c(0,1)),'invalid binary fit input');proof<-certificate(X,y)
 fn<-function(b) {a<-objective(b,X,y);f<--a$ll/n;attr(f,'gradient')<--a$score/n;f}
 raw<-nlm(fn,rep(start,k),gradtol=1e-10,steptol=1e-12,iterlim=120,print.level=0,check.analyticals=FALSE);b<-raw$estimate
 for(iteration in 1:120) {
  f<-objective(b,X,y)
  if(max(abs(f$score))/n<=1e-11) break
  need(min(eigen(f$H,symmetric=TRUE,only.values=TRUE)$values)>1e-10,'singular/nonpositive information');step<-as.vector(solve(f$H,f$score));rate<-1;accepted<-FALSE
  for(halving in 1:45) {trial<-b+rate*step;if(max(abs(trial))<=60&&objective(trial,X,y)$ll>=f$ll-1e-12){accepted<-TRUE;break};rate<-rate/2}
  need(accepted,'score refinement line search exhausted');b<-trial
 }
 f<-objective(b,X,y);ev<-min(eigen(f$H,symmetric=TRUE,only.values=TRUE)$values);need(max(abs(f$score))/n<=1e-11&&ev>1e-10&&max(abs(b))<60,'invalid/nonconverged logistic solution');V<-solve(f$H);S<-X*(y-f$p);hc<-V%*%crossprod(S)%*%V*n/(n-k);need(all(diag(hc)>0),'nonpositive covariance');list(beta=as.vector(b),model=V,hc1=hc,ll=f$ll,score=max(abs(f$score))/n,information_min=ev,p=f$p,mixed=proof[['mixed']],rank=proof[['rank']])
}
design<-function(z,x,p,g,model) {
 N<-max(length(z),length(x),length(p),length(g));z<-rep(z,length.out=N);x<-rep(x,length.out=N);p<-rep(p,length.out=N);g<-rep(g,length.out=N);X<-cbind(1,z)
 if(model!='unadjusted') X<-cbind(X,x,p,g)
 if(model=='interaction') X<-cbind(X,z*p)
 X
}
load_data<-function(root) {
 b<-rows(file.path(root,'data/anchor_baseline.csv'));p<-rows(file.path(root,'data/anchor_participants.csv'));o<-rows(file.path(root,'data/anchor_observed_registry.csv'))
 for(a in list(b,p,o)) need(!anyDuplicated(a$student_id)&&all(nzchar(a$student_id)),'duplicate/blank ID')
 need(setequal(b$student_id,p$student_id[p$responded_baseline=='1'])&&setequal(b$student_id,o$student_id[o$responded_baseline=='1'])&&setequal(p$student_id,o$student_id),'respondent/ID join mismatch')
 need(all(o$cohort=='anchor')&&all(o$offer %in% c('0','1'))&&all(o$responded_baseline %in% c('0','1'))&&all(o$outcome_known %in% c('0','1')),'invalid observation flag');t<-as.numeric(o$exit_month);need(all(is.finite(t)&t>0&t<=12&(o$exit_type!='none'|t==12)),'invalid endpoint horizon')
 policy<-(o$outcome_known=='0'&o$withdrawal_label==''&o$exit_type=='consent_withdrawn') | (o$outcome_known=='1'&o$withdrawal_label %in% c('0','1')&((o$exit_type=='withdrawal'&o$withdrawal_label=='1')|(o$exit_type %in% c('none','transfer')&o$withdrawal_label=='0')));need(all(policy),'contradictory canonical label')
 b<-b[order(b$student_id),];p<-p[match(b$student_id,p$student_id),];o<-o[match(b$student_id,o$student_id),];need(all(b$college_id==p$college_id)&all(nzchar(b$college_id))&all(b$offer==o$offer)&all(p$part_time %in% c('0','1'))&all(p$first_gen %in% c('0','1')),'design/covariate join mismatch');x<-as.numeric(p$prior_grade);need(all(is.finite(x)&x>=0&x<=4),'invalid prior grade');need(length(unique(b$college_id))==16,'sixteen colleges required')
 data.frame(student_id=b$student_id,college_id=b$college_id,offer=b$offer,part_time=p$part_time,first_gen=p$first_gen,prior_grade=p$prior_grade,outcome_known=o$outcome_known,withdrawal_label=o$withdrawal_label,included=as.integer(o$outcome_known=='1'),stringsAsFactors=FALSE)
}
standardized<-function(b,V,X0,X1) {
 need(nrow(X0)>0&&identical(dim(X0),dim(X1))&&all(is.finite(X0))&&all(is.finite(X1)),'invalid standardization population');p0<-logistic(as.vector(X0%*%b));p1<-logistic(as.vector(X1%*%b));q0<-mean(p0);q1<-mean(p1);g0<-colMeans(X0*(p0*(1-p0)));g1<-colMeans(X1*(p1*(1-p1)));need(q0>0&&q0<1&&q1>0&&q1<1,'boundary standardized risk')
 specs<-list(risk0=list(theta=log(q0/(1-q0)),grad=g0/(q0*(1-q0)),scale='logit'),risk1=list(theta=log(q1/(1-q1)),grad=g1/(q1*(1-q1)),scale='logit'),rd=list(theta=q1-q0,grad=g1-g0,scale='identity'),rr=list(theta=log(q1/q0),grad=g1/q1-g0/q0,scale='log'),marginal_or=list(theta=log(q1/(1-q1))-log(q0/(1-q0)),grad=g1/(q1*(1-q1))-g0/(q0*(1-q0)),scale='log'));rr<-list()
 for(name in names(specs)) {a<-specs[[name]];v<-as.numeric(t(a$grad)%*%V%*%a$grad);need(is.finite(v)&&v>0,'nonpositive delta variance');se<-sqrt(v);fun<-if(a$scale=='logit') logistic else if(a$scale=='log') exp else identity;rr[[length(rr)+1]]<-data.frame(quantity=name,scale=a$scale,estimate=fun(a$theta),work_estimate=a$theta,se_work=se,lower=fun(a$theta-Z*se),upper=fun(a$theta+Z*se))}
 list(rows=do.call(rbind,rr),joint=list(risk0=q0,risk1=q1,cov_risks=as.numeric(t(g0)%*%V%*%g1),var_risk0=as.numeric(t(g0)%*%V%*%g0),var_risk1=as.numeric(t(g1)%*%V%*%g1)))
}
fixtures<-function(root) {
 rr<-rows(file.path(root,'model-specs/unit04-fixtures.csv'));values<-list();audit<-list();path<-list()
 for(case in c('regular','complete','quasi')) {
  a<-rr[rr$case==case,];x<-as.numeric(a$x);y<-as.numeric(a$y);X<-cbind(1,x)
  if(case=='regular') {f<-fit_binary(X,y);b0<-f$beta[1];b1<-f$beta[2];ll<-f$ll;status<-'finite_mle';strict<-tied<-0;v<-list(intercept=b0,slope=b1,or=exp(b1),loglik=ll);for(key in names(v))values[[paste0('fixture/regular/',key)]]<-v[[key]]} else {
   margins<-(2*y-1)*x;need(min(margins)>=0&&max(margins)>0,'invalid separation direction');strict<-sum(margins>0);tied<-sum(margins==0);need((case=='complete'&&tied==0)||(case=='quasi'&&tied>0&&any(x==0&y==0)&&any(x==0&y==1)),'invalid separation class');status<-paste0(case,'_separation');b0<-b1<-'';ll<-if(case=='complete') 0 else -2*log(2);need(inherits(try(fit_binary(X,y),silent=TRUE),'try-error'),'separated fixture accepted finite MLE')
   for(slope in c(0,1,2,4,8,16,32,64))path[[length(path)+1]]<-data.frame(case=case,slope=slope,loglik=objective(c(0,slope),X,y)$ll,supremum=ll)
   for(key in c('strict','tied','supremum'))values[[paste0('fixture/',case,'/',key)]]<-switch(key,strict=strict,tied=tied,supremum=ll)
  }
  audit[[length(audit)+1]]<-data.frame(case=case,status=status,intercept=b0,slope=b1,strict=strict,tied=tied,loglik_or_supremum=ll,stringsAsFactors=FALSE)
 }
 rr<-rows(file.path(root,'model-specs/unit04-hypothetical.csv'));hyp<-list()
 for(i in seq_len(nrow(rr))) {a<-rr[i,];p<-as.numeric(a$risk_control);OR<-as.numeric(a$conditional_or);w<-as.numeric(a$mass);need(p>0&&p<1&&OR>0&&w>0,'invalid hypothetical law');p1<-exp(log(OR)+log(p))/(1-p+OR*p);hyp[[i]]<-data.frame(stratum=as.integer(a$stratum),mass=w,risk0=p,risk1=p1,conditional_or=OR,rd=p1-p,rr=p1/p)}
 hyp<-do.call(rbind,hyp);need(abs(sum(hyp$mass)-1)<1e-12,'invalid hypothetical masses');q0<-sum(hyp$mass*hyp$risk0);q1<-sum(hyp$mass*hyp$risk1);v<-list(risk0=q0,risk1=q1,rd=q1-q0,rr=q1/q0,marginal_or=q1/(1-q1)/(q0/(1-q0)),rd_interaction=hyp$rd[2]-hyp$rd[1]);for(key in names(v))values[[paste0('hypothetical/',key)]]<-v[[key]]
 list(values=values,fixtures=do.call(rbind,audit),separation=do.call(rbind,path),hypothetical=hyp)
}
main<-function(root,out) {
 people<-load_data(root);known<-which(people$included==1);z<-as.numeric(people$offer);x<-as.numeric(people$prior_grade)-3;pt<-as.numeric(people$part_time);fg<-as.numeric(people$first_gen);y<-as.numeric(people$withdrawal_label[known]);n<-length(y);values<-list('roster/N'=nrow(people),'roster/known'=n,'roster/unknown'=nrow(people)-n);arms<-list();co<-list();covs<-list();std<-list();curves<-list();cal<-list();cert<-list();fits<-list()
 for(arm in 0:1) {N<-sum(z==arm);nn<-sum(z[known]==arm);w<-sum(people$offer==as.character(arm)&people$withdrawal_label=='1');u<-N-nn;r<-data.frame(offer=arm,N=N,known=nn,w=w,unknown=u,known_risk=w/nn,bound_lower=w/N,bound_upper=(w+u)/N);arms[[arm+1]]<-r;for(key in names(r))values[[paste0('arm/',arm,'/',key)]]<-r[[key]]}
 values[['raw/known_rd']]<-arms[[2]]$known_risk-arms[[1]]$known_risk;values[['raw/rd_bound_lower']]<-arms[[2]]$bound_lower-arms[[1]]$bound_upper;values[['raw/rd_bound_upper']]<-arms[[2]]$bound_upper-arms[[1]]$bound_lower
 for(model in names(models)) {
  X<-design(z,x,pt,fg,model);XX<-X[known,,drop=FALSE];f<-fit_binary(XX,y);b<-f$beta;k<-length(b);fits[[model]]<-f
  for(start in c(.5,-.5)){second<-fit_binary(XX,y,start)$beta;need(all(abs(b-second)<=pmax(1e-9,1e-8*pmax(abs(b),abs(second)))),'multiple-start disagreement')}
  v<-list(n=n,k=k,loglik=f$ll,deviance=-2*f$ll,score_residual=f$score,information_min=f$information_min,mixed_profiles=f$mixed,certificate_rank=f$rank,min_probability=min(f$p),max_probability=max(f$p));for(key in names(v))values[[paste0('model/',model,'/',key)]]<-v[[key]]
  uniqueX<-unique(as.data.frame(XX));uniqueX<-uniqueX[do.call(order,uniqueX),,drop=FALSE]
  for(j in seq_len(nrow(uniqueX))) {a<-as.numeric(uniqueX[j,]);mask<-rowSums(abs(sweep(XX,2,a,'-')))==0;w<-sum(y[mask]);nn<-sum(mask);if(w>0&&w<nn)cert[[length(cert)+1]]<-data.frame(model=model,profile=j-1,x_values=paste(sprintf('%.17g',a),collapse=';'),known=nn,w=w)}
  for(j in seq_len(k)){term<-models[[model]][j];r<-data.frame(model=model,term=term,estimate=b[j],se_model=sqrt(f$model[j,j]),se_hc1=sqrt(f$hc1[j,j]));co[[length(co)+1]]<-r;for(key in c('estimate','se_model','se_hc1'))values[[paste('coefficient',model,term,key,sep='/')]]<-r[[key]]}
  for(kind in c('model','hc1')) {
   V<-f[[kind]]
   for(i in seq_len(k))for(j in seq_len(k))covs[[length(covs)+1]]<-data.frame(model=model,kind=kind,row=models[[model]][i],column=models[[model]][j],value=V[i,j])
   pops<-list(all=seq_len(nrow(people)),full_time=which(pt==0),part_time=which(pt==1))
   for(pop in names(pops)){ids<-pops[[pop]];X0<-design(0,x[ids],pt[ids],fg[ids],model);X1<-design(1,x[ids],pt[ids],fg[ids],model);ss<-standardized(b,V,X0,X1)
    for(i in seq_len(nrow(ss$rows))){row<-ss$rows[i,];std[[length(std)+1]]<-cbind(data.frame(model=model,population=pop,kind=kind,N=length(ids)),row);for(key in c('estimate','se_work','lower','upper'))values[[paste('standardized',model,pop,kind,row$quantity,key,sep='/')]]<-row[[key]]}
    for(key in names(ss$joint))values[[paste('joint',model,pop,kind,key,sep='/')]]<-ss$joint[[key]]
   }
   for(group in 0:1){a<-rep(0,k);a[2]<-1;if(model=='interaction')a[6]<-group;est<-sum(a*b);se<-sqrt(as.numeric(t(a)%*%V%*%a));v<-list(log_or=est,se=se,or=exp(est),lower=exp(est-Z*se),upper=exp(est+Z*se));for(key in names(v))values[[paste('conditional',model,group,kind,key,sep='/')]]<-v[[key]]}
  }
  for(group in 0:1)for(j in 0:40){prior<-2+.05*j;p0<-as.numeric(logistic(design(0,prior-3,group,0,model)%*%b));p1<-as.numeric(logistic(design(1,prior-3,group,0,model)%*%b));curves[[length(curves)+1]]<-data.frame(model=model,part_time=group,first_gen=0,index=j,prior_grade=prior,risk0=p0,risk1=p1,rd=p1-p0,rr=p1/p0,conditional_or=p1/(1-p1)/(p0/(1-p0)))}
  for(ib in 0:2){lo<-c(0,.1,.2)[ib+1];hi<-c(.1,.2,1.0000001)[ib+1];mask<-f$p>=lo&f$p<hi;nn<-sum(mask);w<-sum(y[mask]);expected<-sum(f$p[mask]);cal[[length(cal)+1]]<-data.frame(model=model,bin=ib,n=nn,events=w,expected=expected,observed_risk=if(nn>0) w/nn else '',predicted_risk=if(nn>0) expected/nn else '',stringsAsFactors=FALSE)}
  pp<-logistic(as.vector(X%*%b));res<-rep('',nrow(people));res[known]<-sprintf('%.17g',y-pp[known]);people[[paste0(model,'_fitted')]]<-sprintf('%.17g',pp);people[[paste0(model,'_residual')]]<-res;people[[paste0(model,'_p0')]]<-sprintf('%.17g',logistic(as.vector(design(0,x,pt,fg,model)%*%b)));people[[paste0(model,'_p1')]]<-sprintf('%.17g',logistic(as.vector(design(1,x,pt,fg,model)%*%b)))
 }
 lr<-2*(fits$interaction$ll-fits$adjusted$ll);need(lr>=-1e-9,'nested likelihood decreased');lr<-max(0,lr);f<-fits$interaction;wald<-f$beta[6]^2/f$hc1[6,6];values[['diagnostic/interaction_lr']]<-lr;values[['diagnostic/interaction_lr_p']]<-2*pnorm(-sqrt(lr));values[['diagnostic/interaction_hc1_wald']]<-wald;values[['diagnostic/interaction_hc1_p']]<-2*pnorm(-sqrt(wald));h<-fixtures(root);values<-c(values,h$values);v<-unlist(values);need(all(is.finite(v)),'nonfinite binary output');dir.create(dirname(out),recursive=TRUE,showWarnings=FALSE);writeout(out,data.frame(key=sort(names(v)),value=v[sort(names(v))],row.names=NULL));tabs<-list(people=people,arms=do.call(rbind,arms),coefficients=do.call(rbind,co),covariance=do.call(rbind,covs),standardized=do.call(rbind,std),curves=do.call(rbind,curves),calibration=do.call(rbind,cal),certificate=do.call(rbind,cert),fixtures=h$fixtures,separation=h$separation,hypothetical=h$hypothetical);stem<-sub('\\.csv$','',out);for(name in names(tabs))writeout(paste0(stem,'_',name,'.csv'),tabs[[name]]);cat('UNIT04_BASE_R_OK keys=',length(v),' people=',nrow(people),'\n',sep='')
}
if(sys.nframe()==0)tryCatch({options(digits=17);args<-commandArgs(trailingOnly=TRUE);main(args[1],args[2])},error=function(e){cat('UNIT04_BASE_R_ERROR ',conditionMessage(e),'\n',sep='');quit(status=1)})
