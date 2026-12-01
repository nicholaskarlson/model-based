# Independent base-R handwritten count likelihoods, BFGS and analytic refinement.
Z<-1.959963984540054
models<-list(unadjusted=c('intercept','offer'),adjusted=c('intercept','offer','prior_centered','part_time','first_gen'),elasticity=c('intercept','offer','prior_centered','part_time','first_gen','log_exposure_12'))
need<-function(ok,msg)if(!isTRUE(ok))stop(msg,call.=FALSE)
rows<-function(path)read.csv(path,colClasses='character',check.names=FALSE,na.strings=NULL)
writeout<-function(path,x)write.table(x,path,sep=',',row.names=FALSE,col.names=TRUE,quote=FALSE,na='')
load_people<-function(root){
 rr<-lapply(c('anchor_baseline.csv','anchor_participants.csv','anchor_registry.csv'),function(n)rows(file.path(root,'data',n)))
 for(a in rr)need(!anyDuplicated(a$student_id)&&all(nzchar(a$student_id)),'duplicate/blank ID')
 b<-rr[[1]];p<-rr[[2]];g<-rr[[3]];need(setequal(b$student_id,g$student_id)&&setequal(b$student_id,p$student_id[p$responded_baseline=='1']),'respondent/ID join mismatch');b<-b[order(b$student_id),];p<-p[match(b$student_id,p$student_id),];g<-g[match(b$student_id,g$student_id),];need(all(b$college_id==p$college_id)&all(nzchar(b$college_id))&&all(b$offer %in% c('0','1'))&&all(p$part_time %in% c('0','1'))&&all(p$first_gen %in% c('0','1')),'invalid design/covariate join');x<-as.numeric(p$prior_grade);t<-as.numeric(g$months_enrolled);y<-as.numeric(g$visits_12);need(all(is.finite(x)&x>=0&x<=4)&all(is.finite(t)&t>0&t<=12)&all(is.finite(y)&y>=0&y==floor(y)&y<=10000),'invalid count/exposure/covariate');need(length(unique(b$college_id))==16&&length(unique(b$offer))==2,'sixteen colleges and both arms required');data.frame(student_id=b$student_id,college_id=b$college_id,offer=b$offer,part_time=p$part_time,first_gen=p$first_gen,prior_grade=p$prior_grade,months_enrolled=g$months_enrolled,visits_12=g$visits_12,stringsAsFactors=FALSE)
}
design<-function(p,model,z=NULL,t=NULL){
 if(is.null(z))z<-as.numeric(p$offer);if(is.null(t))t<-as.numeric(p$months_enrolled);z<-rep(z,length.out=nrow(p));t<-rep(t,length.out=nrow(p));X<-cbind(1,z)
 if(model!='unadjusted')X<-cbind(X,as.numeric(p$prior_grade)-3,as.numeric(p$part_time),as.numeric(p$first_gen))
 if(model=='elasticity')X<-cbind(X,log(t/12))
 X
}
validate<-function(X,y,t){need(is.matrix(X)&&nrow(X)==length(y)&&length(y)==length(t)&&nrow(X)>ncol(X)&&all(is.finite(X))&&all(is.finite(y)&y>=0&y==floor(y))&&all(is.finite(t)&t>0),'invalid count fit input');need(qr(X[y>0,,drop=FALSE],tol=1e-10)$rank==ncol(X),'finite mean certificate unavailable/rank')}
evaluate<-function(b,X,y,t,q=NULL){
 mu<-as.vector(t*exp(X%*%b));need(all(is.finite(mu)&mu>0),'invalid fitted means');k<-length(b)
 if(is.null(q)){S<-X*(y-mu);return(list(ll=sum(y*log(mu)-mu-lgamma(y+1)),g=as.vector(colSums(S)),H=crossprod(X,mu*X),mu=mu,S=S))}
 theta<-exp(q);den<-theta+mu;d1<-vapply(y,function(v)if(v==0)0 else sum(1/(theta+seq.int(0,v-1))),0.);d2<-vapply(y,function(v)if(v==0)0 else -sum(1/(theta+seq.int(0,v-1))^2),0.);d<-d1-log1p(mu/theta)+1-(theta+y)/den;dd<-d2+1/theta-1/den+(y-mu)/den^2;w<-theta*mu*(theta+y)/den^2;cross<-theta*mu*(y-mu)/den^2;H<-matrix(0,k+1,k+1);H[1:k,1:k]<-crossprod(X,w*X);H[1:k,k+1]<-H[k+1,1:k]<--as.vector(crossprod(X,cross));H[k+1,k+1]<--sum(theta*d+theta^2*dd);S<-cbind(X*(theta*(y-mu)/den),theta*d);increments<-vapply(y,function(v)if(v==0)0 else sum(log1p(seq.int(0,v-1)/theta)),0.);list(ll=sum(increments-lgamma(y+1)+y*log(mu)-(theta+y)*log1p(mu/theta)),g=as.vector(colSums(S)),H=H,mu=mu,S=S)
}
nuisance<-function(X,y,t,q=NULL,start=NULL){
 validate(X,y,t);k<-ncol(X);n<-length(y);if(is.null(start)){start<-rep(0,k);start[1]<-log(sum(y)/sum(t))}
 fn<-function(b){if(any(!is.finite(b))||max(abs(b))>=40)return(1e100);-evaluate(b,X,y,t,q)$ll/n};gr<-function(b){if(max(abs(b))>=40)return(rep(0,k));-evaluate(b,X,y,t,q)$g[1:k]/n}
 b<-optim(start,fn,gr,method='BFGS',control=list(maxit=120,reltol=1e-13))$par
 for(iter in 1:120){a<-evaluate(b,X,y,t,q);g<-a$g[1:k];if(max(abs(g))/n<1e-12)break;step<-solve(a$H[1:k,1:k,drop=FALSE],g);rate<-1;accepted<-FALSE
  for(h in 1:45){v<-b+rate*step;if(max(abs(v))<40&&evaluate(v,X,y,t,q)$ll>=a$ll-1e-11){accepted<-TRUE;break};rate<-rate/2};need(accepted,'mean line search exhausted');b<-v
 };need(max(abs(evaluate(b,X,y,t,q)$g[1:k]))/n<=1e-10,'mean iteration exhausted');as.vector(b)
}
finish<-function(b,X,y,t,q=NULL){
 validate(X,y,t);a<-evaluate(b,X,y,t,q);n<-length(y);k<-length(a$g);ev<-min(eigen(a$H,symmetric=TRUE,only.values=TRUE)$values);need(max(abs(a$g))/n<=1e-10&&ev>1e-10,'invalid final score/information');V<-solve(a$H);hc<-V%*%crossprod(a$S)%*%V*n/(n-k);need(all(diag(hc)>0),'nonpositive row covariance');variance<-if(is.null(q))a$mu else a$mu+a$mu^2/exp(q);phi<-sum((y-a$mu)^2/variance)/(n-k);need(phi>0,'zero conditional dispersion');list(b=if(is.null(q))b else c(b,q),model=V,hc1=hc,quasi=phi*V,phi=phi,ll=a$ll,score=max(abs(a$g))/n,info_min=ev,mu=a$mu,df=n-k,theta=if(is.null(q))'' else exp(q))
}
pois<-function(X,y,t)finish(nuisance(X,y,t),X,y,t)
profile_fit<-function(X,y,t,q){b<-nuisance(X,y,t,q);a<-evaluate(b,X,y,t,q);list(b=b,ll=a$ll,q_score=tail(a$g,1))}
nb<-function(X,y,t){
 validate(X,y,t);n<-length(y);k<-ncol(X);initial<-nuisance(X,y,t);solutions<-list()
 fn<-function(p){if(any(!is.finite(p))||abs(p[k+1])>=8||max(abs(p[1:k]))>=40)return(1e100);-evaluate(p[1:k],X,y,t,p[k+1])$ll/n}
 gr<-function(p){if(abs(p[k+1])>=8||max(abs(p[1:k]))>=40)return(rep(0,k+1));-evaluate(p[1:k],X,y,t,p[k+1])$g/n}
 for(q0 in c(-1,0,1)){p<-optim(c(initial,q0),fn,gr,method='BFGS',control=list(maxit=120,reltol=1e-13))$par
  for(iter in 1:120){a<-evaluate(p[1:k],X,y,t,p[k+1]);if(max(abs(a$g))/n<1e-12)break;ev<-min(eigen(a$H,symmetric=TRUE,only.values=TRUE)$values);step<-solve(a$H+diag(max(0,1e-6-ev),k+1),a$g);if(max(abs(step))>2)step<-step*2/max(abs(step));rate<-1;accepted<-FALSE
   for(h in 1:45){v<-p+rate*step;if(abs(v[k+1])<8&&max(abs(v[1:k]))<40&&evaluate(v[1:k],X,y,t,v[k+1])$ll>=a$ll-1e-11){accepted<-TRUE;break};rate<-rate/2};need(accepted,'NB boundary/line search exhausted');p<-v
  };need(abs(p[k+1])<7.999,'NB finite interior unavailable/Poisson boundary');solutions[[length(solutions)+1]]<-p
 }
 for(p in solutions[-1])need(all(abs(p-solutions[[1]])<=pmax(1e-9,1e-8*pmax(abs(p),abs(solutions[[1]])))),'NB start disagreement');p<-solutions[[1]];finish(p[1:k],X,y,t,p[k+1])
}
standardized<-function(b,V,X0,X1,critical){
 k<-ncol(X0);r0<-exp(as.vector(X0%*%b[1:k]));r1<-exp(as.vector(X1%*%b[1:k]));q0<-mean(r0);q1<-mean(r1);g0<-c(colMeans(X0*r0),rep(0,length(b)-k));g1<-c(colMeans(X1*r1),rep(0,length(b)-k));spec<-list(rate0=list(log(q0),g0/q0,'log'),rate1=list(log(q1),g1/q1,'log'),rd=list(q1-q0,g1-g0,'identity'),rr=list(log(q1/q0),g1/q1-g0/q0,'log'),count_diff12=list(12*(q1-q0),12*(g1-g0),'identity'));out<-list()
 for(name in names(spec)){a<-spec[[name]];variance<-as.numeric(t(a[[2]])%*%V%*%a[[2]]);need(variance>0&&is.finite(variance),'nonpositive delta variance');se<-sqrt(variance);fn<-if(a[[3]]=='log')exp else identity;out[[length(out)+1]]<-data.frame(quantity=name,scale=a[[3]],estimate=fn(a[[1]]),work_estimate=a[[1]],se_work=se,lower=fn(a[[1]]-critical*se),upper=fn(a[[1]]+critical*se))}
 list(rows=do.call(rbind,out),joint=c(rate0=q0,rate1=q1,cov_rates=as.numeric(t(g0)%*%V%*%g1),var_rate0=as.numeric(t(g0)%*%V%*%g0),var_rate1=as.numeric(t(g1)%*%V%*%g1)))
}
probabilities<-function(mu,theta=''){
 p<-if(identical(theta,''))exp(-mu) else exp(-theta*log1p(mu/theta));zero<-p;total<-p
 for(j in 1:5){p<-if(identical(theta,''))p*mu/j else p*(theta+j-1)*mu/(j*(theta+mu));total<-total+p};tail<-1-total;need(all(tail> -1e-12&tail<1+1e-12),'invalid tail probability');list(zero=zero,tail=pmax(0,pmin(1,tail)))
}
fixtures<-function(root){
 rr<-rows(file.path(root,'model-specs/unit06-fixtures.csv'));v<-list();audit<-list();path<-list()
 for(case in c('regular','elasticity','poisson_boundary')){a<-rr[rr$case==case,];y<-as.numeric(a$y);tt<-as.numeric(a$exposure);X<-if(case=='regular')cbind(1,as.numeric(a$offer)) else if(case=='elasticity')cbind(1,log(tt)) else matrix(1,4,1)
  if(case=='poisson_boundary'){b<-nuisance(X,y,tt);f<-list(b=b,ll=evaluate(b,X,y,tt)$ll);need(inherits(try(nb(X,y,tt),silent=TRUE),'try-error'),'Poisson boundary accepted finite NB');for(q in c(-4,-2,0,2,4,6,8))path[[length(path)+1]]<-data.frame(q=q,theta=exp(q),loglik=profile_fit(X,y,tt,q)$ll,poisson_supremum=-4);audit[[length(audit)+1]]<-data.frame(case=case,status='poisson_boundary',intercept=f$b[1],slope='',finite_theta='',loglik=f$ll);v[['fixture/boundary/poisson_loglik']]<-f$ll
  }else{f<-pois(X,y,tt);audit[[length(audit)+1]]<-data.frame(case=case,status='finite_poisson',intercept=f$b[1],slope=f$b[2],finite_theta='',loglik=f$ll);for(key in c('intercept','slope','loglik'))v[[paste('fixture',case,key,sep='/')]]<-if(key=='intercept')f$b[1] else if(key=='slope')f$b[2] else f$ll}
  if(case=='regular'){v[['fixture/regular/irr']]<-exp(f$b[2]);v[['fixture/regular/aggregate_rate0']]<-sum(y[1:2])/sum(tt[1:2]);v[['fixture/regular/mean_individual_rate0']]<-mean(y[1:2]/tt[1:2])}
 }
 h<-rows(file.path(root,'model-specs/unit06-hypothetical.csv'));w<-as.numeric(h$mass);m<-as.numeric(h$mu);need(all(w>0&m>0)&&abs(sum(w)-1)<1e-12,'invalid hypothetical law');hyp<-data.frame(stratum=as.numeric(h$stratum),mass=w,mu=m,pzero=exp(-m));mean<-sum(w*m);variance<-mean+sum(w*(m-mean)^2);v<-c(v,list('hypothetical/mean'=mean,'hypothetical/variance'=variance,'hypothetical/variance_mean_ratio'=variance/mean,'hypothetical/zero_share'=sum(w*exp(-m)),'hypothetical/poisson_at_mean_zero'=exp(-mean)));list(values=v,fixtures=do.call(rbind,audit),boundary=do.call(rbind,path),hypothetical=hyp)
}
main<-function(root,out){
 p<-load_people(root);y<-as.numeric(p$visits_12);tt<-as.numeric(p$months_enrolled);n<-length(y);avg<-mean(y);v<-list('roster/N'=n,'roster/colleges'=length(unique(p$college_id)),'raw/visits'=sum(y),'raw/months'=sum(tt),'raw/mean_count'=avg,'raw/sample_variance'=var(y),'raw/zero_share'=mean(y==0),'raw/variance_mean_ratio'=var(y)/avg);arms<-list();coeff<-list();covs<-list();std<-list();joint<-list();diagrows<-list();profiles<-list();fits<-list()
 for(arm in 0:1){ids<-which(as.numeric(p$offer)==arm);a<-data.frame(offer=arm,n=length(ids),visits=sum(y[ids]),months=sum(tt[ids]),mean_count=mean(y[ids]),aggregate_rate=sum(y[ids])/sum(tt[ids]),mean_individual_rate=mean(y[ids]/tt[ids]),zeros=sum(y[ids]==0));arms[[length(arms)+1]]<-a;for(key in names(a))v[[paste('arm',arm,key,sep='/')]]<-a[[key]]}
 v[['raw/count_difference']]<-arms[[2]]$mean_count-arms[[1]]$mean_count;v[['raw/rate_difference']]<-arms[[2]]$aggregate_rate-arms[[1]]$aggregate_rate;v[['raw/rate_ratio']]<-arms[[2]]$aggregate_rate/arms[[1]]$aggregate_rate
 namesfit<-c('poisson_unadjusted','poisson_adjusted','poisson_elasticity','nb_adjusted');modelnames<-c('unadjusted','adjusted','elasticity','adjusted')
 for(index in 1:4){name<-namesfit[index];model<-modelnames[index];isnb<-index==4;X<-design(p,model);f<-if(isnb)nb(X,y,tt) else pois(X,y,tt);fits[[name]]<-f;b<-f$b;terms<-c(models[[model]],if(isnb)'logtheta');k<-length(b)
  for(key in c('ll','phi','score','info_min','df'))v[[paste('model',name,key,sep='/')]]<-f[[key]]
  v[[paste('model',name,'parameters',sep='/')]]<-k;if(isnb)v[[paste('model',name,'theta',sep='/')]]<-f$theta
  probs<-probabilities(f$mu,f$theta);v[[paste('model',name,'expected_zeros',sep='/')]]<-sum(probs$zero);v[[paste('model',name,'expected_tail',sep='/')]]<-sum(probs$tail);p[[paste0(name,'_mu')]]<-f$mu;p[[paste0(name,'_residual')]]<-y-f$mu;p[[paste0(name,'_pzero')]]<-probs$zero;p[[paste0(name,'_ptail')]]<-probs$tail
  for(kind in if(isnb)c('model','hc1') else c('model','quasi','hc1')){V<-f[[kind]];critical<-if(kind=='quasi')qt(.975,f$df) else Z
   for(j in seq_len(k)){se<-sqrt(V[j,j]);coeff[[length(coeff)+1]]<-data.frame(model=name,kind=kind,term=terms[j],estimate=b[j],se=se,lower=b[j]-critical*se,upper=b[j]+critical*se)}
   for(i in seq_len(k))for(j in seq_len(k))covs[[length(covs)+1]]<-data.frame(model=name,kind=kind,row=terms[i],column=terms[j],value=V[i,j])
   se<-sqrt(V[2,2]);a<-c(log_irr=b[2],se=se,irr=exp(b[2]),lower=exp(b[2]-critical*se),upper=exp(b[2]+critical*se),p=if(kind=='quasi')2*pt(-abs(b[2]/se),f$df) else 2*pnorm(-abs(b[2]/se)))
   for(key in names(a))v[[paste('offer',name,kind,key,sep='/')]]<-a[[key]]
   ss<-standardized(b,V,design(p,model,0,12),design(p,model,1,12),critical)
   for(j in seq_len(nrow(ss$rows))){a<-ss$rows[j,];std[[length(std)+1]]<-cbind(data.frame(model=name,kind=kind,N=n),a);for(key in c('estimate','se_work','lower','upper'))v[[paste('standardized',name,kind,a$quantity,key,sep='/')]]<-a[[key]]}
   joint[[length(joint)+1]]<-cbind(data.frame(model=name,kind=kind),as.data.frame(as.list(ss$joint)))
  }
  for(group in 0:1)for(bin in 0:2){lo<-c(0,6,10)[bin+1];hi<-c(6,10,12)[bin+1];ids<-which(as.numeric(p$part_time)==group&tt>lo&tt<=hi);nn<-length(ids);zz<-sum(y[ids]==0);ta<-sum(y[ids]>=6);ez<-sum(probs$zero[ids]);et<-sum(probs$tail[ids]);diagrows[[length(diagrows)+1]]<-data.frame(model=name,part_time=group,bin=bin,lower_exposure=lo,upper_exposure=hi,n=nn,zeros=zz,expected_zeros=ez,tail=ta,expected_tail=et,observed_zero=if(nn)zz/nn else '',fitted_zero=if(nn)ez/nn else '',observed_tail=if(nn)ta/nn else '',fitted_tail=if(nn)et/nn else '',observed_mean=if(nn)mean(y[ids]) else '',fitted_mean=if(nn)mean(f$mu[ids]) else '',residual_mean=if(nn)mean(y[ids]-f$mu[ids]) else '')}
 }
 X<-design(p,'adjusted');f<-fits$nb_adjusted
 for(q in -8:8){pr<-profile_fit(X,y,tt,q);need(pr$ll<=f$ll+1e-7,'profile grid exceeds accepted NB fit');profiles[[length(profiles)+1]]<-cbind(data.frame(q=q,theta=exp(q),loglik=pr$ll,q_score=pr$q_score),as.data.frame(as.list(setNames(pr$b,models$adjusted))))}
 e<-fits$poisson_elasticity;se<-sqrt(tail(diag(e$hc1),1));extra<-tail(e$b,1);v<-c(v,list('diagnostic/exposure_extra'=extra,'diagnostic/exposure_total_elasticity'=1+extra,'diagnostic/exposure_lower'=1+extra-Z*se,'diagnostic/exposure_upper'=1+extra+Z*se,'diagnostic/exposure_hc1_p'=2*pnorm(-abs(extra/se)),'diagnostic/nb_vs_poisson_2ll'=2*(f$ll-fits$poisson_adjusted$ll)));a<-fixtures(root);v<-unlist(c(v,a$values));need(all(is.finite(v)),'nonfinite count output');dir.create(dirname(out),recursive=TRUE,showWarnings=FALSE);writeout(out,data.frame(key=sort(names(v)),value=v[sort(names(v))],row.names=NULL));tabs<-list(people=p,arms=do.call(rbind,arms),coefficients=do.call(rbind,coeff),covariance=do.call(rbind,covs),standardized=do.call(rbind,std),joint=do.call(rbind,joint),diagnostics=do.call(rbind,diagrows),profile=do.call(rbind,profiles),fixtures=a$fixtures,boundary=a$boundary,hypothetical=a$hypothetical);stem<-sub('\\.csv$','',out);for(name in names(tabs))writeout(paste0(stem,'_',name,'.csv'),tabs[[name]]);cat('UNIT06_ROUTE_OK keys=',length(v),' people=',n,'\n',sep='')
}
if(sys.nframe()==0)tryCatch({options(digits=17);args<-commandArgs(trailingOnly=TRUE);main(args[1],args[2])},error=function(e){cat('UNIT06_BASE_R_ERROR ',conditionMessage(e),'\n',sep='');quit(status=1)})
