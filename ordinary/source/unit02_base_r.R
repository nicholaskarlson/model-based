# Independent base-R likelihood, root inversion, bounded profiling and enumeration.
options(digits=17)
Z<-1.959963984540054;CUT<-3.841458820694124
need<-function(x,m){if(!isTRUE(x))stop(m,call.=FALSE)}
lik<-function(w,n,p){
 need(length(p)==1&&is.finite(p)&&n>0&&w>=0&&w<=n&&w==floor(w)&&n==floor(n)&&p>=0&&p<=1,'invalid binomial input')
 if(p==0)return(if(w==0)0 else -Inf)
 if(p==1)return(if(w==n)0 else -Inf)
 w*log(p)+(n-w)*log1p(-p)
}
sc<-function(w,n,p){need(p>0&&p<1,'score needs interior p');w/p-(n-w)/(1-p)}
inf<-function(w,n,p)w/p^2+(n-w)/(1-p)^2
interval<-function(w,n){
 ph<-w/n;peak<-lik(w,n,ph);se<-sqrt(ph*(1-ph)/n)
 poly<-function(p)n*(p-ph)^2-CUT*p*(1-p)
 slo<-if(w==0)0 else if(w==n)n/(n+CUT) else uniroot(poly,c(0,ph),tol=1e-13)$root
 shi<-if(w==n)1 else if(w==0)CUT/(n+CUT) else uniroot(poly,c(ph,1),tol=1e-13)$root
 loss<-function(p)2*(peak-lik(w,n,p))-CUT
 if(w==0){lo<-0;hi<--expm1(-CUT/(2*n))}else if(w==n){lo<-exp(-CUT/(2*n));hi<-1}else{
  lo<-uniroot(loss,c(0,ph),tol=1e-13)$root;hi<-uniroot(loss,c(ph,1),tol=1e-13)$root
 }
 c(n=n,w=w,p=ph,se=se,interior=as.integer(w>0&&w<n),loglik=peak,wald_lower=ph-Z*se,wald_upper=ph+Z*se,score_lower=slo,score_upper=shi,lr_lower=lo,lr_upper=hi,score_at_null=sc(w,n,.1),information_at_null=inf(w,n,.1),score_stat=(w-.1*n)^2/(.09*n),lr_stat=2*(peak-lik(w,n,.1)))
}
profile<-function(w0,n0,w1,n1,d){
 need(w0>0&&w0<n0&&w1>0&&w1<n1&&d>-1&&d<1,'profile needs interior groups and feasible difference')
 lo<-max(0,-d);hi<-min(1,1-d)
 objective<-function(p)lik(w0,n0,p)+lik(w1,n1,p+d)
 p<-optimize(objective,c(lo,hi),maximum=TRUE,tol=1e-12)$maximum
 for(i in seq_len(100)){
  g<-sc(w0,n0,p)+sc(w1,n1,p+d);h<-inf(w0,n0,p)+inf(w1,n1,p+d)
  if(abs(g)/(n0+n1)<1e-13)break
  if(g>0)lo<-p else hi<-p
  candidate<-p+g/h;p<-if(candidate>lo&&candidate<hi)candidate else (lo+hi)/2
 }
 need(h>0&&abs(g)/(n0+n1)<1e-10,'profile score/information failure')
 c(loglik=objective(p),p0=p,score=g)
}
profile_result<-function(w0,n0,w1,n1){
 d<-w1/n1-w0/n0;peak<-lik(w0,n0,w0/n0)+lik(w1,n1,w1/n1)
 loss<-function(x){if(abs(x)==1)return(Inf);2*(peak-profile(w0,n0,w1,n1,x)[['loglik']])-CUT}
 lo<-uniroot(loss,c(-1,d),tol=1e-12)$root;hi<-uniroot(loss,c(d,1),tol=1e-12)$root
 se<-sqrt(w0/n0*(1-w0/n0)/n0+w1/n1*(1-w1/n1)/n1)
 summary<-c(difference=d,loglik=peak,se=se,wald_lower=d-Z*se,wald_upper=d+Z*se,lr_lower=lo,lr_upper=hi)
 grid<-lapply(0:80,function(i){x<-(i-40)/100;v<-profile(w0,n0,w1,n1,x);q<-w0/n0+x;valid<-q>0&&q<1
  data.frame(delta=x,nuisance_p0=unname(v['p0']),p1=unname(v['p0'])+x,loglik=unname(v['loglik']),lr=2*(peak-unname(v['loglik'])),score_residual=unname(v['score']),plugin_valid=as.integer(valid),plugin_lr=if(valid)2*(peak-lik(w0,n0,w0/n0)-lik(w1,n1,q)) else NA_real_)
 })
 list(summary=summary,grid=do.call(rbind,grid))
}
read_chars<-function(p)read.csv(p,colClasses='character',na.strings=character(0),check.names=FALSE)
inputs<-function(root){
 settings<-read_chars(file.path(root,'model-specs/unit02-settings.csv'));s<-setNames(as.numeric(settings$value),settings$key)
 need(length(s)==5&&!anyDuplicated(settings$key)&&identical(unname(s[c('z','cutoff','null_probability','profile_points','root_iterations')]),c(Z,CUT,.1,81,80)),'changed likelihood settings')
 b<-read_chars(file.path(root,'data/anchor_baseline.csv'));o<-read_chars(file.path(root,'data/anchor_observed_registry.csv'))
 need(!anyDuplicated(b$student_id)&&!anyDuplicated(o$student_id)&&all(nzchar(c(b$student_id,o$student_id))),'duplicate/blank ID')
 need(setequal(b$student_id,o$student_id[o$responded_baseline=='1']),'baseline eligibility mismatch')
 need(all(o$cohort=='anchor')&&all(o$offer%in%c('0','1'))&&all(o$responded_baseline%in%c('0','1'))&&all(o$outcome_known%in%c('0','1')),'invalid observation/design flag')
 t<-as.numeric(o$exit_month);need(all(is.finite(t)&t>0&t<=12),'invalid horizon');k<-o$outcome_known;y<-o$withdrawal_label;e<-o$exit_type
 need(all((k=='0'&y==''&e=='consent_withdrawn')|(k=='1'&((y=='1'&e=='withdrawal')|(y=='0'&e%in%c('none','transfer'))))),'contradictory outcome/observation policy')
 need(all(e!='none'|t==12),'incomplete no-exit horizon');b<-b[order(b$student_id),];q<-o[match(b$student_id,o$student_id),]
 need(all(b$offer==q$offer)&all(nzchar(b$college_id)),'offer/college mismatch')
 data.frame(student_id=b$student_id,college_id=b$college_id,offer=b$offer,outcome_known=q$outcome_known,withdrawal_label=q$withdrawal_label,included=as.integer(q$outcome_known=='1'),stringsAsFactors=FALSE)
}
enumeration<-function(){
 result<-list();index<-0
 for(n in c(20,70)){
  ints<-lapply(0:n,function(w)interval(w,n))
  for(p in c(0,.01,.1,.5,1)){
   mass<-numeric(n+1)
   if(p==0)mass[1]<-1 else if(p==1)mass[n+1]<-1 else {
    # Recurrence from the zero-event probability, no dbinom or external engine.
    mass[1]<-exp(n*log1p(-p))
    for(w in 0:(n-1))mass[w+2]<-mass[w+1]*(n-w)/(w+1)*p/(1-p)
   }
   need(abs(sum(mass)-1)<1e-12,'binomial enumeration mass')
   for(method in c('wald','score','lr')){
    low<-vapply(ints,function(x)x[[paste0(method,'_lower')]],0.);high<-vapply(ints,function(x)x[[paste0(method,'_upper')]],0.)
    index<-index+1;result[[index]]<-data.frame(n=n,p_true=p,method=method,coverage=sum(mass*(low-1e-12<=p&p<=high+1e-12)),mean_width=sum(mass*(high-low)),probability_sum=sum(mass))
   }
  }
 }
 do.call(rbind,result)
}
main<-function(root,out){
 people<-inputs(root);ids<-sort(unique(people$college_id));need(length(ids)==16,'sixteen colleges required');groups<-list();values<-c()
 for(college in ids){
  r<-people[people$college_id==college,];n<-sum(r$included);w<-sum(r$withdrawal_label=='1');u<-nrow(r)-n;need(n>0,'empty known college')
  s<-c(interval(w,n),N=nrow(r),unknown=u,bound_lower=w/nrow(r),bound_upper=(w+u)/nrow(r));groups[[college]]<-data.frame(college_id=college,as.list(s),check.names=FALSE);values<-c(values,setNames(s,paste0('college/',college,'/',names(s))))
 }
 a<-groups[['TC01']];b<-groups[['TC02']];pf<-profile_result(a$w,a$n,b$w,b$n);values<-c(values,setNames(pf$summary,paste0('profile/',names(pf$summary))))
 for(i in seq_len(nrow(pf$grid))){r<-pf$grid[i,];values[[paste0('profile_grid/',round(100*r$delta),'/lr')]]<-r$lr;values[[paste0('profile_grid/',round(100*r$delta),'/p0')]]<-r$nuisance_p0}
 fixtures<-read_chars(file.path(root,'model-specs/unit02-fixtures.csv'))
 need(identical(fixtures$id,c('hand','rare','zero','all'))&&identical(as.numeric(fixtures$n),c(10,20,20,20))&&identical(as.numeric(fixtures$w),c(3,1,0,20)),'changed interval fixtures')
 for(i in seq_len(nrow(fixtures))){f<-fixtures[i,];s<-interval(as.numeric(f$w),as.numeric(f$n));values<-c(values,setNames(s,paste0('fixture/',f$id,'/',names(s))))}
 n<-nrow(people);w<-sum(people$withdrawal_label=='1');u<-sum(people$included==0);non<-n-w-u;need(w>0&&non>0&&u>0,'selection ridge needs three positive cells');ridge<-list()
 for(i in 0:20){
  p<-(w+u*i/20)/n;r1<-(w/n)/p;r0<-(non/n)/(1-p);pp<-c(p*r1,(1-p)*r0,1-p*r1-(1-p)*r0);need(all(pp>0)&&r1<=1+1e-12&&r0<=1+1e-12,'invalid selection ridge')
  ridge[[i+1]]<-data.frame(index=i,p_full=p,r1=r1,r0=r0,prob_known1=pp[1],prob_known0=pp[2],prob_unknown=pp[3],loglik=sum(c(w,non,u)*log(pp)))
 }
 ridge<-do.call(rbind,ridge)
 values<-c(values,c('roster/N'=n,'roster/known'=n-u,'roster/w'=w,'roster/unknown'=u,'roster/unknown_control'=sum(people$offer=='0'&people$included==0),'roster/unknown_offered'=sum(people$offer=='1'&people$included==0),'roster/bound_lower'=w/n,'roster/bound_upper'=(w+u)/n,'ridge/loglik'=ridge$loglik[1]))
 cv<-enumeration()
 for(i in seq_len(nrow(cv))){r<-cv[i,];for(k in c('coverage','mean_width'))values[[paste0('coverage/n',r$n,'/p',sprintf('%.2f',r$p_true),'/',r$method,'/',k)]]<-r[[k]]}
 need(!anyDuplicated(names(values))&&all(is.finite(values)),'duplicate/nonfinite summary');dir.create(dirname(out),recursive=TRUE,showWarnings=FALSE)
 write.csv(data.frame(key=sort(names(values)),value=unname(values[sort(names(values))])),out,row.names=FALSE,na='')
 tables<-list(people=people,colleges=do.call(rbind,groups),profile=pf$grid,ridge=ridge,coverage=cv)
 for(name in names(tables))write.csv(tables[[name]],sub('\\.csv$',paste0('_',name,'.csv'),out),row.names=FALSE,na='')
 cat('UNIT02_BASE_R_OK keys=',length(values),' people=',n,'\n',sep='')
}
if(sys.nframe()==0){a<-commandArgs(TRUE);tryCatch(main(a[1],a[2]),error=function(e){cat('UNIT02_BASE_R_ERROR ',conditionMessage(e),'\n',sep='');quit(status=1)})}
