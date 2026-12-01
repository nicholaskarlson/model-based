# Independent base-R QR coefficients, explicit residual score meat and exact finite errors.
Z <- 1.959963984540054
models <- list(group=c('intercept','part_time'),additive=c('intercept','part_time','prior_centered'),flexible=c('intercept','part_time','prior_centered','prior_centered_squared','part_time_prior_centered'))
need <- function(ok,msg) if(!isTRUE(ok)) stop(msg,call.=FALSE)
readrows <- function(path) read.csv(path,colClasses='character',check.names=FALSE,na.strings=NULL)
writeout <- function(path,r) write.table(r,path,sep=',',row.names=FALSE,col.names=TRUE,quote=FALSE,na='')
load_data <- function(root) {
 b <- readrows(file.path(root,'data/anchor_baseline.csv'));p <- readrows(file.path(root,'data/anchor_participants.csv'));g <- readrows(file.path(root,'data/anchor_registry.csv'))
 for(t in list(b,p,g)) need(!anyDuplicated(t$student_id),'duplicate ID')
 need(setequal(b$student_id,g$student_id)&&setequal(b$student_id,p$student_id[p$responded_baseline=='1']),'missing ID/respondent join')
 b<-b[order(b$student_id),];p<-p[match(b$student_id,p$student_id),];g<-g[match(b$student_id,g$student_id),]
 need(all(b$college_id==p$college_id)&all(b$offer %in% c('0','1'))&all(p$part_time %in% c('0','1')),'design/college mismatch')
 x<-as.numeric(p$prior_grade);need(all(is.finite(x)&x>=0&x<=4),'invalid prior grade');included<-g$gpa12!='';yy<-as.numeric(g$gpa12[included]);need(all(is.finite(yy)&yy>=0&yy<=4),'invalid GPA');need(!any(included & g$exit_type=='consent_withdrawn'),'consent grade present')
 need(length(unique(b$college_id))==16,'sixteen colleges required')
 data.frame(student_id=b$student_id,college_id=b$college_id,offer=b$offer,part_time=p$part_time,prior_grade=p$prior_grade,gpa12=g$gpa12,included=as.integer(included),stringsAsFactors=FALSE)
}
design <- function(p,x,model) {
 X<-cbind(1,p)
 if(model!='group') X<-cbind(X,x)
 if(model=='flexible') X<-cbind(X,x*x,p*x)
 X
}
fit_grade <- function(X,y) {
 X<-as.matrix(X);n<-nrow(X);k<-ncol(X);need(n>k&&length(y)==n&&all(is.finite(X))&&all(is.finite(y)),'invalid fit inputs')
 qrX<-qr(X,tol=1e-11);need(qrX$rank==k,'rank deficient model');beta<-as.vector(qr.coef(qrX,y));bread<-solve(crossprod(X));fitted<-as.vector(X%*%beta);e<-y-fitted;sse<-sum(e*e);need(is.finite(sse)&&sse>0,'zero/nonfinite residual variance')
 # crossprod of individual score rows includes all within-row parameter covariances.
 score_rows<-X*e;B<-crossprod(score_rows);hc0<-bread%*%B%*%bread;hc1<-hc0*n/(n-k);classical<-bread*sse/(n-k);need(all(diag(hc1)>0),'nonpositive covariance')
 list(beta=beta,bread=bread,classical=classical,hc0=hc0,hc1=hc1,residual=e,fitted=fitted,leverage=rowSums((X%*%bread)*X),sse=sse,score=max(abs(crossprod(X,e)))/n)
}
contrast <- function(beta,V,a) {
 est<-sum(a*beta);v<-as.numeric(t(a)%*%V%*%a);need(is.finite(v)&&v>0,'nonpositive contrast variance');se<-sqrt(v);c(estimate=est,se=se,lower=est-Z*se,upper=est+Z*se,p=2*pnorm(-abs(est/se)))
}
population <- function(x,mass) {
 need(length(x)==length(mass)&&all(is.finite(mass)&mass>0)&&abs(sum(mass)-1)<1e-12,'invalid masses');mu<-1+.4*x+.3*x*x;variance<-.04*(1+x*x);X<-cbind(1,x);A<-crossprod(X,mass*X);Ai<-solve(A);b<-as.vector(solve(A,crossprod(X,mass*mu)));e<-mu-as.vector(X%*%b);B<-crossprod(X,(mass*(variance+e*e))*X);sand<-Ai%*%B%*%Ai;classic<-sum(mass*(variance+e*e))*Ai;Q<-cbind(1,x,x*x);q<-as.vector(solve(crossprod(Q,mass*Q),crossprod(Q,mass*mu)));list(beta=b,sandwich=sand,classical=classic,quadratic=q)
}
hypothetical <- function(root) {
 values<-list();law<-list();pop<-readrows(file.path(root,'model-specs/unit03-populations.csv'))
 for(name in c('balanced','shifted')) {
  rr<-pop[pop$population==name,];x<-as.numeric(rr$x);w<-as.numeric(rr$mass);f<-population(x,w)
  for(j in 1:2) values[[paste0('hypothetical/',name,'/beta',j-1)]]<-f$beta[j]
  for(kind in c('sandwich','classical')) for(i in 1:2) for(j in 1:2) values[[paste0('hypothetical/',name,'/',kind,i-1,j-1)]]<-f[[kind]][i,j]
  values[[paste0('hypothetical/',name,'/quadratic_at_zero')]]<-f$quadratic[1];values[[paste0('hypothetical/',name,'/linear_bias_at_zero')]]<-f$beta[1]-1
  for(i in seq_along(x)) law[[length(law)+1]]<-data.frame(population=name,x=x[i],mass=w[i],mean=1+.4*x[i]+.3*x[i]^2,variance=.04*(1+x[i]^2),linear_fitted=f$beta[1]+f$beta[2]*x[i],quadratic_fitted=f$quadratic[1]+f$quadratic[2]*x[i]+f$quadratic[3]*x[i]^2)
 }
 x<-c(-1,0,1,2);X<-cbind(1,x);mu<-1+.4*x+.3*x*x;sd<-sqrt(.04*(1+x*x));en<-list()
 for(pattern in 0:15) {
  signs<-vapply(3:0,function(bit) if(bitwAnd(pattern,bitwShiftL(1L,bit))!=0) 1 else -1,numeric(1));y<-mu+sd*signs;b<-as.vector(qr.solve(X,y,tol=1e-11));en[[pattern+1]]<-data.frame(pattern=pattern,probability=1/16,intercept=b[1],slope=b[2])
 }
 enum<-do.call(rbind,en);m<-sum(enum$probability*enum$intercept);v<-sum(enum$probability*(enum$intercept-m)^2);bias<-m-1;table<-list()
 for(blocks in c(1,4,25)) {
  r<-data.frame(blocks=blocks,N=4*blocks,true_at_zero=1,expected_intercept=m,bias=bias,variance=v/blocks,mse=v/blocks+bias*bias);table[[length(table)+1]]<-r
  for(k in names(r)) values[[paste0('fixed_design/m',blocks,'/',k)]]<-r[[k]]
 }
 list(values=values,law=do.call(rbind,law),enumeration=enum,biasvariance=do.call(rbind,table))
}
main <- function(root,out) {
 people<-load_data(root);ii<-which(people$included==1);obs<-people[ii,];p<-as.numeric(obs$part_time);x<-as.numeric(obs$prior_grade)-3;y<-as.numeric(obs$gpa12);n<-length(y);values<-list('roster/N'=nrow(people),'roster/observed'=n,'roster/missing'=nrow(people)-n);co<-list();covs<-list();bins<-list();curves<-list();fits<-list()
 for(g in 0:1) {
  a<-y[p==g];need(length(a)>5,'empty attendance group');N<-sum(people$part_time==as.character(g));v<-list(n=length(a),roster=N,missing=N-length(a),mean=mean(a),sd=sd(a),ceiling=sum(a==4),prior_min=min(x[p==g])+3,prior_max=max(x[p==g])+3)
  for(k in names(v)) values[[paste0('group/',g,'/',k)]]<-v[[k]]
 }
 values[['raw/difference']]<-mean(y[p==1])-mean(y[p==0]);values[['raw/sd_ratio']]<-sd(y[p==1])/sd(y[p==0])
 for(model in names(models)) {
  X<-design(p,x,model);f<-fit_grade(X,y);fits[[model]]<-f;b<-f$beta;k<-length(b);a<-c(0,1,rep(0,k-2));av<-a;if(model=='flexible') av[5]<-mean(x)
  v<-list(n=n,k=k,df=n-k,sse=f$sse,sigma_mle=sqrt(f$sse/n),s=sqrt(f$sse/(n-k)),max_leverage=max(f$leverage),score_residual=f$score)
  for(kind in c('classical','hc1')) for(target in c('at_center','average')) {
   cc<-contrast(b,f[[kind]],if(target=='at_center') a else av)
   for(key in names(cc)) v[[paste(target,kind,key,sep='/')]]<-cc[[key]]
  }
  for(j in seq_len(k)) {
   term<-models[[model]][j];values[[paste0('model/',model,'/beta/',term)]]<-b[j];co[[length(co)+1]]<-data.frame(model=model,term=term,estimate=b[j],se_classical=sqrt(f$classical[j,j]),se_hc0=sqrt(f$hc0[j,j]),se_hc1=sqrt(f$hc1[j,j]))
  }
  for(kind in c('classical','hc0','hc1')) for(i in seq_len(k)) for(j in seq_len(k)) covs[[length(covs)+1]]<-data.frame(model=model,kind=kind,row=models[[model]][i],column=models[[model]][j],value=f[[kind]][i,j])
  for(key in names(v)) values[[paste0('model/',model,'/',key)]]<-v[[key]]
  for(g in 0:1) {
   for(ib in 0:2) {
    mask<-p==g & if(ib==0) x < -.25 else if(ib==1) x >= -.25 & x<.25 else x>=.25
    need(any(mask),'empty fixed prior bin');r<-data.frame(model=model,part_time=g,bin=ib,n=sum(mask),prior_mean=mean(x[mask])+3,grade_mean=mean(y[mask]),residual_mean=mean(f$residual[mask]),residual_rms=sqrt(mean(f$residual[mask]^2)));bins[[length(bins)+1]]<-r
    for(key in c('n','residual_mean','residual_rms')) values[[paste('bin',model,g,ib,key,sep='/')]]<-r[[key]]
   }
   for(j in 0:40) {
    prior<-2+.05*j;xx<-design(g,prior-3,model);ff<-as.numeric(xx%*%b);curves[[length(curves)+1]]<-data.frame(model=model,part_time=g,index=j,prior_grade=prior,fitted=ff,outside_prior_range=as.integer(prior<min(x[p==g])+3 || prior>max(x[p==g])+3),outside_grade_range=as.integer(ff<0 || ff>4))
   }
  }
  for(key in c('fitted','residual','leverage')) {name<-paste0(model,'_',key);people[[name]]<-rep('',nrow(people));people[[name]][ii]<-format(f[[key]],digits=17,trim=TRUE,scientific=FALSE)}
 }
 f<-fits$flexible;b<-f$beta[4:5];W<-as.numeric(t(b)%*%solve(f$hc1[4:5,4:5],b));values[['diagnostic/joint_wald']]<-W;values[['diagnostic/joint_df']]<-2;values[['diagnostic/joint_p']]<-exp(-W/2)
 h<-hypothetical(root);values<-c(values,h$values);vv<-unlist(values);need(all(is.finite(vv)),'nonfinite output');dir.create(dirname(out),recursive=TRUE,showWarnings=FALSE);writeout(out,data.frame(key=sort(names(vv)),value=vv[sort(names(vv))],row.names=NULL))
 tables<-list(people=people,coefficients=do.call(rbind,co),covariance=do.call(rbind,covs),bins=do.call(rbind,bins),curves=do.call(rbind,curves),law=h$law,enumeration=h$enumeration,biasvariance=h$biasvariance)
 stem<-sub('\\.csv$','',out);for(name in names(tables)) writeout(paste0(stem,'_',name,'.csv'),tables[[name]])
 cat('UNIT03_BASE_R_OK keys=',length(vv),' people=',nrow(people),'\n',sep='')
}
if(sys.nframe()==0) tryCatch({args<-commandArgs(trailingOnly=TRUE);options(digits=17);main(args[1],args[2])},error=function(e){cat('UNIT03_BASE_R_ERROR ',conditionMessage(e),'\n',sep='');quit(status=1)})
