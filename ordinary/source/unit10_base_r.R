# Independent base-R simulation. No package RNG, sampler or fitted Python output.
m1 <- 4294967087; m2 <- 4294944443
ensure <- function(ok,message) if(!isTRUE(ok)) stop(message,call.=FALSE)
modproduct <- function(a,b,m) ((((floor(a/65536)*b) %% m)*65536)+(a %% 65536)*b) %% m
matproduct <- function(a,b,m) {
 ans <- matrix(0,3,ncol(b))
 for(i in 1:3) for(j in seq_len(ncol(b))) for(k in 1:3) ans[i,j] <- (ans[i,j]+modproduct(a[i,k],b[k,j],m)) %% m
 ans
}
power76 <- function(a,m) {for(i in 1:76) a<-matproduct(a,a,m);a}
jump1 <- power76(matrix(c(0,1,0,0,0,1,m1-810728,1403580,0),3,byrow=TRUE),m1)
jump2 <- power76(matrix(c(0,1,0,0,0,1,m2-1370589,0,527612),3,byrow=TRUE),m2)
advance <- function(s) c(matproduct(jump1,matrix(s[1:3],3),m1),matproduct(jump2,matrix(s[4:6],3),m2))
new_stream <- function(seed,budget=1000000) {
 ensure(length(seed)==6 && all(is.finite(seed)) && all(seed==floor(seed)) && all(seed>=0) && all(seed<c(rep(m1,3),rep(m2,3))) && any(seed[1:3]!=0) && any(seed[4:6]!=0),'invalid six-integer MRG seed')
 e<-new.env(parent=emptyenv());e$state<-as.numeric(seed);e$draws<-0;e$budget<-budget
 e$uniform<-function() {
  if(e$draws>=e$budget) stop('uniform budget exhausted',call.=FALSE)
  s<-e$state;a<-(1403580*s[2]-810728*s[1]) %% m1;b<-(527612*s[6]-1370589*s[4]) %% m2;e$state<-c(s[2],s[3],a,s[5],s[6],b);e$draws<-e$draws+1;d<-a-b
  if(d<=0) d<-d+m1
  d/(m1+1)
 }
 e$gamma<-function(shape) {
  ensure(length(shape)==1 && is.finite(shape) && shape>0,'invalid Gamma shape')
  if(shape<1) {boost<-e$gamma(shape+1);return(boost*e$uniform()^(1/shape))}
  d<-shape-1/3;c<-1/sqrt(9*d)
  for(step in 1:10000) {
   u1<-e$uniform();u2<-e$uniform();x<-sqrt(-2*log(u1))*cos(2*pi*u2);v<-1+c*x
   if(v<=0) next
   v<-v*v*v;u<-e$uniform()
   if(u<1-.0331*x^4 || log(u)<x*x/2+d*(1-v+log(v))) return(d*v)
  }
  stop('Gamma rejection budget',call.=FALSE)
 }
 e
}
poisson_one <- function(mu,u) {
 ensure(length(mu)==1 && is.finite(mu) && mu>=0 && is.finite(u) && u>0 && u<1,'invalid Poisson input')
 if(mu==0) return(0)
 if(mu<=64) {
  p<-exp(-mu);cdf<-p;k<-0
  while(u>cdf) {k<-k+1;ensure(k<10000,'Poisson inversion budget');p<-p*mu/k;cdf<-cdf+p}
  return(k)
 }
 k<-floor(mu);p<-exp(-mu+k*log(mu)-lgamma(k+1));cdf<-p;term<-p;j<-k
 while(j>0) {term<-term*j/mu;j<-j-1;cdf<-cdf+term;ensure(k-j<10000,'Poisson lower-tail budget')}
 if(u<=cdf) {while(k>0 && u<=cdf-p) {cdf<-cdf-p;p<-p*k/mu;k<-k-1}}
 else {while(u>cdf) {k<-k+1;p<-p*mu/k;cdf<-cdf+p;ensure(k-floor(mu)<10000,'Poisson upper-tail budget')}}
 k
}
poisson_array <- function(mu,u) {
 ensure(length(mu)==length(u) && all(is.finite(mu)) && all(mu>=0) && all(is.finite(u)) && all(u>0 & u<1),'invalid Poisson arrays')
 ans<-numeric(length(mu));small<-which(mu<=64);p<-exp(-mu[small]);cdf<-p;v<-u[small];counts<-numeric(length(small));step<-0
 while(any(v>cdf)) {step<-step+1;ensure(step<10000,'Poisson vector budget');active<-v>cdf;counts[active]<-counts[active]+1;p[active]<-p[active]*mu[small][active]/counts[active];cdf[active]<-cdf[active]+p[active]}
 ans[small]<-counts
 for(i in which(mu>64)) ans[i]<-poisson_one(mu[i],u[i])
 ans
}
setting_keys<-strsplit('schema replicates colleges base_mean person_shape college_shape effect_ratio alpha z_critical t_critical mc_z mcar_probability selection_intercept selection_frailty selection_offer seed0 seed1 seed2 seed3 seed4 seed5 jump_squarings reserved_substreams vector_length uniform_budget sampler_max_steps planning_power',' ')[[1]]
read_inputs <- function(root) {
 a<-read.csv(file.path(root,'model-specs/unit10-settings.csv'),stringsAsFactors=FALSE,colClasses='character');ensure(identical(names(a),c('key','value')) && !anyDuplicated(a$key) && setequal(a$key,setting_keys),'settings inventory');x<-suppressWarnings(as.numeric(a$value));ensure(all(is.finite(x)),'nonfinite settings');p<-as.list(setNames(x,a$key));ints<-c('schema','replicates','colleges','jump_squarings','reserved_substreams','vector_length','uniform_budget','sampler_max_steps',paste0('seed',0:5));ensure(all(vapply(p[ints],function(x) x==floor(x),TRUE)),'integer settings')
 ensure(p$schema==1 && p$replicates>=1 && p$replicates<=5000 && p$colleges==16 && p$jump_squarings==76 && p$reserved_substreams==5 && p$vector_length==1000 && p$uniform_budget==1000000 && p$sampler_max_steps==10000,'unsupported simulation settings')
 ensure(all(unlist(p[c('base_mean','person_shape','college_shape','z_critical','t_critical','mc_z')])>0) && p$effect_ratio>1 && all(unlist(p[c('mcar_probability','alpha','planning_power')])>0) && all(unlist(p[c('mcar_probability','alpha','planning_power')])<1),'parameter domain');new_stream(unlist(p[paste0('seed',0:5)]))
 cases<-read.csv(file.path(root,'model-specs/unit10-cases.csv'),stringsAsFactors=FALSE);ensure(nrow(cases)>0 && !anyDuplicated(cases$case_id) && all(is.finite(cases$n)) && all(cases$n==floor(cases$n)) && all(cases$n>=32 & cases$n<=16384 & cases$n %% 32==0) && all(cases$law %in% c('independent','clustered','mcar','selective')) && all(cases$ratio %in% c(1,p$effect_ratio)),'case domain')
 for(n in unique(cases$n)) {cell<-cases[cases$n==n,];ensure(nrow(cell)==8 && length(unique(paste(cell$law,cell$ratio)))==8,'incomplete law/effect grid')}
 list(p=p,cases=cases)
}
make_primitives <- function(seed,j,m,p) {
 stream<-new_stream(seed,p$uniform_budget);n<-j*m;a<-g<-u<-o<-numeric(n);i<-0
 for(college in seq_len(j)) {
  aa<-stream$gamma(p$college_shape)/p$college_shape
  for(person in seq_len(m)) {i<-i+1;a[i]<-aa;g[i]<-stream$gamma(p$person_shape)/p$person_shape;u[i]<-stream$uniform();o[i]<-stream$uniform()}
 }
 list(a=a,g=g,u=u,o=o,stream=stream)
}
fit_counts <- function(y,obs,j,m,p) {
 z<-rep(rep(0:1,length.out=m),j);ns<-ss<-matrix(0,2,j)
 for(arm in 0:1) {keep<-obs & z==arm;ns[arm+1,]<-colSums(matrix(as.numeric(keep),m,j));ss[arm+1,]<-colSums(matrix(y*keep,m,j))}
 d<-rep(NA_real_,j);good<-ns[1,]>0 & ns[2,]>0;d[good]<-ss[2,good]/ns[2,good]-ss[1,good]/ns[1,good];fits<-list()
 if(all(good)) {estimate<-mean(d);se<-sqrt(var(d)/j);if(is.finite(se) && se>0) fits$planned<-c(estimate,se,estimate/se,estimate-p$t_critical*se,estimate+p$t_critical*se)}
 totals<-rowSums(ss);counts<-rowSums(ns)
 if(all(counts>0) && all(totals>0)) {estimate<-log(totals[2]/counts[2])-log(totals[1]/counts[1]);se<-sqrt(sum(1/totals));fits$poisson<-c(estimate,se,estimate/se,estimate-p$z_critical*se,estimate+p$z_critical*se)}
 list(n=counts,sums=totals,d=d,fits=fits)
}
wilson <- function(k,n,z) {prop<-k/n;den<-1+z*z/n;center<-(prop+z*z/(2*n))/den;half<-z*sqrt(prop*(1-prop)/n+z*z/(4*n*n))/den;c(center-half,center+half)}
summarize <- function(rows,p,cases) {
 values<-list('simulation/replicates'=p$replicates,'simulation/cases'=nrow(cases),'simulation/colleges'=p$colleges,'analytic/independent_var0'=p$base_mean+p$base_mean^2/p$person_shape,'analytic/clustered_var0'=p$base_mean+p$base_mean^2*((1+1/p$person_shape)*(1+1/p$college_shape)-1));values[['analytic/clustered_icc0']]<-p$base_mean^2/p$college_shape/values[['analytic/clustered_var0']]
 for(i in seq_len(nrow(cases))) {
  case<-cases[i,];r<-rows[rows$case_id==case$case_id,];b<-nrow(r);ensure(b==p$replicates,'replicate inventory')
  for(method in c('planned','poisson')) {
   good<-r[r[[paste0(method,'_valid')]]==1,];valid<-nrow(good);ensure(valid>0,'no valid analyses');fail<-b-valid;reject<-sum(r[[paste0(method,'_reject')]]);cover<-sum(r[[paste0(method,'_cover')]]);rate<-reject/b;coverage<-cover/b;ci<-wilson(reject,b,p$mc_z);cci<-wilson(cover,b,p$mc_z);truth<-if(method=='planned') p$base_mean*(case$ratio-1) else log(case$ratio);est<-good[[paste0(method,'_estimate')]]
   out<-list(attempted=b,valid=valid,failures=fail,rejections=reject,covered=cover,rate=rate,mcse=sqrt(rate*(1-rate)/b),ci_lower=ci[1],ci_upper=ci[2],failure_upper=(reject+fail)/b,conditional_rate=reject/valid,coverage=coverage,coverage_mcse=sqrt(coverage*(1-coverage)/b),coverage_lower=cci[1],coverage_upper=cci[2],coverage_failure_upper=(cover+fail)/b,conditional_coverage=cover/valid,mean_estimate=mean(est),bias=mean(est-truth),rmse=sqrt(mean((est-truth)^2)),mean_se=mean(good[[paste0(method,'_se')]]))
   for(key in names(out)) values[[paste(case$case_id,method,key,sep='/')]]<-out[[key]]
  }
  diff<-r$poisson_reject-r$planned_reject;values[[paste0(case$case_id,'/paired/rejection_difference')]]<-mean(diff);values[[paste0(case$case_id,'/paired/se_difference')]]<-if(b>1) sd(diff)/sqrt(b) else 0
 }
 for(law in c('independent','clustered','mcar')) {
  selected<-0
  for(n in sort(unique(cases$n))) {
   null<-paste0(cases$case_id[cases$n==n & cases$law==law & cases$ratio==1],'/planned/');alt<-paste0(cases$case_id[cases$n==n & cases$law==law & cases$ratio!=1],'/planned/')
   if(values[[paste0(alt,'ci_lower')]]>=p$planning_power && values[[paste0(null,'ci_lower')]]<=p$alpha && values[[paste0(null,'ci_upper')]]>=p$alpha) {selected<-n;break}
  }
  values[[paste0('planning/',law,'/available')]]<-as.numeric(selected>0);values[[paste0('planning/',law,'/first_grid_n')]]<-selected
 }
 values
}
write_records <- function(path,rows) {
 ensure(!file.exists(path),'fresh output files required')
 data<-if(is.data.frame(rows)) rows else do.call(rbind,lapply(rows,function(r) as.data.frame(r,stringsAsFactors=FALSE,check.names=FALSE)))
 write.table(data,path,sep=',',row.names=FALSE,col.names=TRUE,quote=TRUE,na='')
}
unit10_run <- function(root,output) {
 options(digits=17);inp<-read_inputs(root);p<-inp$p;cases<-inp$cases;stem<-sub('\\.csv$','',output);ensure(!any(file.exists(paste0(stem,c('','_vectors','_fixture','_replicates','_draws'),'.csv'))),'fresh output files required');dir.create(dirname(output),recursive=TRUE,showWarnings=FALSE)
 seeds<-list(unlist(p[paste0('seed',0:5)]));for(i in seq_len(5+p$replicates)) seeds[[i+1]]<-advance(seeds[[i]])
 ru<-new_stream(seeds[[1]]);rg<-new_stream(seeds[[2]]);rp<-new_stream(seeds[[3]]);vectors<-vector('list',1000)
 for(i in 1:1000) {
  u<-ru$uniform();row<-list(index=i,uniform=u);for(k in 0:5) row[[paste0('state',k)]]<-ru$state[k+1];row$gamma07<-rg$gamma(.7);row$gamma1<-rg$gamma(1);row$gamma8<-rg$gamma(8);row$poisson0<-0
  for(k in seq_along(c(.2,2.5,64,80))) row[[c('poisson02','poisson25','poisson64','poisson80')[k]]]<-poisson_one(c(.2,2.5,64,80)[k],rp$uniform())
  for(k in 0:5) row[[paste0('gamma_state',k)]]<-rg$state[k+1]
  for(k in 0:5) row[[paste0('poisson_state',k)]]<-rp$state[k+1]
  vectors[[i]]<-row
 }
 write_records(paste0(stem,'_vectors.csv'),vectors);tiny<-make_primitives(seeds[[4]],2,4,p);fixture<-list();z<-rep(0:1,4)
 for(law in c('clustered','selective')) {
  ratio<-if(law=='clustered') 1.15 else 1;y<-poisson_array(p$base_mean*ratio^z*tiny$a*tiny$g,tiny$u);obs<-if(law=='clustered') rep(TRUE,8) else tiny$o<1/(1+exp(-(p$selection_intercept-p$selection_frailty*tiny$g-p$selection_offer*z)))
  for(i in 1:8) fixture[[length(fixture)+1]]<-list(law=law,index=i,college=(i-1)%/%4+1,offer=z[i],college_factor=tiny$a[i],person_factor=tiny$g[i],count_uniform=tiny$u[i],observation_uniform=tiny$o[i],full_count=y[i],observed=as.numeric(obs[i]))
 }
 write_records(paste0(stem,'_fixture.csv'),fixture);rows<-list();draws<-list();j<-p$colleges;offset<-0
 for(n in sort(unique(cases$n))) {
  m<-n/j;z<-rep(rep(0:1,length.out=m),j);weights1<-weights2<-numeric(n);weights1[n]<-weights2[n]<-1
  if(n>1) for(i in (n-1):1) {weights1[i]<-(weights1[i+1]*65599) %% 2147483647;weights2[i]<-(weights2[i+1]*65599) %% 2147483629}
  subcases<-cases[cases$n==n,]
  for(b in seq_len(p$replicates)) {
   data<-make_primitives(seeds[[5+b]],j,m,p);draw<-list(n=n,replicate=b,uniform_draws=data$stream$draws)
   for(k in 0:5) draw[[paste0('start',k)]]<-seeds[[5+b]][k+1]
   for(k in 0:5) draw[[paste0('end',k)]]<-data$stream$state[k+1]
   draws[[length(draws)+1]]<-draw;counts<-list()
   for(clustered in c(FALSE,TRUE)) for(ratio in c(1,p$effect_ratio)) counts[[paste(clustered,ratio)]]<-poisson_array(p$base_mean*ratio^z*(if(clustered) data$a else 1)*data$g,data$u)
   for(ci in seq_len(nrow(subcases))) {
    case<-subcases[ci,];y<-counts[[paste(case$law!='independent',case$ratio)]];obs<-rep(TRUE,n)
    if(case$law=='mcar') obs<-data$o<p$mcar_probability
    if(case$law=='selective') obs<-data$o<1/(1+exp(-(p$selection_intercept-p$selection_frailty*data$g-p$selection_offer*z)))
    fitted<-fit_counts(y,obs,j,m,p);token<-4*y+2*as.numeric(obs)+z;h1<-sum((token*weights1) %% 2147483647) %% 2147483647;h2<-sum((token*weights2) %% 2147483629) %% 2147483629
    row<-list(case_id=case$case_id,replicate=b,n0=fitted$n[1],n1=fitted$n[2],sum0=fitted$sums[1],sum1=fitted$sums[2],full_sum0=sum(y[z==0]),full_sum1=sum(y[z==1]),fingerprint1=h1,fingerprint2=h2)
    for(k in seq_len(j)) row[[paste0('college_difference',k)]]<-fitted$d[k]
    for(method in c('planned','poisson')) {
     f<-fitted$fits[[method]];valid<-!is.null(f);truth<-if(method=='planned') p$base_mean*(case$ratio-1) else log(case$ratio);critical<-if(method=='planned') p$t_critical else p$z_critical;row[[paste0(method,'_valid')]]<-as.numeric(valid);fv<-if(valid) f else rep(NA_real_,5)
     for(k in 1:5) row[[paste0(method,'_',c('estimate','se','statistic','lower','upper')[k])]]<-fv[k]
     row[[paste0(method,'_reject')]]<-as.numeric(valid && abs(f[3])>critical);row[[paste0(method,'_cover')]]<-as.numeric(valid && f[4]<=truth && truth<=f[5])
    }
    offset<-offset+1;rows[[offset]]<-row
   }
   if(b %% 100==0) {cat('UNIT10_BASE_R_PROGRESS n=',n,' replicates=',b,'\n',sep='');flush.console()}
  }
 }
 frame<-do.call(rbind,lapply(rows,function(r) as.data.frame(r,stringsAsFactors=FALSE,check.names=FALSE)));write_records(paste0(stem,'_replicates.csv'),frame);write_records(paste0(stem,'_draws.csv'),draws);v<-summarize(frame,p,cases);names<-sort(names(v));write_records(output,data.frame(key=names,value=as.numeric(v[names])));cat('UNIT10_BASE_R_OK keys=',length(v),'\n',sep='');invisible(v)
}
if(sys.nframe()==0) {args<-commandArgs(trailingOnly=TRUE);unit10_run(args[1],args[2])}
