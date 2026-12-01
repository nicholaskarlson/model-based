# Actual base R: QR and score matrices, stats t law, independently coded step rules.
need<-function(x,m)if(!isTRUE(x))stop(m)
methods09<-c('none','bonferroni','holm','bh','by')
eps09<-c(paste0('wb',1:5,'_m3'),'gpa12');colleges09<-sprintf('TC%02d',c(1,2,4,7,11,12,15,17,21,23,25,30,31,33,35,36))
adjust09<-function(p){
 need(is.numeric(p)&&length(p)>0&&all(is.finite(p))&&all(p>=0&p<=1),'p-value vector')
 m<-length(p);o<-order(p,seq_along(p));s<-p[o];a<-seq_len(m);out<-list(none=p,bonferroni=pmin(1,m*p));hh<-numeric(m);bb<-numeric(m);v<-0
 for(i in a){v<-max(v,(m-i+1)*s[i]);hh[o[i]]<-min(1,v)}
 v<-1;for(i in rev(a)){v<-min(v,m*s[i]/i);bb[o[i]]<-v}
 out$holm<-hh;out$bh<-bb;out$by<-pmin(1,sum(1/a)*bb);out
}
fit09<-function(rows){
 n<-nrow(rows);X<-cbind(outer(rows$college,colleges09,'==')*1,rows$offer);y<-rows$y;Q<-qr(X,tol=1e-12);need(Q$rank==17,'rank');b<-as.vector(qr.coef(Q,y));e<-y-as.vector(X%*%b);A<-solve(crossprod(X));S<-matrix(0,16,17)
 for(g in 1:16){ix<-rows$college==colleges09[g];S[g,]<-as.vector(crossprod(X[ix,,drop=FALSE],e[ix]))}
 mult<-16/15*(n-1)/(n-17);u<-as.vector(S%*%A[,17])*sqrt(mult);se<-sqrt(sum(u*u));need(is.finite(se)&&se>1e-12,'nonpositive SE')
 list(beta=b[17],se=se,coefficients=b,influences=u,multiplier=mult,max_score=max(abs(crossprod(X,e))))
}
exact09<-function(alpha){
 need(is.finite(alpha)&&alpha>0&&alpha<1,'alpha');nv<-c(.01,.04,.2,1);np<-c(.01,.03,.16,.8);av<-c(.001,.02,.2,1);ap<-c(.5,.3,.15,.05);states<-list();laws<-list()
 for(law in c('four_independent_nulls','two_null_two_alternative_independent','four_shared_nulls')){
  mixed<-startsWith(law,'two');shared<-law=='four_shared_nulls';N<-if(shared)4 else 256;acc<-matrix(0,5,6);mass<-0
  for(k in 0:(N-1)){
   ix<-if(shared)rep(k,4) else floor(k/(4^(3:0)))%%4;pp<-numeric(4);prob<-1
   for(j in 1:4){a<-mixed&&j>=3;pp[j]<-if(a)av[ix[j]+1] else nv[ix[j]+1];if(!shared||j==1)prob<-prob*if(a)ap[ix[j]+1] else np[ix[j]+1]}
   mass<-mass+prob;adj<-adjust09(pp)
   for(mi in 1:5){meth<-methods09[mi];flags<-adj[[meth]]<=alpha;R<-sum(flags);V<-if(mixed)sum(flags[1:2]) else R;S<-R-V;FDP<-V/max(R,1);acc[mi,]<-acc[mi,]+prob*c(as.integer(V>0),FDP,R,V,if(mixed)S/2 else 0,as.integer(R==0));states[[length(states)+1]]<-data.frame(law=law,state=paste0(ix,collapse=''),method=meth,probability=prob,p1=pp[1],p2=pp[2],p3=pp[3],p4=pp[4],R=R,V=V,S=S,FDP=FDP)}
  }
  need(abs(mass-1)<1e-12,'exact mass')
  for(mi in 1:5){v<-acc[mi,];laws[[length(laws)+1]]<-data.frame(law=law,method=methods09[mi],m=4,m0=if(mixed)2 else 4,states=N,mass=mass,FWER=v[1],FDR=v[2],mean_R=v[3],mean_V=v[4],power_per_false_null=if(mixed)v[5] else NA_real_,prob_no_rejections=v[6])}
 }
 list(laws=do.call(rbind,laws),states=do.call(rbind,states))
}
main09<-function(root,out){
 options(digits=17);read<-function(n)read.csv(file.path(root,n),colClasses='character',na.strings=character(),check.names=FALSE);write<-function(path,x)write.table(x,path,sep=',',row.names=FALSE,col.names=TRUE,quote=TRUE,na='')
 B<-read('data/anchor_baseline.csv');G<-read('data/anchor_registry.csv');F<-read('data/anchor_followup.csv');need(nrow(B)==1219&&nrow(G)==1219&&!anyDuplicated(B$student_id)&&!anyDuplicated(G$student_id)&&setequal(B$student_id,G$student_id),'baseline/registry IDs');keys<-paste(F$student_id,F$wave_month);need(nrow(F)==3657&&!anyDuplicated(keys)&&setequal(keys,as.vector(outer(B$student_id,c(3,6,12),paste))),'followup ID/wave inventory');need(setequal(B$college_id,colleges09)&&all(B$offer%in%c('0','1')),'college/offer design')
 B<-B[order(B$student_id),];G<-G[match(B$student_id,G$student_id),];F3<-F[match(paste(B$student_id,3),keys),];people<-list();endpoints<-list();coefs<-list();scores<-list();influences<-list();summary<-list();alpha<-.05;m<-6;q<-qt(1-alpha/2,15);qb<-qt(1-alpha/(2*m),15)
 for(j in 1:6){
  ep<-eps09[j];raw<-if(j<=5)F3[[paste0('wb',j)]] else G$gpa12;included<-raw!='';y<-rep(NA_real_,1219);y[included]<-as.numeric(raw[included]);need(all(is.finite(y[included]))&&all(y[included]>=if(j<=5)1 else 0)&&all(y[included]<=if(j<=5)5 else 4),'raw endpoint range');if(j<=5)need(all(y[included]==floor(y[included])),'ordinal raw endpoint');if(j==4)y[included]<-6-y[included]
  people[[j]]<-data.frame(endpoint=ep,student_id=B$student_id,college_id=B$college_id,offer=B$offer,raw=raw,included=as.integer(included),score=y);rows<-data.frame(college=B$college_id[included],offer=as.numeric(B$offer[included]),y=y[included]);need(all(sapply(colleges09,function(c)setequal(rows$offer[rows$college==c],c(0,1)))),'lost endpoint college/offer cell');z<-fit09(rows);n<-nrow(rows);p<-2*pt(-abs(z$beta/z$se),15)
  row<-data.frame(endpoint=ep,n=n,missing=1219-n,estimate=z$beta,se=z$se,t=z$beta/z$se,df=15,p=p,ordinary_lower=z$beta-q*z$se,ordinary_upper=z$beta+q*z$se,bonferroni_lower=z$beta-qb*z$se,bonferroni_upper=z$beta+qb*z$se);endpoints[[j]]<-row;coefs[[j]]<-data.frame(endpoint=ep,term=c(colleges09,'offer'),estimate=z$coefficients);scores[[j]]<-data.frame(endpoint=ep,college_id=colleges09,influence=z$influences);influences[[ep]]<-z$influences
  for(k in names(row)[-1])summary[[paste0('unit09/endpoint/',ep,'/',k)]]<-row[[k]][1]
  summary[[paste0('unit09/endpoint/',ep,'/cr1_multiplier')]]<-z$multiplier;summary[[paste0('unit09/endpoint/',ep,'/max_score')]]<-z$max_score
 }
 e<-do.call(rbind,endpoints);adj<-adjust09(e$p);o<-order(e$p,e$endpoint);ranks<-integer(m);ranks[o]<-1:m;e$rank<-ranks
 for(meth in methods09){e[[paste0('adjusted_',meth)]]<-adj[[meth]];e[[paste0('reject_',meth)]]<-as.integer(adj[[meth]]<=alpha)
  for(i in 1:6){summary[[paste0('unit09/endpoint/',e$endpoint[i],'/adjusted_',meth)]]<-adj[[meth]][i];summary[[paste0('unit09/endpoint/',e$endpoint[i],'/reject_',meth)]]<-e[[paste0('reject_',meth)]][i]}
  summary[[paste0('unit09/family/reject_',meth)]]<-sum(e[[paste0('reject_',meth)]])
 }
 covariance<-list();for(a in eps09)for(b in eps09){cv<-sum(influences[[a]]*influences[[b]]);sa<-e$se[e$endpoint==a];sb<-e$se[e$endpoint==b];covariance[[length(covariance)+1]]<-data.frame(endpoint=a,other=b,covariance=cv,correlation=cv/(sa*sb))}
 selected<-e[o[1],];for(k in c('p','estimate','se','ordinary_lower','ordinary_upper','bonferroni_lower','bonferroni_upper'))summary[[paste0('unit09/selected/',k)]]<-selected[[k]]
 summary[['unit09/family/m']]<-6;summary[['unit09/family/alpha']]<-alpha;summary[['unit09/family/critical_ordinary']]<-q;summary[['unit09/family/critical_bonferroni']]<-qb;summary[['unit09/family/harmonic']]<-sum(1/(1:6));summary[['unit09/selected/index']]<-o[1]
 fr<-read('model-specs/unit09-fixtures.csv');fixtures<-list()
 for(cas in unique(fr$case)){r<-fr[fr$case==cas,];need(!anyDuplicated(r$endpoint),'duplicate endpoint fixture');pp<-as.numeric(r$p);adj<-adjust09(pp);row<-data.frame(case=cas,endpoint=r$endpoint,p=pp);for(meth in methods09){row[[meth]]<-adj[[meth]];row[[paste0('reject_',meth)]]<-as.integer(adj[[meth]]<=alpha)};fixtures[[length(fixtures)+1]]<-row}
 ex<-exact09(alpha);for(i in 1:nrow(ex$laws)){r<-ex$laws[i,];for(k in setdiff(names(r),c('law','method')))if(!is.na(r[[k]]))summary[[paste0('unit09/exact/',r$law,'/',r$method,'/',k)]]<-r[[k]]}
 dir.create(dirname(out),recursive=TRUE,showWarnings=FALSE);keys<-sort(names(summary));write(out,data.frame(key=keys,value=unlist(summary[keys],use.names=FALSE)));stem<-sub('\\.csv$','',out)
 tables<-list(people=do.call(rbind,people),endpoints=e,coefficients=do.call(rbind,coefs),cluster_scores=do.call(rbind,scores),covariance=do.call(rbind,covariance),fixtures=do.call(rbind,fixtures),laws=ex$laws,states=ex$states)
 for(n in names(tables))write(paste0(stem,'_',n,'.csv'),tables[[n]])
 cat('UNIT09_ROUTE_OK engine=actual_base_R selected=',selected$endpoint,' summaries=',length(summary),'\n',sep='')
}
if(sys.nframe()==0){a<-commandArgs(TRUE);main09(a[1],a[2])}
