# Independent base-R ordinal likelihood, nlm and score/information refinement.
args <- commandArgs(trailingOnly=TRUE)
unit05_run <- function(root,out) {
 need <- function(ok,text) if(!isTRUE(ok)) stop(text,call.=FALSE)
 input <- function(path) read.csv(path,colClasses='character',check.names=FALSE,na.strings=NULL)
 B <- input(file.path(root,'data/anchor_baseline.csv'));P <- input(file.path(root,'data/anchor_participants.csv'));F <- input(file.path(root,'data/anchor_followup.csv'));F <- F[F$wave_month=='3',]
 for (tab in list(B,P,F)) need(!anyDuplicated(tab$student_id),'duplicate ID')
 need(setequal(B$student_id,F$student_id),'missing followup ID');B <- B[order(B$student_id),];F <- F[match(B$student_id,F$student_id),];ip <- match(B$student_id,P$student_id)
 need(!anyNA(ip) && all(B$college_id==P$college_id[ip]),'college join mismatch');need(all(B$offer %in% c('0','1')),'invalid offer');need(all(F$responded %in% c('0','1')),'response invalid')
 respond <- as.integer(F$responded);need(all((respond==1 & F$mode %in% c('online','paper')) | (respond==0 & F$mode=='' & F$st2=='')),'response/mode inconsistency');need(all(F$st2 %in% c('','1','2','3','4','5')),'ordinal category invalid')
 z <- as.integer(B$offer);inc <- respond==1 & F$st2!='';paper <- as.integer(F$mode=='paper');group <- z*2+paper;C <- matrix(0,4,5)
 for(i in which(inc)) C[group[i]+1,as.integer(F$st2[i])] <- C[group[i]+1,as.integer(F$st2[i])]+1
 need(all(C>0),'dense-cell pilot requires all cells positive')
 X2 <- cbind(c(0,0,1,1),c(0,1,0,1));X3 <- rbind(c(0,0,0),diag(3))
 natural <- function(q) c(cumsum(c(q[1],exp(q[2:4]))),q[-(1:4)])
 evaluate <- function(t,counts,X) {
  need(all(is.finite(t)) && max(abs(t))<30 && min(diff(t[1:4]))>1e-7,'threshold or parameter boundary')
  d <- length(t);ll <- 0;g <- numeric(d);H <- matrix(0,d,d);prob <- matrix(0,4,5)
  for(i in 1:4) {
   eta <- t[1:4]-sum(t[-(1:4)]*X[i,]);u <- c(0,plogis(eta),1);f <- u*(1-u);fp <- f*(1-2*u);prob[i,] <- diff(u);need(min(prob[i,])>1e-13,'invalid category probability')
   for(j in 1:5) {
    D <- numeric(d);D2 <- matrix(0,d,d)
    if(j<=4) { k <- j;D[k] <- D[k]+f[k+1];D[5:d] <- D[5:d]-f[k+1]*X[i,];D2[k,k] <- D2[k,k]+fp[k+1];D2[k,5:d] <- D2[k,5:d]-fp[k+1]*X[i,];D2[5:d,k] <- D2[5:d,k]-fp[k+1]*X[i,];D2[5:d,5:d] <- D2[5:d,5:d]+fp[k+1]*tcrossprod(X[i,]) }
    if(j>1) { k <- j-1;D[k] <- D[k]-f[k+1];D[5:d] <- D[5:d]+f[k+1]*X[i,];D2[k,k] <- D2[k,k]-fp[k+1];D2[k,5:d] <- D2[k,5:d]+fp[k+1]*X[i,];D2[5:d,k] <- D2[5:d,k]+fp[k+1]*X[i,];D2[5:d,5:d] <- D2[5:d,5:d]-fp[k+1]*tcrossprod(X[i,]) }
    p <- prob[i,j];n <- counts[i,j];ll <- ll+n*log(p);g <- g+n*D/p;H <- H+n*(tcrossprod(D)/p^2-D2/p)
   }
  }
  list(ll=ll,score=g,info=H,prob=prob)
 }
 fit <- function(counts,X) {
  cumulative <- cumsum(colSums(counts))[1:4]/sum(counts);a <- qlogis(cumulative);q0 <- c(a[1],log(diff(a)));solutions <- list()
  for(start in list(c(0,0),c(.2,-.2),c(-.2,.2))) {
   initial <- c(q0,if(ncol(X)==2) start else c(start[2],start[1],sum(start)))
   objective <- function(q) {
    ans <- tryCatch(evaluate(natural(q),counts,X),error=function(e) NULL)
    if(is.null(ans)) return(1e100)
    val <- -ans$ll;gn <- ans$score;attr(val,'gradient') <- -c(sum(gn[1:4]),exp(q[2])*sum(gn[2:4]),exp(q[3])*sum(gn[3:4]),exp(q[4])*gn[4],gn[-(1:4)]);val
   }
   opt <- nlm(objective,initial,gradtol=1e-9,steptol=1e-10,iterlim=500,check.analyticals=FALSE)
   t <- natural(opt$estimate)
   for(it in 1:40) {
    ev <- evaluate(t,counts,X);if(max(abs(ev$score))<1e-10) break
    step <- solve(ev$info,ev$score);scale <- 1
    for(ls in 1:70) {
     trial <- tryCatch(evaluate(t+scale*step,counts,X),error=function(e) NULL)
     if(!is.null(trial) && trial$ll>=ev$ll-1e-10) break
     scale <- scale/2
    }
    need(ls<70,'ordinal score refinement failed');t <- t+scale*step
   }
   ev <- evaluate(t,counts,X);need(max(abs(ev$score))<1e-7,'ordinal score nonconvergence');need(min(eigen(ev$info,symmetric=TRUE,only.values=TRUE)$values)>1e-7,'information nonpositive')
   ev$t <- t;ev$V <- solve(ev$info);solutions[[length(solutions)+1]] <- ev
  }
  need(diff(range(sapply(solutions,function(s)s$ll)))<1e-8 && max(sapply(solutions,function(s)max(abs(s$t-solutions[[1]]$t))))<1e-7,'multiple starts disagree')
  solutions[[which.max(sapply(solutions,function(s)s$ll))]]
 }
 A <- fit(C,X2);G <- fit(C,X3);v <- numeric();put <- function(name,value) {v[name] <<- as.numeric(value)}
 for(kind in c('additive','group')) {
  a <- if(kind=='additive') A else G;labels <- c(paste0('alpha',1:4),if(kind=='additive') c('beta_offer','beta_paper') else c('shift_01','shift_10','shift_11'));put(paste0(kind,'/loglik'),a$ll)
  for(j in seq_along(a$t)) {put(paste0(kind,'/',labels[j]),a$t[j]);put(paste0(kind,'/se_',labels[j]),sqrt(a$V[j,j]))}
  for(j in seq_along(a$t)) for(k in seq_along(a$t)) put(paste0(kind,'/cov_',j-1,'_',k-1),a$V[j,k])
  put(paste0(kind,'/minimum_probability'),min(a$prob));put(paste0(kind,'/minimum_threshold_gap'),min(diff(a$t[1:4])))
 }
 for(k in 1:2) {j <- k+4;label <- c('offer','paper')[k];se <- sqrt(A$V[j,j]);put(paste0('additive/or_',label),exp(A$t[j]));put(paste0('additive/or_',label,'_lo'),exp(A$t[j]-qnorm(.975)*se));put(paste0('additive/or_',label,'_hi'),exp(A$t[j]+qnorm(.975)*se));put(paste0('additive/p_',label),2*pnorm(-abs(A$t[j]/se)))}
 saturated <- sum(C*log(C/rowSums(C)));lr1 <- max(0,2*(G$ll-A$ll));lr9 <- max(0,2*(saturated-G$ll));put('saturated/loglik',saturated);put('diagnostic/additivity_lr',lr1);put('diagnostic/additivity_p',pchisq(lr1,1,lower.tail=FALSE));put('diagnostic/additivity_df',1);put('diagnostic/parallel_lr',lr9);put('diagnostic/parallel_p',pchisq(lr9,9,lower.tail=FALSE));put('diagnostic/parallel_df',9);put('diagnostic/total_deviance',lr1+lr9)
 put('n/roster',nrow(B));put('n/responded',sum(respond));put('n/item',sum(inc));put('n/missing',sum(!inc));put('n/colleges',length(unique(B$college_id)))
 for(k in 0:1) {
  ii <- z==k;N <- sum(ii);ni <- sum(inc[ii]);nr <- sum(respond[ii]);high <- sum(as.integer(F$st2[ii & inc])>=4)
  vv <- c(n=N,responded=nr,item_n=ni,high_n=high,response_rate=nr/N,item_rate=ni/N,observed_high=high/ni,bound_lo=high/N,bound_hi=(high+N-ni)/N)
  for(name in names(vv)) put(paste0('arm',k,'/',name),vv[name])
 }
 put('bounds/diff_lo',v['arm1/bound_lo']-v['arm0/bound_hi']);put('bounds/diff_hi',v['arm1/bound_hi']-v['arm0/bound_lo'])
 for(k in 0:1) for(cut in 1:4) {online <- C[2*k+1,];paperrow <- C[2*k+2,];put(paste0('empirical/z',k,'/k',cut,'/paper_or'),(sum(paperrow[(cut+1):5])/sum(paperrow[1:cut]))/(sum(online[(cut+1):5])/sum(online[1:cut])))}
 w <- sum(C[c(2,4),])/sum(C);put('adjusted/paper_weight',w);grad <- matrix(0,2,6)
 for(k in 0:1) {
  mixed <- (1-w)*A$prob[2*k+1,]+w*A$prob[2*k+2,]
  for(j in 1:5) put(paste0('adjusted/z',k,'/p',j),mixed[j])
  put(paste0('adjusted/z',k,'/high'),sum(mixed[4:5]))
  for(p in 0:1) {ww <- if(p==1) w else 1-w;f <- plogis(A$t[3]-A$t[5]*k-A$t[6]*p);f <- ww*f*(1-f);grad[k+1,3] <- grad[k+1,3]-f;grad[k+1,5] <- grad[k+1,5]+f*k;grad[k+1,6] <- grad[k+1,6]+f*p}
 }
 d <- v['adjusted/z1/high']-v['adjusted/z0/high'];dg <- grad[2,]-grad[1,];se <- sqrt(sum(dg*(A$V%*%dg)));put('adjusted/high_difference',d);put('adjusted/se_high_difference',se);put('adjusted/high_difference_lo',d-qnorm(.975)*se);put('adjusted/high_difference_hi',d+qnorm(.975)*se)
 F0 <- input(file.path(root,'model-specs/unit05-fixture.csv'));CF <- matrix(0,4,5)
 for(i in 1:nrow(F0)) CF[2*as.integer(F0$offer[i])+as.integer(F0$paper[i])+1,as.integer(F0$category[i])] <- as.integer(F0$count[i])
 for(kind in c('additive','group')) {a <- fit(CF,if(kind=='additive') X2 else X3);put(paste0('fixture/',kind,'/loglik'),a$ll);for(j in seq_along(a$t)) put(paste0('fixture/',kind,'/parameter',j-1),a$t[j])}
 dir.create(dirname(out),recursive=TRUE,showWarnings=FALSE);options(digits=17);write.csv(data.frame(key=sort(names(v)),value=unname(v[sort(names(v))])),out,row.names=FALSE)
 audit <- data.frame(student_id=B$student_id,college_id=B$college_id,offer=z,responded=respond,mode=F$mode,st2_raw=F$st2,fit_included=as.integer(inc),stringsAsFactors=FALSE)
 for(j in 1:5) audit[[paste0('prob',j)]] <- ifelse(inc,A$prob[group+1,j],NA_real_)
 write.csv(audit,sub('\\.csv$','_people.csv',out),row.names=FALSE,na='')
 rows <- list();for(i in 1:4) for(j in 1:5) rows[[length(rows)+1]] <- data.frame(group=i-1,offer=(i-1)%/%2,paper=(i-1)%%2,category=j,count=C[i,j],observed=C[i,j]/sum(C[i,]),fitted_additive=A$prob[i,j],fitted_group=G$prob[i,j])
 write.csv(do.call(rbind,rows),sub('\\.csv$','_groups.csv',out),row.names=FALSE);cat('UNIT05_BASE_R_OK\n');invisible(list(evaluate=evaluate,fit=fit,X2=X2,X3=X3))
}
if(sys.nframe()==0) tryCatch(unit05_run(args[1],args[2]),error=function(e){cat('UNIT05_BASE_R_ERROR ',conditionMessage(e),'\n',sep='',file=stderr());quit(status=1)})
