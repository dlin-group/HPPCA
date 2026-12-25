#!/usr/bin/env Rscript
# Figure 2 (Section 3.2; last argument 10) and Web Figure 5 (Web Appendix E.6; last argument 5): imputation error.
# HPPCA Figure 2, one visit count, one colour per method (seaborn Set2 style of the original boxplots).
# Run Rscript simulations/figures/figure_2.R simulations/figures/output/single_J simulations/figures/data ar1 kl 5
# R with grid, png and Cairo. Raw per-replicate MSEs for all three columns.
# The optional second argument is the directory containing the input CSV files.
suppressPackageStartupMessages(library(grid))
args <- commandArgs(trailingOnly=TRUE)
cmd <- grep("^--file=", commandArgs(FALSE), value=TRUE)
here <- if (length(cmd)) dirname(normalizePath(sub("^--file=", "", cmd[1]))) else getwd()
out <- if (length(args)) args[1] else file.path(here,"output")
sources <- c(file.path(here,"data"), file.path(getwd(),"simulations/figures/data"))
src <- if (length(args)>1) args[2] else sources[file.exists(file.path(sources,"figure_2_mse.csv.gz"))][1]
if (is.na(src)) stop("Cannot locate input data. Pass the data directory as the second argument.")
dir.create(out,recursive=TRUE,showWarnings=FALSE)
if (!capabilities("cairo")) stop("This figure needs an R build with Cairo.")
methods <- c("HPPCA","PPCA","mFPCA_covariance","mFPCA_inner-product",
             "LFM_shared_PVE","LFM_shared_untrunc")
labels <- c("HPPCA","PPCA","mFPCA (cov)","mFPCA (inner)","LFM (95%)","LFM (all)")
rates <- c(.1,.3,.5)
visits <- c(5L,10L)
# The two LFM predictions use only the shared processes. The truncation
# rule is applied when fitting, while conditioning uses the full covariance.
obs <- read.csv(file.path(src,"figure_2_mse.csv.gz"),stringsAsFactors=FALSE)
ref <- read.csv(file.path(src,"figure_2_reference.csv"),stringsAsFactors=FALSE)
ar <- if (length(args)>2L) match.arg(args[3],c("ar1","ar2")) else "ar1"
functional <- if (length(args)>3L) match.arg(args[4],c("kl","lfm")) else "kl"
batches <- c("0_5",ar,if (functional=="kl") "0_7" else "0_6")
headings <- c("HPPCA",if (ar=="ar1") "AR(1)" else "AR(2)",
              if (functional=="kl") "Multivariate Karhunen\u2013Lo\u00e8ve" else "LFM")
group <- function(z) with(z,paste(batch,J,rate,method,sep="/"))
use <- function(z) z[z$p==50 & z$batch %in% batches & z$method %in% methods,]
obs <- use(obs)
ref <- use(ref)
stopifnot(nrow(obs)==7200L,nrow(ref)==72L,all(obs$status=="completed"),
          all(is.finite(obs$mse)),all(obs$mse>0),all(ref$n==100L),
          !anyDuplicated(group(ref)), !anyDuplicated(paste(group(obs),obs$seed)))
# Exactly the same 100 data sets must be evaluated by every method in a panel.
stopifnot(all(table(with(obs,paste(batch,J,rate,case,sep="/")),obs$method)==1L))
# Quartiles on the MSE scale, using linear interpolation (R type 7).
# Whiskers are the most extreme observed points within 1.5 IQR of Q1 and Q3.
summarize_box <- function(x) {
  q <- unname(quantile(x,c(.25,.5,.75),type=7))
  d <- 1.5*(q[3]-q[1])
  outside <- x<q[1]-d | x>q[3]+d
  list(q=q,ends=range(x[!outside]),dots=x[outside],extent=range(x),
       summary=c(mean=mean(x),sd=sd(x),median=median(x)))
}
samples <- split(obs$mse,group(obs))
stopifnot(length(samples)==72L,all(lengths(samples)==100L),setequal(names(samples),group(ref)))
boxes <- lapply(samples,summarize_box)
check <- t(vapply(boxes[group(ref)],function(z) z$summary,numeric(3)))
err <- abs(check - as.matrix(ref[,c("mean","sd","median")]))
stopifnot(max(err)<1e-11)
message(sprintf("Checked %d MSEs in %d boxes. Maximum summary discrepancy %.3g.",
                nrow(obs),length(boxes),max(err)))
# The AR originals use linear axes. Preserve their box edges, whisker caps,
# median strokes and points at the calibrated positions in the supplied PNGs.
# No sample is simulated and neither the quartiles nor the whiskers are
# inferred from summary statistics. Numerical AR comparisons use mean_sd_ar.csv.
ar_ref <- read.csv(file.path(src,"mean_sd_ar.csv"),stringsAsFactors=FALSE)
ar_names <- c("HPPCA_gp_rbf_single_ell","PPCA_iid",methods[3:6])
stopifnot(nrow(ar_ref)==192L,all(ar_ref$n==100L))
ar_comp <- function(name) {
  t <- subset(ar_ref,method==name)
  setNames(t$mean,with(t,paste(kind,J,rho,rate)))
}
base_ar <- ar_comp(ar_names[1])
stopifnot(sum(ar_comp(ar_names[6])[names(base_ar)]<base_ar)==11L,
          all(vapply(ar_names[2:4],function(x) all(ar_comp(x)[names(base_ar)]>base_ar),TRUE)))
# Column B from the per-replicate AR results (data/ar_case_method_rows.csv.gz),
# joined exactly as in ar_boxplots_20261201_shared.py: J=10 HPPCA are the
# v1.1.0 refits, LFM is shared-only. Boxes are computed like columns A and C.
ar_rows <- read.csv(gzfile(file.path(src,"ar_case_method_rows.csv.gz")),stringsAsFactors=FALSE)
ar_rows$method[ar_rows$method=="HPPCA_gp_rbf_single_ell"] <- "HPPCA"
ar_rows$method[ar_rows$method=="PPCA_iid"] <- "PPCA"
ar_use <- ar_rows[ar_rows$kind==ar & ar_rows$method %in% methods &
                  (ar!="ar1" | abs(ar_rows$rho-.6)<1e-9),]
stopifnot(nrow(ar_use)==3600L, all(is.finite(ar_use$mse)), all(ar_use$mse>0))
ar_samples <- split(ar_use$mse,with(ar_use,paste(ar,J,round(rate,6),method,sep="/")))
stopifnot(length(ar_samples)==36L, all(lengths(ar_samples)==100L))
ar_box <- lapply(ar_samples,summarize_box)
chk <- vapply(names(ar_box),function(id) {
  p <- strsplit(id,"/")[[1]]; nm <- if (p[4]=="HPPCA") ar_names[1] else if (p[4]=="PPCA") ar_names[2] else p[4]
  rr <- ar_ref[ar_ref$kind==ar & ar_ref$J==as.integer(p[2]) & abs(ar_ref$rate-as.numeric(p[3]))<1e-9 &
               ar_ref$method==nm & (is.na(ar_ref$rho) | abs(ar_ref$rho-.6)<1e-9),]
  stopifnot(nrow(rr)==1L); abs(ar_box[[id]]$summary[["mean"]]-rr$mean)},0)
stopifnot(max(chk)<1e-10)
message(sprintf("Column B: %d real AR MSEs in %d boxes. Max mean discrepancy %.3g.",nrow(ar_use),length(ar_box),max(chk)))
boxes <- c(boxes,ar_box)

Jsel <- if (length(args)>4L) as.integer(args[5]) else 5L
stopifnot(Jsel %in% visits)
jj <- match(Jsel,visits)
get_box <- function(k,m,h) boxes[[paste(batches[k],Jsel,rates[m],methods[h],sep="/")]]
# Axis limits follow the boxes actually shown (one visit count), on the log scale.
cand <- c(.2,.22,.24,.25,.26,.27,.28,.29,.3,.31,.32,.33,.34,.35,.36,.38,.4,.45,.5,.6,.7,.8,.9,1,1.1,1.2,1.4,1.6,1.8,2,2.5,3,4,5,7,10,15,20,30,40)
axis_spec <- function(k,m) {
  ext <- range(unlist(lapply(1:6,function(h) get_box(k,m,h)$extent)))
  lr <- log(ext); pad <- .06*diff(lr)
  lim <- exp(lr+c(-pad,pad))
  nice <- c(.2,.25,.3,.4,.5,.7,1,1.5,2,3,5,10,20,30)
  if (lim[2]/lim[1] < 2.2) tk <- pretty(lim,n=4) else tk <- nice
  tk <- tk[tk>=lim[1] & tk<=lim[2]]
  list(lim=lim,ticks=tk,log=TRUE)
}
fmt <- function(v) as.character(round(v,3))
W <- 504
H <- 500
family <- if (length(args)>5L) args[6] else "Times New Roman"
suffix <- if (family=="Times New Roman") "" else "_origfont"
fsc <- if (family=="Times New Roman") 1 else .84  # DejaVu Sans runs wider than Times
# seaborn Set2 at saturation .75, as in the original boxplots.
set2 <- c("#72B6A1","#E99675","#95A3C3","#DB96C0","#A2C865","#E5C849")
grey <- c("#3A3A3A","#5A5A5A","#7A7A7A","#9A9A9A","#BABABA","#E0E0E0")
edge <- "#4D4D4D"
paint <- function(mono=FALSE) {
  fill <- if (mono) grey else set2
  grid.newpage()
  pushViewport(viewport(xscale=c(0,W),yscale=c(H,0)))
  word <- function(x,y,lab,fs=10,rot=0,align="centre",face="plain") {
    grid.text(lab,x,y,default.units="native",rot=rot,
              hjust=switch(align,left=0,right=1,centre=.5),vjust=.5,
              gp=gpar(fontfamily=family,fontsize=fs*fsc,col="#131313",fontface=face))
  }
  seg <- function(x,y,x2,y2,col="#222222",width=.55) {
    grid.segments(x,y,x2,y2,default.units="native",
                  gp=gpar(col=col,lwd=width*96/72,lineend="butt"))
  }
  rect <- function(x,y1,w,y2,fg,bg) {
    grid.rect(x,(y1+y2)/2,width=unit(w,"bigpts"),height=unit(abs(y2-y1),"bigpts"),
              default.units="native",gp=gpar(fill=bg,col=fg,lwd=.55*96/72,linejoin="mitre"))
  }
  top <- 34; bottom <- H-63; gap <- 15
  ph <- (bottom-top-2*gap)/3
  pw <- 129.5
  left <- c(38,197.5,351)
  word(if (fsc<1) 6.5 else 8.9,(top+bottom)/2,"MSE on missing entries (log scale)",10.9,rot=90)
  for (k in 1:3) {
    L <- left[k]; R <- L+pw
    lab <- bquote(bold(.(paste0("(",LETTERS[k],")")))~~.(headings[k]))
    if (k==2 && ar=="ar1") lab <- expression(bold("(B)")~~"AR(1),"~rho==0.6)
    word((L+R)/2,18,lab,if (nchar(headings[k])>19) 10.5 else 11.3)
    for (m in 1:3) {
      T0 <- top+(m-1)*(ph+gap); B <- T0+ph
      if (k==3) word(W-10,(T0+B)/2,paste0(100*rates[m],"% missing"),10.2,rot=-90)
      spec <- axis_spec(k,m)
      lim <- log(spec$lim)
      Y <- function(v) B-ph*(log(v)-lim[1])/diff(lim)
      tk <- spec$ticks; keep <- rep(TRUE,length(tk)); last <- Inf
      for (i in seq_along(tk)) { y0 <- Y(tk[i]); if (abs(last-y0)<13) keep[i] <- FALSE else last <- y0 }
      spec$ticks <- tk[keep]
      yy <- Y(spec$ticks)
      seg(L,yy,R,yy,"#E3E3E3",.4)
      seg(L,T0,L,B); seg(L,B,R,B)
      seg(L-2.9,yy,L,yy,"#222222",.5)
      word(L-4.9,yy,fmt(spec$ticks),9.3,align="right")
      centers <- L+((1:6)-.5)*pw/6
      seg(centers,B,centers,B+2.7,"#222222",.5)
      if (m==3) word(centers+.7,B+5.4,labels,9.55,rot=55,align="right")
      for (h in 1:6) {
        z <- get_box(k,m,h)
        stopifnot(!is.null(z), z$extent[1]>spec$lim[1], z$extent[2]<spec$lim[2])
        x <- centers[h]; bw <- 13.5
        q <- Y(z$q); ends <- Y(z$ends)
        seg(x,ends,x,q[c(1,3)],edge,.55)
        seg(x-bw*.25,ends,x+bw*.25,ends,edge,.55)
        rect(x,q[1],bw,q[3],edge,fill[h])
        seg(x-bw/2,q[2],x+bw/2,q[2],edge,.85)
        if (length(z$dots)) grid.points(rep(x,length(z$dots)),Y(z$dots),pch=18,
                          size=unit(2.6,"bigpts"),default.units="native",gp=gpar(col=edge))
      }
    }
  }
  popViewport()
}
for (mono in c(FALSE,TRUE)) {
  nm <- paste0("imputation_boxplots_J",Jsel,suffix,if (mono) "_bw" else "")
  cairo_pdf(file.path(out,paste0(nm,".pdf")),width=W/72,height=H/72,
            family=family,bg="white",onefile=TRUE)
  paint(mono)
  invisible(dev.off())
  png(file.path(out,paste0(nm,".png")),width=W/72,height=H/72,
      units="in",res=300,type="cairo",bg="white")
  paint(mono)
  invisible(dev.off())
}
