#!/usr/bin/env Rscript
# Web Figure 4 (Web Appendix E.2): sample size, parameter recovery and run time.
# Sample size study. HPPCA uses 100 replicates at n=250-2000
# (S5 seeds 1-10 plus 11-100 from sim_results/4_6_s5_nscaling_hppca_seeds11_100_20261216; n=1000 from the
# 100 fits in irregular_20260929_section3_2, same design) and the 10 S5 seeds at n=4000. Previous version: s5_sample_size_v1.R.
# No job is launched.
# Run Rscript simulations/figures/web_figure_4.R [output_directory]
# Inputs are the frozen HPPCA results from sim_results/4_6_s5_nscaling_20261128.
# Compute sample SDs and angle means from individual fits. Time fields are in seconds.
# This script uses only R base packages and grid. It does not edit the manuscript.
# Permit a local font folder on macOS when Cairo has no system DejaVu Sans.
# This configuration applies only to the plotting process.
font_dirs <- c(Sys.getenv("HPPCA_DEJAVU_DIR"),
  "/usr/share/fonts/truetype/dejavu", "/Library/Fonts", path.expand("~/Library/Fonts"))
font_dirs <- font_dirs[nzchar(font_dirs) & file.exists(file.path(font_dirs,"DejaVuSans.ttf")) & file.exists(file.path(font_dirs,"DejaVuSans-Bold.ttf"))]
use_oblique <- length(font_dirs)>0L && file.exists(file.path(font_dirs[1],"DejaVuSans-Oblique.ttf"))
if (length(font_dirs)) {
  tmpfc <- tempfile(fileext=".conf")
  writeLines(c('<?xml version="1.0"?>','<fontconfig>',
   paste0('<dir>',gsub("&","&amp;",font_dirs[1],fixed=TRUE),'</dir>'),
   '<match target="scan"><test name="file" compare="contains"><string>DejaVuSans-Oblique.ttf</string></test>',
   '<edit name="family" mode="prepend"><string>DejaVu Sans Oblique</string></edit></match>',
   paste0('<cachedir>',tempdir(),'</cachedir>'),'</fontconfig>'),tmpfc)
  Sys.setenv(FONTCONFIG_FILE=tmpfc)
}
suppressPackageStartupMessages(library(grid))
cli <- commandArgs(trailingOnly = TRUE)
script <- grep("^--file=", commandArgs(FALSE), value = TRUE)
root <- if(length(script)) dirname(normalizePath(sub("^--file=","",script[1]))) else "simulations/figures"
out <- if(length(cli)) cli[1] else file.path(root,"output","s5_sample_size")
dir.create(out,recursive=TRUE,showWarnings=FALSE)
stopifnot(capabilities("cairo"))
a <- read.csv(file.path(root,"data","s5_recovery_runs_100.csv"))
stopifnot(nrow(a)==410L,all(table(a$n)==c(100,100,100,100,10)),!anyDuplicated(paste(a$n,a$seed)))
s <- do.call(rbind,lapply(split(a,a$n),function(x) data.frame(
    n=x$n[1],replicates=nrow(x),
    W1_angle_mean_deg=mean(x$max_angle_W1_vs_true_deg),W1_angle_sd_deg=sd(x$max_angle_W1_vs_true_deg),
    W2_angle_mean_deg=mean(x$max_angle_W2_vs_true_deg),W2_angle_sd_deg=sd(x$max_angle_W2_vs_true_deg),
    sigma2_mean=mean(x$sigma2_final),sigma2_sd=sd(x$sigma2_final),
    ell_mean=mean(x$ell_final),ell_sd=sd(x$ell_final))))
t <- read.csv(file.path(root,"data","s5_timing_100.csv"))
# Timing panels use only runs on Intel Xeon E5-2680 (v3 and v4) nodes,
# so that times are comparable across n; recovery panels keep all runs.
t <- t[grepl("E5-2680",t$cpu_model),]
stopifnot(all(table(t$n)==c(59,88,20,90,10)))
s <- s[order(s$n),]
# The 10-seed summaries (data/s5_recovery_10.csv) still match the seeds 1-10 subset at n=4000.
ref <- read.csv(file.path(root,"data","s5_recovery_10.csv"))
stopifnot(max(abs(as.matrix(s[s$n==4000,])-as.matrix(ref[ref$n==4000,]))) < 5.01e-8)
stopifnot(all(s$n==c(250,500,1000,2000,4000)),all(s$replicates==c(100,100,100,100,10)),
          nrow(t)==267L,all(t$iteration_num>0),!anyDuplicated(paste(t$n,t$seed)),
          setequal(t$n,s$n),
          all(t$em_seconds>=t$e_step_seconds+t$m_step_seconds),
          all(t$fit_predict_seconds>=t$em_seconds))
# Compute the median of each run's sum of E- and M-step times per iteration.
# Pooling iterations across replicates would overweight slow-to-converge fits.
med <- function(x) vapply(s$n,function(k) median(x[t$n==k]),numeric(1))
s$per_iteration_s <- med((t$e_step_seconds+t$m_step_seconds)/t$iteration_num)
s$total_min <- med(t$fit_predict_seconds)/60
s$sigma2_bias <- s$sigma2_mean-.25
s$ell_bias <- s$ell_mean-10
write.csv(s,file.path(out,"s5_plotted_values.csv"),row.names=FALSE)
cat("Observed slope of median E + M time per iteration:",coef(lm(log(per_iteration_s)~log(n),s))[2],"\n")
# Check the five-method timing table and print the slopes for the Web Appendix.
bench <- read.csv(file.path(root,"data","s5_methods.csv"))
stopifnot(nrow(bench)==25L,all(bench$replicates==10L),all(table(bench$n,bench$method)==1))
h <- subset(bench,method=="HPPCA")
# The five-method table keeps 10 replicates per method; HPPCA is compared only at n=4000.
stopifnot(all(h$n==s$n),abs(h$median_fit_predict_seconds[h$n==4000]-s$total_min[s$n==4000]*60)<1e-4)
# The figure stops at n=2000 (100 replicates at every n shown).
s <- s[s$n<=2000,]; t <- t[t$n<=2000,]
stopifnot(all(s$replicates==100))
write.csv(s,file.path(out,"s5_plotted_values.csv"),row.names=FALSE)
cat("Slope of median E + M time per iteration, n<=2000:",coef(lm(log(per_iteration_s)~log(n),s))[2],"\n")
for (model in unique(bench$method)){
  z <- subset(bench,method==model)
  cat(model,"total time slope",coef(lm(log(median_fit_predict_seconds)~log(n),z))[2],"\n")
}
# Each log-log reference passes through the corresponding observed value at n=1000.
# They are visual guides. The total number of EM iterations can vary with n.
W <- 504; H <- 438
family <- "DejaVu Sans"; ink <- "#17191B"; muted <- "#444D55"
word <- function(x,y,lab,fs=9,align="centre",face="plain",col=ink,rot=0){
  grid.text(lab,x,y,default.units="native",rot=rot,
            hjust=switch(align,left=0,right=1,centre=.5),vjust=.5,
            gp=gpar(fontfamily=family,fontsize=fs,col=col,fontface=face,lineheight=1.1))
}
seg <- function(x,y,x2,y2,col="#292B2C",w=.53,lt="solid"){
  grid.segments(x,y,x2,y2,default.units="native",
       gp=gpar(col=col,lwd=w*96/72,lineend="butt",lty=lt))
}
draw <- function(mono=FALSE){
  fill <- if(mono)"#232323" else "#72B6A1"
  edge <- if(mono)"#111111" else "#347765"
  guide <- if(mono)"#686868" else "#CF714F"
  dot <- function(x,y){
    grid.circle(x,y,r=unit(2.45,"bigpts"),default.units="native",
                gp=gpar(fill=fill,col=edge,lwd=.72))
  }
  pushViewport(viewport(xscale=c(0,W),yscale=c(H,0)))
  dot(110,10)
  word(118,10,"HPPCA",8.9,align="left")
  seg(172,10,193,10,guide,1.12,"43")
  word(199,10,expression("Reference rates"~~italic(n)^{-1/2}~"(A–D)"~~"and"~~italic(n)~"(E)"),8.9,align="left")
  title <- expression("Between-participant loading space"~bold(W)[1],
                      "Within-participant loading space"~bold(W)[2],
                      "Measurement error variance"~sigma^2,
                      "Length-scale"~"\u2113",
                      "Time per EM iteration",
                      "Total run time")
  yy <- list("Mean angle (\u00b0)","Mean angle (\u00b0)",
             expression("SD"~"(\u00d7" * 10^{-3} * ")"),"Empirical SD",
             "Median (s)","Median (min)")
  vals <- list(s$W1_angle_mean_deg,s$W2_angle_mean_deg,1000*s$sigma2_sd,
               s$ell_sd,s$per_iteration_s,s$total_min)
  ranges <- list(c(1.15,5.6),c(.32,1.45),c(.55,2.3),c(.038,.18),
                 c(.17,2.6),c(9,110))
  ticks <- list(c(1.25,2.5,5),c(.5,1),c(1,2),c(.05,.1),
                c(.2,.4,.8,1.6),c(10,20,40,80))
  for(m in seq_len(6)){
    left <- if(m%%2) 45 else 299
    right <- left+195
    top <- 49 + 134*floor((m-1)/2)
    bottom <- top+90
    pos <- function(v) bottom-90*(log2(v)-log2(ranges[[m]][1]))/diff(log2(ranges[[m]]))
    xx <- left+8+(right-left-16)*log2(s$n/250)/3
    a <- vals[[m]]; y <- pos(a)
    stopifnot(all(y>top+2.5),all(y<bottom-2.5))
    head <- bquote(bold(.(paste0("(",LETTERS[m],")")))~.(title[[m]]))
    word(left-20,top-12-if(m==3)1.7 else 0,head,9.65,align="left")
    word(left-35,(top+bottom)/2,yy[[m]],8.8,rot=90)
    tk <- ticks[[m]];yt <- pos(tk)
    seg(left,top,left,bottom)
    seg(left,bottom,right,bottom)
    seg(left-2.7,yt,left,yt)
    word(left-5.2,yt,as.character(tk),8.15,align="right")
    seg(xx,bottom,xx,bottom+2.8)
    word(xx,bottom+10,as.character(s$n),8.25)
    if(m<=5){
      rate <- if(m<5) -.5 else 1
      ref <- a[s$n==1000]*(s$n/1000)^rate
      yr <- pos(ref)
      stopifnot(min(yr)>=top,max(yr)<=bottom)
      seg(xx[1],yr[1],xx[length(xx)],tail(yr,1),guide,1.08,"44")
    } else {
      grid.lines(xx,y,default.units="native",gp=gpar(col=edge,lwd=1.1,linejoin="round"))
    }
    dot(xx,y)
  }
  word(252,430,expression("Number of participants"~italic(n)),9.45)
  popViewport()
}
summary_table <- function(){
  pushViewport(viewport(xscale=c(0,504),yscale=c(152,0)))
  x <- c(20,82,143,222,311,395,471)
  seg(0,1,504,1,ink,.85)
  word(mean(x[2:3]),12,"Mean angle (\u00b0)",8.6,face="bold")
  word(mean(x[4:5]),12,"Empirical SD",8.6,face="bold")
  word(mean(x[6:7]),12,"Median time",8.6,face="bold")
  seg(c(49,184,357),22,c(176,346,504),22,"#818B91",.48)
  headers <- expression(italic(n),bold(W)[1],bold(W)[2],hat(sigma)^2,hat("\u2113"),
                        "Iteration (s)","Total (min)")
  for(i in seq_along(x)) word(x[i],32,headers[i],8.5)
  seg(0,42,504,42,ink,.56)
  for(i in seq_len(nrow(s))){
   vals <- c(s$n[i],sprintf("%.2f",s$W1_angle_mean_deg[i]),sprintf("%.2f",s$W2_angle_mean_deg[i]),
             sprintf("%.5f",s$sigma2_sd[i]),sprintf("%.3f",s$ell_sd[i]),
             sprintf("%.3f",s$per_iteration_s[i]),sprintf("%.1f",s$total_min[i]))
   word(x,54+18*(i-1),vals,8.7)
  }
  seg(0,138,504,138,ink,.85)
  popViewport()
}
new_page <- function(width,height){
  grid.newpage()
  pushViewport(viewport(xscale=c(0,width),yscale=c(height,0)))
}
for(mono in c(FALSE,TRUE)){
 name <- file.path(out,paste0("s5_sample_size",if(mono)"_bw" else ""))
 cairo_pdf(paste0(name,".pdf"),width=W/72,height=H/72,family=family,bg="white")
 grid.newpage(); draw(mono);invisible(dev.off())
 png(paste0(name,".png"),width=W/72,height=H/72,units="in",res=300,type="cairo",bg="white")
 grid.newpage(); draw(mono);invisible(dev.off())
}
# A one-page comparison for the authors. The manuscript would use one display.
cairo_pdf(file.path(out,"s5_figure_or_table.pdf"),width=564/72,height=795/72,family=family,bg="white")
new_page(564,795)
word(30,26,"Sample size, parameter recovery and run time",16,align="left",face="bold")
word(30,49,"RBF kernel  \u00b7  5 irregular visits  \u00b7  50 outcomes  \u00b7  30% entry-wise MCAR  \u00b7  10 replicates per sample size",8.9,align="left",col=muted)
seg(30,65,534,65,"#707B80",.6)
pushViewport(viewport(x=unit(30,"bigpts"),y=unit(795-76,"bigpts"),width=unit(W,"bigpts"),height=unit(H,"bigpts"),just=c("left","top")))
draw();popViewport()
word(30,532,"Both axes use logarithmic scales. The dashed lines pass through the observations at n = 1000.",8.55,align="left",col=muted)
word(30,560,"Table alternative",10.6,align="left",face="bold")
pushViewport(viewport(x=unit(30,"bigpts"),y=unit(795-575,"bigpts"),width=unit(W,"bigpts"),height=unit(152,"bigpts"),just=c("left","top")))
summary_table();popViewport()
word(30,734,"Angles are the largest principal angles between estimated and true loading spaces. SDs are computed across",8.35,align="left",col=muted)
word(30,747,"replicates. Iteration time is the sum of the E- and M-step times divided by the number of iterations in each fit.",8.35,align="left",col=muted)
word(30,760,"Total time includes preparation, initialization, fitting and prediction on three CPU cores. It excludes data generation",8.35,align="left",col=muted)
word(30,773,"and separate likelihood diagnostics. The two displays summarize the same 50 fits.",8.35,align="left",col=muted)
popViewport();invisible(dev.off())
