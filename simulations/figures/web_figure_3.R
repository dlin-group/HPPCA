#!/usr/bin/env Rscript
# Web Figure 3 (Web Appendix E.1): Figure 1 with the Matern-5/2 kernel (second argument matern52).
# Rscript simulations/figures/web_figure_3.R [output_directory] [rbf|matern52] [dejavu|times]
# Copy of figure_1.R (unchanged) with a kernel argument (Matern-5/2 inputs from the run_experiment.py `matern`
# experiment) and a font argument. With rbf/dejavu it reproduces figure_1.R.
# Rebuilds the two-by-two Figure 1 used with imputation_boxplots_J10.pdf.
# Needs R with Cairo and DejaVu Sans, and the three data files next to this script.
# Source of entry-wise MCAR: figure_1_real.R, 1200 per-replicate estimates.
# Source of dropout: sim_results/4_2_s2_missingness_summary_20261125/
# cell_means.csv (selected C1, C2 and M1 columns), paired_differences.csv
# (M1-C2, four metrics). Both files summarize 100 seeds per cell. C1 is used
# only to verify units and the SE-to-SD transformation against raw MCAR runs.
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
base <- if (length(script)) dirname(normalizePath(sub("^--file=", "", script[1]))) else
        if (file.exists("simulations/figures/data/figure_1_rows.csv.gz")) normalizePath("simulations/figures") else getwd()
out <- if (length(cli)) cli[1] else file.path(base, "output", "figure1_revision")
kern <- if (length(cli)>1) cli[2] else "rbf"; stopifnot(kern %in% c("rbf","matern52"))
fontarg <- if (length(cli)>2) cli[3] else "dejavu"; stopifnot(fontarg %in% c("dejavu","times"))
sfx <- if (kern=="rbf") "" else "_matern52"
dir.create(out, recursive=TRUE, showWarnings=FALSE)
stopifnot(capabilities("cairo"))
datafile <- function(f) file.path(base, "data", f)
s2 <- read.csv(datafile(paste0("figure_1_s2_means",sfx,".csv")), stringsAsFactors=FALSE)
paired <- read.csv(datafile(paste0("figure_1_s2_paired",sfx,".csv")), stringsAsFactors=FALSE)
r <- read.csv(gzfile(datafile(if (kern=="rbf") "figure_1_rows.csv.gz" else "figure_1_rows_matern52.csv.gz")), stringsAsFactors=FALSE)
stopifnot(nrow(r)==1200L, all(r$n_orig==1000), all(r$p==50), all(r$tolerance==1e-4),
          all(r$sigma2_true==.25), all(r$kernel_method==(if (kern=="rbf") "gp_rbf_single_ell" else "gp_matern52_single_ell")),
          all(r$d1==r$d2), all(r$d1==ifelse(r$J==5,2,4)), all(r$converged %in% c(TRUE,"True")),
          all(as.numeric(unlist(strsplit(as.character(r$ell_true_sim),";",fixed=TRUE)))==10),
          nrow(s2)==12L, all(s2$n==100), all(table(s2$mechanism,s2$J,s2$rate)==1),
          all(s2$rate %in% c(.3,.5)), all(s2$J %in% c(5,10)), all(paired$n_pairs==100L),
          nrow(paired)==16L, all(paired$comparison=="M1-C2"),all(table(paired$metric,paired$J,paired$rate)==1))
r$miss <- round(100*r$missing_rate)
mcar <- do.call(rbind,lapply(split(r,list(r$J,r$miss),drop=TRUE),function(z){
  stopifnot(nrow(z)==100L,!anyDuplicated(z$seed))
  data.frame(mechanism="C1",J=z$J[1],miss=z$miss[1],n=nrow(z),
             angle1=mean(z$max_angle_W1_vs_true_deg),sd1=sd(z$max_angle_W1_vs_true_deg),
             angle2=mean(z$max_angle_W2_vs_true_deg),sd2=sd(z$max_angle_W2_vs_true_deg),
             sigma_bias=mean(z$sigma2_final)-.25,sigma_sd=sd(z$sigma2_final),
             ell_bias=mean(z$ell_final)-10,ell_sd=sd(z$ell_final))
}))
# Original Figure 1 uses signed bias in the original units (estimate minus truth),
# and empirical standard deviations, not relative bias or Monte Carlo standard errors.
s <- with(s2,data.frame(mechanism,J,miss=round(100*rate),n,
  angle1=max_angle_W1_mean,sd1=max_angle_W1_se*sqrt(n),
  angle2=max_angle_W2_mean,sd2=max_angle_W2_se*sqrt(n),
  sigma_bias=.25*sigma2_rel_bias_mean,sigma_sd=.25*sigma2_rel_bias_se*sqrt(n),
  ell_bias=10*ell_rel_bias_mean,ell_sd=10*ell_rel_bias_se*sqrt(n)))
key <- function(t) paste(t$J,t$miss)
mc <- subset(s,mechanism=="C1")
err <- max(abs(as.matrix(mc[,5:12])-as.matrix(mcar[match(key(mc),key(mcar)),5:12])))
stopifnot(is.finite(err),err<1e-10)
cols <- c("max_angle_W1","max_angle_W2","sigma2_rel_bias","ell_rel_bias")
for (i in seq_len(nrow(paired))) {
  q <- paired[i,]
  val <- s2[s2$J==q$J & s2$rate==q$rate,]
  x <- setNames(val[[paste0(q$metric,"_mean")]],val$mechanism)
  stopifnot(q$metric %in% cols, abs(x["C2"]-q$control_mean)<1e-10,
            abs(x["M1"]-x["C2"]-q$diff)<1e-10, abs(q$diff-1.96*q$se-q$ci_lo)<1e-9,
            abs(q$diff+1.96*q$se-q$ci_hi)<1e-9)
}
dat <- rbind(mcar, subset(s,mechanism!="C1"))
dat <- dat[order(dat$mechanism,dat$J,dat$miss),]
stopifnot(nrow(dat)==20L,sum(dat$n)==2000L,all(dat[,c("sd1","sd2","sigma_sd","ell_sd")]>0))
dat$description <- unname(c(C1="Entry-wise MCAR",C2="MCAR dropout",M1="MAR dropout")[dat$mechanism])
write.csv(dat,file.path(out,"plotted_values.csv"),row.names=FALSE)
message("Verified 32 overlapping MCAR means and SDs, max absolute error ",signif(err,3),
        ". Verified all 16 MAR vs MCAR dropout paired contrasts.")
print(subset(paired,metric=="max_angle_W1",select=c(J,rate,diff,ci_lo,ci_hi)),row.names=FALSE)
# As in Figure 2, use DejaVu Sans and the first two Set2 colors. The four
# headings identify the recovery measures. Each shares one axis across three
# adjacent mechanisms. Only entry-wise MCAR has a connected curve.
W <- 504; H <- 412
family <- if (fontarg=="dejavu") "DejaVu Sans" else "Times New Roman"; fsc <- if (fontarg=="dejavu") .84 else 1
set2 <- c("#72B6A1", "#E99675")
fmt <- function(v,k) {
  lab <- formatC(v,digits=k,format="f")
  if(k==1) lab <- sub("\\.0$","",lab)
  lab[abs(v)<1e-10] <- "0"
  sub("^-","\u2212",lab)
}
paint <- function(mono=FALSE) {
  fill <- if(mono) c("#252525","#FFFFFF") else c(set2[1],"#FFFFFF")
  # Give the fine outlines more contrast without changing the hue.
  edge <- if(mono) c("#252525","#505050") else rgb(t(col2rgb(set2))*.78,maxColorValue=255)
  stroke <- if(mono) edge else rgb(t(col2rgb(set2))*.9,maxColorValue=255)
  grid.newpage()
  pushViewport(viewport(xscale=c(0,W),yscale=c(H,0)))
  word <- function(x,y,lab,fs=10,rot=0,align="centre",face="plain",col="#131313") {
    font <- family
    if(face=="italic" && use_oblique && fontarg=="dejavu"){font <- "DejaVu Sans Oblique"; face <- "plain"}
    grid.text(lab,x,y,default.units="native",rot=rot,
              hjust=switch(align,left=0,right=1,centre=.5),vjust=.5,
              gp=gpar(fontfamily=font,fontsize=fs*fsc,col=col,fontface=face,lineheight=1.02))
  }
  seg <- function(x,y,x2,y2,col="#222222",width=.55,lt="solid") {
    grid.segments(x,y,x2,y2,default.units="native",
                  gp=gpar(col=col,lwd=width*96/72,lineend="butt",lty=lt))
  }
  dot <- function(x,y,h) {
    g <- gpar(fill=fill[h],col=edge[h],lwd=(if(h==1).57 else .75)*96/72)
    if(h==1) grid.circle(x,y,r=unit(2,"bigpts"),default.units="native",gp=g)
    else grid.rect(x,y,width=unit(3.42,"bigpts"),height=unit(3.42,"bigpts"),
                   default.units="native",gp=g)
  }
  # Show the population parameters in the headings and the estimators on the axes.
  title <- expression("Between-participant loading space"~bold(W)[1],
                      "Within-participant loading space"~bold(W)[2],
                      "Measurement error variance"~sigma^2,
                      "Length-scale"~"\u2113")
  ylabel <- list("Mean largest principal angle (\u00b0)","Mean largest principal angle (\u00b0)",
                 expression(paste("Bias of ",hat(sigma)^2)),expression(paste("Bias of ",hat("\u2113"))))
  ctr <- c("angle1","angle2","sigma_bias","ell_bias")
  spr <- c("sd1","sd2","sigma_sd","ell_sd")
  limits <- list(c(0,5),c(0,2.5),c(-.008,.002),c(-.15,.15))
  ticks <- list(0:5,seq(0,2.5,.5),seq(-.008,.002,.002),seq(-.15,.15,.05))
  # Matern-5/2: the length-scale estimates are more variable (mean +- SD reaches -0.18 and 0.21).
  if (kern=="matern52") { limits[[4]] <- c(-.25,.25); ticks[[4]] <- seq(-.2,.2,.1) }
  rates <- list(C1=c(0,10,30,50,70,90),C2=c(30,50),M1=c(30,50))
  group <- c("Entry-wise MCAR","MCAR\ndropout","MAR\ndropout")
  for(h in 1:2) {
    x <- c(112,262)[h]
    seg(x,11,x+19,11,stroke[h],.78,if(h==1)"solid" else "42")
    dot(x+9.5,11,h)
    lab <- if(h==1) expression(italic(J)==5*","~~(italic(d)[1]*","~italic(d)[2])==(2*","~2)) else
                       expression(italic(J)==10*","~~(italic(d)[1]*","~italic(d)[2])==(4*","~4))
    word(x+24,11,lab,10.6,align="left")
  }
  for(m in 1:4) {
    L <- if(m%%2) 50 else 305
    R <- L+193
    top <- if(m<3) 68 else 254
    bot <- if(m<3) 191 else 377
    lim <- limits[[m]]; tk <- ticks[[m]]
    Y <- function(v) bot-(bot-top)*(v-lim[1])/diff(lim)
    xpos <- list(C1=L+6.6+rates$C1*1.065,C2=L+c(122,141),M1=L+c(164,183))
    ax <- unlist(xpos,use.names=FALSE)
    heading <- bquote(bold(.(paste0("(",LETTERS[m],")")))~.(title[[m]]))
    # Compensate for the superscript when centering the panel C heading.
    title_y <- top - 34 - if (m == 3L) 1.7 else 0
    word(L-20,title_y,heading,11.6,align="left")
    word(L-43,(top+bot)/2,ylabel[[m]],10.35,rot=90)
    for(k in 1:3) word(mean(range(xpos[[k]])),top-15,group[k],9.3,face="italic",col="#444D55")
    # Repeat the rate labels within the two dropout groups and distinguish
    # their boundaries from the axes. Points for the two designs are offset horizontally.
    breaks <- L+c(111.5,152.5)
    seg(breaks,top-22,breaks,bot,"#BBC1C6",.49)
    if(m>2) seg(L,Y(0),R,Y(0),"#969B9F",.47,"33")
    seg(L,top,L,bot); seg(L,bot,R,bot)
    seg(L-2.75,Y(tk),L,Y(tk))
    word(L-5,Y(tk),fmt(tk,c(0,1,3,2)[m]),9.55,align="right")
    seg(ax,bot,ax,bot+2.75)
    word(ax,bot+9.0,unlist(rates,use.names=FALSE),9.3)
    if(m>2) word((L+R)/2,bot+26,"Missing entries (%)",10.7)
    for(k in 1:3) for(h in 1:2) {
      d <- dat[dat$mechanism==names(rates)[k] & dat$J==c(5,10)[h],]
      stopifnot(identical(as.numeric(d$miss),rates[[k]]))
      a <- d[[ctr[m]]]; b <- d[[spr[m]]]
      stopifnot(all(a-b>=lim[1]),all(a+b<=lim[2]))
      xx <- xpos[[k]] + c(-2.65,2.65)[h]
      y <- Y(a); upper <- Y(a+b); lower <- Y(a-b)
      if(k==1) grid.lines(xx,y,default.units="native",
                 gp=gpar(col=stroke[h],lwd=.81*96/72,lty=if(h==1)"solid" else "42",
                         lineend="butt",linejoin="round"))
      seg(xx,upper,xx,lower,stroke[h],.60)
      seg(xx-1.66,upper,xx+1.66,upper,stroke[h],.60)
      seg(xx-1.66,lower,xx+1.66,lower,stroke[h],.60)
      dot(xx,y,h)
    }
  }
  popViewport()
}
for (mono in c(FALSE,TRUE)){
  suffix <- if(mono) "_bw" else ""
  name <- file.path(out,paste0("parameter_recovery_mar",sfx,if(fontarg=="times")"_times" else "",suffix))
  cairo_pdf(paste0(name,".pdf"),width=W/72,height=H/72,family=family,bg="white")
  paint(mono);invisible(dev.off())
  png(paste0(name,".png"),width=W/72,height=H/72,units="in",res=300,type="cairo",bg="white")
  paint(mono);invisible(dev.off())
  # Preserve the grouped links from the previous figure gallery.
  for(ext in c(".pdf",".png")) {
    if (kern!="rbf" || fontarg!="dejavu") next
    dest <- file.path(out,paste0("parameter_recovery_mar_grouped",suffix,ext))
    stopifnot(file.copy(paste0(name,ext),dest,overwrite=TRUE))
  }
}
