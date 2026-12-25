#!/usr/bin/env Rscript
# Web Figure 2 (Web Appendix E.1): imputation under five missingness mechanisms.
# Web Figure 2. Imputation under five missingness mechanisms.
# Rscript simulations/figures/web_figure_2.R [output_directory]
# Source: 4_2_s2_missingness_summary_20261125/cell_means.csv. The original analysis
# computed each MSE within a replicate, averaging squared errors over the specified mask.
# 'item' uses only missing items at attended visits. 'all' includes all missing entries.
# The latter is taken directly from the simulation output. No reweighting of group means.
# Bars are +/- one empirical SD across 100 replicates, as in Web Figure 1.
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
base <- if(length(script)) dirname(normalizePath(sub("^--file=", "", script[1]))) else
        if(file.exists("simulations/figures/data/web_figure_2_direct.csv")) normalizePath("simulations/figures") else getwd()
out <- if(length(cli)) cli[1] else file.path(base,"output","web_figure_2")
dir.create(out,recursive=TRUE,showWarnings=FALSE)
means <- read.csv(file.path(base,"data","web_figure_2_direct.csv"),stringsAsFactors=FALSE)
codes <- c("C1","C2","M1","M2","M3")
rates <- c(30,50)
stopifnot(nrow(means)==20L, all(means$n==100), setequal(means$mechanism,codes),
          all(table(means$mechanism,means$J,means$rate)==1), setequal(means$J,c(5,10)))
means$miss <- round(100*means$rate)
means <- means[order(match(means$mechanism,codes),means$miss,means$J),]
itemOnly <- means$mechanism %in% c("C1","M3")
stopifnot(all(means$mse_item_est_mean[itemOnly]==means$mse_all_est_mean[itemOnly]),
          all(means$mse_all_est_mean[!itemOnly]>means$mse_item_est_mean[!itemOnly]))
# The simulation summary reports the Monte Carlo SE as SD / sqrt(n).
for (v in c("item","all")) {
  means[[paste0(v,"_sd")]] <- means[[paste0("mse_",v,"_est_se")]]*sqrt(means$n)
}
write.csv(means,file.path(out,"plotted_values.csv"),row.names=FALSE)
# Entry-wise MCAR and self-masking leave all scheduled visits in the design.
stopifnot(all(means$realized_whole_visit_missing_mean[itemOnly]==0),
          all(means$item_sd[itemOnly]==means$all_sd[itemOnly]),
          all(abs(means$realized_item_missing_in_attended_mean[!itemOnly]-.10)<.001),
          all(means$realized_whole_visit_missing_mean[!itemOnly]>0))
W <- 544; H <- 241
family <- "DejaVu Sans"; fsc <- .87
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
    if(face=="italic" && use_oblique){font <- "DejaVu Sans Oblique"; face <- "plain"}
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
  # Legend and the order of missingness mechanisms follow Web Figure 1.
  for(h in 1:2) {
    x <- c(132,284)[h]
    dot(x,10,h)
    lab <- if(h==1) expression(italic(J)==5*","~~(italic(d)[1]*","~italic(d)[2])==(2*","~2)) else
                       expression(italic(J)==10*","~~(italic(d)[1]*","~italic(d)[2])==(4*","~4))
    word(x+9,10,lab,10.6,align="left")
  }
  for (panel in 1:2) {
    scope <- c("item","all")[panel]
    lab <- c("Missing items at attended visits","All missing entries")[panel]
    L <- c(42,313)[panel]
    e <- L+c(0,cumsum(c(46,41,41,41,55)))
    R <- e[6]
    mids <- (e[1:5]+e[2:6])/2
    top <- 76; bot <- 205
    if (scope=="item") {
      lim <- c(.26,.31); tk <- seq(.26,.31,.01); prec <- 2
    } else {
      lim <- c(0,4); tk <- 0:4; prec <- 0
    }
    Y <- function(v) bot-(bot-top)*(v-lim[1])/diff(lim)
    title <- bquote(bold(.(paste0("(",LETTERS[panel],")")))~.(lab))
    word(L-16,31,title,11.7,align="left")
    for(j in 1:3) {
      left <- e[c(1,3,4)[j]]; right <- e[c(3,4,6)[j]]
      word((left+right)/2,50,c("MCAR","MAR","MNAR")[j],10.8,face="italic",col="#414D56")
      seg(left+2.5,58,right-2.5,58,"#ADB9C2",.56)
    }
    word(mids,65.9,c("Entry-wise","Dropout","Dropout","Dropout","Self-masking"),9.0,col="#263744")
    seg(e[c(3,4)],44,e[c(3,4)],bot,"#95A3AC",.7)
    seg(e[c(2,5)],60,e[c(2,5)],bot,"#CFD5D9",.5)
    word(L-c(35,24)[panel],(top+bot)/2,"Imputation MSE",10.55,rot=90)
    seg(L,top,L,bot);seg(L,bot,R,bot)
    seg(L-2.75,Y(tk),L,Y(tk))
    word(L-5.5,Y(tk),fmt(tk,prec),9.65,align="right")
    word((L+R)/2,232,"Total missing entries (%)",10.65)
    for(j in 1:5) {
      ax <- mids[j]+c(-10,10)
      seg(ax,bot,ax,bot+2.75)
      word(ax,bot+9.7,rates,9.5)
      for(h in 1:2) {
        a <- means[means$mechanism==codes[j] & means$J==c(5,10)[h],]
        stopifnot(identical(as.numeric(a$miss),rates))
        m <- a[[paste0("mse_",scope,"_est_mean")]]
        sd <- a[[paste0(scope,"_sd")]]
        lo <- Y(m-sd); hi <- Y(m+sd)
        stopifnot(all(sd>0),all(lo<=bot),all(hi>=top))
        xx <- ax+c(-2.9,2.9)[h]
        seg(xx,hi,xx,lo,stroke[h],.69)
        seg(xx-1.75,hi,xx+1.75,hi,stroke[h],.69)
        seg(xx-1.75,lo,xx+1.75,lo,stroke[h],.69)
        dot(xx,Y(m),h)
      }
    }
  }
  popViewport()
}
for (mono in c(FALSE,TRUE)) {
  suffix <- if(mono) "_bw" else ""
  name <- file.path(out,paste0("fig_s2_imputation_direct",suffix))
  cairo_pdf(paste0(name,".pdf"),width=W/72,height=H/72,family=family,bg="white")
  paint(mono);invisible(dev.off())
  png(paste0(name,".png"),width=W/72,height=H/72,units="in",res=300,type="cairo",bg="white")
  paint(mono);invisible(dev.off())
}
