#!/usr/bin/env Rscript
# Web Figure 1 (Web Appendix E.1): parameter recovery under five missingness mechanisms.
# Web Figure 1, Web Appendix E.1. Four direct summaries by missingness mechanism.
# Run Rscript simulations/figures/web_figure_1.R [optional_output_directory].
# The four variables and error bars follow the main manuscript's Figure 1.
# Input from 4_2_s2_missingness_summary_20261125: cell_means.csv and
# paired_differences.csv (the latter is used only to verify the data).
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
        if (file.exists("simulations/figures/data/web_figure_1_means.csv")) normalizePath("simulations/figures") else getwd()
out <- if (length(cli)) cli[1] else base
dir.create(out, recursive=TRUE, showWarnings=FALSE)
s2 <- read.csv(file.path(base,"data","web_figure_1_means.csv"),stringsAsFactors=FALSE)
p <- read.csv(file.path(base,"data","web_figure_1_paired.csv"),stringsAsFactors=FALSE)
stopifnot(nrow(s2)==20L, all(s2$n==100), all(table(s2$mechanism,s2$J,s2$rate)==1),
          setequal(s2$mechanism,c("C1","C2","M1","M2","M3")),setequal(s2$rate,c(.3,.5)),
          setequal(s2$J,c(5,10)),nrow(p)==64L,all(p$n_pairs==100),
          all(table(p$comparison,p$J,p$rate,p$metric)==1))
for(i in seq_len(nrow(p))) {
  z <- p[i,]
  d <- subset(s2,J==z$J & rate==z$rate)
  codes <- strsplit(z$comparison,"-",fixed=TRUE)[[1]]
  x <- setNames(d[[paste0(z$metric,"_mean")]],d$mechanism)
  stopifnot(abs(x[codes[2]]-z$control_mean)<1e-10,
            abs(x[codes[1]]-x[codes[2]]-z$diff)<1e-10)
}
# Back-transform the relative biases and their SDs, using variance 0.25 and scale 10.
# SEs here are Monte Carlo standard errors of the means over 100 replicates.
s <- with(s2,data.frame(mechanism,J,miss=round(100*rate),n,
  angle1=max_angle_W1_mean,sd1=max_angle_W1_se*sqrt(n),
  angle2=max_angle_W2_mean,sd2=max_angle_W2_se*sqrt(n),
  sigma_bias=.25*sigma2_rel_bias_mean,sigma_sd=.25*sigma2_rel_bias_se*sqrt(n),
  ell_bias=10*ell_rel_bias_mean,ell_sd=10*ell_rel_bias_se*sqrt(n)))
dat <- s[order(s$mechanism,s$J,s$miss),]
stopifnot(nrow(dat)==20,all(dat[,c("sd1","sd2","sigma_sd","ell_sd")]>0))
write.csv(dat,file.path(out,"plotted_values.csv"),row.names=FALSE)
W <- 544; H <- 434
family <- "DejaVu Sans"; fsc <- .84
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
  # Show the population parameters in the headings and the estimators on the axes.
  title <- expression("Between-participant loading space"~bold(W)[1],
                      "Within-participant loading space"~bold(W)[2],
                      "Measurement error variance"~sigma^2,
                      "Length-scale"~"\u2113")
  ylabel <- list("Largest principal angle (\u00b0)","Largest principal angle (\u00b0)",
                 expression(paste("Bias of ",hat(sigma)^2)),expression(paste("Bias of ",hat("\u2113"))))
  ctr <- c("angle1","angle2","sigma_bias","ell_bias")
  spr <- c("sd1","sd2","sigma_sd","ell_sd")
  limits <- list(c(0,5),c(.30,.85),c(-.0025,.001),c(-.155,.155))
  ticks <- list(0:5,seq(.3,.8,.1),seq(-.002,.001,.001),seq(-.15,.15,.05))
  # Group by what determines missingness. Keep the three dropout designs adjacent.
  design <- data.frame(code=c("C1","C2","M1","M2","M3"),
                       mechanism=c("MCAR","MCAR","MAR","MNAR","MNAR"),
                       pattern=c("Entry-wise","Dropout","Dropout","Dropout","Self-masking"),
                       width=c(45,38,38,38,52),stringsAsFactors=FALSE)
  stopifnot(identical(unique(dat$mechanism), design$code),sum(design$width)==211)
  rates <- c(30,50)
  for(h in 1:2) {
    x <- c(134,283)[h]
    dot(x,11,h)
    lab <- if(h==1) expression(italic(J)==5*","~~(italic(d)[1]*","~italic(d)[2])==(2*","~2)) else
                       expression(italic(J)==10*","~~(italic(d)[1]*","~italic(d)[2])==(4*","~4))
    word(x+9,11,lab,10.6,align="left")
  }
  for(m in 1:4) {
    L <- if(m%%2) 50 else 324
    R <- L+211
    top <- if(m<3) 77 else 275
    bot <- top+123
    lim <- limits[[m]]; tk <- ticks[[m]]
    Y <- function(v) bot-(bot-top)*(v-lim[1])/diff(lim)
    edges <- L+c(0,cumsum(design$width))
    groups <- edges[-1]-design$width/2
    xpos <- lapply(groups,function(g)g+c(-9.5,9.5))
    ax <- unlist(xpos,use.names=FALSE)
    heading <- bquote(bold(.(paste0("(",LETTERS[m],")")))~.(title[[m]]))
    word(L-20,top-43-if(m==3)1 else 0,heading,11.45,align="left")
    word(L-43,(top+bot)/2,ylabel[[m]],10.35,rot=90)
    for(mech in unique(design$mechanism)) {
      member <- which(design$mechanism==mech)
      left <- edges[min(member)]; right <- edges[max(member)+1]
      word((left+right)/2,top-25,mech,10.5,face="italic",col="#414D56")
      seg(left+3,top-17,right-3,top-17,"#B8C2C9",.5)
    }
    word(groups,top-10,design$pattern,8.9,col="#36424B")
    for(k in seq_len(nrow(design)-1L)) {
      between <- design$mechanism[k]!=design$mechanism[k+1]
      seg(edges[k+1],top-if(between) 30 else 15,edges[k+1],bot,
          if(between) "#909DA6" else "#CFD5D9",if(between) .7 else .46)
    }
    if(m>2) seg(L,Y(0),R,Y(0),"#969B9F",.47,"33")
    seg(L,top,L,bot);seg(L,bot,R,bot)
    seg(L-2.75,Y(tk),L,Y(tk))
    word(L-5,Y(tk),fmt(tk,c(0,1,3,2)[m]),9.55,align="right")
    seg(ax,bot,ax,bot+2.75)
    word(ax,bot+9,rep(rates,nrow(design)),9.3)
    if(m>2) word((L+R)/2,bot+26,"Missing entries (%)",10.7)
    for(k in seq_len(nrow(design))) for(h in 1:2) {
      d <- dat[dat$mechanism==design$code[k] & dat$J==c(5,10)[h],]
      stopifnot(identical(as.numeric(d$miss),rates))
      a <- d[[ctr[m]]]; b <- d[[spr[m]]]
      stopifnot(all(a-b>=lim[1]),all(a+b<=lim[2]))
      xx <- xpos[[k]]+c(-2.6,2.6)[h]
      y <- Y(a); upper <- Y(a+b);lower <- Y(a-b)
      seg(xx,upper,xx,lower,stroke[h],.64)
      seg(xx-1.64,upper,xx+1.64,upper,stroke[h],.64)
      seg(xx-1.64,lower,xx+1.64,lower,stroke[h],.64)
      dot(xx,y,h)
    }
  }
  popViewport()
}
for (mono in c(FALSE,TRUE)){
  suffix <- if(mono) "_bw" else ""
  name <- file.path(out,paste0("web_figure_1_preview",suffix))
  cairo_pdf(paste0(name,".pdf"),width=W/72,height=H/72,family=family,bg="white")
  paint(mono);invisible(dev.off())
  png(paste0(name,".png"),width=W/72,height=H/72,units="in",res=300,type="cairo",bg="white")
  paint(mono);invisible(dev.off())
}
