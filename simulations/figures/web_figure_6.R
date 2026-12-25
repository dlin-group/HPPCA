#!/usr/bin/env Rscript
# Web Figure 6 (Web Appendix E.9): imputation error against the number of outcomes p.
# p as equally spaced categories, dodge +-0.08, markers/line types per method.
# Web Figure: imputation MSE as a function of the number of outcomes p.
# Run from the package root:
#   HPPCA_DEJAVU_DIR=<folder with DejaVuSans.ttf> Rscript simulations/figures/web_figure_6.R [output_directory]
# Input: data/figure_by_p_rows.csv.gz, per-replicate MSEs on missing entries, 30% MCAR,
# 100 replicates per cell
# sim_results/revision_summary_20261129/tables/all_case_method_rows.csv.gz
# (batches 0_5 [p=50] and 0_5b [p=10,30]: HPPCA-generated, participant-specific visit times;
#  0_6: LFM-generated; 0_7: multivariate Karhunen-Loeve). LFM curves are the shared-only predictions.
# Points are means over the 100 replicates, bars +-1 empirical SD. Column (A) uses a log axis;
# a lower bar end below the axis floor is cut at the floor.
font_dirs <- c(Sys.getenv("HPPCA_DEJAVU_DIR"),
  "/usr/share/fonts/truetype/dejavu", "/Library/Fonts", path.expand("~/Library/Fonts"))
font_dirs <- font_dirs[nzchar(font_dirs) & file.exists(file.path(font_dirs,"DejaVuSans.ttf"))]
if (length(font_dirs)) {
  tmpfc <- tempfile(fileext=".conf")
  writeLines(c('<?xml version="1.0"?>','<fontconfig>',
   paste0('<dir>',gsub("&","&amp;",font_dirs[1],fixed=TRUE),'</dir>'),
   paste0('<cachedir>',tempdir(),'</cachedir>'),'</fontconfig>'),tmpfc)
  Sys.setenv(FONTCONFIG_FILE=tmpfc)
}
suppressPackageStartupMessages({library(ggplot2); library(patchwork); library(grid)})
args <- commandArgs(trailingOnly=TRUE)
cmd <- grep("^--file=", commandArgs(FALSE), value=TRUE)
here <- if (length(cmd)) dirname(normalizePath(sub("^--file=","",cmd[1]))) else "simulations/figures"
out <- if (length(args)) args[1] else file.path(here,"output")
dir.create(out, recursive=TRUE, showWarnings=FALSE)
stopifnot(capabilities("cairo"))
family <- "DejaVu Sans"

d <- read.csv(file.path(here,"data","figure_by_p_rows.csv.gz"), stringsAsFactors=FALSE)
stopifnot(all(d$status=="completed"), all(abs(d$rate-.3)<1e-9), all(is.finite(d$mse)))
methods <- c("HPPCA","PPCA","mFPCA_covariance","mFPCA_inner-product","LFM_shared_PVE","LFM_shared_untrunc")
labels  <- c("HPPCA","PPCA","mFPCA (cov)","mFPCA (inner)","LFM (95%)","LFM (all)")
set2    <- c("#72B6A1","#E99675","#95A3C3","#DB96C0","#A2C865","#E5C849")
names(set2) <- labels
gen <- c("0_5"="A","0_5b"="A","0_6"="B","0_7"="C")
d$col <- gen[d$batch]
s <- aggregate(mse ~ col + J + p + method, d, function(v) c(n=length(v), m=mean(v), s=sd(v)))
s <- cbind(s[,1:4], as.data.frame(s$mse))
stopifnot(all(s$n==100), nrow(s)==3*2*3*6)
s$Method <- factor(labels[match(s$method,methods)], levels=labels)
s$x <- match(s$p, c(10,30,50)) + seq(-.08,.08,length.out=6)[as.integer(s$Method)]
shapes <- setNames(c(16,15,2,17,5,18), labels)
ltys <- setNames(c("solid","solid","dashed","solid","dashed","solid"), labels)
lwds <- setNames(c(.75,.45,.45,.45,.45,.45), labels)
write.csv(s[order(s$col,s$J,s$p,s$Method), c("col","J","p","method","n","m","s")],
          file.path(out,"imputation_by_p_plotted_values.csv"), row.names=FALSE)

# Style copied from figure_2_singleJ.R (main Figure 2): DejaVu Sans scaled .84,
# bold "(A)" plus plain heading above each column, L-shaped axes in #222222, light grey horizontal grid #E3E3E3,
# row labels on the right rotated -90, one shared y title on the left, 504 bp wide, Set2 colours.
fsc <- .84; ink <- "#131313"; axc <- "#222222"
heads <- c(A="HPPCA", B="LFM", C="Multivariate Karhunen–Loève")
panel <- function(cc, JJ) {
  z <- s[s$col==cc & s$J==JJ,]
  z$lo <- z$m - z$s; z$hi <- z$m + z$s
  logy <- cc=="A"
  zc <- s[s$col==cc,]
  if (logy) {
    lim <- c(min(zc$m)*0.8, max(zc$m + zc$s)*1.05)
    z$lo <- pmax(z$lo, lim[1])
  } else lim <- range(c(zc$m - zc$s, zc$m + zc$s))
  ttl <- if (JJ==5) bquote(bold(.(paste0("(",cc,")")))~~.(heads[[cc]])) else NULL
  g <- ggplot(z, aes(x, m, colour=Method)) +
    geom_hline(yintercept=-Inf) +
    geom_line(aes(linetype=Method, linewidth=Method)) +
    geom_errorbar(aes(ymin=lo, ymax=hi), width=.035, linewidth=.3) +
    geom_point(aes(shape=Method), size=1.8, stroke=.6) +
    scale_colour_manual(values=set2, drop=FALSE) +
    scale_shape_manual(values=shapes, drop=FALSE) +
    scale_linetype_manual(values=ltys, drop=FALSE) +
    scale_linewidth_manual(values=lwds, drop=FALSE) +
    scale_x_continuous(breaks=1:3, labels=c(10,30,50), limits=c(.75,3.25)) +
    labs(x=NULL, y=NULL, title=ttl) +
    theme_classic(base_size=9.3*fsc, base_family=family) +
    theme(axis.line=element_line(colour=axc, linewidth=.26),
          axis.ticks=element_line(colour=axc, linewidth=.24),
          axis.ticks.length=unit(2.9,"bigpts"),
          axis.text=element_text(colour=ink, size=9.3*fsc),
          panel.grid.major.y=element_line(colour="#E3E3E3", linewidth=.19),
          plot.title=element_text(size=11.3*fsc, hjust=.5, colour=ink, margin=margin(0,0,5,0)),
          legend.position="bottom", legend.title=element_blank(),
          legend.text=element_text(size=9.55*fsc, colour=ink),
          plot.margin=margin(3,6,3,3))
  fmt <- function(v) as.character(round(v,3))
  g <- if (logy) g + scale_y_log10(limits=lim, breaks=c(.25,.5,1,2,4), labels=fmt) else
       g + scale_y_continuous(limits=lim, labels=fmt)
  if (cc=="C") g <- g + scale_y_continuous(limits=lim, labels=fmt, sec.axis=dup_axis(name=bquote(italic(J)==.(JJ)), breaks=NULL, labels=NULL)) +
       theme(axis.title.y.right=element_text(angle=270, size=10.2*fsc, colour=ink, margin=margin(0,0,0,6)),
             axis.line.y.right=element_blank())
  g
}
p <- (panel("A",5) | panel("B",5) | panel("C",5)) / (panel("A",10) | panel("B",10) | panel("C",10)) +
  plot_layout(guides="collect") & theme(legend.position="bottom", legend.margin=margin(0,0,0,0)) &
  guides(colour=guide_legend(nrow=1, keywidth=unit(2.2,"lines")), shape=guide_legend(nrow=1), linetype=guide_legend(nrow=1), linewidth=guide_legend(nrow=1))
W <- 504/72; H <- 360/72
draw <- function() {
  grid.newpage()
  print(p, vp=viewport(x=.5+.012, width=.976, y=.5+.02, height=.96))
  grid.text("Mean MSE on missing entries", x=unit(7,"bigpts"), y=.56, rot=90,
            gp=gpar(fontfamily=family, fontsize=10.9*fsc, col=ink))
  grid.text(expression("Number of outcomes"~italic(p)), x=.52, y=unit(10,"bigpts"),
            gp=gpar(fontfamily=family, fontsize=10.2*fsc, col=ink))
}
nm <- "imputation_by_p"
cairo_pdf(file.path(out,paste0(nm,".pdf")), width=W, height=H, family=family, bg="white"); draw(); invisible(dev.off())
png(file.path(out,paste0(nm,".png")), width=W, height=H, units="in", res=300, type="cairo", bg="white"); draw(); invisible(dev.off())
