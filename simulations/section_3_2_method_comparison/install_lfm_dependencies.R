#!/usr/bin/env Rscript
# Usage: Rscript --vanilla install_lfm_dependencies.R /absolute/local/R/library
args <- commandArgs(trailingOnly=TRUE)
if (length(args) != 1L) stop("Supply the local R library directory")
lib <- normalizePath(args[1], mustWork=FALSE)
dir.create(lib, recursive=TRUE, showWarnings=FALSE)
.libPaths(c(lib, .libPaths()))
downloads <- file.path(lib, "downloads")
dir.create(downloads, showWarnings=FALSE)
pins <- c(matrixcalc="1.0-6", face="0.1-8", mfaces="0.1-4", jsonlite="2.0.0")
md5 <- c(matrixcalc="3b7acd84cfbe8085fab05d2f40ff0c79",
         face="d7d318a52240fb2a3e00d032e890ca37", mfaces="67972c16990a3f4496c446b82f911917")
for (nm in names(pins)) {
  if (requireNamespace(nm, quietly=TRUE) && packageVersion(nm) == package_version(pins[[nm]])) next
  filename <- paste0(nm, "_", pins[[nm]], ".tar.gz")
  archive <- file.path(downloads, filename)
  if (!file.exists(archive)) {
    urls <- c(paste0("https://cran.r-project.org/src/contrib/", filename),
              paste0("https://cran.r-project.org/src/contrib/Archive/", nm, "/", filename))
    ok <- FALSE
    for (url in urls) {
      status <- try(download.file(url, archive, mode="wb", quiet=FALSE), silent=TRUE)
      if (!inherits(status, "try-error") && status == 0L) {ok <- TRUE; break}
    }
    if (!ok) stop("Cannot download ", filename)
  }
  if (nm %in% names(md5) && unname(tools::md5sum(archive)) != md5[[nm]])
    stop("Source archive checksum mismatch for ", filename)
  install.packages(archive, lib=lib, repos=NULL, type="source")
}
writeLines(capture.output(sessionInfo()), file.path(lib, "lfm_sessionInfo.txt"))
message("Installed pinned LFM R dependencies in ", lib)
