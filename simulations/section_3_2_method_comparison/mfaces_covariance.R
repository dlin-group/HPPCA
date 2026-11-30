#!/usr/bin/env Rscript
# Sparse covariance stage for the LFM_mFACEs adaptation. See LFM_mFACEs.md.
# Uses the published GPL-3 mfaces package; does not modify its installation.

lfm_r_versions <- function() {
  pins <- c(mfaces="0.1-4", face="0.1-8", matrixcalc="1.0-6")
  for (nm in names(pins)) {
    if (!requireNamespace(nm, quietly=TRUE)) stop("Missing R package: ", nm)
    if (utils::packageVersion(nm) != package_version(pins[[nm]]))
      stop("Expected ", nm, " ", pins[[nm]], "; install the pinned LFM dependencies.")
  }
  if (!requireNamespace("jsonlite", quietly=TRUE)) stop("Missing R package: jsonlite")
  pkgs <- c(names(pins), "Matrix", "mgcv", "jsonlite")
  list(R=R.version.string, packages=setNames(lapply(pkgs, function(nm)
    as.character(utils::packageVersion(nm))), pkgs))
}

# Local copies of package functions keep the original installation untouched.
# The same basis must be used for every outcome and every outcome pair. In the
# original package its boundaries depend on each pair's observed times.
lfm_mfaces_function <- function(basis_size, degree=3L) {
  ns <- asNamespace("mfaces")
  scope <- new.env(parent=ns)
  segments <- basis_size-degree
  if (segments < 1) stop("Too few basis functions")
  common_knots <- seq(-degree, segments+degree)/segments * 1.002 - 0.001
  fixed_knots <- function(argvals, knots, knots.option, p) {
    if (p != degree) stop("Inconsistent spline degree")
    common_knots
  }
  scope$construct.knots <- fixed_knots
  for (nm in c("mface.sparse", "face.sparse.inner", "bps")) {
    fun <- get(nm, envir=ns)
    environment(fun) <- scope
    assign(nm, fun, envir=scope)
  }
  # mfaces 0.1-4 only enumerates subjects observed in outcome 1. This loses
  # legitimate products between other outcomes when outcome 1 is all missing.
  count <- 0L
  replace_subjects <- function(expr) {
    if (identical(expr, quote(unique(W[[1]]$subj)))) {
      count <<- count+1L
      return(quote(sort(unique(unlist(lapply(W, function(x) x$subj), use.names=FALSE)))))
    }
    if (is.call(expr)) for (ii in seq_along(expr)) expr[ii] <- list(replace_subjects(expr[[ii]]))
    expr
  }
  body(scope$mface.sparse) <- replace_subjects(body(scope$mface.sparse))
  if (count != 1L) stop("mfaces subject-index patch no longer matches upstream")
  # Empty pairs contribute no rows. Their zero group sizes must also be removed
  # before iGCV constructs the per-subject row ranges (R's a:b is not empty).
  original_bps <- scope$bps
  scope$bps <- function(y, x, z, N2, ...) {
    N2 <- N2[N2 > 0]
    if (length(N2) < 2L || sum(N2) != length(y))
      stop("An outcome pair has insufficient shared subjects for covariance estimation")
    original_bps(y=y, x=x, z=z, N2=N2, ...)
  }
  # The mean smoother uses the same domain; its own subject-based smoothing
  # parameter selection is still face::pspline's original implementation.
  mean_scope <- new.env(parent=asNamespace("face"))
  mean_scope$construct.knots <- fixed_knots
  scope$pspline <- face::pspline
  environment(scope$pspline) <- mean_scope
  list(fit=scope$mface.sparse, knots=common_knots, degree=degree)
}

lfm_covariance_main <- function(args) {
  if (length(args) != 2L) stop("Use mfaces_covariance.R CONFIG.json OUTPUT_DIRECTORY")
  config <- jsonlite::read_json(args[1], simplifyVector=TRUE)
  if (!is.null(config$r_library) && nzchar(config$r_library))
    .libPaths(c(config$r_library, .libPaths()))
  versions <- lfm_r_versions()
  out <- args[2]
  dir.create(out, recursive=TRUE, showWarnings=FALSE)
  obs <- read.csv(config$observations)
  times <- as.numeric(config$times)
  if (any(!is.finite(obs$y)) || any(!is.finite(obs$argvals)))
    stop("Only finite observed entries may be supplied")
  if (any(obs$argvals < 0 | obs$argvals > 1) || any(times < 0 | times > 1))
    stop("Times must be normalized to the common [0,1] domain")
  W <- lapply(seq_len(config$p), function(k) {
    d <- obs[obs$outcome == k, c("argvals", "subj", "y")]
    d <- d[order(d$subj, d$argvals), ]
    if (length(unique(d$subj)) < 3L) stop("Too few observed subjects in outcome ", k)
    d
  })
  unique_counts <- vapply(W, function(x) length(unique(x$argvals)), integer(1))
  q <- min(config$basis_size, unique_counts)
  if (q < 4L) stop("Cubic spline estimation requires >=4 distinct observed times in every outcome")
  shim <- lfm_mfaces_function(q)
  # This grid defines a common discrete L2 inner product. It is an integration
  # grid, not synthetic observations. More grid points add no observed data.
  grid <- seq(0, 1, length.out=max(41L, 4L*q+1L))
  B <- splines::spline.des(shim$knots, grid, ord=4)$design
  gram_values <- eigen(crossprod(B)/nrow(B), symmetric=TRUE, only.values=TRUE)$values
  if (min(gram_values) <= max(gram_values)*1e-12) stop("Rank-deficient spline Gram matrix")
  warns <- character()
  started <- proc.time()
  fitted <- withCallingHandlers(shim$fit(W, argvals.new=grid, knots=q-3L,
      center=TRUE, p=3L, calculate.scores=FALSE, pve=0.99,
      search.length=config$search_length), warning=function(w) {
        warns <<- c(warns, conditionMessage(w)); invokeRestart("muffleWarning")
      })
  timing <- proc.time()-started
  theta <- as.matrix(fitted$Theta)
  if (any(!is.finite(theta))) stop("Nonfinite mFACEs covariance")
  eig <- eigen(theta, symmetric=TRUE, only.values=TRUE)$values
  if (min(eig) < -1e-8*max(1, max(abs(eig)))) stop("mFACEs covariance is not PSD")
  basis <- splines::spline.des(shim$knots, times, ord=4)$design %*% fitted$G_invhalf
  means <- do.call(cbind, lapply(fitted$fit, function(f)
    as.numeric(predict(f$fit_mean, times))))
  noise <- vapply(fitted$fit, function(f) as.numeric(f$sigma2), numeric(1))
  if (any(!is.finite(means)) || any(!is.finite(noise)) || any(noise <= 0))
    stop("Invalid mFACEs mean/noise estimate")
  write_matrix <- function(x, name) write.table(x, file.path(out, name), sep=",",
      row.names=FALSE, col.names=FALSE, quote=FALSE)
  write_matrix(theta, "theta.csv")
  write_matrix(basis, "basis.csv")
  write_matrix(means, "means.csv")
  write_matrix(noise, "noise.csv")
  # Small fixed-grid evaluations (normalized time) for saved eigenfunctions.
  basis_grid <- B %*% fitted$G_invhalf
  means_grid <- do.call(cbind, lapply(fitted$fit, function(f)
    as.numeric(predict(f$fit_mean, grid))))
  write_matrix(grid, "grid.csv")
  write_matrix(basis_grid, "basis_grid.csv")
  write_matrix(means_grid, "means_grid.csv")
  pair_subjects <- vapply(combn(seq_len(config$p), 2, simplify=FALSE), function(pair)
    length(intersect(unique(W[[pair[1]]]$subj), unique(W[[pair[2]]]$subj))), integer(1))
  diag <- list(versions=versions, basis_size=q, degree=3L, integration_grid=grid,
      fit_elapsed_seconds=unname(timing["elapsed"]),
      fit_cpu_seconds=unname(timing["user.self"]+timing["sys.self"]),
      warnings=unique(warns), noise_floor_count=sum(noise <= 1e-6),
      min_pair_subjects=min(pair_subjects), max_pair_subjects=max(pair_subjects),
      patches=c("union of observed subject IDs", "remove zero cross-product group sizes",
                "common spline domain and basis; limit basis size to observed time support"),
      covariance="mfaces Theta: PSD signal covariance in its common orthonormal spline basis; excludes measurement noise")
  jsonlite::write_json(diag, file.path(out, "diagnostics.json"), auto_unbox=TRUE, pretty=TRUE)
  # No R model object (.rds) is saved; OUTPUT_DIRECTORY is the caller's
  # node-local temporary directory, which the Python caller removes.
}

if (sys.nframe() == 0L) {
  args <- commandArgs(trailingOnly=TRUE)
  # Read the optional library path before loading jsonlite (normally in R's
  # base environment here); --versions LIB is also used by the Python driver.
  if (length(args) >= 1L && args[1] == "--versions") {
    if (length(args) == 2L && nzchar(args[2])) .libPaths(c(args[2], .libPaths()))
    cat(jsonlite::toJSON(lfm_r_versions(), auto_unbox=TRUE))
  } else {
    lfm_covariance_main(args)
  }
}
