#!/usr/bin/env Rscript
# New per-run CSVs contain scenario metadata; never infer it from filenames.
args <- commandArgs(trailingOnly = TRUE)
opts <- list(comparison_dir=file.path("sim_results", "sim_comparison_section_3_2"),
             hppca_dir=file.path("sim_results", "results_hppca_init"), output_dir=NULL)
if (length(args) %% 2 != 0) stop("Use --comparison_dir DIR --hppca_dir DIR [--output_dir DIR]")
if (length(args)) for (i in seq(1, length(args), by=2)) {
  key <- sub("^--", "", args[i])
  if (!(key %in% names(opts))) stop("Unknown argument: ", args[i])
  opts[[key]] <- args[i+1]
}
if (is.null(opts$output_dir)) opts$output_dir <- file.path(opts$comparison_dir, "summary")
dir.create(opts$output_dir, recursive=TRUE, showWarnings=FALSE)
comparison <- list.files(opts$comparison_dir, pattern="^compare_metrics_partial_.*\\.csv$", recursive=TRUE, full.names=TRUE)
hppca <- list.files(opts$hppca_dir, pattern="_results\\.csv$", recursive=TRUE, full.names=TRUE)
if (!length(comparison) || !length(hppca)) stop("Both comparison and HPPCA per-run CSVs are required.")
require_columns <- function(x, columns, file) {
  absent <- setdiff(columns, names(x))
  if (length(absent)) stop("Missing columns in ", file, ": ", paste(absent, collapse=", "),
                           ". Select outputs from the instrumented simulation scripts.")
}
read_comparison <- function(file) {
  x <- read.csv(file, stringsAsFactors=FALSE, check.names=FALSE)
  require_columns(x, c("method","seed","n","J","p","d1","d2","r","s","km","ell", "status","mse_missing","total_time"), file)
  x$source_file <- file
  x
}
read_hppca <- function(file) {
  x <- read.csv(file, stringsAsFactors=FALSE, check.names=FALSE)
  require_columns(x, c("seed","n_orig","J","p","d1","d2","missing_rate","sigma2_true","kernel_method", "ell_true_sim","mse_missing_hppca","num_missing_entries","converged","total_time"), file)
  x$method <- "HPPCA"
  mapping <- c(n_orig="n", missing_rate="r", sigma2_true="s", kernel_method="km",
               mse_missing_hppca="mse_missing", num_missing_entries="num_missing", mae_missing_hppca="mae_missing")
  for (old in names(mapping)) if (old %in% names(x)) x[[mapping[[old]]]] <- x[[old]]
  x$ell <- suppressWarnings(as.numeric(sub(";.*", "", x$ell_true_sim)))
  x$ell[x$km == "gp_iid"] <- NA_real_
  x$ell_vector <- x$ell_true_sim
  if (!("status" %in% names(x))) x$status <- "completed"
  x$source_file <- file
  x
}
parts <- c(lapply(comparison, read_comparison), lapply(hppca, read_hppca))
all_names <- unique(unlist(lapply(parts, names)))
parts <- lapply(parts, function(x) { for (name in setdiff(all_names, names(x))) x[[name]] <- NA; x[all_names] })
raw <- do.call(rbind, parts)
write.csv(raw, file.path(opts$output_dir, "ALL_runs_combined.csv"), row.names=FALSE, na="")
# This file is now an output, rather than an undocumented required input.
write.csv(raw[raw$method == "HPPCA", ], file.path(opts$output_dir, "ALL_hppca_runs_combined_hppca_correct.csv"), row.names=FALSE, na="")
raw$kernel_parameter_key <- vapply(seq_len(nrow(raw)), function(i) {
  if (raw$km[i] == "gp_iid") return("None")
  if (grepl("single_ell", raw$km[i])) return(as.character(raw$ell[i]))
  text <- gsub("[^0-9eE+.;,-]", "", raw$ell_vector[i])
  paste(sort(as.numeric(strsplit(text, "[,;]")[[1]])), collapse=";")
}, character(1))
keys <- c("method","n","J","p","d1","d2","r","s","km","kernel_parameter_key")
# CV-selected L may vary across replicates and must not split a scenario into
# separate summaries. The selection RULE and candidate set define the method.
keys <- c(keys, intersect(c("init_method", "tolerance", "lfm_rank_selection",
                           "lfm_candidate_ranks", "lfm_pve"), names(raw)))
key_values <- lapply(raw[keys], function(x) ifelse(is.na(x), "None", as.character(x)))
indices <- split(seq_len(nrow(raw)), do.call(paste, c(key_values, sep="|")))
safe_mean <- function(x) if (length(x)) mean(x) else NA_real_
safe_sd <- function(x) if (length(x)>1) sd(x) else NA_real_
summary <- lapply(indices, function(ii) {
  x <- raw[ii, , drop=FALSE]
  out <- x[1, keys, drop=FALSE]
  completed <- x$status == "completed"
  conv <- tolower(as.character(x$converged))
  out$n_recorded <- nrow(x)
  out$n_completed <- sum(completed)
  out$n_failed <- sum(x$status == "failed")
  out$n_nonconverged <- sum(completed & conv %in% c("false", "0"))
  out$n_convergence_unreported <- sum(completed & is.na(x$converged))
  for (metric in intersect(c("mse_missing","mae_missing","signal_mse_missing","total_time","fit_predict_seconds","peak_process_tree_rss_mib_sampled"), names(x))) {
    values <- x[[metric]][completed & is.finite(x[[metric]])]
    out[[paste0(metric,"_n")]] <- length(values)
    out[[paste0(metric,"_mean")]] <- safe_mean(values)
    out[[paste0(metric,"_sd")]] <- safe_sd(values)
    out[[paste0(metric,"_mcse")]] <- safe_sd(values)/sqrt(length(values))
  }
  out
})
write.csv(do.call(rbind, summary), file.path(opts$output_dir, "ALL_runs_summary.csv"), row.names=FALSE, na="")
writeLines(capture.output(sessionInfo()), file.path(opts$output_dir, "R_sessionInfo.txt"))
message("Wrote raw rows, failure/convergence counts and Monte Carlo standard errors to ", opts$output_dir)
