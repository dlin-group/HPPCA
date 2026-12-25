# Figures of the simulation studies

One R script per simulation figure of the revised paper. The scripts read only the aggregate CSV files in
`data/` (simulation results; nothing from the RECOVER data) and write PDF and PNG files, colour and greyscale,
together with the plotted values. Run them from the package root, for example

```bash
Rscript simulations/figures/figure_1.R simulations/figures/output/figure_1
```

The first argument is the output folder (default: `simulations/figures/output/...`). The scripts check their
inputs against each other (for example the overlapping cell means of the per-replicate rows and the summaries)
and stop if a check fails.

| Figure | Script | Arguments | Input CSV (`data/`) | Written by |
|---|---|---|---|---|
| Figure 1 (Section 3.1) | `figure_1.R` | `[out]` | `figure_1_rows.csv.gz`, `figure_1_s2_means.csv`, `figure_1_s2_paired.csv` | rows: `*_results.csv` of `drivers/hppca_regular.sh` (RBF, J = 5, 10, missing 0 to 0.9, seeds 1-100); means and paired: `cell_means.csv` and `paired_differences.csv` of `missingness/s2_missingness_summarize.py <out>/s2` (C1, C2, M1 columns) |
| Figure 2 (Section 3.2) | `figure_2.R` | `out simulations/figures/data ar1 kl 10` | `figure_2_mse.csv.gz`, `figure_2_reference.csv`, `ar_case_method_rows.csv.gz`, `mean_sd_ar.csv` | per-replicate MSEs: (A) `drivers/irregular_p50.sh`, (C) `drivers/mfpca_generated.sh` (`drivers/lfm_generated.sh` with argument `lfm`), (B) `drivers/ar1.sh` with LFM from `run_experiment.py s6c`; the reference files hold the cell means and SDs used as checks |
| Web Figure 1 (E.1) | `web_figure_1.R` | `[out]` | `web_figure_1_means.csv`, `web_figure_1_paired.csv` | `cell_means.csv` and `paired_differences.csv` of `missingness/s2_missingness_summarize.py` (C1, C2, M1, M2, M3) |
| Web Figure 2 (E.1) | `web_figure_2.R` | `[out]` | `web_figure_2_direct.csv` | `cell_means.csv` of `s2_missingness_summarize.py` |
| Web Figure 3 (E.1) | `web_figure_3.R` | `out matern52` | `figure_1_rows_matern52.csv.gz`, `figure_1_s2_means_matern52.csv`, `figure_1_s2_paired_matern52.csv` | rows: Matern-5/2 cells of `drivers/hppca_regular.sh`; means and paired: `cell_means.csv` and `paired_differences.csv` of `missingness/s2_missingness_summarize.py <out>/matern_fig1 --kernel matern52` (C1, C2, M1) |
| Web Figure 4 (E.2) | `web_figure_4.R` | `[out]` | `s5_recovery_runs_100.csv`, `s5_timing_100.csv`, `s5_recovery_10.csv`, `s5_methods.csv` | rows of `*_results.csv`: `run_experiment.py` `s5` (seeds 1-10) and `s5_hppca` (seeds 11-100) at n = 250, 500, 2000, and the J = 5, missing 0.3 cell of `drivers/irregular_p50.sh` at n = 1000; `s5_methods.csv` holds the medians of Web Table 13 (`s5`, 10 seeds, five methods) |
| Web Figure 5 (E.6) | `figure_2.R` | `out simulations/figures/data ar1 kl 5` | as Figure 2 | as Figure 2 |
| Web Figure 6 (E.9) | `web_figure_6.R` | `[out]` | `figure_by_p_rows.csv.gz` | per-replicate MSEs of `drivers/irregular_p50.sh` (p = 50), `drivers/irregular_p10_p30.sh` (p = 10, 30), `drivers/lfm_generated.sh` and `drivers/mfpca_generated.sh` |

The per-replicate files hold one row per fit (method, cell and seed) with the columns named in their headers,
taken from the result CSVs that the drivers write (`*_results.csv` for HPPCA, `compare_metrics_partial_*.csv`
for the other methods). For LFM, the rows are the shared-process predictions with 95% and 100% of the variance
retained. The paper uses `figure_1.R` output `parameter_recovery_mar.pdf`, `figure_2.R` output
`imputation_boxplots_J10*.pdf` and `imputation_boxplots_J5*.pdf`, `web_figure_1.R` output
`web_figure_1_preview.pdf` (file `fig_s2_parameters_direct.pdf` in the paper), `web_figure_2.R` output
`fig_s2_imputation_direct.pdf`, `web_figure_3.R` output `parameter_recovery_mar_matern52.pdf`, `web_figure_4.R`
output `s5_sample_size.pdf` and `web_figure_6.R` output `imputation_by_p.pdf`.

## Software

R (tested with 4.2) with the base packages `grid` and `grDevices` (Cairo devices); `web_figure_6.R` also needs
`ggplot2` and `patchwork`. The scripts use DejaVu Sans (Figure 2 uses Times New Roman when available). Cairo
must find the font: install it system-wide or set `HPPCA_DEJAVU_DIR` to a folder that contains
`DejaVuSans.ttf`, `DejaVuSans-Bold.ttf` and, optionally, `DejaVuSans-Oblique.ttf`. `web_figure_4.R` and
`web_figure_6.R` stop with "Metric information not available for this family/device" when Cairo cannot use the
font.
