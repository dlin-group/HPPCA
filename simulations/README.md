# Simulation code

Code for the simulations of the paper (Section 3, Web Appendices E and F). Run commands from the package root with
the package installed (`pip install -e .`) and the dependencies of `requirements-simulation-py311.lock.txt`.

- **Drivers** (`drivers/*.sh`): `bash simulations/drivers/<name>.sh --list-grid` prints the tasks, `SLURM_ARRAY_TASK_ID=k bash simulations/drivers/<name>.sh` runs
  task k, `sbatch --array=1-N simulations/drivers/<name>.sh` runs all. Details in `drivers/README.md`.
- **`run_experiment.py`** (experiments added in the revision): `--list-experiments`, `<name> --list`,
  `<name> --task k` (default `SLURM_ARRAY_TASK_ID`) or `<name> --all`.
- **Small mode**: `HPPCA_SMALL=1` (drivers) or `--small` (`run_experiment.py`) runs n = 200, p = 20, at most 300
  iterations and two replicates, to check that the code runs; the numbers are not the paper's.
- `HPPCA_REFERENCE_DIR=<results root>` points the revision scripts to the saved fits of `hppca_regular.sh` and
  `irregular_p50.sh`, used as paired controls and starting fits. Seeds: `seeds.csv`.
- For `s2`, `matern` and `cov2`, run task 1 alone first: it writes the calibration or truth files the other tasks read.
- LFM needs R with the pinned `mfaces` library (`method_comparison/LFM_mFACEs.md`).

The RECOVER data (Section 4, Web Appendix G) are under controlled access. The models were fitted with
`../scripts/fit_real_data.py`; the remaining real-data analysis scripts are available from the authors on request.
`../examples/simulate_example_symptom_data.py` writes synthetic data to try `../scripts/fit_real_data.py`.

## By figure and table

`drv` = `drivers/`, `run` = `python simulations/run_experiment.py`. Figures are drawn by `figures/*.R` from the
aggregate CSV files in `figures/data/` (`figures/README.md`).

| Paper item | Generate and fit | Summarize / draw |
|---|---|---|
| Figure 1; Web Figures 1-2 (E.1) | `drv/hppca_regular.sh` (entry-wise MCAR); `run s2` (dropout and other mechanisms) | `missingness/s2_missingness_summarize.py`; `figures/figure_1.R`, `web_figure_1.R`, `web_figure_2.R` |
| Table 1; Web Table 1 (E.3) | `run cov2` | `interval_coverage/coverage_step2_summarize.py` |
| Figure 2; Web Figure 5 (E.6) | (A) `drv/irregular_p50.sh`; (B) `drv/ar1.sh` and `run s6c`; (C) `drv/mfpca_generated.sh` | `ar_dynamics/summarize_results_lds_diag.py`; `Rscript simulations/figures/figure_2.R <out> simulations/figures/data ar1 kl <J>` (J = 10 for Figure 2, 5 for Web Figure 5) |
| Web Figure 3 (E.1) | Matern-5/2 cells of `drv/hppca_regular.sh`; `run matern` | `s2_missingness_summarize.py --kernel matern52`; `figures/web_figure_3.R` |
| Web Figure 4 (E.2); Web Table 13 (F.3) | `run s5`, `run s5_hppca`; n = 1000 from `drv/irregular_p50.sh` | `figures/web_figure_4.R`; medians of the result rows |
| Web Table 2 (E.4) | `run s3` | `ordinal_and_noise/s3_ordinal_hetero_summarize.py` |
| Web Table 3(A) (E.5) | `run s6a` | `s6a_case_summary.csv` of each case (`ordinal_and_noise/s6a_multiell_post.py`) |
| Web Table 3(B) (E.5) | `run s3bdiag` | `ordinal_and_noise/s3b_diag_table.py` |
| Web Table 4 (E.6) | `drv/hppca_regular.sh`, `drv/lfm_regular.sh` | columns of the result CSVs |
| Web Tables 5-6 (E.7) | `drv/hppca_regular.sh`, `drv/lfm_regular.sh`, `drv/irregular_p50.sh`, `drv/irregular_p10_p30.sh` | `method_comparison/summarize_comparison_export.R`; cell means |
| Web Table 7 (E.8) | `drv/ar1.sh`, `drv/ar2.sh`; LFM: `run s6c` | `ar_dynamics/summarize_results_lds_diag.py`, `summarize_results_lds_ar2.py` |
| Web Table 8, Web Figure 6 (E.9) | `drv/lfm_generated.sh`, `drv/mfpca_generated.sh`, `drv/irregular_p10_p30.sh` | `figures/web_figure_6.R` |
| Web Table 9 (E.10) | `drv/equal_capacity_q12.sh`; LFM from `drv/lfm_regular.sh`, `drv/lfm_generated.sh` | cell means |
| Web Table 10 (E.11) | `hppca_regular/simulate_and_fit_hppca.py --init_method {algo1,algo2_cs,random}` (settings in `drivers/README.md`) | `hppca_regular/summarize_simulate_and_fit_hppca_init.R` |
| E.12 multiple starts | `run s4` | `starting_values_and_stopping/s4_multistart_summarize.py` |
| E.12 observed information | `run s4info` | one JSON per seed |
| E.13 stopping rule | none (saved iteration histories of `drv/hppca_regular.sh`, `drv/irregular_p50.sh`) | `starting_values_and_stopping/s4_stopping_rules.py` |
| Web Table 11 (E.14) | `run s7` | one row per task |

Web Table 12 is analytic. Web Tables 14-20 and Web Figures 7-10 are the RECOVER analysis (not included).

## Folders

| Folder | Contents |
|---|---|
| `drivers/` | one Slurm script per experiment of the comparison studies |
| `hppca_regular/` | HPPCA data generation and fit (`simulate_and_fit_hppca.py`, used by most scripts) |
| `method_comparison/` | PPCA, mFPCA and LFM-mFACEs fits; regular-visit summary |
| `irregular_times/`, `lfm_generated/`, `mfpca_generated/` | the three data-generating models of Section 3.2 (each with a README) |
| `ar_dynamics/` | AR(1)/AR(2) data, LFM on them (`s6c`), summaries; `plot_comparison_methods_avgMSE_lds.py` and `..._ar2.py` draw Python boxplots of the AR results (the scripts Reviewer 1 ran; the paper figures are drawn by `figures/figure_2.R`) |
| `missingness/` | missingness mechanisms, calibration, `s2` and `matern` tasks, summary |
| `interval_coverage/` | coverage study (`cov2`) and summary |
| `ordinal_and_noise/` | ordinal outcomes (`s3`), diagonal noise (`s3bdiag`), dimension-specific length-scales (`s6a`) |
| `starting_values_and_stopping/` | multiple starts (`s4`), observed information (`s4info`), stopping rules |
| `dimension_selection/` | choice of (d1, d2) (`s7`) |
| `equal_capacity/` | Q = 12 comparison |
| `figures/` | R scripts and aggregate data of Figures 1-2 and Web Figures 1-6 |

Older labels in code comments and result folders: `0_3` = `hppca_regular.sh`, `0_4` = `lfm_regular.sh`,
`0_5`/`0_5b` = `irregular_p50.sh`/`irregular_p10_p30.sh`, `0_6` = `lfm_generated.sh`, `0_7` = `mfpca_generated.sh`,
LDS = the AR experiments, S1-S9 = the experiments of `run_experiment.py`.

## Run times and outputs

One HPPCA fit with n = 1000, p = 50 takes about 25 minutes (J = 5) to 1 hour (J = 10) on 3 cores and under 1 GB of
memory; LFM and mFPCA (covariance) take up to several hours at J = 10. A small-mode task takes minutes. Each fit
writes its results CSV and a JSON record of versions, settings, run time, memory and failures; generated data are
deleted after the task unless another method needs them.

Version 1.1.0 uses the same kernel jitter (1e-9) in the M-step as in the E-step. Fits on fine visit grids with large
length-scales can change slightly; `HPPCA_MATCHED_KERNEL_JITTER=0` restores version 1.0.0.

## Software

PPCA uses `pyppca` (Green, 2019, version 0.0.4) and mFPCA uses `FDApy` 1.0.3 (Golovkine, 2025, *Journal of Open
Source Software* 10(107), 7526) with NumPy 1.26.4.
