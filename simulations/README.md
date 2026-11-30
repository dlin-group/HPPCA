# Simulation Code

This folder contains the simulation code for the HPPCA manuscript and Web
Appendix. The real data analysis code is not included here because the real data
cannot be redistributed. The reusable method implementation is in `src/hppca/`;
the scripts in this folder call that package rather than duplicating the method
code.

All scripts use relative default paths under `sim_results/`. No original local
machine paths are required.

## Simulation environment and saved metrics

The new [LFM eigenfunction experiment](section_3_2_lfm_eigenfunctions/README.md)
uses L=4, p=10/30/50, both irregular visit panels, and missing rates
0.1/0.3/0.5. Its driver shares one dataset across all methods, records timing
and errors together, and includes the HPPCA(1,3) sensitivity. The local
`code/0_6_submit_lfm_eigenfunctions.sh` was submitted as job 3031701 with
1800 tasks and both mFPCAs fixed at R=4. The linked documentation states the
DGM source, dimension conventions, and positive-spectrum handling for FDApy.

The [general mFPCA eigenfunction experiment](section_3_2_mfpca_eigenfunctions/README.md)
uses four scalar generating scores and jointly orthonormal vector functions
whose outcome directions change over time. It has no separate LFM individual
process or FICC. Its grid, comparator settings, timing, and retention follow
0_6. `code/0_7_submit_mfpca_eigenfunctions.sh` was submitted as job 3035253
with 1800 tasks, using its own frozen source snapshot and both mFPCAs fixed at R=4.

The Section 3.1/3.4 HPPCA and Section 3.2 comparison entry points now default
to the first paper-scale panel (`n=1000`, `J=5`, `p=50`, `d1=d2=2`, missing
rate 0.1, RBF length scale 10). These defaults are expensive; use explicit
small dimensions and `--iter 3` for a smoke test. A short run that reaches its
iteration limit is recorded as nonconverged.

Use Python 3.11 and the tested dependency closure in
`requirements-simulation-py311.lock.txt`, or install the package's
`simulation` extra. The tested FDApy/NumPy combination is FDApy 1.0.3 with
NumPy 1.26.4. The required native OpenBLAS/LAPACKE build dependencies remain
as described in the package README. Each run records actual package versions,
source hashes, CPU/thread information, settings and failures in JSON.

When generating data, HPPCA saves `*_dataset.npz` (truth, masks and design).
With `--dataset_npz`, it references that existing bundle in its CSV/JSON and
resume checks, without saving a duplicate. It also saves `*_fit.npz` (initial and
final parameters, posterior quantities and full-grid predictions),
`*_results.csv`, `*_trace.csv`, and `*_run.json`, alongside the existing
filled-data and latent-score CSVs. Its CSV now includes `mse_missing_hppca`
and `num_missing_entries`, so the Figure 1 imputation arm has a generating
script. The trace observes the existing stopping rule; it does not change it.
It saves convergence/likelihood checkpoints at initialization, iteration 1,
every `--diagnostic_every` iterations (default 100), and the final iteration.
It does not store per-iteration E/M timings. The result CSV's `e_step_seconds`
and `m_step_seconds` accumulate **all** iterations, including unsaved ones.
Set `--diagnostic_every 0` to retain only initial/first/final checkpoints.

To fit comparators on that same saved dataset, pass its path to
`simulate_and_fit_comparison_models.py --dataset_npz PATH --savepath DIR`.
Without this option, the comparison script retains its original generator.
Use `--methods PPCA_iid`, `--methods mFPCA_covariance`, or
`--methods mFPCA_inner-product` to run selected methods. Each method saves
predictions/parameters, its own runtime/memory/status, and a run JSON. FDApy
predictions and subject scores are retained in compact NPZ files. Full FDApy
model pickles are now **opt-in** with `--save_fitted_models`: their training
data and internal caches can occupy several GB per fit and are not required
for the result tables or reconstruction plots. Only load pickle files you created
or otherwise trust. Completed matching fits can be reused without a model
pickle unless this opt-in flag is requested; use a new output
directory or `--run_tag` for a different experiment. HPPCA reuse requires
`--resume`. Run at most one writer per comparison output configuration.

The 2026-10-20 local storage cleanup removed full FDApy pickles only after
checking completed metric rows, run records, and separate prediction/score
archives. It retained CSV/JSON diagnostics and compact fitted arrays. Historical
frozen submission scripts are unchanged and may still require the removed
pickle files when checking resume artifacts. A missing archived pickle is not
a failed fit: use the cleanup manifest and request only unfinished methods
when planning retries. Do not use `--overwrite` to refit completed methods
just to recreate these caches. Source/environment identity checks remain in
force; this retention change does not bypass them.

The AE-requested functional latent factor comparator is available explicitly as
`--methods LFM_mFACEs --lfm_rank L`, with an explicitly fixed shared-process
count. Only explicit `--lfm_ranks L1 L2 ...` opts into rank CV; there is no
automatic rank-selection default. Fixing L still leaves the internal FPCA
score counts controlled by PVE. It calls the pinned R `mfaces` package for sparse
covariance estimation and fits the LFM covariance structure in a second stage.
It is a documented sparse-observation adaptation, not the authors' unchanged
dense FLFM program. See [LFM_mFACEs.md](section_3_2_method_comparison/LFM_mFACEs.md)
for citations, model equations, R installation, observed-data rank selection,
validation and reuse of existing dataset bundles. It is not in the default
method list and does not add an R dependency to the three existing methods.

`fit_predict_seconds` covers observed-input preparation, fitting and full-grid
prediction. Data generation, metric calculation and serialization are excluded.
HPPCA's additional likelihood/edf work is timed separately and subtracted;
its `total_time` retains the narrower original fit-call scope. Memory is the
sampled sum of process/worker RSS, not an exact or deduplicated physical peak.
The CSVs distinguish incomplete coverage, fitting failures and nonconvergence.
LFM additionally includes R process/data-exchange overhead and intermediate
covariance persistence in this scope; its CV and covariance-stage times are
reported separately. See its method note before comparing selected-rank and
fixed-rank runtimes.

The comparison R aggregator reads the actual per-run CSVs directly:

```bash
Rscript simulations/section_3_2_method_comparison/summarize_comparison_export.R \
  --comparison_dir /path/to/new/comparison/results \
  --hppca_dir /path/to/new/hppca/results
```

It writes `summary/ALL_runs_combined.csv` for the existing plot script,
`ALL_runs_summary.csv` with failure/nonconvergence counts and Monte Carlo
standard errors, and `R_sessionInfo.txt`. The formerly missing
`ALL_hppca_runs_combined_hppca_correct.csv` is now a derived output, not a
required input. Old CSVs without the required metrics must be kept separate.
These changes do not regenerate or replace the manuscript's historical numbers.

## Folder Map

### `section_3_1_3_4_hppca/`

Corresponds to manuscript Sections 3.1 and 3.4 and Web Appendix Section C.3.

- `simulate_and_fit_hppca.py`: simulates data from the HPPCA model, fits HPPCA,
  and writes per-run result CSVs, filled data, and latent `Z` tables.
- `summarize_simulate_and_fit_hppca_init.R`: combines per-run HPPCA result CSVs
  and creates summary tables for initialization and estimation performance.

### `section_3_2_method_comparison/`

Corresponds to manuscript Section 3.2.

- `simulate_and_fit_comparison_models.py`: simulates comparison-study data and
  fits PPCA, mFPCA, and optional LFM-mFACEs. The older MissMDA/MLSCA path and subject-aggregated PPCA
  helper are intentionally omitted from this package version.
- `summarize_comparison_export.R`: combines per-run comparison result CSVs and
  merges them with HPPCA simulation summaries.
- `plot_comparison_methods_avgMSE.py`: creates the missing-entry MSE comparison
  plot for HPPCA, PPCA, mFPCA and LFM-mFACEs.
- `lfm_mfaces.py`, `mfaces_covariance.R`, `install_lfm_dependencies.R`: LFM
  covariance fitting, the published mFACEs estimator's R interface, and pinned
  R dependencies. Full software provenance is in `LFM_mFACEs.md`.

### `section_3_2_irregular_times/`

Revision extension of Section 3.2 for AE comment 5 and Reviewer 2 Major 2(a).

- `simulate_and_fit_irregular.py`: generates one saved dataset with independent
  subject-specific visit times within prespecified windows, then runs HPPCA,
  PPCA, both mFPCA variants and LFM-mFACEs on that dataset. Planned visit counts
  remain fixed at J; entry-wise MCAR masking is generated separately.
- `time_design.py`: window sampling, actual-time RBF simulation, input validation
  and subject-specific HPPCA prediction.
- [README.md](section_3_2_irregular_times/README.md): window bounds, initialization,
  saved metrics, reuse, small-scale validation and the remaining resource pilot.

Use `--describe-design` to inspect the windows or `--generate-only` to save data
without fitting. The default HPPCA initialization uses nominal visit windows;
all EM updates and predictions use actual times. This entry point does not
submit Slurm jobs. Full-scale continuous-time FDApy costs still need a pilot.
The local `code/0_5_submit_irregular_times.sh` batch script covers the RBF subset
of 0_4: two panels, three missing rates and 100 seeds (600 tasks), running all
five methods per task. It passes `--discard-data-after-success`: each replicate
shares one input while fitting, then removes the generated NPZ and visit-time
CSV after all five methods complete. Failed runs retain their inputs. Metrics,
fitted outputs, logs and seed/settings/checksum records remain available.

### `section_3_3_lds/`

Corresponds to manuscript Section 3.3 and Web Appendix Section C.1.

- `simulate_and_fit_lds_diag_comparison.py`: simulates the LDS scenario and fits
  HPPCA, PPCA, and mFPCA.
- `summarize_results_lds_diag.py`: combines per-run LDS comparison result CSVs.
- `plot_comparison_methods_avgMSE_lds.py`: creates the LDS missing-entry MSE
  comparison plot.

### `web_appendix_c2_lds_ar2/`

Corresponds to Web Appendix Section C.2.

- `simulate_and_fit_lds_diag_comparison_ar2.py`: simulates the AR(2) LDS
  scenario and fits HPPCA, PPCA, and mFPCA.
- `summarize_results_lds_ar2.py`: combines per-run AR(2) LDS comparison result
  CSVs.
- `plot_comparison_methods_avgMSE_lds_ar2.py`: creates the AR(2) LDS
  missing-entry MSE comparison plot.

## Notes

- Large simulation grids should be run as batch jobs by varying seeds and
  scenario parameters.
- Some comparison scripts require optional dependencies such as `pyppca`,
  `FDApy`, `seaborn`, and R packages including `dplyr`, `readr`, `purrr`, and
  `stringr`.

## External Software Citations

The comparison simulation scripts use `pyppca` for PPCA and `FDApy` for mFPCA.

```bibtex
@misc{green2019pyppca,
  author       = {Green, Sheridan},
  title        = {{pyppca}: Probabilistic PCA with Missing Values},
  year         = {2019},
  howpublished = {Python package, version 0.0.4},
  url          = {https://pypi.org/project/pyppca/}
}

@article{golovkine_2024_fdapy_paper,
  title   = {{{FDApy}}: A {{Python}} Package for Functional Data},
  author  = {Golovkine, Steven},
  date    = {2025-03-04},
  journal = {Journal of Open Source Software},
  volume  = {10},
  year    = {2025},
  number  = {107},
  pages   = {7526},
  issn    = {2475-9066},
  doi     = {10.21105/joss.07526},
  url     = {https://joss.theoj.org/papers/10.21105/joss.07526}
}
```
