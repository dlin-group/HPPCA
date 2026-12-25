# Participant-specific irregular visit times

HPPCA-generated data observed at participant-specific visit times. Used by Section 3.2 and Figure 2(A), Web
Appendix E.7 (Web Tables 5 and 6), Web Figure 6(A) and the n = 1000 cell of Web Figure 4 (Web Appendix E.2).
Drivers: `../drivers/irregular_p50.sh` (p = 50) and `../drivers/irregular_p10_p30.sh` (p = 10, 30). The scripts reuse
the HPPCA fit of `../hppca_regular/` and the comparison methods of `../method_comparison/`.

## Visit times

Each participant has a fixed number J = 5 or 10 of planned visits. The nominal time of visit j is c_j = 10j, and
with window half-width h = 4 the actual time is drawn as

    a_j = max(10, 10j - h),  b_j = min(10J, 10j + h),  t_ij ~ Uniform(a_j, b_j), independently.

Times are drawn independently over participants and visits, and independently of the latent processes, the
measurement error and the missingness. The windows require 0 <= h < 5, so they do not overlap and the times are
strictly increasing without re-sorting. For J = 5 and h = 4:

| Planned visit | Nominal time | Window |
|---|---|---|
| 1 | 10 | [10, 14] |
| 2 | 20 | [16, 24] |
| 3 | 30 | [26, 34] |
| 4 | 40 | [36, 44] |
| 5 | 50 | [46, 50] |

The first and last windows are truncated so that every participant stays within [10, 10J]; the windows at the ends
are therefore not symmetric about the nominal time. `--jitter-half-width 0` gives regular times.

Only the visit times change; the number of planned visits is fixed. After entry-wise MCAR masking a visit can lose
all its outcomes, which is rare with p = 50 and missing rates 0.1 to 0.5.

## Data generation at the actual times

1. Draw the (n, J) matrix of visit times.
2. For each participant, form K_i[j, k] = exp(-(t_ij - t_ik)^2 / (2 ell^2)) and draw the dynamic factors from it.
3. Generate the complete responses and the noise-free signal with the HPPCA loading structure.
4. Draw an entry-wise MCAR mask; all methods share the same observed data and the same evaluation entries.

Defaults: n = 1000, p = 50, d1 = d2 = 2, J = 5, sigma2 = 0.25, ell = 10, missing rate 0.1. The J = 10 panel of the
paper uses `--d1 4 --d2 4`. Six independent random-number streams generate the times, loadings, Z1, the Z2
innovations, the noise and the mask, so changing the missing rate does not change the complete data, and changing
h does not change the loadings, Z1, the noise or the mask. The streams differ from those of
`../drivers/hppca_regular.sh`, so equal seeds do not pair the two experiments.

## Running

From the package root, with the simulation dependencies installed. Show the design without generating or fitting:

```bash
python simulations/irregular_times/simulate_and_fit_irregular.py --J 5 --jitter-half-width 4 --describe-design
```

Generate the data and visit-time table only:

```bash
python simulations/irregular_times/simulate_and_fit_irregular.py \
  --n 1000 --J 5 --p 50 --d1 2 --d2 2 --rate 0.3 --seed 1 \
  --jitter-half-width 4 --generate-only --savepath sim_results/irregular_times
```

A short end-to-end check (few iterations, so the fits are not converged):

```bash
python simulations/irregular_times/simulate_and_fit_irregular.py \
  --n 35 --J 5 --p 5 --d1 1 --d2 1 --rate 0.3 --seed 1 \
  --iter 6 --n_cpus 1 --lfm_rank 2 --lfm_max_iter 40 \
  --lfm_rscript /path/to/Rscript --lfm_r_library /path/to/R/library \
  --savepath sim_results/irregular_check
```

By default the script fits HPPCA, PPCA, both mFPCA variants and LFM-mFACEs; `--methods` selects a subset. Completed
fits with matching settings, source, environment and data are reused. LFM uses a fixed L = d1 + d2, PVE 0.95 and a
spline basis of dimension J (L = 4, q = 5 for J = 5 and L = 8, q = 10 for J = 10), without rank cross-validation;
`--lfm_rank` and `--lfm_basis_size` override them. A fixed L does not equalize the capacity of the methods.

`--dataset_npz PATH` reuses an existing dataset of this format. `--overwrite` refits the requested methods without
regenerating the data.

The drivers pass `--discard-data-after-success`: the methods share one `dataset.npz` while fitting, and the dataset
and `visit_times.csv` are deleted once all five methods have finished. Metrics, fitted outputs, timings, logs and
`dataset_manifest.json` (settings, seed, random-number scheme, generator and data SHA256, clean-up state) are kept.
"Finished" means that the method wrote its results, not that it converged. If a method fails or the task stops, the
inputs are kept for a rerun. The option cannot be combined with `--dataset_npz`, `--generate-only` or a subset of
methods, so it never deletes a caller's files. Rerunning a task regenerates the inputs from the same settings and
seed, checks the generator and data SHA256, reuses the matching completed fits and cleans up again; a mismatch stops
the task. To recover the inputs of a cleaned case, rerun with `--generate-only` and the original settings.

Paths can be changed with `HPPCA_IRREGULAR_PYTHON`, `HPPCA_IRREGULAR_RESULTS_ROOT` and `HPPCA_IRREGULAR_LOG_ROOT`
and the R variables of `../method_comparison/LFM_mFACEs.md`.

## Fitting and initialization

- **HPPCA** takes the long-format data with each participant's actual times and predicts at each participant's
  target times by GP conditioning, including visits and participants with no observed outcome.
- **Initialization** (default `--irregular_init visit_windows`): the observed responses are arranged by their
  nominal visit window, Initializer 1 is run on that arrangement, and the result is passed to HPPCA with
  `init_method="provided"`. All EM updates, the likelihood, the effective degrees of freedom and the predictions
  use the actual times. The approximation uses no hidden responses or true parameters, is recorded as
  `visit_window_algo1`, and its time counts towards initialization and total time. Initializer 1 on the raw long
  format builds matrices over the union of all distinct times, which can approach nJ; the window version keeps the
  size at J. `--irregular_init actual_times` keeps the native path for small checks, and `--init_method random` is
  also available.
- **mFPCA** (FDApy) uses each participant's observed times and interpolates the reconstruction to that
  participant's target times, with the covariance and inner-product algorithms, dimensions and scoring rules of the
  regular-visit study. A subject-outcome curve with no observation keeps the zero placeholder of the original
  wrapper; their number is recorded in the run JSON.
- **LFM-mFACEs** uses the (n, J) time matrix to estimate the covariance and predict in continuous time. q is set to
  5 or 10 to match the basis dimension of the regular-visit study.

The EM updates and the stopping rule of HPPCA are unchanged; the regular-visit mode remains available.

## Saved files

Each case folder contains:

- `dataset.npz`: complete and observed responses, signal, mask, actual and nominal times, window bounds and the true
  W and Z; deleted after all methods succeed, kept on failure.
- `dataset_manifest.json`: settings, seed, random-number scheme, data hash, generator record and clean-up state.
- `visit_times.csv`: planned and observed visit counts and times per participant; deleted with the dataset.
- `hppca/`, `comparison/`: prediction and model NPZ files, result CSVs, likelihood trace, run JSON and the R
  covariance files of each method.
- `logs/`, `run_*.json`: arguments, logs, status and environment of every call; results of successful methods are
  kept when another method fails.

The results include MSE and MAE on missing responses and on the signal, coverage, total and per-stage times, memory,
convergence and, for HPPCA, parameter recovery, together with the time design and h. `fit_predict_seconds` is wall
clock time; data generation, loading and the final evaluation are excluded. With 3 CPUs, HPPCA uses three E-step
workers with one numerical-library thread each, and the comparison methods use at most three threads.

The FDApy 1.0.3 covariance route builds arrays over the union of the observed times, so continuous times raise its
cost; the run records `observed_time_union_max`. Times are not binned or coarsened.
