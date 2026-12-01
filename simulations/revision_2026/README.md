# Simulations added in the revision

This folder holds the simulations that were added in response to the reviews, and one entry point,
`run_experiment.py`, that lists and runs the tasks of every experiment. The scripts use the package in `src/` and
the drivers of the other `simulations/` folders; they contain no machine-specific paths.

```bash
python simulations/revision_2026/run_experiment.py --list-experiments
python simulations/revision_2026/run_experiment.py s7 --list            # task table: cell and seed of each task
python simulations/revision_2026/run_experiment.py s7 --task 12         # one task
python simulations/revision_2026/run_experiment.py s7 --all --small     # small-scale end-to-end run
```

Each task is one replicate (seed) of one cell. On a cluster, submit an array over the task indices; when `--task`
is omitted the index is read from `SLURM_ARRAY_TASK_ID`. Results are written to `sim_results/<experiment>/`
(`--out` changes the root). Generated data are kept only in a temporary directory and removed after the task.

`--small` sets `HPPCA_SMALL=1` (n = 200, p = 20, at most 300 EM iterations) and runs the first two seeds of the
first cell. It checks that an experiment runs from end to end; fits may stop at the iteration limit and are then
recorded as nonconverged, and the numbers are not those of the paper.

## Experiments

| Name | Paper | Design | Tasks |
|---|---|---|---|
| `s2` | Web Appendix F.5 | Missingness mechanisms (whole-visit MCAR, MAR, two MNAR), regular visits, J = 5, 10, missing 0.3, 0.5 | 1600 |
| `s3` | Section 3.3, Web Appendix F.6 | Ordinal (symmetric, zero-inflated), heteroscedastic and t3 outcomes | 2400 |
| `s4` | Web Appendix F.7 | Initializer 2 and 10 random starts on 20 data sets per cell | 660 |
| `s5` | Web Appendix G | Run time and memory of all five methods, n = 250 to 4000 | 50 |
| `s6a` | Web Appendix F.9, Web Table 12 | Dimension-specific length-scales: J = 5, l = (5, 20); J = 10, l = (5, 10, 20, 30) | 600 |
| `s6c` | Figure 2, Web Figures 1-2 | LFM on the AR(1) and AR(2) data of Section 3.3 | 2400 |
| `s7` | Section 2.2, Web Appendix F.10, Web Table 13 | Choice of (d1, d2) by BIC and held-out error | 200 |

Seeds are 1 to 100 per cell except `s4` (1 to 20, random starts 1 to 10), `s5` (1 to 10) and `s7` (1 to 20);
`seeds.csv` lists them. `s2` first runs `s2_missingness_calibrate.py` (calibration seeds 900001 to 900020).

Summaries: `s2_missingness_summarize.py <out>/s2` and `s3_ordinal_hetero_summarize.py <out>/s3` write cell means
with Monte Carlo standard errors, paired differences and the figures. The paired comparison with the item-MCAR
continuous control uses the Section 3.1 fits; point `HPPCA_REFERENCE_DIR` at a results root that contains
`metrics_20260928_full_grid/hppca` (the output of `section_3_1_3_4_hppca`). The same variable locates the
archived results used for optional consistency checks (dataset hashes in `s2`/`s3`, stored PPCA errors in `s6c`)
and the irregular-time manifests needed by the `irr_J5` cell of `s4`. Without it these checks are skipped and
recorded as missing.

## Run times

Measured on the cluster used for the paper (one task, 3 cores; times are per fit, median with the 90th
percentile in parentheses; memory is the sampled peak of all processes of the fit).

| Fit | n, p, J | Time | Memory |
|---|---|---|---|
| HPPCA, regular visits (Section 3.1) | 1000, 50, 5 | 23 min (35 min) | 0.5 GB |
| HPPCA, regular visits (Section 3.1) | 1000, 50, 10 | 55 min (1.9 h) | 0.7 GB |
| HPPCA, dimension-specific l (`s6a`) | 1000, 50, 5 and 10 | 35 min (52 min) | 0.5 GB |
| HPPCA, one candidate (`s7`) | 1000, 50, 5 | 22 min (1.9 h) | 0.5 GB |
| LFM on AR data (`s6c`) | 1000, 50, 5 | 63 min (68 min) | |
| LFM on AR data (`s6c`) | 1000, 50, 10 | 4.2 h (4.7 h) | |

For the comparison of Section 3.2 (n = 1000, p = 50, J = 5, subject-specific visit times) the median fitting
times are: PPCA under 1 second, mFPCA (inner product) 28 minutes, HPPCA about 39 minutes, LFM 63 minutes and
mFPCA (covariance) 71 minutes; with J = 10, LFM 4.5 hours, mFPCA (covariance) 7.9 hours and mFPCA (inner product)
1.2 hours. Web Appendix G reports the scaling in n (`s5`). The small-scale mode runs each task in a few minutes.

## Numerical note (version 1.1.0)

Version 1.1.0 adds the same jitter (1e-9 on the diagonal) to the temporal kernel in the M-step as in the E-step.
Before, the M-step used a smaller jitter, and on fine visit grids this capped the length-scale at the value where
the smallest eigenvalue of K(l) is about 2.6e-9 (l of about 33 for J = 10 visits at times 10, ..., 100). Fits
whose length-scale is well below that value are unchanged to about 1e-7. Set `HPPCA_MATCHED_KERNEL_JITTER=0` to
reproduce version 1.0.0.
