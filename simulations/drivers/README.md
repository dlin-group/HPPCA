# Drivers for the figures and tables of the paper

One script per experiment. Each task is one replicate (seed) of one cell; `--list-grid` prints the task table
(cell and seed of every task index). Run one task with `SLURM_ARRAY_TASK_ID=<k> bash <script>`, or submit the
script as a Slurm array (`sbatch --array=1-<N> -c 3 --mem=<M> <script>`). Results are written under
`$HPPCA_PROJECT_DIR/sim_results/` (default: the current directory). `PYTHON` selects the Python interpreter;
LFM needs R with the pinned `mfaces` library (`HPPCA_RSCRIPT`, `HPPCA_R_LIBRARY`; see
`../method_comparison/LFM_mFACEs.md`). `HPPCA_SMALL=1` runs the small-scale mode (n = 200, p = 20,
at most 300 EM iterations, 2 replicates), which checks that the pipeline runs; its numbers are not the paper's.

| Script | Paper (revised version) | Tasks | Methods |
|---|---|---|---|
| `hppca_regular.sh` | Section 3.1, Figure 1 (entry-wise MCAR, RBF); Web Figure 3 (entry-wise MCAR, Matern-5/2); Web Table 5 (regular visits); the Initializer-1 fits of Web Appendix E.12 and the iteration histories of Web Appendix E.13 | 3600 | HPPCA (IID, RBF, Matern kernels), PPCA, mFPCA |
| `lfm_regular.sh` | Section 3.2, Web Table 5 (LFM, regular visits) | 1200 | LFM on the data of `hppca_regular.sh` (run that first) |
| `irregular_p50.sh` | Section 3.2, Figure 2(A), Web Figure 5(A), Web Appendix E.7, Web Table 5, Web Figure 6 (p = 50); the n = 1000 cell of Web Figure 4; Web Appendices E.12 (irregular cell) and E.13 | 600 | all five methods, irregular visit times, p = 50 |
| `irregular_p10_p30.sh` | Web Appendix E.7, Web Table 6, Web Figure 6 (p = 10, 30) | 1200 | all five methods, p = 10, 30 |
| `lfm_generated.sh` | Web Appendix E.9, Web Table 8, Web Figure 6(B) (LFM-generated data) | 1800 | all five methods |
| `mfpca_generated.sh` | Figure 2(C), Web Figure 5(C), Web Appendix E.9, Web Table 8, Web Figure 6(C) (Karhunen-Loeve data) | 1800 | all five methods |
| `ar1.sh` | Figure 2(B) and Web Figure 5(B) (rho = 0.6), Web Appendix E.8, Web Table 7 panel A | 1800 | HPPCA, PPCA, mFPCA (LFM: `run_experiment.py s6c`) |
| `ar2.sh` | Web Appendix E.8, Web Table 7 panel B | 600 | HPPCA, PPCA, mFPCA (LFM: `run_experiment.py s6c`) |
| `equal_capacity_q12.sh` | Web Appendix E.10, Web Table 9 | 600 | all methods at matched capacity |

Web Table 10 (Web Appendix E.11) and the Matern-5/2 paragraph of Web Appendix E.12 compare Initializer 1,
Initializer 2 and random starts; they are unchanged from the first submission and have no driver here. They are
reproduced with `../hppca_regular/simulate_and_fit_hppca.py --init_method {random,algo1,algo2_cs}` over
J = 5 (d1 = d2 = 2) and J = 10 (d1 = d2 = 4), missing 0, 0.1, 0.3, 0.5, seeds 1-100, n = 1000, p = 50,
sigma2 = 0.25, `--ell_true 10` and `--kernel_method gp_rbf_single_ell` (Web Table 10) or
`gp_matern52_single_ell` (E.12), tolerance 1e-4 and at most 50000 iterations, and summarized with
`../hppca_regular/summarize_simulate_and_fit_hppca_init.R`. These runs used the package version of the
first submission. Web Table 4 (Web Appendix E.6) and Web Table 12 (Web Appendix F) involve no simulation.

The simulations added in the revision (missingness mechanisms, the Matern version of Figure 1, coverage,
ordinal outcomes, diagonal noise, multiple starts, observed information, sample size and run time,
dimension-specific length-scales, LFM on the AR data, choice of d1 and d2) are run with
`../run_experiment.py`. `../README.md` lists every figure and table with its commands, and `../seeds.csv` lists all
seeds.

Figures: the R scripts in `../figures/` draw Figures 1-2 and Web Figures 1-6 from aggregate CSV files
(`../figures/README.md`). `../ar_dynamics/plot_comparison_methods_avgMSE_lds.py` and
`..._lds_ar2.py` draw Python boxplots of the AR results from the output of the AR summaries.
