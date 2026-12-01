# Drivers for the figures and tables of the paper

One script per experiment. Each task is one replicate (seed) of one cell; `--list-grid` prints the task table
(cell and seed of every task index). Run one task with `SLURM_ARRAY_TASK_ID=<k> bash <script>`, or submit the
script as a Slurm array (`sbatch --array=1-<N> -c 3 --mem=<M> <script>`). Results are written under
`$HPPCA_PROJECT_DIR/sim_results/` (default: the current directory). `PYTHON` selects the Python interpreter;
LFM needs R with the pinned `mfaces` library (`HPPCA_RSCRIPT`, `HPPCA_R_LIBRARY`; see
`../section_3_2_method_comparison/LFM_mFACEs.md`). `HPPCA_SMALL=1` runs the small-scale mode (n = 200, p = 20,
at most 300 EM iterations, 2 replicates), which checks that the pipeline runs; its numbers are not the paper's.

| Script | Paper | Tasks | Methods |
|---|---|---|---|
| `sec3_1_hppca_regular.sh` | Section 3.1, Table 1, Figure 1 (HPPCA, PPCA, mFPCA), Section 3.4, Web Tables 1-2 | 3600 | HPPCA (IID, RBF, Matern kernels), PPCA, mFPCA |
| `sec3_2_lfm_regular.sh` | Section 3.2, Figure 1 (LFM), regular visits | 1200 | LFM on the data of `sec3_1` (run that first) |
| `sec3_2_irregular_p50.sh` | Section 3.2, Web Table 5 | 600 | all five methods, irregular visit times, p = 50 |
| `sec3_2_irregular_p10_p30.sh` | Section 3.2, Web Appendix F.2, Web Table 6 | 1200 | all five methods, p = 10, 30 |
| `sec3_2_lfm_dgm.sh` | Section 3.3, Table 2, Web Table 7 (LFM-generated data) | 1800 | all five methods |
| `sec3_2_mfpca_dgm.sh` | Section 3.3, Table 2, Web Table 7 (Karhunen-Loeve data) | 1800 | all five methods |
| `sec3_3_lds_ar1.sh` | Section 3.3, Figure 2, Web Figure 1 | 1800 | HPPCA, PPCA, mFPCA (LFM: `revision_2026` `s6c`) |
| `webC2_lds_ar2.sh` | Web Appendix C.2, Web Figure 2 | 600 | HPPCA, PPCA, mFPCA (LFM: `revision_2026` `s6c`) |
| `webF_equal_capacity_q12.sh` | Web Appendix F.4, Web Table 8 | 600 | all methods at matched capacity |
| `webF_q20_structural.sh` | Web Appendix F.4, Web Table 9 | 300 | HPPCA variants, PPCA, mFPCA, LFM |

The simulations added in the revision (missingness mechanisms, ordinal outcomes, multiple starts, run time,
dimension-specific length-scales, LFM on the AR data, choice of d1 and d2) are run with
`../revision_2026/run_experiment.py`; see `../revision_2026/README.md`. All seeds are listed in
`../revision_2026/seeds.csv`.

Plots: `../section_3_3_lds/plot_comparison_methods_avgMSE_lds.py --J 5` (Figure 2) and `--J 10` (Web Figure 1),
`../web_appendix_c2_lds_ar2/plot_comparison_methods_avgMSE_lds_ar2.py` (Web Figure 2); both include LFM when its
rows are in the combined CSV.
