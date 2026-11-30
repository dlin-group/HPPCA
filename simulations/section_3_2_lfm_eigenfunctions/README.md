# Section 3.2: LFM eigenfunction data-generating mechanism

Implemented 2026-09-30. Entry point: `simulate_and_fit_lfm_dgm.py`.
Batch script: `code/0_6_submit_lfm_eigenfunctions.sh`. The user authorized submission
with mFPCA R=4; the submission record under the results root gives the job ID.
This is a new misspecification experiment, separate from the
HPPCA-generated regular and irregular experiments in 0_3–0_5.

## Source and model

The four shared processes use **Li and Xiao (2023), Web Appendix K.1, case
(3), L=4**, including its three functions and three variance weights per
process. The outcome-specific functions and weights follow the same paper's
Simulation I. Sources: [paper](https://doi.org/10.1111/biom.13924),
[saved supplement](../../../../papers/AE_LFM_mFACEs/Li_Xiao_2023_FLFM_supplement.pdf),
and [author code](https://github.com/rli20ST758/FLFM/tree/01ad7128250aeea1caecf24bde128aa5796ba43a).
The saved `GenerateData_L2.R` illustrates the construction; its L=2 functions
are not incorrectly relabeled L=4. The new generator implements the published
L=4 formulas with the adaptations below.

For normalized time `u=(t−10)/(10J−10)`,

\[
Y_{ik}(u)=\sum_{\ell=1}^4\beta_{k\ell}U_{i\ell}(u)+V_{ik}(u)+\epsilon_{ik}(u),
\qquad
U_{i\ell}(u)=\sum_{r=1}^3\xi_{i\ell r}\phi_{\ell r}(u),
\quad V_{ik}(u)=\sum_{q=1}^3\eta_{ikq}\psi_q(u).
\]

Shared function groups (multiply all entries by `sqrt(2)`):

| Process | Functions | Relative score variances |
|---|---|---|
| 1 | sin(2πu), cos(4πu), sin(4πu) | 8, 8, 8 |
| 2 | cos(πu), sin(3πu), sin(5πu) | 6, 6, 5 |
| 3 | sin(πu), sin(2πu), sin(3πu) | 4, 4, 4 |
| 4 | sin(πu), cos(πu), sin(3πu) | 3, 2, 2 |

Individual functions are `1`, `sqrt(3)(2u−1)`, and
`sqrt(5)(6u²−6u+1)`, with relative variances `(0.5,0.25,0.25)`.
All scores and measurement errors are Gaussian and mutually independent.
The mean is zero. V denotes outcome-specific processes, not extra shared
factors. There are 12 shared and 3p individual generating scores; this is a
nominal continuous-trajectory count, not an effective degrees of freedom.

## Agreed data settings

| Setting | Value |
|---|---|
| Shared processes | L_true=4 only |
| Participants | n=1000 |
| Outcomes | p=10,30,50 |
| Planned visits | J=5,10, fixed within each scenario |
| Actual visit times | Independent uniforms in the 0_5 visit windows, h=4 |
| Missingness | Entry-wise MCAR, rates 0.1,0.3,0.5 |
| Replicates | 100 per combination, seeds 1–100 |
| FICC | 2/3 in every outcome, excluding measurement noise |
| Noise | Independent, homoscedastic variance 0.25 |
| SNR | **Average integrated signal/noise ratio across outcomes = 5** |

The author's original simulation used p=20, 101 equally spaced times, nonzero
means, and outcome-specific noise chosen for SNR=5 separately in each outcome.
Here zero means and common noise isolate covariance misspecification. Thus our
SNR=5 is an outcome average; the per-outcome SNRs are saved and need not equal 5.

The p-by-4 loadings are a QR-orthonormalized Gaussian draw with a separate fixed
`loading_seed=20260929`, indexed by p and held fixed across replicates. This
generalizes the original 20-row loading specification. After deleting each
row, two disjoint rank-4 submatrices are explicitly checked. Shared variance
weights are scaled by `p*sigma2*SNR*FICC/60`. Each outcome's individual variance
is then chosen to give FICC=2/3. Consequently the mean signal strength does not
decrease as p increases. Loadings and exact population parameters are in the
temporary input bundle. After input cleanup, their generating settings,
seeds, source hashes, and per-outcome SNRs remain in the manifest.

Five independent RNG streams generate times, shared scores, individual scores,
noise, and masks. For fixed p/J/seed, the three missing rates share the same
complete trajectories and nested masks. Responses are evaluated at each
subject's actual times. These datasets are not paired with 0_3–0_5 just because
seed numbers coincide. Gaussian eigenfunction expansions still define a GP;
the mismatch is with the fitted HPPCA covariance family. The population's
time-varying marginal signal variance already violates its stationary-kernel
restriction.

## Methods and capacity conventions

Every task uses one observed dataset for all fits.

| Method | Primary setting |
|---|---|
| HPPCA | d1=2,d2=2 for both J; RBF single ell, window algo1 initialization, max_iter=50000, tolerance=1e-4 |
| PPCA | Visit-level rank 4 |
| mFPCA covariance / inner product | Fixed requested whole-trajectory rank R=4 for all p and J; up to 10 univariate components for covariance method |
| LFM-mFACEs | Fixed fitted L=4; PVE=0.95; cubic spline q=15 for both J; max_iter=300, tolerance=1e-6, search length=14 |

The user chose R=4 to follow the original nominal latent-dimension convention
R=d1+d2. The requested rank is capped by sample size and numerical spectral
support, with requested and actual ranks recorded. Four scalar scores for an
entire mFPCA trajectory do not give the same temporal flexibility as four
time-varying LFM processes or HPPCA's static/dynamic split. This is not a claim
of equal effective degrees of freedom. Other rank conventions, including
12/22 or 42/102/162, are deferred and are not run in this batch.

The univariate request of ten is an intermediate expansion limit, not the
final latent dimension. It is motivated by the seven distinct trigonometric
functions plus three polynomials in the DGM; the fitting code receives only
the count, not the generating functions. The estimated span need not equal
the true span. The inner-product implementation does not use the univariate
FPCA decomposition, as in the preceding experiments.

The same task additionally fits the previously specified HPPCA(1,3), whose
nominal dimension also sums to four. Both mFPCAs fit directly with R=4; no
extra FPCA rank sensitivities are requested. The primary configuration
represents five methods; each task runs six parameter fits including
HPPCA(1,3). Optional post-fit rank truncation remains available in the code
but is disabled in 0_6.

L=4 and d1+d2=4 align the maximum shared outcome-loading dimension. They do not
match temporal flexibility, outcome-specific processes, or overall effective
capacity. HPPCA has no true W1/W2/ell under this DGM: recovery fields are marked
not applicable, while d1/d2 remain explicitly fitted dimensions.

The q=15 spline choice was checked **before scoring any simulation results**
using projection of the known design functions. Maximum relative L2 errors
were approximately 86.5%, 8.0%, and 0.48% at q=5,10,15. This checks the
approximation space, not the fitted smoothing accuracy. The upstream mfaces
noise floor 1e-6 and LFM PVE=0.95 are unchanged.

### Numerical spectral support and inherited sparse-data handling

FDApy 1.0.3's internal eigendecomposition does not explicitly order eigenpairs,
clips negative eigenvalues to zero, and can then retain a zero mode when many
components are requested. Its inner-product reconstruction divides by the
square root of these eigenvalues. A small J=10 integration case exposed
nonfinite predictions through this path.

This new protocol enables `--mfpca_positive_rank_cap`: a scoped wrapper
uses the same `np.linalg.eig`, orders pairs by decreasing eigenvalue, and retains
only values above the numerical-rank tolerance
`machine_epsilon * matrix_dimension * max_abs_eigenvalue` before UFPCA/MFPCA
constructs eigenfunctions. It records every requested/available/retained count.
This is based on the estimated matrix, never on masked truth or MSE. Package
files and the legacy simulation default are unchanged. The local function
bindings are restored even if fitting fails.

The covariance route uses FDApy's univariate PACE internally and NumInt for
final multivariate scoring; the inner-product route uses InnPro. A completely
unobserved subject/outcome curve retains the legacy zero placeholder at the
first planned time. This is a known approximation, recorded by
`empty_curve_count` and `empty_curve_policy`, not conditional missing-data
integration. The rank change does not alter these existing scoring rules.

## Outputs, timing and restart

- `dataset_manifest.json`: all DGM settings, seed, fixed loadings seed, SNR
  convention, source/data hashes, actual missing fraction, and retention state.
- `hppca_d2x2/`, `hppca_d1x3/`, `comparison/`: per-fit CSV/JSON, predictions,
  fitted objects, covariance outputs, and warnings.
- `metrics.csv`: five primary methods, HPPCA(1,3), and the oracle reference,
  distinguished by `role`: seven rows for the standard 0_6 configuration.
- `oracle_predictions.npz`, `oracle_metrics.csv`, `oracle_run.json`: known-DGM
  Gaussian conditional prediction and expected missing-target risk. This is
  an evaluation reference, not fitted using truth and not a rank-constrained
  reconstruction ceiling. No true latent scores/parameters are passed to fits.
- `logs/`, `run_*.json`: stage arguments, logs, failures, timing/environment.
  `completion.json` inventories completed artifacts for reuse.

Missing noisy-response and signal errors, coverage, actual dimensions,
convergence/failures, wall-clock fit/prediction times, and sampled memory are
saved together. HPPCA retains cumulative E/M timings and sparse likelihood
checkpoints. Runtime is wall-clock time under a 3-CPU budget, not CPU time.
Simulation, truth-based evaluation, and final serialization are excluded;
optional FPCA truncation and oracle costs are explicitly separate.

0_6 removes `dataset.npz` and `visit_times.csv` only after all six requested fits
and evaluations complete. It retains inputs on failure. Completed fits can be
reused, and compatible incomplete HPPCA fits can restart with `--resume`.
The same finished configuration is checked before data regeneration, so routine
resubmission does not recreate deleted inputs or depend on bitwise identical
cross-node floating-point generation. Extending a cleaned case with different
fit settings still requires exact input reconstruction; mismatched bytes are
rejected. Omit `--discard-data-after-success` to retain inputs for development.

The batch contains **1800 tasks**, with `--array=1-1800%300`, 3 CPUs, 64 GB and
72 hours per task. The 64 GB reservation is provisional; small integration
checks do not establish full-scale resource requirements. Full FDApy models
are retained for later analysis and can be substantially larger than inputs.

Results: `sim_results/lfm_eigenfunction_20260930_section3_2/`.
Detailed outer logs: `sim_log/log_lfm_eigenfunction_20260930_section3_2/<case>/`.
Slurm logs: `sim_log/lfm_dgm_<array_id>_<task_id>.out`.
No job dependency or submission is embedded in the script.

## Inspect and validate

```bash
bash code/0_6_submit_lfm_eigenfunctions.sh --list-grid
bash code/0_6_submit_lfm_eigenfunctions.sh --dry-run 1501
python code/HPPCA/simulations/section_3_2_lfm_eigenfunctions/simulate_and_fit_lfm_dgm.py --describe-design --p 30 --J 10
```

Auxiliary checks are outside the package in
`code/simulation_checks/check_lfm_eigenfunctions.py` and
`code/simulation_checks/check_lfm_dgm_integration.py`. Evidence is saved under
`code/simulation_checks/lfm_dgm_validation_20260930/`. Real J=5/J=10 integrations
use small n and deliberately short iteration limits; they establish execution
and output correctness, not accuracy rankings or convergence of the paper runs.
Those original integration records used the initial high-rank proposal.
Checks for the final R=4 settings are under
`code/simulation_checks/lfm_rank4_submission_20260930/`.
