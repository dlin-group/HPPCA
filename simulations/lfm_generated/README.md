# LFM-generated data

Data generated from the latent factor model (LFM) at participant-specific visit times: Web Appendix E.9, Web
Table 8 and Web Figure 6(B). Entry point: `simulate_and_fit_lfm_dgm.py`; driver: `../drivers/lfm_generated.sh`
(1800 tasks). This misspecification experiment is separate from the HPPCA-generated experiments
(`../drivers/hppca_regular.sh`, `../drivers/irregular_p50.sh`).

## Source and model

The four shared processes use **Li and Xiao (2023), Web Appendix K.1, case
(3), L=4**, including its three functions and three variance weights per
process. The outcome-specific functions and weights follow the same paper's
Simulation I. Sources: [paper](https://doi.org/10.1111/biom.13924)
and its supplement, and [author code](https://github.com/rli20ST758/FLFM/tree/01ad7128250aeea1caecf24bde128aa5796ba43a).
The authors' `GenerateData_L2.R` illustrates the construction; its L=2 functions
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
| Actual visit times | Independent uniforms in the visit windows of `../irregular_times/`, h=4 |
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
subject's actual times. These datasets are not paired with the HPPCA-generated experiments just
because seed numbers coincide. Gaussian eigenfunction expansions still define a GP;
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

R=4 follows the original nominal latent-dimension convention
R=d1+d2. The requested rank is capped by sample size and numerical spectral
support, with requested and actual ranks recorded. Four scalar scores for an
entire mFPCA trajectory do not give the same temporal flexibility as four
time-varying LFM processes or HPPCA's static/dynamic split. This is not a claim
of equal effective degrees of freedom. Other rank conventions, including
12/22 or 42/102/162, are not run.

The univariate request of ten is an intermediate expansion limit, not the
final latent dimension. It is motivated by the seven distinct trigonometric
functions plus three polynomials in the DGM; the fitting code receives only
the count, not the generating functions. The estimated span need not equal
the true span. The inner-product implementation does not use the univariate
FPCA decomposition, as in the preceding experiments.

By default the script also fits HPPCA(1,3), whose nominal dimension also sums
to four (`--hppca_ranks 2,2 1,3`); the driver passes `--hppca_ranks 2,2`, so the
paper's runs fit five methods. Both mFPCAs fit directly with R=4. Optional post-fit rank truncation remains available in the code
but is disabled in the driver.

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
- `hppca_d2x2/` (and `hppca_d1x3/` when requested), `comparison/`: per-fit CSV/JSON, predictions,
  fitted objects, covariance outputs, and warnings.
- `metrics.csv`: the five methods (and HPPCA(1,3) when requested) and the
  oracle reference, distinguished by `role`.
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

The driver removes `dataset.npz` and `visit_times.csv` only after all requested fits
and evaluations complete. It retains inputs on failure. Completed fits can be
reused, and compatible incomplete HPPCA fits can restart with `--resume`.
The same finished configuration is checked before data regeneration, so routine
resubmission does not recreate deleted inputs or depend on bitwise identical
cross-node floating-point generation. Extending a cleaned case with different
fit settings still requires exact input reconstruction; mismatched bytes are
rejected. Omit `--discard-data-after-success` to retain inputs for development.

The driver has **1800 tasks** (3 CPUs each; 64 GB and 72 hours per task were reserved).

## Inspect

```bash
bash simulations/drivers/lfm_generated.sh --list-grid
python simulations/lfm_generated/simulate_and_fit_lfm_dgm.py --describe-design --p 30 --J 10
```
