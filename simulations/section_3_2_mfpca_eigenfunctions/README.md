# Section 3.2: general multivariate FPCA eigenfunction DGM

Prepared 2026-09-30. Entry point: `simulate_and_fit_mfpca_dgm.py`.
Batch: `code/0_7_submit_mfpca_eigenfunctions.sh`. **Submitted as job 3035253**
(1800 tasks; at most 300 concurrent; 3 CPUs, 64 GB and 72 hours per task).
Submission records and the frozen source used by this job are under
`sim_results/mfpca_eigenfunction_20260930_section3_2/_submission/`.
Initial queue check: all tasks pending; Slurm had not assigned a pending reason.
The follow-up check showed all 1800 tasks pending with `AssocGrpMemLimit`
(account/group memory allocation limit); no task had started.
The snapshot preserves the code validated before submission; later workspace edits
do not change this submitted batch.
This complements the LFM-generated experiment in 0_6.

## Model and source

At each subject's actual visit time, use normalized time
`u=(t-10)/(10J-10)` and generate

\[
Y_{ik}(u)=\sum_{r=1}^{4}c_{ir}\phi_{rk}(u)+\epsilon_{ik}(u),
\qquad c_{ir}\stackrel{ind}{\sim}N(0,\lambda_r),
\quad\epsilon_{ik}(u)\stackrel{ind}{\sim}N(0,0.25).
\]

Each subject has **four scalar scores in total**, reused over all times and
outcomes. Each eigenfunction is a vector of p curves. There is no additional
outcome-specific functional process; FICC therefore is not a parameter in
this experiment. Scores, measurement errors, missingness, and visit times are
independent.

This is the standard multivariate Karhunen–Loève representation used by
[FDApy's simulation example](https://fdapy.readthedocs.io/en/v1.0.2/auto_examples/simulation/plot_karhunen_multivariate.html).
The pinned local FDApy 1.0.3 `KarhunenLoeve` implementation was also inspected.
Its linear eigenvalue profile has proportions 4:3:2:1 when R=4. The vector
eigenfunctions below are our explicitly specified design, not an unchanged
package default or a reproduction of the Li–Xiao LFM simulation.

The generator evaluates finite analytic functions directly at individual
times. FDApy's public generator normally evaluates on a common grid. A check
using its public `MultivariateBasis` and `KarhunenLoeve` classes verifies that
our evaluation agrees with the package representation for the same scores and
vector functions. The comparison methods continue to use the existing
FDApy, pyppca, and R mfaces implementations.

## Vector eigenfunctions and variance calibration

Use the five scalar functions

\[
b(u)=\bigl(1,\sqrt2\sin(2\pi u),\sqrt2\cos(2\pi u),
\sqrt2\sin(4\pi u),\sqrt2\cos(4\pi u)\bigr)^T.
\]

They are orthonormal on [0,1]. A fixed Gaussian draw of size (5p)-by-4 is
QR-orthonormalized with positive diagonal sign convention, then reshaped to
coefficients `A[k,b,r]`. Set

\[
\phi_{rk}(u)=\sum_{b=1}^{5}A_{kbr}b_b(u).
\]

Thus `sum_k integral phi_rk(u)*phi_sk(u) du = delta_rs`. Orthogonality is in
the product function space, not separately within each outcome or at each
time point. `basis_seed=20260930` is indexed by p and held fixed across
replicates; nothing is chosen using fitted errors.

The eigenvalues are `p*sigma2*SNR*(0.4,0.3,0.2,0.1)`, making the **average
integrated signal/noise ratio across outcomes exactly 5** for each p. The
noise variance is common, so individual outcomes can have different SNRs.
These functions/eigenvalues are defined using integration over normalized u;
their numerical eigenvalues on physical time have the corresponding interval
length scaling. Signal amplitudes are unchanged by this convention.

The outcome directions change with time. For the fixed design, the coefficient
matrix obtained by combining all time-basis columns has rank 10/20/20 for
p=10/30/50, rather than four. This is a dimension of the union of outcome
directions, **not additional subject scores**. It rules out representing these
functions in a single fixed four-dimensional outcome-loading space.

This differs from LFM's fixed beta multiplying four shared processes and from
the fitted HPPCA's fixed W1/W2 with stationary kernels. It is a model-correct
rank-four functional scenario for mFPCA, not a guarantee that its sparse-data
estimator will fit it accurately. Gaussian KL expansions are still Gaussian
processes; the experiment does not claim misspecification of every GP model.

## Scenario grid and fitting settings

| Setting | Value |
|---|---|
| True functional rank | R_true=4 |
| Subjects and outcomes | n=1000; p=10,30,50 |
| Planned visits | J=5,10, fixed within a scenario |
| Actual times | Independent uniform draws in the 0_5/0_6 visit windows, h=4 |
| Missingness | Entry-wise MCAR, rates 0.1,0.3,0.5 |
| Replicates | Seeds 1–100 in every combination |
| Mean and noise | Zero mean; independent noise variance 0.25 |
| Signal strength | Average integrated SNR=5; no FICC parameter |
| HPPCA | Main (d1,d2)=(2,2), plus existing (1,3) sensitivity; RBF, window algo1 initialization, max_iter=50000, tolerance=1e-4 |
| PPCA | Per-visit rank 4 |
| Both mFPCAs | Final R=4, no other-rank sensitivity; covariance route's intermediate univariate limit remains 10 |
| LFM-mFACEs | Fitted L=4, q=15, PVE=0.95, original noise floor 1e-6; max_iter=300, tolerance=1e-6, search length=14 |

This retains the nominal latent-dimension comparison requested for 0_6.
HPPCA's static/dynamic processes, mFPCA's four scalar scores, and LFM's four
shared curves have different total capacities. The R_true label is never
reported as an LFM generating factor count or an HPPCA generating dimension.
No HPPCA W1/W2/ell recovery targets exist for this DGM.

Four separate RNG streams control visits, scores, noise, and masks. For fixed
p/J/seed, the three missing rates share complete curves and nested masks.
RNG streams are separated from the older DGMs: identical seed numbers alone
do not establish pairing with 0_3–0_6.

Existing comparator behavior is retained: FDApy positive-spectrum ordering
and numerical-rank capping, final NumInt/InnPro scoring, and the legacy zero
placeholder for a completely missing subject/outcome curve. The latter is a
known approximation, recorded by `empty_curve_count` and `empty_curve_policy`.
This experiment does not silently change that sparse-data treatment.

## Outputs and batch

Each task generates one shared input and runs all five primary methods, the
HPPCA(1,3) sensitivity, and an evaluation-only known-parameter Gaussian
conditional oracle. It writes seven rows to `metrics.csv`, distinguished by
`role`, and saves predictions, fitted models, per-method CSV/JSON, warnings,
and stage logs. Missing noisy-response/signal errors, coverage, wall-clock
times, sampled memory, convergence, and actual ranks are recorded together.
HPPCA E/M times are cumulative; no per-iteration E/M timing is saved.
Oracle work and truth-based evaluation are separate from fit/prediction time.

Shared `dataset.npz` and `visit_times.csv` are deleted only after all requested
fits/evaluations succeed; failed cases retain them. The manifest retains
settings, seeds, hashes, per-outcome SNRs, and the small population coefficient
and eigenvalue arrays. Completed compatible cases are checked before input
regeneration and can be reused without refitting; missing completed artifacts
cause an explicit error. Extending a cleaned case still requires exact
reconstruction of its input bytes.

There are **1800 tasks**, with `--array=1-1800%300`, 3 CPUs, 64 GB and 72 hours
per task. The memory reservation is provisional; no full n=1000/p=50 resource
pilot has been run. Fitted FDApy objects can be substantially larger than the
shared inputs even at final R=4.

- Results: `sim_results/mfpca_eigenfunction_20260930_section3_2/`.
- Detailed outer logs: `sim_log/log_mfpca_eigenfunction_20260930_section3_2/<case>/`.
- Slurm logs: `sim_log/mfpca_dgm_<array_id>_<task_id>.out`.

The script contains no submission command or job dependency. Existing job
3031701 uses its frozen 0_6 source and is unaffected by these workspace changes.

## Validation

Eight scientific/grid checks cover joint orthogonality, SNR, changing outcome
directions, agreement with FDApy's public KL representation, RNG/masks,
oracle conditioning, invalid inputs, and all 1800 distinct settings/seeds.
Real n=32/p=10 J=5/J=10 integrations use deliberately short iterations to check
all fits, output coverage, cleanup/reuse, and failure retention. They do not
establish convergence or provide paper results. Adapter parity is checked
against the frozen 0_6 source on an LFM-generated dataset.

Checks and evidence are outside the package:
`code/simulation_checks/check_mfpca_eigenfunctions.py`,
`code/simulation_checks/check_mfpca_dgm_integration.py`, and
`code/simulation_checks/mfpca_dgm_validation_20260930/`.

```bash
bash code/0_7_submit_mfpca_eigenfunctions.sh --list-grid
bash code/0_7_submit_mfpca_eigenfunctions.sh --dry-run 1501
python code/HPPCA/simulations/section_3_2_mfpca_eigenfunctions/simulate_and_fit_mfpca_dgm.py --describe-design
```
