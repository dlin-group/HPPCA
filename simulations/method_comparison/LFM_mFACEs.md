# LFM-mFACEs: sources, model and sparse-observation adaptation

The comparison script `simulate_and_fit_comparison_models.py` provides the method `LFM_mFACEs`. It is a
**two-stage sparse-observation adaptation based on two papers**, not an unmodified run of the authors' FLFM
software.

## 1. Software reused and code added

| Source | Role here |
|---|---|
| Ruonan Li and Luo Xiao (2023), *Latent factor model for multivariate functional data*, [DOI](https://doi.org/10.1111/biom.13924); [authors' FLFM code](https://github.com/rli20ST758/FLFM/tree/01ad7128250aeea1caecf24bde128aa5796ba43a) | The LFM model, the least-squares covariance criterion and the shared/individual PVE convention. `FLFM.R`, `Renew_C.R`, `Renew_beta.R`, `Renew_G_sigma.R` and the prediction code were checked. The repository is a set of R scripts, not a package for sparse data. |
| Cai Li, Luo Xiao and Sheng Luo (2020), *Fast covariance estimation for multivariate sparse functional data*, [DOI](https://doi.org/10.1002/sta4.245); [mfaces package](https://cran.r-project.org/package=mfaces), [authors' repository](https://github.com/cli9/mfaces) | **Called directly**: `mface.sparse()` of `mfaces` 0.1-4 with its `face` mean estimate, P-spline covariance smoothing and fast participant-level iGCV. The package is GPL-3; authorship and licence remain with the original software. |
| `mfaces_covariance.R` | Passes the observed records to the R package, corrects the participant index for missing outcomes, uses a common spline basis, and returns the mean, signal covariance, noise and a reusable model. |
| `lfm_mfaces.py` | The LFM decomposition of the covariance, optional cross-validation of the number of factors, and conditional prediction from observed coordinates only (NumPy/SciPy). |

The authors' FLFM implementation takes complete participant-by-time matrices; its `sparse=TRUE` option refers to
sparse **loadings**, not to missing observations. The implementation here therefore does not fill missing values
with zeros before calling FLFM, and does not relabel the mFACEs output as LFM.

Pinned R dependencies: `mfaces 0.1-4`, `face 0.1-8`, `matrixcalc 1.0-6`, and `jsonlite 2.0.0` for the installer. The
versions of R, Matrix, mgcv and these packages are saved with every result (R prints `0.1-4` as `0.1.4`).

## 2. Model and relation to HPPCA

For participant i, outcome k and time t,

    Y_ik(t) = mu_k(t) + sum_{l=1}^{L} beta_kl U_il(t) + V_ik(t) + eps_ik(t).

- `mu_k(t)`: mean curve of outcome k.
- `U_il(t)`: L latent curves shared by a participant's outcomes through the loadings beta (the cross-outcome
  dimension reduction).
- `V_ik(t)`: an additional random curve specific to outcome k.
- `eps_ik(t)`: measurement error with outcome-specific variance `sigma2_k`.

The shared processes are mutually uncorrelated, the outcome-specific processes are mutually uncorrelated, and both
are uncorrelated with the noise, so the signal covariance is

    K_kk'(s, t) = sum_l beta_kl beta_k'l C_l(s, t) + 1(k = k') G_k(s, t),

with orthonormal columns of beta and C, G estimated by smoothing rather than fixed to an RBF or Matern form.

HPPCA splits the signal into a time-invariant participant effect and a time-varying effect, both acting on all
outcomes through loadings. LFM splits it into shared dynamic curves and outcome-specific dynamic curves, so U is not
HPPCA's Z1 and V is not HPPCA's Z2. L counts shared processes; V is not counted in L. Comparing L with d1 + d2 matches
the number of shared factors, not the total dimension or capacity. The run records `lfm_L`, the numbers of shared
and individual scores and their sum; in LFM rows `subject_latent_dimension` is that nominal score count. The
candidates satisfy `L <= floor((p - 1) / 2)`, implied by a sufficient identifiability condition of the paper.

## 3. Two-stage estimation and prediction

### 3.1 Sparse covariance by mFACEs

Only observed `(participant, time, outcome, y)` records go to R; no complete data, true loadings, true noise or
masked values. `face` estimates the means; `mfaces` estimates auto- and cross-covariances from within-participant
products, smooths them with tensor-product penalized B-splines, and makes the combined signal covariance positive
semidefinite. Its smoothing-parameter selection is used as is. In cross-validation, this stage runs once per fold
and all candidate L share it.

Three local adaptations for sparse designs (the installed package is not modified):

1. `mfaces 0.1-4` loops only over participants observed in the first outcome. The adapter loops over all observed
   participants.
2. For an outcome pair, participants with no product are dropped (zero group sizes) before iGCV; a pair with fewer
   than two common participants raises an error.
3. All outcomes and pairs use one normalized time domain and one spline basis, of dimension at most 10 by default,
   reduced to the number of distinct times of each outcome (at least 4). The Gram matrix is computed on a dense
   auxiliary grid and checked for full rank; the grid adds no observations.

`mfaces` separates the measurement error; its `Theta` represents the signal covariance in the common orthonormal
basis, so no noise is subtracted again. The package's floor of `1e-6` for non-positive noise estimates is kept and
reported in the R diagnostics.

### 3.2 LFM structure on that covariance

With `Khat_kk'` the stage-one covariance in the orthonormal basis, stage two minimizes

    sum_{k,k'} || Khat_kk' - sum_l beta_kl beta_k'l C_l - 1(k = k') G_k ||_F^2,
    subject to beta' beta = I, C_l >= 0, G_k >= 0 (positive semidefinite).

C and G are updated by constrained least squares and beta by descent steps that keep its columns orthonormal and do
not increase the objective. beta starts from the estimated integrated covariance. Iterations stop on the relative
change of the objective and the constrained gradient; reaching the iteration limit is recorded as
`converged=False`.

Differences from FLFM: the covariance is smoothed once by mFACEs and its mean and noise are kept, whereas FLFM
smooths C and G and updates the noise within its iterations. The two estimators are not claimed to agree on complete
data, nor does the adaptation inherit all theoretical guarantees of the paper. The loading optimizer and the
initialization also differ.

Before prediction, components are truncated at PVE 0.95 (default): the eigenvalues of the shared C together, and each
G separately. C and G are saved before and after truncation.

### 3.3 Prediction of missing values

Under the Gaussian working model, with O the observed and M the target coordinates of a participant,

    Yhat_M = muhat_M + Khat_MO (Khat_OO + Rhat_OO)^{-1} (Y_O - muhat_O),

computed by Cholesky solves (or the Woodbury form when smaller). An entirely missing outcome borrows information
from the other outcomes; a participant with no observation gets the estimated mean. Times may be common `(J,)` or
participant-specific `(n, J)`.

## 4. Fixed number of factors, optional selection, timing

The simulations fix the number of shared processes with `--lfm_rank L`. Without `--lfm_rank` or `--lfm_ranks` the
script stops before generating or fitting data.

- `--lfm_rank 4` fixes four shared processes without cross-validation; `L = 0` is allowed.
- L fixes the number of shared factors; PVE fixes how many temporal components are kept for prediction (shared C
  jointly, each G separately), which can vary across replicates.
- `--lfm_ranks L1 L2 ...` selects L by 5-fold cross-validation over participants: only training participants enter
  the mean, covariance, smoothing and loading estimates; 20% of the visible entries of validation participants are
  masked and predicted from the rest (each participant keeps at least one entry); the weighted MSE chooses L, ties
  going to the smaller L. The final fit with the chosen L uses all visible data.
- `total_time` / `fit_predict_seconds` include R start-up, data exchange, fitting and prediction, and the
  cross-validation when requested. Covariance, optimization, prediction and CV times are also reported; the CV time
  overlaps the others.

## 5. Running and outputs

Install the R dependencies into a separate library (the Python environment is not changed):

```bash
Rscript --vanilla simulations/method_comparison/install_lfm_dependencies.R /path/to/local/R/library
```

Add LFM to an existing dataset (L = 4 shown as an example):

```bash
python simulations/method_comparison/simulate_and_fit_comparison_models.py \
  --dataset_npz /path/to/saved_dataset.npz \
  --savepath /path/to/comparison_results \
  --methods LFM_mFACEs --lfm_rank 4 \
  --lfm_rscript /path/to/Rscript \
  --lfm_r_library /path/to/local/R/library
```

The default method list contains the three other comparators; LFM must be requested. `HPPCA_RSCRIPT` and
`HPPCA_R_LIBRARY` can replace the two options. Reuse saved datasets with `--dataset_npz` rather than regenerating
them, and let only one process write a given comparison CSV. In the paper, `../drivers/lfm_regular.sh` fits LFM to the
datasets of `../drivers/hppca_regular.sh` (L = 4 for J = 5 and L = 8 for J = 10, PVE 0.95) and writes to its own
result folder.

Outputs:

- one LFM row in `compare_metrics_partial_<tag>.csv` (other methods' rows are kept) with MSE/MAE, coverage,
  runtime, memory, status, `lfm_L`, CV MSE, PVE, basis dimension, score counts, iterations, convergence and stage
  times;
- `fit_LFM_mFACEs_<tag>.npz`: predictions, beta, C and G (before and after truncation), score counts, noise, mean,
  time basis and objective history;
- `fit_LFM_mFACEs_<tag>_run.json`: settings, source hashes, Python and R versions, warnings, rank selection and
  failures;
- `fit_LFM_mFACEs_<tag>_lfm/`: R logs, diagnostics and compact NPZ/RDS files of each CV fold and of the final mFACEs
  fit, with `rank_cv.csv` and the validation masks.

Completed results with matching source, environment and settings are reused; other methods are not rerun unless
requested. The R aggregator keeps LFM rows and their failure and nonconvergence counts, and the plot script shows
LFM on a full vertical axis.

## 6. Checks

The implementation was checked against the FLFM covariance contraction on dense data, by finite-difference loading
gradients, by recovery of a known LFM covariance, by comparing conditional predictions at irregular coordinates with
the direct Gaussian formula, and, for the R adapter, against unmodified `mfaces` on complete data with a common basis
(maximum covariance difference about 1.7e-12) and under permutations of outcomes with entirely missing outcomes and
irregular times (relative error below 5e-15). Integration runs covered missing R dependencies, J = 10, p = 10 with
irregular times and 70% missingness, including entirely missing outcomes and participants. These checks concern the
implementation; they are not paper results and do not show equivalence with the authors' dense FLFM algorithm.
