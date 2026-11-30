
# simulate_and_fit_comparison_models.py  (TAGGED FILENAMES)
# -----------------------------------------------------------------------------
# Methods: PPCA, mFPCA (FDApy), optional LFM_mFACEs sparse-observation adaptation.
#
# All intermediate files are saved with a unique TAG derived from parameters:
#   TAG = n{n}_J{J}_p{p}_d1{d1}_d2{d2}_r{rate}_s{truesigma2}_km{kernel_method}_ell{ell_str}_sd{seed}
# where ell_str is "ell1xell2x..." if multiple, with 4-decimal precision.
# -----------------------------------------------------------------------------

import os, argparse, warnings
import sys
import time
import pickle
import json
import traceback
import gc
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pyppca import ppca
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from simulation_utils import FitMonitor, environment_record, prediction_metrics, dataset_digest, write_json

# Optional dependency: FDApy for mFPCA
try:
    # --- add IrregularValues to the imports at the top ---
    # from FDApy.representation import DenseArgvals, IrregularArgvals, DenseFunctionalData, IrregularFunctionalData, MultivariateFunctionalData
    # replace with:
    from FDApy.representation import (
        DenseArgvals, IrregularArgvals, IrregularValues,
        DenseFunctionalData, IrregularFunctionalData, MultivariateFunctionalData
    )
    from FDApy.preprocessing import MFPCA
    _HAVE_FDAPY = True
except Exception as e:
    warnings.warn(f"FDApy not available; mFPCA will be skipped. ({e})")
    _HAVE_FDAPY = False

try:
    from hppca.em_worker import rbf_kernel, matern52_kernel
except Exception:
    def rbf_kernel(x, ell, sigma_f=1.0):
        x = np.asarray(x).reshape(-1, 1)
        d2 = (x - x.T)**2
        return (sigma_f**2)*np.exp(-0.5*d2/ell**2), None
    def matern52_kernel(x, ell, sigma_f=1.0):
        x = np.asarray(x).reshape(-1, 1)
        d = np.sqrt((x - x.T)**2)
        s = np.sqrt(5.0)*d/ell
        return (sigma_f**2)*(1 + s + s**2/3.0)*np.exp(-s), None

# ---------------- Utilities ----------------
def _ensure_spd(mat, eps=1e-9, max_tries=6):
    sym = 0.5*(mat+mat.T)
    eye = np.eye(sym.shape[0])
    jitter = eps
    for _ in range(max_tries):
        try:
            np.linalg.cholesky(sym + jitter*eye)
            return sym + jitter*eye
        except np.linalg.LinAlgError:
            jitter *= 10.0
    w,v = np.linalg.eigh(sym)
    w[w<eps] = eps
    return v @ np.diag(w) @ v.T

def _masked_mse(pred, truth, mask):
    if mask.sum()==0: return float('nan')
    d = pred[mask] - truth[mask]
    return float(np.mean(d*d))

def _fmt_ell(x, precision=4):
    if x is None: return "None"
    arr = np.asarray(x).ravel()
    if arr.size==1: return f"{float(arr[0]):.{precision}f}"
    return "_".join(f"{float(v):.{precision}f}" for v in arr)

def _make_tag(n,J,p,d1,d2,rate,truesigma2,kernel_method,ell_true,seed):
    return (f"n{n}_J{J}_p{p}_d1{d1}_d2{d2}_r{rate}_s{truesigma2}_"
            f"km{kernel_method}_ell{_fmt_ell(ell_true)}_sd{seed}")

# ---------------- Simulation (same as HPPCA driver) ----------------
def simulate_data(n=100, J=5, p=20, d1=2, d2=2, rate=0.2, truesigma2=0.25,
                  ell_true=None, survey_times=None, seed=42, kernel_method="gp_iid"):
    rng = np.random.default_rng(seed)
    if survey_times is None:
        survey_times = np.linspace(10, 10*J, J).astype(float)

    if "iid" in kernel_method:
        ell_true_vec = None; kernel = "iid"
    else:
        if ell_true is None:
            ell_true_vec = np.full(d2, 10.0)
        else:
            e = np.asarray(ell_true, dtype=float).ravel()
            ell_true_vec = np.full(d2, float(e[0])) if e.size==1 else e
        kernel = "matern52" if "matern52" in kernel_method else "rbf"

    Z1 = rng.standard_normal((n, d1))
    Z2 = np.zeros((n, J, d2))

    K = []
    if kernel in ("rbf","matern52"):
        for k in range(d2):
            ellk = ell_true_vec[k]
            Kk, _ = (rbf_kernel if kernel=="rbf" else matern52_kernel)(survey_times, ellk)
            K.append(Kk)

    for i in range(n):
        for k in range(d2):
            if kernel=="iid":
                Z2[i, :, k] = rng.standard_normal(J)
            else:
                Z2[i, :, k] = rng.multivariate_normal(np.zeros(J), K[k])

    W1 = rng.standard_normal((p, d1))
    W2 = rng.standard_normal((p, d2))

    Y_full = np.zeros((n, J, p))
    for i in range(n):
        for j in range(J):
            Y_full[i, j, :] = W1 @ Z1[i] + W2 @ Z2[i, j] + np.sqrt(truesigma2)*rng.standard_normal(p)

    observed_mask = rng.random((n, J, p)) < (1.0 - rate)
    Y_obs = Y_full.copy(); Y_obs[~observed_mask] = np.nan

    truths = dict(Z1_true=Z1, Z2_true=Z2, W1_true=W1, W2_true=W2,
                  ell_true_vec=ell_true_vec, sigma2_true=float(truesigma2),
                  survey_times=survey_times, kernel_for_Z2=kernel)
    return Y_full, Y_obs, observed_mask, truths

# ---------------- Baseline PPCA ----------------
def fit_baseline_ppca(Y_obs, d_rank, return_model=False):
    """
    Baseline PPCA on (n*J) by p with rank = d_rank (treat (subject, survey) as i.i.d. rows).
    
    Now robust to cases where specific (subject, survey) pairs are completely missing.

    Returns
    -------
    Y_hat : (n, J, p)
    cov_signal : (J*p, J*p) = kron(I_J, C C^T)
    cov_full : (J*p, J*p)   = kron(I_J, C C^T + sigma2 I_p)
    sigma2_est : float
    latents : (n, J, d_rank)
    loadings : (p, d_rank)
    """
    n, J, p = Y_obs.shape
    n_total = n * J
    Y = Y_obs.reshape(n_total, p)

    # --- FIX START: Handle completely missing rows ---
    # In Baseline PPCA, a "row" is one timepoint for one subject.
    # We filter out rows that are entirely NaN.
    valid_mask = np.any(np.isfinite(Y), axis=1)
    n_valid = np.sum(valid_mask)
    
    # Log warning if data is dropped
    if n_valid < n_total:
        # Optional: print(f"[Info] fit_baseline_ppca: Dropping {n_total - n_valid} all-NaN rows.")
        Y_in = Y[valid_mask]
    else:
        Y_in = Y
    # --- FIX END ---

    # Fit PPCA on valid subset
    # C: (p, r), X: (r, n_valid), Ye: (n_valid, p)
    if n_valid == 0:
        raise ValueError("PPCA has no observed rows")
    # pyppca returns an orthonormal basis after discarding loading scales.
    # Observe its final orth() call to retain the actual fitted loadings without
    # changing any EM update. This is supported by the pinned pyppca 0.0.4.
    native_orth = ppca.__globals__["orth"]
    captured = {}
    def retain_loadings(c, *args, **kwargs):
        captured["loadings"] = c.copy()
        return native_orth(c, *args, **kwargs)
    ppca.__globals__["orth"] = retain_loadings
    try:
        C, ss, M, X, Ye = ppca(Y_in, d_rank, dia=False)
    finally:
        ppca.__globals__["orth"] = native_orth

    # --- FIX START: Reconstruct full-size matrices ---
    
    # 1. Reconstruct Latents
    # Initialize with 0 (prior mean)
    latents_flat = np.zeros((n_total, d_rank))
    
    # Handle X shape (r, n_valid) -> Transpose to assign to (n_valid, r)
    if X.shape[1] == n_valid:
        latents_valid = X.T
    else:
        latents_valid = X
        
    # pyppca's final orth() keeps only the numerically non-degenerate loading
    # directions, so it can return fewer than d_rank score columns (seen at p=10
    # with heavy missingness). Pad the missing score columns with zeros (prior
    # mean) and record the effective rank. Ye (the imputation) is unaffected.
    effective_rank = int(latents_valid.shape[1])
    if effective_rank < d_rank:
        latents_valid = np.hstack([latents_valid, np.zeros((latents_valid.shape[0], d_rank-effective_rank))])
    latents_flat[valid_mask, :] = latents_valid
    latents = latents_flat.reshape(n, J, d_rank)

    # 2. Reconstruct Y_hat
    # Initialize with NaN
    Y_hat_flat = np.full((n_total, p), np.nan)
    
    # Fill valid predictions
    if Ye.shape[0] == n_valid:
        Y_hat_flat[valid_mask, :] = Ye
    elif Ye.shape[1] == n_valid:
        Y_hat_flat[valid_mask, :] = Ye.T

    # Fill completely missing rows with the Mean (M)
    # If a row was all NaNs, the best guess is the global mean vector (which should be 0 in the simulation)
    if M is not None:
        mean_vec = M.flatten()
        invalid_mask = ~valid_mask
        Y_hat_flat[invalid_mask, :] = mean_vec

    Y_hat = Y_hat_flat.reshape(n, J, p)
    # --- FIX END ---

    # Covariance construction remains the same (based on C and ss)
    cov_signal_single = captured["loadings"] @ captured["loadings"].T
    cov_signal = np.kron(np.eye(J), cov_signal_single)
    cov_full = np.kron(np.eye(J), cov_signal_single + float(ss)*np.eye(p))

    result = (Y_hat, cov_signal, cov_full, float(ss), latents, C)
    if return_model:
        return (*result, dict(generative_loadings=captured["loadings"], basis_C=C,
                             mean=M, sigma2=float(ss), scores=latents, effective_rank=effective_rank))
    return result

# ---------------- mFPCA (FDApy, PACE) ----------------
def fit_mfpca_fdapy(Y_obs, survey_times, d1, d2, ncomp_uni,
                    methods=("covariance", "inner-product"),
                    Y_truth=None, plot_examples=0, plot_features=2,
                    plot_savepath=None, plot_seed=None,
                    ncomp_multivariate=None, extra_ranks=(), positive_rank_cap=False):
    """
    Multivariate FPCA (FDApy) with optional covariance / inner-product fitting strategies.

    Returns
    -------
    dict : mapping method_name -> {
        "Y_hat": (n,J,p) reconstruction on the survey grid,
        "sigma2_est": float residual MSE on observed entries,
        "scores_subject": (n,R) matrix of multivariate scores,
        "R_final": retained component count,
        "transform_method": string used for scoring
    }
    If Y_truth is provided and plot_examples > 0, a comparison plot between the truth and
    both reconstructions is generated (saved to plot_savepath if provided, otherwise shown).
    """
    preparation_start = time.perf_counter()
    n, J, p = Y_obs.shape
    survey_times = np.asarray(survey_times, dtype=float)
    if survey_times.shape == (J,):
        subject_times = np.broadcast_to(survey_times, (n,J))
    elif survey_times.shape == (n,J):
        subject_times = survey_times
    else:
        raise ValueError("survey_times must have shape (J,) or (n,J)")
    if not np.isfinite(subject_times).all() or np.any(np.diff(subject_times,axis=1) <= 0):
        raise ValueError("Each subject needs finite, strictly increasing visit times")

    # --- Build per-feature IrregularFunctionalData correctly (dicts; 1-D values) ---
    components = []
    for k in range(p):
        arg_d = {}
        val_d = {}
        for i in range(n):
            m = np.isfinite(Y_obs[i, :, k])
            t_i = subject_times[i,m]
            y_i = np.asarray(Y_obs[i, m, k], dtype=float)
            if t_i.size == 0:
                t_i = np.array([subject_times[i,0]], dtype=float)
                y_i = np.array([0.0], dtype=float)
            arg_d[i] = DenseArgvals({'input_dim_0': t_i})
            val_d[i] = y_i

        irr_arg = IrregularArgvals(arg_d)
        irr_val = IrregularValues(val_d)
        components.append(IrregularFunctionalData(irr_arg, irr_val))

    mfd = MultivariateFunctionalData(components)

    # --- Choose target dimension and caps ---
    R_target = int(max(1, d1+d2) if ncomp_multivariate is None else ncomp_multivariate)
    if R_target < 1 or ncomp_uni < 1 or any(r < 1 or r > R_target for r in extra_ranks):
        raise ValueError("Require positive FPCA dimensions; extra ranks cannot exceed the primary target")
    R_cap = min(n - 1, p * ncomp_uni)
    R_final = max(1, min(R_target, R_cap))

    uni_exp = [{
        "method": "UFPCA",
        "n_components": ncomp_uni,
        "method_smoothing": "PS"
    } for _ in range(p)]

    def _reconstruct_on_grid(mfd_obj):
        Y_hat = np.zeros((n, J, p))
        for fk in range(p):
            comp = mfd_obj.data[fk]
            if hasattr(comp, "values") and hasattr(comp.values, "data"):
                arr = np.asarray(comp.values)
                if arr.ndim == 2:
                    grid = np.asarray(comp.argvals['input_dim_0'], dtype=float)
                    if np.array_equal(grid, survey_times):
                        Y_hat[:, :, fk] = arr
                    else:
                        # Sparse data can omit a grid point for an entire outcome.
                        # Use the returned coordinates instead of assuming J columns.
                        Y_hat[:, :, fk] = np.vstack([np.interp(subject_times[i], grid, row) for i,row in enumerate(arr)])
                else:
                    Y_hat[:, :, fk] = np.tile(arr, (n, 1))[:, :J]
            else:
                for ii in range(n):
                    t_i = np.asarray(comp.argvals[ii]['input_dim_0'], dtype=float)
                    if hasattr(comp, "values"):
                        y_i = np.asarray(comp.values[ii], dtype=float)
                    else:
                        y_i = np.asarray(comp.data[ii], dtype=float)
                    if t_i.size >= 2:
                        Y_hat[ii, :, fk] = np.interp(subject_times[ii], t_i, y_i, left=y_i[0], right=y_i[-1])
                    else:
                        Y_hat[ii, :, fk] = y_i[0]
        return Y_hat

    preparation_seconds = time.perf_counter()-preparation_start
    from fdapy_positive_spectrum import positive_spectrum
    results = {}
    for method_name in methods:
        method_key = method_name.replace("_", "-")
        if method_key == "inner-product":
            mfpca = MFPCA(n_components=R_final, method=method_key)
            fit_start = time.perf_counter()
            with positive_spectrum(positive_rank_cap) as spectrum_audit:
                mfpca.fit(mfd, method_smoothing="PS")
            fit_seconds = time.perf_counter()-fit_start
            transform_method = "InnPro"
            score_start = time.perf_counter()
            scores = mfpca.transform(method=transform_method)
        elif method_key == "covariance":
            mfpca = MFPCA(n_components=R_final, method=method_key, univariate_expansions=uni_exp)
            fit_start = time.perf_counter()
            with positive_spectrum(positive_rank_cap) as spectrum_audit:
                mfpca.fit(mfd, method_smoothing="PS")
            fit_seconds = time.perf_counter()-fit_start
            transform_method = "NumInt"
            score_start = time.perf_counter()
            scores = mfpca.transform(mfd, method=transform_method)
        else:
            raise ValueError(f"Unknown mFPCA method: {method_name}")
        score_seconds = time.perf_counter()-score_start
        reconstruction_start = time.perf_counter()
        mfd_recon = mfpca.inverse_transform(scores)
        Y_hat = _reconstruct_on_grid(mfd_recon)
        reconstruction_seconds = time.perf_counter()-reconstruction_start
        # These are sensitivity predictions from ONE fitted covariance/basis.
        # Do not charge their incremental cost to the primary method's runtime.
        extra_predictions, extra_seconds = {}, {}
        for rank in sorted(set(extra_ranks)):
            extra_start = time.perf_counter()
            limited = np.array(scores, copy=True)
            limited[:, rank:] = 0.
            extra_predictions[rank] = _reconstruct_on_grid(mfpca.inverse_transform(limited))
            extra_seconds[rank] = time.perf_counter()-extra_start
        results[method_name] = dict(
            Y_hat=Y_hat,
            scores_subject=np.asarray(scores),
            R_final=int(np.asarray(scores).shape[1]), R_requested=R_target,
            spectrum_audit=spectrum_audit,
            extra_predictions=extra_predictions, extra_prediction_seconds=extra_seconds,
            postfit_sensitivity_seconds=sum(extra_seconds.values()),
            transform_method=transform_method,
            model=mfpca,
            phase_seconds=dict(input_preparation_seconds=preparation_seconds,
                               fit_seconds=fit_seconds, score_seconds=score_seconds,
                               reconstruction_seconds=reconstruction_seconds),
            empty_curve_count=int(np.sum(~np.any(np.isfinite(Y_obs), axis=1))),
            empty_curve_policy="legacy zero placeholder at subject's first planned time",
            reconstruction_policy="actual output grid to each subject's target times; linear interpolation with constant boundary extrapolation",
            subject_specific_times=survey_times.ndim == 2,
            observed_time_union_max=max(len(c.argvals.to_dense()['input_dim_0']) for c in components)
        )
        print(f"[mFPCA {method_name}] Retained R_final={R_final} components using {transform_method} scoring.")

    if (Y_truth is not None and plot_examples > 0 and
            "covariance" in results and "inner-product" in results):
        _plot_mfpca_comparison(
            Y_truth,
            results["covariance"]["Y_hat"],
            results["inner-product"]["Y_hat"],
            survey_times,
            n_subjects=plot_examples,
            n_features=plot_features,
            savepath=plot_savepath,
            seed=plot_seed
        )

    return results


# ---------------- I/O helpers ----------------
def save_full_dataset_npz(save_dir, Y_full, Y_obs, observed_mask, truths, tag):
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, f"dataset_full_{tag}.npz")
    np.savez_compressed(path,
                        Y_full=Y_full, Y_obs=Y_obs, observed_mask=observed_mask,
                        W1_true=truths["W1_true"], W2_true=truths["W2_true"],
                        Z1_true=truths["Z1_true"], Z2_true=truths["Z2_true"],
                        survey_times=truths["survey_times"],
                        ell_true_vec=np.asarray([] if truths["ell_true_vec"] is None else truths["ell_true_vec"]),
                        sigma2_true=np.array([truths["sigma2_true"]], float))
    return path

def mfpca_parameter_summary(model, max_grid=101):
    """Plain-array eigenvalues, eigenfunctions and noise variance of an FDApy MFPCA.

    Never stores the FDApy object. Components already sharing one grid of at
    most max_grid points are kept on that grid; otherwise (e.g. irregular
    times, whose union grid has thousands of points) each component is linearly
    interpolated to a common max_grid-point grid over the observed time range.
    """
    # The covariance method returns BasisFunctionalData (coefficients x basis);
    # evaluate it on its grid first. Inner-product returns grid data already.
    components = [c if hasattr(c, "argvals") else c.to_grid() for c in model.eigenfunctions.data]
    grids = [np.asarray(c.argvals["input_dim_0"], dtype=float) for c in components]
    values = [np.asarray(c.values, dtype=float) for c in components]
    native = all(g.shape == grids[0].shape and np.array_equal(g, grids[0]) for g in grids)
    if native and grids[0].size <= max_grid:
        grid = grids[0]
        functions = np.stack(values, axis=1)
        grid_kind = "native_common_grid"
    else:
        grid = np.linspace(min(g.min() for g in grids), max(g.max() for g in grids), max_grid)
        functions = np.stack([np.vstack([np.interp(grid, g, row) for row in v])
                              for g, v in zip(grids, values)], axis=1)
        grid_kind = "linear_interpolation_to_common_grid"
    # functions: (components R, outcomes p, grid points)
    return dict(eigenvalues=np.asarray(model.eigenvalues, dtype=float).ravel(),
                eigenfunctions_grid=functions, eigen_grid=grid,
                noise_variance=np.asarray(model._noise_variance, dtype=float).ravel()), grid_kind


CODE_REVISION = "storage_fix_20261116"
# Code/environment provenance. A difference here alone does not block reuse of a
# completed fit (re-runs go into the original batch folders); every other
# identity field (dataset_hash, method, fit_seed, ranks, method options) must match.
_PROVENANCE_KEYS = ("sources", "packages", "python", "lfm_sources", "r_environment", "code_revision")


def scientific_identity(identity):
    return {k: v for k, v in identity.items() if k not in _PROVENANCE_KEYS}


def compute_metrics(Y_full, Y_hat, observed_mask, signal=None):
    return prediction_metrics(Y_full, Y_hat, observed_mask, signal)

def _make_metric_row(method_name, metrics, seed):
    """Compact row for partial metrics CSV."""
    return dict(method=method_name,
                seed=int(seed),
                num_missing=int(metrics.get("num_missing", 0)),
                mse_missing=float(metrics.get("mse_missing", np.nan)))

def _write_metric_rows(path, rows):
    """Keep diagnostics and explicit failure status; write atomically."""
    temporary = str(path)+".tmp"
    pd.DataFrame(rows).to_csv(temporary, index=False)
    os.replace(temporary, path)

def _plot_mfpca_comparison(Y_truth, recon_cov, recon_inn, survey_times,
                           n_subjects=5, n_features=2, savepath=None, seed=None):
    """Plot truth vs. two mFPCA reconstructions for selected subjects/features."""
    if Y_truth is None or recon_cov is None or recon_inn is None:
        return
    n, J, p = Y_truth.shape
    if n == 0 or p == 0 or J == 0:
        return
    n_subjects = min(max(1, int(n_subjects)), n)
    n_features = min(max(1, int(n_features)), p)
    rng = np.random.default_rng(seed)
    subj_idx = rng.choice(n, size=n_subjects, replace=False)
    feat_idx = np.arange(n_features)

    fig, axes = plt.subplots(nrows=n_subjects, ncols=n_features,
                             figsize=(4 * n_features, 3 * n_subjects),
                             squeeze=False)
    colors_truth = "black"
    colors_cov = (0.85, 0.1, 0.1, 1.0)
    colors_inn = (0.1, 0.6, 0.8, 1.0)
    for r, i in enumerate(subj_idx):
        times_i = np.asarray(survey_times)[i] if np.asarray(survey_times).ndim == 2 else survey_times
        for c, k in enumerate(feat_idx):
            ax = axes[r, c]
            ax.plot(times_i, Y_truth[i, :, k], label="Truth", color=colors_truth, linewidth=2)
            ax.plot(times_i, recon_cov[i, :, k], label="mFPCA covariance", color=colors_cov, linestyle="--")
            ax.plot(times_i, recon_inn[i, :, k], label="mFPCA inner-product", color=colors_inn, linestyle=":")
            ax.set_title(f"Subject {i}, Feature {k}")
            ax.set_xlabel("Time")
            ax.set_ylabel("Value")
            if r == 0 and c == 0:
                ax.legend()
    plt.tight_layout()
    if savepath:
        save_dir = os.path.dirname(savepath)
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
        fig.savefig(savepath, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()

# ---------------- Main ----------------
def main(argv=None):
    ap = argparse.ArgumentParser(description="PPCA, mFPCA and optional LFM-mFACEs comparison pipeline.")
    ap.add_argument(
        "--savepath",
        type=str,
        default=os.path.join("sim_results", "sim_comparison_section_3_2"),
    )
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--J", type=int, default=5)
    ap.add_argument("--p", type=int, default=50)
    ap.add_argument("--d1", type=int, default=2)
    ap.add_argument("--d2", type=int, default=2)
    ap.add_argument("--rate", type=float, default=0.1)
    ap.add_argument("--truesigma2", type=float, default=0.25)
    ap.add_argument("--ell_true", type=float, nargs="+", default=[10.0])
    ap.add_argument("--kernel_method", type=str, default="gp_rbf_single_ell",
                    choices=["gp_rbf_single_ell","gp_rbf_multi_ell","gp_matern52_single_ell","gp_matern52_multi_ell","gp_iid"])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--survey_times", type=float, nargs="+", default=None)
    ap.add_argument("--ncomp_uni", type=int, default=None,
                    help="Number of univariate FPCA components per feature; defaults to J.")
    ap.add_argument("--mfpca_rank", type=int, help="Fixed whole-trajectory FPCA rank; defaults to d1+d2 for legacy runs.")
    ap.add_argument("--mfpca_extra_ranks", type=int, nargs="*", default=[],
                    help="Additional post-fit truncations from the same FPCA model; no refitting.")
    ap.add_argument("--mfpca_positive_rank_cap", action="store_true",
                    help="Order eigenpairs and cap UFPCA/MFPCA at numerical positive rank; new experiments only, legacy default unchanged.")
    # Storage policy: no model pickles, predictions or datasets are saved. Per fit
    # only the metric row, run JSON and small parameter estimates (_params.npz).
    ap.add_argument("--ppca_rank", type=int, help="Visit-level PPCA rank; defaults to d1+d2.")
    ap.add_argument("--plot_examples", type=int, default=0,
                    help="If >0, number of subjects to plot when comparing mFPCA reconstructions to truth.")
    ap.add_argument("--plot_features", type=int, default=2,
                    help="Number of features to include per subject in the comparison plot.")
    ap.add_argument("--plot_savepath", type=str, default=None,
                    help="Optional path for saving the mFPCA comparison plot. If omitted, defaults to savepath when plotting.")
    ap.add_argument("--plot_seed", type=int, default=42,
                    help="Random seed for selecting subjects in the comparison plot.")

    ap.add_argument("--dataset_npz", type=Path, help="Reuse a saved HPPCA *_dataset.npz or comparison dataset; metadata overrides data-generation arguments.")
    ap.add_argument("--fit_seed", type=int, default=None, help="Seed pyppca's optimizer separately from data generation.")
    ap.add_argument("--methods", nargs="+", choices=["PPCA_iid", "mFPCA_covariance", "mFPCA_inner-product", "LFM_mFACEs"],
                    default=["PPCA_iid", "mFPCA_covariance", "mFPCA_inner-product"])
    ap.add_argument("--lfm_rscript", default=os.environ.get("HPPCA_RSCRIPT", "Rscript"))
    ap.add_argument("--lfm_r_library", default=os.environ.get("HPPCA_R_LIBRARY", ""))
    lfm_rank = ap.add_mutually_exclusive_group()
    lfm_rank.add_argument("--lfm_rank", type=int, help="Fixed shared-process count L; no rank cross-validation.")
    lfm_rank.add_argument("--lfm_ranks", type=int, nargs="+",
                         help="Explicit candidate L values; opts into rank CV when more than one is supplied.")
    ap.add_argument("--lfm_cv_folds", type=int, default=5)
    ap.add_argument("--lfm_validation_fraction", type=float, default=.2)
    ap.add_argument("--lfm_basis_size", type=int, default=10,
                    help="Maximum cubic spline basis size, capped by distinct observed times per outcome.")
    ap.add_argument("--lfm_search_length", type=int, default=14, help="mFACEs smoothing-parameter search length.")
    ap.add_argument("--lfm_pve", type=float, default=.95)
    ap.add_argument("--lfm_max_iter", type=int, default=300)
    ap.add_argument("--lfm_tolerance", type=float, default=1e-6)
    ap.add_argument("--run_tag", default="")
    ap.add_argument("--overwrite", action="store_true", help="Replace requested completed methods explicitly.")
    ap.add_argument("--allow_regenerated_hash_mismatch", action="store_true",
                    help="Opt-in: keep existing metric rows computed on a regenerated dataset whose hash differs only by "
                         "cross-CPU last-bit differences; requested methods are fitted on the current data. Default off.")
    args = ap.parse_args(argv)
    if "LFM_mFACEs" in args.methods and args.lfm_rank is None and args.lfm_ranks is None:
        ap.error("LFM_mFACEs requires --lfm_rank L for a fixed factor count, or explicit "
                 "--lfm_ranks L1 L2 ... for rank CV. There is no automatic rank-selection default.")
    if any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in args.run_tag):
        ap.error("Invalid run_tag; use letters, digits, underscore and hyphen.")
    output = Path(args.savepath)
    output.mkdir(parents=True, exist_ok=True)
    generation_start = time.perf_counter()
    dataset_metadata = {}
    functional_dgm = False
    input_design = None
    signal = None
    if args.dataset_npz is not None:
        with np.load(args.dataset_npz, allow_pickle=False) as data:
            dgm_name = str(data.get("data_generating_model", ""))
            functional_dgm = dgm_name in ("lfm_eigenfunction_v1", "mfpca_eigenfunction_v1")
            required = (["n", "J", "p", "rate", "seed", "sigma2_true"] if functional_dgm else
                        ["n", "J", "p", "d1", "d2", "rate", "seed", "kernel_method", "sigma2_true"])
            absent = [name for name in required if name not in data]
            if absent:
                raise ValueError(f"Dataset lacks scenario metadata {absent}; use a newly saved dataset bundle.")
            for name in required:
                value = np.asarray(data[name]).reshape(-1)[0].item()
                setattr(args, "truesigma2" if name == "sigma2_true" else name, value)
            args.ell_true = None if functional_dgm else (data["ell_true_vec"].tolist() if data["ell_true_vec"].size else None)
            Y_full, Y_obs, observed = data["Y_full"], data["Y_obs"], data["observed_mask"]
            if functional_dgm:
                if dgm_name == "lfm_eigenfunction_v1":
                    from section_3_2_lfm_eigenfunctions import lfm_design as input_design
                else:
                    from section_3_2_mfpca_eigenfunctions import mfpca_design as input_design
                bundle = {key:data[key] for key in data.files}
                input_design.validate_dataset(bundle)
                signal = bundle["Y_signal"]
                truths = {"survey_times":bundle["survey_times"]}
                args.kernel_method = str(bundle["data_generating_model"])
                dataset_metadata.update(input_design.metadata(bundle))
            else:
                truths = {name: data[name] for name in ["W1_true", "W2_true", "Z1_true", "Z2_true", "survey_times"]}
            dataset_metadata.update({name:data[name].item() for name in
                ("time_design", "jitter_half_width", "missing_mechanism", "planned_visit_count") if name in data})
        full_npz = str(args.dataset_npz.resolve())
        generation_kind = "loaded_existing_dataset"
    else:
        if args.n < 2 or args.J < 1 or args.p <= args.d1+args.d2 or not 0 <= args.rate < 1:
            ap.error("Require n>=2, J>=1, p>d1+d2, 0<=rate<1.")
        Y_full, Y_obs, observed, truths = simulate_data(
            n=args.n, J=args.J, p=args.p, d1=args.d1, d2=args.d2,
            rate=args.rate, truesigma2=args.truesigma2, ell_true=args.ell_true,
            survey_times=np.asarray(args.survey_times) if args.survey_times is not None else None,
            seed=args.seed, kernel_method=args.kernel_method)
        full_npz = None
        generation_kind = "default_rng_original_comparison_generator"
    generation_seconds = time.perf_counter()-generation_start
    if args.ncomp_uni is None:
        args.ncomp_uni = args.J
    ppca_rank = args.d1+args.d2 if args.ppca_rank is None else args.ppca_rank
    mfpca_rank = args.d1+args.d2 if args.mfpca_rank is None else args.mfpca_rank
    if ("PPCA_iid" in args.methods and not 1 <= ppca_rank < args.p) or args.ncomp_uni < 1 or mfpca_rank < 1:
        ap.error("Invalid PPCA/FPCA rank")
    if any(r < 1 or r > mfpca_rank for r in args.mfpca_extra_ranks):
        ap.error("Extra FPCA ranks must be positive and <= primary FPCA rank")
    if signal is None:
        signal = (truths["Z1_true"]@truths["W1_true"].T)[:, None, :]+truths["Z2_true"]@truths["W2_true"].T
    tag = _make_tag(args.n, args.J, args.p, args.d1, args.d2, args.rate, args.truesigma2,
                    args.kernel_method, args.ell_true, args.seed)
    if args.run_tag:
        tag += "_"+args.run_tag
    data_hash = dataset_digest(Y_obs, truths["survey_times"])
    if full_npz is None:
        # Not saved: regenerable from the seed/settings in each metric row; the
        # dataset_hash column identifies it.
        full_npz = "not_saved_regenerate_from_seed"
    partial_path = output / f"compare_metrics_partial_{tag}.csv"
    rows = []
    if partial_path.exists():
        previous = pd.read_csv(partial_path)
        if ("dataset_hash" in previous and args.allow_regenerated_hash_mismatch
                and not (previous["dataset_hash"] == data_hash).all()):
            print(f"WARNING: existing metric rows use dataset_hash {sorted(set(previous['dataset_hash']))}, current {data_hash}; "
                  "kept via --allow_regenerated_hash_mismatch", flush=True)
        elif "dataset_hash" not in previous or not (previous["dataset_hash"] == data_hash).all():
            raise FileExistsError("Existing metrics use another dataset or the old schema; choose a new savepath/run_tag.")
        rows = previous.to_dict("records")
    fit_seed = args.seed if args.fit_seed is None else args.fit_seed
    source_paths = [Path(__file__), Path(__file__).resolve().parents[1]/"simulation_utils.py"]
    if input_design is not None:
        source_paths.append(Path(input_design.__file__))
    environment = environment_record(source_paths)
    spectrum_source = Path(__file__).with_name("fdapy_positive_spectrum.py")
    if args.mfpca_positive_rank_cap:
        environment["sources"].update(environment_record([spectrum_source])["sources"])
    failed = []
    reconstructions = {}
    for label in dict.fromkeys(args.methods):
        prefix = output / f"fit_{label}_{tag}"
        record_path = Path(str(prefix)+"_run.json")
        identity = dict(dataset_hash=data_hash, method=label, fit_seed=fit_seed,
                        ncomp_uni=args.ncomp_uni if label != "PPCA_iid" else None,
                        rank=ppca_rank if label == "PPCA_iid" else mfpca_rank, sources=environment["sources"],
                        packages=environment["packages"], python=environment["python"])
        if label.startswith("mFPCA_") and args.mfpca_extra_ranks:
            identity["extra_ranks"] = sorted(set(args.mfpca_extra_ranks))
        if label.startswith("mFPCA_") and args.mfpca_positive_rank_cap:
            identity["positive_spectrum"] = True
        lfm_dependency_error = None
        if label == "LFM_mFACEs":
            from lfm_mfaces import check_lfm_environment, fit_lfm_mfaces
            lfm_options = {name: getattr(args, "lfm_"+name) for name in
                ["rscript", "r_library", "rank", "ranks", "cv_folds", "validation_fraction",
                 "basis_size", "search_length", "pve", "max_iter", "tolerance"]}
            lfm_sources = environment_record([Path(__file__).with_name("lfm_mfaces.py"),
                                              Path(__file__).with_name("mfaces_covariance.R")])["sources"]
            try:
                lfm_versions = check_lfm_environment(args.lfm_rscript, args.lfm_r_library)
            except Exception as exc:
                lfm_dependency_error = exc
                lfm_versions = {"error": str(exc)}
            identity.update(rank=None, ncomp_uni=None, lfm_options=lfm_options,
                            lfm_sources=lfm_sources, r_environment=lfm_versions)
        old_rows = [r for r in rows if r["method"] == label]
        if old_rows and old_rows[0].get("status") == "completed" and not args.overwrite:
            previous_run = json.loads(record_path.read_text())
            if scientific_identity(previous_run["identity"]) != scientific_identity(identity):
                raise FileExistsError(f"Completed {label} has different scientific settings; use a new run_tag.")
            if previous_run["identity"] != identity:
                print(f"Completed {label} came from another code revision/environment; "
                      "scientific settings match, so it is reused.")
            # Skip decision uses RESULT files only (completed metric row above,
            # matching run JSON identity, and small result side files); it never
            # depends on datasets, predictions, pickles or R objects.
            required_artifacts = []
            if label.startswith("mFPCA_") and args.mfpca_extra_ranks:
                required_artifacts.append(Path(str(prefix)+"_rank_sensitivity.csv"))
            if label == "LFM_mFACEs":
                required_artifacts.append(Path(str(prefix)+"_lfm")/"full_covariance_diagnostics.json")
            if not all(path.exists() for path in required_artifacts):
                raise FileNotFoundError(f"Completed {label} is missing saved result files; inspect the run before refitting.")
            print(f"Reusing completed {label}; no refit.")
            if args.plot_examples:
                warnings.warn(f"Predictions are not saved; {label} is omitted from the comparison plot.")
            continue
        rows = [r for r in rows if r["method"] != label]
        row = dict(method=label, seed=args.seed, fit_seed=fit_seed, n=args.n, J=args.J, p=args.p,
                   d1=args.d1, d2=args.d2, r=args.rate, s=args.truesigma2, km=args.kernel_method,
                   ell=None if args.ell_true is None or args.kernel_method == "gp_iid" else float(np.asarray(args.ell_true).ravel()[0]),
                   ell_vector=json.dumps(args.ell_true), dataset_hash=data_hash, dataset_path=full_npz,
                   status="running", error=None, num_missing=int((~observed).sum()), mse_missing=np.nan,
                   total_time=np.nan, converged=None, iteration_num=None,
                   subject_latent_dimension=args.J*ppca_rank if label == "PPCA_iid" else mfpca_rank)
        if label == "PPCA_iid":
            row["ppca_rank"] = ppca_rank
        elif label.startswith("mFPCA_"):
            row["mfpca_rank_requested"] = mfpca_rank
            row["mfpca_univariate_rank_requested"] = args.ncomp_uni
        if label == "LFM_mFACEs":
            row["subject_latent_dimension"] = None  # computed from retained functional scores
        row.update(dataset_metadata)
        record = dict(identity=identity, code_revision=CODE_REVISION, environment=environment,
                      status="running", settings=vars(args),
                      data_generation_or_load_seconds=generation_seconds, generation_kind=generation_kind,
                      memory_scope="sampled sum of parent/worker RSS, 0.1 second interval",
                      timing_scope="observed input preparation + fitting + scoring/prediction; simulation and metric/output work excluded")
        record["dataset_metadata"] = dataset_metadata
        write_json(record_path, record)
        monitor = None
        postfit_sensitivity_seconds = 0.
        gc.collect()
        try:
            with FitMonitor() as monitor, warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                np.random.seed(fit_seed)
                if label == "PPCA_iid":
                    ppca_result = fit_baseline_ppca(Y_obs, ppca_rank, return_model=True)
                    prediction, model = ppca_result[0], ppca_result[-1]
                    # Loadings, mean and sigma2 only; per-visit scores are not saved.
                    arrays = {k: v for k, v in model.items() if k not in ("scores", "effective_rank") and v is not None}
                    row["ppca_effective_rank"] = record["ppca_effective_rank"] = int(model["effective_rank"])
                    record["convergence_reporting"] = "pyppca native stopping rule; convergence flag and iteration count not exposed"
                elif label == "LFM_mFACEs":
                    if lfm_dependency_error is not None:
                        raise lfm_dependency_error
                    res = fit_lfm_mfaces(Y_obs, truths["survey_times"], output_prefix=prefix,
                                        seed=fit_seed, options=lfm_options)
                    prediction, arrays = res["Y_hat"], res["arrays"]
                    row.update(res["metrics"])
                    record.update(res["diagnostics"], r_environment=lfm_versions)
                    record["timing_scope"] = ("observed input preparation, R startup/data exchange, all CV, "
                        "final fitting/prediction and intermediate covariance persistence; "
                        "simulation, final metric calculation and final result serialization excluded")
                else:
                    if not _HAVE_FDAPY:
                        raise ImportError("FDApy unavailable; install the pinned simulation dependencies")
                    variant = "covariance" if label == "mFPCA_covariance" else "inner-product"
                    res = fit_mfpca_fdapy(Y_obs, truths["survey_times"], args.d1, args.d2,
                                         args.ncomp_uni, methods=(variant,),
                                         ncomp_multivariate=mfpca_rank,
                                         extra_ranks=args.mfpca_extra_ranks,
                                         positive_rank_cap=args.mfpca_positive_rank_cap)[variant]
                    prediction = res["Y_hat"]
                    arrays = {}  # filled after timing stops; see mfpca_parameter_summary
                    postfit_sensitivity_seconds = res["postfit_sensitivity_seconds"]
                    record["fpca_spectrum_audit"] = res["spectrum_audit"]
                    row["fpca_positive_rank_cap"] = args.mfpca_positive_rank_cap
                    if res["spectrum_audit"]:
                        row["fpca_numerical_positive_rank"] = res["spectrum_audit"][-1]["numerical_positive_rank"]
                    row.update(res["phase_seconds"], retained_rank=res["R_final"],
                               subject_latent_dimension=res["R_final"],
                               transform_method=res["transform_method"], empty_curve_count=res["empty_curve_count"])
                    record.update(empty_curve_policy=res["empty_curve_policy"], reconstruction_policy=res["reconstruction_policy"],
                                  convergence_reporting="FDApy estimator; no common EM convergence flag",
                                  subject_specific_times=res["subject_specific_times"],
                                  observed_time_union_max=res["observed_time_union_max"])
            row.update(total_time=monitor.seconds-postfit_sensitivity_seconds,
                       fit_predict_seconds=monitor.seconds-postfit_sensitivity_seconds,
                       peak_process_tree_rss_mib_sampled=monitor.peak_rss_mib)
            record["warnings"] = list(dict.fromkeys(str(w.message) for w in caught))
            if label.startswith("mFPCA_"):
                # Outside the timed block, so runtime metrics are unchanged.
                try:
                    arrays, record["fpca_eigenfunction_grid"] = mfpca_parameter_summary(res["model"])
                except Exception as summary_exc:
                    # Parameter export must not discard a completed fit's metrics.
                    record["parameter_summary_error"] = f"{type(summary_exc).__name__}: {summary_exc}"
            row.update(compute_metrics(Y_full, prediction, observed, signal))
            if label == "LFM_mFACEs":
                # Second LFM score from the SAME fit: shared processes only (outcome-
                # specific V terms dropped). Computed after fit timing stops; reported
                # as extra columns, the primary LFM metrics are unchanged.
                try:
                    from lfm_mfaces import conditional_predict_shared_only
                    shared_start = time.perf_counter()
                    shared_prediction = conditional_predict_shared_only(**res["shared_only_inputs"])
                    row.update({f"shared_only_{k}": v for k, v in
                                compute_metrics(Y_full, shared_prediction, observed, signal).items()})
                    row.update(shared_only_prediction_seconds=time.perf_counter()-shared_start,
                               shared_only_dimension=row.get("lfm_shared_score_dimension"))
                    del shared_prediction
                except Exception as shared_exc:
                    record["shared_only_error"] = f"{type(shared_exc).__name__}: {shared_exc}"
                # Further LFM variants from the same fit (untruncated; shared top-Q),
                # reported as extra columns only; failures leave them NaN.
                try:
                    from lfm_mfaces import lfm_prediction_variants
                    variant_start = time.perf_counter()
                    variants, variant_counts = lfm_prediction_variants(**res["shared_only_inputs"])
                    for name, variant_prediction in variants.items():
                        row[f"{name}_mse_missing"] = (np.nan if variant_prediction is None else
                            compute_metrics(Y_full, variant_prediction, observed, signal)["mse_missing"])
                    row.update(variant_counts, lfm_variants_seconds=time.perf_counter()-variant_start)
                    del variants
                except Exception as variant_exc:
                    record["lfm_variants_error"] = f"{type(variant_exc).__name__}: {variant_exc}"
                res.pop("shared_only_inputs", None)
            if row["prediction_coverage"] != 1.:
                raise ValueError("Incomplete prediction coverage; do not average MSE on only successful targets")
            if label.startswith("mFPCA_") and args.mfpca_extra_ranks:
                sensitivity_rows = []
                for rank, extra_prediction in res["extra_predictions"].items():
                    sensitivity_rows.append(dict(method=label, dataset_hash=data_hash,
                        rank_requested=rank, retained_rank=min(rank, res["R_final"]),
                        primary_rank=res["R_final"], fit_reused=True,
                        incremental_prediction_seconds=res["extra_prediction_seconds"][rank],
                        **compute_metrics(Y_full, extra_prediction, observed, signal)))
                pd.DataFrame(sensitivity_rows).to_csv(str(prefix)+"_rank_sensitivity.csv", index=False)
                row["postfit_sensitivity_seconds"] = postfit_sensitivity_seconds
                record["rank_sensitivity_note"] = "Post-fit score truncations reuse the primary covariance/basis; incremental prediction cost is excluded from primary fit_predict_seconds. These are not separately refitted methods."
            # Small parameter estimates only; metrics were computed above in-task.
            np.savez_compressed(str(prefix)+"_params.npz", **arrays)
            record["full_model_pickle_saved"] = False
            record["retained_outputs"] = ["metrics", "run_metadata", "parameter_estimates(_params.npz)"]
            if label != "PPCA_iid":
                del res
            row["status"] = "completed"
            if args.plot_examples:
                reconstructions[label] = prediction
            if label == "PPCA_iid":
                del ppca_result, model
            del arrays, prediction
        except Exception as exc:
            row.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            if monitor is not None and hasattr(monitor, "seconds"):
                row.update(total_time=monitor.seconds, peak_process_tree_rss_mib_sampled=monitor.peak_rss_mib)
            record["traceback"] = traceback.format_exc()
            failed.append(label)
            warnings.warn(f"{label} failed: {exc}")
        rows.append(row)
        _write_metric_rows(partial_path, rows)
        record.update(status=row["status"], result=row)
        write_json(record_path, record)
    if args.plot_examples and all(k in reconstructions for k in ["mFPCA_covariance", "mFPCA_inner-product"]):
        _plot_mfpca_comparison(Y_full, reconstructions["mFPCA_covariance"], reconstructions["mFPCA_inner-product"],
            truths["survey_times"], args.plot_examples, args.plot_features,
            args.plot_savepath or str(output/f"mfpca_comparison_{tag}.png"), args.plot_seed)
    print(f"Dataset: {full_npz}\nMetrics: {partial_path}")
    if failed:
        raise RuntimeError(f"Failed methods retained in CSV/JSON: {', '.join(failed)}")


if __name__ == "__main__":
    main()
