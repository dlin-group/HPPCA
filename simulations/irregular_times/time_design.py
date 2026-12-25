"""Exogenous visit-window sampling and an HPPCA/RBF data-generating process.

Each subject has J planned visits. Actual times vary independently inside the
visit windows. Missing *entries* are generated separately by MCAR masking;
this module does not simulate random visit counts or informative dropout.
"""
from pathlib import Path
import hashlib

import numpy as np


def visit_windows(J, half_width=4.0):
    """Use nominal times 10,20,...,10J and clip windows to [10,10J]."""
    if not isinstance(J, (int, np.integer)) or J < 2:
        raise ValueError("Require an integer J>=2")
    if not np.isfinite(half_width) or not 0 <= half_width < 5:
        raise ValueError("Require 0<=jitter_half_width<5; windows must not overlap")
    nominal = 10.0*np.arange(1, J+1)
    lower = np.maximum(nominal-half_width, nominal[0])
    upper = np.minimum(nominal+half_width, nominal[-1])
    return nominal, lower, upper


def generate_dataset(*, n=1000, J=5, p=50, d1=2, d2=2, rate=.1,
                     sigma2=.25, ell=10., seed=1, jitter_half_width=4.):
    """Generate once at the actual subject-specific times, before masking.

Separate RNG streams keep loading/noise/mask draws unchanged when the time
window changes. Changing only rate uses the same complete data and nested
MCAR masks. These are new RNG streams, not the submitted 0_3 generator.
"""
    for name, value in dict(n=n, J=J, p=p, d1=d1, d2=d2, seed=seed).items():
        if not isinstance(value, (int, np.integer)):
            raise ValueError(f"{name} must be an integer")
    if n < 2 or p < 1 or d1 < 0 or d2 < 1 or max(d1, d2) > p or seed < 0:
        raise ValueError("Require n>=2, p>=1, d1>=0, 1<=d2<=p, d1<=p and seed>=0")
    if not np.isfinite([rate, sigma2, ell]).all() or not 0 <= rate < 1 or min(sigma2, ell) <= 0:
        raise ValueError("Require 0<=rate<1 and finite positive sigma2 and ell")
    nominal, lower, upper = visit_windows(J, jitter_half_width)
    streams = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(6)]
    time_rng, loading_rng, static_rng, gp_rng, noise_rng, mask_rng = streams
    times = lower+(upper-lower)*time_rng.random((n, J))
    W1 = loading_rng.standard_normal((p, d1))
    W2 = loading_rng.standard_normal((p, d2))
    Z1 = static_rng.standard_normal((n, d1))
    # The covariance depends on this subject's ACTUAL times, not visit indices.
    delta = times[:, :, None]-times[:, None, :]
    kernels = np.exp(-.5*(delta/ell)**2)
    factors = np.linalg.cholesky(kernels)
    Z2 = factors @ gp_rng.standard_normal((n, J, d2))
    signal = (Z1@W1.T)[:, None, :]+Z2@W2.T
    full = signal+np.sqrt(sigma2)*noise_rng.standard_normal((n, J, p))
    observed = mask_rng.random((n, J, p)) >= rate
    obs = np.where(observed, full, np.nan)
    bundle = dict(Y_full=full, Y_obs=obs, observed_mask=observed, Y_signal=signal,
        W1_true=W1, W2_true=W2, Z1_true=Z1, Z2_true=Z2, survey_times=times,
        nominal_survey_times=nominal, time_window_lower=lower, time_window_upper=upper,
        ell_true_vec=np.full(d2, ell), sigma2_true=float(sigma2),
        n=n, J=J, p=p, d1=d1, d2=d2, rate=float(rate), seed=seed,
        kernel_method="gp_rbf_single_ell", time_design="independent_visit_windows",
        jitter_half_width=float(jitter_half_width), missing_mechanism="MCAR_entries",
        planned_visit_count="fixed_J", rng_scheme="SeedSequence_v1_times_loadings_Z1_Z2_noise_mask")
    validate_dataset(bundle)
    return bundle


def validate_dataset(data):
    """Reject misaligned truth, masks or times before any expensive fit."""
    n, J, p, d1, d2 = (int(data[k]) for k in ("n", "J", "p", "d1", "d2"))
    expected = dict(Y_full=(n,J,p), Y_obs=(n,J,p), observed_mask=(n,J,p),
                    Y_signal=(n,J,p), survey_times=(n,J), W1_true=(p,d1),
                    W2_true=(p,d2), Z1_true=(n,d1), Z2_true=(n,J,d2))
    for key, shape in expected.items():
        if np.asarray(data[key]).shape != shape:
            raise ValueError(f"Incorrect {key} shape; expected {shape}")
        if key not in ("Y_obs", "observed_mask") and not np.isfinite(data[key]).all():
            raise ValueError(f"Nonfinite {key}")
    mask = np.asarray(data["observed_mask"])
    if mask.dtype != np.bool_ or not np.array_equal(mask, np.isfinite(data["Y_obs"])):
        raise ValueError("Observed mask must match finite entries of Y_obs")
    if np.isinf(data["Y_obs"]).any() or not np.array_equal(data["Y_obs"][mask], data["Y_full"][mask]):
        raise ValueError("Observed responses differ from complete data")
    if np.any(np.diff(data["survey_times"], axis=1) <= 0):
        raise ValueError("Times must be strictly increasing within each subject")
    nominal, lower, upper = visit_windows(J, float(data["jitter_half_width"]))
    for key, value in (("nominal_survey_times",nominal), ("time_window_lower",lower), ("time_window_upper",upper)):
        if not np.array_equal(data[key], value):
            raise ValueError(f"Inconsistent {key}")
    if np.any(data["survey_times"] < lower) or np.any(data["survey_times"] > upper):
        raise ValueError("Times fall outside their planned visit windows")
    if str(data["time_design"]) != "independent_visit_windows" or str(data["kernel_method"]) != "gp_rbf_single_ell":
        raise ValueError("This driver requires visit-window sampling and the RBF DGM")
    if str(data["missing_mechanism"]) != "MCAR_entries" or str(data["planned_visit_count"]) != "fixed_J":
        raise ValueError("This experiment uses fixed planned visit counts and entry-wise MCAR")
    signal = (data["Z1_true"]@data["W1_true"].T)[:, None, :]+data["Z2_true"]@data["W2_true"].T
    if not np.allclose(signal, data["Y_signal"], rtol=1e-12, atol=1e-12):
        raise ValueError("Signal does not match the saved generating parameters")


def load_dataset(path):
    with np.load(path, allow_pickle=False) as saved:
        data = {key:saved[key] for key in saved.files}
    validate_dataset(data)
    return data


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda:stream.read(1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def predict_hppca_subject_times(y_obs, times, W1, W2, z1, z2, visit_indices,
                                subject_indices, kernel_method, ell):
    """Reuse HPPCA's existing imputation rule, on each subject's own timeline.

The posterior means are those returned by the unchanged EM implementation.
This includes its preceding-E-step convention. Only missing cells are filled.
"""
    from hppca.hppca_method import impute_full_Y_after_em
    if np.asarray(times).shape != np.asarray(y_obs).shape[:2]:
        raise ValueError("Expected one time vector per subject")
    if len(set(subject_indices)) != len(subject_indices):
        raise ValueError("Duplicate subject mapping")
    if not (len(z1) == len(z2) == len(visit_indices) == len(subject_indices)):
        raise ValueError("Inconsistent posterior/subject mapping")
    mapping = {int(subject):idx for idx,subject in enumerate(subject_indices)}
    output = np.empty_like(y_obs)
    for subject in range(len(y_obs)):
        local = mapping.get(subject)
        if local is None:
            if np.isfinite(y_obs[subject]).any():
                raise ValueError("An observed subject is missing from the fitted posterior")
            indices, z1_i, z2_i, original = [], [], [], []
        else:
            indices, z1_i, z2_i, original = [visit_indices[local]], [z1[local]], [z2[local]], [0]
        output[subject] = impute_full_Y_after_em(y_obs[subject:subject+1], W1, W2,
            z1_i, z2_i, times[subject], indices, original, kernel_method, ell)[0]
    return output
