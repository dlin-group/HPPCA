"""Rank-four multivariate KL data at each subject's actual visit times.

The vector eigenfunctions mix five orthonormal Fourier functions separately
in each outcome. They are orthonormal jointly over outcomes and u in [0,1].
This is an explicit KL construction, not the LFM's fixed-loading structure.
"""
import numpy as np
from scipy.linalg import cho_factor, cho_solve

from section_3_2_irregular_times.time_design import visit_windows

DGM = "mfpca_eigenfunction_v1"
R_TRUE = 4
N_FOURIER = 5
EIGENVALUE_WEIGHTS = np.array([4., 3., 2., 1.])
METADATA_KEYS = (
    "data_generating_model", "R_true", "generating_score_count",
    "basis_size_true", "basis_family", "basis_seed", "eigenvalue_profile",
    "snr", "snr_definition", "time_design", "jitter_half_width",
    "missing_mechanism", "planned_visit_count",
)


def scalar_basis(u):
    """Five orthonormal scalar functions on normalized time [0,1]."""
    u = np.asarray(u, dtype=float)
    angle = 2*np.pi*u
    return np.stack([np.ones_like(u), np.sqrt(2)*np.sin(angle),
                     np.sqrt(2)*np.cos(angle), np.sqrt(2)*np.sin(2*angle),
                     np.sqrt(2)*np.cos(2*angle)], axis=-1)


def eigenfunctions(u, coefficients):
    """Return (..., p, R) vector-valued functions, evaluated analytically."""
    return np.einsum("...b,kbr->...kr", scalar_basis(u), coefficients,
                     optimize=False)


def population_parameters(p, *, snr=5., sigma2=.25, basis_seed=20260930):
    """Fix a population across replicates and calibrate mean integrated SNR.

    Flattening the (outcome, Fourier term) indices makes QR orthogonality
    exactly the multivariate L2 orthogonality, because the scalar basis is
    orthonormal. There is no estimated-data or masked-truth tuning.
    """
    if not isinstance(p, (int, np.integer)) or p < 9:
        raise ValueError("Require integer p>=9 for the five-method L=4 comparison")
    if not np.isfinite([snr, sigma2]).all() or min(snr, sigma2) <= 0:
        raise ValueError("Require positive finite SNR and noise variance")
    if not isinstance(basis_seed, (int, np.integer)) or basis_seed < 0:
        raise ValueError("basis_seed must be a nonnegative integer")
    rng = np.random.default_rng(np.random.SeedSequence([basis_seed, p]))
    Q, upper = np.linalg.qr(rng.standard_normal((p*N_FOURIER, R_TRUE)), mode="reduced")
    Q *= np.where(np.diag(upper) < 0, -1., 1.)
    coefficients = Q.reshape(p, N_FOURIER, R_TRUE)
    values = EIGENVALUE_WEIGHTS*(p*sigma2*snr/EIGENVALUE_WEIGHTS.sum())
    outcome_variances = np.einsum("kbr,r->k", coefficients**2, values)
    # A common time-invariant four-dimensional outcome loading space would
    # require the p-by-(basis*R) coefficient matrix to have rank at most four.
    outcome_span_rank = int(np.linalg.matrix_rank(coefficients.reshape(p, -1)))
    if outcome_span_rank <= R_TRUE:
        raise ValueError("Vector functions accidentally share a fixed rank-four outcome space")
    return dict(eigenfunction_coefficients_true=coefficients,
                eigenvalues_true=values, signal_integrated_variance=outcome_variances,
                snr_by_outcome=outcome_variances/sigma2,
                outcome_span_rank_true=outcome_span_rank)


def signal_from_scores(data):
    u = (data["survey_times"]-10.)/(10.*int(data["J"])-10.)
    phi = eigenfunctions(u, data["eigenfunction_coefficients_true"])
    return np.einsum("nr,njkr->njk", data["scores_true"], phi, optimize=False)


def generate_dataset(*, n=1000, J=5, p=50, rate=.1, seed=1, R=4,
                     snr=5., sigma2=.25, jitter_half_width=4.,
                     basis_seed=20260930):
    for name, value in dict(n=n, J=J, p=p, seed=seed, R=R).items():
        if not isinstance(value, (int, np.integer)):
            raise ValueError(f"{name} must be an integer")
    if n < 2 or seed < 0 or R != R_TRUE or not np.isfinite(rate) or not 0 <= rate < 1:
        raise ValueError("Require n>=2, seed>=0, R=4 and 0<=rate<1")
    nominal, lower, upper = visit_windows(J, jitter_half_width)
    params = population_parameters(p, snr=snr, sigma2=sigma2, basis_seed=basis_seed)
    # Domain separation from the LFM/HPPCA generators. Only rates within this
    # DGM share complete trajectories, actual times, and nested missing masks.
    streams = [np.random.default_rng(s) for s in np.random.SeedSequence([seed, 7007]).spawn(4)]
    time_rng, score_rng, noise_rng, mask_rng = streams
    data = dict(**params, n=n, J=J, p=p, rate=float(rate), seed=seed,
        R_true=R_TRUE, generating_score_count=R_TRUE, basis_size_true=N_FOURIER,
        basis_family="orthonormal_fourier_1_sin2pi_cos2pi_sin4pi_cos4pi",
        basis_seed=basis_seed, eigenvalue_profile="linear_4_3_2_1",
        snr=float(snr), sigma2_true=float(sigma2),
        snr_definition="mean_outcome_integrated_signal_variance_over_common_noise_variance",
        data_generating_model=DGM, time_design="independent_visit_windows",
        jitter_half_width=float(jitter_half_width), missing_mechanism="MCAR_entries",
        planned_visit_count="fixed_J", nominal_survey_times=nominal,
        time_window_lower=lower, time_window_upper=upper,
        survey_times=lower+(upper-lower)*time_rng.random((n, J)),
        rng_scheme="SeedSequence_7007_v1_times_scores_noise_mask",
        scores_true=score_rng.standard_normal((n, R_TRUE))*np.sqrt(params["eigenvalues_true"]))
    signal = signal_from_scores(data)
    full = signal+np.sqrt(sigma2)*noise_rng.standard_normal((n, J, p))
    observed = mask_rng.random((n, J, p)) >= rate
    data.update(Y_signal=signal, Y_full=full, observed_mask=observed,
                Y_obs=np.where(observed, full, np.nan))
    validate_dataset(data)
    return data


def metadata(data):
    result = {key:np.asarray(data[key]).item() for key in METADATA_KEYS}
    result["outcome_span_rank_true"] = int(data["outcome_span_rank_true"])
    return result


def validate_dataset(data):
    if str(data["data_generating_model"]) != DGM or int(data["R_true"]) != R_TRUE:
        raise ValueError("Expected the rank-four multivariate KL design")
    if any(key in data for key in ("W1_true", "W2_true", "d1", "d2", "ell_true_vec",
                                   "L_true", "ficc", "individual_scores_true")):
        raise ValueError("mFPCA data must not carry invented HPPCA/LFM generating parameters")
    n, J, p = (int(data[key]) for key in ("n", "J", "p"))
    expected = dict(Y_full=(n,J,p), Y_obs=(n,J,p), Y_signal=(n,J,p), observed_mask=(n,J,p),
        survey_times=(n,J), scores_true=(n,R_TRUE), eigenvalues_true=(R_TRUE,),
        eigenfunction_coefficients_true=(p,N_FOURIER,R_TRUE))
    if n < 2 or not 0 <= float(data["rate"]) < 1 or int(data["seed"]) < 0:
        raise ValueError("Invalid sample size, missing rate or seed")
    for key, shape in expected.items():
        if np.asarray(data[key]).shape != shape:
            raise ValueError(f"Wrong {key} shape; expected {shape}")
        if key not in ("Y_obs", "observed_mask") and not np.isfinite(data[key]).all():
            raise ValueError(f"Nonfinite {key}")
    mask = data["observed_mask"]
    if mask.dtype != np.bool_ or not np.array_equal(mask, np.isfinite(data["Y_obs"])):
        raise ValueError("Observed mask does not match observations")
    if np.isinf(data["Y_obs"]).any() or not np.array_equal(data["Y_obs"][mask], data["Y_full"][mask]):
        raise ValueError("Observed responses differ from complete data")
    nominal, lower, upper = visit_windows(J, float(data["jitter_half_width"]))
    for key, expected_value in (("nominal_survey_times", nominal), ("time_window_lower", lower),
                                ("time_window_upper", upper)):
        if not np.array_equal(data[key], expected_value):
            raise ValueError(f"Inconsistent {key}")
    if np.any(np.diff(data["survey_times"], axis=1) <= 0) or np.any(data["survey_times"] < lower) or np.any(data["survey_times"] > upper):
        raise ValueError("Invalid subject-specific visit times")
    params = population_parameters(p, snr=float(data["snr"]), sigma2=float(data["sigma2_true"]),
                                   basis_seed=int(data["basis_seed"]))
    for key, expected_value in params.items():
        if not np.allclose(data[key], expected_value, rtol=1e-11, atol=1e-12):
            raise ValueError(f"Inconsistent population parameter {key}")
    if not np.allclose(data["Y_signal"], signal_from_scores(data), rtol=1e-11, atol=1e-12):
        raise ValueError("Signal differs from its generating scores/functions")
    for key, value in dict(generating_score_count=R_TRUE, basis_size_true=N_FOURIER,
            basis_family="orthonormal_fourier_1_sin2pi_cos2pi_sin4pi_cos4pi",
            eigenvalue_profile="linear_4_3_2_1", missing_mechanism="MCAR_entries",
            planned_visit_count="fixed_J", time_design="independent_visit_windows",
            snr_definition="mean_outcome_integrated_signal_variance_over_common_noise_variance",
            rng_scheme="SeedSequence_7007_v1_times_scores_noise_mask").items():
        if np.asarray(data[key]).item() != value:
            raise ValueError(f"Inconsistent {key}")


def load_dataset(path):
    with np.load(path, allow_pickle=False) as saved:
        data = {key:saved[key] for key in saved.files}
    validate_dataset(data)
    return data


def subject_design(data, subject):
    """Return F such that known signal covariance on this panel is F F'."""
    u = (data["survey_times"][subject]-10.)/(10.*int(data["J"])-10.)
    phi = eigenfunctions(u, data["eigenfunction_coefficients_true"])
    return (phi*np.sqrt(data["eigenvalues_true"])).reshape(-1, R_TRUE)


def oracle_predict(data):
    """Known-parameter reference; use no masked truth or realized scores.

    Variances describe a missing noisy response (and include sigma2); only
    missing positions are used in risk evaluation. This is not a fitted method.
    """
    prediction = np.empty_like(data["Y_obs"])
    variance = np.empty_like(prediction)
    sigma2 = float(data["sigma2_true"])
    for i in range(int(data["n"])):
        F = subject_design(data, i)
        y = data["Y_obs"][i].ravel()
        observed = np.isfinite(y)
        A = F[observed]
        factor = cho_factor(np.eye(R_TRUE)+A.T@A/sigma2, lower=True, check_finite=False)
        posterior = cho_solve(factor, A.T@y[observed]/sigma2, check_finite=False)
        prediction[i] = (F@posterior).reshape(prediction.shape[1:])
        variance[i] = (np.einsum("ij,ji->i", F, cho_solve(factor, F.T, check_finite=False))
                       +sigma2).reshape(prediction.shape[1:])
    return prediction, variance
