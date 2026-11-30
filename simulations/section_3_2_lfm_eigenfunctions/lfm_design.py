"""Li--Xiao Appendix K, L=4 eigenfunction DGM at actual visit times.

Adaptations: arbitrary p, zero mean, homoscedastic noise, fixed *average*
integrated SNR, and exogenous irregular visits. See README.md for provenance.
No HPPCA loadings or GP length scales are invented for this DGM.
"""
import numpy as np
from scipy.linalg import cho_factor, cho_solve

from section_3_2_irregular_times.time_design import visit_windows

DGM = "lfm_eigenfunction_v1"
BASE_SHARED_EIGENVALUES = np.array([[8., 8., 8.], [6., 6., 5.],
                                   [4., 4., 4.], [3., 2., 2.]])
BASE_INDIVIDUAL_EIGENVALUES = np.array([.5, .25, .25])
METADATA_KEYS = ("data_generating_model", "L_true", "shared_components_true",
                 "individual_components_true", "generating_score_count", "ficc",
                 "snr", "snr_definition", "loading_seed", "time_design",
                 "jitter_half_width", "missing_mechanism", "planned_visit_count")


def eigenfunctions(u):
    """Return shared (...,4,3) and individual (...,3) orthonormal groups."""
    u = np.asarray(u, dtype=float)
    angle = np.pi*u
    shared = np.stack([
        np.stack([np.sin(2*angle), np.cos(4*angle), np.sin(4*angle)], axis=-1),
        np.stack([np.cos(angle), np.sin(3*angle), np.sin(5*angle)], axis=-1),
        np.stack([np.sin(angle), np.sin(2*angle), np.sin(3*angle)], axis=-1),
        np.stack([np.sin(angle), np.cos(angle), np.sin(3*angle)], axis=-1),
    ], axis=-2)*np.sqrt(2.)
    individual = np.stack([np.ones_like(u), np.sqrt(3.)*(2*u-1),
                           np.sqrt(5.)*(6*u*u-6*u+1)], axis=-1)
    return shared, individual


def population_parameters(p, *, ficc=2/3, snr=5., sigma2=.25, loading_seed=20260929):
    """Fix loadings across replicates; calibrate exact integrated variances.

    QR of a fixed Gaussian draw generalizes the author's p=20 loading design.
    After deleting each row, explicitly check two disjoint rank-4 submatrices.
    This is the row-deletion condition, not just the numerical bound p>=9.
    """
    if not isinstance(p, (int, np.integer)) or p < 9:
        raise ValueError("The L=4 design requires integer p>=9")
    if not np.isfinite([ficc, snr, sigma2]).all() or not 0 < ficc < 1 or min(snr, sigma2) <= 0:
        raise ValueError("Require 0<FICC<1 and positive finite SNR/noise")
    if not isinstance(loading_seed, (int, np.integer)) or loading_seed < 0:
        raise ValueError("loading_seed must be a nonnegative integer")
    rng = np.random.default_rng(np.random.SeedSequence([loading_seed, p]))
    beta, r = np.linalg.qr(rng.standard_normal((p, 4)), mode="reduced")
    beta *= np.where(np.diag(r) < 0, -1., 1.)
    for k in range(p):
        remaining = np.delete(beta, k, axis=0)
        if min(np.linalg.svd(remaining[:4], compute_uv=False)[-1],
               np.linalg.svd(remaining[4:8], compute_uv=False)[-1]) < 1e-8:
            raise ValueError("Loading design fails the row-deletion rank check")
    scale = p*sigma2*snr*ficc/BASE_SHARED_EIGENVALUES.sum()
    shared = BASE_SHARED_EIGENVALUES*scale
    shared_variance = np.einsum("kl,l->k", beta**2, shared.sum(axis=1))
    individual = (shared_variance*(1-ficc)/ficc)[:, None]*BASE_INDIVIDUAL_EIGENVALUES
    return dict(beta_true=beta, shared_eigenvalues_true=shared,
                individual_eigenvalues_true=individual,
                shared_integrated_variance=shared_variance,
                individual_integrated_variance=individual.sum(axis=1),
                snr_by_outcome=(shared_variance+individual.sum(axis=1))/sigma2)


def signal_from_scores(data):
    u = (data["survey_times"]-10.)/(10.*int(data["J"])-10.)
    phi, psi = eigenfunctions(u)
    shared_curves = np.einsum("nlr,njlr->njl", data["shared_scores_true"], phi,
                              optimize=False)
    shared_signal = np.einsum("njl,kl->njk", shared_curves, data["beta_true"], optimize=False)
    individual_signal = np.einsum("nkq,njq->njk", data["individual_scores_true"], psi,
                                  optimize=False)
    return shared_signal+individual_signal


def generate_dataset(*, n=1000, J=5, p=50, rate=.1, seed=1, L=4,
                     ficc=2/3, snr=5., sigma2=.25, jitter_half_width=4.,
                     loading_seed=20260929):
    for name, value in dict(n=n, J=J, p=p, seed=seed, L=L).items():
        if not isinstance(value, (int, np.integer)):
            raise ValueError(f"{name} must be an integer")
    if n < 2 or seed < 0 or L != 4 or not np.isfinite(rate) or not 0 <= rate < 1:
        raise ValueError("Require n>=2, seed>=0, L=4, and 0<=rate<1")
    nominal, lower, upper = visit_windows(J, jitter_half_width)
    params = population_parameters(p, ficc=ficc, snr=snr, sigma2=sigma2,
                                   loading_seed=loading_seed)
    streams = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(5)]
    time_rng, shared_rng, individual_rng, noise_rng, mask_rng = streams
    data = dict(**params, n=n, J=J, p=p, rate=float(rate), seed=seed,
        L_true=4, shared_components_true=3, individual_components_true=3,
        generating_score_count=12+3*p, ficc=float(ficc), snr=float(snr),
        snr_definition="mean_outcome_integrated_signal_variance_over_common_noise_variance",
        sigma2_true=float(sigma2), loading_seed=loading_seed,
        data_generating_model=DGM, time_design="independent_visit_windows",
        jitter_half_width=float(jitter_half_width), missing_mechanism="MCAR_entries",
        planned_visit_count="fixed_J", nominal_survey_times=nominal,
        time_window_lower=lower, time_window_upper=upper,
        survey_times=lower+(upper-lower)*time_rng.random((n, J)),
        rng_scheme="SeedSequence_v1_times_shared_individual_noise_mask",
        shared_scores_true=shared_rng.standard_normal((n, 4, 3))*np.sqrt(params["shared_eigenvalues_true"]),
        individual_scores_true=individual_rng.standard_normal((n, p, 3))*np.sqrt(params["individual_eigenvalues_true"]))
    signal = signal_from_scores(data)
    full = signal+np.sqrt(sigma2)*noise_rng.standard_normal((n, J, p))
    mask = mask_rng.random((n, J, p)) >= rate
    data.update(Y_signal=signal, Y_full=full, observed_mask=mask,
                Y_obs=np.where(mask, full, np.nan))
    validate_dataset(data)
    return data


def metadata(data):
    return {key:np.asarray(data[key]).item() for key in METADATA_KEYS}


def validate_dataset(data):
    if str(data["data_generating_model"]) != DGM or int(data["L_true"]) != 4:
        raise ValueError("Expected the L=4 LFM eigenfunction design")
    if any(key in data for key in ("W1_true", "W2_true", "d1", "d2", "ell_true_vec")):
        raise ValueError("LFM data must not carry invented HPPCA generating parameters")
    n, J, p = (int(data[key]) for key in ("n", "J", "p"))
    expected = dict(Y_full=(n,J,p), Y_obs=(n,J,p), Y_signal=(n,J,p), observed_mask=(n,J,p),
        survey_times=(n,J), beta_true=(p,4), shared_scores_true=(n,4,3),
        individual_scores_true=(n,p,3), shared_eigenvalues_true=(4,3),
        individual_eigenvalues_true=(p,3))
    if n < 2 or not 0 <= float(data["rate"]) < 1:
        raise ValueError("Invalid sample size or missing rate")
    for key, shape in expected.items():
        if np.asarray(data[key]).shape != shape:
            raise ValueError(f"Wrong {key} shape; expected {shape}")
        if key not in ("Y_obs", "observed_mask") and not np.isfinite(data[key]).all():
            raise ValueError(f"Nonfinite {key}")
    mask = data["observed_mask"]
    if mask.dtype != np.bool_ or not np.array_equal(mask, np.isfinite(data["Y_obs"])):
        raise ValueError("Observed mask does not match observations")
    if np.isinf(data["Y_obs"]).any() or not np.array_equal(data["Y_obs"][mask], data["Y_full"][mask]):
        raise ValueError("Observed responses do not match complete data")
    nominal, lower, upper = visit_windows(J, float(data["jitter_half_width"]))
    for key, expected_value in (("nominal_survey_times", nominal), ("time_window_lower", lower),
                                ("time_window_upper", upper)):
        if not np.array_equal(data[key], expected_value):
            raise ValueError(f"Inconsistent {key}")
    if np.any(np.diff(data["survey_times"], axis=1) <= 0) or np.any(data["survey_times"] < lower) or np.any(data["survey_times"] > upper):
        raise ValueError("Invalid subject-specific visit times")
    params = population_parameters(p, ficc=float(data["ficc"]), snr=float(data["snr"]),
                                   sigma2=float(data["sigma2_true"]), loading_seed=int(data["loading_seed"]))
    for key, expected_value in params.items():
        if not np.allclose(data[key], expected_value, rtol=1e-11, atol=1e-12):
            raise ValueError(f"Inconsistent population parameter {key}")
    if not np.allclose(data["Y_signal"], signal_from_scores(data), rtol=1e-11, atol=1e-12):
        raise ValueError("Signal differs from its generating scores/functions")
    for key, value in dict(shared_components_true=3, individual_components_true=3,
                           generating_score_count=12+3*p, missing_mechanism="MCAR_entries",
                           planned_visit_count="fixed_J", time_design="independent_visit_windows").items():
        if np.asarray(data[key]).item() != value:
            raise ValueError(f"Inconsistent {key}")


def load_dataset(path):
    with np.load(path, allow_pickle=False) as saved:
        data = {key:saved[key] for key in saved.files}
    validate_dataset(data)
    return data


def subject_design(data, subject):
    """Known signal factor F: Cov(signal on planned times)=F F', visit-major."""
    J, p = int(data["J"]), int(data["p"])
    u = (data["survey_times"][subject]-10.)/(10.*J-10.)
    phi, psi = eigenfunctions(u)
    shared = np.einsum("jlr,kl,lr->jklr", phi, data["beta_true"],
                       np.sqrt(data["shared_eigenvalues_true"])).reshape(J*p, 12)
    specific = np.zeros((J, p, p, 3))
    for k in range(p):
        specific[:, k, k] = psi*np.sqrt(data["individual_eigenvalues_true"][k])
    return np.concatenate([shared, specific.reshape(J*p, p*3)], axis=1)


def oracle_predict(data):
    """Evaluation-only conditional mean and conditional missing-response risk.

    Receives generating parameters and observed responses, never masked truth
    or realized latent scores. This is not a fitted comparison method.
    """
    prediction = np.empty_like(data["Y_obs"])
    variance = np.empty_like(prediction)
    sigma2 = float(data["sigma2_true"])
    for i in range(int(data["n"])):
        F = subject_design(data, i)
        y = data["Y_obs"][i].ravel()
        observed = np.isfinite(y)
        A = F[observed]
        precision = np.eye(F.shape[1])+A.T@A/sigma2
        factor = cho_factor(precision, lower=True, check_finite=False)
        posterior = cho_solve(factor, A.T@y[observed]/sigma2, check_finite=False)
        prediction[i] = (F@posterior).reshape(prediction.shape[1:])
        variance[i] = (np.einsum("ij,ji->i", F, cho_solve(factor, F.T, check_finite=False))
                       +sigma2).reshape(prediction.shape[1:])
    return prediction, variance
