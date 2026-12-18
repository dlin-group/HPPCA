import numpy as np
import pytest

from hppca import fit_hppca
from hppca.hppca_method import observed_loglikelihood, resolve_stop_rule


def _simulate(seed=0, n=60, J=6, p=6):
    """Small HPPCA data set: one static and one RBF-GP dynamic factor, 20% missing."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 1.0, J)
    K = np.exp(-0.5 * (t[:, None] - t[None, :]) ** 2 / 0.3 ** 2) + 1e-9 * np.eye(J)
    W1 = rng.normal(size=(p, 1))
    W2 = rng.normal(size=(p, 1))
    z1 = rng.normal(size=(n, 1))
    z2 = rng.multivariate_normal(np.zeros(J), K, size=n)
    Y = z1[:, None, :] @ W1.T[None] + z2[:, :, None] * W2.T[None] + 0.5 * rng.normal(size=(n, J, p))
    Y[rng.random(Y.shape) < 0.2] = np.nan
    return Y, t


def _fit(Y, t, **kw):
    return fit_hppca(Y, d1=1, d2=1, kernel_method="gp_rbf_single_ell", survey_times=t,
                     init_method="algo2_cs", seed=1, return_latent_dataframe=False, **kw)


def test_resolve_stop_rule_defaults_and_errors():
    assert resolve_stop_rule() == ("param", 1e-4)
    assert resolve_stop_rule("loglik") == ("loglik", 1e-8)
    assert resolve_stop_rule("LOGLIK", 1e-6) == ("loglik", 1e-6)
    assert resolve_stop_rule("param", 1e-3) == ("param", 1e-3)
    with pytest.raises(ValueError):
        resolve_stop_rule("elbo")
    with pytest.raises(ValueError):
        resolve_stop_rule("param", 0.0)


def test_default_rule_unchanged():
    """tol=None with the default rule is the old default tol=1e-4: identical fits."""
    Y, t = _simulate()
    a = _fit(Y, t, max_iter=300)
    b = _fit(Y, t, max_iter=300, tol=1e-4, stop_rule="param")
    assert a[7] == b[7] and a[8] == b[8]
    for k in range(4):
        np.testing.assert_array_equal(np.asarray(a[k]), np.asarray(b[k]))


def test_loglik_rule_stops_on_relative_loglik_change():
    Y, t = _simulate()
    diag = {}
    out = _fit(Y, t, max_iter=5000, stop_rule="loglik", diagnostics=diag)
    W1, W2, s2, ell, iters, converged = out[0], out[1], out[2], out[3], out[7], out[8]
    assert converged and 1 < iters < 5000
    assert diag["stop_rule"] == "loglik" and diag["tol"] == 1e-8
    assert diag["stopping_rule"] == "observed_loglik_relative_change"
    assert diag["trace"][-1]["loglik_relative_change"] < 1e-8
    # one more EM run from the stopped fit barely moves the log-likelihood
    Y_list, visits = out[13], out[14]
    ll = observed_loglikelihood(Y_list, W1, W2, s2, ell, "gp_rbf_single_ell", t, visits)
    more = fit_hppca(Y, d1=1, d2=1, kernel_method="gp_rbf_single_ell", survey_times=t,
                     init_method="provided", W1_init=W1, W2_init=W2, sigma2_init=s2,
                     ell_param_init=ell, max_iter=200, stop_rule="loglik", tol=1e-12,
                     return_latent_dataframe=False)
    ll_more = observed_loglikelihood(Y_list, more[0], more[1], more[2], more[3],
                                     "gp_rbf_single_ell", t, visits)
    assert abs(ll_more - ll) / abs(ll) < 1e-6


def test_parallel_loglik_matches_serial():
    Y, t = _simulate(seed=3, n=50)
    out = _fit(Y, t, max_iter=20)
    args = (out[13], out[0], out[1], out[2], out[3], "gp_rbf_single_ell", t, out[14])
    serial = observed_loglikelihood(*args, n_cpus=1)
    parallel = observed_loglikelihood(*args, n_cpus=3)
    assert np.isfinite(serial)
    assert abs(serial - parallel) <= 1e-10 * abs(serial)
