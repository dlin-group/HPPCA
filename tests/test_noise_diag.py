"""Tests for the feature-specific residual variance option (noise="diag").

Run directly (python tests/test_noise_diag.py [--ref-src PATH]) for the full
report, or with pytest for the assertions. Test 1 needs the unmodified v1.1.0
source; pass it with --ref-src or the HPPCA_REF_SRC environment variable.
"""
import json, os, subprocess, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), "src")


def simulate(n=120, J=6, p=20, d1=2, d2=2, ell=1.5, psi=None, miss=0.2,
             drop_visits=0.0, seed=1):
    rng = np.random.default_rng(seed)
    t = np.arange(J, dtype=float)
    W1 = rng.normal(size=(p, d1)); W2 = rng.normal(size=(p, d2)) * 0.8
    K = np.exp(-0.5 * (t[:, None] - t[None, :]) ** 2 / ell ** 2) + 1e-9 * np.eye(J)
    L = np.linalg.cholesky(K)
    psi = np.full(p, 0.25) if psi is None else np.asarray(psi, float)
    Y = np.empty((n, J, p))
    for i in range(n):
        z1 = rng.normal(size=d1)
        z2 = L @ rng.normal(size=(J, d2))            # (J, d2)
        Y[i] = (W1 @ z1)[None, :] + z2 @ W2.T + rng.normal(size=(J, p)) * np.sqrt(psi)
    Yfull = Y.copy()
    Y[rng.random(Y.shape) < miss] = np.nan
    if drop_visits > 0:                              # subject-specific visit sets
        drop = rng.random((n, J)) < drop_visits
        drop[:, 0] = False
        Y[drop] = np.nan
    return Y, Yfull, t, W1, W2, psi


def fit(Y, t, noise="iso", kernel="gp_rbf_single_ell", max_iter=2000, tol=1e-4):
    from hppca import fit_hppca
    kw = {} if noise == "iso" else {"noise": noise}
    out = fit_hppca(Y, 2, 2, kernel_method=kernel, survey_times=t, max_iter=max_iter,
                    tol=tol, seed=0, return_filled_dataframe=False,
                    return_latent_dataframe=False, **kw)
    return out


def angles(A, B):
    qa, _ = np.linalg.qr(A); qb, _ = np.linalg.qr(B)
    s = np.clip(np.linalg.svd(qa.T @ qb, compute_uv=False), -1, 1)
    return float(np.degrees(np.arccos(s)).max())


def miss_mse(Y, Yfull, Yhat):
    m = np.isnan(Y)
    return float(np.mean((Yhat[m] - Yfull[m]) ** 2))


def _quiet(f, *a, **k):
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        return f(*a, **k)


def run_iso_dump(path):
    """Used in a subprocess: fit the iso model and save the results."""
    Y, Yfull, t, *_ = simulate()
    o = _quiet(fit, Y, t)
    np.savez(path, W1=o[0], W2=o[1], s2=o[2], ell=o[3], Yhat=o[6], it=o[7])


def compare_with_reference(ref_src, tmp):
    res = {}
    for tag, src in (("new", SRC), ("ref", ref_src)):
        env = dict(os.environ, PYTHONPATH=src)
        f = os.path.join(tmp, f"iso_{tag}.npz")
        subprocess.run([sys.executable, os.path.abspath(__file__), "--dump-iso", f],
                       env=env, check=True)
        res[tag] = np.load(f)
    a, b = res["new"], res["ref"]
    return {k: float(np.max(np.abs(a[k] - b[k]))) for k in ("W1", "W2", "s2", "ell", "Yhat", "it")}


# ----------------------------- pytest tests -----------------------------
if "--dump-iso" not in sys.argv:
    sys.path.insert(0, SRC)


def test_iso_matches_reference(tmp_path):
    ref = os.environ.get("HPPCA_REF_SRC")
    if not ref:
        import pytest; pytest.skip("set HPPCA_REF_SRC to the unmodified v1.1.0 src")
    d = compare_with_reference(ref, str(tmp_path))
    assert max(d.values()) < 1e-10, d


def test_diag_homoscedastic():
    Y, Yfull, t, W1, W2, psi = simulate()
    a = _quiet(fit, Y, t); b = _quiet(fit, Y, t, noise="diag")
    assert b[2].shape == (Y.shape[2],)
    assert np.max(np.abs(b[2] / a[2] - 1)) < 0.3
    assert angles(a[0], b[0]) < 2 and angles(a[1], b[1]) < 2
    assert abs(miss_mse(Y, Yfull, b[6]) / miss_mse(Y, Yfull, a[6]) - 1) < 0.02


def test_diag_heteroscedastic():
    p = 20
    Y, Yfull, t, W1, W2, psi = simulate(psi=np.linspace(0.05, 0.45, p))
    b = _quiet(fit, Y, t, noise="diag")
    assert np.corrcoef(b[2], psi)[0, 1] > 0.9


def test_irregular_multi_ell():
    # Both true length-scales are equal here, so the two ell_r are nearly unidentifiable and EM
    # (iso as well as diag) may still be moving slowly after 2000 iterations; convergence is not
    # asserted, only that the diag path runs on subject-specific visit sets and gives sensible psi_k.
    psi = np.linspace(0.05, 0.45, 20)
    Y, Yfull, t, *_ = simulate(drop_visits=0.3, psi=psi)
    b = _quiet(fit, Y, t, noise="diag", kernel="gp_rbf_multi_ell")
    assert np.all(np.isfinite(b[2])) and np.all(b[2] > 0)
    assert np.corrcoef(b[2], psi)[0, 1] > 0.9


def test_provided_vector_init():
    Y, Yfull, t, W1, W2, psi = simulate(n=60)
    from hppca import fit_hppca
    o = _quiet(fit_hppca, Y, 2, 2, survey_times=t, init_method="provided",
               W1_init=W1, W2_init=W2, sigma2_init=psi, ell_param_init=1.0,
               noise="diag", max_iter=200, return_filled_dataframe=False,
               return_latent_dataframe=False)
    assert o[2].shape == (20,)


# ----------------------------- report mode -----------------------------
def report(ref_src):
    import tempfile
    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        t0 = time.time()
        out["1_iso_vs_v110_maxabsdiff"] = compare_with_reference(ref_src, tmp) if ref_src else "skipped"
        out["1_seconds"] = round(time.time() - t0, 1)
    print(json.dumps(out), flush=True)
    for name, kw in (("2_homoscedastic", {}), ("3_heteroscedastic", {"psi": np.linspace(0.05, 0.45, 20)})):
        Y, Yfull, t, W1, W2, psi = simulate(**kw)
        t0 = time.time(); a = _quiet(fit, Y, t); ta = time.time() - t0
        t0 = time.time(); b = _quiet(fit, Y, t, noise="diag"); tb = time.time() - t0
        out[name] = dict(
            iso_sigma2=round(float(a[2]), 4), psi_range=[round(float(b[2].min()), 4), round(float(b[2].max()), 4)],
            psi_mean=round(float(b[2].mean()), 4), corr_psi_truth=round(float(np.corrcoef(b[2], psi)[0, 1]), 3) if np.ptp(psi) > 0 else None,
            max_relerr_psi=round(float(np.max(np.abs(b[2] / psi - 1))), 3),
            angle_W1_iso_diag=round(angles(a[0], b[0]), 3), angle_W2_iso_diag=round(angles(a[1], b[1]), 3),
            angle_W1_truth=[round(angles(W1, a[0]), 3), round(angles(W1, b[0]), 3)],
            angle_W2_truth=[round(angles(W2, a[1]), 3), round(angles(W2, b[1]), 3)],
            ell=[round(float(a[3]), 4), round(float(b[3]), 4)],
            miss_mse=[round(miss_mse(Y, Yfull, a[6]), 5), round(miss_mse(Y, Yfull, b[6]), 5)],
            iters=[int(a[7]), int(b[7])], converged=[bool(a[8]), bool(b[8])], seconds=[round(ta, 1), round(tb, 1)])
        print(json.dumps({name: out[name]}), flush=True)
    Y, Yfull, t, *_ = simulate(drop_visits=0.3, psi=np.linspace(0.05, 0.45, 20))
    t0 = time.time(); b = _quiet(fit, Y, t, noise="diag", kernel="gp_rbf_multi_ell")
    out["4_irregular_multi_ell"] = dict(converged=bool(b[8]), iters=int(b[7]), ell=np.round(b[3], 3).tolist(),
        psi_range=[round(float(b[2].min()), 4), round(float(b[2].max()), 4)], seconds=round(time.time() - t0, 1),
        miss_mse=round(miss_mse(Y, Yfull, b[6]), 5))
    t0 = time.time(); b = _quiet(fit, Y, t, noise="diag", kernel="gp_matern52_single_ell")
    out["4b_irregular_matern_single"] = dict(converged=bool(b[8]), iters=int(b[7]), seconds=round(time.time() - t0, 1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    if "--dump-iso" in sys.argv:
        run_iso_dump(sys.argv[sys.argv.index("--dump-iso") + 1])
    else:
        ref = sys.argv[sys.argv.index("--ref-src") + 1] if "--ref-src" in sys.argv else os.environ.get("HPPCA_REF_SRC")
        report(ref)
