"""Web Appendix E.12 (conditioning of the observed information), seeds 1-5: observed information at the
archived Section 3.1 estimates (HPPCA_REFERENCE_DIR/metrics_20260928_full_grid/hppca).

S4 Part C: observed information at the saved 0_3 estimates (offline; no refit, no package change).

For 0_3 regular RBF, J=5 (d1=d2=2), missing .3, seed S: regenerate the dataset with the unchanged legacy
generator (node-local temp), load 0_3's final estimates (W1, W2, sigma2, ell) and compute
  * the observed-data log-likelihood and its analytic gradient in theta = (vec W1, vec W2, log sigma2, log ell)
    (Gaussian marginal: d l_i = 1/2 tr[(S^-1 y y' S^-1 - S^-1) dS] over observed entries; this equals the
    Fisher-identity gradient E[d log p(y, z) | y])
  * the Hessian by central finite differences of the analytic gradient (step h_k = eps*max(1,|theta_k|)), symmetrized
  * the rotation null space {W1 O1, W2 O2 : O skew-symmetric} (d1(d1-1)/2 + d2(d2-1)/2 directions), projected out
  * eigenvalues of the observed information I = -H on the complement: condition number, smallest eigenvalue;
    the curvature along the rotation directions (should be ~0); condition numbers of K(ell) and of a typical
    subject covariance S_i
  * check: v'Hv for random unit directions v against a direct second difference of the log-likelihood
usage: python s4_information_matrix.py --seed S --out OUTDIR [--ncheck 10]
"""
import sys as _sys; from pathlib import Path as _P; _sys.path.insert(0, str(_P(__file__).resolve().parents[1]))   # simulations/ (_paths.py)
import _paths
from _paths import DRIVER, ITER, reference_dir, add_src_to_pythonpath
import argparse, glob, json, os, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np
from scipy.linalg import cho_factor, cho_solve

REF = reference_dir("metrics_20260928_full_grid/hppca")   # archived Section 3.1 fits (required)
if REF is None:
    sys.exit("set HPPCA_REFERENCE_DIR to the results root that contains metrics_20260928_full_grid/hppca")
ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--ncheck", type=int, default=10)
ap.add_argument("--eps", type=float, default=1e-5)
a = ap.parse_args()
a.out.mkdir(parents=True, exist_ok=True)
J, d1, d2, P = 5, 2, 2, 50
t0 = time.perf_counter()
with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
    add_src_to_pythonpath(); env = dict(os.environ)
    subprocess.run([sys.executable, str(DRIVER), "--n", "1000", "--J", "5", "--p", "50", "--d1", "2", "--d2", "2", "--rate", "0.3",
                    "--truesigma2", "0.25", "--kernel_method", "gp_rbf_single_ell", "--seed", str(a.seed), "--ell_true", "10",
                    "--savepath", tmp+"/u", "--write_dataset_only", tmp+"/d.npz"], check=True, capture_output=True, env=env)
    with np.load(tmp+"/d.npz") as z:
        Yobs, mask, tt = z["Y_obs"], z["observed_mask"].astype(bool), z["survey_times"].astype(float)
fit = glob.glob(str(REF/f"gp_rbf_single_ell_J5_d2_r0.3_sd{a.seed}/*_fit.npz"))[0]
z = np.load(fit, allow_pickle=True)
W1, W2, s2, ell = z["W1"], z["W2"], float(z["sigma2"]), float(np.ravel(z["ell"])[0])
n = Yobs.shape[0]
obs = [mask[i].ravel() for i in range(n)]
ys = [np.nan_to_num(Yobs[i].ravel())[obs[i]] for i in range(n)]
D2 = (tt[:, None]-tt[None, :])**2


def unpack(th):
    w1 = th[:P*d1].reshape(P, d1); w2 = th[P*d1:P*(d1+d2)].reshape(P, d2)
    return w1, w2, np.exp(th[-2]), np.exp(th[-1])


def pack(w1, w2, s, l):
    return np.r_[w1.ravel(), w2.ravel(), np.log(s), np.log(l)]


def loglik_grad(th, grad=True):
    w1, w2, s, l = unpack(th)
    K = np.exp(-D2/(2*l**2)); dK = K*D2/l**3
    A, B = w1@w1.T, w2@w2.T
    Sig = np.kron(np.ones((J, J)), A)+np.kron(K, B)+s*np.eye(J*P)
    ll = 0.; SA = np.zeros((P, P)); SB = np.zeros((P, P)); trG = 0.; dl = 0.
    for o, y in zip(obs, ys):
        S = Sig[np.ix_(o, o)]
        c = cho_factor(S)
        a_ = cho_solve(c, y)
        ll += -.5*(2*np.log(np.diag(c[0])).sum()+y@a_+len(y)*np.log(2*np.pi))
        if grad:
            Gs = np.outer(a_, a_)-cho_solve(c, np.eye(len(y)))
            G = np.zeros((J*P, J*P)); G[np.ix_(o, o)] = Gs
            Gb = G.reshape(J, P, J, P)
            SA += Gb.sum(axis=(0, 2))
            SB += np.einsum("jk,jakb->ab", K, Gb)
            trG += np.trace(Gs)
            dl += .5*np.einsum("jk,jakb,ab->", dK, Gb, B)
    if not grad:
        return ll, None
    g = np.r_[(SA@w1).ravel(), (SB@w2).ravel(), .5*trG*s, dl*l]
    return ll, g


th0 = pack(W1, W2, s2, ell)
tl = time.perf_counter(); ll0, g0 = loglik_grad(th0); t_grad = time.perf_counter()-tl
# gradient check against loglik differences on 5 coordinates
rng = np.random.default_rng(a.seed)
gchk = []
for k in rng.choice(len(th0), 5, replace=False):
    h = 1e-5*max(1, abs(th0[k])); e = np.zeros_like(th0); e[k] = h
    num = (loglik_grad(th0+e, False)[0]-loglik_grad(th0-e, False)[0])/(2*h)
    gchk.append(dict(k=int(k), analytic=float(g0[k]), numeric=float(num)))
# Hessian by central differences of the analytic gradient
m = len(th0); H = np.zeros((m, m))
for k in range(m):
    h = a.eps*max(1, abs(th0[k])); e = np.zeros(m); e[k] = h
    H[:, k] = (loglik_grad(th0+e)[1]-loglik_grad(th0-e)[1])/(2*h)
H = .5*(H+H.T)
# rotation null space
R = []
for w, off, dd in ((W1, 0, d1), (W2, P*d1, d2)):
    for i in range(dd):
        for j in range(i+1, dd):
            O = np.zeros((dd, dd)); O[i, j], O[j, i] = 1, -1
            v = np.zeros(m); v[off:off+P*dd] = (w@O).ravel(); R.append(v)
R = np.array(R).T
Qr, _ = np.linalg.qr(R)
full = np.linalg.qr(np.c_[Qr, np.eye(m)])[0]
Qc = full[:, Qr.shape[1]:]
I_c = -(Qc.T@H@Qc)
ev = np.linalg.eigvalsh(I_c)
rot_curv = np.diag(-(Qr.T@H@Qr))
# direct second-difference check
chk = []
for _ in range(a.ncheck):
    v = Qc@rng.standard_normal(Qc.shape[1]); v /= np.linalg.norm(v); h = 1e-3
    d2l = (loglik_grad(th0+h*v, False)[0]-2*ll0+loglik_grad(th0-h*v, False)[0])/h**2
    chk.append(dict(vHv=float(v@H@v), second_diff=float(d2l)))
K = np.exp(-D2/(2*ell**2))
Sig = np.kron(np.ones((J, J)), W1@W1.T)+np.kron(K, W2@W2.T)+s2*np.eye(J*P)
res = dict(seed=a.seed, n_params=m, rotation_dims=int(R.shape[1]), loglik=float(ll0), grad_norm=float(np.linalg.norm(g0)),
           grad_norm_projected=float(np.linalg.norm(Qc.T@g0)), seconds_per_gradient=t_grad,
           info_eig_min=float(ev.min()), info_eig_max=float(ev.max()), info_condition=float(ev.max()/ev.min()),
           info_n_nonpositive=int((ev <= 0).sum()), rotation_curvature=[float(x) for x in rot_curv],
           cond_K_ell=float(np.linalg.cond(K)), cond_Sigma_full_visit=float(np.linalg.cond(Sig)),
           cond_A_plus_B_plus_s2=float(np.linalg.cond(W1@W1.T+W2@W2.T+s2*np.eye(P))),
           sigma2=s2, ell=ell, gradient_check=gchk, hessian_check=chk,
           hessian_check_max_rel=float(max(abs(c["vHv"]-c["second_diff"])/abs(c["second_diff"]) for c in chk)),
           total_seconds=time.perf_counter()-t0)
np.savez_compressed(a.out/f"info_sd{a.seed}.npz", eigenvalues=ev, H=H)
json.dump(res, open(a.out/f"info_sd{a.seed}.json", "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k not in ("gradient_check", "hessian_check")}, indent=1))
