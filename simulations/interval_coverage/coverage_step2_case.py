"""Main Table 1 and Web Table 1 (Web Appendix E.3), step 2: coverage with fixed loadings, 500 replicates per
scenario (gauss, mix, mar, mnar_lat, mnar_self).

Coverage step 2: Gaussian and scale-mixture scenarios, 500 replicates each.

Setting as 0_3 J5: p=50, (d1,d2)=(2,2), RBF ell=10, sigma2=.25, n=1000, times 10..50, item-MCAR .3, fit ranks = true
ranks, mean 0. Only difference from 0_3: W1, W2 are FIXED across replicates (drawn once by the 0_3 generator with
--seed TRUTH_SEED; stored with A, B, pi_B in OUT/truth.npz by --make-truth).

Replicate r (1..500) draws, from SeedSequence([TRUTH_SEED, r]): Z1, Z2 (RBF), Gaussian noise, the item-MCAR mask and
V_i (.5 or 1.5 with prob 1/2 each). Paired scenarios:
  gauss : Y_i = G_i                    (G_i = signal + noise)
  mix   : Y_i = sqrt(V_i) G_i          (whole subject, signal and noise together); same G_i and mask as gauss.
The model covariance is correct in both (E V_i = 1) but mix is not Gaussian, so H != J there.
Fit: the package driver (hppca_regular), noise iso, --dataset_npz (node-local temp), algo1, 50000 iterations, tol 1e-4.
fit seed = 1000 + r (no overlap with 0_3 seeds 1-100). SEs (sandwich and inverse information, no Newton polish) for
sigma2, ell, pi_B, and also tr A, tr B. Only results are kept (JSON); the data set is deleted with the temp dir.
usage: python coverage_step2_case.py --make-truth --out DIR
       python coverage_step2_case.py --rep R --scenario {gauss,mix,mar,mnar_lat,mnar_self} --out DIR
              [--calibration S2_CALIBRATION_JSON] [--n_cpus C]
The mar/mnar scenarios use the S2 calibration (s2_missingness_calibrate.py; run_experiment.py writes it to
<out>/s2_calibration/calibration.json).
"""
import sys as _sys; from pathlib import Path as _P; _sys.path.insert(0, str(_P(__file__).resolve().parents[1]))   # simulations/ (_paths.py)
import _paths
from _paths import DRIVER, ITER, reference_dir, add_src_to_pythonpath
import argparse, glob, json, os, subprocess, sys, tempfile, time, resource
from pathlib import Path
import numpy as np, pandas as pd
from scipy.linalg import cho_factor, cho_solve

HERE = Path(__file__).resolve().parent
TRUTH_SEED = 20261213
n, J, P, d1, d2, S2, ELL, RATE = _paths.N, 5, _paths.P, 2, 2, .25, 10., .3
tt = np.linspace(10, 10*J, J)
ap = argparse.ArgumentParser()
ap.add_argument("--make-truth", action="store_true")
ap.add_argument("--rep", type=int)
ap.add_argument("--scenario", choices=["gauss", "mix", "mar", "mnar_lat", "mnar_self"])
ap.add_argument("--alpha", type=float, default=None, help="mar: dropout intercept (default: S2 calibration J5_r0.3_M1, or step2/mar_alpha.json if present)")
ap.add_argument("--check-mar-rate", type=int, default=0, help="only report the total missing rate of --mech-scen over reps 1..N (no fits)")
ap.add_argument("--mech-scen", default="mar", choices=["mar", "mnar_lat", "mnar_self"], help="scenario for --check-mar-rate")
ap.add_argument("--out", type=Path, default=Path("sim_results/coverage/step2"))
ap.add_argument("--calibration", type=Path, default=None, help="S2 calibration.json (needed for mar, mnar_lat, mnar_self)")
ap.add_argument("--n_cpus", type=int, default=1)
ap.add_argument("--eps", type=float, default=1e-5)
a = ap.parse_args()
STEP2 = a.out
add_src_to_pythonpath(); env = dict(os.environ)

if a.make_truth:
    STEP2.mkdir(parents=True, exist_ok=True)
    f = STEP2/"truth.npz"
    if f.exists():
        sys.exit(f"{f} exists; not overwriting")
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
        subprocess.run([sys.executable, str(DRIVER), "--n", str(n), "--J", str(J), "--p", str(P), "--d1", str(d1), "--d2", str(d2),
                        "--rate", str(RATE), "--truesigma2", str(S2), "--kernel_method", "gp_rbf_single_ell", "--seed", str(TRUTH_SEED),
                        "--ell_true", str(ELL), "--savepath", tmp+"/u", "--write_dataset_only", tmp+"/d.npz"], check=True, capture_output=True, env=env)
        with np.load(tmp+"/d.npz") as z:
            W1t, W2t = z["W1_true"], z["W2_true"]
    A, B = W1t@W1t.T, W2t@W2t.T
    np.savez(f, W1_true=W1t, W2_true=W2t, A=A, B=B, trA=np.trace(A), trB=np.trace(B), pi_B=np.trace(B)/(np.trace(A)+np.trace(B)),
             sigma2=S2, ell=ELL, survey_times=tt, truth_seed=TRUTH_SEED)
    print(f"truth written: trA {np.trace(A):.4f} trB {np.trace(B):.4f} pi_B {np.trace(B)/(np.trace(A)+np.trace(B)):.6f}")
    sys.exit(0)

t0 = time.perf_counter()
tr = np.load(STEP2/"truth.npz")
W1t, W2t = tr["W1_true"], tr["W2_true"]
K = np.exp(-(tt[:, None]-tt[None, :])**2/(2*ELL**2))


def draw(rep):
    """Paired data: identical draws for all scenarios (gauss/mix/mar) of replicate rep."""
    rng = np.random.default_rng(np.random.SeedSequence([TRUTH_SEED, rep]))
    Z1 = rng.standard_normal((n, d1))
    Z2 = np.stack([rng.multivariate_normal(np.zeros(J), K, size=n, method="cholesky") for _ in range(d2)], axis=2)   # (n,J,d2)
    signal = (Z1@W1t.T)[:, None, :]+Z2@W2t.T
    G = signal+np.sqrt(S2)*rng.standard_normal((n, J, P))
    mask = rng.random((n, J, P)) < 1-RATE
    V = np.where(rng.random(n) < .5, .5, 1.5)
    return Z1, Z2, signal, G, mask, V


# ---- mar scenario: S2 M1 rule (missingness/s2_missingness_masks.py) on the same G,
# first visit always attended, logit h_ij = alpha + .5 * standardized mean of the entries observed at visit j-1
# (sd from the fixed true W), item MCAR q=.1 within attended visits; mask uniforms from a separate stream.
import importlib.util
_spec = importlib.util.spec_from_file_location("s2m", HERE.parent/"missingness"/"s2_missingness_masks.py")
s2m = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(s2m)
# MNAR scenarios (as in the missingness study): S2 M2 (dropout hazard
# logit h = alpha + .5 s_i, s_i the standardized latent severity 1'W1 Z1_i) and S2 M3 (self-masking, logit P(missing) =
# alpha + .5 Y_ijk/sd_k), S2 J5 pi.3 calibrations; mask streams [TRUTH_SEED, rep, 12 or 13].
MECH = {"mar": ("M1", 11), "mnar_lat": ("M2", 12), "mnar_self": ("M3", 13)}
CALS = json.load(open(a.calibration))["params"] if a.calibration else None
CAL = CALS["J5_r0.3_M1"] if CALS else None
ALPHA_FILE = STEP2/"mar_alpha.json"


def mar_alpha(scen="mar"):
    if a.alpha is not None:
        return a.alpha
    f = ALPHA_FILE if scen == "mar" else STEP2/f"{scen}_alpha.json"
    return json.load(open(f))["alpha"] if f.exists() else CALS[f"J5_r0.3_{MECH[scen][0]}"]["param"]


def mar_mask(rep, G, Z1, alpha, scen="mar"):
    mech, sid = MECH[scen]; c = CALS[f"J5_r0.3_{mech}"]
    tq = s2m.truth_quantities(W1t, W2t, Z1, S2)
    U = s2m.uniforms(np.random.default_rng(np.random.SeedSequence([TRUTH_SEED, rep, sid])), G.shape)
    return s2m.make_mask(G, tq, U, mech, alpha, c["q"], c["gamma"])


if a.check_mar_rate:
    al = mar_alpha(a.mech_scen); rates = []
    for r in range(1, a.check_mar_rate+1):
        Z1, _, _, G, _, _ = draw(r)
        ob, Dd = mar_mask(r, G, Z1, al, a.mech_scen)
        rates.append(1-ob.mean())
    print(json.dumps(dict(scenario=a.mech_scen, alpha=al, reps=a.check_mar_rate, mean_missing=float(np.mean(rates)), sd=float(np.std(rates)),
                          min=float(np.min(rates)), max=float(np.max(rates)))))
    sys.exit(0)

assert a.rep and a.scenario, "need --rep and --scenario"
Z1, Z2, signal, G, mask, V = draw(a.rep)
alpha_used, D = None, None
if a.scenario in MECH:
    alpha_used = mar_alpha(a.scenario)
    mask, D = mar_mask(a.rep, G, Z1, alpha_used, a.scenario)
scale = np.sqrt(V)[:, None, None] if a.scenario == "mix" else np.ones((n, 1, 1))
Y = scale*G
Yobs = Y.copy(); Yobs[~mask] = np.nan
fit_seed = 1000+a.rep
case = f"{a.scenario}_rep{a.rep}"
a.out.mkdir(parents=True, exist_ok=True)
with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
    np.savez(tmp+"/d.npz", Y_full=Y, Y_obs=Yobs, observed_mask=mask, Y_signal=scale*signal, W1_true=W1t, W2_true=W2t,
             Z1_true=Z1, Z2_true=Z2, survey_times=tt, ell_true_vec=np.full(d2, ELL), sigma2_true=S2, n=n, J=J, p=P, d1=d1, d2=d2,
             rate=RATE, kernel_method="gp_rbf_single_ell", seed=fit_seed)
    tf = time.perf_counter()
    subprocess.run([sys.executable, str(DRIVER), "--dataset_npz", tmp+"/d.npz", "--init_method", "algo1", "--iter", str(ITER),
                    "--tolerance", "0.0001", "--n_cpus", str(a.n_cpus), "--diagnostic_every", "100",
                    "--savepath", tmp+"/fit", "--run_tag", "cov2"], check=True, env=env)
    fit_seconds = time.perf_counter()-tf
    res_csv = pd.read_csv(glob.glob(tmp+"/fit/*_results.csv")[0]).iloc[0]
    with np.load(glob.glob(tmp+"/fit/*_params.npz")[0]) as pz:   # close it before the folder is deleted
        W1, W2, s2, ell = pz["W1"], pz["W2"], float(np.ravel(pz["sigma2"])[0]), float(np.ravel(pz["ell"])[0])
fitinfo = {k: (res_csv[k].item() if hasattr(res_csv[k], "item") else res_csv[k]) for k in res_csv.index
           if k in ("converged", "iteration_num", "loglik_final", "total_time", "status")}
# ---- SEs: analytic scores, Hessian by central differences of the score, rotations projected out; also tr A and tr B
obs = [mask[i].ravel() for i in range(n)]
ys = [np.nan_to_num(Yobs[i].ravel())[obs[i]] for i in range(n)]
D2 = (tt[:, None]-tt[None, :])**2


def unpack(th):
    w1 = th[:P*d1].reshape(P, d1); w2 = th[P*d1:P*(d1+d2)].reshape(P, d2)
    return w1, w2, np.exp(th[-2]), np.exp(th[-1])


def pack(w1, w2, s, l):
    return np.r_[w1.ravel(), w2.ravel(), np.log(s), np.log(l)]


def loglik_grad(th, grad=True, per_subject=False):
    w1, w2, s, l = unpack(th)
    K = np.exp(-D2/(2*l**2)); dK = K*D2/l**3
    A, B = w1@w1.T, w2@w2.T
    Sig = np.kron(np.ones((J, J)), A)+np.kron(K, B)+s*np.eye(J*P)
    ll = 0.; g = np.zeros(len(th)); S_i = np.zeros((n, len(th))) if per_subject else None
    for i, (o, y) in enumerate(zip(obs, ys)):
        S = Sig[np.ix_(o, o)]
        c = cho_factor(S)
        a_ = cho_solve(c, y)
        ll += -.5*(2*np.log(np.diag(c[0])).sum()+y@a_+len(y)*np.log(2*np.pi))
        if grad:
            Gs = np.outer(a_, a_)-cho_solve(c, np.eye(len(y)))
            Gm = np.zeros((J*P, J*P)); Gm[np.ix_(o, o)] = Gs
            Gb = Gm.reshape(J, P, J, P)
            SA = Gb.sum(axis=(0, 2)); SB = np.einsum("jk,jakb->ab", K, Gb)
            gi = np.r_[(SA@w1).ravel(), (SB@w2).ravel(), .5*np.trace(Gs)*s, .5*np.einsum("jk,jakb,ab->", dK, Gb, B)*l]
            g += gi
            if per_subject:
                S_i[i] = gi
    return ll, (g if grad else None), S_i


NAMES = ["sigma2", "ell", "pi_B", "trA", "trB"]


def summaries(th):
    w1, w2, s, l = unpack(th)
    tA, tB = (w1**2).sum(), (w2**2).sum()
    t = np.array([s, l, tB/(tA+tB), tA, tB])
    Gt = np.zeros((5, len(th)))
    Gt[0, -2] = s; Gt[1, -1] = l
    Gt[2, :P*d1] = (-tB*2*w1/(tA+tB)**2).ravel(); Gt[2, P*d1:P*(d1+d2)] = (tA*2*w2/(tA+tB)**2).ravel()
    Gt[3, :P*d1] = 2*w1.ravel(); Gt[4, P*d1:P*(d1+d2)] = 2*w2.ravel()
    return t, Gt


def complement(th):
    w1, w2, _, _ = unpack(th); m = len(th); R = []
    for w, off, dd in ((w1, 0, d1), (w2, P*d1, d2)):
        for i in range(dd):
            for j in range(i+1, dd):
                O = np.zeros((dd, dd)); O[i, j], O[j, i] = 1, -1
                v = np.zeros(m); v[off:off+P*dd] = (w@O).ravel(); R.append(v)
    Qr, _ = np.linalg.qr(np.array(R).T)
    return np.linalg.qr(np.c_[Qr, np.eye(m)])[0][:, Qr.shape[1]:]


def hessian(th):
    m = len(th); H = np.zeros((m, m))
    for k in range(m):
        h = a.eps*max(1, abs(th[k])); e = np.zeros(m); e[k] = h
        H[:, k] = (loglik_grad(th+e)[1]-loglik_grad(th-e)[1])/(2*h)
    return .5*(H+H.T)


tl = time.perf_counter()
th = pack(W1, W2, s2, ell)
ll, g, S_i = loglik_grad(th, per_subject=True)
H = hessian(th); Qc = complement(th)
Hc = Qc.T@H@Qc; Jc = Qc.T@(S_i.T@S_i)@Qc
Hinv = np.linalg.inv(-Hc); Vs = Hinv@Jc@Hinv
t, Gt = summaries(th); Gc = Gt@Qc
Cs, Ci = Gc@Vs@Gc.T, Gc@Hinv@Gc.T
se_s, se_i = np.sqrt(np.diag(Cs)), np.sqrt(np.diag(Ci))
ev = np.linalg.eigvals(np.linalg.solve(-Hc, Jc)).real
gc = Qc.T@g
truth = np.array([S2, ELL, float(tr["pi_B"]), float(tr["trA"]), float(tr["trB"])])
res = dict(rep=a.rep, scenario=a.scenario, fit_seed=fit_seed, truth_seed=TRUTH_SEED, n=n, n_params=len(th), names=NAMES,
           truth=truth.tolist(), V_mean=float(V.mean()), missing_rate=float(1-mask.mean()),
           mar_alpha=alpha_used, mar_dropout_frac=(None if D is None else float(np.mean(np.asarray(D) < J))), fit=fitinfo, fit_seconds=fit_seconds, loglik=float(ll),
           score_norm_projected=float(np.linalg.norm(gc)), newton_change_in_t=(Gt@(Qc@np.linalg.solve(-Hc, gc))).tolist(),
           t_hat=t.tolist(), se_sandwich=se_s.tolist(), se_invinfo=se_i.tolist(),
           corr_sandwich=(Cs/np.outer(se_s, se_s)).tolist(), corr_invinfo=(Ci/np.outer(se_i, se_i)).tolist(),
           HinvJ_eig_mean=float(ev.mean()), HinvJ_eig_min=float(ev.min()), HinvJ_eig_max=float(ev.max()),
           info_eig_min=float(np.linalg.eigvalsh(-Hc).min()), se_seconds=time.perf_counter()-tl,
           error=(t-truth).tolist(), z_sandwich=((t-truth)/se_s).tolist(), z_invinfo=((t-truth)/se_i).tolist(),
           cover_sandwich=(np.abs(t-truth) <= 1.96*se_s).tolist(), cover_invinfo=(np.abs(t-truth) <= 1.96*se_i).tolist(),
           total_seconds=time.perf_counter()-t0, peak_rss_mib_self=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
           peak_rss_mib_children=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss/1024)
json.dump(res, open(a.out/f"coverage2_{case}.json", "w"), indent=1)
print(json.dumps({k: res[k] for k in ("rep", "scenario", "fit", "t_hat", "se_sandwich", "se_invinfo", "HinvJ_eig_mean",
                                      "fit_seconds", "se_seconds", "peak_rss_mib_self", "peak_rss_mib_children")}, indent=1, default=str))
