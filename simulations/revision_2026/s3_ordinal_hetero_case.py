"""One S3 task (2026-11-25 design): regenerate the 0_3 dataset for (J, rate, seed) with the unchanged
legacy generator, transform its responses, keep the 0_3 item-MCAR mask, fit HPPCA with the unchanged
0_3 driver/settings, then score. Data live only in a node-local temporary directory.

Scenarios
  S3a_sym   ordinal 0-4, equal-probability cuts (each level .2) of y* = 0_3 Y_full
  S3a_asym  ordinal 0-4, zero-inflated Poisson shape (Lambert 1992): P0_k = .4+.4(k-1)/49, lambda = 1.5,
            psi_k = (P0_k - e^-l)/(1 - e^-l); P_k(c) = (1-psi_k) e^-l l^c/c! (c=1,2,3); P_k(4) = rest
            thresholds tau_kc = s_k Phi^-1(cum P), s_k = sqrt(A_kk + B_kk + sigma2); each item then
            standardized with its observed mean and SD before fitting
  S3b       heteroscedastic noise sigma_k e_ijk, e = 0_3's N(0,1) noise draws, sigma_k^2 = .05+.4(k-1)/49
  S3c       t3 noise sqrt(.25/3) * e_ijk / sqrt(V_ijk/3), V ~ chi2_3 (independent stream), e as above
  S3b_check S3b with every sigma_k^2 = .25 (must reproduce 0_3)
"""
import sys as _sys; from pathlib import Path as _P; _sys.path.insert(0, str(_P(__file__).resolve().parent))
from _paths import DRIVER, SIM, SRC, N, P, ITER, SMALL, reference_dir, add_src_to_pythonpath
import argparse, glob, json, math, os, re, shutil, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import norm

R03 = reference_dir("metrics_20260928_full_grid/hppca")   # optional: archived 0_3 fits
SCEN_ID = {"S3a_sym": 31, "S3a_asym": 32, "S3b": 33, "S3c": 34, "S3b_check": 35}
LAM = 1.5

ap = argparse.ArgumentParser()
ap.add_argument("--scen", required=True, choices=list(SCEN_ID))
ap.add_argument("--J", type=int, required=True, choices=[5, 10])
ap.add_argument("--rate", type=float, required=True)
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--savepath", type=Path, required=True)
ap.add_argument("--n_cpus", type=int, default=3)
a = ap.parse_args()
d = {5: 2, 10: 4}[a.J]
rtxt = f"{a.rate:g}"
case = f"J{a.J}_d{d}_r{rtxt}_sd{a.seed}"
out = a.savepath/a.scen/case
out.mkdir(parents=True, exist_ok=True)
t0 = time.perf_counter()
add_src_to_pythonpath()
common = ["--n", str(N), "--J", str(a.J), "--p", str(P), "--d1", str(d), "--d2", str(d), "--rate", rtxt,
          "--truesigma2", "0.25", "--kernel_method", "gp_rbf_single_ell", "--init_method", "algo1",
          "--iter", str(ITER), "--tolerance", "0.0001", "--seed", str(a.seed), "--n_cpus", str(a.n_cpus), "--ell_true", "10"]


def zip_probs(P):
    k = np.arange(P)
    p0 = .4+.4*k/(P-1)
    psi = (p0-np.exp(-LAM))/(1-np.exp(-LAM))
    pc = np.stack([(1-psi)*np.exp(-LAM)*LAM**c/math.factorial(c) for c in (1, 2, 3)], 1)
    probs = np.column_stack([p0, pc, 1-p0-pc.sum(1)])
    assert np.all(probs > 0) and np.allclose(probs.sum(1), 1)
    return probs


def rbf(t, ell):
    return np.exp(-(t[:, None]-t[None, :])**2/(2*ell**2))


def posterior(Yobs, mask, W1, W2, s2, ell, t, want_pred=True):
    """Conditional means E[Z1|y_o], E[Z2|y_o] and E[y_m|y_o] under an HPPCA (single ell) model."""
    n, J, P = Yobs.shape
    K = rbf(t, ell)
    A, B = W1@W1.T, W2@W2.T
    Sig = np.kron(np.ones((J, J)), A)+np.kron(K, B)+s2*np.eye(J*P)
    C1 = np.kron(np.ones((1, J)), W1.T)                 # d1 x JP
    C2 = np.kron(K, W2.T)                               # J d2 x JP (visit-major)
    Z1h = np.zeros((n, W1.shape[1])); Z2h = np.zeros((n, J, W2.shape[1])); pred = np.full(Yobs.shape, np.nan)
    for i in range(n):
        o = mask[i].ravel(); y = np.nan_to_num(Yobs[i].ravel())[o]
        sol = cho_solve(cho_factor(Sig[np.ix_(o, o)]), y)
        Z1h[i] = C1[:, o]@sol
        Z2h[i] = (C2[:, o]@sol).reshape(J, -1)
        if want_pred and (~o).any():
            pi = pred[i].ravel(); pi[~o] = Sig[np.ix_(~o, o)]@sol; pred[i] = pi.reshape(J, P)
    return Z1h, Z2h, pred


def cancorr(X, Y):
    qx, _ = np.linalg.qr(X-X.mean(0)); qy, _ = np.linalg.qr(Y-Y.mean(0))
    return np.clip(np.linalg.svd(qx.T@qy, compute_uv=False), 0, 1)


def max_angle(Wh, Wt):
    qa, _ = np.linalg.qr(Wh); qb, _ = np.linalg.qr(Wt)
    return float(np.degrees(np.arccos(np.clip(np.linalg.svd(qa.T@qb, compute_uv=False).min(), -1, 1))))


tmp = Path(tempfile.mkdtemp(prefix=f"s3_{a.scen}_{case}_", dir=os.environ.get("TMPDIR")))
try:
    base = tmp/"base.npz"
    gen = subprocess.run([sys.executable, str(DRIVER), *common, "--savepath", str(tmp/"unused"),
                          "--write_dataset_only", str(base)], capture_output=True, text=True)
    if gen.returncode:
        sys.exit(f"dataset generation failed:\n{gen.stdout[-2000:]}\n{gen.stderr[-4000:]}")
    h = re.search(r"dataset_hash=([0-9a-f]+)", gen.stdout).group(1)
    rec = glob.glob(str(R03/f"gp_rbf_single_ell_J{a.J}_d{d}_r{rtxt}_sd{a.seed}/*_results.csv")) if R03 else []
    h03 = pd.read_csv(rec[0]).dataset_hash.iloc[0] if rec else None
    with np.load(base) as z:
        data = {k: z[k] for k in z.files}
    Y, S, mask = data["Y_full"], data["Y_signal"], data["observed_mask"].astype(bool)
    W1, W2, Z1, Z2, t = data["W1_true"], data["W2_true"], data["Z1_true"], data["Z2_true"], data["survey_times"]
    A, B = W1@W1.T, W2@W2.T
    P = Y.shape[2]
    e = (Y-S)/np.sqrt(.25)                              # 0_3's standard normal noise draws
    row = dict(scenario=a.scen, J=a.J, d1=d, d2=d, rate=a.rate, seed=a.seed, dataset_hash_0_3=h03, hash_match=(h03 == h))
    ordinal = a.scen.startswith("S3a")
    if ordinal:
        s = np.sqrt(np.diag(A)+np.diag(B)+.25)
        probs = np.full((P, 5), .2) if a.scen == "S3a_sym" else zip_probs(P)
        cum = np.cumsum(probs, 1)[:, :4]
        tau = s[:, None]*norm.ppf(cum)                  # P x 4
        O = (Y[..., None] >= tau[None, None]).sum(-1).astype(float)   # 0..4
        freq = np.stack([(O == c).mean((0, 1)) for c in range(5)], 1)
        row["max_abs_level_freq_minus_target"] = float(np.abs(freq-probs).max())
        row["mean_abs_level_freq_minus_target"] = float(np.abs(freq-probs).mean())
        Oo = np.where(mask, O, np.nan)
        mu, sd = np.nanmean(Oo, (0, 1)), np.nanstd(Oo, (0, 1))
        sd[sd == 0] = 1.
        Ynew = (O-mu)/sd
        Dinv = 1/s
        W1t, W2t = W1*Dinv[:, None], W2*Dinv[:, None]
    else:
        if a.scen == "S3b":
            sig2k = .05+.4*np.arange(P)/(P-1)
            Ynew = S+np.sqrt(sig2k)*e
        elif a.scen == "S3b_check":
            sig2k = np.full(P, .25); Ynew = S+np.sqrt(sig2k)*e
        else:
            rng = np.random.default_rng([20261125, SCEN_ID[a.scen], a.J, int(round(a.rate*1000)), a.seed])
            V = rng.chisquare(3, size=Y.shape)
            Ynew = S+np.sqrt(.25/3)*e/np.sqrt(V/3)
            sig2k = np.full(P, .25)
        W1t, W2t = W1, W2
    At, Bt = W1t@W1t.T, W2t@W2t.T
    Yobs = Ynew.copy(); Yobs[~mask] = np.nan
    data.update(Y_full=Ynew, Y_obs=Yobs, Y_signal=(Ynew if ordinal else S))
    np.savez(tmp/"s3.npz", **data)
    subprocess.run([sys.executable, str(DRIVER), "--dataset_npz", str(tmp/"s3.npz"), "--init_method", "algo1",
                    "--iter", str(ITER), "--tolerance", "0.0001", "--n_cpus", str(a.n_cpus), "--diagnostic_every", "100",
                    "--resume", "--savepath", str(out), "--run_tag", f"s3{a.scen}"], check=True)
    res = pd.read_csv(glob.glob(str(out/"*_results.csv"))[0]).iloc[0]
    pz = np.load(glob.glob(str(out/"*_params.npz"))[0])
    W1h, W2h, s2h, ellh = pz["W1"], pz["W2"], float(pz["sigma2"]), float(np.ravel(pz["ell"])[0])
    Ah, Bh = W1h@W1h.T, W2h@W2h.T
    row.update(status=res.status, converged=res.converged, iteration_num=res.iteration_num, loglik_final=res.loglik_final,
               total_time=res.total_time, peak_rss_mib=res.peak_process_tree_rss_mib_sampled,
               max_angle_W1=max_angle(W1h, W1t), max_angle_W2=max_angle(W2h, W2t),
               A_rel_err=float(np.linalg.norm(Ah-At)/np.linalg.norm(At)), B_rel_err=float(np.linalg.norm(Bh-Bt)/np.linalg.norm(Bt)),
               ell_rel_bias=ellh/10-1, sigma2_hat=s2h, sigma2_ratio_to_mean_noise=(np.nan if ordinal else s2h/float(np.mean(sig2k))),
               between_share_hat=float(np.trace(Ah)/(np.trace(Ah)+np.trace(Bh))),
               between_share_true=float(np.trace(At)/(np.trace(At)+np.trace(Bt))))
    row["between_share_diff"] = row["between_share_hat"]-row["between_share_true"]
    Z1h, Z2h, pred = posterior(Yobs, mask, W1h, W2h, s2h, ellh, t)
    c1, c2 = cancorr(Z1h, Z1), cancorr(Z2h.reshape(-1, d), Z2.reshape(-1, d))
    row.update(cca_Z1_mean=float(c1.mean()), cca_Z1_min=float(c1.min()), cca_Z2_mean=float(c2.mean()), cca_Z2_min=float(c2.min()))
    # continuous 0_3 control: same complete data and mask, 0_3's own fitted parameters
    f03 = (glob.glob(str(R03/f"gp_rbf_single_ell_J{a.J}_d{d}_r{rtxt}_sd{a.seed}/*_fit.npz")) +
           glob.glob(str(R03/f"gp_rbf_single_ell_J{a.J}_d{d}_r{rtxt}_sd{a.seed}/*_params.npz"))) if R03 else []
    if f03:
        z3 = np.load(f03[0], allow_pickle=True)
        Y03 = Y.copy(); Y03[~mask] = np.nan
        a1, a2, _ = posterior(Y03, mask, z3["W1"], z3["W2"], float(z3["sigma2"]), float(np.ravel(z3["ell"])[0]), t, want_pred=False)
        k1, k2 = cancorr(a1, Z1), cancorr(a2.reshape(-1, d), Z2.reshape(-1, d))
        row.update(c1_cca_Z1_mean=float(k1.mean()), c1_cca_Z1_min=float(k1.min()), c1_cca_Z2_mean=float(k2.mean()), c1_cca_Z2_min=float(k2.min()))
    miss = ~mask
    row["driver_vs_est_mse_reldiff"] = abs(res.mse_missing_hppca-np.mean((pred-Ynew)[miss]**2))/np.mean((pred-Ynew)[miss]**2)
    if ordinal:
        back = np.clip(pred*sd+mu, 0, 4); rnd = np.rint(back)
        mode = np.array([np.bincount(O[..., k][mask[..., k]].astype(int), minlength=5).argmax() for k in range(P)], float)
        meanb = mu
        tgt = O[miss]
        row.update(mae_hppca=float(np.abs(back[miss]-tgt).mean()), acc_hppca=float((rnd[miss] == tgt).mean()),
                   mae_item_mean=float(np.abs(np.broadcast_to(meanb, O.shape)[miss]-tgt).mean()),
                   acc_item_mean=float((np.rint(np.broadcast_to(meanb, O.shape))[miss] == tgt).mean()),
                   mae_item_mode=float(np.abs(np.broadcast_to(mode, O.shape)[miss]-tgt).mean()),
                   acc_item_mode=float((np.broadcast_to(mode, O.shape)[miss] == tgt).mean()),
                   mse_std_scale=float(np.mean((pred-Ynew)[miss]**2)))
    else:
        err2 = (pred-Ynew)**2
        row["mse_missing"] = float(err2[miss].mean())
        grp = np.repeat(np.array(["low", "mid", "high"]), [17, 16, 17])   # items ordered by sigma_k^2
        for g in ("low", "mid", "high"):
            m = miss & (grp == g)[None, None, :]
            row[f"mse_missing_noise_{g}"] = float(err2[m].mean())
    row["task_seconds"] = time.perf_counter()-t0
    pd.DataFrame([row]).to_csv(out/"s3_metrics.csv", index=False)
    print("S3 task done", a.scen, case, json.dumps({k: row.get(k) for k in ("max_angle_W1", "max_angle_W2", "A_rel_err",
          "cca_Z1_mean", "c1_cca_Z1_mean", "max_abs_level_freq_minus_target", "driver_vs_est_mse_reldiff")}, default=str), flush=True)
finally:
    shutil.rmtree(tmp, ignore_errors=True)
