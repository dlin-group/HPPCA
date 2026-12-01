#!/usr/bin/env python
"""S7 light dimension-selection simulation, one (seed, candidate) task (user approved 2026-11-29 05:11 UTC).

Data: 0_3 setting (regular times 10..50, J=5, p=50, n=1000, sigma2=.25, RBF ell=10), true (d1,d2)=(2,2), missing .3,
generated with the unchanged 0_3 driver (--write_dataset_only) in node-local temp; never kept.
Validation hold-out: a fixed random 10% of the OBSERVED entries (rng seed 100000+seed, identical for all candidates of
a seed) is additionally treated as missing during fitting.
Fit: unchanged driver, --dataset_npz (modified bundle) --fit_ranks D1 D2, Init1 (algo1), tol 1e-4, 50000 iterations.
Selection quantities per candidate:
  C  held-out imputation MSE on the validation entries (posterior mean computed from the saved fitted parameters,
     zero-mean model: E[y_m|y_o] = S_mo S_oo^-1 y_o with S = 11'(x)A + K(ell)(x)B + sigma2 I);
     check: the same formula on ALL fit-missing entries must reproduce the driver's mse_missing_hppca;
  A  BIC = -2*loglik_final + k*log(n), k = p(d1+d2) - d1(d1-1)/2 - d2(d2-1)/2 + 1 + [d2>0] (sigma2, ell), loglik of the same fit
     (data with the 10% hold-out removed); BIC with log(#observed entries) also stored;
  B  second-moment two-step rule (no fitting; same for every candidate, stored in each row):
     S0 = pairwise-complete same-visit covariance (pooled over visits); sigma2_hat = median of eigenvalues 11..p of S0;
     K_hat = #eig(S0) > sigma2_hat*(1+sqrt(p/N0))^2 (Marchenko-Pastur edge, N0 = mean pairwise count);
     Sfar = pairwise-complete covariance between visit 1 and visit J (kernel corr exp(-40^2/200) = 3.4e-4), symmetrised;
     D = S0 - Sfar;  sigma2_D = median of eigenvalues 11..p of D;  d2_hat = #eig(D) > sigma2_D*(1+sqrt(p/Nfar))^2;
     d1_hat = K_hat - d2_hat.
Only a one-row CSV (+ the driver's small result files) is written.
"""
import sys as _sys; from pathlib import Path as _P; _sys.path.insert(0, str(_P(__file__).resolve().parent))
from _paths import DRIVER, SIM, SRC, N, P, ITER, SMALL, reference_dir, add_src_to_pythonpath
import argparse, glob, os, re, shutil, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy.linalg import cho_factor, cho_solve

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--d1", type=int, required=True)
ap.add_argument("--d2", type=int, required=True)
ap.add_argument("--rate", type=float, default=0.3)
ap.add_argument("--holdout", type=float, default=0.1)
ap.add_argument("--out", type=Path, default=Path("sim_results")/"s7_dimselect")
ap.add_argument("--n_cpus", type=int, default=3)
a = ap.parse_args()
case = f"J5_d2x2_r{a.rate}_ho{a.holdout}_sd{a.seed}"
fitdir = a.out/case/f"fit_d{a.d1}x{a.d2}"
row_path = a.out/case/f"s7_row_d{a.d1}x{a.d2}.csv"
if row_path.exists():
    print("exists", row_path); sys.exit(0)
add_src_to_pythonpath()
tmp = Path(tempfile.mkdtemp(prefix=f"s7_{case}_d{a.d1}x{a.d2}_", dir=os.environ.get("TMPDIR")))
try:
    npz0, npz1 = tmp/"data.npz", tmp/"data_holdout.npz"
    g = subprocess.run([sys.executable, str(DRIVER), "--n", str(N), "--J", "5", "--p", str(P), "--d1", "2", "--d2", "2",
                        "--rate", str(a.rate), "--truesigma2", "0.25", "--kernel_method", "gp_rbf_single_ell", "--ell_true", "10",
                        "--seed", str(a.seed), "--savepath", str(tmp/"u"), "--write_dataset_only", str(npz0)],
                       capture_output=True, text=True)
    if g.returncode:
        sys.exit(g.stderr[-3000:])
    data_hash = re.search(r"dataset_hash=([0-9a-f]+)", g.stdout).group(1)
    z = dict(np.load(npz0, allow_pickle=True))
    Y_full, obs0 = z["Y_full"], z["observed_mask"].astype(bool)
    n, J, p = Y_full.shape
    rng = np.random.default_rng(100000 + a.seed)
    oi = np.flatnonzero(obs0.ravel())
    ho = np.zeros(obs0.size, bool); ho[rng.choice(oi, size=int(round(a.holdout*oi.size)), replace=False)] = True
    ho = ho.reshape(obs0.shape)
    obs = obs0 & ~ho
    z["observed_mask"] = obs
    Yo = z["Y_obs"].copy(); Yo[~obs] = np.nan; z["Y_obs"] = Yo
    np.savez_compressed(npz1, **z)

    # ---- method B (no fitting) on the training data (hold-out removed) ----
    def pairwise_cov(X, Y):
        mx, my = ~np.isnan(X), ~np.isnan(Y)
        X0, Y0 = np.nan_to_num(X), np.nan_to_num(Y)
        cnt = mx.T.astype(float) @ my.astype(float)
        return (X0.T @ Y0)/np.maximum(cnt, 1), cnt
    Yt = Yo.copy()
    mu = np.nanmean(Yt.reshape(-1, p), axis=0); Yt = Yt - mu
    S0, c0 = pairwise_cov(Yt.reshape(-1, p), Yt.reshape(-1, p))
    S0 = (S0+S0.T)/2
    Sf, cf = pairwise_cov(Yt[:, 0, :], Yt[:, J-1, :]); Sf = (Sf+Sf.T)/2
    e0 = np.sort(np.linalg.eigvalsh(S0))[::-1]; s2_0 = float(np.median(e0[10:]))
    N0 = float(c0.mean()); edge0 = s2_0*(1+np.sqrt(p/N0))**2; K_hat = int((e0 > edge0).sum())
    D = S0 - Sf
    eD = np.sort(np.linalg.eigvalsh(D))[::-1]; s2_D = float(np.median(eD[10:]))
    Nf = float(cf.mean()); edgeD = s2_D*(1+np.sqrt(p/Nf))**2; d2_hat = int((eD > edgeD).sum())

    # ---- fit (unchanged driver) ----
    t0 = time.perf_counter()
    subprocess.run([sys.executable, str(DRIVER), "--dataset_npz", str(npz1), "--fit_ranks", str(a.d1), str(a.d2),
                    "--init_method", "algo1", "--iter", str(ITER), "--tolerance", "0.0001", "--fit_seed", str(a.seed),
                    "--n_cpus", str(a.n_cpus), "--diagnostic_every", "100", "--run_tag", "S7", "--resume",
                    "--savepath", str(fitdir)], check=True)
    wall = time.perf_counter()-t0
    r = pd.read_csv(glob.glob(str(fitdir/"*_results.csv"))[0]).iloc[0].to_dict()
    pz = np.load(glob.glob(str(fitdir/"*_params.npz"))[0], allow_pickle=True)
    W1, W2, s2 = pz["W1"], pz["W2"], float(pz["sigma2"])
    try:
        ell = float(np.asarray(pz["ell"], dtype=float).ravel()[0])
    except Exception:
        ell = float("nan")   # d2 = 0: no temporal kernel
    W1 = W1.reshape(p, -1) if W1.size else np.zeros((p, 0)); W2 = W2.reshape(p, -1) if W2.size else np.zeros((p, 0))
    t = np.asarray(z["survey_times"], float)
    K = np.exp(-0.5*(t[:, None]-t[None, :])**2/ell**2) if a.d2 > 0 else np.zeros((J, J))
    S = np.kron(np.ones((J, J)), W1@W1.T) + np.kron(K, W2@W2.T) + s2*np.eye(J*p)   # index (j, item) visit-major
    Yv = np.nan_to_num(Yo).reshape(n, J*p); ov = obs.reshape(n, J*p); hv = ho.reshape(n, J*p); fv = Y_full.reshape(n, J*p)
    se_ho, n_ho, se_all, n_all = 0.0, 0, 0.0, 0
    for i in range(n):
        o = ov[i]; m = ~o
        if not m.any():
            continue
        if o.any():
            f = cho_factor(S[np.ix_(o, o)])
            pred = S[np.ix_(m, o)] @ cho_solve(f, Yv[i, o])
        else:
            pred = np.zeros(m.sum())
        err = pred - fv[i, m]
        se_all += float(err@err); n_all += int(m.sum())
        hm = hv[i, m]
        se_ho += float(err[hm]@err[hm]); n_ho += int(hm.sum())
    mse_ho, mse_all = se_ho/n_ho, se_all/n_all
    k = p*(a.d1+a.d2) - a.d1*(a.d1-1)//2 - a.d2*(a.d2-1)//2 + 1 + (1 if a.d2 > 0 else 0)   # sigma2 (+ ell if d2>0)
    ll = float(r["loglik_final"]); nobs = int(obs.sum())
    row = dict(seed=a.seed, rate=a.rate, holdout=a.holdout, d1=a.d1, d2=a.d2, K=a.d1+a.d2,
               heldout_mse=mse_ho, n_heldout=n_ho, allmissing_mse_posthoc=mse_all,
               driver_mse_missing=r["mse_missing_hppca"], posthoc_vs_driver_reldiff=abs(mse_all-r["mse_missing_hppca"])/r["mse_missing_hppca"],
               loglik_final=ll, free_parameters=k, BIC_n=-2*ll+k*np.log(n), BIC_entries=-2*ll+k*np.log(nobs), n_observed_train=nobs,
               ell_hat=ell, sigma2_hat=s2, converged=r["converged"], iterations=r["iteration_num"],
               fit_predict_seconds=r["fit_predict_seconds"], wall_seconds=wall, peak_rss_mib=r["peak_process_tree_rss_mib_sampled"],
               B_K_hat=K_hat, B_d2_hat=d2_hat, B_d1_hat=K_hat-d2_hat, B_sigma2_S0=s2_0, B_edge_S0=edge0, B_sigma2_D=s2_D, B_edge_D=edgeD,
               B_top_eig_S0=";".join(f"{x:.4g}" for x in e0[:8]), B_top_eig_D=";".join(f"{x:.4g}" for x in eD[:8]),
               dataset_hash_full=data_hash)
    pd.DataFrame([row]).to_csv(row_path, index=False)
    print(row)
finally:
    shutil.rmtree(tmp, ignore_errors=True)
