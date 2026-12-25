"""Web Table 3 panel B (Web Appendix C.4 and E.5): S3b data fitted with isotropic and diagonal noise.

S3b with feature-specific residual variances.

One task = one S3b data set (J, rate, seed): regenerate the 0_3 data set exactly as
s3_ordinal_hetero_case.py does (sigma_k^2 = .05+.4(k-1)/49, 0_3 noise draws and
item-MCAR mask), then fit HPPCA twice with the package driver option --noise
(fit_hppca(noise=...)): noise="iso" (the paper's model)
and noise="diag". Same settings as S3b: RBF single ell, Init1 (algo1), tol 1e-4, 50000
iterations. Data live only in a node-local temporary directory; results only are kept.
Optional checks use HPPCA_REFERENCE_DIR: the dataset hash of the Section 3.1 fit
(metrics_20260928_full_grid/hppca) and the archived S3b iso fit (4_4_s3_ordinal_hetero_20261125/S3b).
usage: python s3b_diag_case.py --J 5 --rate .3 --seed 1 --savepath OUT [--n_cpus 3] [--fits iso diag]
"""
import sys as _sys; from pathlib import Path as _P; _sys.path.insert(0, str(_P(__file__).resolve().parents[1]))   # simulations/ (_paths.py)
import _paths
from _paths import DRIVER, ITER, reference_dir, add_src_to_pythonpath
import argparse, glob, json, os, re, shutil, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy.linalg import cho_factor, cho_solve

R03 = reference_dir("metrics_20260928_full_grid/hppca")   # optional: archived Section 3.1 fits (hash check)
S3B = reference_dir("4_4_s3_ordinal_hetero_20261125/S3b")  # optional: archived S3b iso fits (reference columns)

ap = argparse.ArgumentParser()
ap.add_argument("--J", type=int, required=True, choices=[5, 10])
ap.add_argument("--rate", type=float, required=True)
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--savepath", type=Path, required=True)
ap.add_argument("--n_cpus", type=int, default=3)
ap.add_argument("--fits", nargs="+", default=["iso", "diag"], choices=["iso", "diag"])
a = ap.parse_args()
d = {5: 2, 10: 4}[a.J]
rtxt = f"{a.rate:g}"
case = f"J{a.J}_d{d}_r{rtxt}_sd{a.seed}"
out = a.savepath/case
out.mkdir(parents=True, exist_ok=True)
add_src_to_pythonpath()
common = ["--n", str(_paths.N), "--J", str(a.J), "--p", str(_paths.P), "--d1", str(d), "--d2", str(d), "--rate", rtxt,
          "--truesigma2", "0.25", "--kernel_method", "gp_rbf_single_ell", "--init_method", "algo1",
          "--iter", str(ITER), "--tolerance", "0.0001", "--seed", str(a.seed), "--n_cpus", str(a.n_cpus), "--ell_true", "10"]


def rbf(t, ell):
    return np.exp(-(t[:, None]-t[None, :])**2/(2*ell**2))


def posterior(Yobs, mask, W1, W2, s2, ell, t):
    """E[Z1|y_o], E[Z2|y_o], E[y_m|y_o]; s2 is a scalar or the (p,) vector psi."""
    n, J, P = Yobs.shape
    K = rbf(t, ell)
    A, B = W1@W1.T, W2@W2.T
    Sig = np.kron(np.ones((J, J)), A)+np.kron(K, B)+np.diag(np.tile(np.broadcast_to(s2, (P,)), J))
    C1 = np.kron(np.ones((1, J)), W1.T); C2 = np.kron(K, W2.T)
    Z1h = np.zeros((n, W1.shape[1])); Z2h = np.zeros((n, J, W2.shape[1])); pred = np.full(Yobs.shape, np.nan)
    for i in range(n):
        o = mask[i].ravel(); y = np.nan_to_num(Yobs[i].ravel())[o]
        sol = cho_solve(cho_factor(Sig[np.ix_(o, o)]), y)
        Z1h[i] = C1[:, o]@sol; Z2h[i] = (C2[:, o]@sol).reshape(J, -1)
        if (~o).any():
            pi = pred[i].ravel(); pi[~o] = Sig[np.ix_(~o, o)]@sol; pred[i] = pi.reshape(J, P)
    return Z1h, Z2h, pred


def cancorr(X, Y):
    qx, _ = np.linalg.qr(X-X.mean(0)); qy, _ = np.linalg.qr(Y-Y.mean(0))
    return np.clip(np.linalg.svd(qx.T@qy, compute_uv=False), 0, 1)


def max_angle(Wh, Wt):
    qa, _ = np.linalg.qr(Wh); qb, _ = np.linalg.qr(Wt)
    return float(np.degrees(np.arccos(np.clip(np.linalg.svd(qa.T@qb, compute_uv=False).min(), -1, 1))))


t0 = time.perf_counter()
tmp = Path(tempfile.mkdtemp(prefix=f"s3bdiag_{case}_", dir=os.environ.get("TMPDIR")))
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
    At, Bt = W1@W1.T, W2@W2.T
    P = Y.shape[2]
    e = (Y-S)/np.sqrt(.25)
    sig2k = .05+.4*np.arange(P)/(P-1)
    Ynew = S+np.sqrt(sig2k)*e
    Yobs = Ynew.copy(); Yobs[~mask] = np.nan
    data.update(Y_full=Ynew, Y_obs=Yobs, Y_signal=S)
    np.savez(tmp/"s3.npz", **data)
    n_obs = int(mask.sum())
    rows = []
    for noise in a.fits:
        fo = out/noise
        tf = time.perf_counter()
        subprocess.run([sys.executable, str(DRIVER), "--dataset_npz", str(tmp/"s3.npz"), "--init_method", "algo1",
                        "--iter", str(ITER), "--tolerance", "0.0001", "--n_cpus", str(a.n_cpus), "--diagnostic_every", "100",
                        "--noise", noise, "--resume", "--savepath", str(fo), "--run_tag", f"s3bdiag_{noise}"], check=True)
        res = pd.read_csv(glob.glob(str(fo/"*_results.csv"))[0]).iloc[0]
        pz = np.load(glob.glob(str(fo/"*_params.npz"))[0])
        W1h, W2h, ellh = pz["W1"], pz["W2"], float(np.ravel(pz["ell"])[0])
        psih = np.broadcast_to(np.asarray(pz["sigma2"], float), (P,)).copy()
        Ah, Bh = W1h@W1h.T, W2h@W2h.T
        k = (P*d - d*(d-1)//2)*2 + 1 + 1 + (P-1 if noise == "diag" else 0)   # loadings, sigma2, ell (+p-1)
        ll = float(res.loglik_final)
        row = dict(J=a.J, d1=d, d2=d, rate=a.rate, seed=a.seed, noise=noise, dataset_hash_0_3=h03, hash_match=(h03 == h),
                   status=res.status, converged=res.converged, iteration_num=res.iteration_num, loglik_final=ll,
                   n_params=k, BIC_subjects=-2*ll+k*np.log(Y.shape[0]), BIC_entries=-2*ll+k*np.log(n_obs),
                   total_time=res.total_time, fit_wall_seconds=time.perf_counter()-tf,
                   peak_rss_mib=res.peak_process_tree_rss_mib_sampled,
                   max_angle_W1=max_angle(W1h, W1), max_angle_W2=max_angle(W2h, W2),
                   A_rel_err=float(np.linalg.norm(Ah-At)/np.linalg.norm(At)), B_rel_err=float(np.linalg.norm(Bh-Bt)/np.linalg.norm(Bt)),
                   ell_hat=ellh, ell_rel_bias=ellh/10-1,
                   psi_mean=float(psih.mean()), psi_mean_bias=float(np.mean(psih-sig2k)),
                   psi_max_abs_rel_err=float(np.max(np.abs(psih/sig2k-1))), psi_mean_abs_rel_err=float(np.mean(np.abs(psih/sig2k-1))),
                   psi_corr=(float(np.corrcoef(psih, sig2k)[0, 1]) if np.ptp(psih) > 0 else np.nan),
                   psi_min=float(psih.min()), psi_max=float(psih.max()), mse_missing_driver=res.mse_missing_hppca)
        Z1h, Z2h, pred = posterior(Yobs, mask, W1h, W2h, psih, ellh, t)
        c1, c2 = cancorr(Z1h, Z1), cancorr(Z2h.reshape(-1, d), Z2.reshape(-1, d))
        row.update(cca_Z1_mean=float(c1.mean()), cca_Z2_mean=float(c2.mean()))
        miss = ~mask; err2 = (pred-Ynew)**2
        row["mse_missing"] = float(err2[miss].mean())
        row["driver_vs_est_mse_reldiff"] = abs(res.mse_missing_hppca-row["mse_missing"])/row["mse_missing"]
        grp = np.repeat(np.array(["low", "mid", "high"]), [17, 16, 17] if P == 50 else [len(x) for x in np.array_split(np.arange(P), 3)])
        for g in ("low", "mid", "high"):
            row[f"mse_missing_noise_{g}"] = float(err2[miss & (grp == g)[None, None, :]].mean())
        np.save(fo/"psi_hat.npy", psih)
        rows.append(row)
        pd.DataFrame(rows).to_csv(out/"s3bdiag_metrics.csv", index=False)
    old = glob.glob(str(S3B/case/"s3_metrics.csv")) if S3B else []   # archived pre-v1.1.0 iso fit, for reference
    if old:
        o = pd.read_csv(old[0]).iloc[0]
        for r in rows:
            r.update(archive_iso_loglik=o.get("loglik_final"), archive_iso_mse=o.get("mse_missing"),
                     archive_iso_angle_W2=o.get("max_angle_W2"))
    for r in rows:
        r["task_seconds"] = time.perf_counter()-t0
    pd.DataFrame(rows).to_csv(out/"s3bdiag_metrics.csv", index=False)
    print("S3b diag task done", case, json.dumps([{k: r[k] for k in ("noise", "converged", "iteration_num", "BIC_subjects",
          "max_angle_W2", "psi_corr", "psi_max_abs_rel_err", "mse_missing", "fit_wall_seconds")} for r in rows], default=str), flush=True)
finally:
    shutil.rmtree(tmp, ignore_errors=True)
