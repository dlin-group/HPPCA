"""Web Figure 3 (Web Appendix E.1): Matern-5/2 version of the S2 tasks C2 and M1 behind Figure 1.
Copy of s2_missingness_case.py; the only changes are the kernel (data generation AND fit:
gp_matern52_single_ell), the Matern record of the Section 3.1 grid used for the hash check, and the
Matern kernel in the conditional-mean scoring. Masks, seeds, mask RNG streams and fit settings are unchanged.
The item-MCAR panel (C1) is the Matern cell of hppca_regular.

One S2 task: regenerate the 0_3 complete dataset for (J, rate, seed), apply one S2 mask, fit HPPCA
with the unchanged 0_3 driver/settings, then score. Only results are written (driver results/run/
trace/params + s2_metrics.csv); all data live in a node-local temporary directory.

usage: python matern_fig1_case.py --mech {C2,M1} --J 5 --rate .3 --seed 1
         --calibration calibration.json --savepath OUTROOT [--n_cpus 3]
C1check re-fits the original 0_3 item-MCAR mask through the same path (pipeline equivalence check).
"""
import sys as _sys; from pathlib import Path as _P; _sys.path.insert(0, str(_P(__file__).resolve().parents[1]))   # simulations/ (_paths.py)
from _paths import DRIVER, SIM, SRC, N, P, ITER, SMALL, reference_dir, add_src_to_pythonpath
import argparse, importlib.util, json, os, re, shutil, subprocess, sys, tempfile, time, glob
from pathlib import Path
import numpy as np, pandas as pd
from scipy.linalg import cho_factor, cho_solve

HERE = Path(__file__).resolve().parent
R03 = reference_dir("metrics_20260928_full_grid/hppca")   # optional: archived 0_3 fits
spec = importlib.util.spec_from_file_location("s2m", HERE/"s2_missingness_masks.py")
s2m = importlib.util.module_from_spec(spec); spec.loader.exec_module(s2m)
MECH_ID = {"C2": 2, "M1": 11, "M2": 12, "M3": 13, "C1check": 1}

ap = argparse.ArgumentParser()
ap.add_argument("--mech", required=True, choices=["C2", "M1"])
ap.add_argument("--J", type=int, required=True, choices=[5, 10])
ap.add_argument("--rate", type=float, required=True)
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--calibration", type=Path, required=True)
ap.add_argument("--savepath", type=Path, required=True)
ap.add_argument("--n_cpus", type=int, default=3)
a = ap.parse_args()
d = {5: 2, 10: 4}[a.J]
rtxt = f"{a.rate:g}"
case = f"J{a.J}_d{d}_r{rtxt}_sd{a.seed}"
out = a.savepath/a.mech/case
out.mkdir(parents=True, exist_ok=True)
t0 = time.perf_counter()
common = ["--n", str(N), "--J", str(a.J), "--p", str(P), "--d1", str(d), "--d2", str(d), "--rate", rtxt,
          "--truesigma2", "0.25", "--kernel_method", "gp_matern52_single_ell", "--init_method", "algo1",
          "--iter", str(ITER), "--tolerance", "0.0001", "--seed", str(a.seed), "--n_cpus", str(a.n_cpus),
          "--ell_true", "10"]
add_src_to_pythonpath()
tmp = Path(tempfile.mkdtemp(prefix=f"s2_{a.mech}_{case}_", dir=os.environ.get("TMPDIR")))
try:
    # 1) regenerate the 0_3 dataset (unchanged legacy generator), compare its hash with the 0_3 record
    base = tmp/"base.npz"
    gen = subprocess.run([sys.executable, str(DRIVER), *common, "--savepath", str(tmp/"unused"),
                          "--write_dataset_only", str(base)], capture_output=True, text=True)
    if gen.returncode:
        sys.exit(f"dataset generation failed:\n{gen.stdout[-2000:]}\n{gen.stderr[-4000:]}")
    h = re.search(r"dataset_hash=([0-9a-f]+)", gen.stdout).group(1)
    rec = glob.glob(str(R03/f"gp_matern52_single_ell_J{a.J}_d{d}_r{rtxt}_sd{a.seed}/*_results.csv")) if R03 else []
    h03 = pd.read_csv(rec[0]).dataset_hash.iloc[0] if rec else None
    hash_match = (h03 == h)
    if not hash_match:
        print(f"WARNING dataset hash differs from 0_3 record ({h} vs {h03}); continuing (complete data equal up to "
              "floating-point last bits)", flush=True)
    with np.load(base) as z:
        data = {k: z[k] for k in z.files}
    Y, W1, W2, Z1 = data["Y_full"], data["W1_true"], data["W2_true"], data["Z1_true"]
    tq = s2m.truth_quantities(W1, W2, Z1, float(data["sigma2_true"]))
    # 2) S2 mask from an independent stream
    if a.mech == "C1check":
        observed, D, par = data["observed_mask"].astype(bool), np.full(Y.shape[0], a.J), np.nan
        q, gamma = np.nan, np.nan
    else:
        cal = json.load(open(a.calibration))["params"][f"J{a.J}_r{a.rate:g}_{a.mech}"]
        par, q, gamma = cal["param"], cal["q"], cal["gamma"]
        rng = np.random.default_rng([20261125, a.J, int(round(a.rate*1000)), MECH_ID[a.mech], a.seed])
        observed, D = s2m.make_mask(Y, tq, s2m.uniforms(rng, Y.shape), a.mech, par, q, gamma)
        Yobs = Y.copy(); Yobs[~observed] = np.nan
        data.update(Y_obs=Yobs, observed_mask=observed, missing_mechanism=np.array(s2m.LONG_NAMES[a.mech]))
    np.savez(tmp/"s2.npz", **data)
    # 3) fit with the unchanged driver (same settings as 0_3; fit_seed defaults to seed)
    fit_cmd = [sys.executable, str(DRIVER), "--dataset_npz", str(tmp/"s2.npz"), "--init_method", "algo1",
               "--iter", str(ITER), "--tolerance", "0.0001", "--n_cpus", str(a.n_cpus), "--diagnostic_every", "100",
               "--resume", "--savepath", str(out), "--run_tag", f"s2{a.mech}"]
    subprocess.run(fit_cmd, check=True)
    res = pd.read_csv(glob.glob(str(out/"*_results.csv"))[0]).iloc[0]
    par_npz = np.load(glob.glob(str(out/"*_params.npz"))[0])
    # 4) score: conditional-mean imputation under estimated and true parameters
    t = data["survey_times"]; J = a.J

    def cond_mean(A, B, s2, ell):
        r_ = np.abs(t[:, None]-t[None, :])
        K = (1+np.sqrt(5)*r_/ell+5*r_**2/(3*ell**2))*np.exp(-np.sqrt(5)*r_/ell)
        Sig = np.kron(np.ones((J, J)), A) + np.kron(K, B) + s2*np.eye(J*Y.shape[2])
        pred = np.full(Y.shape, np.nan)
        for i in range(Y.shape[0]):
            o = observed[i].ravel(); m = ~o
            if not m.any():
                continue
            yi = Y[i].ravel()
            mu = Sig[np.ix_(m, o)] @ cho_solve(cho_factor(Sig[np.ix_(o, o)]), yi[o])
            pi = pred[i].ravel(); pi[m] = mu; pred[i] = pi.reshape(J, -1)
        return pred

    W1h, W2h = par_npz["W1"], par_npz["W2"]
    est = cond_mean(W1h@W1h.T, W2h@W2h.T, float(par_npz["sigma2"]), float(np.ravel(par_npz["ell"])[0]))
    orc = cond_mean(W1@W1.T, W2@W2.T, float(data["sigma2_true"]), 10.)
    attended = np.arange(J)[None, :] < D[:, None]
    miss = ~observed
    parts = dict(all=miss, whole_visit=miss & ~attended[:, :, None], item=miss & attended[:, :, None])
    row = dict(mechanism=a.mech, J=J, d1=d, d2=d, target_rate=a.rate, seed=a.seed, param=par, q=q, gamma=gamma,
               dataset_hash=h, dataset_hash_0_3=h03, hash_match=hash_match)
    row.update(s2m.describe(Y, observed, D, tq))
    for lab, P in (("est", est), ("oracle", orc)):
        for k, M in parts.items():
            e = (P-Y)[M]
            row[f"n_{k}"] = int(M.sum())
            row[f"mse_{k}_{lab}"] = float(np.mean(e**2)) if e.size else np.nan
            row[f"bias_{k}_{lab}"] = float(np.mean(e)) if e.size else np.nan
    row["driver_vs_est_mse_reldiff"] = abs(res.mse_missing_hppca-row["mse_all_est"])/row["mse_all_est"]
    for c in ("status", "converged", "iteration_num", "sigma2_final", "ell_final", "A_relative_frobenius_error",
              "B_relative_frobenius_error", "angles_W1_vs_true_deg", "max_angle_W1_vs_true_deg",
              "angles_W2_vs_true_deg", "max_angle_W2_vs_true_deg", "mse_missing_hppca", "prediction_coverage",
              "loglik_final", "total_time", "peak_process_tree_rss_mib_sampled", "observed_visits_min"):
        row[c] = res.get(c, np.nan)
    row["sigma2_rel_bias"] = row["sigma2_final"]/.25-1
    row["ell_rel_bias"] = float(np.ravel(par_npz["ell"])[0])/10-1
    row["task_seconds"] = time.perf_counter()-t0
    pd.DataFrame([row]).to_csv(out/"s2_metrics.csv", index=False)
    print("S2 task done", case, a.mech, json.dumps({k: row[k] for k in ("realized_total_missing", "mse_all_est",
          "mse_all_oracle", "driver_vs_est_mse_reldiff", "hash_match")}, default=str), flush=True)
finally:
    shutil.rmtree(tmp, ignore_errors=True)
