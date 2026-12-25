#!/usr/bin/env python
"""S6a post-processing for ONE case (runs inside the task, while the temp dataset still exists).

Reads the truth from the temp dataset bundle and each fit's _params.npz / _results.csv / _trace.csv, and writes
<case>/s6a_case_summary.csv with one row per fit:
  ell_hat in the fitted order and sorted; for the multi-ell fit, Hungarian pairing of fitted W2 columns to true
  W2 columns (maximize total |cosine|), then per-dimension ell relative errors and per-column
  B_r = w_r w_r^T relative Frobenius errors under that pairing (and whether the ell order agrees with it);
  W1/W2 principal angles, A/B errors, sigma2, missing MSE, final loglik, free-parameter count, BIC,
  convergence, iterations, time and peak memory (copied from the driver's result row).
Nothing about the data is saved.
"""
import glob, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import linear_sum_assignment

npz, case_dir = Path(sys.argv[1]), Path(sys.argv[2])
truth = np.load(npz, allow_pickle=True)
W2t, ell_t = truth["W2_true"], np.asarray(truth["ell_true_vec"], float)
n, J, p = int(truth["n"]), int(truth["J"]), int(truth["p"])
d1, d2 = int(truth["d1"]), int(truth["d2"])
n_obs = int(np.asarray(truth["observed_mask"]).sum())
rows = []
for fit_dir in sorted(p for p in case_dir.iterdir() if p.is_dir()):
    res = glob.glob(str(fit_dir/"*_results.csv"))
    par = glob.glob(str(fit_dir/"*_params.npz"))
    if not res or not par:
        continue
    r = pd.read_csv(res[0]).iloc[0].to_dict()
    z = np.load(par[0], allow_pickle=True)
    W2, ell = z["W2"], np.atleast_1d(np.asarray(z["ell"], float))
    multi = "multi_ell" in r["kernel_method"]
    row = dict(case=case_dir.name, fit_kernel=r["kernel_method"], seed=r["seed"], rate=r["missing_rate"],
               ell_true="(" + ", ".join(f"{x:g}" for x in ell_t) + ")",
               ell_hat_fitted_order=";".join(f"{x:.6g}" for x in ell),
               ell_hat_sorted=";".join(f"{x:.6g}" for x in np.sort(ell)))
    if multi:
        Wn = W2/np.linalg.norm(W2, axis=0); Tn = W2t/np.linalg.norm(W2t, axis=0)
        cost = -np.abs(Tn.T @ Wn)                       # rows: true columns, cols: fitted columns
        ti, fi = linear_sum_assignment(cost)
        for k, (a, b) in enumerate(zip(ti, fi)):
            Bt, Bf = np.outer(W2t[:, a], W2t[:, a]), np.outer(W2[:, b], W2[:, b])
            row[f"ell_true_{a+1}"] = ell_t[a]
            row[f"ell_hat_paired_{a+1}"] = ell[b]
            row[f"ell_relerr_paired_{a+1}"] = abs(ell[b]-ell_t[a])/ell_t[a]
            row[f"Br_relerr_paired_{a+1}"] = np.linalg.norm(Bf-Bt)/np.linalg.norm(Bt)
            row[f"abs_cos_paired_{a+1}"] = -cost[a, b]
        row["pairing_fitted_col_for_true_col"] = ";".join(str(int(b)+1) for b in fi)
        row["ell_order_matches_pairing"] = bool(np.all(np.argsort(ell[fi]) == np.argsort(ell_t[ti])))
        row["ell_relerr_sorted_max"] = float(np.max(np.abs(np.sort(ell)-np.sort(ell_t))/np.sort(ell_t)))
    else:
        row["ell_relerr_vs_each_true"] = ";".join(f"{abs(ell[0]-t)/t:.6g}" for t in ell_t)
    # free parameters: loadings minus rotational freedom (W2 rotation only for a shared ell), sigma2, ell(s)
    k = p*(d1+d2) - d1*(d1-1)//2 - (0 if multi else d2*(d2-1)//2) + 1 + (d2 if multi else 1)
    ll = r.get("loglik_final", np.nan)
    row.update(free_parameters=k, n_observed_entries=n_obs, loglik_final=ll,
               BIC_subjects=-2*ll + k*np.log(n), BIC_entries=-2*ll + k*np.log(n_obs))
    for c in ("sigma2_final", "mse_missing_hppca", "A_relative_frobenius_error", "B_relative_frobenius_error",
              "sum_angles_W1_vs_true_deg", "max_angle_W1_vs_true_deg", "sum_angles_W2_vs_true_deg",
              "max_angle_W2_vs_true_deg", "converged", "iteration_num", "convergence_reason",
              "fit_predict_seconds", "peak_process_tree_rss_mib_sampled", "dataset_hash"):
        row[c] = r.get(c)
    rows.append(row)
pd.DataFrame(rows).to_csv(case_dir/"s6a_case_summary.csv", index=False)
print(pd.DataFrame(rows).T.to_string())
