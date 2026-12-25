"""Web Appendix E.13 (sensitivity to the stopping rule) and the Matern paragraph of Web Appendix E.12, from
saved results only (no fits; writes OUTDIR).
Inputs are located through HPPCA_REFERENCE_DIR (a results root):
  E.13: the iteration histories (*_trace.csv) of the 1,200 p=50 fits of Web Table 5: the Section 3.1 RBF fits
        (metrics_20260928_full_grid/hppca, J5/J10 x missing .1/.3/.5, 600) and the Section 3.2 irregular-visit
        HPPCA fits (irregular_20260929_section3_2, J5/J10 x .1/.3/.5, 600).
  E.12: the initializer comparison of Section 3.3 with the RBF (results_260401_hppca_init) and Matern-5/2
        (results_1027_hppca_init) kernels, written by hppca_regular with --init_method algo1/algo2_cs/random.
The AR and revision-convergence summaries (S4-0 b, c) of the working script are not used in the paper and
are omitted.

S4-0 and S4-1 from existing results only (read-only; writes OUTDIR).

S4-0 initializer evidence when Assumption 1 fails:
  (a) manuscript Sec 3.4 initializer comparison: results_260401_hppca_init (RBF), results_1027_hppca_init (Matern-5/2, RBF)
  (b) AR(1)/AR(2) misspecified LDS runs (Init2): sim_0318_LDSdiag_cmp, sim_0318_results_LDSdiag_cmp_ar2
  (c) revision Init1 fits: 0_3 (RBF/Matern-5/2/iid), 0_5, 0_5b, S2, S3 HPPCA results
S4-1 stopping rule from existing _trace.csv (0_3 RBF J5/J10 x .1/.3/.5, 0_5 J5/J10 x .1/.3/.5):
  checkpoints every 100 iterations; for looser rules than the one used (legacy max relative change < 1e-4)
  report the first checkpoint meeting the rule and the gaps to the final loglik, sigma2, ell.
usage: HPPCA_REFERENCE_DIR=<results root> python s4_stopping_rules.py OUTDIR
"""
import sys as _sys; from pathlib import Path as _P; _sys.path.insert(0, str(_P(__file__).resolve().parents[1]))   # simulations/ (_paths.py)
import _paths
from _paths import DRIVER, ITER, reference_dir, add_src_to_pythonpath
import glob, os, re, sys
from pathlib import Path
import numpy as np, pandas as pd

R = reference_dir()
if R is None:
    sys.exit("set HPPCA_REFERENCE_DIR to the results root")
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)

# ---- S4-0 (a)
rows = []
for folder in ("results_260401_hppca_init", "results_1027_hppca_init"):
    for f in glob.glob(str(R/folder/"*_results.csv")):
        x = pd.read_csv(f).iloc[0].to_dict(); x["folder"] = folder; rows.append(x)
a = pd.DataFrame(rows)
keep = ["max_angle_W1_vs_true_deg", "max_angle_W2_vs_true_deg", "max_angle_W1_init_vs_true_deg", "max_angle_W2_init_vs_true_deg",
        "sigma2_final", "iteration_num", "total_time"]
a["ell_final_num"] = pd.to_numeric(a["ell_final"].astype(str).str.split(";").str[0], errors="coerce")
a["converged_b"] = a["converged"].astype(str) == "True"
ga = a.groupby(["folder", "kernel_method", "J", "missing_rate", "init_method"])
tab_a = ga[keep+["ell_final_num"]].mean().round(4)
tab_a["n"] = ga.size(); tab_a["converged_frac"] = ga["converged_b"].mean().round(3); tab_a["iter_max"] = ga["iteration_num"].max()
tab_a.reset_index().to_csv(OUT/"s4_0a_initializer_comparison_sec3_4.csv", index=False)
# paired: random vs algo1/algo2 final-solution agreement per seed
piv = a.pivot_table(index=["folder", "kernel_method", "J", "missing_rate", "seed"], columns="init_method",
                    values=["max_angle_W1_vs_true_deg", "sigma2_final", "ell_final_num", "iteration_num"])
agree = []
for (folder, k, J, r), g in piv.groupby(level=[0, 1, 2, 3]):
    d = dict(folder=folder, kernel=k, J=J, rate=r, n=len(g))
    for init in ("algo1", "algo2_cs"):
        if ("sigma2_final", init) in g and ("sigma2_final", "random") in g:
            d[f"abs_diff_sigma2_{init}_vs_random_max"] = float((g[("sigma2_final", init)]-g[("sigma2_final", "random")]).abs().max())
            d[f"abs_diff_ell_{init}_vs_random_max"] = float((g[("ell_final_num", init)]-g[("ell_final_num", "random")]).abs().max())
            d[f"abs_diff_angleW1_{init}_vs_random_max"] = float((g[("max_angle_W1_vs_true_deg", init)]-g[("max_angle_W1_vs_true_deg", "random")]).abs().max())
            d[f"iter_ratio_random_over_{init}_median"] = float((g[("iteration_num", "random")]/g[("iteration_num", init)]).median())
    agree.append(d)
pd.DataFrame(agree).to_csv(OUT/"s4_0a_random_vs_structured_agreement.csv", index=False)

# ---- S4-1 stopping rules from traces
st = []
for lab, pat in (("0_3", "metrics_20260928_full_grid/hppca/gp_rbf_single_ell_J*_r0.[135]_sd*/*_trace.csv"),
                 ("0_5", "irregular_20260929_section3_2/window_rbf_*_r0.[135]_*/hppca/*_trace.csv")):
    for f in glob.glob(str(R/pat)):
        t = pd.read_csv(f)
        J = int(re.search(r"_J(\d+)_", f)[1]); r = float(re.search(r"_r(0\.\d)_", f)[1])
        fin = t.iloc[-1]; ll = t.observed_loglikelihood.values; it = t.iteration.values
        rel = np.r_[np.nan, np.abs(np.diff(ll))/np.diff(it)/np.abs(ll[1:])]   # per-iteration relative loglik change
        rec = dict(batch=lab, J=J, rate=r, final_iter=int(fin.iteration), final_legacy=float(fin.legacy_max_change),
                   final_rel_loglik_per_iter=float(rel[-1]))
        for name, crit, tols in (("legacy", t.legacy_max_change.values, (1e-2, 1e-3)), ("loglik", rel, (1e-6, 1e-8, 1e-10))):
            for tol in tols:
                ok = np.where((it >= 100) & (crit < tol))[0]
                k = ok[0] if len(ok) else len(t)-1
                rec[f"{name}_{tol:g}_reached"] = bool(len(ok))
                rec[f"{name}_{tol:g}_iter"] = int(it[k])
                rec[f"{name}_{tol:g}_loglik_gap"] = float(ll[-1]-ll[k])
                rec[f"{name}_{tol:g}_sigma2_relgap"] = float(abs(t.sigma2.iloc[k]-fin.sigma2)/fin.sigma2)
                rec[f"{name}_{tol:g}_ell_relgap"] = float(abs(t.ell.iloc[k]-fin.ell)/fin.ell)
        last = t.iloc[-1]
        comp = {"A": last.covariance1_relative_frobenius, "B": last.covariance2_relative_frobenius}
        rec["final_A_relchange"], rec["final_B_relchange"] = comp["A"], comp["B"]
        rec["final_sigma2_relchange"] = float(abs(t.sigma2.iloc[-1]-t.sigma2.iloc[-2])/t.sigma2.iloc[-1]/max(it[-1]-it[-2], 1))
        rec["final_ell_relchange"] = float(abs(t.ell.iloc[-1]-t.ell.iloc[-2])/t.ell.iloc[-1]/max(it[-1]-it[-2], 1))
        rec["slowest_component"] = max({"A": comp["A"], "B": comp["B"], "sigma2": rec["final_sigma2_relchange"], "ell": rec["final_ell_relchange"]}.items(), key=lambda kv: kv[1])[0]
        st.append(rec)
st = pd.DataFrame(st)
st.to_csv(OUT/"s4_1_stopping_rules_per_fit.csv.gz", index=False)
pd.crosstab([st.batch, st.J], st.slowest_component).to_csv(OUT/"s4_1_slowest_component_counts.csv")
num = st.drop(columns=["slowest_component"])
summ = num.groupby(["batch", "J", "rate"]).agg(["median", "max"]).round(8)
summ.columns = [f"{a}_{b}" for a, b in summ.columns]
summ.insert(0, "n", num.groupby(["batch", "J", "rate"]).size())
summ.reset_index().to_csv(OUT/"s4_1_stopping_rules_summary.csv", index=False)
print("S4-0a", tab_a.shape, "S4-1 fits", len(st))
