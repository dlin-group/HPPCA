"""Figure 1, Web Figures 1-3 (Web Appendix E.1): summary of the `s2` and `matern` experiments.

S2 summary (read-only): per-cell means with Monte Carlo SE, and seed-paired differences vs controls.

Comparisons (paired on J, rate, seed):  C2-C1 (pattern), M1-C2 (MAR), M2-C2 (MNAR-latent), M3-C1 (MNAR-self).
C1 = 0_3 item-MCAR HPPCA results (same complete data, seeds 1..100). 0_3 stores only the overall
missing-entry MSE (all C1 missing entries are scattered items), not signed bias or an oracle column.
usage: python s2_missingness_summarize.py RUNDIR [OUTDIR] [--kernel {rbf,matern52}] [--control-dir DIR]
  RUNDIR: <out>/s2 (or <out>/matern_fig1 with --kernel matern52); OUTDIR defaults to RUNDIR/summary.
  --kernel selects the item-MCAR control fits (gp_rbf_single_ell_* or gp_matern52_single_ell_*).
  --control-dir: folder of the Section 3.1 HPPCA fits; default $HPPCA_REFERENCE_DIR/metrics_20260928_full_grid/hppca.
"""
import sys as _sys; from pathlib import Path as _P; _sys.path.insert(0, str(_P(__file__).resolve().parents[1]))   # simulations/ (_paths.py)
from _paths import DRIVER, SIM, SRC, N, P, ITER, SMALL, reference_dir, add_src_to_pythonpath
import argparse, glob, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("run", type=Path)            # output root of s2_missingness_case.py / matern_fig1_case.py
ap.add_argument("out", type=Path, nargs="?")
ap.add_argument("--kernel", choices=["rbf", "matern52"], default="rbf")
ap.add_argument("--control-dir", type=Path, default=None)
args = ap.parse_args()
RUN = args.run
OUT = args.out if args.out else RUN/"summary"; (OUT/"figures").mkdir(parents=True, exist_ok=True)
C1DIR = args.control_dir or reference_dir("metrics_20260928_full_grid/hppca")   # item-MCAR control (the Section 3.1 fits)
KERNEL = {"rbf": "gp_rbf_single_ell", "matern52": "gp_matern52_single_ell"}[args.kernel]
s2 = pd.concat([pd.read_csv(f) for f in glob.glob(str(RUN/"*/*/s2_metrics.csv"))], ignore_index=True)
s2 = s2.rename(columns={"target_rate": "rate"})
s2["max_angle_W1"] = s2.max_angle_W1_vs_true_deg; s2["max_angle_W2"] = s2.max_angle_W2_vs_true_deg
c1 = []
for J, d in ((5, 2), (10, 4)):
    for r in (.3, .5):
        for f in (glob.glob(str(C1DIR/f"{KERNEL}_J{J}_d{d}_r{r}_sd*/*_results.csv")) if C1DIR else []):
            x = pd.read_csv(f).iloc[0]
            ell = float(str(x.ell_final).split(";")[0])
            c1.append(dict(mechanism="C1", J=J, rate=r, seed=int(x.seed), status=x.status, converged=x.converged,
                           iteration_num=x.iteration_num, A_relative_frobenius_error=x.A_relative_frobenius_error,
                           B_relative_frobenius_error=x.B_relative_frobenius_error, max_angle_W1=x.max_angle_W1_vs_true_deg,
                           max_angle_W2=x.max_angle_W2_vs_true_deg, sigma2_rel_bias=x.sigma2_final/.25-1, ell_rel_bias=ell/10-1,
                           mse_all_est=x.mse_missing_hppca, mse_item_est=x.mse_missing_hppca, realized_total_missing=x.missing_rate,
                           realized_whole_visit_missing=0., total_time=x.total_time))
c1 = pd.DataFrame(c1)
allr = pd.concat([c1, s2], ignore_index=True)
METRICS = ["max_angle_W1", "max_angle_W2", "A_relative_frobenius_error", "B_relative_frobenius_error", "sigma2_rel_bias",
           "ell_rel_bias", "mse_all_est", "mse_item_est", "mse_whole_visit_est", "bias_all_est", "bias_item_est",
           "bias_whole_visit_est", "mse_all_oracle", "mse_item_oracle", "mse_whole_visit_oracle", "bias_all_oracle",
           "bias_item_oracle", "bias_whole_visit_oracle", "realized_total_missing", "realized_whole_visit_missing",
           "realized_item_missing_in_attended", "frac_dropped", "mean_attended_visits",
           "severity_dropouts_minus_completers", "ymean_missing_minus_observed", "iteration_num"]
METRICS = [m for m in METRICS if m in allr]
# completeness
comp = allr.groupby(["mechanism", "J", "rate"]).agg(n=("seed", "size"), completed=("status", lambda s: (s == "completed").sum()),
                                                    converged=("converged", lambda s: (s.astype(str) == "True").sum()),
                                                    max_iter=("iteration_num", "max")).reset_index()
comp.to_csv(OUT/"completeness.csv", index=False)
# per-cell mean and MC SE
g = allr.groupby(["mechanism", "J", "rate"])
cell = pd.concat({"mean": g[METRICS].mean(), "se": g[METRICS].std()/np.sqrt(g[METRICS].count())}, axis=1)
cell.columns = [f"{m}_{s}" for s, m in cell.columns]
cell = cell.reset_index(); cell.insert(3, "n", g.size().values)
cell.to_csv(OUT/"cell_means.csv", index=False)
# paired differences
PAIRS = [("C2", "C1", "pattern: MCAR dropout vs item MCAR"), ("M1", "C2", "MAR dropout vs MCAR dropout"),
         ("M2", "C2", "MNAR-latent dropout vs MCAR dropout"), ("M3", "C1", "MNAR-self vs item MCAR")]
rows = []
for a, b, lab in PAIRS:
    A = allr[allr.mechanism == a].set_index(["J", "rate", "seed"]); B = allr[allr.mechanism == b].set_index(["J", "rate", "seed"])
    for m in METRICS:
        if m not in A or m not in B:
            continue
        dd = (A[m]-B[m]).dropna()
        for (J, r), x in dd.groupby(level=["J", "rate"]):
            if len(x) < 2:
                continue
            se = x.std()/np.sqrt(len(x))
            ref = B[m].xs((J, r), level=["J", "rate"]).mean()
            rows.append(dict(comparison=f"{a}-{b}", label=lab, metric=m, J=J, rate=r, n_pairs=len(x), diff=x.mean(), se=se,
                             ci_lo=x.mean()-1.96*se, ci_hi=x.mean()+1.96*se, control_mean=ref,
                             rel_diff=x.mean()/ref if ref not in (0, np.nan) and np.isfinite(ref) and abs(ref) > 1e-12 else np.nan))
paired = pd.DataFrame(rows)
paired.to_csv(OUT/"paired_differences.csv", index=False)

# figures
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "axes.axisbelow": True, "axes.edgecolor": INK2,
                     "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "savefig.facecolor": "#fcfcfb"})
COL = {"C2-C1": "#52514e", "M1-C2": "#2a78d6", "M2-C2": "#eb6834", "M3-C1": "#1baf7a"}
CELLS = [(5, .3), (5, .5), (10, .3), (10, .5)]


def forest(metrics, titles, fname, suptitle):
    fig, axes = plt.subplots(1, len(metrics), figsize=(2.6*len(metrics), 3.4), sharey=True)
    for ax, m, t in zip(np.atleast_1d(axes), metrics, titles):
        ylab = []
        for k, (J, r) in enumerate(CELLS):
            for i, (a, b, _) in enumerate(PAIRS):
                x = paired[(paired.metric == m) & (paired.comparison == f"{a}-{b}") & (paired.J == J) & (paired.rate == r)]
                y = k*5+i
                if len(x):
                    x = x.iloc[0]
                    ax.errorbar(x["diff"], y, xerr=1.96*x.se, fmt="o", color=COL[f"{a}-{b}"], ms=4, capsize=2, lw=1.5)
        ax.axvline(0, color=INK2, lw=.8)
        ax.set_title(t, fontsize=9, loc="left")
        ax.set_yticks([k*5+1.5 for k in range(len(CELLS))], [f"J={J}, π={r}" for J, r in CELLS])
        ax.invert_yaxis()
    h = [plt.Line2D([], [], marker="o", ls="", color=COL[f"{a}-{b}"], label=f"{a}−{b}") for a, b, _ in PAIRS]
    fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, fontsize=8)
    fig.suptitle(suptitle, x=.01, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, .08, 1, .93))
    fig.savefig(OUT/"figures"/fname, dpi=200); plt.close(fig)


forest(["max_angle_W1", "max_angle_W2", "A_relative_frobenius_error", "B_relative_frobenius_error", "sigma2_rel_bias", "ell_rel_bias"],
       ["max angle W1 (deg)", "max angle W2 (deg)", "A rel. error", "B rel. error", "σ² rel. bias", "ℓ rel. bias"],
       "fig_s2_parameters_paired.png", "S2: parameter recovery, seed-paired difference vs control (mean ± 95% CI, 100 seeds)")
forest(["mse_item_est", "mse_whole_visit_est", "bias_item_est", "bias_whole_visit_est"],
       ["MSE, scattered items", "MSE, missed visits", "signed bias, items", "signed bias, missed visits"],
       "fig_s2_imputation_paired.png", "S2: imputation, seed-paired difference vs control (mean ± 95% CI)")
print("rows", len(allr), "cells", len(cell), "paired", len(paired)); print(comp.to_string(index=False))
