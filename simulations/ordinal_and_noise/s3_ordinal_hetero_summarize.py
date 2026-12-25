"""S3 summary (read-only): per-cell means with MC SE, seed-paired differences vs the continuous 0_3 fit,
completeness, figures. S3a metrics come from s3_metrics.csv (correlation-scale truth D^-1 W); the 0_3
control is compared on its own (raw) truth. Z canonical correlations for the control were computed in
each S3 task from 0_3's saved parameters (c1_cca_* columns).
usage: python s3_ordinal_hetero_summarize.py OUTDIR
"""
import sys as _sys; from pathlib import Path as _P; _sys.path.insert(0, str(_P(__file__).resolve().parents[1]))   # simulations/ (_paths.py)
from _paths import DRIVER, SIM, SRC, N, P, ITER, SMALL, reference_dir, add_src_to_pythonpath
import glob, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUN = Path(sys.argv[1])                      # output root of s3_ordinal_hetero_case.py
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else RUN/"summary"; (OUT/"figures").mkdir(parents=True, exist_ok=True)
C03 = reference_dir("metrics_20260928_full_grid/hppca")   # continuous control (the Section 3.1 fits)
SC = ["S3a_sym", "S3a_asym", "S3b"]               # the three scenarios of Web Table 2
d = pd.concat([pd.read_csv(f) for f in glob.glob(str(RUN/"*/*/s3_metrics.csv"))], ignore_index=True)
d = d[d.scenario.isin(SC)].reset_index(drop=True)  # ignore folders of other (older) scenarios
c = []
for f in (glob.glob(str(C03/"gp_rbf_single_ell_J*_r0.[135]_sd*/*_results.csv")) if C03 else []):
    x = pd.read_csv(f).iloc[0]
    c.append(dict(J=int(x.J), rate=float(x.missing_rate), seed=int(x.seed), max_angle_W1=x.max_angle_W1_vs_true_deg,
                  max_angle_W2=x.max_angle_W2_vs_true_deg, A_rel_err=x.A_relative_frobenius_error,
                  B_rel_err=x.B_relative_frobenius_error, ell_rel_bias=float(str(x.ell_final).split(";")[0])/10-1,
                  sigma2_hat=x.sigma2_final, mse_missing=x.mse_missing_hppca, iteration_num=x.iteration_num))
if not c or "c1_cca_Z1_mean" not in d:   # no control fits for these cells: cell means only, no paired differences
    print("no matching control fits under HPPCA_REFERENCE_DIR: paired differences are left out")
    c = pd.DataFrame({"J": pd.Series(dtype=int), "rate": pd.Series(dtype=float), "seed": pd.Series(dtype=int)})
    d = d.assign(c1_cca_Z1_mean=np.nan, c1_cca_Z2_mean=np.nan)
else:
    c = pd.DataFrame(c)
cca = d.groupby(["J", "rate", "seed"])[["c1_cca_Z1_mean", "c1_cca_Z2_mean"]].first().reset_index()
c = c.merge(cca, on=["J", "rate", "seed"], how="left").rename(columns={"c1_cca_Z1_mean": "cca_Z1_mean", "c1_cca_Z2_mean": "cca_Z2_mean"})
c["scenario"] = "C0_3"
allr = pd.concat([c, d], ignore_index=True)
PARAM = ["max_angle_W1", "max_angle_W2", "A_rel_err", "B_rel_err", "ell_rel_bias", "between_share_diff", "cca_Z1_mean", "cca_Z2_mean", "sigma2_hat"]
IMP = ["mse_missing", "mse_missing_noise_low", "mse_missing_noise_mid", "mse_missing_noise_high", "mae_hppca", "acc_hppca",
       "mae_item_mode", "acc_item_mode", "mae_item_mean", "acc_item_mean", "mean_abs_level_freq_minus_target",
       "max_abs_level_freq_minus_target", "iteration_num"]
MET = [m for m in PARAM+IMP if m in allr]
comp = d.groupby(["scenario", "J", "rate"]).agg(n=("seed", "size"), completed=("status", lambda s: (s == "completed").sum()),
                                              converged=("converged", lambda s: (s.astype(str) == "True").sum()),
                                              max_iter=("iteration_num", "max")).reset_index()
comp.to_csv(OUT/"completeness.csv", index=False)
g = allr.groupby(["scenario", "J", "rate"])
cell = pd.concat({"mean": g[MET].mean(), "se": g[MET].std()/np.sqrt(g[MET].count())}, axis=1)
cell.columns = [f"{m}_{s}" for s, m in cell.columns]
cell = cell.reset_index(); cell.insert(3, "n", g.size().values)
cell.to_csv(OUT/"cell_means.csv", index=False)
rows = []
B = c.set_index(["J", "rate", "seed"])
for sc in SC:
    A = d[d.scenario == sc].set_index(["J", "rate", "seed"])
    for m in ["max_angle_W1", "max_angle_W2", "A_rel_err", "B_rel_err", "ell_rel_bias", "cca_Z1_mean", "cca_Z2_mean", "sigma2_hat", "mse_missing", "iteration_num"]:
        if m not in A or m not in B or A[m].isna().all():
            continue
        dd = (A[m]-B[m]).dropna()
        for (J, r), x in dd.groupby(level=["J", "rate"]):
            se = x.std()/np.sqrt(len(x))
            rows.append(dict(scenario=sc, metric=m, J=J, rate=r, n_pairs=len(x), diff=x.mean(), se=se,
                             ci_lo=x.mean()-1.96*se, ci_hi=x.mean()+1.96*se, control_mean=B[m].xs((J, r), level=["J", "rate"]).mean(),
                             scenario_mean=A[m].xs((J, r), level=["J", "rate"]).mean()))
paired = pd.DataFrame(rows, columns=None if rows else ["scenario", "metric", "J", "rate", "n_pairs", "diff", "se", "ci_lo", "ci_hi", "control_mean", "scenario_mean"]); paired.to_csv(OUT/"paired_differences_vs_0_3.csv", index=False)
# figure
INK2, GRID = "#52514e", "#e4e3df"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "axes.axisbelow": True, "axes.edgecolor": INK2, "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb",
                     "savefig.facecolor": "#fcfcfb"})
COL = {"S3a_sym": "#2a78d6", "S3a_asym": "#eb6834", "S3b": "#1baf7a"}
LAB = {"S3a_sym": "ordinal, symmetric", "S3a_asym": "ordinal, zero-inflated", "S3b": "item-specific residual variances"}
CELLS = [(5, .1), (5, .3), (5, .5), (10, .1), (10, .3), (10, .5)]
mets = [("max_angle_W1", "max angle W1 (deg)"), ("max_angle_W2", "max angle W2 (deg)"), ("A_rel_err", "A rel. error*"),
        ("B_rel_err", "B rel. error*"), ("cca_Z1_mean", "canon. corr. Z1"), ("cca_Z2_mean", "canon. corr. Z2")]
fig, axes = plt.subplots(1, len(mets), figsize=(2.5*len(mets), 4.2), sharey=True)
for ax, (m, t) in zip(axes, mets):
    for k, (J, r) in enumerate(CELLS):
        for i, sc in enumerate(SC):
            x = paired[(paired.metric == m) & (paired.scenario == sc) & (paired.J == J) & (paired.rate == r)]
            if len(x):
                x = x.iloc[0]
                ax.errorbar(x["diff"], k*5+i, xerr=1.96*x.se, fmt="o", color=COL[sc], ms=3.5, capsize=2, lw=1.3)
    ax.axvline(0, color=INK2, lw=.8); ax.set_title(t, fontsize=9, loc="left")
    ax.set_yticks([k*5+1.5 for k in range(len(CELLS))], [f"J={J}, π={r}" for J, r in CELLS]); ax.invert_yaxis()
fig.legend(handles=[plt.Line2D([], [], marker="o", ls="", color=COL[s], label=LAB[s]) for s in SC], loc="lower center", ncol=3, frameon=False, fontsize=8)
fig.suptitle("S3: structure recovery, seed-paired difference vs continuous 0_3 fit (mean ± 95% CI, 100 seeds)", x=.01, ha="left", fontsize=10)
fig.text(.01, .085, "* ordinal: A, B on the latent correlation scale (D⁻¹AD⁻¹, D⁻¹BD⁻¹); 0_3 on its raw scale", fontsize=7, color=INK2)
fig.tight_layout(rect=(0, .1, 1, .93)); fig.savefig(OUT/"figures"/"fig_s3_structure_paired.png", dpi=200); plt.close(fig)
print(comp.to_string(index=False)); print("paired rows", len(paired))
