"""Main Table 1 and Web Table 1 (Web Appendix E.3), step 2 summary by scenario and target.

usage: python coverage_step2_summarize.py COVERAGE_DIR   (the folder that holds step2/coverage2_*.json;
       run_experiment.py cov2 writes <out>/coverage/step2). Bias, SD, mean SEs and coverage by scenario
(gauss, mix, mar, mnar_lat, mnar_self) and target (sigma2, ell, pi_B, trA, trB). Writes step2_summary.csv,
step2_per_rep.csv and step2_paired.csv in COVERAGE_DIR and prints the table."""
import glob, json, sys
from pathlib import Path
import numpy as np, pandas as pd

D = Path(sys.argv[1])
rows, meta = [], []
for f in sorted(glob.glob(str(D/"step2/coverage2_*.json"))):
    r = json.load(open(f))
    meta.append(dict(scenario=r["scenario"], rep=r["rep"], converged=bool(r["fit"].get("converged")), iters=r["fit"].get("iteration_num"),
                     eig=r["HinvJ_eig_mean"], missing_rate=r.get("missing_rate"), fit_min=r["fit_seconds"]/60, se_min=r["se_seconds"]/60, score=r["score_norm_projected"]))
    for k, nm in enumerate(r["names"]):
        rows.append(dict(scenario=r["scenario"], rep=r["rep"], target=nm, truth=r["truth"][k], est=r["t_hat"][k],
                         se_s=r["se_sandwich"][k], se_i=r["se_invinfo"][k], converged=bool(r["fit"].get("converged"))))
d, m = pd.DataFrame(rows), pd.DataFrame(meta)
d.to_csv(D/"step2_per_rep.csv", index=False)
rng = np.random.default_rng(1)
out = []
for (sc, tg), g in d.groupby(["scenario", "target"], sort=False):
    e, t, ss, si = g.est.values, g.truth.values, g.se_s.values, g.se_i.values
    M = len(g); err = e-t; sd = err.std(ddof=1)
    rec = dict(scenario=sc, target=tg, M=M, truth=t[0], bias=err.mean(), bias_t=err.mean()/(sd/np.sqrt(M)), emp_sd=sd, bias_over_sd=err.mean()/sd)
    for lab, se in (("sandwich", ss), ("invinfo", si)):
        z = err/se
        rms = np.sqrt((se**2).mean())
        idx = rng.integers(0, M, (5000, M))
        bs = err[idx].std(axis=1, ddof=1)/np.sqrt((se[idx]**2).mean(axis=1))
        rec.update({f"rms_se_{lab}": rms, f"sd_over_se_{lab}": sd/rms, f"sd_over_se_{lab}_ci": f"{np.percentile(bs, 2.5):.3f}-{np.percentile(bs, 97.5):.3f}",
                    f"cover_{lab}": np.mean(np.abs(z) <= 1.96), f"z_mean_{lab}": z.mean(), f"z_sd_{lab}": z.std(ddof=1)})
        if tg != "pi_B":
            rec[f"cover_log_{lab}"] = np.mean(np.abs(np.log(e/t))/(se/e) <= 1.96)
    rec["mcse_at_95"] = np.sqrt(.95*.05/M)
    out.append(rec)
tab = pd.DataFrame(out)
tab.to_csv(D/"step2_summary.csv", index=False)
pd.set_option("display.width", 250)
print(m.groupby("scenario").agg(n=("rep", "size"), conv=("converged", "mean"), iters_med=("iters", "median"), eig_mean=("eig", "mean"),
                                eig_min=("eig", "min"), eig_max=("eig", "max"), fit_min_med=("fit_min", "median"), se_min_med=("se_min", "median"),
                                score_max=("score", "max")).round(3).to_string())
print(tab.set_index(["scenario", "target"]).T.to_string())
# paired comparison of coverage with the gauss scenario (same rep = same G_i; mix and mar differ only in scaling / mask)
from scipy.stats import binomtest
d["cov_s"] = (d.est-d.truth).abs() <= 1.96*d.se_s
d["cov_i"] = (d.est-d.truth).abs() <= 1.96*d.se_i
pr = []
for ref, sc in [(r_, s_) for r_ in ("gauss", "mar") for s_ in d.scenario.unique() if s_ not in ("gauss", r_) and not (r_ == "mar" and s_ == "mix")]:
    for tg in d.target.unique():
        x = d[(d.scenario == ref) & (d.target == tg)].set_index("rep")
        y = d[(d.scenario == sc) & (d.target == tg)].set_index("rep")
        common = x.index.intersection(y.index)
        if len(common) == 0:
            continue
        for lab in ("cov_s", "cov_i"):
            a_, b_ = x.loc[common, lab].astype(int), y.loc[common, lab].astype(int)
            diff = b_-a_; n01, n10 = int((diff == 1).sum()), int((diff == -1).sum())
            p = binomtest(n01, n01+n10, .5).pvalue if n01+n10 else 1.
            sdr = y.loc[common, "est"].std(ddof=1)/x.loc[common, "est"].std(ddof=1)
            pr.append(dict(reference=ref, scenario=sc, target=tg, sd_ratio_vs_ref=sdr, se=("sandwich" if lab == "cov_s" else "invinfo"), pairs=len(common),
                           cover_ref=a_.mean(), cover_other=b_.mean(), diff=diff.mean(), se_diff=diff.std(ddof=1)/np.sqrt(len(common)),
                           only_other_covers=n01, only_ref_covers=n10, mcnemar_p=p))
if pr:
    pt = pd.DataFrame(pr); pt.to_csv(D/"step2_paired.csv", index=False)
    print(pt.round(4).to_string(index=False))
if "missing_rate" in m:
    print(m.groupby("scenario").missing_rate.describe().round(4).to_string())
