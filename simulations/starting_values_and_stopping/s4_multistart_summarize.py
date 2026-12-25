"""Web Appendix E.12, "Log-likelihood across starting values": summary of the `s4` multi-start experiment.

For each of the 60 data sets (cells reg_J5, reg_J10, irr_J5; seeds 1-20) the 12 fits are Initializer 1 (the archived
Section 3.1 / Section 3.2 fit, read through HPPCA_REFERENCE_DIR), Initializer 2 and 10 random starts (the `s4`
output). Within each data set the best start is the one with the largest final observed-data log-likelihood, and
the script reports
  - the number of fits and how many converged;
  - the largest principal angle between the random starting loadings and the true loadings (range, median);
  - the largest log-likelihood gap to the best start, absolute and relative to |best log-likelihood|;
  - the largest difference in the final largest principal angle of W1 to the truth, and the largest principal
    angle between the final W1 of any start and of the best start;
  - the largest relative Frobenius difference in A = W1 W1' and B = W2 W2' to the best start, and the largest
    difference in the relative error of A to the truth (A_relative_frobenius_error), to the best start and as the
    range over the 12 starts;
  - the largest absolute and relative differences in ell and sigma2 to the best start;
  - per cell and initializer, the ratio of the mean number of EM iterations (and of the EM time) of the 10 random
    starts to that of the initializer, as the median over data sets and as the ratio of the cell means.
Reads saved results only.

usage: HPPCA_REFERENCE_DIR=<results root> python s4_multistart_summarize.py OUTDIR S4DIR [S4DIR ...]
       (S4DIR: the `s4` folder of run_experiment.py, <out>/s4; several folders are merged, e.g. a pilot run)
"""
import sys as _sys; from pathlib import Path as _P; _sys.path.insert(0, str(_P(__file__).resolve().parents[1]))   # simulations/ (_paths.py)
from _paths import reference_dir
import csv, glob, json, statistics, sys
from pathlib import Path
import numpy as np

if len(sys.argv) < 3:
    sys.exit(__doc__)
OUT = Path(sys.argv[1]); S4 = [Path(x) for x in sys.argv[2:]]
REF = reference_dir()
if REF is None:
    sys.exit("set HPPCA_REFERENCE_DIR to the results root that holds the Initializer-1 fits "
             "(metrics_20260928_full_grid/hppca and irregular_20260929_section3_2)")
OUT.mkdir(parents=True, exist_ok=True)
CELLS = {"reg_J5": (5, 2), "reg_J10": (10, 4), "irr_J5": (5, 2)}


def one(pattern):
    f = sorted(glob.glob(pattern))
    if len(f) != 1:
        sys.exit(f"expected one file for {pattern}, found {len(f)}")
    return f[0]


def read_fit(results_csv, params_npz):
    with open(results_csv) as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 1, results_csv
    r = rows[0]
    z = np.load(params_npz, allow_pickle=False)
    return dict(A_err=float(r["A_relative_frobenius_error"]), converged=r["converged"] in ("True", "true", "1"), iterations=int(float(r["iteration_num"])),
                em_seconds=float(r["em_seconds"]), loglik=float(r["loglik_final"]),
                angle_W1=float(r["max_angle_W1_vs_true_deg"]), init_angle_W1=float(r["max_angle_W1_init_vs_true_deg"]),
                init_angle_W2=float(r["max_angle_W2_init_vs_true_deg"]),
                W1=z["W1"], W2=z["W2"], sigma2=float(z["sigma2"]), ell=float(np.ravel(z["ell"])[0]))


def algo1(cell, seed):
    J, d = CELLS[cell]
    if cell.startswith("reg"):
        base = REF/"metrics_20260928_full_grid"/"hppca"/f"gp_rbf_single_ell_J{J}_d{d}_r0.3_sd{seed}"
        stem = one(str(base/"GP_init_algo1_*_results.csv"))[:-len("_results.csv")]
    else:
        base = Path(one(str(REF/"irregular_20260929_section3_2"/f"window_rbf_n1000_J5_p50_d2x2_r0.3_h4_sd{seed}_*")))/"hppca"
        stem = one(str(base/"GP_init_algo1_*_results.csv"))[:-len("_results.csv")]
    return read_fit(stem+"_results.csv", stem+"_fit.npz")


def max_angle_deg(U, V):
    qu, _ = np.linalg.qr(U); qv, _ = np.linalg.qr(V)
    s = np.clip(np.linalg.svd(qu.T@qv, compute_uv=False), -1, 1)
    return float(np.degrees(np.arccos(s.min())))


def rel_fro(X, Y):
    return float(np.linalg.norm(X-Y)/np.linalg.norm(Y))


fits = {}   # (cell, seed) -> {start label: fit}
for root in S4:
    for res in glob.glob(str(root/"*"/"sd*"/"*"/"*_results.csv")):
        p = Path(res); label = p.parent.name; seed = int(p.parent.parent.name[2:]); cell = p.parent.parent.parent.name
        if cell not in CELLS:
            continue
        key = (cell, seed)
        if label in fits.get(key, {}):
            sys.exit(f"duplicate fit {cell} sd{seed} {label}")
        fits.setdefault(key, {})[label] = read_fit(res, res[:-len("_results.csv")]+"_params.npz")
for key in fits:
    a1 = algo1(*key)
    if a1["W1"].shape == next(iter(fits[key].values()))["W1"].shape:
        fits[key]["init1"] = a1
    else:   # e.g. a small-scale (HPPCA_SMALL=1) run against the full-size reference fits
        print(f"NOTE {key[0]} sd{key[1]}: the Initializer-1 reference fit has another size; left out")

rows = []
for (cell, seed), f in sorted(fits.items()):
    best = max(f, key=lambda k: f[k]["loglik"]); b = f[best]
    for lab, x in sorted(f.items()):
        rows.append(dict(cell=cell, seed=seed, start=lab, best_start=best, converged=x["converged"], iterations=x["iterations"],
                         em_seconds=x["em_seconds"], loglik=x["loglik"], loglik_gap=b["loglik"]-x["loglik"],
                         loglik_gap_rel=(b["loglik"]-x["loglik"])/abs(b["loglik"]),
                         init_angle_W1=x["init_angle_W1"], init_angle_W2=x["init_angle_W2"], final_angle_W1=x["angle_W1"],
                         final_angle_W1_diff=abs(x["angle_W1"]-b["angle_W1"]), angle_W1_to_best=max_angle_deg(x["W1"], b["W1"]),
                         A_rel_diff=rel_fro(x["W1"]@x["W1"].T, b["W1"]@b["W1"].T), B_rel_diff=rel_fro(x["W2"]@x["W2"].T, b["W2"]@b["W2"].T),
                         A_err=x["A_err"], A_err_diff=abs(x["A_err"]-b["A_err"]), ell_abs_diff=abs(x["ell"]-b["ell"]), sigma2_abs_diff=abs(x["sigma2"]-b["sigma2"]),
                         ell_rel_diff=abs(x["ell"]-b["ell"])/b["ell"], sigma2_rel_diff=abs(x["sigma2"]-b["sigma2"])/b["sigma2"]))
with open(OUT/"s4_multistart_per_fit.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

rnd = [r for r in rows if r["start"].startswith("random")]
summary = dict(
    data_sets=len(fits), starts_per_data_set=sorted({len(f) for f in fits.values()}), fits=len(rows),
    converged=sum(r["converged"] for r in rows),
    random_init_angle_W1_min=min(r["init_angle_W1"] for r in rnd), random_init_angle_W1_max=max(r["init_angle_W1"] for r in rnd),
    random_init_angle_W1_median=statistics.median(r["init_angle_W1"] for r in rnd),
    random_init_angle_W2_min=min(r["init_angle_W2"] for r in rnd), random_init_angle_W2_max=max(r["init_angle_W2"] for r in rnd),
    random_init_angle_W2_median=statistics.median(r["init_angle_W2"] for r in rnd),
    random_init_angle_max_W1_W2_min=min(max(r["init_angle_W1"], r["init_angle_W2"]) for r in rnd),
    random_init_angle_max_W1_W2_median=statistics.median(max(r["init_angle_W1"], r["init_angle_W2"]) for r in rnd),
    max_loglik_gap=max(r["loglik_gap"] for r in rows), max_loglik_gap_rel=max(r["loglik_gap_rel"] for r in rows),
    max_final_angle_W1_diff_deg=max(r["final_angle_W1_diff"] for r in rows),
    max_angle_W1_to_best_deg=max(r["angle_W1_to_best"] for r in rows),
    max_A_rel_diff=max(r["A_rel_diff"] for r in rows), max_B_rel_diff=max(r["B_rel_diff"] for r in rows),
    max_A_err_diff=max(r["A_err_diff"] for r in rows),
    max_A_err_range=max(max(r["A_err"] for r in rows if (r["cell"], r["seed"]) == k)-min(r["A_err"] for r in rows if (r["cell"], r["seed"]) == k) for k in fits),
    max_ell_abs_diff=max(r["ell_abs_diff"] for r in rows), max_sigma2_abs_diff=max(r["sigma2_abs_diff"] for r in rows),
    max_ell_rel_diff=max(r["ell_rel_diff"] for r in rows), max_sigma2_rel_diff=max(r["sigma2_rel_diff"] for r in rows),
    ratios={})
for cell in CELLS:
    sel = [r for r in rows if r["cell"] == cell]
    if not sel:
        continue
    m = lambda rs, lab, k: statistics.mean(r[k] for r in rs if (r["start"].startswith("random") if lab == "random" else r["start"] == lab))
    per_set = lambda lab, k: statistics.median(m([r for r in sel if r["seed"] == sd], "random", k)/m([r for r in sel if r["seed"] == sd], lab, k)
                                              for sd in sorted({r["seed"] for r in sel}))
    labs = [lab for lab in ("init1", "init2") if all(any(r["start"] == lab for r in sel if r["seed"] == sd) for sd in {r["seed"] for r in sel})]
    summary["ratios"][cell] = {**{f"random_over_{lab}_{k}_median_over_data_sets": per_set(lab, k) for lab in labs for k in ("iterations", "em_seconds")},
                               **{f"random_over_{lab}_{k}_ratio_of_means": m(sel, "random", k)/m(sel, lab, k) for lab in labs for k in ("iterations", "em_seconds")}}
(OUT/"s4_multistart_summary.json").write_text(json.dumps(summary, indent=1))
print(json.dumps(summary, indent=1))
