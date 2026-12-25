"""Web Figure 3 (Web Appendix E.1): calibration of the C2 and M1 masks for Matern-5/2 data.
Copy of s2_missingness_calibrate.py with the latent GP generated from the Matern-5/2 kernel (ell=10) and only
mechanisms C2 and M1. Same calibration seeds, q, gamma and bisection.

S2 calibration: intercepts (alpha) / constant hazard (h) so that the expected total item-missing
rate equals the target, for each (J, rate, mechanism). Uses the shared mask module, so the rules are
exactly the production rules. Calibration data: 20 datasets per J from the same HPPCA model
(regular visits, RBF ell=10, sigma2=.25, n=1000, p=50; J5 d1=d2=2, J10 d1=d2=4), generated with
seeds 900001-900020 (disjoint from production seeds 1-100). Common random numbers per dataset make
the realized rate monotone in the parameter, solved by bisection. Writes calibration.json + csv.

usage: python matern_fig1_calibrate.py OUTDIR [--rates .3 .5] [--q .1] [--gamma .5]
"""
import sys as _sys; from pathlib import Path as _P; _sys.path.insert(0, str(_P(__file__).resolve().parents[1]))   # simulations/ (_paths.py)
import argparse, importlib.util, json
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("s2m", HERE/"s2_missingness_masks.py")
s2m = importlib.util.module_from_spec(spec); spec.loader.exec_module(s2m)

ap = argparse.ArgumentParser()
ap.add_argument("out", type=Path)
ap.add_argument("--rates", type=float, nargs="+", default=[.3, .5])
ap.add_argument("--q", type=float, default=.1)
ap.add_argument("--gamma", type=float, default=.5)
a = ap.parse_args()
a.out.mkdir(parents=True, exist_ok=True)
from _paths import N, P
SIG2, ELL = .25, 10.
DESIGNS = {5: 2, 10: 4}
CAL_SEEDS = range(900001, 900021)


def generate(J, d, seed):
    rng = np.random.default_rng(seed)
    t = np.linspace(10, 10*J, J)
    r_ = np.abs(t[:, None]-t[None, :])
    K = (1+np.sqrt(5)*r_/ELL+5*r_**2/(3*ELL**2))*np.exp(-np.sqrt(5)*r_/ELL) + 1e-10*np.eye(J)
    L = np.linalg.cholesky(K)
    Z1 = rng.standard_normal((N, d))
    Z2 = np.einsum("jk,nkr->njr", L, rng.standard_normal((N, J, d)))
    W1, W2 = rng.standard_normal((P, d)), rng.standard_normal((P, d))
    Y = (Z1 @ W1.T)[:, None, :] + Z2 @ W2.T + np.sqrt(SIG2)*rng.standard_normal((N, J, P))
    return Y, s2m.truth_quantities(W1, W2, Z1, SIG2), s2m.uniforms(np.random.default_rng(seed+10**7), Y.shape)


def rate(data, mech, par):
    return np.mean([1-s2m.make_mask(Y, tq, U, mech, par, a.q, a.gamma)[0].mean() for Y, tq, U in data])


def solve(data, mech, target):
    lo, hi = (1e-9, 1-1e-9) if mech == "C2" else (-15., 15.)
    for _ in range(60):
        mid = .5*(lo+hi)
        lo, hi = (mid, hi) if rate(data, mech, mid) < target else (lo, mid)
    return .5*(lo+hi)


rows, cal = [], {}
for J, d in DESIGNS.items():
    data = [generate(J, d, s) for s in CAL_SEEDS]
    for r in a.rates:
        if s2m.MECHANISMS and a.q >= r:
            raise SystemExit(f"q={a.q} must be < rate {r} for dropout mechanisms")
        for mech in ("C2", "M1"):
            par = solve(data, mech, r)
            desc = pd.DataFrame([s2m.describe(Y, *s2m.make_mask(Y, tq, U, mech, par, a.q, a.gamma), tq) for Y, tq, U in data])
            row = dict(J=J, d1=d, d2=d, rate=r, mechanism=mech, name=s2m.LONG_NAMES[mech],
                       param_name="h" if mech == "C2" else "alpha", param=par, q=(np.nan if mech == "M3" else a.q),
                       gamma=(0. if mech == "C2" else a.gamma))
            for c in desc.columns:
                row[c+"_mean"], row[c+"_sd"] = desc[c].mean(), desc[c].std()
            rows.append(row)
            cal[f"J{J}_r{r}_{mech}"] = dict(param=par, q=a.q, gamma=a.gamma)
            print(J, r, mech, round(par, 5), round(row["realized_total_missing_mean"], 4), flush=True)
pd.DataFrame(rows).to_csv(a.out/"calibration.csv", index=False)
json.dump(dict(settings=dict(kernel="matern52", n=N, p=P, sigma2=SIG2, ell=ELL, designs=DESIGNS, q=a.q, gamma=a.gamma,
                             rates=a.rates, cal_seeds=[CAL_SEEDS[0], CAL_SEEDS[-1]]), params=cal),
          open(a.out/"calibration.json", "w"), indent=1)
print("wrote", a.out)
