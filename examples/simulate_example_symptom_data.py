#!/usr/bin/env python3
"""Simulate a purely synthetic longitudinal symptom data set for checking the HPPCA pipeline.

The data are simulated from the HPPCA model with parameters set by hand. They are not calibrated
to any study: they contain no RECOVER records and no value estimated from RECOVER, and a fit to
them will not reproduce the numbers in the paper. The sizes below are round illustrative values.
They let the analysis pipeline be run end to end without access to the RECOVER data
(NHLBI BioData Catalyst).

Default size: 10,000 participants, 57 symptom-burden items in nine symptom systems (item labels
of Web Table 14), 1 to 16 visits per participant with the k-th visit in the k-th quarter-year of
0 to 4 years, five ordered categories per item coded 0 ("Not at all") to 4 ("Very much") with
zero-inflated category probabilities (40% to 80% at 0, by item), and about 30% of item responses
unrecorded.

Model (time in years since infection)
    Y*_ij = W1 z1_i + W2 z2_i(t_ij) + e_ij,   z1_i ~ N(0, I_d1),   e_ij ~ N(0, sigma2 I_p),
    each coordinate of z2_i(.) an independent Gaussian process with kernel exp(-h^2 / (2 ell^2)).
W1 and W2 have a block structure by symptom system. Y* is cut at item-specific thresholds into
0..4 so that the categories follow the zero-inflated Poisson shape of the ordinal simulation in
Web Appendix E.4 of the paper (Lambert 1992): P(0) from 0.4 to 0.8 across items, lambda = 1.5. Each
response is then unrecorded with a probability that depends on the item (higher for
the pain items) and on the visit (some visits miss many items); the overall rate is calibrated.

Outputs (in --out_dir)
    example_long.csv      subject_id, visit_time (years), 57 items standardized as in the
                          paper (recorded mean 0, SD 1); empty = unrecorded.
                          This is the input for hppca.fit_hppca.
    example_long_raw.csv  the same visits with the 0..4 codes.
    example_items.csv     item, system, mean and SD used for standardization.
    example_truth.npz     W1, W2, sigma2, ell, z1, the category probabilities and the seed.

Usage
    python examples/simulate_example_symptom_data.py              # default size, about 9e4 visits
    python examples/simulate_example_symptom_data.py --n 300 --out_dir examples/data_small

Fitting the default-size data set takes hours. For a quick check,
simulate --n 300 and fit with a small iteration limit:

    import pandas as pd
    from hppca import fit_hppca
    df = pd.read_csv("examples/data_small/example_long.csv")
    fit = fit_hppca(Y_obs=df, d1=2, d2=2, kernel_method="gp_rbf_single_ell", max_iter=200,
                    seed=1, subject_id_col="subject_id", visit_time_col="visit_time")

Requires numpy and pandas only.
"""
from __future__ import annotations

import argparse
import math
import time
from statistics import NormalDist
from pathlib import Path

import numpy as np
import pandas as pd

# Nine symptom systems and the 57 item labels of Web Table 14.
SYSTEMS = {
    "gastrointestinal": ["bloated", "constipation", "abdominal_pain", "diarrhea", "belly_symptoms",
                         "nausea", "reflux_heartburn", "vomiting"],
    "pain": ["pelvic_pain", "belly_pain", "back_pain", "chest_pain", "foot_pain", "headaches",
             "joint_pain", "mouth_pain", "muscle_pain", "soreness_after_activities", "skin_pain",
             "throat_pain"],
    "neurologic": ["faint_dizzy", "abnormal_movements", "brain_fog", "numbness_tingling_burning",
                   "seizures", "sleep_problems", "tremors"],
    "respiratory": ["chronic_cough", "shortness_of_breath", "wheezing"],
    "cardiovascular": ["palpitations", "swelling_of_legs"],
    "systemic": ["excessive_thirst", "fever_chills_sweats", "flushing", "fatigue",
                 "post_exertional_malaise", "feeling_hot_or_cold", "weakness_arms_legs", "cold_limbs"],
    "sensory": ["smell_taste_change", "hearing_loss", "sinus_problems", "smells_making_sick",
                "teeth_problems", "vision_problems"],
    "genitourinary": ["bladder_problems", "fertility_changes", "sex_changes"],
    "dermatologic": ["skin_color_change", "dry_eyes", "dry_mouth", "allergic_reactions", "hair_loss",
                     "hives", "itching", "skin_rash"],
}
T_MAX = 4.0           # years since infection
TARGET_MISSING = 0.30


def rbf(t, ell):
    h = t[:, None] - t[None, :]
    return np.exp(-h ** 2 / (2 * ell ** 2))


def loadings(gidx, names, d1, d2, rng):
    """Hand-set block loadings: persistent (W1) and time-varying (W2)."""
    p = len(gidx)
    pain_neuro = np.isin(gidx, [names.index("pain"), names.index("neurologic")])
    W1 = np.zeros((p, d1))
    W1[:, 0] = 0.45 + 0.10 * rng.standard_normal(p)
    if d1 > 1:
        W1[:, 1] = 0.30 * np.where(pain_neuro, 1.0, -0.5) + 0.08 * rng.standard_normal(p)
    for r in range(2, d1):
        W1[:, r] = 0.15 * rng.standard_normal(p)
    W2 = np.zeros((p, d2))
    W2[:, 0] = 0.65 + 0.12 * rng.standard_normal(p)
    if d2 > 1:
        gi = gidx == names.index("gastrointestinal")
        W2[:, 1] = 0.40 * np.where(gi, 1.0, np.where(pain_neuro, -0.6, 0.0)) + 0.08 * rng.standard_normal(p)
    for r in range(2, d2):
        W2[:, r] = 0.20 * rng.standard_normal(p)
    return W1, W2


def visit_times(rng):
    """1 to 16 visits; the k-th visit falls uniformly within the k-th quarter-year of [0, T_MAX]."""
    J = int(rng.integers(1, 17))
    t = 0.25 * np.arange(J) + rng.uniform(0.0, 0.25, J)
    return np.unique(np.round(t * 365.25) / 365.25)          # day resolution


def zip_probs(p, lam=1.5):
    """Category probabilities 0..4 with a zero-inflated Poisson shape (Lambert 1992), as in the
    ordinal simulation of Web Appendix E.4: P(0) evenly spaced over [0.4, 0.8] across items."""
    p0 = 0.4 + 0.4 * np.arange(p) / (p - 1)
    psi = (p0 - np.exp(-lam)) / (1 - np.exp(-lam))
    pc = np.stack([(1 - psi) * np.exp(-lam) * lam ** c / math.factorial(c) for c in (1, 2, 3)], 1)
    return np.column_stack([p0, pc, 1 - p0 - pc.sum(1)])


def calibrate_offset(item_eff, visit_eff, target):
    """Intercept c with mean expit(c + item + visit) equal to the target (bisection)."""
    lo, hi = -10.0, 10.0
    for _ in range(60):
        c = (lo + hi) / 2
        m = np.mean(1 / (1 + np.exp(-(c + visit_eff[:, None] + item_eff[None, :]))))
        lo, hi = (c, hi) if m < target else (lo, c)
    return (lo + hi) / 2


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n", type=int, default=10000, help="number of participants")
    ap.add_argument("--d1", type=int, default=2)
    ap.add_argument("--d2", type=int, default=2)
    ap.add_argument("--ell", type=float, default=0.25, help="RBF length-scale in years")
    ap.add_argument("--sigma2", type=float, default=0.5, help="error variance on the latent scale")
    ap.add_argument("--missing", type=float, default=TARGET_MISSING, help="overall share of unrecorded responses")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out_dir", default="examples/data")
    args = ap.parse_args(argv)
    t_start = time.time()
    rng = np.random.default_rng(args.seed)

    names = list(SYSTEMS)
    items = [f"{lab}_burden" for s in names for lab in SYSTEMS[s]]
    system = [s for s in names for _ in SYSTEMS[s]]
    gidx = np.array([names.index(s) for s in system])
    p = len(items)
    W1, W2 = loadings(gidx, names, args.d1, args.d2, rng)

    sid, tt, Ys, Z1 = [], [], [], []
    for i in range(args.n):
        t = visit_times(rng)
        J = len(t)
        z1 = rng.standard_normal(args.d1)
        L = np.linalg.cholesky(rbf(t, args.ell) + 1e-8 * np.eye(J))
        z2 = L @ rng.standard_normal((J, args.d2))
        Ys.append((W1 @ z1)[None, :] + z2 @ W2.T + np.sqrt(args.sigma2) * rng.standard_normal((J, p)))
        sid.append(np.full(J, i))
        tt.append(t)
        Z1.append(z1)
    sid, tt, Ystar = np.concatenate(sid), np.concatenate(tt), np.vstack(Ys)

    # Ordinal 0..4 with zero-inflated Poisson category probabilities: thresholds at the normal
    # quantiles of the cumulative probabilities, scaled by the marginal SD of each latent item.
    probs = zip_probs(p)
    s_k = np.sqrt((W1 ** 2).sum(1) + (W2 ** 2).sum(1) + args.sigma2)
    inv = np.vectorize(NormalDist().inv_cdf)
    cuts = s_k[:, None] * inv(np.cumsum(probs, 1)[:, :4])
    raw = (Ystar[:, :, None] > cuts[None]).sum(2).astype(float)

    # Unrecorded responses: item effect (pain items higher) plus a visit effect, calibrated.
    item_eff = 0.6 * rng.standard_normal(p) + np.where(gidx == names.index("pain"), 0.9, 0.0)
    visit_eff = 2.2 * rng.standard_normal(len(raw))
    c = calibrate_offset(item_eff, visit_eff, args.missing)
    prob = 1 / (1 + np.exp(-(c + visit_eff[:, None] + item_eff[None, :])))
    full = raw.copy()
    raw[rng.random(raw.shape) < prob] = np.nan
    empty = np.flatnonzero(np.isnan(raw).all(1))              # keep one item at every visit, so that
    pick = rng.integers(0, p, empty.size)                     # every participant and visit is retained
    raw[empty, pick] = full[empty, pick]

    mu = np.nanmean(raw, 0)
    sdv = np.nanstd(raw, 0)
    sdv[sdv == 0] = 1.0
    std = (raw - mu) / sdv

    od = Path(args.out_dir)
    od.mkdir(parents=True, exist_ok=True)
    head = pd.DataFrame({"subject_id": sid, "visit_time": np.round(tt, 6)})
    pd.concat([head, pd.DataFrame(std, columns=items)], axis=1).to_csv(
        od / "example_long.csv", index=False, float_format="%.5g")
    pd.concat([head, pd.DataFrame(raw, columns=items).astype("Int64")], axis=1).to_csv(
        od / "example_long_raw.csv", index=False)               # codes as integers, times kept
    pd.DataFrame({"item": items, "system": system, "mean": mu, "sd": sdv}).to_csv(
        od / "example_items.csv", index=False)
    np.savez_compressed(od / "example_truth.npz", W1=W1, W2=W2, sigma2=args.sigma2, ell=args.ell, probs=probs,
                        z1=np.array(Z1), seed=args.seed)

    J = pd.Series(sid).value_counts()
    miss = np.isnan(raw)
    obs = raw[~miss]
    print(f"participants {J.size}, visits {len(raw)}, visits per participant {J.min()}-{J.max()} "
          f"(median {J.median():g}), time {tt.min():.2f}-{tt.max():.2f} years")
    print(f"unrecorded responses {miss.mean():.3f}; visits with all items {np.mean(~miss.any(1)):.3f}; "
          f"by item {miss.mean(0).min():.2f}-{miss.mean(0).max():.2f}; responses at 0 {np.mean(obs == 0):.3f}")
    print(f"written to {od} in {time.time() - t_start:.0f} s")


if __name__ == "__main__":
    main()
