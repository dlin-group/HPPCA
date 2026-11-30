"""LFM covariance fitting after the published mFACEs sparse covariance estimator.

This is a two-stage sparse-observation adaptation, not the authors' dense FLFM
program. The model and least-squares covariance criterion are from Li & Xiao
(2023), equations (1)--(3). mFACEs is called through its pinned R package.
Provenance, departures from FLFM, and validation are in LFM_mFACEs.md.
"""
from pathlib import Path
import json
import os
import shutil
import subprocess
import tempfile
import time

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve


HERE = Path(__file__).resolve().parent


def r_environment(r_library):
    env = os.environ.copy()
    if r_library:
        env["R_LIBS_USER"] = str(Path(r_library).resolve())
    return env


def check_lfm_environment(rscript, r_library):
    """Fail before fitting if a dependency/version is missing; record R versions."""
    result = subprocess.run(
        [rscript, "--vanilla", str(HERE / "mfaces_covariance.R"), "--versions", r_library or ""],
        env=r_environment(r_library), capture_output=True, text=True, check=False)
    if result.returncode:
        raise RuntimeError("LFM R dependency check failed: " + result.stderr.strip())
    return json.loads(result.stdout)


def normalize_times(y, survey_times):
    """Accept a common (J,) or subject-specific (n,J) visit schedule."""
    y = np.asarray(y, dtype=float)
    if y.ndim != 3 or y.shape[2] < 3 or np.isinf(y).any():
        raise ValueError("LFM expects (subjects,visits,outcomes), p>=3, with finite values or NaN")
    times = np.asarray(survey_times, dtype=float)
    if times.shape == (y.shape[1],):
        times = np.broadcast_to(times, y.shape[:2]).copy()
    if times.shape != y.shape[:2] or not np.isfinite(times).all():
        raise ValueError("survey_times must have shape (J,) or (n,J) and be finite")
    if np.any(np.diff(times, axis=1) <= 0):
        raise ValueError("Visit times must be strictly increasing within each subject")
    low, high = float(times.min()), float(times.max())
    if high <= low:
        raise ValueError("LFM needs a nondegenerate time domain")
    return (times-low)/(high-low), (low, high)


def estimate_sparse_covariance(y, times, target_times, *, work_prefix, rscript,
                               r_library, basis_size, search_length, time_domain):
    """Send ONLY observed responses to R; keep the R log and small diagnostics.

    Python-R exchange files live in node-local temporary storage ($TMPDIR when
    set, else /tmp) and are removed on success or error. No R model object
    or covariance bundle is written to the results directory.
    """
    started = time.perf_counter()
    work_prefix = Path(work_prefix)
    work_prefix.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="lfm_mfaces_") as scratch:
        scratch = Path(scratch)
        i, j, k = np.where(np.isfinite(y))
        pd.DataFrame(dict(subj=i+1, outcome=k+1, argvals=times[i, j], y=y[i, j, k])).to_csv(
            scratch/"observed.csv", index=False)
        config = dict(observations=str(scratch/"observed.csv"), times=target_times.tolist(),
                      p=y.shape[2], basis_size=basis_size, search_length=search_length,
                      r_library=r_library, time_domain=time_domain)
        (scratch/"config.json").write_text(json.dumps(config))
        log_path = Path(str(work_prefix)+"_R.log")
        with log_path.open("w") as log:
            result = subprocess.run([rscript, "--vanilla", str(HERE/"mfaces_covariance.R"),
                                     str(scratch/"config.json"), str(scratch)],
                                    env=r_environment(r_library), stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f"mFACEs R worker exited {result.returncode}; see {log_path}")
        read = lambda name: np.loadtxt(scratch/name, delimiter=",", ndmin=2)
        theta, basis, means = read("theta.csv"), read("basis.csv"), read("means.csv")
        noise = read("noise.csv").ravel()
        grid = read("grid.csv").ravel()
        basis_grid, means_grid = read("basis_grid.csv"), read("means_grid.csv")
        diagnostics = json.loads((scratch/"diagnostics.json").read_text())
        p, q = y.shape[2], basis.shape[1]
        if (theta.shape != (p*q, p*q) or means.shape != (len(target_times), p)
                or noise.shape != (p,) or not all(np.isfinite(a).all() for a in (theta, basis, means, noise))):
            raise ValueError("Invalid dimensions or nonfinite outputs from mFACEs")
        if np.any(noise <= 0):
            raise ValueError("Nonpositive mFACEs measurement-error variance")
        # Small JSON read by the result collectors; no .rds/.npz covariance copy.
        shutil.copy2(scratch/"diagnostics.json", str(work_prefix)+"_diagnostics.json")
    elapsed = time.perf_counter()-started
    # Outcome-major ordering in R: (outcome,basis,outcome,basis).
    blocks = theta.reshape(p, q, p, q).transpose(0, 2, 1, 3)
    return dict(blocks=blocks, basis=basis, means=means, noise=noise,
                grid=grid, basis_grid=basis_grid, means_grid=means_grid,
                diagnostics=diagnostics, elapsed_seconds=elapsed)


def psd_projection(matrix):
    """Frobenius projection onto the positive semidefinite cone."""
    val, vec = np.linalg.eigh((matrix+matrix.T)/2)
    return (vec*np.maximum(val, 0))@vec.T


def covariance_blocks(beta, shared, individual):
    p, q, _ = individual.shape
    cov = np.einsum("al,bl,lst->abst", beta, beta, shared, optimize=True)
    cov[np.arange(p), np.arange(p)] += individual
    return cov


def covariance_objective(blocks, beta, shared, individual):
    return float(np.sum((blocks-covariance_blocks(beta, shared, individual))**2))


def _beta_scores(blocks, shared, individual):
    # A_l[a,b] = <K_ab - 1(a=b) G_a, C_l>_F. Measurement noise was
    # already separated by mFACEs and must NOT be subtracted a second time.
    scores = np.einsum("abst,lst->lab", blocks, shared, optimize=True)
    idx = np.arange(len(individual))
    scores[:, idx, idx] -= np.einsum("ast,lst->la", individual, shared)
    return (scores+scores.transpose(0, 2, 1))/2


def _beta_cost_gradient(beta, scores):
    action = np.einsum("lab,bl->al", scores, beta, optimize=True)
    cost = -2*float(np.sum(beta*action))
    euclidean = -4*action
    cross = beta.T@euclidean
    tangent = euclidean-beta@((cross+cross.T)/2)
    return cost, tangent


def _update_beta(beta, scores, tolerance, max_steps=40):
    """Descent on beta.T beta=I using polar retraction and Armijo backtracking.

    The entire loading matrix is updated, including rotations within its column
    space. Simply optimizing each column orthogonal to all other fixed columns
    would miss those directions. This replaces the dense author-code update.
    """
    if beta.shape[1] == 0:
        return beta, 0.
    scale = max(float(np.linalg.norm(scores)), np.finfo(float).tiny)
    scores = scores/scale
    for _ in range(max_steps):
        cost, gradient = _beta_cost_gradient(beta, scores)
        size = float(np.linalg.norm(gradient))
        if size <= tolerance:
            break
        step = 1.
        accepted = False
        for _ in range(30):
            u, _, vt = np.linalg.svd(beta-step*gradient, full_matrices=False)
            proposal = u@vt
            candidate, _ = _beta_cost_gradient(proposal, scores)
            if candidate <= cost-1e-4*step*size**2:
                beta = proposal
                accepted = True
                break
            step *= .5
        if not accepted:
            break
    return beta, float(np.linalg.norm(_beta_cost_gradient(beta, scores)[1]))


def fit_covariance_lfm(blocks, rank, *, max_iter=300, tolerance=1e-6, initial_beta=None):
    """Fit sum_l beta_l beta_l' (x) C_l + blockdiag(G_k) to mFACEs K.

    The orthonormal spline coordinates make the integrated covariance criterion
    a Frobenius norm. C_l/G_k updates are exact PSD-constrained block minima.
    Loading updates decrease the same objective while retaining orthonormality.
    No additional smoothing/noise estimation is applied after mFACEs.
    """
    blocks = np.asarray(blocks, dtype=float)
    p, _, q, _ = blocks.shape
    if blocks.shape != (p, p, q, q) or not np.isfinite(blocks).all():
        raise ValueError("Expected finite (p,p,q,q) covariance blocks")
    if not 0 <= rank <= (p-1)//2:
        raise ValueError("Use 0<=L<=floor((p-1)/2), the paper's identifiability bound")
    if max_iter < 1 or tolerance <= 0:
        raise ValueError("Invalid LFM iteration limit/tolerance")
    norm = float(np.sum(blocks**2))
    if initial_beta is None:
        integrated = np.trace(blocks, axis1=2, axis2=3)
        _, vec = np.linalg.eigh((integrated+integrated.T)/2)
        beta = vec[:, ::-1][:, :rank].copy()
    else:
        beta = np.asarray(initial_beta, dtype=float).copy()
        if beta.shape != (p, rank) or not np.allclose(beta.T@beta, np.eye(rank), atol=1e-8):
            raise ValueError("Initial loadings must be orthonormal")
    shared = np.zeros((rank, q, q))
    individual = np.zeros((p, q, q))
    diagonal = blocks[np.arange(p), np.arange(p)]
    if rank == 0:
        individual = np.stack([psd_projection(x) for x in diagonal])
        return dict(beta=beta, shared=shared, individual=individual, converged=True,
                    iterations=0, objective=covariance_objective(blocks, beta, shared, individual),
                    objective_history=[], loading_gradient=0.)
    previous = norm
    history = []
    converged = False
    for iteration in range(1, max_iter+1):
        projected = np.einsum("al,bl,abst->lst", beta, beta, blocks, optimize=True)
        projected -= np.einsum("al,ast->lst", beta**2, individual, optimize=True)
        shared = np.stack([psd_projection(x) for x in projected])
        individual = np.stack([psd_projection(x) for x in
            diagonal-np.einsum("al,lst->ast", beta**2, shared, optimize=True)])
        beta, gradient = _update_beta(beta, _beta_scores(blocks, shared, individual),
                                     tolerance=np.sqrt(tolerance)*.1)
        objective = covariance_objective(blocks, beta, shared, individual)
        # C/G block changes and loading steps should never increase this objective.
        if objective > previous+1e-10*max(norm, 1.):
            raise FloatingPointError("LFM covariance objective increased")
        relative_change = abs(previous-objective)/max(norm, np.finfo(float).tiny)
        history.append(objective)
        if iteration > 1 and relative_change <= tolerance and gradient <= np.sqrt(tolerance):
            converged = True
            break
        previous = objective
    # Order factors by integrated variance and fix signs for a stable saved model.
    order = np.argsort(-np.trace(shared, axis1=1, axis2=2), kind="stable")
    beta, shared = beta[:, order], shared[order]
    for l in range(rank):
        largest = np.argmax(np.abs(beta[:, l]))
        if beta[largest, l] < 0:
            beta[:, l] *= -1
    return dict(beta=beta, shared=shared, individual=individual, converged=converged,
                iterations=iteration, objective=objective, objective_history=history,
                loading_gradient=gradient)


def truncate_covariances(model, pve):
    """Author-style PVE: pooled shared spectrum, each individual spectrum."""
    if not 0 < pve <= 1:
        raise ValueError("PVE must be in (0,1]")
    def eigens(matrices):
        return [np.linalg.eigh((x+x.T)/2) for x in matrices]
    cs, gs = eigens(model["shared"]), eigens(model["individual"])
    positive = np.sort(np.concatenate([v[v > 0] for v, _ in cs]))[::-1] if cs else np.array([])
    def cutoff(values):
        if not len(values):
            return np.inf
        keep = min(len(values), np.searchsorted(np.cumsum(values), pve*values.sum())+1)
        return values[keep-1]
    shared_cutoff = cutoff(positive)
    ranks = []
    for name, parts in [("shared", cs), ("individual", gs)]:
        filtered, local_ranks = [], []
        for values, vectors in parts:
            threshold = shared_cutoff if name == "shared" else cutoff(np.sort(values[values > 0])[::-1])
            # Numerical zero modes do not count as latent scores.
            mask = (values >= threshold) & (values > max(float(values.max()), 0)*1e-12)
            filtered.append((vectors[:, mask]*values[mask])@vectors[:, mask].T)
            local_ranks.append(int(mask.sum()))
        model[name+"_prediction"] = np.stack(filtered) if parts else model[name].copy()
        model[name+"_ranks"] = local_ranks
        ranks.extend(local_ranks)
    model["subject_latent_dimension"] = sum(ranks)
    return model


def conditional_predict(y, time_index, basis, means, noise, model):
    """Gaussian conditional mean using only this subject's finite observations.

    Responses are outcome-major inside the solve and converted back to (n,J,p).
    Empty outcomes borrow cross-outcome information. Entirely unobserved
    subjects receive the estimated population mean, with no fake observations.
    """
    p, q, _ = model["individual"].shape
    blocks = covariance_blocks(model["beta"], model["shared_prediction"], model["individual_prediction"])
    theta = blocks.transpose(0, 2, 1, 3).reshape(p*q, p*q)
    values, vectors = np.linalg.eigh((theta+theta.T)/2)
    active = values > max(float(values.max()), 0)*1e-12
    factor = (vectors[:, active]*np.sqrt(values[active])).reshape(p, q, -1)
    prediction = np.empty_like(y)
    features_cache = {}
    for i in range(len(y)):
        key = tuple(time_index[i])
        if key in features_cache:
            features = features_cache[key]
        else:
            features = np.einsum("jq,pqr->pjr", basis[time_index[i]], factor, optimize=True)
            features = features.reshape(p*y.shape[1], factor.shape[-1])
            # A common schedule is reused; irregular schedules do not accumulate
            # an O(n*J*p*rank) cache.
            if not features_cache:
                features_cache[key] = features
        mu = means[time_index[i]].T.ravel()
        observed = np.isfinite(y[i].T.ravel())
        if not observed.any() or not factor.shape[-1]:
            prediction[i] = mu.reshape(p, y.shape[1]).T
            continue
        x = features[observed]
        r = np.repeat(noise, y.shape[1])[observed]
        residual = y[i].T.ravel()[observed]-mu[observed]
        if x.shape[1] < x.shape[0]:
            system = np.eye(x.shape[1])+(x.T/r)@x
            latent = cho_solve(cho_factor(system, lower=True), x.T@(residual/r))
        else:
            system = x@x.T+np.diag(r)
            latent = x.T@cho_solve(cho_factor(system, lower=True), residual)
        prediction[i] = (mu+features@latent).reshape(p, y.shape[1]).T
    return prediction


def conditional_predict_shared_only(y, time_index, basis, means, noise, model):
    """Shared-part-only imputation from the SAME fitted (PVE-truncated) model.

    mu + Cov(shared part, Y_obs) Cov(Y_obs)^-1 (Y_obs - mu_obs): the full model
    covariance (shared + outcome-specific + noise) is used for conditioning, but
    only the shared processes sum_l beta_kl U_il(t) enter the prediction; the
    outcome-specific V_ik(t) terms are dropped. Dimension = shared score count.
    """
    p, q, _ = model["individual_prediction"].shape
    full = covariance_blocks(model["beta"], model["shared_prediction"], model["individual_prediction"])
    shared = covariance_blocks(model["beta"], model["shared_prediction"], np.zeros_like(model["individual_prediction"]))
    J = y.shape[1]
    prediction = np.empty_like(y)
    for i in range(len(y)):
        B = basis[time_index[i]]
        sigma = np.einsum("js,abst,kt->ajbk", B, full, B, optimize=True).reshape(p*J, p*J)
        sigma[np.diag_indices_from(sigma)] += np.repeat(noise, J)
        cross = np.einsum("js,abst,kt->ajbk", B, shared, B, optimize=True).reshape(p*J, p*J)
        mu = means[time_index[i]].T.ravel()
        values = y[i].T.ravel()
        observed = np.isfinite(values)
        if not observed.any():
            prediction[i] = mu.reshape(p, J).T
            continue
        solved = cho_solve(cho_factor(sigma[np.ix_(observed, observed)], lower=True), values[observed]-mu[observed])
        prediction[i] = (mu+cross[:, observed]@solved).reshape(p, J).T
    return prediction


def _predict_with_cross(y, time_index, basis, means, noise, sigma_blocks, cross_blocks):
    """mu + Cov(cross part, Y_obs) Cov(Y_obs)^-1 (Y_obs - mu_obs) per subject."""
    p = sigma_blocks.shape[0]
    J = y.shape[1]
    prediction = np.empty_like(y)
    for i in range(len(y)):
        B = basis[time_index[i]]
        sigma = np.einsum("js,abst,kt->ajbk", B, sigma_blocks, B, optimize=True).reshape(p*J, p*J)
        sigma[np.diag_indices_from(sigma)] += np.repeat(noise, J)
        cross = np.einsum("js,abst,kt->ajbk", B, cross_blocks, B, optimize=True).reshape(p*J, p*J)
        mu = means[time_index[i]].T.ravel()
        values = y[i].T.ravel()
        observed = np.isfinite(values)
        if not observed.any():
            prediction[i] = mu.reshape(p, J).T
            continue
        solved = cho_solve(cho_factor(sigma[np.ix_(observed, observed)], lower=True), values[observed]-mu[observed])
        prediction[i] = (mu+cross[:, observed]@solved).reshape(p, J).T
    return prediction


def _positive_count(matrices):
    counts = []
    for matrix in matrices:
        values = np.linalg.eigvalsh((matrix+matrix.T)/2)
        counts.append(int(np.sum(values > max(float(values.max()), 0)*1e-12)))
    return counts


def _top_q_shared(shared, Q):
    """Keep exactly the Q largest pooled positive shared eigencomponents (None if fewer)."""
    decomposed = [np.linalg.eigh((c+c.T)/2) for c in shared]
    pooled = sorted(((value, l, k) for l, (vals, _) in enumerate(decomposed) for k, value in enumerate(vals)
                     if value > max(float(vals.max()), 0)*1e-12), reverse=True)
    if Q > len(pooled):
        return None
    out = np.zeros_like(shared)
    for value, l, k in pooled[:Q]:
        vector = decomposed[l][1][:, k]
        out[l] += value*np.outer(vector, vector)
    return out


def lfm_prediction_variants(y, time_index, basis, means, noise, model, top_q=(4, 10, 12, 15, 20, 30)):
    """Extra LFM imputations from the SAME fit (no refit), for reporting only.

    full_untruncated: all positive shared and outcome-specific components.
    shared_untruncated: shared part only, conditioning on the untruncated model.
    shared_top{Q}: exactly Q pooled shared components, conditioning on the model
    whose shared part is those Q components (outcome-specific part PVE-truncated).
    Returns (predictions dict, counts dict); missing top-Q (too few) -> None.
    """
    beta, shared, individual = model["beta"], model["shared"], model["individual"]
    individual_pve = model["individual_prediction"]
    zero = np.zeros_like(individual)
    predictions = {}
    full_untruncated = covariance_blocks(beta, shared, individual)
    predictions["full_untruncated"] = _predict_with_cross(y, time_index, basis, means, noise,
                                                          full_untruncated, full_untruncated)
    predictions["shared_untruncated"] = _predict_with_cross(y, time_index, basis, means, noise, full_untruncated,
                                                            covariance_blocks(beta, shared, zero))
    for Q in top_q:
        top = _top_q_shared(shared, Q)
        predictions[f"shared_top{Q}"] = (None if top is None else _predict_with_cross(
            y, time_index, basis, means, noise, covariance_blocks(beta, top, individual_pve),
            covariance_blocks(beta, top, zero)))
    counts = dict(shared_scores_untruncated=int(sum(_positive_count(shared))),
                  indiv_scores_untruncated=int(sum(_positive_count(individual))))
    return predictions, counts


def make_validation_folds(y, folds, fraction, seed):
    """Hold out subjects when estimating covariance; mask observed validation entries."""
    if not 2 <= folds <= len(y) or not 0 < fraction < 1:
        raise ValueError("Require 2<=CV folds<=n and 0<validation fraction<1")
    rng = np.random.default_rng(seed)
    groups = np.array_split(rng.permutation(len(y)), folds)
    result = []
    for subjects in groups:
        mask = np.zeros_like(y[subjects], dtype=bool)
        for i in range(len(subjects)):
            locations = np.flatnonzero(np.isfinite(y[subjects[i]]))
            if len(locations) >= 2:
                count = min(len(locations)-1, max(1, int(round(fraction*len(locations)))))
                mask[i].ravel()[rng.choice(locations, count, replace=False)] = True
        if not mask.any():
            raise ValueError("A validation fold has no eligible held-out observations")
        result.append((subjects, mask))
    return result


def fit_lfm_mfaces(y_obs, survey_times, *, output_prefix, seed, options):
    """Fit without accepting truth, original missing values, d1, or d2 as input."""
    if options["rank"] is None and options["ranks"] is None:
        raise ValueError("Specify a fixed L with --lfm_rank, or explicit --lfm_ranks for rank CV")
    if options["rank"] is not None and options["ranks"] is not None:
        raise ValueError("Choose either fixed L or CV candidates, not both")
    start = time.perf_counter()
    y = np.asarray(y_obs, dtype=float)
    times, domain = normalize_times(y, survey_times)
    target_times, inverse = np.unique(times, return_inverse=True)
    time_index = inverse.reshape(times.shape)
    n, J, p = y.shape
    explicit_rank = options["rank"]
    ranks = [explicit_rank] if explicit_rank is not None else options["ranks"]
    ranks = sorted(set(ranks))
    if not ranks or any(r < 0 or r > (p-1)//2 for r in ranks):
        raise ValueError("LFM candidate L must satisfy 0<=L<=floor((p-1)/2)")
    if options["basis_size"] < 4 or options["search_length"] < 2:
        raise ValueError("Require basis_size>=4 and mFACEs search_length>=2")
    if not 0 < options["pve"] <= 1 or options["max_iter"] < 1 or not options["tolerance"] > 0:
        raise ValueError("Require 0<PVE<=1, max_iter>=1, tolerance>0")
    if len(ranks) > 1 and (not 2 <= options["cv_folds"] <= n or
                          not 0 < options["validation_fraction"] < 1):
        raise ValueError("Require 2<=CV folds<=n and 0<validation fraction<1")
    prefix = Path(str(output_prefix)+"_lfm")
    prefix.mkdir(parents=True, exist_ok=True)
    cov_seconds = 0.
    opt_seconds = 0.
    pred_seconds = 0.
    stage_records = []
    cv_records = []
    prepare_seconds = time.perf_counter()-start

    def covariance(data, local_times, stage):
        nonlocal cov_seconds
        fitted = estimate_sparse_covariance(data, local_times, target_times, work_prefix=prefix/stage,
            rscript=options["rscript"], r_library=options["r_library"], basis_size=options["basis_size"],
            search_length=options["search_length"], time_domain=domain)
        cov_seconds += fitted["elapsed_seconds"]
        stage_records.append(dict(stage=stage, seconds=fitted["elapsed_seconds"], **fitted["diagnostics"]))
        return fitted

    def fit(cov, rank):
        nonlocal opt_seconds
        begin = time.perf_counter()
        model = fit_covariance_lfm(cov["blocks"], rank, max_iter=options["max_iter"], tolerance=options["tolerance"])
        model = truncate_covariances(model, options["pve"])
        opt_seconds += time.perf_counter()-begin
        return model

    def predict(data, indices, cov, model):
        nonlocal pred_seconds
        begin = time.perf_counter()
        estimate = conditional_predict(data, indices, cov["basis"], cov["means"], cov["noise"], model)
        pred_seconds += time.perf_counter()-begin
        return estimate

    cv_start = time.perf_counter()
    if len(ranks) > 1:
        splits = make_validation_folds(y, options["cv_folds"], options["validation_fraction"], seed)
        for fold, (subjects, mask) in enumerate(splits):
            training = np.ones(n, dtype=bool)
            training[subjects] = False
            # Once per fold, shared across ALL ranks; no validation subjects are
            # used in the first-stage mean/covariance/smoothing parameter fit.
            cov = covariance(y[training], times[training], f"fold_{fold+1}_covariance")
            visible = y[subjects].copy()
            visible[mask] = np.nan
            # Holdout masks are regenerable from the fit seed; not saved.
            for rank in ranks:
                model = fit(cov, rank)
                pred = predict(visible, time_index[subjects], cov, model)
                residual = pred[mask]-y[subjects][mask]
                if not np.isfinite(residual).all():
                    raise ValueError("Incomplete LFM validation prediction coverage")
                cv_records.append(dict(fold=fold+1, L=rank, sse=float(residual@residual),
                    n_targets=int(mask.sum()), mse=float(np.mean(residual**2)),
                    converged=model["converged"], iterations=model["iterations"]))
            pd.DataFrame(cv_records).to_csv(prefix/"rank_cv.csv", index=False)
        aggregate = {r: sum(x["sse"] for x in cv_records if x["L"] == r)/
                          sum(x["n_targets"] for x in cv_records if x["L"] == r) for r in ranks}
        selected = min(ranks, key=lambda r: (aggregate[r], r))
        cv_mse = aggregate[selected]
        selection = "subject-fold CV with observed-entry holdout; weighted MSE; smallest L breaks ties"
    else:
        selected, cv_mse = ranks[0], np.nan
        selection = "explicit fixed L; no cross-validation"
    cv_seconds = time.perf_counter()-cv_start
    cov = covariance(y, times, "full_covariance")
    model = fit(cov, selected)
    prediction = predict(y, time_index, cov, model)
    # Small parameter estimates only (no predictions or data). Eigenpairs of the
    # retained shared/individual covariances are evaluated on R's fixed
    # normalized integration grid; map back with time_domain.
    def eigen_on_grid(matrices):
        values, functions = [], []
        for matrix in matrices:
            val, vec = np.linalg.eigh((matrix+matrix.T)/2)
            order = np.argsort(-val, kind="stable")
            values.append(val[order])
            functions.append(cov["basis_grid"]@vec[:, order])
        return np.asarray(values), np.asarray(functions)
    shared_eigenvalues, shared_eigenfunctions = eigen_on_grid(model["shared_prediction"])
    individual_eigenvalues, individual_eigenfunctions = eigen_on_grid(model["individual_prediction"])
    arrays = dict(beta=model["beta"], shared_covariance=model["shared"],
        individual_covariance=model["individual"], shared_prediction=model["shared_prediction"],
        individual_prediction=model["individual_prediction"], shared_ranks=model["shared_ranks"],
        individual_ranks=model["individual_ranks"], noise=cov["noise"],
        eigen_grid_normalized=cov["grid"], basis_grid=cov["basis_grid"], means_grid=cov["means_grid"],
        shared_eigenvalues=shared_eigenvalues, shared_eigenfunctions_grid=shared_eigenfunctions,
        individual_eigenvalues=individual_eigenvalues, individual_eigenfunctions_grid=individual_eigenfunctions,
        time_domain=domain, objective_history=model["objective_history"], L=selected)
    if len(target_times) <= 100:
        # Common visit schedules only; irregular schedules have ~n*J unique times.
        arrays.update(basis=cov["basis"], means=cov["means"], target_times=target_times)
    metrics = dict(lfm_L=selected, lfm_rank_selection=selection,
        lfm_candidate_ranks=json.dumps(ranks), lfm_cv_mse=cv_mse,
        lfm_pve=options["pve"], lfm_basis_size=cov["basis"].shape[1],
        lfm_objective=model["objective"], lfm_loading_gradient=model["loading_gradient"],
        lfm_covariance_seconds=cov_seconds, lfm_optimization_seconds=opt_seconds,
        lfm_prediction_seconds=pred_seconds, lfm_cv_seconds=cv_seconds,
        input_preparation_seconds=prepare_seconds, converged=model["converged"], iteration_num=model["iterations"],
        subject_latent_dimension=model["subject_latent_dimension"],
        lfm_shared_score_dimension=sum(model["shared_ranks"]),
        lfm_individual_score_dimension=sum(model["individual_ranks"]),
        lfm_cv_nonconverged_fits=sum(not r["converged"] for r in cv_records),
        empty_curve_count=int((~np.isfinite(y).any(axis=1)).sum()),
        empty_subject_count=int((~np.isfinite(y).any(axis=(1, 2))).sum()))
    diagnostics = dict(implementation="two-stage LFM_mFACEs sparse-observation adaptation",
        rank_selection=selection, covariance_stages=stage_records, cv_results=cv_records,
        convergence_reporting="relative covariance objective change and Stiefel loading gradient; PSD block updates",
        empty_curve_policy="condition on all available outcomes; all-missing subjects use fitted mean",
        truth_access="fit receives Y_obs and observation times only; CV uses originally observed entries",
        timing_note="total includes R startup, observed input/output exchange, all CV and final fitting; CV time overlaps stage totals")
    # In-memory inputs for the shared-only prediction, which the caller computes
    # AFTER fit timing stops (nothing extra is saved to disk).
    shared_only_inputs = dict(y=y, time_index=time_index, basis=cov["basis"], means=cov["means"],
                              noise=cov["noise"], model=dict(beta=model["beta"],
                              shared_prediction=model["shared_prediction"],
                              individual_prediction=model["individual_prediction"],
                              shared=model["shared"], individual=model["individual"]))
    return dict(Y_hat=prediction, arrays=arrays, metrics=metrics, diagnostics=diagnostics,
                shared_only_inputs=shared_only_inputs)
