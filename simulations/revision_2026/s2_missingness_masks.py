"""S2 missingness mechanisms on a complete regular-visit HPPCA dataset (shared by calibration and runs).

All mechanisms act on the complete tensor Y (n, J, p) and return observed (n, J, p) plus the
attended-visit count D_i (D_i = J for completers / item-level mechanisms).

  C2  mcar_dropout : visit 1 attended; at visits j=2..J a subject still in drops out w.p. h (constant)
  M1  mar_dropout  : logit h_ij = alpha + gamma * xbar_{i,j-1} / sd_S, where xbar is the mean of the
                     items actually observed at visit j-1 (subset S) and
                     sd_S = sqrt(1_S'(A+B)1_S/|S|^2 + sigma2/|S|) is that subset mean's true SD
  M2  mnar_latent  : logit h_ij = alpha + gamma * s_i,  s_i = 1'W1 z_i / ||W1'1||  (~ N(0,1))
  M3  mnar_self    : no dropout; P(y_ijk missing) = expit(alpha + gamma * y_ijk / sd_k),
                     sd_k = sqrt((A+B)_kk + sigma2)
Dropout mechanisms also apply item-level MCAR with rate q inside attended visits (visit 1 included).
After dropout the visits keep their planned times and are entirely missing.
Standardisations use the true parameters only. Uniform draws are passed in, so calibration can
use common random numbers and production runs an independent stream.
"""
import numpy as np

MECHANISMS = ("C2", "M1", "M2", "M3")
LONG_NAMES = {"C2": "mcar_dropout", "M1": "mar_dropout", "M2": "mnar_latent", "M3": "mnar_self"}


def expit(x):
    return 1.0/(1.0+np.exp(-x))


def truth_quantities(W1, W2, Z1, sigma2):
    S = W1 @ W1.T + W2 @ W2.T
    w = W1.T @ np.ones(W1.shape[0])
    return dict(S=S, sigma2=float(sigma2), s=Z1 @ w/np.linalg.norm(w),
                sd_item=np.sqrt(np.diag(S)+sigma2))


def uniforms(rng, shape):
    n, J, p = shape
    return dict(item=rng.random((n, J, p)), drop=rng.random((n, J)))


def make_mask(Y, tq, U, mech, param, q, gamma):
    """param = h for C2, alpha otherwise. Returns observed (bool n,J,p) and attended visit count D."""
    n, J, p = Y.shape
    if mech == "M3":
        return U["item"] >= expit(param + gamma*Y/tq["sd_item"]), np.full(n, J)
    obs_item = U["item"] >= q
    alive = np.ones(n, bool)
    D = np.full(n, J)
    S = tq["S"]
    for j in range(1, J):
        if mech == "C2":
            h = np.full(n, param)
        elif mech == "M1":
            o = obs_item[:, j-1, :]                      # previous visit is always attended while alive
            m = o.sum(1)
            xbar = np.where(m > 0, (Y[:, j-1, :]*o).sum(1)/np.maximum(m, 1), 0.)
            quad = np.einsum("ik,kl,il->i", o.astype(float), S, o.astype(float))
            sd = np.sqrt(np.maximum(quad, 0)/np.maximum(m, 1)**2 + tq["sigma2"]/np.maximum(m, 1))
            h = expit(param + gamma*np.where(m > 0, xbar/sd, 0.))
        elif mech == "M2":
            h = expit(param + gamma*tq["s"])
        else:
            raise ValueError(mech)
        leave = alive & (U["drop"][:, j] < h)
        D[leave] = j
        alive &= ~leave
    attended = np.arange(J)[None, :] < D[:, None]
    return obs_item & attended[:, :, None], D


def describe(Y, observed, D, tq):
    n, J, p = Y.shape
    attended = np.arange(J)[None, :] < D[:, None]
    dropped = D < J
    out = dict(realized_total_missing=float(1-observed.mean()),
               realized_whole_visit_missing=float(1-attended.mean()),
               realized_item_missing_in_attended=float(1-observed[attended].mean()) if attended.any() else np.nan,
               frac_dropped=float(dropped.mean()), mean_attended_visits=float(D.mean()),
               severity_dropouts_minus_completers=(float(tq["s"][dropped].mean()-tq["s"][~dropped].mean())
                                                   if 0 < dropped.sum() < n else np.nan),
               ymean_missing_minus_observed=float(Y[~observed].mean()-Y[observed].mean()) if (~observed).any() else np.nan)
    return out
