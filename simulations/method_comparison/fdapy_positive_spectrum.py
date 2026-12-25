"""Scoped positive-spectrum handling for the new high-rank FDApy experiment.

FDApy 1.0.3 uses np.linalg.eig, clips negatives to zero, then keeps the requested
number, including zero modes that its inner-product formula divides by.
Keep the same decomposition, order eigenpairs, and cap at numerical positive
rank BEFORE either UFPCA or MFPCA constructs eigenfunctions. Installed package
files are untouched. Disabled by default for legacy simulation behavior.
"""
from contextlib import contextmanager
import importlib

import numpy as np


def positive_eigenpairs(data, n_components=None, audit=None):
    values, vectors = np.linalg.eig(data)
    scale = float(np.max(np.abs(values))) if len(values) else 0.
    tolerance = np.finfo(float).eps*max(data.shape)*scale
    if np.max(np.abs(np.imag(values)), initial=0.) > max(tolerance*100, 1e-10*scale):
        raise ValueError("FPCA matrix has materially complex eigenvalues")
    values, vectors = np.real(values), np.real(vectors)
    order = np.argsort(-values, kind="stable")
    positive = order[values[order] > tolerance]
    if not len(positive):
        raise ValueError("No numerically positive FPCA eigenvalues")
    if n_components is None:
        count = len(positive)
    elif isinstance(n_components, (int, np.integer)):
        if n_components < 1:
            raise ValueError("FPCA component count must be positive")
        count = min(n_components, len(positive))
    elif 0 < n_components < 1:
        cumulative = np.cumsum(values[positive])
        count = min(len(positive), int(np.searchsorted(cumulative, n_components*cumulative[-1]))+1)
    else:
        raise ValueError("Expected a positive component count or a PVE in (0,1)")
    keep = positive[:count]
    if audit is not None:
        audit.append(dict(matrix_dimension=int(data.shape[0]), requested=n_components,
            numerical_positive_rank=len(positive), retained=int(count), threshold=tolerance,
            nonpositive_or_numerically_zero=int(len(values)-len(positive))))
    return values[keep], vectors[:,keep]


@contextmanager
def positive_spectrum(enabled):
    audit = []
    if not enabled:
        yield audit
        return
    modules = [importlib.import_module("FDApy.preprocessing.dim_reduction."+name)
               for name in ("ufpca", "mfpca")]
    previous = [module._compute_eigen for module in modules]
    def calculate(data, n_components=None):
        return positive_eigenpairs(data,n_components,audit)
    try:
        for module in modules:
            module._compute_eigen = calculate
        yield audit
    finally:
        for module, original in zip(modules,previous):
            module._compute_eigen = original
