"""Simulate aggregate one-month default counts with a Gaussian common factor."""

import numpy as np
from scipy.special import ndtri


def default_counts(probabilities, rho, paths=10_000, seed=2025):
    p = np.asarray(probabilities, dtype=float)
    if not 0 <= rho < 1 or paths < 1:
        raise ValueError("Need 0 <= rho < 1 and positive paths")
    if p.ndim != 1 or not p.size or not np.all((p >= 0) & (p <= 1)):
        raise ValueError("Expected a vector of valid probabilities")
    thresholds = ndtri(p)
    rng = np.random.default_rng(seed)
    counts = np.empty(paths, dtype=int)
    for start in range(0, paths, 128):
        size = min(128, paths - start)
        common = rng.standard_normal((size, 1))
        latent = rng.standard_normal((size, len(p)))
        latent *= np.sqrt(1 - rho)
        latent += np.sqrt(rho) * common
        counts[start:start+size] = (latent < thresholds).sum(axis=1)
    return counts
