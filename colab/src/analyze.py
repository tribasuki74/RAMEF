"""Statistical analysis: bootstrap CIs, reliability, correlation, paired tests.

All procedures operate on the derived metric tables and preserve clustering by
`source_group_id` for resampling. They mirror the locked analysis plan.
"""
from __future__ import annotations
import numpy as np
from scipy.stats import spearmanr, rankdata
from sklearn.metrics import cohen_kappa_score


def percentile_bootstrap(stat_fn, rng: np.random.Generator, n_draws: int = 10000):
    """Compute mean + percentile 95% CI of a statistic under bootstrap."""
    draws = np.array([stat_fn(rng) for _ in range(n_draws)])
    return float(np.mean(draws)), float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def cluster_bootstrap(samples: np.ndarray, group_ids: np.ndarray, stat_fn,
                      rng: np.random.Generator, n_draws: int = 10000):
    """Bootstrap resampling whole source groups, preserving intra-cluster structure."""
    groups = np.unique(group_ids)
    draws = []
    for _ in range(n_draws):
        idx = np.concatenate([np.flatnonzero(group_ids == g)
                              for g in rng.choice(groups, size=len(groups), replace=True)])
        draws.append(stat_fn(samples[idx]))
    draws = np.array(draws)
    return float(np.mean(draws)), float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def spearman_ci(a: np.ndarray, b: np.ndarray, rng: np.random.Generator,
                n_draws: int = 10000):
    """Spearman rho with bootstrap CI over observations."""
    def stat(r):
        ii = r.integers(len(a), size=len(a))
        return spearmanr(a[ii], b[ii]).statistic
    lo, mid, hi = percentile_bootstrap(stat, rng, n_draws)
    return spearmanr(a, b).statistic, lo, hi


def icc(y: np.ndarray) -> tuple[float, float]:
    """ICC(2,1) and ICC(2,k) for a (cases x raters) matrix of ratings."""
    n, k = y.shape
    g = y.mean()
    mr = k * ((y.mean(1) - g) ** 2).sum() / (n - 1)
    mc = n * ((y.mean(0) - g) ** 2).sum() / (k - 1)
    me = ((y - y.mean(1)[:, None] - y.mean(0)[None, :] + g) ** 2).sum() / ((n - 1) * (k - 1))
    icc21 = (mr - me) / (mr + (k - 1) * me + k * (mc - me) / n)
    icc2k = (mr - me) / (mr + (mc - me) / n)
    return float(icc21), float(icc2k)


def weighted_kappa(a: np.ndarray, b: np.ndarray, labels: list[int] | None = None):
    """Quadratic weighted Cohen's kappa between two rating vectors."""
    if labels is None:
        labels = [1, 2, 3, 4, 5]
    return float(cohen_kappa_score(a, b, weights="quadratic", labels=labels))


def paired_median_diff(a: np.ndarray, b: np.ndarray, rng: np.random.Generator,
                       n_draws: int = 10000):
    """Paired median difference with bootstrap CI."""
    d = a - b
    def stat(r):
        ii = r.integers(len(d), size=len(d))
        return np.median(d[ii])
    lo, mid, hi = percentile_bootstrap(stat, rng, n_draws)
    return float(np.median(d)), lo, hi


def rank_retention(ranking_a: np.ndarray, ranking_b: np.ndarray, top_k: int = 2):
    """Top-k retention between two rankings (as index arrays)."""
    return float(len(set(ranking_a[:top_k]) & set(ranking_b[:top_k])) / top_k)
