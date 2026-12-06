"""Paired statistics over instance means: exact Wilcoxon test, Holm adjustment, effect sizes."""
from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
from scipy import stats as sps


TIE = 1e-9   # relative size below which two values are treated as equal (floating-point noise)


def paired_diff(a: Sequence[float], b: Sequence[float]) -> np.ndarray:
    """a - b with differences at floating-point noise level set to zero.

    Two runs of the same schedule on different processors can differ in the last bits; without this,
    a difference of 1e-17 would count as a win or a loss and change ranks and exact p-values from one
    machine to another.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    d[np.abs(d) <= TIE * np.maximum(1.0, np.maximum(np.abs(a), np.abs(b)))] = 0.0
    return d


def canon(x) -> np.ndarray:
    """Values rounded to 9 significant digits, so that ranks do not depend on floating-point noise."""
    x = np.asarray(x, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        mag = np.where(x == 0, 0, np.floor(np.log10(np.abs(np.where(x == 0, 1, x)))))
    scale = 10.0 ** (8 - mag)
    return np.where(np.isfinite(x), np.round(x * scale) / scale, x)


def wilcoxon_exact(a: Sequence[float], b: Sequence[float]) -> float:
    """Two-sided exact Wilcoxon signed-rank p-value for paired samples (noise-level differences are ties)."""
    d = paired_diff(a, b)
    if np.allclose(d, 0):
        return 1.0
    return float(sps.wilcoxon(d, method="exact", alternative="two-sided").pvalue)


def holm(p: Sequence[float]) -> np.ndarray:
    """Holm step-down adjusted p-values."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    k = len(p)
    for rank, idx in enumerate(order):
        running = max(running, (k - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


def vargha_delaney(a: Sequence[float], b: Sequence[float]) -> float:
    """A12: probability that a random draw from a exceeds one from b (ties count one half)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    diff = a[:, None] - b[None, :]
    tol = TIE * np.maximum(1.0, np.maximum(np.abs(a)[:, None], np.abs(b)[None, :]))
    gt = (diff > tol).sum()
    eq = (np.abs(diff) <= tol).sum()
    return float((gt + 0.5 * eq) / (len(a) * len(b)))


def paired_effect(a: Sequence[float], b: Sequence[float]) -> float:
    """Standardised mean paired difference (Cohen's d_z).

    If every paired difference is the same, d_z is 0 when they are all zero (identical methods) and
    +/- infinity otherwise; earlier versions returned NaN for identical methods (inf * 0) with a warning.
    """
    d = paired_diff(a, b)
    sd = d.std(ddof=1) if len(d) > 1 else 0.0
    if sd > 0:
        return float(d.mean() / sd)
    m = d.mean()
    return 0.0 if m == 0 else float(np.copysign(np.inf, m))


def bootstrap_ci(d: Sequence[float], level: float = 0.95, reps: int = 10_000, seed: int = 0):
    """Percentile bootstrap interval for the mean of the paired differences."""
    d = np.asarray(d, float)
    rng = np.random.default_rng(seed)
    means = rng.choice(d, size=(reps, len(d)), replace=True).mean(axis=1)
    lo, hi = np.quantile(means, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(lo), float(hi)


def compare(ref: Sequence[float], others: Dict[str, Sequence[float]], margins=(0.0005, 0.001, 0.002)):
    """Paired comparison of `ref` with every entry of `others` (higher is better), with Holm
    adjustment over the family. Returns a list of dictionaries.

    Besides the exact Wilcoxon test the rows carry the raw and relative mean difference, the
    standard deviation of the paired differences (needed to read d_z: a huge d_z means a tiny
    spread, not a huge effect), the number of tied pairs, and TOST equivalence p-values for the
    given margins (in the units of the indicator)."""
    rows = []
    for name, v in others.items():
        d = np.asarray(ref, float) - np.asarray(v, float)
        dz0 = paired_diff(ref, v)
        lo, hi = bootstrap_ci(d)
        vv = np.asarray(v, float)
        row = dict(versus=name, mean_diff=float(d.mean()), ci_lo=lo, ci_hi=hi,
                   rel_diff_pct=float(100 * d.mean() / vv.mean()) if vv.mean() != 0 else float("nan"),
                   sd_diff=float(d.std(ddof=1)) if len(d) > 1 else float("nan"),
                   ties=int((dz0 == 0).sum()),
                   wins=int((dz0 > 0).sum()), n=len(d), p=wilcoxon_exact(ref, v),
                   dz=paired_effect(ref, v), a12=vargha_delaney(ref, v))
        for mg in margins:
            row[f"tost_{mg:g}"] = tost_paired(ref, v, mg)
        rows.append(row)
    padj = holm([r["p"] for r in rows])
    for r, q in zip(rows, padj):
        r["p_holm"] = float(q)
    return rows


# ----------------------------------------------------------------------------------------
# additions of the revision: equivalence, clustered bootstrap, family-wise Holm, diagnostics
# ----------------------------------------------------------------------------------------

def tost_paired(a: Sequence[float], b: Sequence[float], margin: float) -> float:
    """Two one-sided paired t tests (TOST) for equivalence within +-margin.

    Returns the larger of the two one-sided p-values: a small value supports the claim that the
    true mean difference lies inside (-margin, margin). A non-significant ordinary test does *not*
    support such a claim; this one does.
    """
    d = np.asarray(a, float) - np.asarray(b, float)
    n = len(d)
    se = d.std(ddof=1) / np.sqrt(n)
    if se == 0:
        return 0.0 if abs(d.mean()) < margin else 1.0
    t_lo = (d.mean() + margin) / se          # H0: mean <= -margin
    t_hi = (d.mean() - margin) / se          # H0: mean >= +margin
    p_lo = 1.0 - sps.t.cdf(t_lo, n - 1)
    p_hi = sps.t.cdf(t_hi, n - 1)
    return float(max(p_lo, p_hi))


def cluster_bootstrap(D: np.ndarray, level: float = 0.95, reps: int = 5000, seed: int = 0):
    """Hierarchical percentile bootstrap of a mean paired difference.

    D has shape (clusters, replicates), e.g. (instances, seeds). Clusters are resampled with
    replacement and, inside every resampled cluster, so are the replicates. Unlike a bootstrap over
    instance means this includes the run-to-run noise of the algorithms.
    """
    D = np.asarray(D, float)
    k, r = D.shape
    rng = np.random.default_rng(seed)
    ci = rng.integers(0, k, size=(reps, k))
    ri = rng.integers(0, r, size=(reps, k, r))
    means = D[ci[:, :, None], ri].mean(axis=(1, 2))
    lo, hi = np.quantile(means, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(lo), float(hi)


def holm_family(frame, p_col: str = "p", out_col: str = "p_holm_family"):
    """Holm adjustment over every row of a data frame (one family), written to a new column."""
    frame = frame.copy()
    frame[out_col] = holm(frame[p_col].to_numpy())
    return frame


def seed_pairing_report(frame, method_col="method", seed_col="seed"):
    """Check that the compared methods were run on the same instances and seeds.

    One row per (environment, method): instances, seeds per instance and runs, and whether the
    instance and seed sets equal those of the stochastic methods (the modal seed set).
    Deterministic methods (one run per instance) are paired with every seed of the others.
    """
    import pandas as pd
    rows = []
    for env, g in frame.groupby("env"):
        sets = {m: (frozenset(h.instance.unique()), frozenset(h[seed_col].unique())) for m, h in g.groupby(method_col)}
        multi = [v for v in sets.values() if len(v[1]) > 1]
        ref = max(set(multi), key=multi.count) if multi else next(iter(sets.values()))
        for m, h in g.groupby(method_col):
            ins, sd = sets[m]
            rows.append(dict(env=env, method=m, instances=len(ins), seeds=len(sd), runs=len(h),
                             same_instances=ins == ref[0], same_seeds=(sd == ref[1]) or len(sd) == 1))
    return pd.DataFrame(rows)
