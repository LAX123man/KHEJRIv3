"""Scaling, hypervolume, archive truncation and additional quality indicators."""
from __future__ import annotations

import numpy as np
from numba import njit

from .instances import Instance
from .envs import (EnvState, simulate, fastest_assignment, slowest_assignment,
                   min_lambda_assignment, max_lambda_assignment)

REF = 1.1


# ----------------------------------------------------------------------------------------
# hypervolume (minimisation, three objectives)
# ----------------------------------------------------------------------------------------

@njit(cache=True)
def _hv2_masked(xs, ys, order_x, active, refx, refy):
    area = 0.0
    best_y = refy
    prev_x = 0.0
    started = False
    for idx in range(order_x.shape[0]):
        i = order_x[idx]
        if not active[i]:
            continue
        if started and best_y < refy:
            area += (xs[i] - prev_x) * (refy - best_y)
        started = True
        prev_x = xs[i]
        if ys[i] < best_y:
            best_y = ys[i]
    if started and best_y < refy:
        area += (refx - prev_x) * (refy - best_y)
    return area


@njit(cache=True)
def hv3(P, ref):
    """Exact hypervolume of the points P (n, 3) with respect to ref (3,)."""
    n = P.shape[0]
    if n == 0:
        return 0.0
    keep = np.ones(n, dtype=np.bool_)
    for i in range(n):
        for d in range(3):
            if P[i, d] >= ref[d]:
                keep[i] = False
    idx = np.flatnonzero(keep)
    m = idx.shape[0]
    if m == 0:
        return 0.0
    X = P[idx, 0].copy()
    Y = P[idx, 1].copy()
    Z = P[idx, 2].copy()
    oz = np.argsort(Z)
    ox = np.argsort(X)
    active = np.zeros(m, dtype=np.bool_)
    vol = 0.0
    for k in range(m):
        active[oz[k]] = True
        z0 = Z[oz[k]]
        z1 = Z[oz[k + 1]] if k + 1 < m else ref[2]
        if z1 > z0:
            vol += _hv2_masked(X, Y, ox, active, ref[0], ref[1]) * (z1 - z0)
    return vol


@njit(cache=True)
def hv_contributions(P, ref):
    n = P.shape[0]
    out = np.zeros(n)
    full = hv3(P, ref)
    mask = np.ones(n, dtype=np.bool_)
    for i in range(n):
        mask[i] = False
        out[i] = full - hv3(P[mask], ref)
        mask[i] = True
    return out


def nondominated_mask(Z: np.ndarray) -> np.ndarray:
    """True for rows that no other row dominates; exact duplicates are kept once."""
    n = len(Z)
    if n == 0:
        return np.zeros(0, dtype=bool)
    le = (Z[:, None, :] <= Z[None, :, :]).all(axis=2)
    lt = (Z[:, None, :] < Z[None, :, :]).any(axis=2)
    dominated = (le & lt).any(axis=0)
    keep = ~dominated
    _, first = np.unique(np.round(Z, 12), axis=0, return_index=True)
    uniq = np.zeros(n, dtype=bool)
    uniq[first] = True
    return keep & uniq


def pareto_filter(Z: np.ndarray, chunk: int = 500) -> np.ndarray:
    """Non-dominated rows of Z (duplicates kept once), computed in blocks to bound memory."""
    Z = np.unique(np.round(Z, 12), axis=0)
    keep = np.ones(len(Z), dtype=bool)
    for a in range(0, len(Z), chunk):
        blk = Z[a:a + chunk]
        le = (Z[None, :, :] <= blk[:, None, :]).all(axis=2)
        lt = (Z[None, :, :] < blk[:, None, :]).any(axis=2)
        keep[a:a + chunk] = ~(le & lt).any(axis=1)
    return Z[keep]


def truncate(Zs: np.ndarray, size: int = 50, ref=(REF,) * 3, keep_extremes: bool = True) -> np.ndarray:
    """Indices of at most `size` rows of Zs (already non-dominated, scaled objectives).

    Rows are removed one at a time by smallest exclusive hypervolume contribution; the best
    row for each objective is never removed.
    """
    idx = np.arange(len(Zs))
    ref = np.asarray(ref, dtype=float)
    while len(idx) > size:
        c = hv_contributions(Zs[idx], ref)
        if keep_extremes:
            for d in range(3):
                c[np.argmin(Zs[idx, d])] = np.inf
        idx = np.delete(idx, int(np.argmin(c)))
    return idx


# ----------------------------------------------------------------------------------------
# scaling
# ----------------------------------------------------------------------------------------

class Scaler:
    """Per-instance, per-environment objective scaling of Equation (scale)."""

    def __init__(self, inst: Instance, st: EnvState, n_random: int = 256, seed: int = 0,
                 nadir: str = "random"):
        rng = np.random.default_rng(777 + seed)
        n = inst.n
        tmin = np.where(inst.F, inst.T, np.inf).min(axis=1)
        lmin = np.where(inst.F, inst.LAM, np.inf).min(axis=1)
        self.ideal = np.array([0.0, tmin.sum(), lmin.mean()])
        cand = [fastest_assignment(inst), slowest_assignment(inst)]
        if nadir in ("extended", "analytic"):
            cand += [min_lambda_assignment(inst), max_lambda_assignment(inst)]
        X = np.empty((n_random, n), dtype=int)
        for i in range(n):
            f = np.flatnonzero(inst.F[i])
            X[:, i] = rng.choice(f, size=n_random)
        X = np.vstack([X, np.array(cand)])
        self.nadir = simulate(inst, st, X).max(axis=0)
        if nadir == "analytic":
            # exact upper bounds for the execution-time and error-exposure objectives
            self.nadir[1] = np.where(inst.F, inst.T, -np.inf).max(axis=1).sum()
            self.nadir[2] = np.where(inst.F, inst.LAM, -np.inf).max(axis=1).mean()

    def __call__(self, Z: np.ndarray) -> np.ndarray:
        span = np.maximum(self.nadir - self.ideal, 1e-12)
        return np.maximum(0.0, (np.atleast_2d(Z) - self.ideal) / span)


def hypervolume(Zs: np.ndarray, ref: float = REF) -> float:
    if len(Zs) == 0:
        return 0.0
    return float(hv3(np.ascontiguousarray(Zs, dtype=float), np.full(3, ref)))


def trimmed_index(Zs: np.ndarray, size: int = 50, ref: float = REF) -> np.ndarray:
    """Row indices of the non-dominated subset of Zs, reduced to at most `size` points by the
    archive rule."""
    idx = np.flatnonzero(nondominated_mask(Zs))
    if len(idx) > size:
        idx = idx[truncate(Zs[idx], size, (ref,) * 3)]
    return idx


def trimmed_front(Zs: np.ndarray, size: int = 50, ref: float = REF) -> np.ndarray:
    return Zs[trimmed_index(Zs, size, ref)]


# ----------------------------------------------------------------------------------------
# additional indicators (minimisation; both fronts in the same scaled space)
# ----------------------------------------------------------------------------------------

def igd_plus(front: np.ndarray, reference: np.ndarray) -> float:
    """Inverted generational distance plus: mean over reference points of the distance to the
    nearest front point, counting only the components in which the front point is worse."""
    if len(front) == 0:
        return float("inf")
    d = np.maximum(front[None, :, :] - reference[:, None, :], 0.0)
    return float(np.sqrt((d ** 2).sum(axis=2)).min(axis=1).mean())


def additive_epsilon(front: np.ndarray, reference: np.ndarray) -> float:
    """Smallest eps such that every reference point is weakly dominated by some front point
    shifted by eps."""
    if len(front) == 0:
        return float("inf")
    diff = (front[None, :, :] - reference[:, None, :]).max(axis=2)
    return float(diff.min(axis=1).max())
