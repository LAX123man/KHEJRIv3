"""Root-zone pruning: per-circuit Pareto dominance in (execution time, error exposure)."""
from __future__ import annotations

import numpy as np

from .instances import Instance


def root_zones(inst: Instance) -> np.ndarray:
    """Boolean (N, M) mask of the non-dominated feasible QNodes of every circuit."""
    T, L, F = inst.T, inst.LAM, inst.F
    n, m = T.shape
    R = F.copy()
    for j in range(m):
        # QNode k dominates j if k is feasible, no worse in both criteria and different in one
        le = (T <= T[:, [j]]) & (L <= L[:, [j]]) & F
        ne = (T != T[:, [j]]) | (L != L[:, [j]])
        dom = le & ne
        dom[:, j] = False
        R[:, j] = F[:, j] & ~dom.any(axis=1)
    return R


def weights(inst: Instance, mode: str = "rz", eta: float = 0.1, serial: bool = False,
            rng: np.random.Generator | None = None) -> np.ndarray:
    """Sampling weights w_ij of Equation (weights).

    mode 'none'    : every feasible pair has weight 1
    mode 'rz'      : 1 in the root zone, eta outside it (0 under the serial queue)
    mode 'placebo' : as many QNodes per circuit as 'rz' removes, chosen at random
    """
    F = inst.F
    if mode == "none":
        return F.astype(float)
    R = root_zones(inst)
    out = 0.0 if serial else eta
    if mode == "rz":
        return np.where(R, 1.0, np.where(F, out, 0.0))
    if mode == "placebo":
        rng = rng or np.random.default_rng(0)
        W = F.astype(float)
        for i in range(inst.n):
            feas = np.flatnonzero(F[i])
            k = int((F[i] & ~R[i]).sum())
            if k > 0:
                drop = rng.choice(feas, size=k, replace=False)
                W[i, drop] = out
        return W
    raise ValueError(mode)


def zones(inst: Instance, mode: str = "rz", rng: np.random.Generator | None = None) -> np.ndarray:
    """Boolean (N, M) mask of the QNodes treated as the root zone by a search.

    mode 'rz'      : the non-dominated QNodes of every circuit
    mode 'none'    : every feasible QNode (no reduction)
    mode 'placebo' : for every circuit as many feasible QNodes as its root zone has, chosen at random
    """
    R = root_zones(inst)
    if mode == "rz":
        return R
    if mode == "none":
        return inst.F.copy()
    if mode == "placebo":
        rng = rng or np.random.default_rng(0)
        Z = np.zeros_like(R)
        for i in range(inst.n):
            feas = np.flatnonzero(inst.F[i])
            Z[i, rng.choice(feas, size=int(R[i].sum()), replace=False)] = True
        return Z
    raise ValueError(mode)
