"""Pareto beam construction over the arrival order, with root-zone gating and state dominance.

Circuits are placed one at a time in arrival order. A search state holds the ready time of every
QNode (the completion time of the serial server under E1) together with the three objective
values accumulated so far. Every state is expanded by the QNodes allowed for the next circuit and
the children are reduced in two steps:

1. State dominance. A child is discarded if another child has no later ready time on any QNode and
   no larger accumulated objective. Under E1, E2, E3 and E3o a start time is a non-decreasing
   function of the ready time and the error exposure does not depend on it, so every completion of
   the dominating state is at least as good in all three objectives; the reduction therefore loses
   no Pareto-optimal objective vector (Proposition 3). Under E4 the error exposure depends on the
   start time through the calibration sawtooth, and the rule is a heuristic.
2. Truncation to the beam width by non-dominated rank and crowding distance on the accumulated
   objectives.

With an unbounded width and no truncation the construction is a Pareto dynamic programme and
returns the exact front; with a bounded width it is a beam.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit

from .envs import EnvState
from .instances import Instance
from .pruning import root_zones

_OUTAGE = {"none": 0, "start": 1, "overlap": 2}


@dataclass
class BeamResult:
    X: np.ndarray            # (S, N) assignments of the final states
    Z: np.ndarray            # (S, 3) raw objectives of the final states
    placements: int          # circuit placements simulated (one evaluation = N placements)
    removed: int             # children removed by state dominance
    width: int


@njit(cache=True)
def _push(s, t, j, mode, ws, we):
    for k in range(ws.shape[1]):
        if we[j, k] > ws[j, k]:
            if mode == 1:
                if s >= ws[j, k] and s < we[j, k]:
                    s = we[j, k]
            elif mode == 2:
                if s < we[j, k] and s + t > ws[j, k]:
                    s = we[j, k]
    return s


@njit(cache=True)
def _dominates(V, a, b, d):
    """Row a of V weakly dominates row b in the first d columns and differs from it."""
    strict = False
    for q in range(d):
        if V[a, q] > V[b, q]:
            return False
        if V[a, q] < V[b, q]:
            strict = True
    return strict


@njit(cache=True)
def _ranks(V, d):
    K = V.shape[0]
    rank = np.full(K, -1)
    cnt = np.zeros(K, dtype=np.int64)
    for a in range(K):
        for b in range(K):
            if a != b and _dominates(V, a, b, d):
                cnt[b] += 1
    r = 0
    left = K
    while left > 0:
        cur = np.flatnonzero((cnt == 0) & (rank < 0))
        if cur.shape[0] == 0:
            cur = np.flatnonzero(rank < 0)
        for a in cur:
            rank[a] = r
        left -= cur.shape[0]
        for a in cur:
            for b in range(K):
                if rank[b] < 0 and _dominates(V, a, b, d):
                    cnt[b] -= 1
        r += 1
    return rank


@njit(cache=True)
def _crowding(V, rank, d):
    cd = np.zeros(V.shape[0])
    for r in range(rank.max() + 1):
        idx = np.flatnonzero(rank == r)
        if idx.shape[0] <= 2:
            cd[idx] = 1e6
            continue
        for q in range(d):
            o = idx[np.argsort(V[idx, q])]
            span = V[o[-1], q] - V[o[0], q]
            cd[o[0]] = 1e6
            cd[o[-1]] = 1e6
            if span > 0:
                for u in range(1, o.shape[0] - 1):
                    cd[o[u]] += (V[o[u + 1], q] - V[o[u - 1], q]) / span
    return cd


@njit(cache=True)
def _beam(arrival, T, LAM, feas, rz, gate, serial, mode, ws, we, drift, amp, per, off,
          ready0, c0, width, dominance):
    N, M = T.shape
    ready = np.zeros((width, M))
    acc = np.zeros((width, 3))
    for j in range(M):
        ready[0, j] = c0 if serial else ready0[j]
    nb = 1
    parent = np.zeros((N, width), dtype=np.int64)
    choice = np.zeros((N, width), dtype=np.int64)
    placements = 0
    removed = 0
    for i in range(N):
        K = nb * M
        cr = np.zeros((K, M))
        ca = np.zeros((K, 3))
        cp = np.zeros(K, dtype=np.int64)
        cj = np.zeros(K, dtype=np.int64)
        ok = np.zeros(K, dtype=np.bool_)
        for b in range(nb):
            extra = -1                    # earliest-starting QNode outside the root zone
            if gate == 1:
                best = np.inf
                for j in range(M):
                    if feas[i, j] and not rz[i, j]:
                        s0 = max(arrival[i], ready[b, j])
                        if s0 < best:
                            best = s0
                            extra = j
            for j in range(M):
                if not feas[i, j]:
                    continue
                if not rz[i, j] and (gate == 2 or (gate == 1 and j != extra)):
                    continue
                k = b * M + j
                ok[k] = True
                placements += 1
                t = T[i, j]
                if serial:
                    s = max(arrival[i], ready[b, 0])
                else:
                    s = max(arrival[i], ready[b, j])
                    if mode > 0:
                        s = _push(s, t, j, mode, ws, we)
                lam = LAM[i, j]
                if drift:
                    lam = lam * (1.0 + amp[j] * (((s + off[j]) % per[j]) / per[j]))
                end = s + t
                for q in range(M):
                    cr[k, q] = end if serial else ready[b, q]
                if not serial:
                    cr[k, j] = end
                ca[k, 0] = acc[b, 0] + (s - arrival[i])
                ca[k, 1] = acc[b, 1] + t
                ca[k, 2] = acc[b, 2] + lam
                cp[k] = b
                cj[k] = j
        idx = np.flatnonzero(ok)
        if dominance and idx.shape[0] > 1:
            n_idx = idx.shape[0]
            w = M + 3                     # state vector: ready times, then the three objectives
            S = np.zeros((n_idx, w))
            for u in range(n_idx):
                k = idx[u]
                S[u, :M] = cr[k]
                S[u, M:] = ca[k]
            dd = 4 if serial else w
            if serial:                    # one ready time is enough
                for u in range(n_idx):
                    S[u, 1] = S[u, M]
                    S[u, 2] = S[u, M + 1]
                    S[u, 3] = S[u, M + 2]
            alive = np.ones(n_idx, dtype=np.bool_)
            for u in range(n_idx):
                for v in range(n_idx):
                    if u != v and alive[v] and (_dominates(S, v, u, dd) or
                                                (v < u and _same(S, v, u, dd))):
                        alive[u] = False
                        break
            removed += n_idx - alive.sum()
            idx = idx[alive]
        if idx.shape[0] > width:
            V = np.zeros((idx.shape[0], 3))
            for u in range(idx.shape[0]):
                V[u] = ca[idx[u]]
            rk = _ranks(V, 3)
            cd = _crowding(V, rk, 3)
            order = np.argsort(rk * 1e7 - cd)
            idx = idx[order[:width]]
        nb = idx.shape[0]
        for u in range(nb):
            k = idx[u]
            ready[u] = cr[k]
            acc[u] = ca[k]
            parent[i, u] = cp[k]
            choice[i, u] = cj[k]
    X = np.zeros((nb, N), dtype=np.int64)
    for u in range(nb):
        b = u
        for i in range(N - 1, -1, -1):
            X[u, i] = choice[i, b]
            b = parent[i, b]
    return X, acc[:nb].copy(), placements, removed


@njit(cache=True)
def _same(V, a, b, d):
    for q in range(d):
        if V[a, q] != V[b, q]:
            return False
    return True


def children_per_state(inst: Instance, st: EnvState, gate: str, zones=None) -> float:
    """Mean number of QNodes a state is expanded by, used to turn a work budget into a width."""
    rz = root_zones(inst) if zones is None else zones
    if st.spec.is_serial or gate == "rz":
        return float(rz.sum(axis=1).mean())
    if gate == "all":
        return float(inst.F.sum(axis=1).mean())
    outside = (inst.F & ~rz).any(axis=1)
    return float((rz.sum(axis=1) + outside).mean())


def pareto_beam(inst: Instance, st: EnvState, width: int, gate: str = "rz+",
                dominance: bool = True, zones=None) -> BeamResult:
    """Construct up to `width` schedules.

    gate : 'rz'  expand only the root-zone QNodes of a circuit,
           'rz+' the root zone and, per state, the earliest-starting QNode outside it,
           'all' every feasible QNode.
    Under E1 the root zone is exact, so the gate is always 'rz'. `zones` replaces the root-zone mask
    (used by the placebo control); it defaults to the non-dominated QNodes of every circuit.
    """
    spec = st.spec
    rz = root_zones(inst) if zones is None else zones
    code = {"all": 0, "rz+": 1, "rz": 2}[gate]
    if spec.is_serial:
        code = 2
    m = inst.m
    zeros = np.zeros(m)
    ws = st.win_start if spec.outage != "none" else np.zeros((m, 1))
    we = st.win_end if spec.outage != "none" else np.zeros((m, 1))
    ready0 = zeros if st.ready0 is None else np.asarray(st.ready0, dtype=float)
    X, Z, placements, removed = _beam(
        inst.arrival, inst.T, inst.LAM, inst.F, rz, code, spec.is_serial, _OUTAGE[spec.outage],
        ws, we, spec.drift, st.amp if spec.drift else zeros, st.per if spec.drift else zeros + 1.0,
        st.off if spec.drift else zeros, ready0, float(st.c0), int(width), bool(dominance))
    Z = np.column_stack([Z[:, 0], Z[:, 1], Z[:, 2] / inst.n])
    return BeamResult(X, Z, int(placements), int(removed), int(width))


def enumerate_front(inst: Instance, st: EnvState) -> np.ndarray:
    """Exact Pareto set of objective vectors by enumeration of every feasible schedule (small N only)."""
    import itertools
    from .envs import simulate
    from .indicators import pareto_filter
    ranges = [np.flatnonzero(inst.F[i]) for i in range(inst.n)]
    X = np.array(list(itertools.product(*ranges)))
    return pareto_filter(simulate(inst, st, X))
