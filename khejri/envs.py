"""Queue models and objective evaluation for the environments E1-E4 and their variants."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .instances import Instance


@dataclass(frozen=True)
class EnvSpec:
    """Description of an environment.

    queue   : 'serial' (one global server) or 'node' (one FIFO queue per QNode)
    outage  : 'none', 'start' (a start inside a window is moved to its end) or
              'overlap' (a start whose run would overlap a window is moved to its end)
    drift   : calibration drift of the error exposure
    """
    name: str
    queue: str = "node"
    outage: str = "none"
    drift: bool = False
    windows: tuple = (1, 2)          # number of windows per QNode, inclusive range
    duration: tuple = (0.05, 0.15)   # window duration as a fraction of H
    amplitude: float = 1.5           # drift amplitude upper bound
    period: tuple = (0.3, 1.0)       # drift period as a fraction of H

    @property
    def is_serial(self) -> bool:
        return self.queue == "serial"


E1 = EnvSpec("E1", queue="serial")
E2 = EnvSpec("E2")
E3 = EnvSpec("E3", outage="start")
E4 = EnvSpec("E4", drift=True)
E3_OVERLAP = EnvSpec("E3o", outage="overlap")
STANDARD = {"E1": E1, "E2": E2, "E3": E3, "E4": E4, "E3o": E3_OVERLAP}


@dataclass
class EnvState:
    """Random environment parameters (outage windows, drift) drawn for one instance."""
    spec: EnvSpec
    win_start: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    win_end: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    amp: Optional[np.ndarray] = None
    per: Optional[np.ndarray] = None
    off: Optional[np.ndarray] = None
    ready0: Optional[np.ndarray] = None     # initial QNode ready times (rolling-horizon planning)
    c0: float = 0.0                          # initial completion time of the serial server


def make_state(inst: Instance, spec: EnvSpec, seed: int = 0) -> EnvState:
    rng = np.random.default_rng(10_000 + seed)
    m, h = inst.m, inst.horizon()
    st = EnvState(spec)
    if spec.outage != "none":
        kmax = spec.windows[1]
        ws = np.zeros((m, kmax))
        we = np.zeros((m, kmax))
        for j in range(m):
            k = int(rng.integers(spec.windows[0], spec.windows[1] + 1))
            b = np.sort(rng.uniform(0.0, h, size=k))
            d = rng.uniform(spec.duration[0] * h, spec.duration[1] * h, size=k)
            ws[j, :k] = b
            we[j, :k] = b + d
        st.win_start, st.win_end = ws, we
    if spec.drift:
        st.amp = rng.uniform(0.0, spec.amplitude, size=m)
        st.per = rng.uniform(spec.period[0] * h, spec.period[1] * h, size=m)
        st.off = rng.uniform(0.0, h, size=m)
    return st


def _push_outages(s, t, j, st: EnvState):
    """Move start times out of maintenance windows (arrays are per population member)."""
    ws, we = st.win_start[j], st.win_end[j]       # (P, K)
    for k in range(ws.shape[1]):
        if st.spec.outage == "start":
            hit = (s >= ws[:, k]) & (s < we[:, k])
        else:
            hit = (s < we[:, k]) & (s + t > ws[:, k]) & (we[:, k] > ws[:, k])
        s = np.where(hit, we[:, k], s)
    return s


def simulate(inst: Instance, st: EnvState, X: np.ndarray, detail: bool = False):
    """Evaluate a population of assignments.

    X is an (P, N) integer array. Returns an (P, 3) array with the total waiting time, the
    total execution time and the mean error exposure. With detail=True also returns the
    (P, N) start times, execution times and error exposures.
    """
    X = np.atleast_2d(X)
    p, n = X.shape
    rows = np.arange(p)
    a, T, LAM, spec = inst.arrival, inst.T, inst.LAM, st.spec
    wait = np.zeros(p)
    lam_sum = np.zeros(p)
    t_sum = np.zeros(p)
    if detail:
        sig = np.empty((p, n))
        tt = np.empty((p, n))
        ll = np.empty((p, n))
    c = np.full(p, st.c0)
    ready = np.zeros((p, inst.m)) if st.ready0 is None else np.tile(st.ready0, (p, 1))
    for i in range(n):
        j = X[:, i]
        t = T[i, j]
        lam = LAM[i, j]
        if spec.is_serial:
            s = np.maximum(a[i], c)
        else:
            s = np.maximum(a[i], ready[rows, j])
            if spec.outage != "none":
                s = _push_outages(s, t, j, st)
        if spec.drift:
            phi = np.mod(s + st.off[j], st.per[j]) / st.per[j]
            lam = lam * (1.0 + st.amp[j] * phi)
        end = s + t
        if spec.is_serial:
            c = end
        else:
            ready[rows, j] = end
        wait += s - a[i]
        t_sum += t
        lam_sum += lam
        if detail:
            sig[:, i], tt[:, i], ll[:, i] = s, t, lam
    Z = np.stack([wait, t_sum, lam_sum / n], axis=1)
    if detail:
        return Z, sig, tt, ll
    return Z


def evaluate_one(inst: Instance, st: EnvState, x: np.ndarray) -> np.ndarray:
    return simulate(inst, st, x[None, :])[0]


# ----------------------------------------------------------------------------------------
# constructive schedules
# ----------------------------------------------------------------------------------------

def fastest_assignment(inst: Instance) -> np.ndarray:
    return np.where(inst.F, inst.T, np.inf).argmin(axis=1)


def slowest_assignment(inst: Instance) -> np.ndarray:
    return np.where(inst.F, inst.T, -np.inf).argmax(axis=1)


def min_lambda_assignment(inst: Instance) -> np.ndarray:
    return np.where(inst.F, inst.LAM, np.inf).argmin(axis=1)


def max_lambda_assignment(inst: Instance) -> np.ndarray:
    return np.where(inst.F, inst.LAM, -np.inf).argmax(axis=1)


def eft_assignment(inst: Instance, st: EnvState) -> np.ndarray:
    """Each circuit, in arrival order, goes to the QNode on which it would finish first."""
    spec = st.spec
    n, m = inst.n, inst.m
    x = np.empty(n, dtype=int)
    ready = np.zeros(m) if st.ready0 is None else st.ready0.copy()
    c = st.c0
    for i in range(n):
        t = inst.T[i]
        if spec.is_serial:
            s = np.full(m, max(inst.arrival[i], c))
        else:
            s = np.maximum(inst.arrival[i], ready)
            if spec.outage != "none":
                for k in range(st.win_start.shape[1]):
                    if spec.outage == "start":
                        hit = (s >= st.win_start[:, k]) & (s < st.win_end[:, k])
                    else:
                        hit = (s < st.win_end[:, k]) & (s + t > st.win_start[:, k]) & (st.win_end[:, k] > st.win_start[:, k])
                    s = np.where(hit, st.win_end[:, k], s)
        fin = np.where(inst.F[i], s + t, np.inf)
        j = int(fin.argmin())
        x[i] = j
        if spec.is_serial:
            c = fin[j]
        else:
            ready[j] = fin[j]
    return x


def min_min_assignment(inst: Instance, st: EnvState) -> np.ndarray:
    """Min-Min on completion times under per-device ready times (arrivals respected)."""
    n, m = inst.n, inst.m
    x = np.full(n, -1, dtype=int)
    ready = np.zeros(m) if st.ready0 is None else st.ready0.copy()
    todo = np.ones(n, dtype=bool)
    for _ in range(n):
        start = np.maximum(inst.arrival[:, None], ready[None, :])
        fin = np.where(inst.F, start + inst.T, np.inf)
        fin[~todo] = np.inf
        i, j = np.unravel_index(np.argmin(fin), fin.shape)
        x[i] = j
        ready[j] = fin[i, j]
        todo[i] = False
    return x
