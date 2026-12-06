"""Rolling-horizon planning with limited information about future arrivals."""
from __future__ import annotations

from dataclasses import replace
from typing import Dict, List, Optional, Sequence

import numpy as np

from .envs import EnvSpec, EnvState, eft_assignment, make_state, simulate
from .indicators import Scaler, hypervolume
from .instances import Instance
from .search import KhejriConfig, Problem, epsilon_rule, run_khejri


def _slice(inst: Instance, lo: int, hi: int) -> Instance:
    return Instance(inst.arrival[lo:hi], inst.qubits[lo:hi], inst.T[lo:hi], inst.LAM[lo:hi],
                    inst.F[lo:hi], inst.fleet, name=f"{inst.name}[{lo}:{hi}]")


def _with_queue(st: EnvState, ready: np.ndarray, c: float) -> EnvState:
    return replace(st, ready0=ready.copy(), c0=float(c))


def _advance(inst: Instance, st: EnvState, x: np.ndarray, ready: np.ndarray, c: float):
    """Queue state after running assignment x of a batch on top of the given state."""
    _, sig, tt, _ = simulate(inst, _with_queue(st, ready, c), x[None, :], detail=True)
    end = sig[0] + tt[0]
    ready = ready.copy()
    for i, j in enumerate(x):
        ready[j] = max(ready[j], end[i])
    return ready, float(end[-1]) if st.spec.is_serial else c


def _summary(inst, st, x, scaler):
    z = simulate(inst, st, x[None, :])[0]
    return z, hypervolume(scaler(z))


def rolling_plan(inst: Instance, spec: EnvSpec, env_seed: int, seeds: Sequence[int],
                 batches: Sequence[int] = (10, 25), pop: int = 40, base_evals: int = 1040,
                 planners: Optional[Dict[str, dict]] = None) -> List[dict]:
    """Compare full-information planning with batch-by-batch planning.

    Circuits are planned in consecutive batches of the given size. When a batch is planned only
    its own circuits and the committed queue state are known; later arrivals are not.
    `planners` maps a label to the KhejriConfig keywords of a planner; the default is KHEJRI.
    """
    planners = planners or {"KHEJRI": {}}
    st = make_state(inst, spec, env_seed)
    full_scaler = Scaler(inst, st)
    rows = []

    def add(method, seed, x, extra=None):
        z, hv1 = _summary(inst, st, x, full_scaler)
        rows.append(dict(instance=inst.name, env=spec.name, method=method, seed=seed,
                         wait=z[0] / inst.n, lat=z[1], lam=z[2], point_hv=hv1, **(extra or {})))

    add("EFT", 0, eft_assignment(inst, st))
    for s in seeds:
        for label, kw in planners.items():
            prob = Problem(inst, st, full_scaler)
            r = run_khejri(prob, KhejriConfig(budget=base_evals, **kw), s)
            add(f"Offline {label}", s, r.X[epsilon_rule(r.Zr)], dict(evals=r.evals))
            for b in batches:
                ready, c = np.zeros(inst.m), 0.0
                chosen, evals = [], 0
                per = pop * max(2, round((base_evals / pop) * b / inst.n))
                for lo in range(0, inst.n, b):
                    sub = _slice(inst, lo, min(lo + b, inst.n))
                    sst = _with_queue(st, ready, c)
                    p = Problem(sub, sst)
                    r = run_khejri(p, KhejriConfig(budget=per, **kw), s + 1000 * lo)
                    x = r.X[epsilon_rule(r.Zr)]
                    chosen.append(x)
                    evals += r.evals
                    ready, c = _advance(sub, st, x, ready, c)
                add(f"Rolling {label} (batch {b})", s, np.concatenate(chosen), dict(evals=evals))
    return rows
