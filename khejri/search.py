"""Evolutionary search: shared machinery, KHEJRI and the baseline schedulers."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from .envs import (EnvState, simulate, eft_assignment, fastest_assignment,
                   min_lambda_assignment, min_min_assignment)
from .indicators import Scaler, hypervolume, nondominated_mask, truncate, REF
from .instances import Instance
from .pruning import weights


# ----------------------------------------------------------------------------------------
# NSGA-II building blocks
# ----------------------------------------------------------------------------------------

def non_dominated_ranks(Z: np.ndarray) -> np.ndarray:
    n = len(Z)
    le = (Z[:, None, :] <= Z[None, :, :]).all(axis=2)
    lt = (Z[:, None, :] < Z[None, :, :]).any(axis=2)
    dom = le & lt                     # dom[a, b]: a dominates b
    count = dom.sum(axis=0)
    rank = np.full(n, -1)
    r = 0
    alive = np.ones(n, dtype=bool)
    while alive.any():
        front = alive & (count == 0)
        if not front.any():
            front = alive.copy()
        rank[front] = r
        alive &= ~front
        count = count - dom[front].sum(axis=0)
        r += 1
    return rank


def crowding(Z: np.ndarray, rank: np.ndarray) -> np.ndarray:
    n, d = Z.shape
    cd = np.zeros(n)
    for r in np.unique(rank):
        idx = np.flatnonzero(rank == r)
        if len(idx) <= 2:
            cd[idx] = np.inf
            continue
        for k in range(d):
            o = idx[np.argsort(Z[idx, k], kind="stable")]
            span = Z[o[-1], k] - Z[o[0], k]
            cd[o[0]] = cd[o[-1]] = np.inf
            if span > 0:
                cd[o[1:-1]] += (Z[o[2:], k] - Z[o[:-2], k]) / span
    return cd


def survive_idx(Z: np.ndarray, size: int) -> np.ndarray:
    """Indices of the `size` survivors of NSGA-II environmental selection (rank, then crowding)."""
    rank = non_dominated_ranks(Z)
    cd = crowding(Z, rank)
    return np.lexsort((-cd, rank))[:size]


def survive(X: np.ndarray, Z: np.ndarray, size: int):
    order = survive_idx(Z, size)
    return X[order], Z[order]


def tournament(rank: np.ndarray, cd: np.ndarray, rng: np.random.Generator) -> int:
    a, b = rng.integers(0, len(rank), size=2)
    if rank[a] != rank[b]:
        return a if rank[a] < rank[b] else b
    return a if cd[a] >= cd[b] else b


# ----------------------------------------------------------------------------------------
# bounded archive
# ----------------------------------------------------------------------------------------

class Archive:
    """Non-dominated archive in scaled objective space; truncated by exclusive hypervolume
    contribution, with the best schedule for each objective always kept."""

    def __init__(self, size: Optional[int] = 50, ref: float = REF):
        self.size, self.ref = size, ref
        self.X = np.zeros((0, 0), dtype=int)
        self.Zs = np.zeros((0, 3))
        self.Zr = np.zeros((0, 3))

    def __len__(self):
        return len(self.Zs)

    def add(self, x: np.ndarray, zs: np.ndarray, zr: np.ndarray) -> bool:
        """Insert one solution; return True if it entered the archive."""
        if len(self.Zs):
            if ((self.Zs <= zs).all(axis=1)).any():      # dominated or duplicate
                return False
            keep = ~((zs <= self.Zs).all(axis=1))
            self.X, self.Zs, self.Zr = self.X[keep], self.Zs[keep], self.Zr[keep]
            self.X = np.vstack([self.X, x[None, :]])
            self.Zs = np.vstack([self.Zs, zs[None, :]])
            self.Zr = np.vstack([self.Zr, zr[None, :]])
        else:
            self.X, self.Zs, self.Zr = x[None, :].copy(), zs[None, :].copy(), zr[None, :].copy()
        if self.size is not None and len(self.Zs) > self.size:
            keep = truncate(self.Zs, self.size, (self.ref,) * 3)
            kept_new = (len(self.Zs) - 1) in keep
            self.X, self.Zs, self.Zr = self.X[keep], self.Zs[keep], self.Zr[keep]
            return kept_new
        return True

    def hv(self) -> float:
        return hypervolume(self.Zs, self.ref)


# ----------------------------------------------------------------------------------------
# run context
# ----------------------------------------------------------------------------------------

@dataclass
class Result:
    method: str
    Zr: np.ndarray                 # raw objectives of the returned front
    Zs: np.ndarray                 # scaled objectives of the returned front
    X: np.ndarray                  # assignments of the returned front
    evals: int
    seconds: float
    trace: List = field(default_factory=list)   # (evaluations, archive hypervolume, elapsed seconds)
    diag: dict = field(default_factory=dict)    # diagnostics: restarts, operator usage


class Problem:
    """An instance, an environment and a counter of simulator work.

    Work is counted in circuit placements, the unit of the queue simulation. One evaluation of a
    complete schedule costs N placements, so `evals` is the work in units of full evaluations and
    a constructive search that places circuits one by one is charged on the same scale.
    """

    def __init__(self, inst: Instance, st: EnvState, scaler: Optional[Scaler] = None):
        self.inst, self.st = inst, st
        self.scaler = scaler or Scaler(inst, st)
        self.work = 0

    @property
    def evals(self):
        """Work in units of full evaluations (an int whenever it is a whole number)."""
        whole, rest = divmod(self.work, self.inst.n)
        return whole if rest == 0 else self.work / self.inst.n

    def charge(self, placements: int) -> None:
        """Charge simulator work done outside `evaluate` (construction by placement)."""
        self.work += int(placements)

    def evaluate(self, X: np.ndarray, detail: bool = False):
        """Evaluate assignments and charge them to the budget.

        This is the only place where a search reads objective values. With detail=True the
        per-circuit contributions (waiting, execution time, error exposure) of every schedule are
        returned as a third array of shape (P, 3, N), so that operators that need them (root
        foraging) read the cache instead of simulating a parent a second time.
        """
        X = np.atleast_2d(X)
        self.work += len(X) * self.inst.n
        if detail:
            Zr, sig, tt, ll = simulate(self.inst, self.st, X, detail=True)
            D = np.stack([sig - self.inst.arrival[None, :], tt, ll], axis=1)
            return Zr, self.scaler(Zr), D
        Zr = simulate(self.inst, self.st, X)
        return Zr, self.scaler(Zr)

    def random_population(self, rng: np.random.Generator, size: int, W: np.ndarray) -> np.ndarray:
        n, m = W.shape
        P = W / W.sum(axis=1, keepdims=True)
        cum = np.cumsum(P, axis=1)
        u = rng.random((size, n, 1))
        X = (u > cum[None, :, :]).sum(axis=2)
        return np.minimum(X, m - 1)


def draw_gene(rng, w_row: np.ndarray) -> int:
    s = w_row.sum()
    return int(rng.choice(len(w_row), p=w_row / s))


# ----------------------------------------------------------------------------------------
# KHEJRI
# ----------------------------------------------------------------------------------------

@dataclass
class KhejriConfig:
    pop: int = 40
    budget: int = 1040
    prune: str = "rz"             # 'rz', 'none' or 'placebo'
    eta: float = 0.1
    seeds: bool = True
    variation: str = "khejri"     # 'khejri' (SRF, TRE, RB), 'nsga2' (uniform crossover, reset mutation) or 'random'
    archive: int = 50
    pc: float = 0.9
    rb_k: int = 3
    pmin: float = 0.1
    gamma: float = 0.3
    beta: float = 0.5
    stagnation: int = 5
    restart_frac: float = 0.3
    eps_rule: float = 0.25
    record_trace: bool = False
    # component switches (all True = the published algorithm). They exist so that every
    # mechanism can be ablated on its own and so that the matched control is exactly textbook
    # NSGA-II when variation='nsga2' and restarts=False.
    restarts: bool = True         # stagnation-triggered restarts from mutated archive members
    use_tre: bool = True          # tail-recombination operator (operator index 1)
    use_rb: bool = True           # root-foraging operator (operator index 2)
    srf: bool = True              # frequency- and load-biased gene redraw (otherwise plain W draw)
    adapt: bool = True            # adaptive operator probabilities (otherwise uniform over enabled ones)
    # phase 1: Pareto beam construction (khejri.beam). Off in the published algorithm.
    beam: bool = False
    beam_share: float = 0.5       # fraction of the work budget spent on construction
    beam_gate: str = "rz+"        # 'rz', 'rz+' or 'all'
    beam_dominance: bool = True   # state dominance inside the beam


def _eft_seed_set(inst, st):
    return [fastest_assignment(inst), min_lambda_assignment(inst), eft_assignment(inst, st)]


def run_khejri(prob: Problem, cfg: KhejriConfig, seed: int, name: str = "KHEJRI") -> Result:
    t0 = time.perf_counter()
    inst, st = prob.inst, prob.st
    rng = np.random.default_rng(seed)
    n, m = inst.n, inst.m
    S = cfg.pop
    W = weights(inst, cfg.prune, cfg.eta, serial=st.spec.is_serial, rng=np.random.default_rng(seed + 31))
    Wsafe = np.where(W.sum(axis=1, keepdims=True) > 0, W, inst.F.astype(float))
    W = Wsafe
    arch = Archive(cfg.archive)
    trace = []

    seed_set = _eft_seed_set(inst, st) if cfg.seeds else []
    if cfg.beam:
        X, Zr, Zs, D, arch_in, info = _construct(prob, cfg, seed_set, S, need_detail_for(cfg) and cfg.beam_share < 1.0, seed)
        need_detail = need_detail_for(cfg)
        adaptive = cfg.variation == "khejri"
        for x, zs, zr in arch_in:
            arch.add(x, zs, zr)
        if cfg.beam_share >= 1.0:           # construction only: no evolutionary phase
            return Result(name, arch.Zr.copy(), arch.Zs.copy(), arch.X.copy(), prob.evals,
                          time.perf_counter() - t0, [], info)
    else:
        X = prob.random_population(rng, S, W)
        for k, sd in enumerate(seed_set):
            X[k] = sd
        adaptive = cfg.variation == "khejri"
        need_detail = need_detail_for(cfg)
        ev = prob.evaluate(X, detail=need_detail)
        Zr, Zs = ev[0], ev[1]
        D = ev[2] if need_detail else None
        for k in range(S):
            arch.add(X[k], Zs[k], Zr[k])
    rbar = np.full(3, 0.5)
    g = 0
    hv_prev = arch.hv()
    if cfg.record_trace:
        trace.append((prob.evals, hv_prev, time.perf_counter() - t0))
    gens = max(0, int((cfg.budget - prob.evals) // S))
    visit = np.zeros((n, m))
    enabled = np.array([True, cfg.use_tre, cfg.use_rb])
    diag = dict(restarts=0, op_srf=0, op_tre=0, op_rb=0)

    for _ in range(gens):
        rank = non_dominated_ranks(Zs)
        cd = crowding(Zs, rank)
        visit[:] = 0.0
        for x in np.vstack([X, arch.X]) if len(arch) else X:
            visit[np.arange(n), x] += 1.0
        p = _operator_probs(rbar, cfg) if cfg.adapt else np.ones(3) / 3.0
        if not enabled.all():
            p = np.where(enabled, p, 0.0)
            p = p / p.sum()
        if adaptive and cfg.adapt and g > 0 and enabled[1]:
            delta = min(1.0, g / cfg.stagnation)
            e = np.array([0.0, 1.0, 0.0])
            p = (1 - cfg.beta * delta) * p + cfg.beta * delta * e
        children, ops = [], []
        n_restart = 0
        if cfg.restarts and g >= cfg.stagnation and len(arch) > 0:
            n_restart = int(round(cfg.restart_frac * S))
            diag["restarts"] += 1
            for _r in range(n_restart):
                base = arch.X[rng.integers(len(arch))].copy()
                genes = rng.choice(n, size=max(2, n // 10), replace=False)
                base = _mutate_genes(base, genes, W, visit, inst, rng, cfg.srf)
                children.append(base)
                ops.append(-1)
            order = np.lexsort((-cd, rank))
            keep_n = S - n_restart
            X, Zr, Zs = X[order[:keep_n]], Zr[order[:keep_n]], Zs[order[:keep_n]]
            if need_detail:
                D = D[order[:keep_n]]
            rank = non_dominated_ranks(Zs)
            cd = crowding(Zs, rank)
            g = 0
        while len(children) < S:
            if adaptive:
                k = int(rng.choice(3, p=p / p.sum()))
                if k == 2:
                    for c in _op_rb(X, D, Zs, rank, cd, prob, W, rng, cfg):
                        children.append(c)
                        ops.append(2)
                else:
                    children.append(_op_srf_tre(k == 1, X, rank, cd, arch, W, visit, inst, rng, cfg))
                    ops.append(k)
            elif cfg.variation == "random":
                # random search over the pruned space: fresh schedules drawn from the sampling weights,
                # with the same seeds, archive and budget as every other variant
                children.append(prob.random_population(rng, 1, W)[0])
                ops.append(0)
            else:
                children.append(_op_nsga2(X, rank, cd, inst, W, rng, cfg))
                ops.append(0)
        children = np.array(children[:S])
        ops = np.array(ops[:S])
        ev = prob.evaluate(children, detail=need_detail)
        Cr, Cs = ev[0], ev[1]
        succ = np.zeros(3)
        used = np.zeros(3)
        for k in range(S):
            entered = arch.add(children[k], Cs[k], Cr[k])
            if ops[k] >= 0:
                used[ops[k]] += 1
                succ[ops[k]] += entered
        for k in range(3):
            if used[k] > 0:
                rbar[k] = (1 - cfg.gamma) * rbar[k] + cfg.gamma * succ[k] / used[k]
        diag["op_srf"] += int(used[0])
        diag["op_tre"] += int(used[1])
        diag["op_rb"] += int(used[2])
        Xa, Za, Ra = np.vstack([X, children]), np.vstack([Zs, Cs]), np.vstack([Zr, Cr])
        order = survive_idx(Za, S)
        X, Zs, Zr = Xa[order], Za[order], Ra[order]
        if need_detail:
            D = np.concatenate([D, ev[2]], axis=0)[order]
        hv_now = arch.hv()
        if hv_now - hv_prev < 1e-3 * max(hv_prev, 1e-12):
            g += 1
        else:
            g = 0
        hv_prev = hv_now
        if cfg.record_trace:
            trace.append((prob.evals, hv_now, time.perf_counter() - t0))

    while cfg.budget - prob.evals >= 1:               # spend the remainder at random
        k = min(S, int(cfg.budget - prob.evals))
        Xr = prob.random_population(rng, k, inst.F.astype(float))
        Cr, Cs = prob.evaluate(Xr)
        for q in range(k):
            arch.add(Xr[q], Cs[q], Cr[q])
        if cfg.record_trace:
            trace.append((prob.evals, arch.hv(), time.perf_counter() - t0))
    return Result(name, arch.Zr.copy(), arch.Zs.copy(), arch.X.copy(), prob.evals,
                  time.perf_counter() - t0, trace, diag)


def need_detail_for(cfg: KhejriConfig) -> bool:
    """Root foraging reads the per-circuit contributions cached with each evaluation."""
    return cfg.variation == "khejri" and cfg.use_rb


def _construct(prob: Problem, cfg: KhejriConfig, seed_set, S: int, detail: bool, seed: int = 0):
    """Phase 1: starting population from the Pareto beam (khejri.beam).

    The heuristic schedules are evaluated and charged like any other evaluation; the beam is
    charged for the circuit placements it simulates. The S schedules with the best non-dominated
    rank and crowding distance start the evolutionary phase, and every non-dominated schedule
    found enters the archive.
    """
    from .beam import pareto_beam, children_per_state
    from .pruning import zones
    inst, st = prob.inst, prob.st
    n = inst.n
    Xh = np.array(seed_set, dtype=int).reshape(len(seed_set), n)
    Zr_h, Zs_h = (prob.evaluate(Xh) if len(Xh) else (np.zeros((0, 3)), np.zeros((0, 3))))
    cap = cfg.beam_share * cfg.budget * n - prob.work
    Z = zones(inst, cfg.prune, np.random.default_rng(seed + 31))
    cps = children_per_state(inst, st, cfg.beam_gate, Z)
    width = int(max(S, cap / (n * cps)))
    br = pareto_beam(inst, st, width, cfg.beam_gate, cfg.beam_dominance, Z)
    prob.charge(br.placements)
    Xa = np.vstack([Xh, br.X]) if len(Xh) else br.X
    Zr = np.vstack([Zr_h, br.Z])
    Zs = prob.scaler(Zr)
    arch_in = [(Xa[k], Zs[k], Zr[k]) for k in np.flatnonzero(nondominated_mask(Zs))]
    keep = survive_idx(Zs, S)
    X, Zr, Zs = Xa[keep], Zr[keep], Zs[keep]
    D = None
    if detail:
        Zr, Zs, D = prob.evaluate(X, detail=True)
    info = dict(beam_width=br.width, beam_states=len(br.X), beam_placements=br.placements,
                beam_removed=br.removed)
    return X, Zr, Zs, D, arch_in, info


def _operator_probs(rbar: np.ndarray, cfg: KhejriConfig) -> np.ndarray:
    k = len(rbar)
    return cfg.pmin + (1 - k * cfg.pmin) * rbar / rbar.sum()


def _mutate_genes(x, genes, W, visit, inst, rng, srf: bool = True):
    """Redraw the given genes with the SRF probabilities (frequency- and load-biased).
    With srf=False the genes are redrawn from the sampling weights only."""
    n, m = W.shape
    load = np.zeros(m)
    np.add.at(load, x, inst.T[np.arange(n), x])
    lbar = max(load.mean(), 1e-12)
    for i in genes:
        w = W[i] / (1.0 + visit[i]) / (1.0 + load / lbar) if srf else W[i]
        if w.sum() <= 0:
            w = W[i]
        x[i] = draw_gene(rng, w)
    return x


def _op_srf_tre(use_tre, X, rank, cd, arch, W, visit, inst, rng, cfg):
    n = X.shape[1]
    a = tournament(rank, cd, rng)
    b = tournament(rank, cd, rng)
    child = X[a].copy()
    if rng.random() < cfg.pc:
        mask = rng.random(n) < 0.5
        child = np.where(mask, X[a], X[b])
    if use_tre and len(arch) > 0:
        ell = int(rng.integers(2, max(3, n // 5) + 1))
        start = int(rng.integers(0, n - ell + 1))
        if len(arch) > 1:
            i, j = rng.integers(0, len(arch), size=2)
            c = arch_crowding(arch)
            donor = i if c[i] >= c[j] else j
        else:
            donor = 0
        child[start:start + ell] = arch.X[donor][start:start + ell]
    genes = np.flatnonzero(rng.random(n) < 1.0 / n)
    return _mutate_genes(child, genes, W, visit, inst, rng, cfg.srf)


def arch_crowding(arch: Archive) -> np.ndarray:
    Z = arch.Zs
    return crowding(Z, np.zeros(len(Z), dtype=int))


def _op_rb(X, D, Zs, rank, cd, prob, W, rng, cfg):
    """Root foraging: move one circuit, chosen in proportion to its contribution to one objective.
    D holds the per-circuit contributions cached when each schedule was evaluated, so no
    schedule is simulated a second time."""
    inst = prob.inst
    n, m = inst.n, inst.m
    a = tournament(rank, cd, rng)
    x = X[a]
    obj = int(rng.integers(3))
    contrib = D[a, obj]
    contrib = np.maximum(contrib, 0) + 1e-12
    i = int(rng.choice(n, p=contrib / contrib.sum()))
    cand = np.flatnonzero((W[i] > 0) & (np.arange(m) != x[i]))
    if len(cand) == 0:
        cand = np.flatnonzero(inst.F[i] & (np.arange(m) != x[i]))
    if len(cand) == 0:
        return [x.copy()]
    load = np.zeros(m)
    np.add.at(load, x, inst.T[np.arange(n), x])
    if obj == 0:
        w = W[i, cand] / inst.T[i, cand]
    elif obj == 1:
        w = W[i, cand] / inst.LAM[i, cand]
    else:
        w = W[i, cand] / (1.0 + load[cand])
    w = np.where(w > 0, w, 1e-12)
    k = min(cfg.rb_k, len(cand))
    pick = rng.choice(cand, size=k, replace=False, p=w / w.sum())
    out = []
    for j in pick:
        c = x.copy()
        c[i] = j
        out.append(c)
    return out


def _op_nsga2(X, rank, cd, inst, W, rng, cfg):
    n = X.shape[1]
    a = tournament(rank, cd, rng)
    b = tournament(rank, cd, rng)
    child = X[a].copy()
    if rng.random() < cfg.pc:
        child = np.where(rng.random(n) < 0.5, X[a], X[b])
    genes = np.flatnonzero(rng.random(n) < 1.0 / n)
    for i in genes:
        child[i] = draw_gene(rng, W[i])
    return child


# ----------------------------------------------------------------------------------------
# baselines
# ----------------------------------------------------------------------------------------

@dataclass
class NsgaConfig:
    pop: int = 40
    budget: int = 1040
    crossover: str = "uniform"    # 'uniform' or 'two_point'
    prune: str = "none"           # 'none' or 'rz' (sampling weights for random draws)
    eta: float = 0.1
    eft_seed: bool = True
    archive: Optional[int] = None  # None keeps every non-dominated schedule found
    pc: float = 0.9
    record_trace: bool = False


def run_nsga2(prob: Problem, cfg: NsgaConfig, seed: int, name: str = "NSGA-II") -> Result:
    """NSGA-II. With archive=None it returns every non-dominated schedule it evaluated."""
    t0 = time.perf_counter()
    inst, st = prob.inst, prob.st
    rng = np.random.default_rng(seed)
    n, S = inst.n, cfg.pop
    W = weights(inst, cfg.prune, cfg.eta, serial=st.spec.is_serial)
    arch = Archive(cfg.archive)
    trace = []
    X = prob.random_population(rng, S, W)
    if cfg.eft_seed:
        X[0] = eft_assignment(inst, st)
    Zr, Zs = prob.evaluate(X)
    for k in range(S):
        arch.add(X[k], Zs[k], Zr[k])
    if cfg.record_trace:
        trace.append((prob.evals, arch.hv(), time.perf_counter() - t0))
    gens = (cfg.budget - S) // S
    for _ in range(gens):
        rank = non_dominated_ranks(Zs)
        cd = crowding(Zs, rank)
        kids = []
        while len(kids) < S:
            a, b = tournament(rank, cd, rng), tournament(rank, cd, rng)
            child = X[a].copy()
            if rng.random() < cfg.pc:
                if cfg.crossover == "uniform":
                    child = np.where(rng.random(n) < 0.5, X[a], X[b])
                else:
                    i, j = sorted(rng.integers(0, n, size=2))
                    child[i:j + 1] = X[b][i:j + 1]
            for i in np.flatnonzero(rng.random(n) < 1.0 / n):
                child[i] = draw_gene(rng, W[i])
            kids.append(child)
        kids = np.array(kids)
        Cr, Cs = prob.evaluate(kids)
        for k in range(S):
            arch.add(kids[k], Cs[k], Cr[k])
        X, Zs = survive(np.vstack([X, kids]), np.vstack([Zs, Cs]), S)
        if cfg.record_trace:
            trace.append((prob.evals, arch.hv(), time.perf_counter() - t0))
    return Result(name, arch.Zr.copy(), arch.Zs.copy(), arch.X.copy(), prob.evals,
                  time.perf_counter() - t0, trace)


def run_random(prob: Problem, budget: int, seed: int, name: str = "Random search") -> Result:
    t0 = time.perf_counter()
    inst, st = prob.inst, prob.st
    rng = np.random.default_rng(seed)
    arch = Archive(None)
    first = eft_assignment(inst, st)
    Zr, Zs = prob.evaluate(first)
    arch.add(first, Zs[0], Zr[0])
    while prob.evals < budget:
        k = min(64, budget - prob.evals)
        X = prob.random_population(rng, k, inst.F.astype(float))
        Zr, Zs = prob.evaluate(X)
        for q in range(k):
            arch.add(X[q], Zs[q], Zr[q])
    return Result(name, arch.Zr.copy(), arch.Zs.copy(), arch.X.copy(), prob.evals,
                  time.perf_counter() - t0)


def run_portfolio(prob: Problem, name: str = "Heuristic portfolio") -> Result:
    t0 = time.perf_counter()
    inst, st = prob.inst, prob.st
    X = np.array([fastest_assignment(inst), min_lambda_assignment(inst),
                  eft_assignment(inst, st), min_min_assignment(inst, st)])
    Zr, Zs = prob.evaluate(X)
    keep = nondominated_mask(Zs)
    return Result(name, Zr[keep], Zs[keep], X[keep], prob.evals, time.perf_counter() - t0)


def run_eft(prob: Problem, name: str = "EFT") -> Result:
    t0 = time.perf_counter()
    x = eft_assignment(prob.inst, prob.st)
    Zr, Zs = prob.evaluate(x)
    return Result(name, Zr, Zs, x[None, :], prob.evals, time.perf_counter() - t0)


# ----------------------------------------------------------------------------------------
# decision rules
# ----------------------------------------------------------------------------------------

def epsilon_rule(Zr: np.ndarray, eps: float = 0.25) -> int:
    """Index of the schedule with the lowest error exposure among those whose waiting time is
    within eps of the front's own range."""
    w = Zr[:, 0]
    lim = w.min() + eps * (w.max() - w.min())
    ok = np.flatnonzero(w <= lim + 1e-12)
    return int(ok[np.argmin(Zr[ok, 2])])


def aasf_rule(Zr: np.ndarray, rho: float = 1e-4) -> int:
    lo, hi = Zr.min(axis=0), Zr.max(axis=0)
    z = (Zr - lo) / np.maximum(hi - lo, 1e-12)
    om = 1.0 / 3.0
    score = (z / om).max(axis=1) + rho * (z / om).sum(axis=1)
    return int(np.argmin(score))
