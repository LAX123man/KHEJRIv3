"""Plant-inspired metaheuristics and MOEA/D as comparison baselines.

FOA   Forest Optimization Algorithm        Ghaemi & Feizi-Derakhshi (2014), Expert Syst. Appl. 41(15)
PA    Photosynthesis Algorithm             Murase (2000), Adv. Eng. Softw. 31(5)
IWO   Invasive Weed Optimization           Mehrabian & Lucas (2006), Ecol. Inform. 1(4)
APOA  Artificial Plant Optimization        Cui, Cai et al. (2013), Int. J. Bio-Inspired Comput. 5(4)
ARFO  Artificial Root Foraging Optimizer   Ma, Zhu et al. (2014/2015), Appl. Soft Comput.
RTO   Rooted Tree Optimization             Labbi, Attous et al. (2016), Int. J. Electr. Power Energy Syst. 84
TPO   Tree Physiology Optimization         Halim & Ismail (2017/2019), J. Intell. Syst.
MOEA/D                                     Zhang & Li (2007), IEEE Trans. Evol. Comput. 11(6)

The plant methods are continuous optimisers. A schedule is encoded as a matrix of random keys in
[0, 1]^(N x M) and decoded by giving each circuit the feasible QNode with the largest key, which is
the bridge applied to every one of them. They minimise the mean of the three scaled objectives and
return the non-dominated set of every schedule they decoded. Operators follow the published forms;
PA is stated in its source as a finite-element inverse problem, so the operational form below
(two pools, a light schedule, translocation and photorespiration) is the one used here.

Every contraction schedule is a function of the consumed share of the common budget.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from itertools import combinations
from typing import Optional

import numpy as np

from .search import Archive, Problem, Result


@dataclass
class PlantParams:
    pop: int = 30
    archive: int = 50
    # FOA
    life_time: int = 6
    local_changes: int = 2
    global_changes: int = 2
    transfer_rate: float = 0.1
    area_limit: int = 30
    # PA
    pga_fraction: float = 0.5
    photorespiration: float = 0.05
    # IWO
    seed_min: int = 1
    seed_max: int = 5
    sigma_init: float = 0.30
    sigma_final: float = 0.002
    modulation: float = 3.0
    pop_max: int = 40
    # APOA
    apical_dominance: float = 0.30
    # ARFO
    main_root_fraction: float = 0.30
    branch_min: int = 1
    branch_max: int = 4
    mortality: float = 0.10
    # RTO
    c_wet: float = 0.60
    c_rand: float = 0.30
    c_self: float = 0.10
    wet_floor: float = 0.05
    # TPO
    shoots: int = 15
    roots: int = 15
    nutrient_rate: float = 0.50
    absorb_rate: float = 0.50


class _OutOfBudget(Exception):
    pass


class _KeyOptimiser:
    """Random-key encoding, budget accounting and the archive shared by the plant methods."""

    name = "plant"

    def __init__(self, prob: Problem, budget: int, seed: int, pp: PlantParams):
        self.prob, self.budget, self.pp = prob, budget, pp
        self.rng = np.random.default_rng(seed)
        inst = prob.inst
        self.n, self.m = inst.n, inst.m
        self.dim = self.n * self.m
        self.mask = inst.F
        self.arch = Archive(pp.archive)
        self.best_x: Optional[np.ndarray] = None
        self.best_f = np.inf
        self.decoded = set()

    def random_x(self) -> np.ndarray:
        return self.rng.random(self.dim)

    def decode(self, x: np.ndarray) -> np.ndarray:
        keys = np.where(self.mask, np.asarray(x).reshape(self.n, self.m), -1.0)
        return keys.argmax(axis=1)

    @staticmethod
    def clip(x: np.ndarray) -> np.ndarray:
        return np.clip(x, 0.0, 1.0)

    def progress(self) -> float:
        return min(1.0, self.prob.evals / max(1, self.budget))

    def fit(self, x: np.ndarray) -> float:
        if self.prob.evals >= self.budget:
            raise _OutOfBudget
        a = self.decode(x)
        self.decoded.add(a.tobytes())
        zr, zs = self.prob.evaluate(a)
        self.arch.add(a, zs[0], zr[0])
        f = float(zs[0].mean())
        if f < self.best_f:
            self.best_f, self.best_x = f, np.array(x, copy=True)
        return f

    def fit_many(self, X) -> np.ndarray:
        return np.array([self.fit(x) for x in X])

    def search(self) -> None:
        raise NotImplementedError

    def run(self) -> Result:
        t0 = time.perf_counter()
        try:
            self.search()
        except _OutOfBudget:
            pass
        while self.prob.evals < self.budget:
            self.fit(self.random_x())
        diag = {"unique_decoded": len(self.decoded),
                "neutral_fraction": 1.0 - len(self.decoded) / max(1, self.prob.evals)}
        a = self.arch
        return Result(self.name, a.Zr.copy(), a.Zs.copy(), a.X.copy(), self.prob.evals,
                      time.perf_counter() - t0, [], diag)

    def _span(self, fit: np.ndarray):
        lo, hi = float(np.min(fit)), float(np.max(fit))
        return lo, hi, max(hi - lo, 1e-12)


class FOA(_KeyOptimiser):
    name = "FOA"

    def search(self) -> None:
        pp = self.pp
        forest = [self.random_x() for _ in range(pp.pop)]
        age = np.zeros(len(forest), int)
        fit = self.fit_many(forest)
        while True:
            new, new_fit = [], []
            for idx in np.flatnonzero(age == 0):
                for _ in range(pp.local_changes):
                    child = forest[idx].copy()
                    v = int(self.rng.integers(self.dim))
                    child[v] = np.clip(child[v] + self.rng.uniform(-0.25, 0.25), 0.0, 1.0)
                    new.append(child)
                    new_fit.append(self.fit(child))
            age = age + 1
            if new:
                forest.extend(new)
                fit = np.concatenate([fit, np.array(new_fit)])
                age = np.concatenate([age, np.zeros(len(new), int)])
            candidates = [forest[i] for i in np.flatnonzero(age > pp.life_time)]
            keep = np.flatnonzero(age <= pp.life_time)
            if keep.size == 0:
                keep = np.array([int(np.argmin(fit))])
            forest = [forest[i] for i in keep]
            fit, age = fit[keep], age[keep]
            if len(forest) > pp.area_limit:
                order = np.argsort(fit)
                candidates.extend(forest[i] for i in order[pp.area_limit:])
                order = order[:pp.area_limit]
                forest = [forest[i] for i in order]
                fit, age = fit[order], age[order]
            if candidates:
                count = max(1, int(round(pp.transfer_rate * len(candidates))))
                pick = np.atleast_1d(self.rng.choice(len(candidates), size=min(count, len(candidates)),
                                                     replace=False))
                for c in pick:
                    tree = candidates[int(c)].copy()
                    for v in self.rng.choice(self.dim, size=pp.global_changes, replace=False):
                        tree[int(v)] = self.rng.random()
                    forest.append(tree)
                    fit = np.append(fit, self.fit(tree))
                    age = np.append(age, 0)
            age[int(np.argmin(fit))] = 0


class PA(_KeyOptimiser):
    name = "PA"

    def search(self) -> None:
        pp = self.pp
        n_pga = max(1, int(pp.pga_fraction * pp.pop))
        pga = [self.random_x() for _ in range(n_pga)]
        dhap = [self.random_x() for _ in range(max(1, pp.pop - n_pga))]
        f_pga = self.fit_many(pga)
        f_dhap = self.fit_many(dhap)
        while True:
            light = 1.0 - self.progress()
            for i in range(len(dhap)):
                c = self.clip(dhap[i] + light * self.rng.random(self.dim) * (self.best_x - dhap[i]))
                fc = self.fit(c)
                if fc <= f_dhap[i]:
                    dhap[i], f_dhap[i] = c, fc
            for i in range(len(pga)):
                partner = dhap[int(self.rng.integers(len(dhap)))]
                c = self.clip(pga[i] + (1.0 - light) * self.rng.random(self.dim) * (partner - pga[i]))
                fc = self.fit(c)
                if fc <= f_pga[i]:
                    pga[i], f_pga[i] = c, fc
            for pool, fs in ((pga, f_pga), (dhap, f_dhap)):
                for i in range(len(pool)):
                    if self.rng.random() < pp.photorespiration:
                        pool[i] = self.random_x()
                        fs[i] = self.fit(pool[i])


class IWO(_KeyOptimiser):
    name = "IWO"

    def search(self) -> None:
        pp = self.pp
        weeds = [self.random_x() for _ in range(pp.pop)]
        fit = self.fit_many(weeds)
        while True:
            t = self.progress()
            sigma = ((1.0 - t) ** pp.modulation) * (pp.sigma_init - pp.sigma_final) + pp.sigma_final
            lo, hi, span = self._span(fit)
            seeds, seed_fit = [], []
            for i, weed in enumerate(weeds):
                ratio = (hi - fit[i]) / span
                count = int(round(pp.seed_min + ratio * (pp.seed_max - pp.seed_min)))
                for _ in range(max(0, count)):
                    s = self.clip(weed + self.rng.normal(0.0, sigma, self.dim))
                    seeds.append(s)
                    seed_fit.append(self.fit(s))
            if seeds:
                weeds.extend(seeds)
                fit = np.concatenate([fit, np.array(seed_fit)])
            if len(weeds) > pp.pop_max:
                order = np.argsort(fit)[:pp.pop_max]
                weeds = [weeds[i] for i in order]
                fit = fit[order]


class APOA(_KeyOptimiser):
    name = "APOA"

    def search(self) -> None:
        pp = self.pp
        branches = [self.random_x() for _ in range(pp.pop)]
        fit = self.fit_many(branches)
        while True:
            lo, hi, span = self._span(fit)
            growth = (hi - fit) / span
            ranks = np.argsort(np.argsort(fit)) / max(1, len(fit) - 1)
            for i in range(len(branches)):
                c = self.clip(branches[i] + growth[i] * self.rng.random(self.dim)
                              * (self.best_x - branches[i]))
                fc = self.fit(c)
                if fc <= fit[i]:
                    branches[i], fit[i] = c, fc
                if self.rng.random() < pp.apical_dominance * ranks[i]:
                    c = self.clip(self.best_x + self.rng.normal(0.0, 0.1, self.dim))
                    branches[i], fit[i] = c, self.fit(c)


class ARFO(_KeyOptimiser):
    name = "ARFO"

    def search(self) -> None:
        pp = self.pp
        roots = [self.random_x() for _ in range(pp.pop)]
        fit = self.fit_many(roots)
        while True:
            lo, hi, span = self._span(fit)
            auxin = (hi - fit) / span
            auxin = auxin / max(auxin.sum(), 1e-12)
            order = np.argsort(-auxin)
            n_main = max(1, int(pp.main_root_fraction * len(roots)))
            main, lateral = order[:n_main], order[n_main:]
            step = 0.30 * (1.0 - self.progress()) + 0.02
            new, new_fit = [], []
            for i in main:
                c = self.clip(roots[i] + self.rng.random(self.dim) * (self.best_x - roots[i]))
                fc = self.fit(c)
                if fc <= fit[i]:
                    roots[i], fit[i] = c, fc
                branches = int(round(pp.branch_min + auxin[i] * len(roots) * (pp.branch_max - pp.branch_min)))
                for _ in range(max(0, min(branches, pp.branch_max))):
                    b = self.clip(roots[i] + self.rng.normal(0.0, step, self.dim))
                    new.append(b)
                    new_fit.append(self.fit(b))
            for i in lateral:
                c = self.clip(roots[i] + self.rng.uniform(-step, step, self.dim))
                fc = self.fit(c)
                if fc <= fit[i]:
                    roots[i], fit[i] = c, fc
            if new:
                roots.extend(new)
                fit = np.concatenate([fit, np.array(new_fit)])
            dead = int(pp.mortality * len(roots))
            if dead:
                for i in np.argsort(fit)[-dead:]:
                    roots[i] = self.random_x()
                    fit[i] = self.fit(roots[i])
            if len(roots) > pp.pop:
                order = np.argsort(fit)[:pp.pop]
                roots = [roots[i] for i in order]
                fit = fit[order]


class RTO(_KeyOptimiser):
    name = "RTO"

    def search(self) -> None:
        pp = self.pp
        roots = [self.random_x() for _ in range(pp.pop)]
        fit = self.fit_many(roots)
        while True:
            damp = 1.0 - self.progress()
            lo, hi, span = self._span(fit)
            wet = pp.wet_floor + (1.0 - pp.wet_floor) * (hi - fit) / span
            wettest = roots[int(np.argmin(fit))]
            for i in range(len(roots)):
                other = roots[int(self.rng.integers(len(roots)))]
                cands = [
                    self.clip(wettest + pp.c_wet * self.rng.random(self.dim) * wet[i] * damp),
                    self.clip(other + pp.c_rand * self.rng.random(self.dim) * wet[i] * damp),
                    self.clip(roots[i] + pp.c_self * self.rng.random(self.dim) * wet[i] * damp),
                ]
                fs = [self.fit(c) for c in cands]
                k = int(np.argmin(fs))
                if fs[k] <= fit[i]:
                    roots[i], fit[i] = cands[k], fs[k]


class TPO(_KeyOptimiser):
    name = "TPO"

    def search(self) -> None:
        pp = self.pp
        shoots = [self.random_x() for _ in range(pp.shoots)]
        roots = [self.random_x() for _ in range(pp.roots)]
        f_sh = self.fit_many(shoots)
        f_rt = self.fit_many(roots)
        while True:
            best_root = roots[int(np.argmin(f_rt))]
            for i in range(len(shoots)):
                c = self.clip(shoots[i] + pp.nutrient_rate * self.rng.random(self.dim)
                              * (best_root - shoots[i]))
                fc = self.fit(c)
                if fc <= f_sh[i]:
                    shoots[i], f_sh[i] = c, fc
            best_shoot = shoots[int(np.argmin(f_sh))]
            for i in range(len(roots)):
                c = self.clip(roots[i] + pp.absorb_rate * self.rng.random(self.dim)
                              * (best_shoot - roots[i]))
                fc = self.fit(c)
                if fc <= f_rt[i]:
                    roots[i], f_rt[i] = c, fc
            i = int(np.argmax(f_sh))
            shoots[i] = self.random_x()
            f_sh[i] = self.fit(shoots[i])
            i = int(np.argmax(f_rt))
            roots[i] = self.random_x()
            f_rt[i] = self.fit(roots[i])


PLANT_METHODS = {"FOA": FOA, "PA": PA, "IWO": IWO, "APOA": APOA, "ARFO": ARFO, "RTO": RTO, "TPO": TPO}


def run_plant(prob: Problem, name: str, budget: int, seed: int,
              params: Optional[PlantParams] = None) -> Result:
    return PLANT_METHODS[name](prob, budget, seed, params or PlantParams()).run()


# ----------------------------------------------------------------------------------------
# MOEA/D
# ----------------------------------------------------------------------------------------

def das_dennis(k: int, target: int) -> np.ndarray:
    """Weight vectors of the largest simplex lattice with at most `target` points."""
    best, h = None, 1
    while True:
        points = list(combinations(range(h + k - 1), k - 1))
        if len(points) > target and best is not None:
            return best
        rows = []
        for c in points:
            prev, w = -1, []
            for x in c:
                w.append(x - prev - 1)
                prev = x
            w.append(h + k - 2 - prev)
            rows.append(w)
        best = np.maximum(np.array(rows, float) / h, 1e-6)
        if len(points) > target:
            return best
        h += 1


def tchebycheff(Zs: np.ndarray, w: np.ndarray, ideal: np.ndarray, rho: float = 0.02) -> np.ndarray:
    d = w[None, :] * np.abs(Zs - ideal[None, :])
    return d.max(axis=1) + rho * d.sum(axis=1)


@dataclass
class MoeadConfig:
    pop: int = 40
    budget: int = 1040
    neighbours: int = 8
    max_replace: int = 2
    delta: float = 0.9
    redraw_frac: float = 0.2
    inherit_frac: float = 0.1


def run_moead(prob: Problem, cfg: MoeadConfig, seed: int, name: str = "MOEA/D") -> Result:
    """Tchebycheff MOEA/D with neighbourhood replacement; offspring come from one of four
    discrete operators chosen uniformly (neighbour inheritance, uniform crossover, two redraws)."""
    t0 = time.perf_counter()
    inst = prob.inst
    rng = np.random.default_rng(seed)
    n = inst.n
    feas = [np.flatnonzero(inst.F[i]) for i in range(n)]
    W = das_dennis(3, cfg.pop)
    S = len(W)
    dist = ((W[:, None, :] - W[None, :, :]) ** 2).sum(axis=2)
    B = np.argsort(dist, axis=1)[:, :min(cfg.neighbours, S)]
    arch = Archive(50)

    X = np.stack([rng.choice(f, size=S) for f in feas], axis=1)
    Zr, Zs = prob.evaluate(X)
    for k in range(S):
        arch.add(X[k], Zs[k], Zr[k])
    ideal = Zs.min(axis=0)

    def child_of(j, pool):
        child = X[j].copy()
        op = int(rng.integers(4))
        if op == 0:
            idx = rng.choice(n, size=max(1, int(cfg.redraw_frac * n)), replace=False)
            for t in idx:
                child[t] = rng.choice(feas[t])
        elif op == 1:
            elite = X[pool[rng.integers(len(pool))]]
            idx = rng.choice(n, size=max(1, int(cfg.inherit_frac * n)), replace=False)
            child[idx] = elite[idx]
        elif op == 2:
            other = X[pool[rng.integers(len(pool))]]
            take = rng.random(n) < 0.5
            child[take] = other[take]
        else:
            idx = rng.choice(n, size=max(1, int(2 * cfg.redraw_frac * n)), replace=False)
            for t in idx:
                child[t] = rng.choice(feas[t])
        return child

    while prob.evals < cfg.budget:
        count = int(min(S, round(cfg.budget - prob.evals)))
        pools = [B[j] if rng.random() < cfg.delta else np.arange(S) for j in range(count)]
        kids = np.array([child_of(j, pools[j]) for j in range(count)])
        Kr, Ks = prob.evaluate(kids)
        ideal = np.minimum(ideal, Ks.min(axis=0))
        for j in range(count):
            order = rng.permutation(pools[j])
            replaced = 0
            for q in order:
                if replaced >= cfg.max_replace:
                    break
                if (tchebycheff(Ks[j][None, :], W[q], ideal)[0]
                        < tchebycheff(Zs[q][None, :], W[q], ideal)[0]):
                    X[q], Zr[q], Zs[q] = kids[j], Kr[j], Ks[j]
                    replaced += 1
            arch.add(kids[j], Ks[j], Kr[j])
    return Result(name, arch.Zr.copy(), arch.Zs.copy(), arch.X.copy(), prob.evals,
                  time.perf_counter() - t0, [], {"subproblems": S})
