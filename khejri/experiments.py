"""Experiment driver: method registry and a parallel grid runner."""
from __future__ import annotations

import os
import pickle
from multiprocessing import Pool
from typing import Callable, Dict, Optional, Sequence

import numpy as np
import pandas as pd

from .envs import EnvSpec, make_state
from .indicators import hypervolume, trimmed_index
from .instances import Instance
from .pruning import root_zones
from .search import (KhejriConfig, NsgaConfig, Problem, Result, aasf_rule, epsilon_rule,
                     run_eft, run_khejri, run_nsga2, run_portfolio, run_random)

# ----------------------------------------------------------------------------------------
# method registry
# ----------------------------------------------------------------------------------------

Factory = Callable[[Problem, int, int], Result]     # (problem, seed, budget) -> Result


# Configuration of every method as keyword arguments of KhejriConfig / NsgaConfig. The same table
# builds the registry and the documentation file method_registry.csv, so that what a result file
# calls "NSGA-II matched" is always recoverable from the code.
_NSGA = dict(variation="nsga2", restarts=False)      # textbook NSGA-II variation, no restarts

METHOD_SPECS = {
    # --- KHEJRI and its single-component ablations (heuristic seeds, root-zone pruning, archive 50)
    "KHEJRI":              ("khejri", dict()),
    "KHEJRI w/o RZ":       ("khejri", dict(prune="none")),
    "KHEJRI placebo RZ":   ("khejri", dict(prune="placebo")),
    "KHEJRI w/o seeds":    ("khejri", dict(seeds=False)),
    "KHEJRI bare":         ("khejri", dict(seeds=False, prune="none")),
    "KHEJRI w/o TRE":      ("khejri", dict(use_tre=False)),
    "KHEJRI w/o RB":       ("khejri", dict(use_rb=False)),
    "KHEJRI w/o SRF":      ("khejri", dict(srf=False)),
    "KHEJRI w/o restarts": ("khejri", dict(restarts=False)),
    "KHEJRI w/o adaptation": ("khejri", dict(adapt=False)),
    # --- controls built on the same machinery with textbook variation and no restarts
    "NSGA-II matched":     ("khejri", dict(**_NSGA)),                       # seeds + RZ
    "NSGA-II seeded":      ("khejri", dict(prune="none", **_NSGA)),         # seeds only
    "NSGA-II RZ only":     ("khejri", dict(seeds=False, **_NSGA)),          # RZ only
    "NSGA-II bare":        ("khejri", dict(seeds=False, prune="none", **_NSGA)),
    # the matched control of the first analysis: it still ran KHEJRI's restart mechanism
    "NSGA-II matched + restarts": ("khejri", dict(variation="nsga2", restarts=True)),
    # --- amended algorithm: root-zone-gated Pareto beam construction (khejri.beam)
    "KHEJRI-PBC":                  ("khejri", dict(beam=True, beam_share=1.0, **_NSGA)),
    "KHEJRI-PBC gate all":         ("khejri", dict(beam=True, beam_share=1.0, beam_gate="all", **_NSGA)),
    "KHEJRI-PBC gate rz":          ("khejri", dict(beam=True, beam_share=1.0, beam_gate="rz", **_NSGA)),
    "KHEJRI-PBC placebo RZ":       ("khejri", dict(beam=True, beam_share=1.0, prune="placebo", **_NSGA)),
    "KHEJRI-PBC + NSGA-II phase":  ("khejri", dict(beam=True, beam_share=0.7, **_NSGA)),
    "KHEJRI-PBC + KHEJRI phase":   ("khejri", dict(beam=True, beam_share=0.7)),
    "KHEJRI-PBC + random search phase": ("khejri", dict(beam=True, beam_share=0.7, variation="random", restarts=False)),
    # KHEJRI with random search in place of the evolutionary operators (same seeds, root zones, archive)
    "KHEJRI + random search":      ("khejri", dict(variation="random", restarts=False)),
    # the strict control given twice the simulator work (about the wall-clock time of the beam)
    "NSGA-II matched x2":          ("khejri", dict(work_factor=2, **_NSGA)),
    # --- external baselines
    "QCOEM-like":          ("nsga", dict(crossover="two_point", eft_seed=False, archive=50)),
    "QCOEM-like + RZ":     ("nsga", dict(crossover="two_point", eft_seed=False, archive=50, prune="rz")),
    "NSGA-II":             ("nsga", dict()),
    "Random search":       ("random", dict()),
    "Heuristic portfolio": ("heuristic", dict()),
    "EFT":                 ("heuristic", dict()),
}


def registry(eta: float = 0.1) -> Dict[str, Factory]:
    def kh(**kw):
        factor = kw.pop("work_factor", 1)
        return lambda p, s, b: run_khejri(p, KhejriConfig(budget=int(factor * b), eta=eta, **kw), s)

    def ns(**kw):
        return lambda p, s, b: run_nsga2(p, NsgaConfig(budget=b, eta=eta, **kw), s)

    reg: Dict[str, Factory] = {}
    for name, (kind, kw) in METHOD_SPECS.items():
        if kind == "khejri":
            reg[name] = kh(**kw)
        elif kind == "nsga":
            reg[name] = ns(**kw)
    reg["Random search"] = lambda p, s, b: run_random(p, b, s)
    reg["Heuristic portfolio"] = lambda p, s, b: run_portfolio(p)
    reg["EFT"] = lambda p, s, b: run_eft(p)
    return reg


def method_table() -> pd.DataFrame:
    """One row per method with every setting that distinguishes it (written as method_registry.csv)."""
    rows = []
    for name, (kind, kw) in METHOD_SPECS.items():
        r = dict(method=name, engine=kind)
        if kind == "khejri":
            c = KhejriConfig(**{k: v for k, v in kw.items() if k != "work_factor"})
            ours = c.variation == "khejri"       # the operator switches only act in the KHEJRI variation
            r.update(variation=c.variation, seeds=c.seeds, rz=c.prune, archive=c.archive, restarts=c.restarts,
                     tre=c.use_tre and ours, rb=c.use_rb and ours, srf=c.srf and (ours or c.restarts),
                     adaptive=c.adapt and ours, crossover="uniform", population=c.pop, searched=True,
                     beam=c.beam, work_factor=kw.get("work_factor", 1))
        elif kind == "nsga":
            c = NsgaConfig(**kw)
            r.update(variation="nsga2", seeds=("1 EFT schedule" if c.eft_seed else False), rz=c.prune,
                     archive=c.archive if c.archive else "all non-dominated", restarts=False, tre=False, rb=False,
                     srf=False, adaptive=False, crossover=c.crossover, population=c.pop, searched=True)
        else:
            r.update(variation="-", seeds="-", rz="-", archive="-", restarts=False, tre=False, rb=False, srf=False,
                     adaptive=False, crossover="-", population="-", searched=(kind == "random"))
        rows.append(r)
    return pd.DataFrame(rows)


# methods whose result does not depend on the seed (run once per instance)
DETERMINISTIC = {"Heuristic portfolio", "EFT", "KHEJRI-PBC",
                 "KHEJRI-PBC gate all", "KHEJRI-PBC gate rz"}

DEFAULT_METHODS = ["KHEJRI", "KHEJRI w/o RZ", "KHEJRI placebo RZ", "KHEJRI w/o seeds",
                   "NSGA-II matched", "NSGA-II matched + restarts", "NSGA-II seeded", "QCOEM-like",
                   "QCOEM-like + RZ", "NSGA-II", "Random search", "Heuristic portfolio", "EFT"]

# confirmatory ablation: the 2 x 2 x 2 factorial (engine x seeds x RZ), the placebo, every operator switched off once
ABLATION_METHODS = ["KHEJRI", "KHEJRI w/o RZ", "KHEJRI w/o seeds", "KHEJRI bare",
                    "NSGA-II matched", "NSGA-II seeded", "NSGA-II RZ only", "NSGA-II bare",
                    "KHEJRI placebo RZ", "KHEJRI w/o TRE", "KHEJRI w/o RB", "KHEJRI w/o SRF",
                    "KHEJRI w/o restarts", "KHEJRI w/o adaptation", "NSGA-II matched + restarts"]


# ----------------------------------------------------------------------------------------
# grid runner
# ----------------------------------------------------------------------------------------

def _run_unit(args):
    """One (instance, environment) cell: all methods and seeds on a shared scaler."""
    (tag, inst, spec, env_seed, methods, seeds, budget, eta, keep_front, extra) = args
    st = make_state(inst, spec, env_seed)
    prob0 = Problem(inst, st)
    scaler = prob0.scaler
    reg = registry(eta)
    rz = root_zones(inst)
    rows, fronts = [], {}
    for m in methods:
        det = m in DETERMINISTIC
        for s in (seeds[:1] if det else seeds):
            prob = Problem(inst, st, scaler)
            r = reg[m](prob, s, budget)
            idx = trimmed_index(r.Zs)
            Zs = r.Zs[idx]
            # The decision rules read the same trimmed front as the hypervolume, for every method.
            # (Before, they read the untrimmed front, which for NSGA-II and random search held every
            # non-dominated schedule found and so gave those methods a wider range to choose from.)
            Zt = r.Zr[idx]
            e_i, a_i = epsilon_rule(Zt), aasf_rule(Zt)
            feas = inst.F[np.arange(inst.n)[None, :], r.X[idx]].all(axis=1)
            row = dict(exp=tag, instance=inst.name, env=spec.name, method=m, seed=s,
                       hv=hypervolume(Zs), front=len(idx), front_raw=len(r.Zr), evals=r.evals, seconds=r.seconds,
                       eps_wait=Zt[e_i, 0] / inst.n, eps_lat=Zt[e_i, 1], eps_lam=Zt[e_i, 2],
                       aasf_wait=Zt[a_i, 0] / inst.n, aasf_lat=Zt[a_i, 1], aasf_lam=Zt[a_i, 2],
                       feas_front=float(feas.mean()), feas_eps=bool(feas[e_i]), feas_aasf=bool(feas[a_i]),
                       restarts=r.diag.get("restarts", np.nan),
                       eps_devices=int(len(np.unique(r.X[idx][e_i]))),
                       eps_in_rz=float(rz[np.arange(inst.n), r.X[idx][e_i]].mean()),
                       front_devices=int(len(np.unique(r.X[idx]))), **extra)
            if r.trace:
                row["trace"] = r.trace
            rows.append(row)
            if keep_front:
                fronts[(inst.name, spec.name, m, s)] = Zt
    return rows, fronts, (inst, spec, env_seed)


def run_grid(tag: str, instances: Sequence[Instance], specs: Sequence[EnvSpec],
             methods: Sequence[str] = DEFAULT_METHODS, seeds: Sequence[int] = (0, 1, 2),
             budget: int = 1040, eta: float = 0.1, keep_front: bool = False,
             extra: Optional[dict] = None, workers: int = 2, env_seed_of=None):
    """Run every method on every (instance, environment); returns (DataFrame, fronts, cells)."""
    jobs = []
    for k, inst in enumerate(instances):
        for spec in specs:
            es = env_seed_of(k) if env_seed_of else k
            jobs.append((tag, inst, spec, es, list(methods), list(seeds), budget, eta,
                         keep_front, dict(extra or {})))
    rows, fronts, cells = [], {}, []
    if workers > 1:
        with Pool(workers) as pool:
            out = pool.map(_run_unit, jobs, chunksize=1)
    else:
        out = [_run_unit(j) for j in jobs]
    for r, f, c in out:
        rows += r
        fronts.update(f)
        cells.append(c)
    return pd.DataFrame(rows), fronts, cells


def save(df: pd.DataFrame, path: str, fronts: Optional[dict] = None, cells=None):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    flat = df.drop(columns=["trace"], errors="ignore")
    flat.to_csv(path, index=False)
    if "trace" in df:
        with open(path.replace(".csv", "_trace.pkl"), "wb") as fh:
            pickle.dump(df[["instance", "env", "method", "seed", "trace"]].to_dict("records"), fh)
    if fronts:
        with open(path.replace(".csv", "_fronts.pkl"), "wb") as fh:
            pickle.dump({"fronts": fronts, "cells": cells}, fh)
