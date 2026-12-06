"""Confirmatory experiments for the amended algorithm (KHEJRI-PBC).

Instances are drawn from seed ranges that were not used while the algorithm was developed
(development used 5000-5011; the published experiments used 0-9, 100-129 and 200-229).

    python -m khejri run_confirmatory confirm   # 30 instances, N = 100, E1-E4 and E3o, 6 seeds
    python -m khejri run_confirmatory sizes     # N = 30, 300 and 1000
    python -m khejri run_confirmatory fleets    # ten heterogeneous fleets (--fleets to choose others)
    python -m khejri run_confirmatory budget    # 520 to 5200 evaluations
    python -m khejri run_confirmatory library   # four depth regimes of measured transpiled depths
    python -m khejri run_confirmatory online    # batch-by-batch planning

Results are written to results_confirm/. Every experiment takes --quick for a small smoke run, and
confirm, sizes, budget and online take --fleet / --workload (khejri.workload).
"""
import argparse
import hashlib
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from khejri import experiments as ex
from khejri import parallel as par
from khejri.envs import STANDARD
from khejri import workload as wl
from khejri.fleet import get_fleet, qaisim_fleet
from khejri.instances import library_instance, synthetic_instance

OUT = "results_confirm"
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
W = wl.Workload()          # set from --fleet / --workload in __main__
PBC = "KHEJRI-PBC"
CONTROL = "NSGA-II matched"

MAIN_METHODS = [PBC, "KHEJRI-PBC gate all", "KHEJRI-PBC gate rz",
                "KHEJRI-PBC placebo RZ", "KHEJRI-PBC + NSGA-II phase", "KHEJRI-PBC + KHEJRI phase",
                "KHEJRI-PBC + random search phase", "KHEJRI + random search",
                CONTROL, "NSGA-II matched x2", "KHEJRI", "NSGA-II seeded", "QCOEM-like + RZ",
                "QCOEM-like", "NSGA-II", "Random search", "Heuristic portfolio", "EFT"]
COMPARE = [PBC, CONTROL, "KHEJRI", "QCOEM-like + RZ"]


def save(df, path, fronts=None, cells=None):
    """Write an experiment's rows; runs on a non-default fleet or workload carry its name."""
    if not W.default:
        for k, v in W.tag().items():
            df[k] = v
    ex.save(df, path, fronts, cells)


def sizes_of(a, full, quick):
    return quick if a.quick else full


def exp_confirm(a):
    n_inst = sizes_of(a, a.instances or 30, 2)
    seeds = list(range(sizes_of(a, a.seeds or 6, 2)))
    specs = [STANDARD[e] for e in ("E1", "E2", "E3", "E4", "E3o")]
    insts = [W.instance(7000 + k) for k in range(n_inst)]
    df, fr, cells = par.run_grid("confirm", insts, specs, MAIN_METHODS, seeds, keep_front=True,
                                workers=a.workers, env_seed_of=lambda k: 7000 + k)
    save(df, f"{OUT}/confirm.csv", fr, cells)
    ex.method_table().to_csv(f"{OUT}/method_registry.csv", index=False)


def exp_sizes(a):
    seeds = list(range(sizes_of(a, 3, 2)))
    frames = []
    for n, count, base in ((30, 20, 7100), (300, 10, 7200), (1000, 3, 7300)):
        count = 2 if a.quick else count
        insts = [W.instance(base + k, n=n) for k in range(count)]
        d, _, _ = par.run_grid("sizes", insts, [STANDARD[e] for e in ("E1", "E2", "E4")], COMPARE,
                              seeds, workers=a.workers, extra=dict(N=n),
                              env_seed_of=lambda k, base=base: base + k)
        frames.append(d)
        print("sizes", n, flush=True)
    save(pd.concat(frames, ignore_index=True), f"{OUT}/sizes.csv")


def exp_fleets(a):
    seeds = list(range(sizes_of(a, 3, 2)))
    frames = []
    specs = a.fleets or [f"random:6:{900 + k}" for k in range(10)]
    for k, spec in enumerate(specs[:2] if a.quick else specs):
        fleet = get_fleet(spec)
        inst = synthetic_instance(7400 + k, fleet=fleet)
        d, _, _ = par.run_grid("fleets", [inst], [STANDARD["E1"], STANDARD["E2"]],
                              COMPARE + ["QCOEM-like", "NSGA-II"], seeds, workers=1,
                              extra=dict(fleet=k, fleet_spec=spec, devices=fleet.size),
                              env_seed_of=lambda _k, k=k: 7400 + k)
        frames.append(d)
        print("fleet", k, flush=True)
    save(pd.concat(frames, ignore_index=True), f"{OUT}/fleets.csv")


def exp_budget(a):
    seeds = list(range(sizes_of(a, 3, 2)))
    insts = [W.instance(7500 + k) for k in range(2 if a.quick else 10)]
    frames = []
    for b in (520, 1040, 2080, 5200):
        d, _, _ = par.run_grid("budget", insts, [STANDARD["E2"], STANDARD["E4"]], COMPARE, seeds,
                              budget=b, workers=a.workers, extra=dict(budget=b),
                              env_seed_of=lambda k: 7500 + k)
        frames.append(d)
        print("budget", b, flush=True)
    save(pd.concat(frames, ignore_index=True), f"{OUT}/budget.csv")


def exp_library(a):
    path = "results/transpile_depths.csv"
    if not os.path.exists(path):
        raise SystemExit(f"{path} not found: run python -m khejri transpile_study or copy the file of a previous run")
    table = pd.read_csv(path)
    fleet = qaisim_fleet()
    regimes = [("T: transpiled everywhere", table, ()),
               ("K: 27-qubit QNode untranspiled", table, ("ibm_kolkata",)),
               ("U: untranspiled everywhere", table, tuple(fleet.names)),
               ("T x 1.5: routing 50% worse", table.assign(depth=table.depth * 1.5), ())]
    seeds = list(range(sizes_of(a, 3, 2)))
    frames = []
    for label, t, untr in regimes:
        insts = [library_instance(t, 7600 + k, 100, fleet, untranspiled=untr) for k in range(2 if a.quick else 10)]
        d, _, _ = par.run_grid("library", insts, [STANDARD[e] for e in ("E1", "E2", "E3", "E4")],
                              COMPARE + ["NSGA-II", "EFT"], seeds, workers=a.workers, extra=dict(regime=label),
                              env_seed_of=lambda k: 7600 + k)
        frames.append(d)
        print("library", label, flush=True)
    save(pd.concat(frames, ignore_index=True), f"{OUT}/library.csv")


def exp_online(a):
    from khejri.online import rolling_plan
    planners = {"PBC": dict(beam=True, beam_share=1.0, variation="nsga2", restarts=False),
                "NSGA-II matched": dict(variation="nsga2", restarts=False), "KHEJRI": {}}
    seeds = list(range(sizes_of(a, 3, 2)))
    rows = []
    for k in range(2 if a.quick else 10):
        inst = W.instance(7700 + k)
        for env in ("E2", "E3", "E4"):
            rows += rolling_plan(inst, STANDARD[env], 7700 + k, seeds, batches=(10, 25), planners=planners)
        print("online", k, flush=True)
    save(pd.DataFrame(rows), f"{OUT}/online.csv")


def freeze():
    """Record a hash of the algorithm sources before the confirmatory data are generated."""
    root = os.path.join(os.path.dirname(__file__), "..")
    import importlib.util
    files = [os.path.relpath(importlib.util.find_spec(f"khejri.{m}").origin, ROOT).replace(os.sep, "/")
             for m in ("beam", "search", "pruning", "envs", "indicators", "experiments")]
    digest = {f: hashlib.sha256(open(os.path.join(root, f), "rb").read()).hexdigest() for f in files}
    os.makedirs(OUT, exist_ok=True)
    path = f"{OUT}/frozen_sources.json"
    if not os.path.exists(path):
        json.dump(digest, open(path, "w"), indent=1)
    return digest


EXPERIMENTS = dict(confirm=exp_confirm, sizes=exp_sizes, fleets=exp_fleets, budget=exp_budget,
                   library=exp_library, online=exp_online)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Run one confirmatory experiment of the beam engine.")
    ap.add_argument("experiment", choices=sorted(EXPERIMENTS))
    ap.add_argument("--instances", type=int, default=None)
    ap.add_argument("--seeds", type=int, default=None)
    ap.add_argument("--workers", type=int, default=0, help="worker processes; 0 = all cores (default)")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--fleets", nargs="+", default=None,
                    help="fleets experiment: fleet specifications (default: ten random fleets of six devices)")
    wl.add_arguments(ap)
    a = ap.parse_args()
    W = wl.from_args(a)
    if a.out:
        OUT = a.out
    freeze()
    EXPERIMENTS[a.experiment](a)
