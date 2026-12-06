"""Run the evaluation experiments and write CSV files under results/.

    python -m khejri run_experiments main       --seeds 10
    python -m khejri run_experiments eta
    python -m khejri run_experiments fleets         # extended fleets of 6 to 24 IBM devices (R2.5)
    python -m khejri run_experiments budget
    python -m khejri run_experiments qcoem_orig
    python -m khejri run_experiments online
    python -m khejri run_experiments complexity
    python -m khejri run_experiments more_instances
    python -m khejri run_experiments ablation       # confirmatory factorial ablation (new)
    python -m khejri run_experiments scalability    # runtime, memory, evaluations against N and M (new)
    python -m khejri run_experiments transpile      # sensitivity to the depth regime (new)

Every experiment takes --quick for a small smoke run, and --fleet / --workload to run it on another fleet
or on the transpiled circuit library (see khejri.workload); the defaults are the fleet and workload
of the paper's main experiments (the five QAISim devices, synthetic depth model).
"""
import argparse
import os
import sys
import time
from dataclasses import replace

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from khejri import experiments as ex
from khejri import parallel as par
from khejri.envs import STANDARD, E2, E3, E4, make_state
from khejri import workload as wl
from khejri.fleet import get_fleet, qaisim_fleet, random_fleet
from khejri.indicators import Scaler, hypervolume, trimmed_front
from khejri.instances import synthetic_instance
from khejri.pruning import root_zones
from khejri.search import (KhejriConfig, NsgaConfig, Problem, run_khejri, run_nsga2)

OUT = "results"
W = wl.Workload()          # set from --fleet / --workload in __main__


def instances(n_inst, n=100, **kw):
    return [W.instance(k, n=n, **kw) for k in range(n_inst)]


def save(df, path, fronts=None, cells=None):
    """Write an experiment's rows; runs on a non-default fleet or workload carry its name."""
    if not W.default:
        for k, v in W.tag().items():
            df[k] = v
    ex.save(df, path, fronts, cells)


DEFAULTS = dict(main=(10, 10), eta=(10, 2), fleets=(10, 3), budget=(10, 3), qcoem_orig=(3, 1), online=(10, 3),
                more_instances=(10, 3), ablation=(30, 6), transpile=(10, 3), scalability=(1, 3))


def cfg(a):
    d_inst, d_seeds = DEFAULTS.get(a.experiment, (10, 10))
    n_inst = a.instances if a.instances is not None else d_inst
    n_seeds = a.seeds if a.seeds is not None else d_seeds
    if a.quick:
        n_inst, n_seeds = min(n_inst, 2), min(n_seeds, 2)
    return n_inst, list(range(n_seeds))


# ---------------------------------------------------------------------------------------
def exp_main(a):
    n_inst, seeds = cfg(a)
    specs = [STANDARD[e] for e in ("E1", "E2", "E3", "E4", "E3o")]
    df, fr, cells = par.run_grid("main", instances(n_inst), specs, ex.DEFAULT_METHODS, seeds,
                                keep_front=True, workers=a.workers)
    save(df, f"{OUT}/main.csv", fr, cells)
    ex.method_table().to_csv(f"{OUT}/method_registry.csv", index=False)


def exp_eta(a):
    """Sensitivity to the soft weight eta under heavy traffic, frequent long outages and strong drift.

    eta = 1 gives every feasible pair the same weight, i.e. no pruning.
    """
    n_inst, seeds = cfg(a)
    etas = [0.0, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
    outage = replace(E3, windows=(3, 4), duration=(0.10, 0.25), name="E3-heavy")
    drift = replace(E4, amplitude=4.0, period=(0.1, 0.4), name="E4-strong")
    plan = [("base", load, [E2, E3, E4]) for load in (0.5, 1.0, 2.0, 4.0)]
    plan += [("stress", load, [outage, drift]) for load in (1.0, 4.0)]
    if a.quick:
        etas, plan = [0.0, 0.1, 1.0], plan[:1] + plan[-1:]
    frames = []
    for tag, load, specs in plan:
        insts = [W.instance(k, load=load) for k in range(n_inst)]
        for eta in etas:
            ms = ["KHEJRI"] + (["QCOEM-like", "QCOEM-like + RZ"] if eta == 0.1 else [])
            d, _, _ = par.run_grid("eta", insts, specs, ms, seeds, eta=eta, workers=a.workers,
                                  extra=dict(eta=eta, load=load, stress=tag))
            frames.append(d)
            print("eta", tag, load, eta, flush=True)
    save(pd.concat(frames, ignore_index=True), f"{OUT}/eta.csv")


FLEETS = ["ibm6", "ibm8", "ibm12", "ibm16", "ibm24", "ibm-random:12:1", "ibm-random:12:2",
          "random:8:0", "random:12:0", "random:16:0"]
FLEET_METHODS = ["KHEJRI", "KHEJRI-PBC", "KHEJRI w/o RZ", "KHEJRI placebo RZ", "NSGA-II matched", "QCOEM-like",
                 "QCOEM-like + RZ", "NSGA-II", "Random search", "Heuristic portfolio", "EFT"]


def exp_fleets(a):
    """Fleets of 6 to 24 devices (reviewer 2, comment 5).

    IBM fleets (ibm<M>, ibm-random:<M>:<s>) come from the calibration snapshots of data/ibm_devices.csv and
    schedule the transpiled circuit library, so execution time and error exposure follow the depth measured
    on each device's coupling map; synthetic fleets (random:<M>:<s>) schedule the synthetic depth model.
    Writes fleets.csv (one row per run) and fleets_rootzones.csv (one row per instance: devices, feasible
    and kept pairs, root-zone sizes, distinct root zones, devices that appear in some root zone).
    """
    n_inst, seeds = cfg(a)
    fleets = a.fleets or FLEETS
    if a.quick:
        fleets = fleets[:2]
    specs = [STANDARD[e] for e in ("E1", "E2", "E3", "E4", "E3o")]
    frames, info = [], []
    for spec_name in fleets:
        kind = "synthetic" if spec_name.startswith("random:") else "transpiled"
        w = wl.Workload(spec_name, kind)
        insts = [w.instance(300 + k) for k in range(n_inst)]
        for k, inst in enumerate(insts):
            R = root_zones(inst)
            zones = [tuple(np.flatnonzero(r)) for r in R]
            sizes = R.sum(axis=1)
            info.append(dict(fleet=spec_name, workload=kind, devices=w.fleet.size, instance=inst.name,
                             feasible_pairs=int(inst.F.sum()), kept_pairs=int(R.sum()),
                             removed_pct=100 * (1 - R.sum() / inst.F.sum()),
                             mean_root_zone=float(sizes.mean()), max_root_zone=int(sizes.max()),
                             distinct_root_zones=len(set(zones)),
                             modal_zone_share=100 * max(zones.count(z) for z in set(zones)) / len(zones),
                             devices_in_some_zone=int(R.any(axis=0).sum())))
        d, _, _ = par.run_grid("fleets", insts, specs, a.methods or FLEET_METHODS, seeds, workers=a.workers,
                              extra=dict(fleet=spec_name, devices=w.fleet.size, workload=kind),
                              env_seed_of=lambda k: 300 + k)
        frames.append(d)
        print("fleet", spec_name, flush=True)
    ex.save(pd.concat(frames, ignore_index=True), f"{OUT}/fleets.csv")
    pd.DataFrame(info).to_csv(f"{OUT}/fleets_rootzones.csv", index=False)
    get_fleet("ibm28").table().to_csv(f"{OUT}/fleets_devices.csv", index=False)


def exp_budget(a):
    n_inst, seeds = cfg(a)
    budgets = [520, 1040, 2080, 5200]
    methods = ["KHEJRI", "KHEJRI w/o RZ", "NSGA-II matched", "QCOEM-like", "QCOEM-like + RZ", "NSGA-II"]
    frames = []
    for b in budgets:
        d, fr, cells = par.run_grid("budget", instances(n_inst), [STANDARD["E1"], STANDARD["E2"]],
                                   methods, seeds, budget=b, workers=a.workers, extra=dict(budget=b))
        frames.append(d)
        print("budget", b, flush=True)
    save(pd.concat(frames, ignore_index=True), f"{OUT}/budget.csv")
    # convergence traces at the largest budget
    rows = []
    for k in range(min(n_inst, 5)):
        inst = W.instance(k)
        for env in ("E1", "E2"):
            st = make_state(inst, STANDARD[env], k)
            sc = Scaler(inst, st)
            for name, c in {
                "KHEJRI": lambda p, s: run_khejri(p, KhejriConfig(budget=5200, record_trace=True), s),
                "KHEJRI w/o RZ": lambda p, s: run_khejri(p, KhejriConfig(budget=5200, prune="none", record_trace=True), s),
                "NSGA-II": lambda p, s: run_nsga2(p, NsgaConfig(budget=5200, record_trace=True), s),
                "QCOEM-like": lambda p, s: run_nsga2(p, NsgaConfig(budget=5200, crossover="two_point", eft_seed=False, archive=50, record_trace=True), s),
                "QCOEM-like + RZ": lambda p, s: run_nsga2(p, NsgaConfig(budget=5200, crossover="two_point", eft_seed=False, archive=50, prune="rz", record_trace=True), s),
            }.items():
                for s in seeds[:3]:
                    r = c(Problem(inst, st, sc), s)
                    for e, h, w in r.trace:
                        rows.append(dict(instance=inst.name, env=env, method=name, seed=s,
                                         evals=int(e), hv=h, wall=w))
    pd.DataFrame(rows).to_csv(f"{OUT}/convergence.csv", index=False)


def exp_qcoem_orig(a):
    """Search at the population and generation count of the published QCOEM system.

    The QCOEM-style searches and KHEJRI are each given population 300 and 1000 generations
    (300 300 evaluations). With --only k just the KHEJRI rows are computed and merged into an
    existing result file.
    """
    n_inst, _ = cfg(a)
    pop, gens = 300, 1000
    cfgs = [("QCOEM-like 40x25", "q", 40, 25, "none"),
            ("QCOEM-like 300x1000", "q", pop, gens, "none"),
            ("QCOEM-like + RZ 300x1000", "q", pop, gens, "rz"),
            ("KHEJRI 300x1000", "k", pop, gens, "rz")]
    if a.only:
        cfgs = [c for c in cfgs if c[1] == a.only[0]]
    rows = []
    for k in range(n_inst):
        inst = W.instance(k)
        st = make_state(inst, E2, k)
        sc = Scaler(inst, st)
        for label, kind, p_, g_, prune in cfgs:
            budget = p_ * (g_ + 1)
            t0 = time.perf_counter()
            if kind == "q":
                c = NsgaConfig(pop=p_, budget=budget, crossover="two_point", eft_seed=False, archive=50, prune=prune)
                r = run_nsga2(Problem(inst, st, sc), c, 0)
            else:
                r = run_khejri(Problem(inst, st, sc), KhejriConfig(budget=budget, pop=p_), 0)
            hv = hypervolume(trimmed_front(r.Zs))
            rows.append(dict(instance=inst.name, env="E2", method=label, evals=r.evals, hv=hv,
                             seconds=time.perf_counter() - t0))
            print(k, label, round(hv, 4), flush=True)
    path = f"{OUT}/qcoem_orig.csv"
    new = pd.DataFrame(rows)
    if a.only and os.path.exists(path):
        old = pd.read_csv(path)
        new = pd.concat([old[~old.method.isin(new.method.unique())], new], ignore_index=True)
    new.to_csv(path, index=False)


def exp_online(a):
    """Rolling-horizon planning with limited information."""
    from khejri.online import rolling_plan
    n_inst, seeds = cfg(a)
    rows = []
    for k in range(n_inst):
        inst = W.instance(k)
        for env in ("E2", "E3", "E4"):
            rows += rolling_plan(inst, STANDARD[env], k, seeds[:3], batches=(10, 25))
        print("online", k, flush=True)
    pd.DataFrame(rows).to_csv(f"{OUT}/online.csv", index=False)


def exp_more_instances(a):
    """Additional instance families: new random seeds and different batch sizes."""
    seeds = list(range(2 if a.quick else 3))
    methods = ["KHEJRI", "NSGA-II matched", "QCOEM-like", "QCOEM-like + RZ", "NSGA-II",
               "Heuristic portfolio", "EFT"]
    frames = []
    for n, count in ((30, 20), (100, 20), (300, 10)):
        count = 2 if a.quick else count
        insts = [W.instance(100 + k, n=n) for k in range(count)]
        d, _, _ = par.run_grid("more", insts, [STANDARD["E1"], STANDARD["E2"], STANDARD["E4"]],
                              methods, seeds, workers=a.workers, extra=dict(N=n),
                              env_seed_of=lambda k: 100 + k)
        frames.append(d)
        print("more", n, flush=True)
    save(pd.concat(frames, ignore_index=True), f"{OUT}/more_instances.csv")


def exp_complexity(a):
    rows = []
    # untimed warm-up, so that the first measurement does not include start-up cost
    _inst = synthetic_instance(0, n=30, fleet=qaisim_fleet())
    run_khejri(Problem(_inst, make_state(_inst, E2, 0)), KhejriConfig(), 0)
    for n in (30, 100, 300, 1000):
        for fm in (5, 10, 20, 40):
            fleet = qaisim_fleet() if fm == 5 else random_fleet(7, size=fm)
            inst = synthetic_instance(0, n=n, fleet=fleet)
            st = make_state(inst, E2, 0)
            t0 = time.perf_counter()
            R = root_zones(inst)
            t_prune = time.perf_counter() - t0
            prob = Problem(inst, st)
            t0 = time.perf_counter()
            r = run_khejri(prob, KhejriConfig(), 0)
            rows.append(dict(N=n, M=fm, prune_s=t_prune, total_s=time.perf_counter() - t0,
                             per_eval_ms=1e3 * (time.perf_counter() - t0) / r.evals,
                             front=len(r.Zs), root_zone_mean=float(R.sum(axis=1).mean())))
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(f"{OUT}/complexity.csv", index=False)


def exp_ablation(a):
    """Confirmatory ablation on instances that the main comparison did not use.

    30 new instances (seeds 200-229), E1-E4, every method of ex.ABLATION_METHODS: the 2 x 2 x 2
    factorial (search engine x heuristic seeds x root-zone pruning), the placebo, each KHEJRI
    operator switched off once, and the matched control of the first analysis (with restarts).
    Fronts are stored so that the deployed-schedule analysis can use every method.
    """
    n_inst, seeds = cfg(a)
    specs = [STANDARD[e] for e in ("E1", "E2", "E3", "E4")]
    insts = [W.instance(200 + k) for k in range(n_inst)]
    df, fr, cells = par.run_grid("ablation", insts, specs, ex.ABLATION_METHODS, seeds, keep_front=True,
                                workers=a.workers, env_seed_of=lambda k: 200 + k)
    save(df, f"{OUT}/ablation.csv", fr, cells)
    ex.method_table().to_csv(f"{OUT}/method_registry.csv", index=False)


def exp_scalability(a):
    """Cost of one search against problem size, for the methods of the efficiency claim.

    One process, one search at a time (no pool, so timings are not disturbed). Wall time is the
    median of the seeds; peak memory comes from a separate tracemalloc run of the same search
    (tracemalloc slows it down, so it is never used for timing). Also recorded: evaluations,
    hypervolume of the final front, front size and the share of feasible schedules on the front.
    """
    import tracemalloc
    _, seeds = cfg(a)
    sizes = ((30, 5), (100, 5), (100, 20)) if a.quick else tuple((n, m) for n in (30, 100, 300, 1000) for m in (5, 10, 20, 40))
    methods = ["KHEJRI", "NSGA-II matched", "QCOEM-like + RZ", "NSGA-II"]
    reg = ex.registry()
    rows = []
    for n, m in sizes:
        fleet = qaisim_fleet() if m == 5 else random_fleet(7, size=m)
        inst = synthetic_instance(0, n=n, fleet=fleet)
        st = make_state(inst, E2, 0)
        sc = Scaler(inst, st)
        t0 = time.perf_counter()
        R = root_zones(inst)
        t_prune = time.perf_counter() - t0
        for meth in methods:
            mem = None
            for s in seeds:
                prob = Problem(inst, st, sc)
                t0 = time.perf_counter()
                r = reg[meth](prob, s, 1040)
                wall = time.perf_counter() - t0
                idx = trimmed_front(r.Zs)
                feas = inst.F[np.arange(inst.n)[None, :], r.X].all(axis=1).mean()
                if mem is None:
                    tracemalloc.start()
                    reg[meth](Problem(inst, st, sc), s, 1040)
                    mem = tracemalloc.get_traced_memory()[1] / 2 ** 20
                    tracemalloc.stop()
                rows.append(dict(N=n, M=m, method=meth, seed=s, seconds=wall, peak_mb=mem, evals=r.evals,
                                 hv=hypervolume(idx), front=len(idx), feasible_share=float(feas),
                                 prune_s=t_prune, root_zone_mean=float(R.sum(axis=1).mean())))
        print("scalability", n, m, flush=True)
    pd.DataFrame(rows).to_csv(f"{OUT}/scalability.csv", index=False)


def exp_transpile(a):
    """Sensitivity of the comparison to the depth regime of the circuit library.

    Needs results/transpile_depths.csv (written by python -m khejri transpile_study; the file of an earlier
    run can simply be copied). Four regimes: depths measured after transpilation on every QNode (T),
    the untranspiled depth on the 27-qubit QNode as in the QAISim environment (K), the untranspiled
    depth everywhere (U) and the transpiled depth inflated by 50 per cent (T x 1.5). E1-E4.
    """
    n_inst, seeds = cfg(a)
    path = f"{OUT}/transpile_depths.csv"
    if not os.path.exists(path):
        raise SystemExit(f"{path} not found: run python -m khejri transpile_study or copy the file of a previous run")
    d = pd.read_csv(path)
    fleet = qaisim_fleet()
    d15 = d.assign(depth=d.depth * 1.5)
    regimes = [("T: transpiled everywhere", d, ()), ("K: 27-qubit QNode untranspiled", d, ("ibm_kolkata",)),
               ("U: untranspiled everywhere", d, tuple(fleet.names)), ("T x 1.5: routing 50% worse", d15, ())]
    from khejri.instances import library_instance
    methods = ["KHEJRI", "KHEJRI w/o RZ", "NSGA-II matched", "QCOEM-like + RZ", "QCOEM-like", "NSGA-II",
               "Heuristic portfolio", "EFT"]
    specs = [STANDARD[e] for e in ("E1", "E2", "E3", "E4")]
    frames = []
    for label, table, untr in regimes:
        insts = [library_instance(table, 50 + k, 100, fleet, untranspiled=untr) for k in range(n_inst)]
        df, _, _ = par.run_grid("transpile", insts, specs, methods, seeds, workers=a.workers,
                               extra=dict(regime=label), env_seed_of=lambda k: 50 + k)
        # root-zone composition of the regime
        rz = [root_zones(i) for i in insts]
        df["rz_removed_pct"] = float(np.mean([100 * (1 - R.sum() / i.F.sum()) for R, i in zip(rz, insts)]))
        frames.append(df)
        print("transpile", label, flush=True)
    save(pd.concat(frames, ignore_index=True), f"{OUT}/transpile_sens.csv")


EXPERIMENTS = dict(main=exp_main, ablation=exp_ablation, scalability=exp_scalability, transpile=exp_transpile, eta=exp_eta, fleets=exp_fleets, budget=exp_budget,
                   qcoem_orig=exp_qcoem_orig, online=exp_online, complexity=exp_complexity,
                   more_instances=exp_more_instances)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Run one experiment of the paper.")
    ap.add_argument("experiment", choices=sorted(EXPERIMENTS))
    ap.add_argument("--instances", type=int, default=None, help="default depends on the experiment (see DEFAULTS)")
    ap.add_argument("--seeds", type=int, default=None)
    ap.add_argument("--workers", type=int, default=0, help="worker processes; 0 = all cores (default)")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default="results")
    ap.add_argument("--only", nargs=1, choices=["q", "k"], help="qcoem_orig: run only the QCOEM-style (q) or KHEJRI (k) rows")
    ap.add_argument("--fleets", nargs="+", default=None, help="fleets experiment: fleet specifications (default: FLEETS)")
    ap.add_argument("--methods", nargs="+", default=None, help="fleets experiment: methods (default: FLEET_METHODS)")
    wl.add_arguments(ap)
    args = ap.parse_args()
    OUT = args.out
    W = wl.from_args(args)
    t0 = time.time()
    EXPERIMENTS[args.experiment](args)
    print(f"{args.experiment}: {time.time() - t0:.0f} s")
