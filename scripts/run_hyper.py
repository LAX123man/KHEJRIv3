"""Sensitivity of KHEJRI to its operator and archive settings on held-out instances.

    python -m khejri run_hyper [--out results_confirm] [--inst 10] [--seeds 3] [--workers N]

Each setting is changed alone; the baseline is the published configuration. Hypervolume uses the
scaler and reference point of the main experiments. The deployment tolerance epsilon changes only the
schedule picked from a front, so it is swept on the baseline fronts at no extra cost.
"""
import argparse
import os
import sys
import time
from multiprocessing import Pool

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from khejri.envs import STANDARD, make_state
from khejri.indicators import hypervolume, trimmed_index
from khejri import workload as wl
from khejri.parallel import resolve_workers
from khejri.search import KhejriConfig, Problem, epsilon_rule, run_khejri

SETTINGS = [("baseline", {})]
for k, vals in dict(gamma=(0.1, 0.5), beta=(0.25, 0.75), stagnation=(3, 10),
                    archive=(25, 100), restart_frac=(0.15, 0.5), pmin=(0.05, 0.2), pop=(20, 80)).items():
    SETTINGS += [(f"{k}={v}", {k: v}) for v in vals]
EPS = (0.0, 0.1, 0.25, 0.5, 1.0)


def unit(args):
    k, env, seeds, base_seed, fleet, kind = args
    inst = wl.Workload(fleet, kind).instance(base_seed + k, n=100)
    st = make_state(inst, STANDARD[env], base_seed + k)
    scaler = Problem(inst, st).scaler
    rows = []
    for name, kw in SETTINGS:
        for s in seeds:
            prob = Problem(inst, st, scaler)
            t0 = time.time()
            r = run_khejri(prob, KhejriConfig(budget=1040, **kw), s)
            idx = trimmed_index(r.Zs)
            row = dict(instance=inst.name, env=env, setting=name, seed=s, hv=hypervolume(r.Zs[idx]),
                       seconds=time.time() - t0)
            if name == "baseline":
                Zt = r.Zr[idx]
                for e in EPS:
                    j = epsilon_rule(Zt, e)
                    row[f"eps{e}_wait"] = Zt[j, 0] / inst.n
                    row[f"eps{e}_lam"] = Zt[j, 2]
            rows.append(row)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Sensitivity of KHEJRI to its settings.")
    ap.add_argument("--out", default="results_confirm")
    ap.add_argument("--inst", type=int, default=10)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--workers", type=int, default=0, help="worker processes (0 = all cores)")
    ap.add_argument("--base", type=int, default=7000, help="first instance seed (held out from design)")
    ap.add_argument("--envs", default="E1,E2,E3,E4,E3o")
    ap.add_argument("--quick", action="store_true")
    wl.add_arguments(ap)
    a = ap.parse_args()
    if a.quick:
        a.inst, a.seeds, a.envs = 1, 1, "E2"
        SETTINGS[:] = SETTINGS[:3]
    jobs = [(k, e, list(range(a.seeds)), a.base, a.fleet, a.workload) for k in range(a.inst) for e in a.envs.split(",")]
    with Pool(resolve_workers(a.workers, len(jobs))) as pool:
        out = pool.map(unit, jobs, chunksize=1)
    df = pd.DataFrame([r for rows in out for r in rows])
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "hyper_sensitivity.csv")
    df.to_csv(path, index=False)
    print(path, len(df))
