"""Supplementary experiment: the paper's external competitors on the confirmatory instances.

    python -m khejri run_competitors [--quick] [--workers N] [--seeds 3] [--fleet SPEC] [--workload KIND]

Instances, environments and environment seeds are those of the main confirmatory experiment
(7000-7029). The plant-inspired methods, MOEA/D, KHEJRI-PBC and the strict control are run with the
same budget. Output: results_confirm/competitors.csv.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from khejri import competitors, experiments as ex
from khejri import parallel as par
from khejri.envs import STANDARD
from khejri import workload as wl

METHODS = ["KHEJRI-PBC", competitors.NO_DOMINANCE, "NSGA-II matched", "KHEJRI"] + competitors.COMPETITORS + ["Random search"]


def main():
    ap = argparse.ArgumentParser(description="External competitors on the confirmatory instances.")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=0, help="worker processes; 0 = all cores (default)")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--instances", type=int, default=30)
    ap.add_argument("--out", default="results_confirm")
    wl.add_arguments(ap)
    a = ap.parse_args()
    w = wl.from_args(a)
    competitors.install()
    n_inst = 2 if a.quick else a.instances
    seeds = list(range(2 if a.quick else a.seeds))
    specs = [STANDARD[e] for e in ("E1", "E2", "E3", "E4", "E3o")]
    insts = [w.instance(7000 + k) for k in range(n_inst)]
    df, _, _ = par.run_grid("competitors", insts, specs, METHODS, seeds, workers=a.workers,
                           env_seed_of=lambda k: 7000 + k)
    if not w.default:
        for k, v in w.tag().items():
            df[k] = v
    ex.save(df, f"{a.out}/competitors.csv")


if __name__ == "__main__":
    main()
