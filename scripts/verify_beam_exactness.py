"""Exhaustive check of Proposition 3 (state dominance is lossless) on small instances.

For every environment the Pareto set of all feasible schedules is enumerated and compared with the
set found by the beam construction with state dominance, an unbounded width and every QNode
allowed. Output: results_confirm/beam_exactness.csv.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from khejri.beam import enumerate_front, pareto_beam
from khejri.envs import STANDARD, make_state
from khejri.indicators import pareto_filter
from khejri.instances import synthetic_instance


def contained(found, front, tol=1e-9):
    """Number of enumerated Pareto points that some found point reproduces."""
    hit = 0
    for z in front:
        if (np.abs(found - z).max(axis=1) <= tol * max(1.0, np.abs(z).max())).any():
            hit += 1
    return hit


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Exhaustive check of Proposition 3 (state dominance is lossless).")
    ap.add_argument("--n", type=int, default=6, help="circuits per instance (enumeration grows as M^n)")
    ap.add_argument("--instances", type=int, default=4)
    ap.add_argument("--out", default="results_confirm")
    a = ap.parse_args()
    rows = []
    for env in ("E1", "E2", "E3", "E3o", "E4"):
        for seed in range(1, a.instances + 1):
            inst = synthetic_instance(seed, n=a.n)
            st = make_state(inst, STANDARD[env], seed)
            front = enumerate_front(inst, st)
            r = pareto_beam(inst, st, 200000, gate="all", dominance=True)
            found = pareto_filter(r.Z)
            rows.append(dict(env=env, seed=seed, front_points=len(front), found_points=len(found),
                             reproduced=contained(found, front), states_removed=r.removed,
                             exact=bool(len(found) == len(front) and contained(found, front) == len(front))))
            print(rows[-1], flush=True)
    os.makedirs(a.out, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "beam_exactness.csv"), index=False)


if __name__ == "__main__":
    main()
