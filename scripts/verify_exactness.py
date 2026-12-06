"""Exhaustive check of root-zone pruning on small instances.

For every instance the full assignment space is enumerated. Under the serial queue (E1) the
Pareto front of the full space must equal that of the pruned space (Proposition 2). Under
per-QNode queues the script reports how many Pareto-optimal objective vectors the pruned space
loses, which quantifies the cost of hard pruning when the proposition does not apply.
"""
import argparse
import itertools
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from khejri.envs import STANDARD, make_state, simulate
from khejri.fleet import qaisim_fleet, random_fleet
from khejri.workload import Workload
from khejri.indicators import nondominated_mask
from khejri.instances import synthetic_instance
from khejri.pruning import root_zones


def enumerate_space(sets):
    return np.array(list(itertools.product(*sets)), dtype=int)


def _canonical(Z):
    """Objective vectors rounded to 9 significant digits: two schedules whose objectives differ only in the
    last bits of floating point (which varies between processors) count as one point of the front."""
    return np.asarray([float(f"{v:.9g}") for v in np.ravel(Z)]).reshape(np.shape(Z))


def front(Z, block=2000):
    """Non-dominated rows of Z. Large spaces are filtered block by block (identical rows merged, rows sorted by
    their sum, so that a row can only be dominated by rows of the same or an earlier block), which needs
    memory proportional to the block size instead of the square of the space."""
    Z = np.unique(_canonical(Z), axis=0)
    if len(Z) <= 20000:
        return Z[nondominated_mask(Z)]
    Z = Z[np.argsort(Z.sum(axis=1), kind="stable")]
    P = np.empty((0, Z.shape[1]))
    for chunk in np.array_split(Z, max(1, len(Z) // block)):
        if len(P):
            dom = np.zeros(len(chunk), dtype=bool)
            for i in range(0, len(P), block):
                Q = P[i:i + block]
                dom |= ((Q[None] <= chunk[:, None]).all(axis=2) & (Q[None] < chunk[:, None]).any(axis=2)).any(axis=1)
            chunk = chunk[~dom]
        if len(chunk):
            P = np.vstack([P, chunk[nondominated_mask(chunk)]])
    return P


def contained(A, B, tol=1e-9):
    """Fraction of rows of A that appear in B."""
    hit = [(np.abs(B - a) <= tol * (1 + np.abs(a))).all(axis=1).any() for a in A]
    return float(np.mean(hit))


def main():
    ap = argparse.ArgumentParser(description="Exhaustive check of root-zone pruning (Proposition 2).")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--instances", type=int, default=20)
    ap.add_argument("--out", default="results/exactness.csv")
    ap.add_argument("--fleets", nargs="+", default=["ibm", "random"],
                    help="ibm = the QAISim fleet, random = a random four-device fleet per instance; any other "
                         "value is a fleet specification scheduled with transpiled depths, e.g. ibm8")
    a = ap.parse_args()
    rows = []
    for fleet_kind in a.fleets:
        for k in range(a.instances):
            if fleet_kind in ("ibm", "random"):
                fleet = qaisim_fleet() if fleet_kind == "ibm" else random_fleet(100 + k, size=4)
                inst = synthetic_instance(k, n=a.n, fleet=fleet)
            else:
                inst = Workload(fleet_kind, "transpiled").instance(k, n=a.n)
            R = root_zones(inst)
            full = enumerate_space([np.flatnonzero(inst.F[i]) for i in range(a.n)])
            pruned = enumerate_space([np.flatnonzero(R[i]) for i in range(a.n)])
            for env in ("E1", "E2", "E3", "E4"):
                st = make_state(inst, STANDARD[env], k)
                Zf = front(simulate(inst, st, full))
                Zp = front(simulate(inst, st, pruned))
                rows.append(dict(fleet=fleet_kind, instance=k, env=env, n=a.n,
                                 space=len(full), pruned_space=len(pruned),
                                 front_full=len(Zf), front_pruned=len(Zp),
                                 retained=contained(Zf, Zp)))
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    df.to_csv(a.out, index=False)
    print(df.groupby(["fleet", "env"]).agg(retained_mean=("retained", "mean"),
                                           retained_min=("retained", "min"),
                                           space=("space", "mean"),
                                           pruned=("pruned_space", "mean")).round(4))
    bad = df[(df.env == "E1") & (df.retained < 1 - 1e-12)]
    print("serial-queue violations:", len(bad))
    sys.exit(1 if len(bad) else 0)


if __name__ == "__main__":
    main()
