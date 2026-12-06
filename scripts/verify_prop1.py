"""Brute-force check of Proposition 1 (fastest-feasible assignment under the serial queue).

For random small instances (arrival times, execution times, feasibility sets) every feasible assignment is
enumerated; the fastest-feasible assignment must attain the minimum of waiting time, latency and makespan.
    python -m khejri verify_prop1 [--n 6] [--m 4] [--trials 2000] [--seed 0]
"""
import argparse
import itertools

import numpy as np


def serial(a, t, pi):
    c, wait, lat = 0.0, 0.0, 0.0
    for i in range(len(a)):
        s = max(a[i], c)
        c = s + t[i][pi[i]]
        wait += s - a[i]
        lat += t[i][pi[i]]
    return wait, lat, c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--m", type=int, default=4)
    ap.add_argument("--trials", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    worst, bad = 0.0, 0
    for _ in range(a.trials):
        arr = np.sort(rng.uniform(0, rng.choice([0.5, 5, 50]), a.n))       # idle and busy regimes
        t = rng.lognormal(0, 1, (a.n, a.m))
        feas = [np.flatnonzero(rng.random(a.m) < 0.7) for _ in range(a.n)]
        feas = [f if len(f) else np.array([0]) for f in feas]
        fast = [int(f[np.argmin(t[i][f])]) for i, f in enumerate(feas)]
        ref = np.array(serial(arr, t, fast))
        best = np.full(3, np.inf)
        for pi in itertools.product(*feas):
            best = np.minimum(best, serial(arr, t, pi))
        gap = float((ref - best).max())
        worst = max(worst, gap)
        bad += gap > 1e-9
    print(f"{a.trials} instances, {a.n} circuits, {a.m} QNodes: assignments where the fastest-feasible rule is "
          f"not minimal in some objective: {bad}; largest gap {worst:.2e}")


if __name__ == "__main__":
    main()
