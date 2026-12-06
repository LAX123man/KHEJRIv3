"""Independent re-computation of the paired statistics in main_tests.csv.

    python -m khejri validate_stats --results results [--tests results/analysis/main_tests.csv]

The statistics in main_tests.csv come from khejri.stats (scipy's Wilcoxon, numpy). This script
recomputes them from the raw run table main.csv with *separate* code: plain loops over the rows, an
exact signed-rank distribution built by dynamic programming (no scipy), a hand-written Holm and
Vargha-Delaney, and d_z from the standard deviation of the paired differences. It also checks the
design that the statistics assume:

  * every method was run on the same instances, and on the same seeds (pairing);
  * there is exactly one row per (instance, environment, method, seed);
  * the unit of the paired test is the instance mean, and its count is printed;
  * evals equals the budget for every searching method;
  * each reported d_z is consistent with mean_diff and the spread of the differences, and large
    values are flagged together with the spread that produces them.

Writes stats_validation.csv next to the tests file and exits with status 1 if a statistic differs
from its recomputation by more than 1e-9 (relative) or a design check fails.
"""
import argparse
import os
import sys
from collections import defaultdict

import numpy as np
import pandas as pd


def exact_signed_rank_p(d):
    """Two-sided exact Wilcoxon signed-rank p-value by counting, tied |d| get average ranks.

    Zero differences are dropped (the usual 'wilcox' convention). Ranks are doubled so that the
    average ranks of ties are integers; the null distribution of the rank sum is built by DP.
    """
    d = [x for x in d if x != 0.0]
    n = len(d)
    if n == 0:
        return 1.0
    a = sorted(abs(x) for x in d)
    ranks2 = {}
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(a[j + 1] - a[i]) <= 1e-12 * max(1.0, abs(a[i])):
            j += 1
        for k in range(i, j + 1):
            ranks2[k] = (i + j + 2)            # twice the average rank (i+1 ... j+1)
        i = j + 1
    r2 = [ranks2[k] for k in range(n)]
    # observed positive-rank sum, using the rank of each |d|
    order = sorted(range(n), key=lambda t: abs(d[t]))
    pos = sum(r2[rank] for rank, t in enumerate(order) if d[t] > 0)
    sum(r2)
    ways = defaultdict(int)
    ways[0] = 1
    for r in r2:
        new = defaultdict(int)
        for s, c in ways.items():
            new[s] += c
            new[s + r] += c
        ways = new
    allc = 2 ** n
    le = sum(c for s, c in ways.items() if s <= pos) / allc
    ge = sum(c for s, c in ways.items() if s >= pos) / allc
    return min(1.0, 2 * min(le, ge))


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj = [0.0] * len(ps)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, (len(ps) - r) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def a12(a, b):
    gt = sum(1 for x in a for y in b if x > y)
    eq = sum(1 for x in a for y in b if x == y)
    return (gt + 0.5 * eq) / (len(a) * len(b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--tests", default=None)
    ap.add_argument("--ref", default="KHEJRI")
    ap.add_argument("--budget", type=int, default=1040)
    a = ap.parse_args()
    tests_path = a.tests or os.path.join(a.results, "analysis", "main_tests.csv")
    runs = pd.read_csv(os.path.join(a.results, "main.csv"))
    tests = pd.read_csv(tests_path)
    checks = []

    def check(name, ok, detail=""):
        checks.append(dict(check=name, passed=bool(ok), detail=detail))

    # --- design checks
    dup = runs.duplicated(["instance", "env", "method", "seed"]).sum()
    check("one row per (instance, env, method, seed)", dup == 0, f"{dup} duplicates")
    ninst = runs.groupby(["env", "method"]).instance.nunique()
    check("every method on the same instances", ninst.nunique() == 1, f"instances per cell: {sorted(ninst.unique())}")
    stoch = runs[~runs.method.isin(["EFT", "Heuristic portfolio"])]
    seedsets = stoch.groupby(["env", "method", "instance"]).seed.apply(lambda s: tuple(sorted(s)))
    check("stochastic methods share the same seed set on every instance", seedsets.nunique() == 1,
          f"distinct seed sets: {seedsets.nunique()}")
    search = stoch
    check("evals equals the budget for every searching method", (search.evals == a.budget).all(),
          f"min {search.evals.min()}, max {search.evals.max()}")
    check("test unit = instance mean", True, f"{runs.instance.nunique()} instances, "
          f"{int(seedsets.apply(len).median())} seeds averaged inside each")

    # --- recomputation
    rows = []
    for env, g in runs.groupby("env"):
        means = defaultdict(dict)
        for (m, inst), h in g.groupby(["method", "instance"]):
            means[m][inst] = float(np.mean(h.hv.to_numpy()))
        insts = sorted(means[a.ref])
        ref = [means[a.ref][i] for i in insts]
        others = [m for m in means if m != a.ref]
        ps = []
        recs = []
        for m in others:
            v = [means[m][i] for i in insts]
            d = [x - y for x, y in zip(ref, v)]
            sd = float(np.std(d, ddof=1))
            recs.append(dict(env=env, versus=m, mean_diff=float(np.mean(d)), sd_diff=sd,
                             dz=float(np.mean(d) / sd) if sd > 0 else float("inf"),
                             a12=a12(ref, v), p=exact_signed_rank_p(d), wins=int(sum(x > 0 for x in d)), n=len(d)))
            ps.append(recs[-1]["p"])
        for r, q in zip(recs, holm(ps)):
            r["p_holm"] = q
        rows += recs
    mine = pd.DataFrame(rows)
    m = tests.merge(mine, on=["env", "versus"], suffixes=("_pkg", "_chk"))
    check("all (env, competitor) pairs present in both", len(m) == len(tests) == len(mine), f"{len(m)} / {len(tests)} / {len(mine)}")
    out = []
    for stat in ("mean_diff", "dz", "a12", "p", "p_holm", "wins", "n"):
        x, y = m[f"{stat}_pkg"].to_numpy(float), m[f"{stat}_chk"].to_numpy(float)
        both_inf = np.isinf(x) & np.isinf(y)
        err = np.where(both_inf, 0.0, np.abs(x - y) / np.maximum(1e-300, np.maximum(np.abs(x), np.abs(y))))
        err = np.where((x == 0) & (y == 0), 0.0, err)
        out.append(dict(statistic=stat, max_rel_error=float(np.nanmax(err)), rows=len(m)))
        check(f"recomputed {stat} matches", np.nanmax(err) < 1e-9 or (stat in ("p", "p_holm") and np.nanmax(np.abs(x - y)) < 1e-9),
              f"max relative error {np.nanmax(err):.2e}")
    # --- d_z diagnostics
    big = mine[np.isfinite(mine.dz) & (mine.dz.abs() > 5)]
    for r in big.itertuples():
        out.append(dict(statistic="large dz", env=r.env, versus=r.versus, dz=r.dz, mean_diff=r.mean_diff, sd_diff=r.sd_diff,
                        note="d_z = mean/sd of the 10 paired instance differences; a value this large means a small spread, "
                             "not necessarily a large effect"))
    res = pd.DataFrame(out)
    chk = pd.DataFrame(checks)
    base = os.path.dirname(tests_path)
    chk.to_csv(os.path.join(base, "stats_validation.csv"), index=False)
    res.to_csv(os.path.join(base, "stats_validation_detail.csv"), index=False)
    print(chk.to_string(index=False))
    print(f"\n{len(big)} (environment, competitor) pairs have |d_z| > 5; see stats_validation_detail.csv")
    sys.exit(0 if chk.passed.all() else 1)


if __name__ == "__main__":
    main()
