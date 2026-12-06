"""Run and compare the algorithms you choose.

    python -m khejri compare list                                       # methods and groups
    python -m khejri compare run   --methods @khejri-variants "NSGA-II matched" --instances 30 --seeds 6
    python -m khejri compare table --from results_confirm/confirm.csv --methods @pbc @controls

`run` plans the chosen methods on synthetic instances with every core, merges the runs with the tables
given in --from (methods that are already there for the same instances are not run again) and writes
the comparison tables. `table` only builds the tables from stored results. The reference of all
differences is --reference (default KHEJRI, the algorithm of the paper).
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (os.path.join(HERE, ".."), HERE):
    if os.path.isdir(os.path.join(p, "khejri")) and os.path.isdir(os.path.join(p, "scripts")):
        sys.path.insert(0, p)
        break
else:
    raise SystemExit("khejri.beam not found next to this script: copy the whole package folder")

import pandas as pd

from khejri import compare as cmp, competitors, experiments as ex, parallel as par, selection
from khejri.envs import STANDARD
from khejri import workload as wl

competitors.install()          # the deterministic methods among the competitors are run once per instance
DEFAULT_RUN = ["@khejri-variants", "NSGA-II matched"]


def add_table_options(ap):
    ap.add_argument("--reference", default="KHEJRI", help="method all differences are measured against")
    ap.add_argument("--envs", nargs="+", default=None, choices=sorted(STANDARD), help="environments (default: all present)")
    ap.add_argument("--eligible", nargs="+", default=["@khejri-variants"],
                    help="methods that may become the default configuration (rule in the README)")
    ap.add_argument("--margin", type=float, default=cmp.MARGIN, help="practical margin, percent of hypervolume")
    ap.add_argument("--out", default="results_compare")


def load(paths):
    frames = []
    for p in paths or []:
        if not os.path.exists(p):
            raise SystemExit(f"error: {p} not found")
        frames.append(pd.read_csv(p))
    return frames


def covered(df, method, cells, seeds):
    """True when `method` already has every wanted (instance, environment, seed) in df."""
    want_seeds = seeds[:1] if method in ex.DETERMINISTIC else seeds
    g = df[df.method == method]
    have = set(zip(g.instance, g.env, g.seed))
    return all((i, e, s) in have for i, e in cells for s in want_seeds)


def build(df, a, methods):
    ref = a.reference
    if ref not in set(df.method):
        raise SystemExit(f"error: no runs of the reference {ref!r}; add it to --methods or --from")
    eligible = selection.resolve(a.eligible)
    tabs = cmp.write_tables(df, a.out, ref, [m for m in methods if m != ref], a.envs,
                            eligible=eligible, margin=a.margin)
    show(tabs)
    print(f"tables written to {a.out}/ (variants_*.csv)")
    return tabs


def show(tabs):
    """Print the tables on the console (the files hold the full precision)."""
    with pd.option_context("display.width", 200, "display.max_columns", 50):
        print(tabs["note"], "\n")
        heads = (("hv", "Hypervolume: percentage difference to the reference (positive = larger)"),
                 ("wait", "Deployed waiting time per circuit, epsilon rule: percentage difference (negative = lower)"),
                 ("lat", "Deployed total execution time: percentage difference (negative = lower)"),
                 ("lam", "Deployed error exposure: percentage difference (negative = lower)"),
                 ("summary", "Summary over environments"), ("rank", "Mean rank by hypervolume (1 = best)"),
                 ("promotion", "Rule for adopting a variant as the default"))
        for k, head in heads:
            if tabs.get(k) is not None:
                print(head)
                print(tabs[k].to_string(index=False), "\n")


def cmd_list(a):
    selection.print_catalogue()


def cmd_table(a):
    df = cmp.merge_runs(load(a.sources))
    methods = selection.from_args(a, [m for m in selection.all_methods() if m in set(df.method)])
    methods = [m for m in methods if m in set(df.method)]
    missing = [m for m in selection.resolve(a.methods or [], a.exclude) if m not in set(df.method)] if a.methods else []
    if missing:
        print("not in the results (skipped): " + ", ".join(missing), file=sys.stderr)
    build(df, a, methods)


def cmd_run(a):
    methods = selection.from_args(a, DEFAULT_RUN_EXPANDED)
    if a.reference not in methods:
        methods = [a.reference] + methods
    if not methods:
        raise SystemExit("error: no method selected")
    envs = a.envs or ["E1", "E2", "E3", "E4", "E3o"]
    w = wl.from_args(a)
    insts = [w.instance(a.instance_seed + k, n=a.n) for k in range(a.instances)]
    cells = [(i.name, e) for i in insts for e in envs]
    seeds = list(range(a.seeds))
    old = cmp.merge_runs(load(a.sources)) if a.sources else None
    todo = [m for m in methods if old is None or not covered(old, m, cells, seeds)]
    if old is not None and len(todo) < len(methods):
        print("already in --from, not run again: " + ", ".join(m for m in methods if m not in todo))
    frames = [old] if old is not None else []
    if todo:
        cache = None if a.no_cache else (a.cache or os.path.join(a.out, "cache"))
        df, fr, ce = par.run_grid("compare", insts, [STANDARD[e] for e in envs], todo, seeds, budget=a.budget,
                                  eta=a.eta, keep_front=a.keep_front, workers=a.workers,
                                  env_seed_of=lambda k: a.instance_seed + k, cache_dir=cache)
        os.makedirs(a.out, exist_ok=True)
        ex.save(df, os.path.join(a.out, "runs.csv"), fr if a.keep_front else None, ce if a.keep_front else None)
        frames.append(df)
    build(cmp.merge_runs(frames), a, methods)


DEFAULT_RUN_EXPANDED = selection.resolve(DEFAULT_RUN)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("list", help="print the methods and groups")
    p.set_defaults(fn=cmd_list)

    p = sub.add_parser("table", help="build the comparison tables from stored result files")
    p.add_argument("--from", dest="sources", nargs="+", required=True, metavar="CSV", help="result tables (runs.csv, confirm.csv, ...)")
    selection.add_arguments(p)
    add_table_options(p)
    p.set_defaults(fn=cmd_table)

    p = sub.add_parser("run", help="run the chosen methods and build the tables")
    selection.add_arguments(p, DEFAULT_RUN)
    p.add_argument("--from", dest="sources", nargs="+", default=None, metavar="CSV",
                   help="earlier result tables to merge; their methods are not run again")
    p.add_argument("--instances", type=int, default=30)
    p.add_argument("--instance-seed", type=int, default=7000, help="instance k uses seed instance-seed + k (also its environment seed)")
    p.add_argument("--n", type=int, default=100, help="circuits per instance")
    p.add_argument("--seeds", type=int, default=6, help="runs per stochastic method")
    p.add_argument("--budget", type=int, default=1040)
    p.add_argument("--eta", type=float, default=0.1)
    p.add_argument("--workers", type=int, default=0, help="worker processes; 0 = all cores (default)")
    p.add_argument("--cache", default=None, help="folder for finished jobs (default: <out>/cache); a stopped run resumes from it")
    p.add_argument("--no-cache", action="store_true")
    p.add_argument("--keep-front", action="store_true", help="also store the fronts (runs_fronts.pkl)")
    wl.add_arguments(p)
    add_table_options(p)
    p.set_defaults(fn=cmd_run)

    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
