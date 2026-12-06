"""Plan QAISim episodes with the schedulers of this package and execute the plans in QAISim.

    python -m khejri run_qaisim --episodes 20 --out results_qaisim

Run from the QAISim checkout or from the package folder inside it; the directory that contains
`qaisim/` is found automatically (or give --repo-root).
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

from khejri import competitors, selection
from khejri.qaisim_adapter import load_env_class, resolve_dataset
from khejri.qaisim_bench import DEFAULT_METHODS, RULES, run_episodes, summarise


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo-root", default=None, help="directory that contains qaisim/ (found automatically)")
    ap.add_argument("--dataset", default=os.path.join("data", "qtasks_test.csv"))
    ap.add_argument("--backend", default="pure", choices=["pure", "noisy"], help="QNode fleet of the environment")
    ap.add_argument("--env", default="qrl", choices=["qrl", "pareto"],
                    help="qrl: QRLEnv (one global queue, E1); pareto: ParetoQRLEnv")
    ap.add_argument("--queue-model", default=None, choices=["global", "per_node"],
                    help="queue model passed to ParetoQRLEnv (per_node is modelled as E2)")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0, help="episode k is generated with seed + k")
    ap.add_argument("--budget", type=int, default=1040, help="evaluations of work per method")
    selection.add_arguments(ap, DEFAULT_METHODS)
    ap.add_argument("--competitors", action="store_true", help="add FOA, PA, IWO, APOA, ARFO, RTO, TPO and MOEA/D")
    ap.add_argument("--workers", type=int, default=0, help="processes that plan episodes; 0 = all cores (default)")
    ap.add_argument("--rule", default="eps", choices=RULES, help="how the deployed schedule is picked from a front")
    ap.add_argument("--no-live", action="store_true", help="plan only; do not execute the plans in the environment")
    ap.add_argument("--reference", default="KHEJRI-PBC", help="method the others are tested against")
    ap.add_argument("--out", default="results_qaisim")
    a = ap.parse_args(argv)

    methods = selection.from_args(a, DEFAULT_METHODS)
    if a.competitors:
        methods += [c for c in competitors.COMPETITORS if c not in methods]
    if not methods:
        raise SystemExit("error: no method selected")
    Env, pure, noisy, Dataset = load_env_class(a.repo_root, a.env)
    fleet = pure if a.backend == "pure" else noisy
    kw = {"queue_model": a.queue_model} if a.queue_model else {}
    env = Env(Dataset(file_name=resolve_dataset(a.dataset, a.repo_root)), fleet, **kw)

    df = run_episodes(env, a.episodes, methods, a.seed, a.budget, a.rule, not a.no_live, verbose=True,
                      workers=a.workers)
    os.makedirs(a.out, exist_ok=True)
    df.to_csv(os.path.join(a.out, "episodes.csv"), index=False)
    summary = summarise(df, a.reference if a.reference in methods else methods[0])
    summary.to_csv(os.path.join(a.out, "summary.csv"), index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20, "display.float_format", "{:.4g}".format):
        print(summary[[c for c in ("method", "episodes", "mean_waiting_time_s", "wait_ci95", "mean_latency_s",
                                   "mean_lambda", "mean_hv", "plan_seconds", "p_holm", "max_env_error")
                       if c in summary]].to_string(index=False))
    if "env_error" in df:
        bad = df[df.env_error > 1e-6]
        skipped = int((~df.reproducible).sum())
        print(f"\nplans executed in the environment: {int(df.reproducible.sum())}, skipped (episode not "
              f"reproducible by seed): {skipped}, with an error above 1e-6 s: {len(bad)}")
    print(f"results written to {a.out}/")


if __name__ == "__main__":
    main()
