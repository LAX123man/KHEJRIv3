"""Plan QAISim episodes with the schedulers of this package and execute the plans in the environment.

For every episode the environment is reset with a known seed, the episode is read into an
`Instance`, every method plans it offline, the deployed schedule of each method is executed in a
regenerated copy of the same episode, and the waiting time the environment reports is compared
with the one the evaluator computed.
"""
from __future__ import annotations

import multiprocessing as mp
import time
from typing import List, Optional, Sequence

import numpy as np
import pandas as pd

from . import competitors, parallel
from .envs import make_state, simulate
from .indicators import hypervolume, trimmed_index
from .qaisim_adapter import execute_plan, instance_from_env, reset_env, spec_for_env
from .search import Problem, aasf_rule, epsilon_rule
from .stats import holm, wilcoxon_exact

DEFAULT_METHODS = ["KHEJRI-PBC", "KHEJRI", "NSGA-II matched", "QCOEM-like + RZ", "NSGA-II",
                   "Random search", "Heuristic portfolio", "EFT"]
RULES = ("eps", "aasf", "wait", "latency", "lam")


def pick(Zr: np.ndarray, rule: str, eps: float = 0.25) -> int:
    """Index of the schedule a broker deploys from a front of raw objectives."""
    if rule == "eps":
        return epsilon_rule(Zr, eps)
    if rule == "aasf":
        return aasf_rule(Zr)
    col = {"wait": 0, "latency": 1, "lam": 2}[rule]
    best = np.flatnonzero(Zr[:, col] <= Zr[:, col].min() + 1e-12)
    return int(best[np.argmin(Zr[best, 2 if col != 2 else 0])])


def same_episode(a, b) -> bool:
    return (a.n == b.n and a.m == b.m and np.allclose(a.arrival, b.arrival)
            and np.allclose(a.T, b.T) and np.allclose(a.LAM, b.LAM))


def _plan(job) -> dict:
    """Plan one (episode, method): the row of offline results and the deployed assignment."""
    k, inst, spec, env_seed, m, budget, rule, eps, eta = job
    competitors.install()
    st = make_state(inst, spec, env_seed)
    scaler = Problem(inst, st).scaler
    t0 = time.perf_counter()
    res = competitors.registry(eta)[m](Problem(inst, st, scaler), env_seed, budget)
    seconds = time.perf_counter() - t0
    idx = trimmed_index(res.Zs)
    Zr, X = res.Zr[idx], res.X[idx]
    plan = X[pick(Zr, rule, eps)]
    Z, start, dur, _ = simulate(inst, st, plan[None, :], detail=True)
    row = dict(episode=k, env_seed=env_seed, method=m, queue=spec.name, n=inst.n, qnodes=inst.m,
               hv=hypervolume(scaler(res.Zr[idx])), front=len(idx), evals=res.evals, plan_seconds=seconds,
               wait=Z[0, 0], mean_wait=Z[0, 0] / inst.n, latency=Z[0, 1], lam=Z[0, 2],
               makespan=float((start[0] + dur[0]).max()))
    for q in range(inst.m):
        row[f"qnode_{q}"] = int((plan == q).sum())
    return dict(row=row, plan=plan)


def _execute(env, inst, row: dict, plan: np.ndarray) -> None:
    """Regenerate the episode and run the plan in the environment; adds the env_* columns."""
    reset_env(env, row["env_seed"])
    row["reproducible"] = same_episode(inst, instance_from_env(env))
    if row["reproducible"]:
        out = execute_plan(env, plan)
        row.update(env_total_wait=out["total_wait"], env_mean_wait=out["mean_wait"],
                   env_reward=out["reward"], env_penalty_steps=out["penalty_steps"],
                   env_steps=out["steps"], env_error=abs(out["total_wait"] - row["wait"]))


def run_episodes(env, episodes: int, methods: Sequence[str] = DEFAULT_METHODS, seed: int = 0,
                 budget: int = 1040, rule: str = "eps", live: bool = True, verbose: bool = False,
                 workers: int = 1, eta: float = 0.1, eps: float = 0.25) -> pd.DataFrame:
    """Plan every (episode, method) pair, then execute the deployed plans in the environment.

    The environment is read and driven by this process only. The planning, which is nearly all of the
    work, runs on `workers` processes (0 = all cores); the rows do not depend on the number of
    workers, except `plan_seconds`.
    """
    cells = []
    for k in range(episodes):
        env_seed = seed + k
        reset_env(env, env_seed)
        inst = instance_from_env(env)
        inst.name = f"qaisim_{k}"
        cells.append((k, inst, spec_for_env(env), env_seed))
    jobs = [(k, inst, spec, es, m, budget, rule, eps, eta) for k, inst, spec, es in cells for m in methods]
    n = parallel.resolve_workers(workers, len(jobs))
    t0 = time.time()
    if n == 1:
        planned = []
        for i, j in enumerate(jobs):
            planned.append(_plan(j))
            if verbose and (j[0] + 1 == episodes or i + 1 == len(jobs) or (i + 1) % len(methods) == 0):
                print(f"planned {i + 1}/{len(jobs)}", flush=True)
    else:
        ctx = mp.get_context("fork" if "fork" in mp.get_all_start_methods() else "spawn")
        with ctx.Pool(n, initializer=parallel._initialise, initargs=(True,)) as pool:
            planned = []
            for i, r in enumerate(pool.imap(_plan, jobs, chunksize=1)):
                planned.append(r)
                if verbose and ((i + 1) % len(methods) == 0 or i + 1 == len(jobs)):
                    print(parallel._bar(i + 1, len(jobs), t0, "planning"), flush=True)
    rows: List[dict] = []
    for j, r in zip(jobs, planned):
        if live:
            _execute(env, cells[j[0]][1], r["row"], r["plan"])
        rows.append(r["row"])
    return pd.DataFrame(rows)


def summarise(df: pd.DataFrame, reference: Optional[str] = None) -> pd.DataFrame:
    """One row per method; waiting time is the environment's when the plans were executed."""
    wait_col = "env_mean_wait" if "env_mean_wait" in df and df["env_mean_wait"].notna().any() else "mean_wait"
    ref = reference or df.method.iloc[0]
    pivot = df.pivot(index="episode", columns="method", values=wait_col)
    rows = []
    for m, g in df.groupby("method", sort=False):
        w = g[wait_col].to_numpy()
        n = len(w)
        sd = w.std(ddof=1) if n > 1 else 0.0
        r = dict(method=m, episodes=n, mean_waiting_time_s=w.mean(), std_waiting_time_s=sd,
                 wait_ci95=1.96 * sd / np.sqrt(max(n, 1)), mean_latency_s=g.latency.mean(),
                 mean_lambda=g.lam.mean(), mean_makespan_s=g.makespan.mean(), mean_hv=g.hv.mean(),
                 plan_seconds=g.plan_seconds.mean())
        if "env_reward" in g:
            r.update(mean_return=g.env_reward.mean(), penalty_steps=int(g.env_penalty_steps.sum()),
                     max_env_error=g.env_error.max(), reproducible_share=g.reproducible.mean())
        if m != ref and ref in pivot:
            r["p_vs_reference"] = wilcoxon_exact(pivot[m].to_numpy(), pivot[ref].to_numpy())
        for q in [c for c in g.columns if c.startswith("qnode_")]:
            r[q] = int(g[q].sum())
        rows.append(r)
    out = pd.DataFrame(rows)
    if "p_vs_reference" in out:
        mask = out.p_vs_reference.notna()
        out.loc[mask, "p_holm"] = holm(out.loc[mask, "p_vs_reference"].to_numpy())
    out["reference"] = ref
    return out
