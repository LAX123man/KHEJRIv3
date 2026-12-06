"""Multicore execution of experiment grids.

`run_grid` has the signature and the result of `experiments.run_grid` and adds

* every available CPU core by default (`workers=0`);
* one job per (instance, environment, method) instead of one per (instance, environment), so that
  the cores stay busy when there are few instances and the methods differ in cost;
* results that do not depend on the number of workers (rows come back in the order of the serial
  runner, every search is seeded, the objective scaler of a cell is a function of the cell only);
* a progress line and, with `cache_dir`, a resumable run: finished jobs are stored and are not
  repeated when the command is started again (a change in any file of the package invalidates them).

Wall-clock columns (`seconds`) depend on the load of the machine: compare run times only between
runs made with the same number of workers.
"""
from __future__ import annotations

import hashlib
import multiprocessing as mp
import os
import pickle
import sys
import time
import traceback
from typing import Dict, List, Optional, Sequence

import pandas as pd

from . import experiments as ex
from .envs import EnvSpec
from .instances import Instance

_THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")


def available_cpus() -> int:
    """Cores this process may use (respects CPU affinity and container limits where reported)."""
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except AttributeError:
        return max(1, os.cpu_count() or 1)


def resolve_workers(workers: Optional[int], jobs: Optional[int] = None) -> int:
    """0 or None: all cores; the environment variable KHEJRI_WORKERS replaces the default.

    The result never exceeds the number of jobs.
    """
    if workers is None or workers <= 0:
        env = os.environ.get("KHEJRI_WORKERS", "")
        workers = int(env) if env.strip().isdigit() and int(env) > 0 else available_cpus()
    if jobs is not None:
        workers = min(workers, max(1, jobs))
    return max(1, workers)


def _initialise(install_competitors: bool) -> None:
    """Runs once in every worker: one thread per process and the full method registry."""
    for v in _THREAD_VARS:
        os.environ[v] = "1"
    if install_competitors:
        from . import competitors
        competitors.install()


def _worker(item):
    index, job = item
    try:
        rows, fronts, cell = ex._run_unit(job)
        return index, rows, fronts, cell, None
    except Exception:                                    # report which job failed
        tag, inst, spec, _, methods, seeds = job[:6]
        return index, None, None, None, f"{tag} {inst.name} {spec.name} {methods} seeds={list(seeds)}\n{traceback.format_exc()}"


def _source_hash() -> str:
    """Digest of the package sources: a cached result is reused only for the same code."""
    h = hashlib.sha1()
    here = os.path.dirname(os.path.abspath(__file__))
    for f in sorted(os.listdir(here)):
        if f.endswith(".py"):
            with open(os.path.join(here, f), "rb") as fh:
                h.update(f.encode())
                h.update(fh.read())
    return h.hexdigest()


def _job_key(job, code: str) -> str:
    return hashlib.sha1(code.encode() + pickle.dumps(job, protocol=4)).hexdigest()


def _weight(method: str, n_seeds: int, n: int) -> float:
    """Rough cost used only to start the long jobs first."""
    det = method in ex.DETERMINISTIC
    base = 0.02 if method in ("EFT", "Heuristic portfolio") else (3.0 if "PBC" in method else 1.0)
    return base * (1 if det else n_seeds) * n


def _bar(done: int, total: int, t0: float, label: str = "") -> str:
    el = time.time() - t0
    eta = el / done * (total - done) if done else float("nan")
    return f"[{done}/{total}] {el:6.0f}s elapsed, about {eta:5.0f}s left {label}"


def run_grid(tag: str, instances: Sequence[Instance], specs: Sequence[EnvSpec],
             methods: Sequence[str] = ex.DEFAULT_METHODS, seeds: Sequence[int] = (0, 1, 2),
             budget: int = 1040, eta: float = 0.1, keep_front: bool = False,
             extra: Optional[dict] = None, workers: int = 0, env_seed_of=None,
             cache_dir: Optional[str] = None, progress: bool = True, competitors: bool = True):
    """Run every method on every (instance, environment); returns (DataFrame, fronts, cells).

    `competitors=True` makes the plant-inspired methods, MOEA/D and the no-dominance variant
    available by name in every worker, next to the methods of `experiments.registry`.
    """
    if competitors:
        from . import competitors as comp
        comp.install()
    jobs: List[tuple] = []
    for k, inst in enumerate(instances):
        for spec in specs:
            es = env_seed_of(k) if env_seed_of else k
            for m in methods:
                jobs.append((tag, inst, spec, es, [m], list(seeds), budget, eta, keep_front, dict(extra or {})))
    total = len(jobs)
    results: Dict[int, tuple] = {}

    code = _source_hash() if cache_dir else ""
    keys: Dict[int, str] = {}
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        for i, job in enumerate(jobs):
            keys[i] = _job_key(job, code)
            path = os.path.join(cache_dir, keys[i] + ".pkl")
            if os.path.exists(path):
                try:
                    with open(path, "rb") as fh:
                        results[i] = pickle.load(fh)
                except Exception:
                    os.remove(path)                       # unreadable (interrupted write): redo
    todo = [(i, j) for i, j in enumerate(jobs) if i not in results]
    todo.sort(key=lambda t: -_weight(t[1][4][0], len(t[1][5]), t[1][1].n))
    if progress and results:
        print(f"{tag}: {len(results)} of {total} jobs found in {cache_dir}", file=sys.stderr, flush=True)

    def store(i, rows, fronts, cell):
        results[i] = (rows, fronts, cell)
        if cache_dir:
            tmp = os.path.join(cache_dir, keys[i] + ".tmp")
            with open(tmp, "wb") as fh:
                pickle.dump(results[i], fh, protocol=4)
            os.replace(tmp, os.path.join(cache_dir, keys[i] + ".pkl"))

    n_workers = resolve_workers(workers, len(todo))
    t0 = time.time()
    done = len(results)
    failure = None
    if todo:
        if progress:
            print(f"{tag}: {len(todo)} jobs on {n_workers} worker(s)", file=sys.stderr, flush=True)
        if n_workers == 1:
            _initialise(competitors)
            stream = (_worker(t) for t in todo)
            pool = None
        else:
            ctx = mp.get_context("fork" if "fork" in mp.get_all_start_methods() else "spawn")
            pool = ctx.Pool(n_workers, initializer=_initialise, initargs=(competitors,))
            stream = pool.imap_unordered(_worker, todo, chunksize=1)
        try:
            for i, rows, fronts, cell, err in stream:
                if err:
                    failure = err
                    break
                store(i, rows, fronts, cell)
                done += 1
                if progress and (done == total or done % max(1, total // 50) == 0):
                    print(_bar(done, total, t0, tag), file=sys.stderr, flush=True)
        finally:
            if pool is not None:
                pool.terminate()
                pool.join()
    if failure:
        raise RuntimeError("a job failed:\n" + failure)

    rows, fronts, cells, seen = [], {}, [], set()
    for i in range(total):
        r, f, c = results[i]
        rows += r
        fronts.update(f)
        key = (c[0].name, c[1].name)
        if key not in seen:                               # one cell per (instance, environment)
            seen.add(key)
            cells.append(c)
    return pd.DataFrame(rows), fronts, cells
