"""Bridge to the QAISim environment: episodes as `Instance` objects and a conformance check.

The QAISim repository is not a dependency of this package. Point `repo_root` at a checkout that
contains `qaisim/` and the dataset file; the two modules that are needed are loaded directly and
the machine-learning imports of the package are stubbed, so TensorFlow and Cirq are not required.
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import types
from typing import Dict, List, Optional

import numpy as np

if __package__ in (None, ""):                      # run as a file rather than as part of the package
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    from khejri.envs import STANDARD, make_state, simulate
    from khejri.fleet import Fleet, QNode
    from khejri.instances import Instance, lambda_from_layers
else:
    from .envs import STANDARD, make_state, simulate
    from .fleet import Fleet, QNode
    from .instances import Instance, lambda_from_layers

_MARKER = os.path.join("qaisim", "qrl", "qrl_env.py")


def find_repo_root(hint: Optional[str] = None) -> str:
    """Directory that contains `qaisim/`. Checks the hint, then every parent of the working
    directory and of this file."""
    starts = [hint] if hint else []
    starts += [os.getcwd(), os.path.dirname(os.path.abspath(__file__))]
    for start in starts:
        d = os.path.abspath(start)
        while True:
            if os.path.exists(os.path.join(d, _MARKER)):
                return d
            parent = os.path.dirname(d)
            if parent == d:
                break
            d = parent
    raise FileNotFoundError(f"no directory containing {_MARKER} found; pass --repo-root")


def load_qrl_env(repo_root: Optional[str] = None):
    """Import QAISim's `QRLEnv`; returns (QRLEnv, pure fleet factory, noisy fleet factory, Dataset)."""
    for name in ("tensorflow", "cirq", "cirq.circuits", "cirq.circuits.circuit", "keras"):
        sys.modules.setdefault(name, types.ModuleType(name))
    if not hasattr(sys.modules["cirq.circuits.circuit"], "Circuit"):
        sys.modules["cirq.circuits.circuit"].Circuit = object

    def load(name, path):
        if name in sys.modules and getattr(sys.modules[name], "__file__", None):
            return sys.modules[name]
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod

    root = find_repo_root(repo_root)
    if "qaisim" not in sys.modules or not hasattr(sys.modules.get("qaisim"), "QTask"):
        pkg = types.ModuleType("qaisim")
        pkg.__path__ = [f"{root}/qaisim"]
        sys.modules["qaisim"] = pkg
        utils = load("qaisim.utils", f"{root}/qaisim/utils.py")
        qtask = load("qaisim.qtask", f"{root}/qaisim/qtask.py")
        qnode = load("qaisim.qnode", f"{root}/qaisim/qnode.py")
        broker = load("qaisim.broker", f"{root}/qaisim/broker.py")
        for key, val in (("QTask", qtask.QTask), ("QNode", qnode.QNode),
                         ("QNodeParams", qnode.QNodeParams), ("Broker", broker.Broker),
                         ("utils", utils), ("Dataset", utils.Dataset)):
            setattr(pkg, key, val)
        qrl = types.ModuleType("qaisim.qrl")
        qrl.__path__ = [f"{root}/qaisim/qrl"]
        sys.modules["qaisim.qrl"] = qrl
    nodes = load("qaisim.qrl.env_qnodes", f"{root}/qaisim/qrl/env_qnodes.py")
    env = load("qaisim.qrl.qrl_env", f"{root}/qaisim/qrl/qrl_env.py")
    return env.QRLEnv, nodes.ibm_qnodes, nodes.qnodes_for_noisy_exp, sys.modules["qaisim.utils"].Dataset


def spec_for_env(env, queue_model: Optional[str] = None):
    """Environment specification that models the queue of `env`: E1 for the single global queue of
    QRLEnv, E2 for ParetoQRLEnv(queue_model="per_node")."""
    qm = queue_model or getattr(env, "queue_model", None)
    return STANDARD["E2"] if qm in ("per_node", "per-node", "node") else STANDARD["E1"]


def load_env_class(repo_root: Optional[str] = None, kind: str = "qrl"):
    """`QRLEnv` (single global queue) or `ParetoQRLEnv` (selectable queue model), plus the QNode
    fleet factories and the dataset class."""
    QRLEnv, pure, noisy, Dataset = load_qrl_env(repo_root)
    if kind == "qrl":
        return QRLEnv, pure, noisy, Dataset
    root = find_repo_root(repo_root)
    path = os.path.join(root, "qaisim", "qrl", "pareto_env.py")
    name = "qaisim.qrl.pareto_env"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod.ParetoQRLEnv, pure, noisy, Dataset


def instance_from_env(env, transpiled: bool = True) -> Instance:
    """Snapshot of a freshly reset environment (call right after `env.reset()`).

    The executed depth of a circuit on a QNode follows `QRLEnv.step`: the transpiled variant is
    used when the QNode's width is a key of the circuit's transpiled dictionary, and the original
    circuit otherwise (this is the untranspiled depth of the 27-qubit QNode).
    """
    tasks = [env.current_qtask] + list(env.qtasks)
    variants = [getattr(env, "current_ibm_qtask", None)] + list(getattr(env, "ibm_qtasks", []) or [])
    nodes = list(env.qnodes)
    qubits = np.array([nd.num_qubits for nd in nodes], dtype=float)
    clops = np.array([nd.clops for nd in nodes], dtype=float)
    eplg = np.array([getattr(nd, "eplg", 1e-3) for nd in nodes], dtype=float)
    n, m = len(tasks), len(nodes)
    layers = np.zeros((n, m))
    for i, task in enumerate(tasks):
        var = variants[i] if i < len(variants) else None
        for j in range(m):
            depth = task.circuit_layers
            if transpiled and isinstance(var, dict) and int(qubits[j]) in var:
                depth = var[int(qubits[j])].circuit_layers
            layers[i, j] = depth
    shots = np.array([getattr(t, "shots", 1024) for t in tasks], dtype=float)
    width = np.array([t.num_qubits for t in tasks], dtype=float)
    feas = width[:, None] <= qubits[None, :]
    fleet = Fleet(tuple(QNode(getattr(nd, "name", f"qnode{j}"), int(qubits[j]), float(clops[j]),
                              float(eplg[j]), 3.0) for j, nd in enumerate(nodes)))
    t = layers / clops[None, :] * shots[:, None]
    lam = lambda_from_layers(layers, eplg)
    arrival = np.array([t_.arrival_time for t_ in tasks], dtype=float)
    if np.any(np.diff(arrival) < 0):
        raise ValueError("the environment presents its tasks out of arrival order; the evaluator "
                         "dispatches in arrival order and cannot model that episode")
    return Instance(arrival, width, t, lam, feas, fleet, name="qaisim")


def episodes(repo_root: Optional[str], dataset: str, count: int, seed: int = 0, backend: str = "pure",
             transpiled: bool = True) -> List[Instance]:
    QRLEnv, pure, noisy, Dataset = load_qrl_env(repo_root)
    np.random.seed(seed)
    env = QRLEnv(Dataset(file_name=resolve_dataset(dataset, repo_root)), pure if backend == "pure" else noisy)
    out = []
    for k in range(count):
        env.reset()
        inst = instance_from_env(env, transpiled)
        inst.name = f"qaisim_{k}"
        out.append(inst)
    return out


def check_episode(env, seed: int = 0) -> Dict[str, float]:
    """Execute a random feasible plan in the environment and replay it in the evaluator.

    The evaluator uses the queue model of the environment (E1 for QRLEnv, E2 for a per-node
    ParetoQRLEnv). Returns the total waiting time the environment reports, the one recomputed
    here and their absolute difference, which is zero when the evaluator models the environment.
    """
    reset_env(env)
    inst = instance_from_env(env)
    rng = np.random.default_rng(seed)
    plan = np.array([rng.choice(np.flatnonzero(inst.F[i])) for i in range(inst.n)], dtype=int)
    replay = simulate(inst, make_state(inst, spec_for_env(env)), plan[None, :])[0, 0]
    live = execute_plan(env, plan)
    return dict(n=inst.n, env_wait=live["total_wait"], replay_wait=float(replay),
                error=abs(float(replay) - live["total_wait"]))


def reset_env(env, seed: Optional[int] = None):
    """Reset the environment; with a seed the episode can be regenerated exactly."""
    if seed is not None:
        import random
        random.seed(seed)
        np.random.seed(seed)
    out = env.reset()
    return out[0] if isinstance(out, tuple) else out


def execute_plan(env, actions: np.ndarray) -> Dict[str, float]:
    """Step a freshly reset environment through `actions` and return what the environment reports.

    waits holds info["waiting_time"] of every step. QRLEnv reports -10 for an infeasible action;
    penalty_steps counts those steps and `total_wait` leaves them out.
    """
    waits: List[float] = []
    reward = 0.0
    steps = 0
    for a in np.asarray(actions, dtype=int):
        if env.current_qtask is None:
            break
        out = env.step(int(a))
        if len(out) == 5:
            _, r, terminated, truncated, info = out
            done = bool(terminated) or bool(truncated)
        else:
            _, r, done, info = out
        reward += float(r)
        waits.append(float(info.get("waiting_time", np.nan)))
        steps += 1
        if done:
            break
    w = np.array(waits, dtype=float)
    ok = w > -10.0 + 1e-9
    return dict(steps=steps, reward=reward, total_wait=float(w[ok].sum()),
                mean_wait=float(w[ok].mean()) if ok.any() else float("nan"),
                penalty_steps=int((~ok).sum()), mean_wait_env=float(np.nanmean(w)) if len(w) else float("nan"))


def resolve_dataset(path: str, repo_root: Optional[str] = None) -> str:
    if os.path.exists(path):
        return path
    alt = os.path.join(find_repo_root(repo_root), path)
    if os.path.exists(alt):
        return alt
    raise FileNotFoundError(f"dataset not found: {path}")


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Replay random feasible actions of QRLEnv in E1.")
    ap.add_argument("--repo-root", default=None, help="directory that contains qaisim/ (found automatically)")
    ap.add_argument("--dataset", default=os.path.join("data", "qtasks_test.csv"))
    ap.add_argument("--backend", default="pure", choices=["pure", "noisy"])
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--tol", type=float, default=1e-6)
    a = ap.parse_args(argv)
    QRLEnv, pure, noisy, Dataset = load_qrl_env(a.repo_root)
    np.random.seed(12)
    env = QRLEnv(Dataset(file_name=resolve_dataset(a.dataset, a.repo_root)), pure if a.backend == "pure" else noisy)
    rows = [check_episode(env, seed=k) for k in range(a.episodes)]
    print(f"{'episode':>7}{'tasks':>7}{'env wait':>14}{'replay wait':>14}{'abs error':>14}")
    for k, r in enumerate(rows):
        print(f"{k:>7}{r['n']:>7}{r['env_wait']:>14.4f}{r['replay_wait']:>14.4f}{r['error']:>14.3e}")
    worst = max(r["error"] for r in rows)
    print(f"largest error {worst:.3e} (tolerance {a.tol:g})")
    if worst > a.tol:
        print("The serial-queue replay does not reproduce the environment; do not use the adapter results.")
        return 1
    print("The serial-queue replay reproduces the environment.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
