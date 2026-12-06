"""Planning and executing on QAISim-style episodes, with a stand-in environment that follows the
attribute and step conventions of QRLEnv (global queue) and of a per-node ParetoQRLEnv."""
import types
import unittest

import numpy as np

from khejri.qaisim_adapter import check_episode, instance_from_env
from khejri.qaisim_bench import run_episodes, summarise


class _Task:
    def __init__(self, qubits, layers, arrival):
        self.num_qubits, self.circuit_layers, self.arrival_time, self.shots = qubits, layers, arrival, 1024


class _Env:
    def __init__(self, queue_model=None, n=10, shuffled=False):
        if queue_model:
            self.queue_model = queue_model
        self.n, self.shuffled = n, shuffled
        self.qnodes = [types.SimpleNamespace(name=f"n{j}", num_qubits=q, clops=c, eplg=e)
                       for j, (q, c, e) in enumerate([(156, 180e3, 3.7e-3), (133, 200e3, 9e-3),
                                                      (127, 220e3, 6e-3), (27, 66e3, 1.5e-2)])]

    def reset(self):
        arr = np.sort(np.random.uniform(0, 60, self.n))
        tasks = [_Task(int(np.random.randint(2, 40)), int(np.random.randint(50, 4000)), a) for a in arr]
        if self.shuffled:
            tasks = [tasks[i] for i in np.random.permutation(self.n)]
        self._queue = tasks
        self._var = [{133: _Task(0, 2 * t.circuit_layers, 0.0)} for t in tasks]
        self.current_qtask, self.qtasks = tasks[0], tasks[1:]
        self.current_ibm_qtask, self.ibm_qtasks = self._var[0], self._var[1:]
        self._free = np.zeros(len(self.qnodes))
        self._now = 0.0
        self._k = 0
        return {}, {}

    def step(self, a):
        task, var = self._queue[self._k], self._var[self._k]
        node = self.qnodes[a]
        layers = var[node.num_qubits].circuit_layers if node.num_qubits in var else task.circuit_layers
        base = self._free[a] if getattr(self, "queue_model", "global") == "per_node" else self._now
        start = max(task.arrival_time, base)
        end = start + layers / node.clops * task.shots
        self._free[a], self._now = end, end
        self._k += 1
        done = self._k == len(self._queue)
        self.current_qtask = None if done else self._queue[self._k]
        return {}, -(start - task.arrival_time), done, False, {"waiting_time": start - task.arrival_time}


class QaisimBenchTests(unittest.TestCase):
    def test_conformance_global_and_per_node(self):
        for qm in (None, "per_node"):
            env = _Env(qm)
            errs = [check_episode(env, seed=k)["error"] for k in range(3)]
            self.assertLess(max(errs), 1e-9, qm)

    def test_unsorted_tasks_are_refused(self):
        env = _Env(shuffled=True)
        env.reset()
        with self.assertRaises(ValueError):
            instance_from_env(env)

    def test_run_and_summary(self):
        for qm in (None, "per_node"):
            env = _Env(qm)
            df = run_episodes(env, 3, ["KHEJRI-PBC", "NSGA-II matched", "EFT"], seed=5, budget=100)
            self.assertEqual(len(df), 9)
            self.assertTrue(df.reproducible.all())
            self.assertLess(df.env_error.max(), 1e-9)
            self.assertEqual(int(df.env_penalty_steps.sum()), 0)
            s = summarise(df, "KHEJRI-PBC")
            self.assertEqual(len(s), 3)
            self.assertIn("p_holm", s)

    def test_workers_do_not_change_the_rows(self):
        ms = ["KHEJRI-PBC", "NSGA-II matched", "EFT"]
        one = run_episodes(_Env("per_node"), 3, ms, seed=5, budget=100, workers=1)
        two = run_episodes(_Env("per_node"), 3, ms, seed=5, budget=100, workers=2)
        cols = [c for c in one.columns if c != "plan_seconds"]
        self.assertTrue(one[cols].equals(two[cols]))

    def test_no_live(self):
        df = run_episodes(_Env(), 2, ["EFT"], budget=50, live=False)
        self.assertNotIn("env_error", df)


if __name__ == "__main__":
    unittest.main()
