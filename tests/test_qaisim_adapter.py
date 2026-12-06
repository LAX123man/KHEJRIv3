"""The QAISim adapter, exercised with a stand-in for the environment (the real one needs the
QAISim repository)."""
import types
import unittest

import numpy as np

from khejri.qaisim_adapter import check_episode, instance_from_env


class _Task:
    def __init__(self, qubits, layers, arrival):
        self.num_qubits, self.circuit_layers, self.arrival_time, self.shots = qubits, layers, arrival, 1024


class _Env:
    """Serial-queue stand-in that follows the attribute and step conventions of QRLEnv."""

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
        self.qnodes = [types.SimpleNamespace(name=f"n{j}", num_qubits=q, clops=c, eplg=e)
                       for j, (q, c, e) in enumerate([(156, 180e3, 3.7e-3), (133, 200e3, 9e-3), (27, 66e3, 1.5e-2)])]

    def reset(self):
        n = 8
        arr = np.sort(self.rng.uniform(0, 60, n))
        tasks = [_Task(int(self.rng.integers(2, 40)), int(self.rng.integers(50, 4000)), a) for a in arr]
        self.current_qtask, self.qtasks = tasks[0], tasks[1:]
        self.current_ibm_qtask = {133: _Task(0, 3 * tasks[0].circuit_layers, 0.0)}
        self.ibm_qtasks = [{133: _Task(0, 3 * t.circuit_layers, 0.0)} for t in self.qtasks]
        self._queue = list(tasks)
        self._free = 0.0
        self._k = 0

    def step(self, a):
        task = self._queue[self._k]
        var = self.current_ibm_qtask if self._k == 0 else self.ibm_qtasks[self._k - 1]
        node = self.qnodes[a]
        layers = var[node.num_qubits].circuit_layers if node.num_qubits in var else task.circuit_layers
        start = max(task.arrival_time, self._free)
        self._free = start + layers / node.clops * task.shots
        self._k += 1
        done = self._k == len(self._queue)
        self.current_qtask = None if done else self._queue[self._k]
        return None, 0.0, done, False, {"waiting_time": start - task.arrival_time}


class AdapterTests(unittest.TestCase):
    def test_instance_from_env(self):
        env = _Env()
        env.reset()
        inst = instance_from_env(env)
        self.assertEqual((inst.n, inst.m), (8, 3))
        self.assertTrue((np.diff(inst.arrival) >= 0).all())
        j = 1                                           # the 133-qubit node uses the transpiled depth
        i = 0
        expect = 3 * env.current_qtask.circuit_layers / 200e3 * 1024
        self.assertAlmostEqual(inst.T[i, j], expect, places=9)
        self.assertEqual(inst.F[:, 2].sum(), int((np.array([t.num_qubits for t in [env.current_qtask] + env.qtasks]) <= 27).sum()))

    def test_replay_matches_environment(self):
        for seed in range(3):
            self.assertLess(check_episode(_Env(seed), seed)["error"], 1e-9)


if __name__ == "__main__":
    unittest.main()
