"""Exactness and consistency of the Pareto beam construction."""
import unittest

import numpy as np

from khejri.beam import children_per_state, enumerate_front, pareto_beam
from khejri.envs import STANDARD, make_state, simulate
from khejri.indicators import pareto_filter
from khejri.instances import synthetic_instance


def same_set(A, B, tol=1e-9):
    A = A[np.lexsort(A.T)]
    B = B[np.lexsort(B.T)]
    return A.shape == B.shape and np.allclose(A, B, rtol=tol, atol=tol)


class BeamTests(unittest.TestCase):
    def test_objectives_match_simulator(self):
        for env in ("E1", "E2", "E3", "E3o", "E4"):
            inst = synthetic_instance(11, n=30)
            st = make_state(inst, STANDARD[env], 2)
            r = pareto_beam(inst, st, 40)
            self.assertTrue(np.allclose(simulate(inst, st, r.X), r.Z, rtol=1e-12, atol=1e-12), env)

    def test_unbounded_state_dominance_is_exact(self):
        # N = 6 circuits, 5 QNodes (at most 15 625 schedules): the Pareto set of objective vectors
        # found with state dominance and no truncation equals the enumerated one.
        for env in ("E1", "E2", "E3", "E3o"):
            for seed in (1, 2):
                inst = synthetic_instance(seed, n=6)
                st = make_state(inst, STANDARD[env], seed)
                front = enumerate_front(inst, st)
                r = pareto_beam(inst, st, 100000, gate="all", dominance=True)
                found = pareto_filter(r.Z)
                self.assertTrue(same_set(front, found), f"{env} seed {seed}")

    def test_dominance_removes_states_without_changing_the_front(self):
        inst = synthetic_instance(3, n=6)
        st = make_state(inst, STANDARD["E2"], 3)
        a = pareto_beam(inst, st, 100000, gate="all", dominance=True)
        b = pareto_beam(inst, st, 100000, gate="all", dominance=False)
        self.assertGreater(a.removed, 0)
        self.assertLess(a.placements, b.placements)
        self.assertTrue(same_set(pareto_filter(a.Z), pareto_filter(b.Z)))

    def test_root_zone_gate_is_exact_under_serial_queue(self):
        inst = synthetic_instance(5, n=6)
        st = make_state(inst, STANDARD["E1"], 5)
        front = enumerate_front(inst, st)
        r = pareto_beam(inst, st, 100000, gate="rz", dominance=True)
        self.assertTrue(same_set(front, pareto_filter(r.Z)))

    def test_width_and_work(self):
        inst = synthetic_instance(7, n=50)
        st = make_state(inst, STANDARD["E2"], 7)
        r = pareto_beam(inst, st, 30)
        self.assertLessEqual(len(r.X), 30)
        self.assertLessEqual(r.placements, 30 * inst.m * inst.n)
        self.assertGreater(children_per_state(inst, st, "rz+"), 1.0)
        self.assertTrue(inst.F[np.arange(inst.n)[None, :], r.X].all())


if __name__ == "__main__":
    unittest.main()
