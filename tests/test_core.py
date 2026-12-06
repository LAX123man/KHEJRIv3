import itertools
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from khejri import stats
from khejri.envs import E1, E2, E3, E3_OVERLAP, make_state, simulate
from khejri.fleet import ibm_fleet, random_fleet
from khejri.indicators import hypervolume, nondominated_mask
from khejri.instances import synthetic_instance
from khejri.pruning import root_zones, weights
from khejri.search import (Archive, KhejriConfig, NsgaConfig, Problem, epsilon_rule, run_khejri,
                           run_nsga2, run_random)


def reference_serial(inst, x):
    """Plain-Python single-server queue used to check the vectorised evaluator."""
    c, wait, lat, lam = 0.0, 0.0, 0.0, 0.0
    for i in range(inst.n):
        s = max(inst.arrival[i], c)
        c = s + inst.T[i, x[i]]
        wait += s - inst.arrival[i]
        lat += inst.T[i, x[i]]
        lam += inst.LAM[i, x[i]]
    return np.array([wait, lat, lam / inst.n])


def reference_node(inst, x):
    ready = np.zeros(inst.m)
    wait = lat = lam = 0.0
    for i in range(inst.n):
        j = x[i]
        s = max(inst.arrival[i], ready[j])
        ready[j] = s + inst.T[i, j]
        wait += s - inst.arrival[i]
        lat += inst.T[i, j]
        lam += inst.LAM[i, j]
    return np.array([wait, lat, lam / inst.n])


class EvaluatorTests(unittest.TestCase):
    def setUp(self):
        self.inst = synthetic_instance(3, n=25)
        rng = np.random.default_rng(0)
        self.X = np.array([[rng.choice(np.flatnonzero(self.inst.F[i])) for i in range(25)]
                           for _ in range(6)])

    def test_serial_matches_reference(self):
        st = make_state(self.inst, E1)
        Z = simulate(self.inst, st, self.X)
        for k in range(len(self.X)):
            np.testing.assert_allclose(Z[k], reference_serial(self.inst, self.X[k]), rtol=1e-10)

    def test_node_matches_reference(self):
        st = make_state(self.inst, E2)
        Z = simulate(self.inst, st, self.X)
        for k in range(len(self.X)):
            np.testing.assert_allclose(Z[k], reference_node(self.inst, self.X[k]), rtol=1e-10)

    def test_outage_never_reduces_waiting(self):
        base = simulate(self.inst, make_state(self.inst, E2), self.X)[:, 0]
        out = simulate(self.inst, make_state(self.inst, E3, 1), self.X)[:, 0]
        strict = simulate(self.inst, make_state(self.inst, E3_OVERLAP, 1), self.X)[:, 0]
        self.assertTrue((out >= base - 1e-9).all())
        self.assertTrue((strict >= out - 1e-9).all())

    def test_fastest_assignment_minimises_serial_waiting(self):
        st = make_state(self.inst, E1)
        fast = np.where(self.inst.F, self.inst.T, np.inf).argmin(axis=1)
        z = simulate(self.inst, st, fast[None, :])[0]
        self.assertTrue((simulate(self.inst, st, self.X)[:, :2] >= z[:2] - 1e-9).all())


class PruningTests(unittest.TestCase):
    def test_root_zone_is_nonempty_and_feasible(self):
        for fleet in (ibm_fleet(), random_fleet(4, 6)):
            inst = synthetic_instance(1, n=40, fleet=fleet)
            R = root_zones(inst)
            self.assertTrue(R.any(axis=1).all())
            self.assertFalse((R & ~inst.F).any())

    def test_ibm_synthetic_root_zone(self):
        inst = synthetic_instance(0, n=60)
        names = inst.fleet.names
        R = root_zones(inst)
        self.assertEqual(set(np.flatnonzero(R.any(axis=0))), {names.index("ibm_marrakesh"), names.index("ibm_torino")})

    def test_serial_pruning_is_lossless(self):
        n = 5
        inst = synthetic_instance(2, n=n, fleet=random_fleet(11, 4))
        st = make_state(inst, E1)
        R = root_zones(inst)
        full = np.array(list(itertools.product(*[np.flatnonzero(inst.F[i]) for i in range(n)])))
        pr = np.array(list(itertools.product(*[np.flatnonzero(R[i]) for i in range(n)])))
        Zf, Zp = simulate(inst, st, full), simulate(inst, st, pr)
        pf = Zf[nondominated_mask(Zf)]
        for z in pf:
            self.assertTrue((np.abs(Zp - z) < 1e-9 * (1 + np.abs(z))).all(axis=1).any())

    def test_weights(self):
        inst = synthetic_instance(0, n=30)
        W1 = weights(inst, "rz", 0.1, serial=True)
        W2 = weights(inst, "rz", 0.1, serial=False)
        self.assertTrue((W1[~root_zones(inst)] == 0).all())
        self.assertTrue(np.isclose(W2[inst.F & ~root_zones(inst)], 0.1).all())
        self.assertTrue((weights(inst, "none") == inst.F).all())


class IndicatorTests(unittest.TestCase):
    def test_hypervolume_matches_sampling(self):
        P = np.array([[0.2, 0.5, 0.7], [0.5, 0.2, 0.6], [0.7, 0.6, 0.1]])
        rng = np.random.default_rng(0)
        S = rng.uniform(0, 1.1, (400_000, 3))
        inside = np.zeros(len(S), bool)
        for p in P:
            inside |= (S >= p).all(axis=1)
        self.assertAlmostEqual(hypervolume(P, 1.1), inside.mean() * 1.1 ** 3, delta=3e-3)

    def test_hypervolume_exact_single_point(self):
        self.assertAlmostEqual(hypervolume(np.array([[0.5, 0.5, 0.5]]), 1.1), 0.6 ** 3)

    def test_archive_keeps_extremes_and_bound(self):
        rng = np.random.default_rng(2)
        a = Archive(10)
        pts = rng.dirichlet([1, 1, 1], size=60)
        for k, z in enumerate(pts):
            a.add(np.array([k]), z, z)
        self.assertLessEqual(len(a), 10)
        for d in range(3):
            self.assertTrue(np.isclose(a.Zs[:, d].min(), pts[:, d].min()))


class SearchTests(unittest.TestCase):
    def setUp(self):
        self.inst = synthetic_instance(5, n=30)
        self.st = make_state(self.inst, E2, 5)

    def test_budget_is_exact(self):
        for budget in (520, 1040):
            r = run_khejri(Problem(self.inst, self.st), KhejriConfig(budget=budget), 0)
            self.assertEqual(r.evals, budget)
        r = run_nsga2(Problem(self.inst, self.st), NsgaConfig(), 0)
        self.assertEqual(r.evals, 1040)
        self.assertEqual(run_random(Problem(self.inst, self.st), 1040, 0).evals, 1040)

    def test_solutions_are_feasible_and_nondominated(self):
        r = run_khejri(Problem(self.inst, self.st), KhejriConfig(), 1)
        self.assertTrue(self.inst.F[np.arange(self.inst.n)[None, :], r.X].all())
        self.assertTrue(nondominated_mask(r.Zs).all())

    def test_same_seed_same_result(self):
        a = run_khejri(Problem(self.inst, self.st), KhejriConfig(), 3)
        b = run_khejri(Problem(self.inst, self.st), KhejriConfig(), 3)
        np.testing.assert_array_equal(a.Zs, b.Zs)

    def test_epsilon_rule_endpoints(self):
        Z = np.array([[1.0, 0, 9], [2.0, 0, 5], [3.0, 0, 1]])
        self.assertEqual(epsilon_rule(Z, 0.0), 0)
        self.assertEqual(epsilon_rule(Z, 1.0), 2)


class StatsTests(unittest.TestCase):
    def test_holm(self):
        np.testing.assert_allclose(stats.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])

    def test_exact_wilcoxon_floor(self):
        a = np.arange(1, 11, dtype=float)
        self.assertAlmostEqual(stats.wilcoxon_exact(a + 1, a), 2.0 ** -9, places=6)

    def test_a12(self):
        self.assertEqual(stats.vargha_delaney([3, 4, 5], [1, 2]), 1.0)
        self.assertEqual(stats.vargha_delaney([1, 1], [1, 1]), 0.5)


if __name__ == "__main__":
    unittest.main()
