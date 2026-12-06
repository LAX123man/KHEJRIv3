import unittest

import numpy as np

from khejri import competitors
from khejri.envs import STANDARD, make_state
from khejri.instances import synthetic_instance
from khejri.plant import MoeadConfig, PLANT_METHODS, das_dennis, run_moead, run_plant
from khejri.search import Problem


class PlantTests(unittest.TestCase):
    def setUp(self):
        self.inst = synthetic_instance(3, n=20)
        self.st = make_state(self.inst, STANDARD["E2"], 3)

    def test_budget_is_exact_and_fronts_feasible(self):
        for name in PLANT_METHODS:
            prob = Problem(self.inst, self.st)
            r = run_plant(prob, name, 200, 1)
            self.assertEqual(r.evals, 200, name)
            ok = self.inst.F[np.arange(self.inst.n)[None, :], r.X].all()
            self.assertTrue(ok, name)
            self.assertTrue(np.isfinite(r.Zr).all(), name)

    def test_same_seed_same_front(self):
        a = run_plant(Problem(self.inst, self.st), "IWO", 200, 5)
        b = run_plant(Problem(self.inst, self.st), "IWO", 200, 5)
        np.testing.assert_array_equal(a.Zr, b.Zr)

    def test_moead(self):
        r = run_moead(Problem(self.inst, self.st), MoeadConfig(budget=200), 2)
        self.assertEqual(r.evals, 200)
        self.assertEqual(r.diag["subproblems"], 36)
        self.assertTrue(self.inst.F[np.arange(self.inst.n)[None, :], r.X].all())

    def test_lattice(self):
        w = das_dennis(3, 40)
        self.assertEqual(len(w), 36)
        np.testing.assert_allclose(w.sum(axis=1), 1.0, atol=1e-4)

    def test_registry_entries(self):
        reg = competitors.registry()
        for name in competitors.COMPETITORS:
            r = reg[name](Problem(self.inst, self.st), 0, 100)
            self.assertEqual(r.evals, 100)


if __name__ == "__main__":
    unittest.main()
