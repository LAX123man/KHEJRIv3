"""Tests for the corrections of the revision (run with: python -m unittest tests.test_corrections)."""
import os
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import khejri.search as S
from khejri import analysis as an
from khejri import experiments as ex
from khejri import stats
from khejri.envs import E1, E2, make_state
from khejri.indicators import hypervolume
from khejri.instances import synthetic_instance


class AccountingTests(unittest.TestCase):
    """Problem.evaluate is the only place where a search reads objectives."""

    def setUp(self):
        self.inst = synthetic_instance(5, n=30)
        self.st = make_state(self.inst, E2, 5)

    def test_search_never_simulates_outside_evaluate(self):
        calls = {"sim": 0, "ev": 0}
        real_sim, real_ev = S.simulate, S.Problem.evaluate

        def sim(*a, **k):
            calls["sim"] += 1
            return real_sim(*a, **k)

        def ev(self_, X, detail=False):
            calls["ev"] += 1
            return real_ev(self_, X, detail)

        S.simulate, S.Problem.evaluate = sim, ev
        try:
            r = S.run_khejri(S.Problem(self.inst, self.st), S.KhejriConfig(), 1)
        finally:
            S.simulate, S.Problem.evaluate = real_sim, real_ev
        self.assertEqual(r.evals, 1040)
        self.assertEqual(calls["sim"], calls["ev"])      # one simulation per evaluate call, nothing else

    def test_default_khejri_matches_original_implementation(self):
        """Fronts of the original code, recorded before the refactoring (instance 5, n=30, seed 1)."""
        for env, hv, zsum in ((E2, 1.307930602133, 217345.249683), (E1, 1.165801084534, 471889.731152)):
            st = make_state(self.inst, env, 5)
            r = S.run_khejri(S.Problem(self.inst, st), S.KhejriConfig(), 1)
            self.assertAlmostEqual(hypervolume(r.Zs), hv, places=9)
            self.assertAlmostEqual(float(r.Zr.sum()), zsum, places=3)

    def test_legacy_control_is_reproducible(self):
        r = S.run_khejri(S.Problem(self.inst, self.st), S.KhejriConfig(variation="nsga2", restarts=True), 1)
        self.assertAlmostEqual(hypervolume(r.Zs), 1.310509432984, places=9)


class ControlTests(unittest.TestCase):
    def setUp(self):
        self.inst = synthetic_instance(5, n=30)
        self.st = make_state(self.inst, E2, 5)

    def _run(self, **kw):
        return S.run_khejri(S.Problem(self.inst, self.st), S.KhejriConfig(**kw), 1)

    def test_matched_control_is_textbook(self):
        r = ex.registry()["NSGA-II matched"](S.Problem(self.inst, self.st), 1, 1040)
        self.assertEqual(r.diag["restarts"], 0)
        self.assertEqual(r.diag["op_tre"] + r.diag["op_rb"], 0)
        self.assertEqual(r.evals, 1040)

    def test_legacy_matched_control_restarts(self):
        r = ex.registry()["NSGA-II matched + restarts"](S.Problem(self.inst, self.st), 1, 1040)
        self.assertGreater(r.diag["restarts"], 0)

    def test_component_switches(self):
        self.assertGreater(self._run().diag["restarts"], 0)
        self.assertEqual(self._run(restarts=False).diag["restarts"], 0)
        self.assertEqual(self._run(use_rb=False).diag["op_rb"], 0)
        self.assertEqual(self._run(use_tre=False).diag["op_tre"], 0)
        d = self._run(use_rb=False, use_tre=False).diag
        self.assertEqual(d["op_tre"] + d["op_rb"], 0)
        for kw in (dict(srf=False), dict(adapt=False)):
            self.assertEqual(self._run(**kw).evals, 1040)

    def test_every_registered_method_spends_the_budget(self):
        reg = ex.registry()
        for name in ex.ABLATION_METHODS:
            r = reg[name](S.Problem(self.inst, self.st), 0, 520)
            self.assertEqual(r.evals, 520, name)
            self.assertTrue(self.inst.F[np.arange(self.inst.n)[None, :], r.X].all(), name)

    def test_method_table_matches_registry(self):
        self.assertEqual(set(ex.method_table().method), set(ex.registry()))
        self.assertTrue(set(ex.DEFAULT_METHODS) <= set(ex.registry()))
        self.assertTrue(set(ex.ABLATION_METHODS) <= set(ex.registry()))


class DeploymentTests(unittest.TestCase):
    def test_rules_read_the_trimmed_front(self):
        inst = synthetic_instance(0, n=100)
        df, fronts, _ = ex.run_grid("t", [inst], [E2], ["NSGA-II"], [0], workers=1, keep_front=True)
        r = df.iloc[0]
        F = fronts[(inst.name, "E2", "NSGA-II", 0)]
        self.assertLessEqual(len(F), 50)
        k = S.epsilon_rule(F)
        self.assertAlmostEqual(r.eps_lam, F[k, 2])
        self.assertAlmostEqual(r.eps_wait * inst.n, F[k, 0])
        self.assertGreaterEqual(r.front_raw, r.front)
        self.assertEqual(r.feas_front, 1.0)
        self.assertTrue(r.feas_eps and r.feas_aasf)

    def _toy(self):
        # two methods, one instance: A's front dominates B's deployed point, B's does not dominate A's
        fronts = {("syn10_0", "E2", "A", 0): np.array([[10.0, 5.0, 2.0], [20.0, 4.0, 1.0]]),
                  ("syn10_0", "E2", "B", 0): np.array([[12.0, 6.0, 3.0], [30.0, 5.0, 2.0]])}
        rows = []
        for (inst, env, m, s), F in fronts.items():
            k = S.epsilon_rule(F)
            a = S.aasf_rule(F)
            rows.append(dict(instance=inst, env=env, method=m, seed=s, hv=1.0, eps_wait=F[k, 0] / 10, eps_lat=F[k, 1],
                             eps_lam=F[k, 2], aasf_wait=F[a, 0] / 10, aasf_lat=F[a, 1], aasf_lam=F[a, 2], seconds=0.1))
        return pd.DataFrame(rows), fronts

    def test_coverage_matrix_is_symmetric_in_methods(self):
        df, fronts = self._toy()
        m = an.coverage_matrix(df, fronts, "eps")
        got = {(r.front_of, r.deployed_by): r.covered for r in m.itertuples()}
        self.assertEqual(set(got), {("A", "B"), ("B", "A")})        # both directions exist, KHEJRI-style reference not required
        self.assertEqual(got[("A", "B")], 1.0)
        self.assertEqual(got[("B", "A")], 0.0)

    def test_common_reference_flags_a_miss(self):
        df, fronts = self._toy()
        dc = an.deployed_common(df, fronts, eps=0.0)               # limit = pooled minimum waiting time
        a = dc[dc.method == "A"].iloc[0]
        b = dc[dc.method == "B"].iloc[0]
        self.assertFalse(a.eps_miss)
        self.assertTrue(b.eps_miss)                                 # B has no schedule that fast
        self.assertAlmostEqual(b.eps_wait * 10, 12.0)               # a missing run deploys its fastest schedule


class StatsTests2(unittest.TestCase):
    def test_tost(self):
        rng = np.random.default_rng(0)
        a = rng.normal(0, 1e-4, 30)
        self.assertLess(stats.tost_paired(a, np.zeros(30), 1e-3), 0.001)          # tiny differences, wide margin: equivalent
        self.assertGreater(stats.tost_paired(a + 5e-3, np.zeros(30), 1e-3), 0.5)   # shifted far outside the margin
        self.assertGreater(stats.tost_paired(a, np.zeros(30), 1e-5), 0.05)         # margin narrower than the noise

    def test_cluster_bootstrap_contains_mean(self):
        rng = np.random.default_rng(1)
        D = rng.normal(0.2, 1.0, (20, 6))
        lo, hi = stats.cluster_bootstrap(D, reps=2000)
        self.assertLess(lo, D.mean())
        self.assertGreater(hi, D.mean())

    def test_family_holm(self):
        f = pd.DataFrame({"p": [0.01, 0.04, 0.03]})
        np.testing.assert_allclose(stats.holm_family(f)["p_holm_family"], [0.03, 0.06, 0.06])

    def test_seed_pairing_report(self):
        rows = []
        for m, seeds in (("A", [0, 1]), ("B", [0, 1]), ("C", [0, 2]), ("EFT", [0])):
            for inst in ("i0", "i1"):
                for s in seeds:
                    rows.append(dict(env="E2", method=m, instance=inst, seed=s))
        rep = stats.seed_pairing_report(pd.DataFrame(rows)).set_index("method")
        self.assertTrue(rep.loc["A", "same_seeds"] and rep.loc["EFT", "same_seeds"])
        self.assertFalse(rep.loc["C", "same_seeds"])

    def test_compare_has_new_columns(self):
        a = np.linspace(1, 2, 10)
        r = stats.compare(a, {"x": a - 0.0003 * np.arange(10)})[0]
        for col in ("rel_diff_pct", "sd_diff", "ties", "tost_0.001", "p_holm"):
            self.assertIn(col, r)


if __name__ == "__main__":
    unittest.main()
