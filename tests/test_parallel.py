"""The multicore runner gives the rows of the serial runner and can resume."""
import tempfile
import unittest

import numpy as np

from khejri import experiments as ex, parallel as par, selection
from khejri.envs import STANDARD
from khejri.instances import synthetic_instance


def _grid(**kw):
    insts = [synthetic_instance(7000 + k, n=24) for k in range(2)]
    specs = [STANDARD[e] for e in ("E1", "E2", "E4")]
    return par.run_grid("t", insts, specs, ["KHEJRI", "KHEJRI-PBC", "NSGA-II matched", "EFT"], [0, 1],
                        budget=120, keep_front=True, env_seed_of=lambda k: 7000 + k, progress=False, **kw)


class ParallelTests(unittest.TestCase):
    def test_same_rows_as_serial_runner(self):
        insts = [synthetic_instance(7000 + k, n=24) for k in range(2)]
        specs = [STANDARD[e] for e in ("E1", "E2", "E4")]
        ref, fronts, cells = ex.run_grid("t", insts, specs, ["KHEJRI", "KHEJRI-PBC", "NSGA-II matched", "EFT"], [0, 1],
                                         budget=120, keep_front=True, workers=1, env_seed_of=lambda k: 7000 + k)
        for w in (1, 2):
            df, fr, ce = _grid(workers=w)
            cols = [c for c in ref.columns if c not in ("seconds", "trace")]
            self.assertTrue(df[cols].equals(ref[cols]), w)
            self.assertEqual(set(fr), set(fronts))
            self.assertTrue(all(np.array_equal(fr[k], fronts[k]) for k in fr))
            self.assertEqual([(c[0].name, c[1].name) for c in ce], [(c[0].name, c[1].name) for c in cells])

    def test_resume_reuses_finished_jobs(self):
        with tempfile.TemporaryDirectory() as d:
            a, _, _ = _grid(workers=2, cache_dir=d)
            b, _, _ = _grid(workers=1, cache_dir=d)
            self.assertTrue(a.equals(b))                 # the second call read every job from the cache

    def test_competitors_are_known_to_workers(self):
        df, _, _ = par.run_grid("t", [synthetic_instance(7000, n=20)], [STANDARD["E2"]], ["FOA", "MOEA/D"], [0],
                                budget=100, workers=2, progress=False)
        self.assertEqual(sorted(df.method), ["FOA", "MOEA/D"])

    def test_failure_names_the_job(self):
        with self.assertRaises((RuntimeError, KeyError)):
            par.run_grid("t", [synthetic_instance(7000, n=20)], [STANDARD["E2"]], ["no such method"], [0],
                         budget=100, workers=2, progress=False)

    def test_worker_count(self):
        self.assertGreaterEqual(par.available_cpus(), 1)
        self.assertEqual(par.resolve_workers(8, jobs=3), 3)
        self.assertEqual(par.resolve_workers(1), 1)
        self.assertGreaterEqual(par.resolve_workers(0), 1)


class SelectionTests(unittest.TestCase):
    def test_groups_cover_the_registry(self):
        self.assertEqual(set(selection.GROUPS["all"]), set(selection.all_methods()))

    def test_tokens(self):
        r = selection.resolve(["@pbc,KHEJRI", "khejri w/o *"], exclude=["KHEJRI-PBC *"])
        self.assertEqual(r[0], "KHEJRI-PBC")
        self.assertIn("KHEJRI", r)
        self.assertIn("KHEJRI w/o TRE", r)
        self.assertNotIn("KHEJRI-PBC gate all", r)
        self.assertEqual(len(r), len(set(r)))

    def test_default_and_errors(self):
        self.assertEqual(selection.resolve([], default=["EFT"]), ["EFT"])
        with self.assertRaises(ValueError):
            selection.resolve(["KHEJRI-PCB"])
        with self.assertRaises(ValueError):
            selection.resolve(["@nope"])

    def test_hybrid_group_and_aliases(self):
        h = selection.resolve(["@hybrids"])
        self.assertEqual(h, ["KHEJRI", "NSGA-II matched", "KHEJRI + random search", "KHEJRI-PBC",
                             "KHEJRI-PBC + KHEJRI phase", "KHEJRI-PBC + NSGA-II phase", "KHEJRI-PBC + random search phase"])
        self.assertEqual(selection.resolve(["KHEJRI + NSGA-II"]), ["NSGA-II matched"])
        self.assertEqual(selection.resolve(["PBC", "KHEJRI phase + PBC", "PBC + random search"]),
                         ["KHEJRI-PBC", "KHEJRI-PBC + KHEJRI phase", "KHEJRI-PBC + random search phase"])

    def test_every_hybrid_runs_and_counts_its_work(self):
        __import__("khejri.competitors")          # registers the competitors
        inst = synthetic_instance(7000, n=20)
        df, _, _ = par.run_grid("t", [inst], [STANDARD["E2"]], selection.resolve(["@hybrids"]), [0],
                                budget=200, workers=1, progress=False)
        self.assertEqual(len(df), 7)
        self.assertTrue((df.hv > 0).all())
        self.assertTrue((df.evals <= 200 + 40).all())


class AlgorithmFacadeTests(unittest.TestCase):
    def test_engines_and_deploy(self):
        from khejri import algorithm
        from khejri.envs import make_state, simulate
        inst = synthetic_instance(7000, n=20)
        st = make_state(inst, STANDARD["E2"], 7000)
        for engine in ("beam", "evolutionary", None):
            res = algorithm.solve(inst, st, engine, budget=100)
            plan = algorithm.deploy(res, "eps")
            self.assertEqual(plan.shape, (inst.n,))
            self.assertTrue(inst.F[np.arange(inst.n), plan].all())
            self.assertTrue(np.isfinite(simulate(inst, st, plan[None, :])).all())
        with self.assertRaises(ValueError):
            algorithm.solve(inst, st, "other")


if __name__ == "__main__":
    unittest.main()
