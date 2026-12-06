"""Comparison tables and the rule for the default configuration."""
import tempfile
import unittest

import numpy as np
import pandas as pd

from khejri import compare


def _frame():
    rng = np.random.default_rng(0)
    rows = []
    for env in ("E1", "E2", "E3", "E3o", "E4"):
        for i in range(12):
            base = 1.0 + 0.01 * i
            for m, gain in (("KHEJRI", 0.0), ("better", 0.01 * base if env != "E1" else 0.0),
                            ("tiny", 0.0004 * base), ("worse", -0.02 * base)):
                for s in range(3):
                    rows.append(dict(instance=f"i{i}", env=env, method=m, seed=s, hv=base + gain + 1e-5 * rng.normal(),
                                     seconds=1.0, eps_wait=2.0 - (1.0 if m == "better" else 0.0), eps_lat=5.0, eps_lam=1.0))
    return pd.DataFrame(rows)


class CompareTests(unittest.TestCase):
    def test_verdicts_and_rule(self):
        long = compare.comparison(_frame(), "KHEJRI")
        v = long.set_index(["env", "method"]).verdict
        self.assertEqual(v[("E2", "better")], "better")
        self.assertEqual(v[("E2", "worse")], "worse")
        self.assertIn(v[("E2", "tiny")], ("same (within margin)", "no difference"))
        rule = compare.promotion(long, "KHEJRI").set_index("method")
        self.assertTrue(rule.loc["better", "qualifies"])
        self.assertFalse(rule.loc["tiny", "qualifies"])
        self.assertFalse(rule.loc["worse", "qualifies"])
        self.assertTrue(rule.loc["better", "default"])
        self.assertEqual(int(rule["default"].sum()), 1)

    def test_only_eligible_methods_can_be_default(self):
        long = compare.comparison(_frame(), "KHEJRI")
        rule = compare.promotion(long, "KHEJRI", eligible=["tiny"]).set_index("method")
        self.assertFalse(rule["default"].any())

    def test_tables_are_written(self):
        with tempfile.TemporaryDirectory() as d:
            os = __import__("os")
            tabs = compare.write_tables(_frame(), d, "KHEJRI")
            for f in ("variants_long.csv", "variants_hv.csv", "variants_promotion.csv", "variants_rank.csv"):
                self.assertTrue(os.path.exists(f"{d}/{f}"), f)
            self.assertTrue(all(f.endswith(".csv") for f in os.listdir(d)), "only CSV tables are written")
            self.assertIn("E2", tabs["hv"].columns)

    def test_merge_keeps_one_copy_of_a_run(self):
        f = _frame()
        self.assertEqual(len(compare.merge_runs([f, f])), len(f))

    def test_unknown_reference(self):
        with self.assertRaises(ValueError):
            compare.comparison(_frame(), "nothing")


if __name__ == "__main__":
    unittest.main()
