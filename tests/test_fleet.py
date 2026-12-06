"""Fleets of any size, the workload options and the transpiled-depth library."""
import unittest

import numpy as np

from khejri.fleet import device_table, get_fleet, qaisim_fleet, random_fleet
from khejri.instances import synthetic_instance
from khejri.pruning import root_zones
from khejri.workload import Workload


class TestFleets(unittest.TestCase):
    def test_specifications(self):
        n = len(device_table())
        self.assertGreaterEqual(n, 24)
        for spec, size in (("qaisim5", 5), ("ibm6", 6), ("ibm12", 12), (f"ibm{n}", n), ("random:9:3", 9),
                           ("ibm-random:10:2", 10), ("ibm:fez,torino,kyiv,kolkata,nighthawk,hanoi", 6)):
            f = get_fleet(spec)
            self.assertEqual(f.size, size, spec)
            self.assertEqual(len(set(f.names)), size, spec)
        with self.assertRaises(KeyError):
            get_fleet("ibm:not_a_device")
        with self.assertRaises(ValueError):
            get_fleet("something")

    def test_snapshot_values_are_physical(self):
        t = device_table()
        self.assertTrue(((t.eplg > 0) & (t.eplg < 0.05)).all())
        self.assertTrue((t.clops > 1e5).all())
        self.assertTrue((t.qubits >= 27).all())

    def test_qaisim_fleet_unchanged(self):
        f = qaisim_fleet()
        self.assertEqual(f.names[0], "ibm_marrakesh")
        self.assertEqual(f.size, 5)
        # the default instance must be bit-identical to the one of the shipped results
        a, b = synthetic_instance(3), synthetic_instance(3, fleet=f)
        np.testing.assert_array_equal(a.T, b.T)
        np.testing.assert_array_equal(a.arrival, b.arrival)

    def test_random_fleet_always_fits(self):
        for s in range(50):
            f = random_fleet(s, size=4)
            self.assertGreaterEqual(f.qubits.max(), 50)
            synthetic_instance(s, n=20, fleet=f)


class TestWorkload(unittest.TestCase):
    def test_synthetic_default(self):
        w = Workload()
        self.assertTrue(w.default)
        np.testing.assert_array_equal(w.instance(1).T, synthetic_instance(1).T)

    def test_transpiled_root_zones_differ_between_circuits(self):
        w = Workload("ibm12", "transpiled")
        inst = w.instance(300)
        self.assertEqual(inst.m, 12)
        self.assertTrue(inst.F.any(axis=1).all())
        zones = {tuple(np.flatnonzero(r)) for r in root_zones(inst)}
        self.assertGreater(len(zones), 1)

    def test_tag(self):
        w = Workload("ibm8", "transpiled")
        self.assertEqual(w.tag(), dict(fleet="ibm8", devices=8, workload="transpiled"))


if __name__ == "__main__":
    unittest.main()
