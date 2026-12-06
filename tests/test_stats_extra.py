"""Edge cases of the effect sizes."""
import math
import unittest

from khejri.stats import paired_effect


class TestPairedEffect(unittest.TestCase):
    def test_identical_methods_give_zero(self):
        self.assertEqual(paired_effect([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]), 0.0)

    def test_constant_difference_is_infinite_with_sign(self):
        self.assertEqual(paired_effect([2.0, 3.0], [1.0, 2.0]), math.inf)
        self.assertEqual(paired_effect([1.0, 2.0], [2.0, 3.0]), -math.inf)

    def test_ordinary_case(self):
        self.assertAlmostEqual(paired_effect([1.0, 2.0, 4.0], [0.0, 0.0, 0.0]), (7 / 3) / 1.5275252316519468)


class TestNoiseIsATie(unittest.TestCase):
    """Differences at floating-point noise level must not count as wins, change p-values or ranks."""

    def test_noise(self):
        from khejri.stats import compare, vargha_delaney, wilcoxon_exact
        a = [1.1, 1.2, 1.3, 1.25, 1.15]
        b = [x + 1e-16 * (-1) ** i for i, x in enumerate(a)]
        self.assertEqual(wilcoxon_exact(a, b), 1.0)
        self.assertEqual(vargha_delaney(a, b), 0.5)
        self.assertEqual(paired_effect(a, b), 0.0)
        r = compare(a, {"b": b})[0]
        self.assertEqual((r["wins"], r["ties"]), (0, 5))


if __name__ == "__main__":
    unittest.main()
