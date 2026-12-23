"""Invariance checks for the two worked examples."""

import unittest

from cases.diagnostics import effective_sample_size, score_contrast


class WeightConcentration(unittest.TestCase):
    def test_uniform_and_single_nonzero_weight(self):
        self.assertAlmostEqual(effective_sample_size([5] * 4), 4)
        self.assertAlmostEqual(effective_sample_size([0, 5, 0, 0]), 1)

    def test_relative_weights_determine_ess_even_at_extreme_scales(self):
        for scale in (1.0, 1e-250, 1e300):
            with self.subTest(scale=scale):
                ess = effective_sample_size(scale * w for w in (1, 1, 1, 9))
                self.assertAlmostEqual(ess, 12**2 / 84)

    def test_invalid_and_zero_mass_weights(self):
        for w in ([], [0, 0], [-1, 2], [1, float("nan")], [float("inf")]):
            with self.subTest(w=w), self.assertRaises(ValueError):
                effective_sample_size(w)


class RewardWeights(unittest.TestCase):
    def test_extra_terms_reverse_the_contrast_at_constant_prognosis(self):
        # Linear contrast = (3 - 3.5) / 6. Death and bonus add (0.3 - 0.1) / 2.
        self.assertAlmostEqual(score_contrast(), 1 / 60)
        for grade in (0, 2.5, 3, 6):
            with self.subTest(predicted=grade):
                self.assertAlmostEqual(score_contrast(grade), -1 / 12)
