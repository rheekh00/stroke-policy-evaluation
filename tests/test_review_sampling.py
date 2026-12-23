"""Finite populations and invented ratings, independent of the clinical study."""

import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from fractions import Fraction
from io import StringIO

from cases.review_sampling import (
    EXAMPLE,
    Draw,
    Judgment,
    Stratum,
    count_reviews,
    draw_stratified,
    main,
    summarize,
)


class StandardizationChecks(unittest.TestCase):
    def test_fixed_example_and_inverse_inclusion_weights(self):
        a, b = EXAMPLE
        self.assertEqual(a.error_rate, Fraction(1, 10))
        self.assertEqual(b.error_rate, Fraction(2, 5))
        self.assertEqual(a.inclusion_probability, Fraction(1, 20))
        self.assertEqual(b.inclusion_probability, Fraction(2, 5))
        result = summarize(EXAMPLE)
        counts = result.eligible, result.reviewed, result.errors
        self.assertEqual(counts, (1000, 120, 36))
        self.assertEqual(result.sample_rate, Fraction(3, 10))
        self.assertEqual(result.standardized_rate, Fraction(4, 25))
        weighted_errors = sum(r.errors / r.inclusion_probability for r in EXAMPLE)
        self.assertEqual(result.standardized_rate, weighted_errors / result.eligible)

    def test_cli_distinguishes_sample_and_population(self):
        output = StringIO()
        with redirect_stdout(output):
            main()
        report = " ".join(output.getvalue().split())
        self.assertIn("Reviewed sample 30%", report)
        self.assertIn("Standardized to all decisions 16%", report)
        self.assertIn("Disagreements only Not estimable for all decisions", report)

    def test_proportional_allocation_and_census(self):
        for n in (1, 10):
            rows = (
                Stratum("Agreement", 40, 4 * n, n),
                Stratum("Disagreement", 10, n, n),
            )
            result = summarize(rows)
            self.assertEqual(result.sample_rate, result.standardized_rate)

    def test_unobserved_stratum_blocks_population_rate_only(self):
        a, b = (replace(row, reviewed=0, errors=0) for row in EXAMPLE)
        result = summarize((a, EXAMPLE[1]))
        self.assertIsNone(a.error_rate)
        self.assertEqual(result.sample_rate, Fraction(2, 5))
        self.assertIsNone(result.standardized_rate)
        self.assertIsNone(summarize((a, b)).sample_rate)

    def test_silent_stratum_loss_and_invalid_counts_are_rejected(self):
        for rows in ((), EXAMPLE[:1], (EXAMPLE[0], EXAMPLE[0])):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                summarize(rows)
        for counts in ((0, 0, 0), (2, 3, 0), (2, 1, 2), (2, 1, -1), (2, True, 0)):
            with self.subTest(counts=counts), self.assertRaises(ValueError):
                Stratum("Agreement", *counts)

    def test_exact_average_over_every_possible_sample(self):
        # Select one of three agreements and both disagreements. The full frame
        # has errors on a0, d0 and d1. No fitting or Monte Carlo is needed.
        results = []
        for key in ("a0", "a1", "a2"):
            draws = (
                Draw("Agreement", 3, (key,)),
                Draw("Disagreement", 2, ("d0", "d1")),
            )
            ratings = [
                Judgment("d1", True, False),
                Judgment(key, False, key == "a0"),
                Judgment("d0", False, True),
            ]
            results.append(summarize(count_reviews(draws, ratings)))
        self.assertEqual(sum(r.standardized_rate for r in results) / 3, Fraction(3, 5))
        self.assertEqual(sum(r.sample_rate for r in results) / 3, Fraction(7, 9))


class SamplingChecks(unittest.TestCase):
    frame = (("a", "Agreement"), ("b", "Agreement"), ("d", "Disagreement"))

    def setUp(self):
        self.allocation = {"Agreement": 1, "Disagreement": 1}

    def test_seeded_draw_is_order_independent_and_without_replacement(self):
        chosen = draw_stratified(self.frame, self.allocation, seed=4)
        other = draw_stratified(reversed(self.frame), self.allocation, seed=4)
        self.assertEqual(chosen, other)
        a, b = chosen
        self.assertEqual((a.eligible, len(a.keys)), (2, 1))
        self.assertIn(a.keys[0], ("a", "b"))
        self.assertEqual(b.keys, ("d",))

    def test_invalid_frame_or_allocation_fails(self):
        for frame, allocation in (
            (self.frame + (("a", "Disagreement"),), self.allocation),
            (self.frame[:2], self.allocation),
            (self.frame, {"Agreement": 1}),
            (self.frame, {"Agreement": 3, "Disagreement": 1}),
        ):
            with self.subTest(allocation=allocation), self.assertRaises(ValueError):
                draw_stratified(frame, allocation, seed=4)

    def test_missing_duplicate_extra_and_unresolved_reviews_fail(self):
        draws = draw_stratified(self.frame, self.allocation, seed=4)
        a = Judgment(draws[0].keys[0], True, True)
        b = Judgment("d", True, False)
        for ratings in (
            (a,),
            (a, b, b),
            (a, b, replace(b, key="outside")),
            (a, replace(b, reference_appropriate=None)),
        ):
            with self.subTest(ratings=ratings), self.assertRaises(ValueError):
                count_reviews(draws, ratings)
        with self.assertRaises(ValueError):
            count_reviews(draws + draws, [a, b])
