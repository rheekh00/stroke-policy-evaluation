"""Arithmetic checks using invented inputs and the published aggregate table."""

import unittest

from cases.evaluation import (
    bellman_targets,
    fixed_policy_value,
    published_factorial,
    report,
)
from cases.rewards import end_increment, terminal_reward


class EvaluationChecks(unittest.TestCase):
    def test_policy_expectation_does_not_select_the_highest_q(self):
        policy = (0.25, 0.75, 0, 0, 0, 0)
        q = (0.4, -0.4, 0.9, 0, 0, 0)
        self.assertAlmostEqual(fixed_policy_value(policy, q), -0.2)

    def test_terminal_observation_never_bootstraps(self):
        targets = bellman_targets(
            intermediate=end_increment(True, expected_risk=0.25),
            terminal=terminal_reward(4, expected_mrs=1),
            discharge_policy=(0, 0, 0, 1, 0, 0),
            discharge_q=(0.1, 0, 0, -0.2, 0, 0),
        )
        self.assertAlmostEqual(targets.acute, -0.15 - 0.99 * 0.2)
        self.assertAlmostEqual(targets.discharge, -0.5)

    def test_reject_invalid_distributions_even_when_the_sum_is_one(self):
        for policy in [(1,), (0,) * 6, (1.2, -0.2, 0, 0, 0, 0), (float("nan"),) * 6]:
            with self.subTest(policy=policy), self.assertRaises(ValueError):
                fixed_policy_value(policy, [0] * 6)

    def test_rounding_of_float32_probabilities(self):
        uniform = [0.1666666716337204] * 6
        self.assertAlmostEqual(fixed_policy_value(uniform, [1] * 6), 1.0)
        with self.assertRaises(ValueError):
            fixed_policy_value([0.166665] * 6, [1] * 6)

    def test_no_silent_truncation_or_missing_values(self):
        policy = (1, 0, 0, 0, 0, 0)
        for q in [(1, 2), (1, 0, 0, 0, 0, float("nan"))]:
            with self.subTest(q=q), self.assertRaises(ValueError):
                fixed_policy_value(policy, q)
        with self.assertRaises(ValueError):
            bellman_targets(
                intermediate=0,
                terminal=float("nan"),
                discharge_policy=policy,
                discharge_q=[0] * 6,
            )


class PublishedContrasts(unittest.TestCase):
    def test_difference_in_differences_uses_only_the_four_factorial_cells(self):
        effects = published_factorial()
        self.assertAlmostEqual(effects.no_end, 0.0033 - 0.0069)
        self.assertAlmostEqual(effects.raw_end, -0.0065 - 0.0101)
        self.assertAlmostEqual(effects.interaction, -0.0130)
        self.assertAlmostEqual(effects.terminal_main_effect, -0.0101)

    def test_the_fifth_row_reports_a_value_not_a_paired_contrast(self):
        self.assertIn("+0.0025  (reported 95% CI [-0.0024, +0.0075])", report())


if __name__ == "__main__":
    unittest.main()
