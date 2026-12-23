"""Reward definitions and published interval checks."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from cases import rewards


class RewardChecks(unittest.TestCase):
    def test_negative_control(self):
        self.assertEqual(rewards.terminal_reward(4, expected_mrs=4), 0.0)
        self.assertEqual(rewards.end_increment(False), 0.0)
        self.assertAlmostEqual(rewards.end_increment(True, expected_risk=0.75), -0.05)

    def test_boundary_utilities_and_residual_replacement(self):
        self.assertAlmostEqual(rewards.terminal_reward(0), 0.1)
        self.assertAlmostEqual(rewards.terminal_reward(6), -1.3)
        self.assertAlmostEqual(rewards.terminal_reward(6, expected_mrs=3), -0.5)
        self.assertGreater(rewards.terminal_reward(2, expected_mrs=3), 0)

    def test_unknown_events_cannot_turn_into_negative_examples(self):
        with self.assertRaises(ValueError):
            rewards.end_increment(None)
        with self.assertRaises(ValueError):
            rewards.end_increment(True, expected_risk=1.1)
        with self.assertRaises(ValueError):
            rewards.terminal_reward(-1)

    def test_factorial_cells_do_not_include_the_fifth_specification(self):
        self.assertEqual(
            rewards.terminal_contrasts(), {"None": -0.0036, "Raw": -0.0166}
        )

    def test_infinite_bounds_cannot_pass_the_interval_check(self):
        original = rewards.SOURCE.read_text(encoding="utf-8")
        with TemporaryDirectory() as folder:
            path = Path(folder) / "bounds.csv"
            for old, new in [("0.0140", "inf"), ("0.0001", "-inf")]:
                with self.subTest(bound=new):
                    path.write_text(original.replace(old, new, 1), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "finite"):
                        rewards.read_estimates(path)

    def test_table_six_intervals(self):
        self.assertEqual(
            [r.includes_zero for r in rewards.RESULTS],
            [False, False, True, False, True],
        )
        for row in rewards.RESULTS:
            self.assertLess(row.lower, row.value)
            self.assertLess(row.value, row.upper)


if __name__ == "__main__":
    unittest.main()
