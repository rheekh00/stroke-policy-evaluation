"""CPU checks of Bellman targets, optimizer updates and gradient isolation."""

import math
import unittest
from dataclasses import replace
from unittest.mock import patch

import torch

from cases.evaluation import bellman_targets
from cases.model import ActionValueNetwork, DiscreteCQL, FittedQEvaluation, Transitions
from example import exact_return, transitions


def fixed_outputs(network: ActionValueNetwork, values: torch.Tensor):
    """Substitute hand-checkable logits for one network without changing weights."""
    return patch.object(
        network, "forward", side_effect=lambda state: values.expand(len(state), -1)
    )


def two_steps() -> Transitions:
    return Transitions(
        state=torch.tensor([[0.0, 0.25], [1.0, 0.50]]),
        action=torch.tensor([1, 2]),
        reward=torch.tensor([0.5, -1.0]),
        next_state=torch.tensor([[1.0, 0.50], [math.nan, math.nan]]),
        terminal=torch.tensor([False, True]),
    )


class LearningChecks(unittest.TestCase):
    def test_cql_selects_online_action_and_evaluates_target_network(self):
        learner = DiscreteCQL(2)
        online = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        target = torch.tensor([8.0, 0.0, 0.0, 0.0, 0.0, -2.0])
        with (
            fixed_outputs(learner.online, online),
            fixed_outputs(learner.target, target),
        ):
            targets = learner.targets(two_steps())
        torch.testing.assert_close(targets, torch.tensor([0.5 - 0.99 * 2, -1.0]))
        self.assertFalse(targets.requires_grad)

    def test_cql_gap_and_gradients_favor_logged_actions(self):
        learner = DiscreteCQL(2)
        scores = torch.zeros(6, requires_grad=True)
        batch = replace(
            two_steps(), terminal=torch.ones(2, dtype=torch.bool), reward=torch.zeros(2)
        )
        with fixed_outputs(learner.online, scores):
            loss = learner.loss(batch)
        self.assertAlmostEqual(loss.item(), 4 * math.log(6), places=5)
        loss.backward()
        self.assertLess(scores.grad[1].item(), 0)
        self.assertLess(scores.grad[2].item(), 0)
        self.assertGreater(scores.grad[0].item(), 0)

    def test_cql_network_has_six_outputs_and_a_detached_target(self):
        learner = DiscreteCQL(2)
        batch = two_steps()
        self.assertEqual(learner.online(batch.state).shape, (2, 6))
        self.assertFalse(learner.targets(batch).requires_grad)
        learner.loss(batch).backward()
        for online, target in zip(
            learner.online.parameters(), learner.target.parameters()
        ):
            torch.testing.assert_close(online, target)
            self.assertNotEqual(online.data_ptr(), target.data_ptr())
            self.assertTrue(torch.isfinite(online.grad).all())
            self.assertFalse(target.requires_grad)
            self.assertIsNone(target.grad)


class EvaluationChecks(unittest.TestCase):
    def test_fqe_uses_policy_action_even_if_evaluator_prefers_another(self):
        evaluator = FittedQEvaluation(DiscreteCQL(2).freeze_policy())
        q = (9.0, 0.0, 0.0, -2.0, 0.0, 0.0)
        expected = bellman_targets(
            intermediate=0.5,
            terminal=-1.0,
            discharge_policy=(0, 0, 0, 1, 0, 0),
            discharge_q=q,
        )
        batch = two_steps()
        policy_q = torch.tensor([0.0, 0.0, 0.0, 1.0, 0.0, 0.0])
        online_q = torch.tensor([10.0, 1.0, 2.0, -3.0, 0.0, 0.0])
        with (
            fixed_outputs(evaluator.policy.network, policy_q),
            fixed_outputs(evaluator.target, torch.tensor(q)),
            fixed_outputs(evaluator.online, online_q),
        ):
            torch.testing.assert_close(evaluator.targets(batch), torch.tensor(expected))
            # Logged actions 1 and 2 enter the MSE. No CQL penalty belongs in FQE.
            mse = ((1 - expected.acute) ** 2 + (2 - expected.discharge) ** 2) / 2
            self.assertAlmostEqual(evaluator.loss(batch).item(), mse, places=5)
            values = evaluator.policy_values(batch.state[:1])
            torch.testing.assert_close(values, torch.tensor([-3.0]))

    def test_fqe_gradients_stay_in_the_evaluator(self):
        learner = DiscreteCQL(2)
        evaluator = FittedQEvaluation(learner.freeze_policy())
        networks = (
            learner.online,
            evaluator.policy,
            evaluator.online,
            evaluator.target,
        )
        addresses = [p.data_ptr() for net in networks for p in net.parameters()]
        self.assertEqual(len(addresses), len(set(addresses)))
        evaluator.loss(two_steps()).backward()
        for learned, frozen in zip(
            learner.online.parameters(), evaluator.policy.parameters()
        ):
            torch.testing.assert_close(learned, frozen)
            self.assertFalse(frozen.requires_grad)
        for net in (learner.online, evaluator.policy, evaluator.target):
            self.assertTrue(all(p.grad is None for p in net.parameters()))
        self.assertTrue(
            all(torch.isfinite(p.grad).all() for p in evaluator.online.parameters())
        )

    def test_exact_return_follows_the_given_actions_even_if_suboptimal(self):
        states, payoff, batch = transitions()
        self.assertTrue(
            torch.equal(batch.next_state[~batch.terminal], states[1].expand(6, -1))
        )
        self.assertAlmostEqual(
            exact_return(payoff, 1, 5), -0.30 + 0.99 * -0.15, places=6
        )
        self.assertAlmostEqual(exact_return(payoff, 2, 4), 0.45 + 0.99 * 0.65, places=6)

    def test_snapshot_survives_learner_and_evaluator_updates(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(19)
            learner = DiscreteCQL(2, sync_every=2)
            policy = learner.freeze_policy()
            evaluator = FittedQEvaluation(policy, sync_every=2)
        fixed = [p.clone() for p in policy.parameters()]
        batch = two_steps()
        for trainer in (learner, evaluator):
            before = [p.clone() for p in trainer.target.parameters()]
            trainer.update(batch)
            self.assertTrue(
                any(
                    not torch.equal(p, q)
                    for p, q in zip(before, trainer.online.parameters())
                )
            )
            for p, q in zip(before, trainer.target.parameters()):
                self.assertTrue(torch.equal(p, q))
            trainer.update(batch)
            for p, q in zip(trainer.online.parameters(), trainer.target.parameters()):
                self.assertTrue(torch.equal(p, q))
        for p, q in zip(fixed, policy.parameters()):
            self.assertTrue(torch.equal(p, q))
            self.assertIsNone(q.grad)

    def test_inactive_padding_allowed_but_invalid_observations_rejected(self):
        batch = two_steps()
        for changes in (
            {"action": torch.tensor([0, 6])},
            {"reward": torch.tensor([0.0, math.nan])},
            {"reward": batch.reward[:, None]},
            {"terminal": torch.tensor([False, False])},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                replace(batch, **changes)


if __name__ == "__main__":
    unittest.main()
