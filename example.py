"""Check a fitted policy value against its exact return in a two-state problem."""

import torch

from cases.model import DiscreteCQL, FittedQEvaluation, Transitions
from cases.protocol import DISCOUNT, N_ACTIONS


def transitions():
    # Each state has all six actions in the log. Every first action leads
    # to the same second state, where the episode ends.
    payoff = torch.tensor(
        [
            [0.12, -0.30, 0.45, -0.15, 0.05, 0.20],
            [0.30, 0.05, 0.10, 0.20, 0.65, -0.15],
        ]
    )
    states = torch.eye(2)
    end = torch.arange(2).repeat_interleave(N_ACTIONS).bool()
    successor = states[1].repeat(len(end), 1)
    successor[end] = torch.nan
    batch = Transitions(
        state=states.repeat_interleave(N_ACTIONS, dim=0),
        action=torch.arange(N_ACTIONS).repeat(2),
        reward=payoff.flatten(),
        next_state=successor,
        terminal=end,
    )
    return states, payoff, batch


def exact_return(payoff, first, last):
    """Both actions are selected by the policy. Neither is optimized here."""
    return (payoff[0, first] + DISCOUNT * payoff[1, last]).item()


def main():
    torch.manual_seed(29)
    states, payoff, batch = transitions()
    learner = DiscreteCQL(state_dim=2, alpha=4.0, sync_every=10, lr=0.002)
    for _ in range(100):
        learner.update(batch)
    policy = learner.freeze_policy()
    first, last = policy(states).tolist()
    exact = exact_return(payoff, first, last)

    evaluator = FittedQEvaluation(policy, sync_every=10, lr=0.002)
    print(f"Frozen actions {first} then {last}. Exact discounted return {exact:.6f}")
    print("FQE steps     estimate    absolute error")
    for steps in range(201):
        if steps in (0, 10, 50, 200):
            value = evaluator.policy_values(states[:1]).item()
            print(f"{steps:9}   {value:10.6f}    {abs(value - exact):.6f}")
        if steps < 200:
            evaluator.update(batch)


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
