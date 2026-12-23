"""Independent PyTorch reference for discrete CQL and fitted Q-evaluation.

Only the action count, discount and headline CQL weight follow the study.
The compact MLP, Double DQN backup and update schedule are implementation
choices for this example. See docs/method.md for the scope of the comparison.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from copy import deepcopy
from dataclasses import dataclass
from math import isfinite

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from cases.protocol import DISCOUNT, N_ACTIONS


@dataclass(frozen=True)
class Transitions:
    """Logged decisions with complete rewards and time-aware state vectors.

    Use one row per decision. A discharge row ends the episode. Its next state
    may be a placeholder because the target construction skips terminal rows.
    """

    state: Tensor  # [B, D] float32, including decision phase
    action: Tensor  # [B] int64, logged action in [0, 6)
    reward: Tensor  # [B] float32
    next_state: Tensor  # [B, D] float32
    terminal: Tensor  # [B] bool

    def __post_init__(self) -> None:
        if self.state.ndim != 2 or self.state.numel() == 0:
            raise ValueError("expected a nonempty state matrix")
        if self.next_state.shape != self.state.shape:
            raise ValueError("state and next_state must share shape [B, D]")
        if any(
            x.shape != (len(self.state),)
            for x in (self.action, self.reward, self.terminal)
        ):
            raise ValueError("action, reward and terminal must each have shape [B]")
        if any(
            x.device != self.state.device
            for x in (self.action, self.reward, self.next_state, self.terminal)
        ):
            raise ValueError("all tensors must be on the same device")
        if self.action.dtype != torch.long or self.terminal.dtype != torch.bool:
            raise TypeError("expected int64 actions and a boolean terminal mask")
        if any(
            x.dtype != torch.float32 for x in (self.state, self.next_state, self.reward)
        ):
            raise TypeError("states and rewards must be float32")
        if ((self.action < 0) | (self.action >= N_ACTIONS)).any():
            raise ValueError("out-of-range logged action")
        for x in (self.state, self.reward, self.next_state[~self.terminal]):
            if not torch.isfinite(x).all():
                raise ValueError("nonfinite reward or active state")


class ActionValueNetwork(nn.Module):
    """One unnormalized value for each of the six actions."""

    def __init__(self, state_dim: int) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.layers = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, N_ACTIONS),
        )

    def forward(self, state: Tensor) -> Tensor:
        return self.layers(state)


class FrozenPolicy(nn.Module):
    """Snapshot a greedy policy once, independent of future learner updates."""

    def __init__(self, network: ActionValueNetwork) -> None:
        super().__init__()
        self.network = deepcopy(network).requires_grad_(False).eval()

    @torch.no_grad()
    def forward(self, state: Tensor) -> Tensor:
        return self.network(state).argmax(dim=1)


def _select(q: Tensor, action: Tensor) -> Tensor:
    return q.gather(1, action[:, None]).squeeze(1)


class _QTrainer(ABC):
    """Shared optimizer mechanics. Each trainer owns its own pair of networks."""

    def __init__(
        self, state_dim: int, device: torch.device | str, lr: float, sync_every: int
    ) -> None:
        if type(sync_every) is not int or sync_every < 1:
            raise ValueError("sync_every must be a positive integer")
        self.online = ActionValueNetwork(state_dim).to(
            device=device, dtype=torch.float32
        )
        self.target = deepcopy(self.online).requires_grad_(False).eval()
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=lr)
        self.sync_every = sync_every
        self.updates = 0

    @abstractmethod
    def _next_action(self, state: Tensor) -> Tensor:
        """Select successor actions for the relevant Bellman operator."""

    @torch.no_grad()
    def targets(self, batch: Transitions) -> Tensor:
        y = batch.reward.clone()
        live = ~batch.terminal
        if live.any():
            # Avoid even evaluating placeholder terminal states (e.g. NaN padding).
            successor = batch.next_state[live]
            action = self._next_action(successor)
            y[live] += DISCOUNT * _select(self.target(successor), action)
        return y

    @abstractmethod
    def loss(self, batch: Transitions) -> Tensor:
        """Compute the objective for the online network only."""

    def update(self, batch: Transitions) -> float:
        """Take one minibatch step, then periodically refresh the target copy."""
        self.optimizer.zero_grad(set_to_none=True)
        objective = self.loss(batch)
        if not torch.isfinite(objective):
            raise FloatingPointError("nonfinite objective")
        objective.backward()
        self.optimizer.step()
        self.updates += 1
        if self.updates % self.sync_every == 0:
            self.target.load_state_dict(self.online.state_dict())
        return objective.detach().item()


class DiscreteCQL(_QTrainer):
    """Double DQN TD error plus the discrete conservative action gap."""

    def __init__(
        self,
        state_dim: int,
        *,
        alpha: float = 4.0,
        lr: float = 3e-4,
        sync_every: int = 100,
        device: torch.device | str = "cpu",
    ) -> None:
        if not isfinite(alpha) or alpha < 0:
            raise ValueError("alpha must be finite and nonnegative")
        super().__init__(state_dim, device, lr, sync_every)
        self.alpha = alpha

    def _next_action(self, state: Tensor) -> Tensor:
        return self.online(state).argmax(dim=1)

    def loss(self, batch: Transitions) -> Tensor:
        q = self.online(batch.state)
        logged = _select(q, batch.action)
        td_error = F.mse_loss(logged, self.targets(batch))
        gap = (q.logsumexp(dim=1) - logged).mean()
        return td_error + self.alpha * gap

    def freeze_policy(self) -> FrozenPolicy:
        return FrozenPolicy(self.online)


class FittedQEvaluation(_QTrainer):
    """Regress logged-action values toward returns under a fixed policy."""

    def __init__(
        self, policy: FrozenPolicy, *, lr: float = 3e-4, sync_every: int = 100
    ) -> None:
        device = next(policy.parameters()).device
        super().__init__(policy.network.state_dim, device, lr, sync_every)
        self.policy = policy

    def _next_action(self, state: Tensor) -> Tensor:
        return self.policy(state)

    def loss(self, batch: Transitions) -> Tensor:
        logged = _select(self.online(batch.state), batch.action)
        return F.mse_loss(logged, self.targets(batch))

    @torch.no_grad()
    def policy_values(self, initial_state: Tensor) -> Tensor:
        """Return one estimated value per supplied initial state."""
        return _select(self.online(initial_state), self.policy(initial_state))
