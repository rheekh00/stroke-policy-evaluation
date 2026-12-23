"""Two-step policy evaluation and a sensitivity analysis of the published estimates.

Rhee, MLHC 2026, §§2.2–2.6, Figure 2A and Table 6 (PDF pp. 5–10, 24).
https://proceedings.mlr.press/v340/rhee26a.html

The numerical routines accept supplied rewards and action values. The command
line uses only published aggregates. Neither path fits a policy or a critic.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from math import fsum, isclose, isfinite
from typing import NamedTuple

from cases.protocol import DISCOUNT, N_ACTIONS
from cases.rewards import RESULTS, terminal_contrasts


def fixed_policy_value(policy: Sequence[float], q: Sequence[float]) -> float:
    """Average evaluator Q-values over a fixed policy in the same action order."""
    if len(policy) != N_ACTIONS or len(q) != N_ACTIONS:
        raise ValueError("expected the six actions from §2.2")
    if any(not 0 <= p <= 1 for p in policy) or not isclose(
        fsum(policy), 1.0, rel_tol=0.0, abs_tol=1e-6
    ):
        raise ValueError("policy must represent a probability distribution")
    if not all(map(isfinite, q)):
        raise ValueError("action values must be finite")
    return fsum(p * value for p, value in zip(policy, q))


class Targets(NamedTuple):
    acute: float
    discharge: float


def bellman_targets(
    *,
    intermediate: float,
    terminal: float,
    discharge_policy: Sequence[float],
    discharge_q: Sequence[float],
) -> Targets:
    """Construct one pair of FQE regression targets for the logged actions.

    At discharge the episode ends. At the acute step the continuation value
    comes from the evaluator under the target policy, without maximizing Q.
    The caller supplies the complete intermediate reward, including any END term.
    """
    if not isfinite(intermediate) or not isfinite(terminal):
        raise ValueError("rewards must be finite")
    continuation = fixed_policy_value(discharge_policy, discharge_q)
    return Targets(intermediate + DISCOUNT * continuation, terminal)


@dataclass(frozen=True)
class Factorial:
    """Terminal residualization contrasts at the two levels of the END penalty."""

    no_end: float
    raw_end: float

    @property
    def interaction(self) -> float:
        """Difference in terminal contrasts, raw END minus no END."""
        return self.raw_end - self.no_end

    @property
    def terminal_main_effect(self) -> float:
        return (self.no_end + self.raw_end) / 2


def published_factorial() -> Factorial:
    """Use Figure 2A's four cells. Residual END is a separate sensitivity check."""
    contrasts = terminal_contrasts()
    return Factorial(no_end=contrasts["None"], raw_end=contrasts["Raw"])


def report() -> str:
    """Describe point contrasts without inferring paired uncertainty from marginal CIs."""
    effects = published_factorial()
    adjusted = next(r for r in RESULTS if r.terminal == r.end == "Residual")
    return "\n".join(
        (
            "MLHC 2026  |  Table 6  |  Three-month outcomes  |  CQL alpha = 4",
            "Change in estimated policy advantage after terminal residualization",
            f"  No END penalty                  {effects.no_end:+.4f}",
            f"  Raw END penalty                 {effects.raw_end:+.4f}",
            f"  Terminal main effect            {effects.terminal_main_effect:+.4f}",
            f"  Interaction                     {effects.interaction:+.4f}",
            "Contrasts use rounded estimates in reward units.",
            "",
            "Separate check with both reward components residualized",
            (
                f"  Policy advantage                {adjusted.value:+.4f}"
                f"  (reported 95% CI [{adjusted.lower:+.4f}, {adjusted.upper:+.4f}])"
            ),
        )
    )


if __name__ == "__main__":
    print(report())
