"""Two synthetic checks for the weight and reward diagnostics in Table 2."""

from collections.abc import Iterable
from math import fsum, isfinite
from statistics import mean

from cases.rewards import terminal_reward


def effective_sample_size(weights: Iterable[float]) -> float:
    """Kish ESS of nonnegative trajectory weights, invariant to common scaling."""
    values = tuple(weights)
    if not values or not all(isfinite(w) and w >= 0 for w in values):
        raise ValueError("expected finite, nonnegative weights")
    largest = max(values)
    if largest == 0:
        raise ValueError("at least one trajectory must have positive weight")
    # Dividing first keeps both sums finite even for extreme likelihood ratios.
    scaled = [w / largest for w in values]
    return fsum(scaled) ** 2 / fsum(w * w for w in scaled)


def score_contrast(expected_mrs: float | None = None) -> float:
    """Compare two artificial pairs of outcomes at a common predicted grade.

    X has grades 3 and 4. Y has one favorable outcome and one death.
    Supplying a common prognosis cancels its additive term in the contrast.
    """

    def score(grades: tuple[int, int]) -> float:
        return mean(terminal_reward(g, expected_mrs=expected_mrs) for g in grades)

    return score((3, 4)) - score((0, 6))


if __name__ == "__main__":
    print("Synthetic examples")
    for weights in [(1, 1, 1, 1), (1, 1, 1, 9)]:
        size = effective_sample_size(weights)
        print(
            f"Weights {weights}    ESS {size:.2f} of {len(weights)} ({size / len(weights):.1%})"
        )
    print("Mean score difference, X = (3, 4) minus Y = (0, 6)")
    print(f"  Standard                        {score_contrast():+.4f}")
    print(f"  Residual, predicted mRS = 3     {score_contrast(3):+.4f}")
