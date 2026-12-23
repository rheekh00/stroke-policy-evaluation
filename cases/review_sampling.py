"""Synthetic expert-review sampling for a fixed population of decisions.

The two strata describe policy agreement with the logged action. An error
means a separate binary classifier disagrees with an adjudicated judgment.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from fractions import Fraction
from random import Random

STRATA = ("Agreement", "Disagreement")


def _check_counts(eligible: int, reviewed: int, errors: int = 0) -> None:
    if any(type(x) is not int for x in (eligible, reviewed, errors)):
        raise ValueError("counts must be integers")
    if eligible < 1 or not 0 <= errors <= reviewed <= eligible:
        raise ValueError("need eligible > 0 and 0 <= errors <= reviewed <= eligible")


@dataclass(frozen=True)
class Stratum:
    name: str
    eligible: int
    reviewed: int
    errors: int

    def __post_init__(self) -> None:
        _check_counts(self.eligible, self.reviewed, self.errors)

    @property
    def inclusion_probability(self) -> Fraction:
        """For fixed-size random sampling without replacement and complete review."""
        return Fraction(self.reviewed, self.eligible)

    @property
    def error_rate(self) -> Fraction | None:
        return Fraction(self.errors, self.reviewed) if self.reviewed else None


# Fixed arithmetic example. A fresh sample need not have these error counts.
EXAMPLE = (Stratum("Agreement", 800, 40, 4), Stratum("Disagreement", 200, 80, 32))


@dataclass(frozen=True)
class Summary:
    eligible: int
    reviewed: int
    errors: int
    sample_rate: Fraction | None
    standardized_rate: Fraction | None


def summarize(strata: Iterable[Stratum]) -> Summary:
    """Standardize to the eligible population only when both strata are observed."""
    rows = tuple(strata)
    if len(rows) != len(STRATA) or {row.name for row in rows} != set(STRATA):
        raise ValueError("include each stratum once, even if its review count is zero")
    eligible = sum(row.eligible for row in rows)
    reviewed = sum(row.reviewed for row in rows)
    errors = sum(row.errors for row in rows)
    sample = Fraction(errors, reviewed) if reviewed else None
    standardized = Fraction(0)
    for row in rows:
        rate = row.error_rate
        if rate is None:
            return Summary(eligible, reviewed, errors, sample, None)
        standardized += Fraction(row.eligible, eligible) * rate
    return Summary(eligible, reviewed, errors, sample, standardized)


@dataclass(frozen=True)
class Draw:
    """A stratum's frame size and the selected decision keys, before review."""

    name: str
    eligible: int
    keys: tuple[str, ...]


def draw_stratified(
    frame: Iterable[tuple[str, str]], allocation: Mapping[str, int], *, seed: int
) -> tuple[Draw, ...]:
    """Sample distinct (decision key, stratum) entries without seeing any ratings."""
    if set(allocation) != set(STRATA):
        raise ValueError("declare a sample size for each stratum")
    groups: dict[str, list[str]] = {name: [] for name in STRATA}
    seen = set()
    for key, name in frame:
        if not isinstance(key, str) or not key or key in seen or name not in groups:
            raise ValueError("expected unique decision keys and known strata")
        seen.add(key)
        groups[name].append(key)

    rng = Random(seed)
    draws = []
    for name, keys in groups.items():
        n = allocation[name]
        _check_counts(len(keys), n)
        chosen = rng.sample(sorted(keys), n)
        draws.append(Draw(name, len(keys), tuple(chosen)))
    return tuple(draws)


@dataclass(frozen=True)
class Judgment:
    key: str
    predicted_appropriate: bool
    reference_appropriate: bool | None


def count_reviews(
    draws: Iterable[Draw], judgments: Iterable[Judgment]
) -> tuple[Stratum, ...]:
    """Require one adjudicated binary rating per selected decision before counting."""
    draws = tuple(draws)
    selected = [key for draw in draws for key in draw.keys]
    if len(selected) != len(set(selected)):
        raise ValueError("duplicate selection")
    errors = {}
    for rating in judgments:
        if rating.key in errors:
            raise ValueError("duplicate judgment")
        prediction = rating.predicted_appropriate
        reference = rating.reference_appropriate
        if type(prediction) is not bool or type(reference) is not bool:
            raise ValueError("both classifier and reference judgments must be binary")
        errors[rating.key] = prediction != reference
    if set(selected) != errors.keys():
        raise ValueError("judgments must match the selected decisions exactly")
    return tuple(
        Stratum(
            draw.name, draw.eligible, len(draw.keys), sum(errors[k] for k in draw.keys)
        )
        for draw in draws
    )


def _percent(rate: Fraction | None) -> str:
    return "Not estimable" if rate is None else f"{float(rate):.0%}"


def main() -> None:
    print("Synthetic review of decision appropriateness")
    for row in EXAMPLE:
        print(
            f"{row.name:<14}  {row.reviewed}/{row.eligible} selected  "
            f"{row.errors}/{row.reviewed} errors ({_percent(row.error_rate)})"
        )
    result = summarize(EXAMPLE)
    print(f"Reviewed sample                 {_percent(result.sample_rate)}")
    print(f"Standardized to all decisions   {_percent(result.standardized_rate)}")

    only_disagreements = (replace(EXAMPLE[0], reviewed=0, errors=0), EXAMPLE[1])
    estimate = summarize(only_disagreements).standardized_rate
    print(f"Disagreements only              {_percent(estimate)} for all decisions")
    print("No decisions in the agreement stratum were reviewed.")


if __name__ == "__main__":
    main()
