"""Stroke policy evaluation, reconstructed from Rhee (MLHC 2026) §2.4 and Table 6.

The score functions take out-of-fold predictions as inputs. They do not fit a
prognostic model. The table is a transcription, independent of those functions.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from math import isfinite
from pathlib import Path


@dataclass(frozen=True)
class Estimate:
    terminal: str
    end: str  # Additional early neurological deterioration penalty
    value: float
    lower: float
    upper: float

    @property
    def includes_zero(self) -> bool:
        return self.lower <= 0 <= self.upper


# Table 6, post-2018 rows only. https://proceedings.mlr.press/v340/rhee26a.html
SOURCE = Path(__file__).resolve().parents[1] / "results" / "mlhc-table-6.csv"


def read_estimates(path: Path = SOURCE) -> tuple[Estimate, ...]:
    """Load exactly the four factorial cells and the additional sensitivity check."""
    expected = [
        ("Standard", "None"),
        ("Standard", "Raw"),
        ("Residual", "None"),
        ("Residual", "Raw"),
        ("Residual", "Residual"),
    ]
    with path.open(encoding="utf-8", newline="") as handle:
        rows = tuple(
            Estimate(
                x["terminal"],
                x["end"],
                float(x["estimate"]),
                float(x["ci_lower"]),
                float(x["ci_upper"]),
            )
            for x in csv.DictReader(handle)
        )
    if [(r.terminal, r.end) for r in rows] != expected:
        raise ValueError("unexpected reward condition or order")
    if any(not all(map(isfinite, (r.lower, r.value, r.upper))) for r in rows):
        raise ValueError("expected finite estimates and confidence bounds")
    if any(not r.lower <= r.value <= r.upper for r in rows):
        raise ValueError("invalid confidence interval")
    return rows


RESULTS = read_estimates()


def terminal_reward(mrs: int, *, expected_mrs: float | None = None) -> float:
    """Score the three-month modified Rankin Scale, with or without prognosis.

    expected_mrs must come from a model fitted outside this subject's fold.
    The residual replaces the whole standard reward, including the death
    penalty and favorable-outcome bonus.
    """
    if type(mrs) is not int or not 0 <= mrs <= 6:
        raise ValueError("mRS must be an integer between 0 and 6")
    if expected_mrs is None:
        return -mrs / 6 - 0.3 * (mrs == 6) + 0.1 * (mrs <= 1)
    if not isfinite(expected_mrs):
        raise ValueError("expected mRS must be finite")
    return (expected_mrs - mrs) / 6


def end_increment(event: bool, *, expected_risk: float = 0.0) -> float:
    """Additional intermediate reward for END. Omit this term for no penalty.

    Zero risk recovers the raw penalty. For the residual penalty, supply the
    out-of-fold baseline probability of deterioration.
    """
    if type(event) is not bool or not 0 <= expected_risk <= 1:
        raise ValueError("a known event indicator and valid probability are required")
    return -0.2 * (int(event) - expected_risk)


def terminal_contrasts() -> dict[str, float]:
    """Change the terminal score while holding the END rule fixed.

    Use the four factorial cells. The final, doubly adjusted row is a separate
    check. Rounded table entries support descriptive contrasts only.
    """
    lookup = {(r.terminal, r.end): r.value for r in RESULTS}
    return {
        end: round(lookup["Residual", end] - lookup["Standard", end], 4)
        for end in ("None", "Raw")
    }


if __name__ == "__main__":
    for row in RESULTS:
        print(
            f"{row.terminal:10} {row.end:10} {row.value:+.4f}  "
            f"[{row.lower:+.4f}, {row.upper:+.4f}]"
        )
    for end, delta in terminal_contrasts().items():
        print(f"Terminal change with END = {end:4}  {delta:+.4f}")
