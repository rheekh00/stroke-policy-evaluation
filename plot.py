"""Draw the published forest plot and a separate synthetic sampling diagram."""

from html import escape
from pathlib import Path

from cases.review_sampling import EXAMPLE, summarize
from cases.rewards import RESULTS, Estimate

ROOT = Path(__file__).resolve().parent
INK, BLUE = "#202326", "#185873"
LEFT, RIGHT = 18, 1182
PLOT_LEFT, PLOT_RIGHT = 310, 784
LIMIT = 0.015


def axis(value: float) -> float:
    """Map reward units onto one symmetric scale shared by all five rows."""
    if not -LIMIT <= value <= LIMIT:
        raise ValueError("estimate or confidence limit outside the plotting range")
    fraction = (value + LIMIT) / (2 * LIMIT)
    return round(PLOT_LEFT + fraction * (PLOT_RIGHT - PLOT_LEFT), 2)


def signed(value: float) -> str:
    return f"{value:+.4f}".replace("-", "−")


def interval(row: Estimate) -> str:
    return f"[{signed(row.lower)}, {signed(row.upper)}]"


def _plate(height: int, title: str, desc: str):
    parts = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="{height}" '
            f'viewBox="0 0 1200 {height}" role="img" aria-labelledby="title" aria-describedby="desc">'
        ),
        f'<title id="title">{escape(title)}</title>',
        f'<desc id="desc">{escape(desc)}</desc>',
        f'<rect width="1200" height="{height}" fill="white"/>',
        (
            f'<g fill="{INK}" font-family="Helvetica, Arial, DejaVu Sans, sans-serif" '
            'font-size="24" style="font-variant-numeric:tabular-nums lining-nums">'
        ),
    ]

    def text(x, y, label, anchor="start", weight=400, size=24, white=False):
        fill = ' fill="white"' if white else ""
        parts.append(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
            f'font-weight="{weight}"{fill}>{escape(label)}</text>'
        )

    def line(x1, y1, x2, y2, width=1.5, color=INK, opacity=1):
        parts.append(
            f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" '
            f'stroke="{color}" stroke-width="{width}" stroke-opacity="{opacity}"/>'
        )

    return parts, text, line


def forest() -> str:
    """Pair terminal scores within each END rule and separate the fifth check."""
    lookup = {(row.end, row.terminal): row for row in RESULTS}
    rows = [
        lookup["None", "Standard"],
        lookup["None", "Residual"],
        lookup["Raw", "Standard"],
        lookup["Raw", "Residual"],
        lookup["Residual", "Residual"],
    ]
    desc = (
        "Three-month, post-2018 estimates from Table 6, MLHC 2026. "
        "Fitted Q-evaluation compares the learned policy with physician care "
        "in reward units. Positive values favor the learned policy. "
        "Open circles indicate standard terminal rewards and filled diamonds "
        "indicate residual terminal rewards. The first two pairs differ in the "
        "early neurological deterioration (END) penalty. The last row is a "
        "separate sensitivity analysis. Each estimate has a reported 95% confidence interval. "
        + " ".join(
            f"END penalty {r.end.lower()}, {r.terminal.lower()} terminal score, "
            f"{signed(r.value)} {interval(r)}."
            for r in rows
        )
    )
    parts, text, line = _plate(
        476, "Policy value differences by reward definition", desc
    )
    line(LEFT, 10, RIGHT, 10, 2)
    text(LEFT, 47, "END term", weight=600)
    text(176, 47, "Terminal", weight=600)
    text(axis(0), 47, "Learned policy − physician care", "middle", 600, 23)
    text(865, 47, "Gap", "middle", 600)
    text(1059, 47, "95% CI", "middle", 600)
    line(LEFT, 65, RIGHT, 65)

    text(LEFT, 133, "None")
    text(LEFT, 249, "Raw")
    text(LEFT, 349, "Residual")
    line(LEFT, 182, 286, 182, 1, opacity=0.5)
    line(LEFT, 300, RIGHT, 300, 1.3)
    line(axis(0), 65, axis(0), 383, 1.2, opacity=0.65)

    for row, y in zip(rows, (99, 150, 215, 266, 341)):
        parts.append(f'<g data-end="{row.end}" data-terminal="{row.terminal}">')
        text(176, y + 8, row.terminal)
        x, lo, hi = map(axis, (row.value, row.lower, row.upper))
        standard = row.terminal == "Standard"
        color = INK if standard else BLUE
        line(lo, y, hi, y, 2.6, color)
        for end in (lo, hi):
            line(end, y - 7, end, y + 7, 1.6, color)
        if standard:
            parts.append(
                f'<circle cx="{x}" cy="{y}" r="8" fill="white" '
                f'stroke="{color}" stroke-width="2.8"/>'
            )
        else:
            parts.append(
                f'<path d="M{x} {y - 11}l11 11 -11 11 -11 -11Z" fill="{color}"/>'
            )
        text(865, y + 8, signed(row.value), "middle")
        text(1059, y + 8, interval(row), "middle")
        parts.append("</g>")

    line(PLOT_LEFT, 383, PLOT_RIGHT, 383)
    for tick in (-15, -10, -5, 0, 5, 10, 15):
        x = axis(tick / 1000)
        major = tick % 10 == 0
        line(x, 383, x, 394 if major else 389)
        if major:
            label = f"{tick / 1000:+.2f}".replace("-", "−") if tick else "0"
            text(x, 422, label, "middle", size=23)
    text(axis(0), 461, "Value difference (reward units)", "middle")
    return "\n".join([*parts, "</g>", "</svg>", ""])


def review_plot() -> str:
    """Use area for the sample mix and a distinct axis for classifier errors."""
    summary = summarize(EXAMPLE)
    rows = (
        ("Reviewed", summary.reviewed, EXAMPLE[0].reviewed, summary.sample_rate),
        ("Eligible", summary.eligible, EXAMPLE[0].eligible, summary.standardized_rate),
    )
    title = "Synthetic sampling example"
    description = (
        "Action agreement determines sampling. Error is disagreement between a "
        "separate classifier and a simulated reference judgment. "
        + " ".join(
            f"{row.name} stratum, {row.reviewed} of {row.eligible} decisions "
            f"reviewed with {row.errors} errors."
            for row in EXAMPLE
        )
        + " The bottom row standardizes the observed error rates to all eligible decisions."
    )
    parts, text, line = _plate(326, title, description)
    light = "#DCE5E8"
    bar_start, bar_width = 205, 473
    origin, end = 790, 1150
    line(LEFT, 10, RIGHT, 10, 2)
    text(LEFT, 49, title, weight=600)
    text(LEFT, 103, "Decisions", weight=600)
    for x, color, label in [
        (bar_start, light, "Actions agree"),
        (421, BLUE, "Actions differ"),
    ]:
        parts.append(f'<rect x="{x}" y="83" width="23" height="23" fill="{color}"/>')
        text(x + 34, 103, label)
    text(origin, 103, "Classifier error rate", weight=600)
    line(LEFT, 123, RIGHT, 123)
    line(731, 75, 731, 310, 1, opacity=0.4)
    for tick in range(0, 41, 10):
        x = origin + (end - origin) * tick / 40
        line(x, 124, x, 277, 1.3, opacity=0.4 if tick == 0 else 0.15)
        text(x, 310, f"{tick}%", "middle", size=22)
    for (label, total, agree, rate), y in zip(rows, (164, 239)):
        if rate is None or rate > 0.4:
            raise ValueError(
                "the example needs two estimable rates within the displayed axis"
            )
        parts.append(f'<g data-population="{label}">')
        text(LEFT, y - 2, label, weight=600)
        text(LEFT, y + 24, f"n = {total:,}", size=21)
        boundary = bar_start + bar_width * agree / total
        for left, right, count, fill in [
            (bar_start, boundary, agree, light),
            (boundary, bar_start + bar_width, total - agree, BLUE),
        ]:
            parts.append(
                f'<rect x="{left:.2f}" y="{y - 24}" width="{right - left:.2f}" '
                f'height="48" fill="{fill}"/>'
            )
            text(
                (left + right) / 2, y + 8, str(count), "middle", 600, white=fill == BLUE
            )

        # Each mark uses the same axis irrespective of the row denominator.
        point = origin + (end - origin) * float(rate) / 0.4
        line(origin, y, point, y, 2.6)
        estimate = label == "Eligible"
        fill = "white" if estimate else INK
        parts.append(
            f'<circle cx="{point}" cy="{y}" r="8" fill="{fill}" '
            f'stroke="{INK}" stroke-width="2.5"/>'
        )
        suffix = " (est.)" if estimate else ""
        text(point + 18, y + 8, f"{float(rate):.0%}{suffix}", weight=600)
        parts.append("</g>")
    return "\n".join([*parts, "</g>", "</svg>", ""])


if __name__ == "__main__":
    output = ROOT / "figures"
    output.mkdir(exist_ok=True)
    (output / "reward.svg").write_text(forest(), encoding="utf-8")
    (output / "review_sampling.svg").write_text(review_plot(), encoding="utf-8")
