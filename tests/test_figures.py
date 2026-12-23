"""Verify the published forest plot and the separate synthetic illustration."""

import csv
import unittest
from pathlib import Path
from xml.etree import ElementTree

from plot import forest, review_plot

ROOT = Path(__file__).resolve().parents[1]
SVG = ROOT / "figures/reward.svg"


class FigureChecks(unittest.TestCase):
    def test_forest_plot_rebuilds_from_the_checked_in_table(self):
        self.assertEqual(forest(), SVG.read_text(encoding="utf-8"))

    def test_end_pairs_precede_the_separate_sensitivity_check(self):
        plot = ElementTree.parse(SVG)
        rows = plot.findall(".//{*}g[@data-end]")
        self.assertEqual(
            [(r.get("data-end"), r.get("data-terminal")) for r in rows],
            [
                ("None", "Standard"),
                ("None", "Residual"),
                ("Raw", "Standard"),
                ("Raw", "Residual"),
                ("Residual", "Residual"),
            ],
        )

    def test_labels_intervals_and_markers_match_the_csv(self):
        with (ROOT / "results/mlhc-table-6.csv").open(encoding="utf-8") as source:
            table = {(r["end"], r["terminal"]): r for r in csv.DictReader(source)}
        plot = ElementTree.parse(SVG)
        # Calibrate from the visible ticks independently of the plotting code.
        ticks = {t.text: float(t.get("x")) for t in plot.findall("./{*}g/{*}text")}
        scale = (ticks["+0.01"] - ticks["−0.01"]) / 0.02
        self.assertGreater(scale, 0)

        for group in plot.findall(".//{*}g[@data-end]"):
            end, terminal = group.get("data-end"), group.get("data-terminal")
            with self.subTest(end=end, terminal=terminal):
                row = table[end, terminal]
                gap, lo, hi = (
                    float(row[k]) for k in ("estimate", "ci_lower", "ci_upper")
                )
                labels = [t.text.replace("−", "-") for t in group.findall("{*}text")]
                self.assertEqual(
                    labels, [terminal, f"{gap:+.4f}", f"[{lo:+.4f}, {hi:+.4f}]"]
                )

                bar = group.find("{*}line")
                if terminal == "Standard":
                    marker = group.find("{*}circle")
                    self.assertEqual(marker.get("fill"), "white")
                    center = marker.get("cx")
                else:
                    marker = group.find("{*}path")
                    self.assertNotIn(marker.get("fill"), (None, "white", "none"))
                    # The diamond starts at its top vertex, directly above the estimate.
                    center = marker.get("d").split()[0].removeprefix("M")
                for x, value in (
                    (bar.get("x1"), lo),
                    (center, gap),
                    (bar.get("x2"), hi),
                ):
                    self.assertAlmostEqual(
                        float(x), ticks["0"] + scale * value, delta=0.01
                    )


class SamplingPlot(unittest.TestCase):
    def test_synthetic_panel_rebuilds_and_names_its_source(self):
        panel = (ROOT / "figures/review_sampling.svg").read_text(encoding="utf-8")
        self.assertEqual(review_plot(), panel)
        self.assertIn("Synthetic", ElementTree.fromstring(panel).find("{*}title").text)

    def test_bar_fractions_and_error_markers_match_the_two_denominators(self):
        root = ElementTree.fromstring(review_plot())
        ticks = {t.text: float(t.get("x")) for t in root.findall("./{*}g/{*}text")}
        scale = (ticks["40%"] - ticks["0%"]) / 0.4
        self.assertGreater(scale, 0)
        for label, counts, rate in (
            ("Reviewed", (40, 80), (4 + 32) / 120),
            ("Eligible", (800, 200), 0.8 * 4 / 40 + 0.2 * 32 / 80),
        ):
            with self.subTest(population=label):
                row = root.find(f".//{{*}}g[@data-population='{label}']")
                bars = [float(b.get("width")) for b in row.findall("{*}rect")]
                self.assertEqual(len(bars), 2)
                self.assertAlmostEqual(
                    bars[0] / sum(bars), counts[0] / sum(counts), places=4
                )
                x = float(row.find("{*}circle").get("cx"))
                self.assertAlmostEqual(x, ticks["0%"] + scale * rate)
                words = [t.text for t in row.findall("{*}text")]
                suffix = " (est.)" if label == "Eligible" else ""
                self.assertEqual(
                    words,
                    [
                        label,
                        f"n = {sum(counts):,}",
                        *map(str, counts),
                        f"{rate:.0%}{suffix}",
                    ],
                )
