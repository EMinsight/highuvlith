"""``highuvlith.viz.style`` carries the same two themes as ``docs/figures/tokens.py``,
and both series still pass the checks they were chosen by.

The first tests pin the eight light and eight dark series hexes and the chart chrome (surface,
inks, grid, axis, the page behind) of the two copies, so that a plot in a notebook and a figure
on the site look alike. viz has no grade colours.

The validation tests re-run the palette checks (the numbers are in ``docs/figures/README.md``,
"Dark theme"): every dark slot ≥ 4.5:1 on the dark figure surface and every light one ≥ 3:1 on
white; neighbouring slots, and any two of the first five, ≥ ΔE 8 (OKLab × 100) under normal
vision and simulated protanopia, deuteranopia and tritanopia (Machado et al. 2009, full
severity, linear sRGB). A future palette change that fails them must be re-validated, not
re-pinned. The explorers and the desktop app draw with the same sixteen colours.
"""

from __future__ import annotations

import math
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "docs" / "figures") not in sys.path:
    sys.path.insert(0, str(ROOT / "docs" / "figures"))

import tokens  # noqa: E402

MIN_LINE_CONTRAST = {"light": 3.0, "dark": 4.5}
MIN_DE = 8.0

#: Machado, Oliveira & Fernandes (2009), severity 1.0, applied to linear sRGB.
CVD = {
    "normal": None,
    "protanopia": ((0.152286, 1.052583, -0.204868), (0.114503, 0.786281, 0.099216), (-0.003882, -0.048116, 1.051998)),
    "deuteranopia": ((0.367322, 0.860646, -0.227968), (0.280085, 0.672501, 0.047413), (-0.011820, 0.042940, 0.968881)),
    "tritanopia": ((1.255528, -0.076749, -0.178779), (-0.078411, 0.930809, 0.147602), (0.004733, 0.691367, 0.303900)),
}


def _lin(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _oklab(hex_color: str, matrix) -> tuple[float, float, float]:
    r, g, b = (_lin(c) for c in tokens.hex_to_rgb(hex_color))
    if matrix is not None:
        r, g, b = (min(1.0, max(0.0, row[0] * r + row[1] * g + row[2] * b)) for row in matrix)
    l_ = (0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b) ** (1 / 3)
    m_ = (0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b) ** (1 / 3)
    s_ = (0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b) ** (1 / 3)
    return (0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_,
            1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_,
            0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_)


def _delta_e(a: str, b: str, matrix) -> float:
    return 100 * math.dist(_oklab(a, matrix), _oklab(b, matrix))


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_viz_categorical_equals_tokens_series(theme):
    viz_style = pytest.importorskip("highuvlith.viz.style")
    assert tuple(viz_style.THEMES[theme]["categorical"]) == tuple(tokens.SERIES[theme])


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_viz_chrome_equals_tokens_theme(theme):
    viz_style = pytest.importorskip("highuvlith.viz.style")
    ours, theirs = viz_style.THEMES[theme], tokens.THEMES[theme]
    pairs = {"surface": "surface", "ink_primary": "ink", "ink_secondary": "ink2", "ink_muted": "muted",
             "gridline": "grid", "baseline": "axis"}
    assert {k: ours[k] for k in pairs} == {k: theirs[v] for k, v in pairs.items()}
    assert ours["page"] == tokens.SITE["page"][theme == "dark"]
    assert ours["diverging_mid"] == tokens.DIVERGING[theme][1]


def test_series_have_eight_slots():
    assert len(tokens.SERIES["light"]) == len(tokens.SERIES["dark"]) == 8


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_series_read_as_lines_on_their_card(theme):
    ratios = [tokens.contrast_ratio(c, tokens.THEMES[theme]["surface"]) for c in tokens.SERIES[theme]]
    assert min(ratios) >= MIN_LINE_CONTRAST[theme], [round(r, 2) for r in ratios]


@pytest.mark.parametrize("vision", list(CVD))
@pytest.mark.parametrize("theme", ["light", "dark"])
def test_neighbours_and_the_first_five_slots_stay_apart(theme, vision):
    series = tokens.SERIES[theme]
    pairs = [(i, i + 1) for i in range(7)] + [(i, j) for i in range(5) for j in range(i + 1, 5)]
    gaps = {(i + 1, j + 1): _delta_e(series[i], series[j], CVD[vision]) for i, j in pairs}
    assert min(gaps.values()) >= MIN_DE, {k: round(g, 1) for k, g in gaps.items()}


def test_explorers_draw_with_the_same_colours():
    css = (ROOT / "docs" / "stylesheets" / "explore.css").read_text(encoding="utf-8")
    found = tuple(re.findall(r"--huv-series-\d: (#[0-9a-f]{6});", css))
    assert (found[:8], found[8:]) == (tokens.SERIES["light"], tokens.SERIES["dark"])
    kit = (ROOT / "docs" / "javascripts" / "playground.js").read_text(encoding="utf-8")
    for theme, series in tokens.SERIES.items():  # the kit's own copy, for a page without the stylesheet
        assert f"{theme}: [" + ", ".join(f'"{c}"' for c in series) + "]" in kit


def test_the_app_draws_with_the_same_colours():
    rust = (ROOT / "crates" / "highuvlith-gui" / "src" / "widgets.rs").read_text(encoding="utf-8")
    for theme, series in tokens.SERIES.items():
        slots = re.search(rf"const {theme.upper()}: \[u32; 8\] = \[(.*?)\];", rust, re.S).group(1)
        assert tuple(f"#{c}" for c in re.findall(r"0x([0-9a-f]{6})", slots)) == tuple(series)
        for grade in ("implemented", "simplified", "theoretical"):
            arm = rf"\(Badge::{grade.title()}, {str(theme == 'dark').lower()}\) => 0x([0-9a-f]{{6}})"
            assert f"#{re.search(arm, rust).group(1)}" == tokens.theme(theme)["grades"][grade]
