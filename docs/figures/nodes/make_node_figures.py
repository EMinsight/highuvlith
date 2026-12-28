#!/usr/bin/env python3
"""Data charts for the "Process Nodes" site section (standard library only).

Writes light and dark SVG variants into ``docs/assets/images/nodes/`` and registers each as an
:class:`registry.AssetSpec`, so ``check_figures.py --check`` verifies files, embeds and captions. Everything is drawn
with :mod:`plate` and :mod:`svgkit`, so the files are the same bytes on every platform.

* ``pitch-scaling``   -- contacted gate pitch (CPP) and minimum metal pitch (MMP) of leading-edge logic against the year
  of volume production, with the node *name* for comparison and the "≈ ×8" gap between the name and the pitch. Ranges
  span the values reported for different companies/sources (see ``PITCH_DATA``). Its phone twin is taller than wide.
* ``k1-vs-pitch``     -- k1 = (pitch/2)·NA/λ needed to print a line/space pitch in ONE exposure on ArF immersion
  (NA 1.35), EUV (NA 0.33) and High-NA EUV (NA 0.55); below the k1 = 0.25 floor multipatterning is unavoidable.
* ``photons-vs-dose`` -- incident photons on a (20 nm)² area against dose at 193 nm and 13.5 nm, and the resulting
  3σ Poisson dose noise.
* ``irds-roadmap``    -- IRDS More Moore gate and metal pitch targets, 2022 edition against 2024 edition.
* ``node-ladder``     -- twenty years of nodes on one ruler: transistor pictograms, the tightest metal pitch per
  generation, the node names and the tools of the critical layers, 2003-2033; ``node-ladder-<era>`` repeats it with
  one chapter's years picked out.
* ``k1-heatmap``      -- the k1 each tool would need, node by node, as a matrix with a hard break at 0.25 (hatched:
  impossible in one exposure); IRDS rows marked as projections.

Every number is either arithmetic from physical constants (CODATA: h, c, e) or a value from a public source cited next
to it.

    python docs/figures/nodes/make_node_figures.py            # everything
    python docs/figures/nodes/make_node_figures.py ladder     # names containing "ladder"
    python docs/figures/nodes/make_node_figures.py --check    # heat-map cells == litho-math table
"""

from __future__ import annotations

import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import plate as P  # noqa: E402
import registry  # noqa: E402
import svgkit as K  # noqa: E402
import tokens  # noqa: E402

OUT = registry.IMAGES / "nodes"
GENERATOR = "docs/figures/nodes/make_node_figures.py"
UV, EUV = "brand:violet600", "brand:cyan700"  #: 193 nm and 13.5 nm light, wherever a line or a band stands for a tool
PHONE_W = 432  #: a chart's phone twin, shown about 336 px wide: the type sizes of :mod:`plate` are 12 to 14 px there

# --- physical constants (CODATA 2018 exact / recommended values) -----------
HC_EV_NM = 1239.84193  # h·c in eV·nm
E_CHARGE = 1.602176634e-19  # J per eV


def photons_per_nm2_per_mj_cm2(wavelength_nm: float) -> float:
    """Photons per nm² carried by a dose of 1 mJ/cm² (= 10 J/m² = 1e-17 J/nm²)."""
    e_photon_j = HC_EV_NM / wavelength_nm * E_CHARGE
    return 1e-17 / e_photon_j


# --- exposure tools (ASML product pages, retrieved 2026-09-30) -------------
# https://www.asml.com/en/products/duv-lithography-systems/twinscan-nxt2000i
#   "1.35 NA 193 nm catadioptric projection lens ... production resolutions
#    down to 40 nm (C-quad) and 38 nm (dipole)"
# https://www.asml.com/en/products/euv-lithography-systems/twinscan-nxe3400c
#   13.5 nm, 0.33 NA, resolution 13 nm; throughput >= 170 wph at 20 mJ/cm²,
#   >= 135 wph at 30 mJ/cm²
# https://www.asml.com/en/products/euv-lithography-systems/twinscan-nxe-3800e
#   >= 220 wph at 30 mJ/cm²
# https://www.asml.com/en/products/euv-lithography-systems/twinscan-exe-5000
#   13.5 nm, 0.55 NA, resolution 8 nm; >= 110 wph at 50 mJ/cm²
TOOLS = [
    # label, wavelength nm, NA, vendor half-pitch resolution spec (nm), product family of the spec
    ("ArF immersion, NA 1.35", 193.0, 1.35, 38.0, "NXT:2000i"),
    ("EUV, NA 0.33", 13.5, 0.33, 13.0, "NXE:3400C"),
    ("High-NA EUV, NA 0.55", 13.5, 0.55, 8.0, "EXE:5000"),
]

# --- leading-edge pitch history ---------------------------------------------
# One row per generation: (label, representative year of volume production,
# CPP min, CPP max, MMP min, MMP max, status). None = no value we could verify.
# Ranges span the companies listed; values are rounded reported numbers, not
# measurements of ours. status: "hvm" (volume production) or "roadmap" (IRDS).
# Sources (retrieved 2026-09-30; "reported" = secondary source or teardown):
#   Intel 65 nm gate pitch 220: Bai et al., IEDM 2004, doi:10.1109/IEDM.2004.1419253.
#   Intel 45 nm gate and M1 pitch 160: Mistry et al., IEDM 2007,
#     doi:10.1109/IEDM.2007.4418914.
#   Intel 32 nm 112.5/112.5: Packan et al., IEDM 2009, doi:10.1109/IEDM.2009.5424253.
#   Intel 22 nm 90/80 (80 nm metal single-patterned): Auth et al., VLSI 2012,
#     doi:10.1109/VLSIT.2012.6242496.
#   16/14 nm: Intel 70/52 (Natarajan et al., IEDM 2014, doi:10.1109/IEDM.2014.7046976);
#     TSMC 16FF 90/64 (Chipworks on TSMC's IEDM 2014 paper, reported); Samsung 14LPE
#     78/64-67 (reported; sources differ).
#   10 nm: Intel 54/36 (IEDM 2017, doi:10.1109/IEDM.2017.8268472); Samsung 10LPE
#     64-68/48-51 and TSMC 10FF 64-66/42-44 (teardowns, reported ranges).
#   7 nm: TSMC N7 57/40, Samsung 7LPP 54/36 (reported).
#   5 nm: TSMC N5 50-51/28-30, Samsung 5LPE 57/36 (reported).
#   Intel 4 50/30: Intel, VLSI 2022.  3 nm: TSMC N3 gate pitch 45 and N3E 48/23
#     (TSMC, IEDM 2022, doi:10.1109/IEDM45625.2022.10019498).
#   Intel 18A 50/32: as reported from Intel's VLSI 2025 paper.
#   Roadmap: IEEE IRDS 2024 More Moore table MM01 (G48M22 2027, G46M20 2029,
#   G44M18 2031, G44M16 2033, G42M14 2035).
PITCH_DATA: list[tuple[str, float, float | None, float | None, float | None, float | None, str]] = [
    ("65 nm", 2006.0, 220.0, 220.0, None, None, "hvm"),
    ("45 nm", 2007.9, 160.0, 160.0, 160.0, 160.0, "hvm"),
    ("32 nm", 2010.0, 112.5, 112.5, 112.5, 112.5, "hvm"),
    ("22 nm", 2011.9, 90.0, 90.0, 80.0, 80.0, "hvm"),
    ("16/14 nm", 2014.7, 70.0, 90.0, 52.0, 67.0, "hvm"),
    ("10 nm", 2017.3, 54.0, 68.0, 36.0, 51.0, "hvm"),
    ("7 nm", 2018.6, 54.0, 57.0, 36.0, 40.0, "hvm"),
    ("5 nm", 2020.5, 50.0, 57.0, 28.0, 36.0, "hvm"),
    ("Intel 4", 2023.4, 50.0, 50.0, 30.0, 30.0, "hvm"),
    ("3 nm", 2022.9, 45.0, 48.0, 23.0, 23.0, "hvm"),
    ("Intel 18A", 2025.8, 50.0, 50.0, 32.0, 32.0, "hvm"),
    ("IRDS 2027", 2027.0, 48.0, 48.0, 22.0, 22.0, "roadmap"),
    ("IRDS 2029", 2029.0, 46.0, 46.0, 20.0, 20.0, "roadmap"),
    ("IRDS 2031", 2031.0, 44.0, 44.0, 18.0, 18.0, "roadmap"),
    ("IRDS 2033", 2033.0, 44.0, 44.0, 16.0, 16.0, "roadmap"),
]

# node label vs. approximate year of first volume production (the label is a
# name, plotted at its nominal "nm" value to show that it tracks no pitch);
# A16 and A14 are announced plans (TSMC), drawn hollow.
NODE_LABELS: list[tuple[str, float, float, str]] = [
    ("90", 2004.0, 90.0, "hvm"),
    ("65", 2006.0, 65.0, "hvm"),
    ("45", 2007.9, 45.0, "hvm"),
    ("32", 2010.0, 32.0, "hvm"),
    ("22", 2011.9, 22.0, "hvm"),
    ("14", 2014.7, 14.0, "hvm"),
    ("10", 2017.3, 10.0, "hvm"),
    ("7", 2018.6, 7.0, "hvm"),
    ("5", 2020.5, 5.0, "hvm"),
    ("3", 2022.9, 3.0, "hvm"),
    ("2", 2025.8, 2.0, "hvm"),
    ("A16", 2026.8, 1.6, "announced"),
    ("A14", 2028.0, 1.4, "announced"),
]

# IRDS More Moore ground rules (table MM01), two editions:
# (year, contacted gate pitch nm, tightest metal pitch nm)
IRDS_2022 = [(2022, 48, 24), (2025, 45, 20), (2028, 42, 16), (2031, 40, 16), (2034, 38, 16), (2037, 38, 16)]
IRDS_2024 = [(2024, 48, 24), (2025, 48, 22), (2027, 48, 22), (2029, 46, 20), (2031, 44, 18), (2033, 44, 16),
             (2035, 42, 14), (2037, 42, 14), (2039, 42, 14)]

# --- the node ladder: first-volume years from nodes/index.md's generations table -----
# transistor architecture: (label, first volume-production year, status)
#   planar: the 90 nm generation (2003–2004); FinFET: Intel 22 nm, manufacturing late 2011;
#   nanosheet: Samsung 3 nm, 2022; CFET: IRDS 2024 projects about 2031 (imec about 2033).
TRANSISTORS: list[tuple[str, float, str]] = [
    ("planar", 2003.5, "hvm"),
    ("FinFET", 2011.9, "hvm"),
    ("nanosheet", 2022.5, "hvm"),
    ("CFET", 2031.0, "roadmap"),
]
# critical-layer tool bands: (label, from, to, colour key, provenance) — the generations table's tool column:
#   dry ArF from the 90 nm generation (2003); water immersion from 45 nm (2007, IBM) / 32-28 nm single exposure;
#   double patterning from TSMC 20 nm (2012–2014) through SADP/SAQP at 14 and 10 nm and N7 (2018–2019);
#   first EUV processes 2018–2019 (Samsung 7LPP, TSMC N7+); EUV double patterning on TSMC's first N3 (2022);
#   High-NA on selected Intel 18A layers, reported in 2026 (hatched: reported, selected layers).
TOOL_BANDS: list[tuple[str, float, float, str, float]] = [  # label, from, to, light, strength of the fill (0 = hatched)
    ("dry ArF", 2003.0, 2007.5, UV, 0.16),
    ("193i single", 2007.5, 2012.0, UV, 0.28),
    ("193i multipatterning", 2012.0, 2019.5, UV, 0.42),
    ("EUV single exposure", 2018.5, 2033.0, EUV, 0.24),
    ("EUV double patterning", 2022.5, 2033.0, EUV, 0.38),
    ("High-NA EUV", 2026.0, 2033.0, EUV, 0.0),
]
# the five chapters of the section and the years each covers (the part of the node ladder its era strip lights up)
ERAS: dict[str, tuple[str, int, int]] = {
    "90-to-28nm": ("nodes/90-to-28nm.md", 2003, 2014),
    "22-to-10nm": ("nodes/22-to-10nm.md", 2011, 2019),
    "7-and-5nm": ("nodes/7-and-5nm.md", 2018, 2020),
    "3nm-and-2nm": ("nodes/3nm-and-2nm.md", 2022, 2026),
    "angstrom-era": ("nodes/angstrom-era.md", 2025, 2033),
}

# --- the k1 table of nodes/litho-math.md -------------------------------------------------------
# (generation, tightest metal pitch lo, hi, columns that apply (193i, EUV, High-NA), provenance)
# "—" in the page's table = the tool was not in production for that generation.
K1_ROWS: list[tuple[str, float, float, tuple[bool, bool, bool], str]] = [
    ("32 nm (Intel)", 112.5, 112.5, (True, False, False), "reported"),
    ("22 nm (Intel)", 80.0, 80.0, (True, False, False), "reported"),
    ("16/14 nm (TSMC, Samsung)", 64.0, 67.0, (True, False, False), "reported"),
    ("14 nm (Intel)", 52.0, 52.0, (True, False, False), "reported"),
    ("10 nm class", 36.0, 51.0, (True, False, False), "reported"),
    ("7 nm (TSMC N7)", 40.0, 40.0, (True, True, False), "reported"),
    ("5 nm (TSMC N5)", 28.0, 30.0, (True, True, False), "reported"),
    ("3 nm (TSMC N3E)", 23.0, 23.0, (True, True, True), "reported"),
    ('IRDS 2025 ("2 nm")', 20.0, 22.0, (True, True, True), "roadmap"),
    ("IRDS 2028–2033", 16.0, 16.0, (True, True, True), "roadmap"),
    ("IRDS 2035+ (2024 edition)", 14.0, 14.0, (True, True, True), "roadmap"),
]
K1_COLUMNS = [("193i, NA 1.35", 193.0, 1.35), ("EUV, NA 0.33", 13.5, 0.33), ("High-NA, NA 0.55", 13.5, 0.55)]
K1_FLOOR = 0.25


def k1_of(pitch_nm: float, wavelength_nm: float, na: float) -> float:
    return (pitch_nm / 2.0) * na / wavelength_nm


def k1_cell(lo: float, hi: float, wavelength_nm: float, na: float) -> tuple[float, float, str]:
    """(k1 lo, k1 hi, printed text) for a pitch range on one tool; equal rounded ends collapse."""
    a, b = k1_of(lo, wavelength_nm, na), k1_of(hi, wavelength_nm, na)
    sa, sb = f"{a:.2f}", f"{b:.2f}"
    return a, b, sa if sa == sb else f"{sa}–{sb}"


def _write(name: str, draw, **kw) -> list[Path]:
    paths = K.write_pair(name, draw, OUT, **kw)
    for p in paths:
        print("wrote", p.relative_to(registry.REPO))
    return paths


# ---------------------------------------------------------------------------
# (a) pitch scaling
# ---------------------------------------------------------------------------
def metal_per_name(node: str) -> str:
    """The tightest metal pitch of a node over its name read as a length."""
    return f"{next(row[4] for row in PITCH_DATA if row[0] == node) / float(node.split()[0]):.1f}"


PITCH_TITLE = "Gate and metal pitch against the node name"
PITCH_HEAD = "Pitch, or the node name read as a length"
PITCH_ALT = ("Log-scale chart, 2003 to 2033: contacted gate pitch falls from 220 nm (Intel 65 nm) to about "
             "45–50 nm and flattens; minimum metal pitch falls from 160 nm (2007) to 23 nm (2022), IRDS points reach "
             "16 nm by 2033; the node name falls from 90 to 1.4 (A14), at 3 nm about 8 times below the metal pitch.")
PITCH_CAPTION = (f"<strong>The metal pitch was {metal_per_name('45 nm')} times the node name at 45 nm; at 3 nm it is "
                 f"{metal_per_name('3 nm')} times.</strong> Before 2014 the points are Intel's "
                 "published pitches; afterwards bars span the values reported for different companies (Intel 4 and 18A "
                 "labelled separately), and hollow points are IRDS 2024 projections or announced names. "
                 "<em>Reported values, not simulated.</em>")


def _pitch_series(ax: P.Axes, shift: float, *, r: float = 5.0, cap: float = 7.0, intel: bool = True) -> None:
    """The dotted line of the names, then both pitches, ``shift`` years to either side of their generation: the trend, the
    reported ranges, the marks; ``intel`` names the points of that one company's processes, which stand off the trend."""
    s = ax.s
    s.polyline([(ax.px(yr), ax.py(v)) for _n, yr, v, _st in NODE_LABELS], "muted", 1.3, dash="2 4")
    for color, off, lo_i, hi_i in (("blue", -shift, 2, 3), ("orange", shift, 4, 5)):
        rows = [(r[0], r[1] + off, r[lo_i], r[hi_i], r[6]) for r in PITCH_DATA if r[lo_i] is not None]
        trend = sorted((x, math.sqrt(lo * hi)) for name, x, lo, hi, status in rows if status == "hvm" and not name.startswith("Intel"))
        ax.curve(trend, s.tint(color, 0.55), 1.6)
        for name, x, lo, hi, status in rows:
            if hi > lo:
                ax.range(x, lo, hi, color, cap)
            ax.mark(x, math.sqrt(lo * hi), color, r=r, hollow=status == "roadmap")
            if intel and name.startswith("Intel") and lo_i == 4:
                ax.note(x, lo, name, 10, -9)


def _name_gap(ax: P.Axes, shift: float, claim: list[str], dy: float) -> None:
    """The gap between the 3 nm node's name and the pitch it is named after, computed from the two tables."""
    pitch3 = next(r for r in PITCH_DATA if r[0] == "3 nm")
    name3 = next(n for n in NODE_LABELS if n[0] == "3")
    xg = ax.px(pitch3[1] + shift)
    ax.s.line(xg, ax.py(pitch3[4]) + 11, xg, ax.py(name3[2]) - 10, "accent", 2.0, arrow="both")
    ax.note(pitch3[1] + shift, math.sqrt(pitch3[4] * name3[2]), [f"about {pitch3[4] / name3[2]:.0f} times:", *claim], 12, dy, line=False)


def draw_pitch_scaling(theme: str) -> str:
    s = K.Svg(P.W, 500, theme, PITCH_TITLE, PITCH_ALT, generator=GENERATOR)
    ax = P.Axes(s, 52, 58, 896, 372, (2003, 2034), (1, 300), log="y")
    P.opening(s, PITCH_HEAD, "nm, log scale")
    ax.ygrid([1, 3, 10, 30, 100, 300])
    ax.xaxis(range(2005, 2034, 5))
    ax.xtitle("Year of volume production; hollow marks are IRDS 2024 projections or announced names")

    _pitch_series(ax, 0.16)
    for name, yr, v, status in NODE_LABELS:
        ax.mark(yr, v, "muted", "s", r=4.5, hollow=status != "hvm")
        dx, dy, anchor = {"A16": (0, -10, "middle"), "A14": (10, 5, "start")}.get(name, (0, 22, "middle"))
        s.text(ax.px(yr) + dx, ax.py(v) + dy, name, size=P.NOTE, color="ink2", anchor=anchor, halo=True)

    s.text(ax.px(2024.2), ax.py(66), "contacted gate pitch (CPP)", size=P.BODY, anchor="start", weight=600)
    s.text(ax.px(2024.2), ax.py(11.6), "tightest metal pitch (MMP)", size=P.BODY, anchor="start", weight=600)
    s.text(ax.px(2005.2), ax.py(15), "the node name", size=P.BODY, anchor="start", weight=600)
    _name_gap(ax, 0.16, ["the name is not a pitch"], 12)
    return s.render()


def draw_pitch_scaling_narrow(theme: str) -> str:
    """The phone twin: taller than wide, so that the two pitches stay apart. Each is named beside its first point, the node
    names stand left of their marks, clear of the steeper line, and one label names both of Intel's points."""
    x0, x1, shift = 4, PHONE_W - 4, 0.3
    s = K.Svg(PHONE_W, 536, theme, PITCH_TITLE, PITCH_ALT, generator=GENERATOR)
    ax = P.Axes(s, 42, 56, x1 - 42, 400, (2003, 2034), (1, 300), log="y")
    P.heading(s, x0, P.TOP, PITCH_HEAD, "nm, log scale", w=x1 - x0)
    ax.ygrid([1, 3, 10, 30, 100])
    ax.xaxis(range(2005, 2034, 5), [str(yr) if yr % 10 == 0 else "" for yr in range(2005, 2034, 5)])
    P.block(s, x0, ax.y + ax.h + 50, ["Year of volume production; hollow marks are", "IRDS 2024 projections or announced names"])

    _pitch_series(ax, shift, r=4.4, cap=5, intel=False)
    for col, side, name in ((2, -shift, "contacted gate pitch (CPP)"), (4, shift, "tightest metal pitch (MMP)")):
        first = next(r for r in PITCH_DATA if r[col] is not None)
        ax.note(first[1] + side, first[col], name, 11, 0, color="ink", size=P.BODY, line=False, weight=600)
    intel = next(r for r in PITCH_DATA if r[0] == "Intel 18A")
    ax.note(intel[1] + shift, intel[4], "Intel 4, 18A", 10, -6, line=False)
    for name, yr, v, status in NODE_LABELS:
        ax.mark(yr, v, "muted", "s", r=4.5, hollow=status != "hvm")
        dx, dy, anchor = {"A16": (6, -8, "start"), "A14": (10, 5, "start")}.get(name, (-4, 17, "end"))
        s.text(ax.px(yr) + dx, ax.py(v) + dy, name, size=P.NOTE, color="ink2", anchor=anchor, halo=True)

    s.text(ax.px(2004), ax.py(10) + 18, "the node name", size=P.BODY, anchor="start", weight=600)
    _name_gap(ax, shift, ["the name is", "not a pitch"], -24)  # the 10 nm grid line runs between two of its lines
    return s.render()


IRDS_ALT = ("Two small line charts of IRDS roadmap targets against year, comparing the 2022 and 2024 editions. Gate "
            "pitch: the 2024 edition sits above the 2022 edition at every year. Metal pitch: the 2024 edition reaches "
            "16 nm in 2033 where the 2022 edition had it in 2028.")
IRDS_CAPTION = ("<strong>IRDS ground-rule targets, 2022 versus 2024 edition.</strong> The roadmap relaxed its pitches "
                "and leaned on stacking. <em>Values from the IRDS More Moore tables, not simulated.</em>")


def draw_irds(theme: str) -> str:
    s = K.Svg(P.W, 362, theme, "IRDS ground rules, 2022 against 2024 edition", IRDS_ALT, generator=GENERATOR)
    panels = [("Contacted gate pitch, nm", 1, (35, 50), range(35, 51, 5)), ("Tightest metal pitch, nm", 2, (10, 25), range(10, 26, 5))]
    for (x0, w), (title, col, ylim, ticks) in zip(P.columns(2, 48), panels):
        P.heading(s, x0, P.TOP, title, w=w)
        ax = P.Axes(s, x0 + 32, 62, w - 48, 240, (2021, 2040), ylim)
        ax.ygrid(ticks)
        ax.xaxis(range(2022, 2041, 3))
        ax.xtitle("Roadmap year")
        for data, color, hollow in ((IRDS_2022, "muted", True), (IRDS_2024, "blue", False)):
            ax.curve([(d[0], d[col]) for d in data], color, 2.2)
            for d in data:
                ax.mark(d[0], d[col], color, hollow=hollow)
        if col == 1:
            ax.note(2027, 48, "2024 edition", 10, -14, color="ink", line=False)
            ax.note(2028, 42, "2022 edition", -12, 14, anchor="end", line=False)
        else:
            ax.note(2029, 20, "2024 edition", 10, -14, color="ink", line=False)
            ax.note(2027.25, 17, "2022 edition", -14, 0, anchor="end", line=False)
    return s.render()


# ---------------------------------------------------------------------------
# (b) required k1 for single exposure
# ---------------------------------------------------------------------------
# critical pitches marked along the top (label, pitch nm); rounded reported
# minimum metal pitches -- see the litho-math page for sources.
NODE_PITCH_MARKS: list[tuple[str, float]] = [
    ("Intel 22 nm", 80.0),
    ("TSMC 16FF", 64.0),
    ("Intel 14 nm", 52.0),
    ("TSMC N7", 40.0),
    ("Intel 10 nm", 36.0),
    ("TSMC N5", 28.0),
    ("TSMC N3E", 23.0),
    ("IRDS 2033", 16.0),
]
K1_ALT = ("Required k1 against line/space pitch for ArF immersion (NA 1.35), EUV (NA 0.33) and High-NA EUV (NA 0.55); "
          "each line rises with pitch; the band below k1 = 0.25 marks pitches one exposure cannot print. Dots: vendor "
          "half-pitch specs (38, 13 and 8 nm); ticks: tightest metal pitches of named processes.")
K1_CAPTION = ("<strong>The k₁ a single exposure needs, pitch by pitch.</strong> Where a tool's line enters the shaded "
              "band below 0.25 that tool needs multipatterning; dots are the vendor half-pitch resolution specs (ASML "
              "product pages), ticks the tightest metal pitches of the processes named. "
              "<em>Closed form; not the engine.</em>")


def draw_k1(theme: str) -> str:
    s = K.Svg(P.W, 540, theme, "The k1 a single exposure needs, by pitch", K1_ALT, generator=GENERATOR)
    ax = P.Axes(s, 52, 56, 880, 372, (4, 100), (0, 0.8))
    P.opening(s, "k₁ needed for one exposure", "k₁ = (pitch/2)·NA/λ")
    s.rect(ax.x, ax.py(K1_FLOOR), ax.w, ax.y + ax.h - ax.py(K1_FLOOR), fill=s.tint("accent", 0.13), stroke="none")
    for _name, pitch in NODE_PITCH_MARKS:
        s.line(ax.px(pitch), ax.y, ax.px(pitch), ax.y + ax.h, "grid", 1.0)
    ax.ygrid([0, 0.25, 0.5, 0.75])
    ax.xaxis(range(10, 101, 10))
    s.line(ax.x, ax.py(K1_FLOOR), ax.x + ax.w, ax.py(K1_FLOOR), "accent", 1.6)
    P.block(s, ax.px(82), ax.py(0.125) - 15, ["k₁ below 0.25:", "one exposure cannot", "image a dense grating"], color="ink")
    #  where each line's name stands: a pitch on the line, the offset from it, the anchor
    names = (((100, 0), "end"), ((57, 32), "start"), ((35.4, -12), "end"))
    specs = ((-4, -40, "end"), (15, 13, "start"), (-13, -26, "end"))
    for (label, lam, na, half, family), ((at, dx), anchor), (sx, sy, sanchor) in zip(TOOLS, names, specs):
        color = UV if lam > 100 else EUV
        top = min(100.0, 1.6 * lam / na)
        ax.curve([(4, k1_of(4, lam, na)), (top, k1_of(top, lam, na))], color, 2.4)
        ax.mark(2 * half, k1_of(2 * half, lam, na), color)
        ax.note(2 * half, k1_of(2 * half, lam, na), f"{family}, {half:g} nm half-pitch" if half == 13.0 else [family, f"{half:g} nm half-pitch"], sx, sy, anchor=sanchor, line=False)
        ax.note(at, k1_of(at, lam, na), label, dx, -6 if lam < 100 else -20, anchor=anchor, size=P.BODY, color="ink", line=False, weight=600)
    # the tightest metal pitch of named processes, on two rows under the axis
    y0 = ax.y + ax.h
    for i, (name, pitch) in enumerate(NODE_PITCH_MARKS):
        x, low = ax.px(pitch), name in ("Intel 10 nm", "TSMC N3E")
        s.line(x, y0 + 30, x, y0 + (62 if low else 40), "muted", 0.9)
        dx = 8 if name == "TSMC N7" else 0  # clear of the Intel 10 nm line beside it
        s.text(x + dx, y0 + (76 if low else 54), name, size=P.NOTE, color="ink2")
    s.text(P.X0, y0 + 104, "Line/space pitch, nm; the names stand at the tightest metal pitch of each process", size=P.NOTE, anchor="start", color="ink2")
    return s.render()


# ---------------------------------------------------------------------------
# (c) photons per (20 nm)^2
# ---------------------------------------------------------------------------
PHOTONS_ALT = ("Two panels. Left: incident photons on a 20 nm by 20 nm area against dose, log scale; the ArF line sits "
               "about 14 times above the EUV line; at 30 mJ/cm² EUV gives 8,155 photons, at 50 mJ/cm² 13,592. Right: "
               "3-sigma photon-count noise, 3.3 and 2.6 percent for EUV at those doses, under 1 percent for ArF.")
PHOTONS_CAPTION = ("<strong>Photon shot noise at ArF and EUV doses.</strong> Incident photons on a (20 nm)² area from "
                   "E = hc/λ and Poisson statistics; dots mark the doses at which ASML quotes NXE and EXE throughput. "
                   "<em>Closed form; not the engine.</em>")


def draw_photons(theme: str) -> str:
    s = K.Svg(P.W, 404, theme, "Photon shot noise at ArF and EUV doses", PHOTONS_ALT, generator=GENERATOR)
    area = 20.0 * 20.0
    (xl, w), (xr, _) = P.columns(2, 48)
    P.heading(s, xl, P.TOP, "Incident photons on a (20 nm)² area", w=w)
    P.heading(s, xr, P.TOP, "3σ photon-count noise, %", w=w)
    left = P.Axes(s, xl + 84, 62, w - 100, 282, (10, 100), (1e3, 1e6), log="y")
    left.ygrid([1e3, 1e4, 1e5, 1e6], ["1,000", "10,000", "100,000", "1,000,000"])
    right = P.Axes(s, xr + 20, 62, w - 36, 282, (10, 100), (0, 6))
    right.ygrid([0, 2, 4, 6])
    doses = [10 + 90 * i / 90 for i in range(91)]
    for lam, color, name in ((193.0, UV, "ArF, 193 nm"), (13.5, EUV, "EUV, 13.5 nm")):
        n = [d * photons_per_nm2_per_mj_cm2(lam) * area for d in doses]
        left.curve(list(zip(doses, n)), color, 2.4)
        right.curve([(d, 300.0 / math.sqrt(v)) for d, v in zip(doses, n)], color, 2.4)
        left.note(100, n[-1], name, 0, -20, anchor="end", size=P.BODY, color="ink", line=False, weight=600)
        right.note(100, 300.0 / math.sqrt(n[-1]), name, 0, -26 if lam < 100 else -20, anchor="end", size=P.BODY, color="ink", line=False, weight=600)
    for d in (30.0, 50.0):  # the doses at which ASML quotes NXE and EXE throughput
        n = d * photons_per_nm2_per_mj_cm2(13.5) * area
        left.mark(d, n, EUV)
        right.mark(d, 300.0 / math.sqrt(n), EUV)
        left.note(d, n, f"{n:,.0f} at {d:g} mJ/cm²", 5, 22, line=False)
        right.note(d, 300.0 / math.sqrt(n), f"{300.0 / math.sqrt(n):.1f} %", 7, -14, line=False)
    for ax in (left, right):
        ax.xaxis(range(20, 101, 20))
        ax.xtitle("Dose, mJ/cm²")
    return s.render()


# ---------------------------------------------------------------------------
# The node ladder
# ---------------------------------------------------------------------------
Y0, Y1 = 2003.0, 2033.0
LX0, LX1 = 172.0, 940.0  #: the ruler; the lanes' names stand left of it


def _xy(year: float, x0: float = LX0, x1: float = LX1) -> float:
    return x0 + (year - Y0) / (Y1 - Y0) * (x1 - x0)


def _lit(chapter: tuple[int, int] | None):
    """Whether a year, or a span of years, touches the chapter; without a chapter everything does."""
    ya, yb = (Y0, Y1 + 1) if chapter is None else (chapter[0], chapter[1] + 1)  # to the end of the last year
    return lambda a, b=None: a < yb and (a if b is None else b) > ya


def _ink(on: bool, strong: str = "ink2") -> str:
    return strong if on else "muted"


def _ruler(s: K.Svg, x, y: float, chapter: tuple[int, int] | None, size: float) -> None:
    """The axis of years with, for a chapter, a bar over its years and a tint from there to the drawing's end."""
    lit = _lit(chapter)
    if chapter is not None:
        xa, xb = x(chapter[0]), x(min(chapter[1] + 1, Y1))
        s.rect(xa, y, xb - xa, s.h - y, fill=s.tint("accent", 0.13), stroke="none")
    for yr in range(int(Y0), int(Y1) + 1):
        s.line(x(yr), y, x(yr), y + 5, "axis", 1.0)
        if yr % 5 == 0:
            s.text(x(yr), y - 10, str(yr), size=size, color=_ink(lit(yr)))
    s.line(x(Y0), y, x(Y1), y, "axis", 1.4)
    if chapter is not None:
        s.line(xa, y, xb, y, "accent", 5)


def _pitch_marks(s: K.Svg, ax: P.Axes, y_name: float, lit, r: float = 4.6) -> None:
    """The tightest metal pitch of each generation, a stem down to the generation's name where it has one."""
    names = {yr for _n, yr, _v, _s in NODE_LABELS}
    for _label, yr, _c0, _c1, lo, hi, status in PITCH_DATA:
        if lo is None or hi is None:
            continue
        mid = math.sqrt(lo * hi)
        if yr in names:
            s.line(ax.px(yr), ax.py(mid) + 7, ax.px(yr), y_name - 16, "axis", 1.0)
        ax.mark(yr, mid, s.c("ink") if lit(yr) else s.tint("ink", 0.5), r=r, hollow=status == "roadmap")


def _pitch_label(s: K.Svg, ax: P.Axes, lit, size: float) -> None:
    """Intel's two points stand off the row of names, so one label beside the later point names both."""
    yr, nm = next((r[1], r[5]) for r in PITCH_DATA if r[0] == "Intel 18A")
    s.text(ax.px(yr) + 11, ax.py(nm) + size / 3, "Intel 4, 18A", size=size, anchor="start", color=_ink(lit(yr)))


def _tool_band(s: K.Svg, x, y: float, a: float, b: float, light: str, strength: float, on: bool) -> None:
    """The years a tool prints critical layers, in the colour of its light; hatched where it is used on selected layers only."""
    fill = s.tint(light, strength * (1 if on else 0.5)) if strength else s.hatch("selected", s.tint(light, 0.45 if on else 0.25), 6, 1.2)
    s.rect(x(a) + 1, y, x(b) - x(a) - 2, 20, fill=fill, stroke=light if on else s.tint(light, 0.45), sw=1.0, rx=3)


def _transistor_icon(s: K.Svg, kind: str, x: float, y: float) -> None:
    """A cross-section 48 units wide, centred at ``x`` on the baseline ``y``, in the materials of ``transistor-evolution``."""
    si, gate, film = (s.tint("blue", 0.30), "blue"), (s.tint("gray", 0.45), "gray"), s.c("accent")
    dash = "3 2" if kind == "CFET" else None  # a projection: outlines only

    def box(bx: float, by: float, w: float, h: float, paint: tuple[str, str], sw: float = 0.9) -> None:
        s.rect(bx, by, w, h, fill="none" if dash else paint[0], stroke=paint[1], sw=sw, dash=dash)

    box(x - 24, y - 8, 48, 8, si)
    if kind == "planar":
        box(x - 14, y - 27, 28, 16, gate)
        s.rect(x - 14, y - 11, 28, 3, fill=film, stroke="none")
    elif kind == "FinFET":
        box(x - 18, y - 36, 36, 28, gate)
        for fx in (x - 10, x + 3):
            s.rect(fx - 2, y - 32, 11, 24, fill=film, stroke="none")
            s.rect(fx, y - 30, 7, 22, fill=si[0], stroke="none")
    elif kind == "nanosheet":
        box(x - 18, y - 42, 36, 34, gate)
        for sy in (y - 37, y - 27, y - 17):
            s.rect(x - 12, sy - 1.5, 24, 8, fill=film, stroke="none")
            s.rect(x - 10, sy + 0.5, 20, 4, fill=si[0], stroke="none")
    else:
        box(x - 18, y - 46, 36, 38, gate)
        for sy in (y - 42, y - 34, y - 23, y - 15):
            box(x - 11, sy, 22, 4, si, 0.8)


def _ladder(theme: str, chapter: tuple[int, int] | None, w: float, h: float) -> K.Svg:
    desc = LADDER_ALT if chapter is None else f"The node ruler with the years {chapter[0]}–{chapter[1]} picked out and the rest quieter."
    return K.Svg(w, h, theme, "Twenty years of nodes on one ruler", desc, generator=GENERATOR)


def draw_node_ladder(theme: str, chapter: tuple[int, int] | None = None) -> str:
    """Four lanes under one ruler; with ``chapter`` its years are tinted and everything outside them steps back."""
    s, lit = _ladder(theme, chapter, P.W, 400), _lit(chapter)
    y_rule, y_icon, y_cut1, y_name, y_cut2, y_tool = 28.0, 94.0, 130.0, 272.0, 286.0, 300.0
    _ruler(s, _xy, y_rule, chapter, P.NOTE)
    for yr in range(2005, 2031, 5):  # guides, broken wherever a row of labels stands
        s.line(_xy(yr), y_rule, _xy(yr), y_icon + 5, "grid", 1.0)
        s.line(_xy(yr), y_cut1 + 36, _xy(yr), y_name - 16, "grid", 1.0)
    for y in (y_cut1, y_cut2):
        P.rule(s, y, P.X0, LX1)
    for y, rows in ((y_icon - 12, ["Transistor"]), (y_cut1 + 22, ["Tightest metal pitch"]), (y_name, ["Node name"]), (y_tool + 15, ["Tool for the", "critical layers"])):
        P.block(s, P.X0, y, rows, size=P.BODY, color="ink", weight=600)

    for kind, yr, status in TRANSISTORS:
        x, on = _xy(yr), lit(yr)
        with s.group(opacity=None if on else 0.5):
            _transistor_icon(s, kind, x, y_icon)
        text = {"planar": "planar", "CFET": f"CFET {yr:.0f}, projected"}.get(kind, f"{kind} {int(yr)}")
        end = kind == "CFET"
        s.text(P.X1 if end else x, y_icon + 22, text, size=P.NOTE, color=_ink(on), anchor="end" if end else "middle")

    s.text(P.X0, y_cut1 + 43, "log scale", size=P.NOTE, anchor="start", color="muted")
    pitch = P.Axes(s, LX0, y_cut1 + 16, LX1 - LX0, 104, (Y0, Y1), (15, 200), log="y")
    for nm in (20, 50, 100):
        s.line(LX0, pitch.py(nm), LX1, pitch.py(nm), "grid", 1.0)
        s.text(LX0 - 8, pitch.py(nm) + 5, f"{nm} nm" if nm == 100 else str(nm), size=P.NOTE, anchor="end", color="muted")
    _pitch_marks(s, pitch, y_name, lit)
    _pitch_label(s, pitch, lit, P.NOTE)
    P.key(s, _xy(2013.4), y_cut1 + 25, [("dot", "ink", "reported; midpoint where companies differ"), ("dot-open", "ink", "IRDS 2024 projection")])

    for name, yr, _v, status in NODE_LABELS:
        s.text(_xy(yr), y_name, name, size=P.NOTE if status != "hvm" else P.BODY, color=_ink(lit(yr), "ink"), weight=600 if status == "hvm" else 400)
    s.text(_xy(2028.0) + 20, y_name, "announced", size=P.NOTE, anchor="start", color="muted")

    for i, (label, a, b, light, strength) in enumerate(TOOL_BANDS):
        y, on = y_tool + max(0, i - 2) * 24, lit(a, b)
        _tool_band(s, _xy, y, a, b, light, strength, on)
        s.text(_xy(a) + 10, y + 15, label, size=P.NOTE, anchor="start", color=_ink(on, "ink"), halo=0 if strength else True)
        if not strength:
            s.text(_xy(a) - 8, y + 15, "reported on selected layers", size=P.NOTE, anchor="end", color=_ink(on))
    return s.render()


def draw_node_ladder_narrow(theme: str, chapter: tuple[int, int] | None = None) -> str:
    """The phone twin: the lanes' names stand over them, and every tool has a line of its own with its name beside the band."""
    s, lit, f = _ladder(theme, chapter, P.NW, 694), _lit(chapter), P.NNOTE
    x0, x1 = 16.0, 584.0

    def x(year: float) -> float:
        return _xy(year, x0, x1)

    y_icon, y_cut1, y_name, y_cut2, y_tool = 132.0, 190.0, 424.0, 466.0, 512.0
    _ruler(s, x, 34, chapter, f)
    for y in (y_cut1, y_cut2):
        P.rule(s, y, P.NX0, P.NX1)
    for y, text in ((66, "Transistor"), (y_cut1 + 30, "Tightest metal pitch"), (y_cut2 + 30, "Tool for the critical layers")):
        s.text(P.NX0, y, text, size=P.NBODY, anchor="start", weight=600)
    s.text(P.NX1, y_cut1 + 30, "log scale; the node’s name below", size=f, anchor="end", color="muted")

    for kind, yr, _status in TRANSISTORS:
        on, xi = lit(yr), max(x(yr), P.NX0 + 24)
        with s.group(opacity=None if on else 0.5):
            _transistor_icon(s, kind, xi, y_icon)
        if kind == "CFET":
            P.block(s, P.NX1, y_icon + 24, [f"CFET {yr:.0f},", "projected"], size=f, color=_ink(on), anchor="end", lead=1.15)
        else:
            s.text(P.NX0 if kind == "planar" else xi, y_icon + 24, kind if kind == "planar" else f"{kind} {int(yr)}", size=f, color=_ink(on),
                   anchor="start" if kind == "planar" else "middle")

    pitch = P.Axes(s, x0, y_cut1 + 52, x1 - x0, 156, (Y0, Y1), (15, 200), log="y")
    for nm in (20, 50, 100):
        s.line(74, pitch.py(nm), x1, pitch.py(nm), "grid", 1.0)
        s.text(P.NX0, pitch.py(nm) + 6, f"{nm} nm" if nm == 100 else str(nm), size=f, anchor="start", color="muted")
    _pitch_marks(s, pitch, y_name, lit, r=5.2)
    _pitch_label(s, pitch, lit, f)
    P.key(s, 226, y_cut1 + 62, [("dot", "ink", "reported; midpoint where companies differ")], size=f)
    P.key(s, 226, y_cut1 + 86, [("dot-open", "ink", "IRDS 2024 projection")], size=f)

    for name, yr, _v, status in NODE_LABELS:
        if status == "hvm":
            s.text(x(yr), y_name, name, size=P.NBODY, color=_ink(lit(yr), "ink"), weight=600)
    s.text(P.NX1, y_name + 25, "announced", size=f, anchor="end", color="muted")  # too close for the row above
    xn = P.NX1 - K.text_width("announced", f) - 6
    for name, yr, _v, status in reversed(NODE_LABELS):
        if status != "hvm":
            s.text(xn, y_name + 25, name, size=f, anchor="end", color=_ink(lit(yr), "ink"))
            xn -= K.text_width(name, f) + 8

    for i, (label, a, b, light, strength) in enumerate(TOOL_BANDS):
        y, on = y_tool + i * 30, lit(a, b)
        _tool_band(s, x, y, a, b, light, strength, on)
        left = x(a) - x0 > x1 - x(b)  # the side with more room
        s.text(x(a) - 9 if left else x(b) + 9, y + 16, label if strength else f"{label}, reported on selected layers", size=f,
               anchor="end" if left else "start", color=_ink(on, "ink"))
    return s.render()


LADDER_ALT = ("Four lanes against the years 2003 to 2033: transistor type (planar, FinFET 2011, nanosheet 2022, CFET "
              "projected 2031), tightest metal pitch per generation from 160 nm (2007) to 23 nm (2022) and IRDS "
              "projections to 16 nm, node names 90 to A14, and the critical-layer tool from dry ArF to High-NA EUV.")
LADDER_CAPTION = ("<strong>Twenty years of nodes on one ruler.</strong> A node name is a label, the pitch is the "
                  "dimension, and the tool follows the pitch; rounded reported values for the tightest layers, "
                  "company-specific where sources differ; hollow marks are projections, and the hatched band covers "
                  "selected layers only. "
                  "<em>Reported values, not simulated.</em>")


def gen_node_ladder() -> list[Path]:
    paths = _write("node-ladder", draw_node_ladder, narrow=draw_node_ladder_narrow)
    for era, (_page, ya, yb) in ERAS.items():
        paths += _write(f"node-ladder-{era}", lambda t, years=(ya, yb): draw_node_ladder(t, years),
                        narrow=lambda t, years=(ya, yb): draw_node_ladder_narrow(t, years))
    return paths


# ---------------------------------------------------------------------------
# The k1 heat map
# ---------------------------------------------------------------------------
HEAT_ALT = ("A matrix of the k1 each tool would need for the tightest metal pitch of eleven generations, 32 nm to the "
            "IRDS 2035 row, on 193i at NA 1.35, EUV at NA 0.33 and High-NA EUV at NA 0.55; cells below 0.25 are "
            "hatched (impossible in one exposure), the three IRDS rows are marked as projections.")
HEAT_CAPTION = ("<strong>The k₁ each tool would need, node by node.</strong> k₁ = (pitch/2)·NA/λ for the tightest "
                "reported metal pitch on 193i (NA 1.35), EUV (NA 0.33) and High-NA EUV (NA 0.55); hatched cells sit "
                "below the 0.25 floor, where one exposure cannot print the pitch. Pitches are reported and rounded; "
                "IRDS rows are projections. <em>Reported values, not simulated.</em>")
HEAT_BINS = (0.50, 0.40, 0.33, 0.28, K1_FLOOR)  # k1 at or above the i-th value -> ramp step i (0 = lightest)


def _heat_step(k1: float) -> int:
    """The ramp step of a cell at or above the floor, from the number it prints: equal numbers share a shade, as in the key."""
    return next(i for i, edge in enumerate(HEAT_BINS) if round(k1, 2) >= edge)


#: Dark theme: one blue mixed into the page surface, stronger towards the floor, so that the tightest cells stand out as
#: they do on white. The value keeps the strong ink, at 4.8:1 or better on every step.
HEAT_STRENGTH_DARK = (0.16, 0.31, 0.46, 0.61, 0.76)


def _heat_paint(s: K.Svg, theme: str, step: int) -> tuple[str, str]:
    """(fill, text colour) of a heat-map cell of ramp ``step`` in ``theme``."""
    ramp = tokens.ORDINAL[theme]
    if theme == "dark":
        return tokens.mix(ramp[1], s.t["surface"], HEAT_STRENGTH_DARK[step]), s.c("ink")
    return ramp[step], tokens.text_on(ramp[step])


def draw_k1_heatmap(theme: str) -> str:
    s = K.Svg(P.W, 0, theme, "The k1 each tool would need, node by node", HEAT_ALT, generator=GENERATOR)
    rh, cw, x_pitch = 31, 168, 384
    cells = [P.X1 - (3 - i) * cw - (2 - i) * 12 for i in range(3)]
    P.heading(s, P.X0, P.TOP, "Generation", "and its tightest metal pitch", w=x_pitch - P.X0)
    for (label, _lam, _na), x in zip(K1_COLUMNS, cells):
        P.heading(s, x, P.TOP, *label.split(", "), w=cw)
    hatch = s.hatch("floor", s.c("muted"), 5, 0.9)
    y, projections, used = 72.0, False, set()
    for gen, lo, hi, cols, prov in K1_ROWS:
        if prov == "roadmap" and not projections:
            projections = True
            y += 34
            s.text(P.X0, y - 10, "Projections", size=P.NOTE, anchor="start", color="muted")
        s.text(P.X0, y + 21, re.sub(r'"(.+?)"', r"“\1”", gen), size=P.BODY, anchor="start")  # straight quotes on the page's source
        s.text(x_pitch, y + 21, f"{lo:g} nm" if lo == hi else f"{lo:g}–{hi:g} nm", size=P.BODY, anchor="end", color="ink2")
        for (_label, lam, na), x, applies in zip(K1_COLUMNS, cells, cols):
            if not applies:
                s.text(x + cw / 2, y + 21, "—", size=P.BODY, color="muted")
                continue
            a, _b, txt = k1_cell(lo, hi, lam, na)
            if a < K1_FLOOR:
                s.rect(x, y + 1, cw, rh - 2, fill=hatch, stroke="axis", sw=0.8, rx=2)
                s.text(x + cw / 2, y + 21, txt, size=P.BODY, color="ink2", halo=5)
            else:
                used.add(step := _heat_step(a))
                fill, ink = _heat_paint(s, theme, step)
                s.rect(x, y + 1, cw, rh - 2, fill=fill, rx=2)
                s.text(x + cw / 2, y + 21, txt, size=P.BODY, color=ink, weight=600)
        y += rh
    # the key: the steps in the picture with their lower bounds, the floor, the missing tool
    y += 34
    s.text(P.X0, y, "k₁ from", size=P.NOTE, anchor="start", color="ink2")
    x = P.X0 + 62.0
    for i in sorted(used):
        fill, ink = _heat_paint(s, theme, i)
        s.rect(x, y - 15, 50, 21, fill=fill, rx=2)
        s.text(x + 25, y, f"{HEAT_BINS[i]:.2f}", size=P.NOTE, color=ink, weight=600)
        x += 53
    s.rect(x + 25, y - 15, 32, 21, fill=hatch, stroke="axis", sw=0.8, rx=2)
    s.text(x + 65, y, "below 0.25: impossible in one exposure", size=P.NOTE, anchor="start", color="ink2")
    s.text(P.X1, y, "—  tool not in production", size=P.NOTE, anchor="end", color="ink2")
    s.h = y + 12
    return s.render()


def gen_k1_heatmap() -> list[Path]:
    return _write("k1-heatmap", draw_k1_heatmap)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------
def _gen(name: str, draw, narrow=None):
    def gen() -> list[Path]:
        return _write(name, draw, narrow=narrow)

    gen.__name__ = f"gen_{name.replace('-', '_')}"
    return gen


#: name -> (drawing, phone twin or None)
CHARTS = {"pitch-scaling": (draw_pitch_scaling, draw_pitch_scaling_narrow), "k1-vs-pitch": (draw_k1, None),
          "photons-vs-dose": (draw_photons, None), "irds-roadmap": (draw_irds, None)}

for _name, _alt, _cap, _page in (
    ("pitch-scaling", PITCH_ALT, PITCH_CAPTION, "nodes/index.md"),
    ("k1-vs-pitch", K1_ALT, K1_CAPTION, "nodes/litho-math.md"),
    ("photons-vs-dose", PHOTONS_ALT, PHOTONS_CAPTION, "nodes/litho-math.md"),
    ("irds-roadmap", IRDS_ALT, IRDS_CAPTION, "nodes/angstrom-era.md"),
):
    registry.register(registry.AssetSpec(
        name=_name, kind="figure", group="nodes", subdir="nodes", fmt="svg", alt=_alt, caption=_cap, pages=(_page,),
        generator=_gen(_name, *CHARTS[_name]), narrow=CHARTS[_name][1] is not None, platform_independent=True,
    ), module="make_node_figures.py")

registry.register(registry.AssetSpec(
    name="node-ladder", kind="schematic", group="nodes", subdir="nodes", fmt="svg", alt=LADDER_ALT, caption=LADDER_CAPTION,
    pages=("nodes/index.md",), hero_on=("nodes/index.md",), generator=gen_node_ladder, narrow=True,
    platform_independent=True,
), module="make_node_figures.py")

for _era, (_page, _ya, _yb) in ERAS.items():
    registry.register(registry.AssetSpec(
        name=f"node-ladder-{_era}", kind="schematic", group="nodes", subdir="nodes", fmt="svg",
        alt=f"The node ruler of the section index with the years {_ya}–{_yb} highlighted and the rest dimmed: "
            "transistor type, tightest metal pitch, node name and critical-layer tool against the year.",
        caption=f"<strong>You are here: {_ya}–{_yb}.</strong> This chapter's years on the node ruler of the "
                "section index. <em>Reported values, not simulated.</em>",
        pages=(_page,), generator=gen_node_ladder, narrow=True, platform_independent=True,
    ), module="make_node_figures.py")

registry.register(registry.AssetSpec(
    name="k1-heatmap", kind="schematic", group="nodes", subdir="nodes", fmt="svg", alt=HEAT_ALT, caption=HEAT_CAPTION,
    pages=("nodes/litho-math.md",), generator=gen_k1_heatmap, platform_independent=True,
), module="make_node_figures.py")


# ---------------------------------------------------------------------------
# --check: the heat-map's printed cells equal the k1 table on nodes/litho-math.md
# ---------------------------------------------------------------------------
def check() -> list[str]:
    errors: list[str] = []
    page = registry.DOCS / "nodes" / "litho-math.md"
    if not page.exists():
        return [f"{page} missing"]
    rows: dict[str, list[str]] = {}
    for line in page.read_text(encoding="utf-8").splitlines():
        if not line.startswith("| ") or "|---" in line:
            continue
        # cells as text: bold dropped and a linked row name ("[22 nm (Intel)](22-to-10nm.md)") read as its label
        cells = [re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", c.strip().replace("**", ""))
                 for c in line.strip().strip("|").split("|")]
        if len(cells) == 6:
            rows[cells[0]] = cells[1:5]
    for gen, lo, hi, cols, _prov in K1_ROWS:
        if gen not in rows:
            errors.append(f"k1-heatmap: row {gen!r} not found in the litho-math table")
            continue
        want = rows[gen][1:4]
        for (label, lam, na), applies, w in zip(K1_COLUMNS, cols, want):
            got = k1_cell(lo, hi, lam, na)[2] if applies else "—"
            if got.replace(" ", "") != w.replace(" ", ""):
                errors.append(f"k1-heatmap: {gen!r} / {label}: figure prints {got!r}, the page table says {w!r}")
    return errors


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--check" in argv:
        errs = check()
        for e in errs:
            print("error:", e)
        print(f"make_node_figures --check: {len(errs)} error(s)")
        return 1 if errs else 0
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = {name: _gen(name, *draws) for name, draws in CHARTS.items()}
    jobs |= {"node-ladder": gen_node_ladder, "k1-heatmap": gen_k1_heatmap}
    for name, job in jobs.items():
        if not argv or any(a in name for a in argv):
            job()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
