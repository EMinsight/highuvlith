#!/usr/bin/env python3
"""Data charts and timelines for the History section of the highuvlith site (docs/history/).

Run from the repository root (standard library only):

    python docs/figures/history/make_history_figures.py                 # write every pair
    python docs/figures/history/make_history_figures.py --only era-ribbon
    python docs/figures/history/make_history_figures.py --table          # print the tool table
    python docs/figures/history/make_history_figures.py --table --write  # put it into the page

Every chart is written twice into ``docs/assets/images/history/`` (``<name>-light.svg`` and
``<name>-dark.svg``; transparent background) and registered as an ``AssetSpec`` with its
pages, alt and caption, so ``make_all.py --check`` verifies it like every other asset. They are
scripted SVG on the grid of ``plate.py``, so the nightly workflow regenerates them and compares bytes.

Data
----
The exposure-tool data set is ``litho_tools.csv`` next to this script, loaded once by
``history_data.py`` (shared with ``make_history_animation.py``): one row per tool
generation with year, vendor, model, wavelength, NA and the vendor-stated resolution, each
value traceable to the sources in ``history_data.SOURCES`` (S1–S41). ``k1`` is derived as
R·NA/λ and is an indicator, not a measured process value. ``--table`` prints the data set as
a column-0 GFM table (the block ``docs/history/tool-data.md`` pastes between its
``<!-- tool-table:start -->`` / ``<!-- tool-table:end -->`` markers).

Two charts are models, not data: ``proximity-gap`` plots the first-Fresnel-zone blur
√(λg), and ``psm-principle`` is a 1-D coherent scalar image of two openings. Neither is
an engine run, and their captions say so.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIGURES = HERE.parent
for _p in (str(FIGURES), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import plate as P  # noqa: E402
import registry  # noqa: E402
import svgkit as K  # noqa: E402

import history_data as hd  # noqa: E402

OUT = registry.IMAGES / "history"
GENERATOR = "docs/figures/history/make_history_figures.py"

UV, EUV = "brand:violet600", "brand:cyan700"  #: ultraviolet and extreme-ultraviolet light

# ---------------------------------------------------------------------------------------
# Alt texts and captions (the registry's canonical text; pages paste --catalog output)
# ---------------------------------------------------------------------------------------

RESOLUTION_ALT = ("Four stacked charts sharing a year axis from 1973 to 2027: exposure wavelength falling from 436 to "
                  "13.5 nm, numerical aperture rising to 1.35 in water, vendor-stated resolution falling from 1000 to "
                  "8 nm on a log scale, and the derived k1 falling from about 0.8 to 0.27 before EUV restarts near 0.5.")
RESOLUTION_CAPTION = (
    "<strong>Three levers, one dot per tool model.</strong> Squares are 193 nm water-immersion scanners, diamonds EUV "
    "systems, circles dry tools (open from 2007 on: newer models of older exposure technologies); the two Micrascan "
    "points near 250 nm used a filtered mercury-lamp band and the 157 nm point is the Micrascan VII prototype. "
    "k₁ = R·NA/λ from the vendor's stated resolution, which vendors define differently, so read the trend. "
    "<em>Reported values from litho_tools.csv, not simulated.</em>")

NA_ALT = ("Numerical aperture of each tool model against its year from 1973 to 2025: dry lenses climb from 0.17 to "
          "0.93, water immersion lifts the ceiling to 1.35 in 2007, EUV restarts at 0.25 to 0.33 and High-NA EUV "
          "reaches 0.55 in 2023.")
NA_CAPTION = ("<strong>Numerical aperture of the tool models in the data set.</strong> Dry NA climbed until it neared "
              "the physical limit of 1; water immersion moved the ceiling to 1.35; EUV started again at low NA with "
              "mirror optics. Open circles are dry tools introduced from 2007 on. "
              "<em>Reported values from litho_tools.csv, not simulated.</em>")

NA2000_ALT = ("Numerical aperture of each tool model from 1973 to 2000: the Micralign at 0.17, the GCA DSW 4800 stepper "
              "at 0.28, i-line steppers near 0.63 and the KrF and ArF scanners of 1995–2000 at 0.60 to 0.75, all under "
              "the limit of 1 for a dry lens.")
NA2000_CAPTION = ("<strong>NA through the projection era, 1973–2000.</strong> The same data as the full NA history, "
                  "cut at 2000: every step is a larger lens, from the Micralign's mirrors at 0.17 to 0.75 at the end of "
                  "the century. <em>Reported values from litho_tools.csv, not simulated.</em>")

K1_ALT = ("The derived process factor k1 for each tool model from 1981 to 2025: about 0.8 for g- and i-line steppers, "
          "falling below 0.5 with off-axis illumination and phase-shift masks around 1999, to 0.27 for NA 1.35 immersion "
          "scanners, and restarting near 0.5 with EUV in 2010.")
K1_CAPTION = ("<strong>k₁ = R·NA/λ, derived from each vendor's stated resolution.</strong> Vendors define "
              "resolution differently, so read the trend, not individual points: g/i-line steppers near 0.8, the "
              "resolution-enhancement decade taking it below 0.5, immersion just above the 0.25 floor, EUV restarting high. "
              "<em>Reported values from litho_tools.csv, not simulated.</em>")

LANES_ALT = ("Seven lanes, one per exposure technology, with a dot for each year a tool model was introduced: g-line 1978 "
             "to 1990, i-line 1984 to 2025, KrF 1988 to 2021, dry ArF 1998 to 2025, immersion ArF 2004 to 2023, EUV 2006 "
             "to 2024, High-NA EUV 2023 and 2025; dry models from 2007 on are amber.")
LANES_CAPTION = ("<strong>Old wavelengths never die.</strong> When each exposure technology received new tool models, "
                 "from the same data set: a sample of Nikon, Canon, ASML, GCA and Perkin-Elmer/SVG models, not a "
                 "catalogue, so a gap means only that no model from those years was included. "
                 "<em>Reported values from litho_tools.csv, not simulated.</em>")

PROXIMITY_ALT = ("Edge blur of proximity printing, the square root of wavelength times gap, against gap from 1 to "
                 "1000 micrometres for 436 nm light, 1 nm soft X-rays and 0.2 nm hard X-rays: about 3 micrometres for "
                 "g-line at a 20 micrometre gap and sub-micrometre blur for X-rays at tens of micrometres.")
PROXIMITY_CAPTION = ("<strong>The proximity trade-off, R ≈ √(λg).</strong> Sub-micrometre shadow printing at a "
                     "workable gap needs a wavelength near 1 nm — the reasoning behind proximity X-ray lithography, "
                     "and why LIGA can print through hundreds of micrometres of resist. The lines are the formula; the "
                     "marked points are one sourced X-ray example and the simulator's LIGA preset. "
                     "<em>Closed form; not the engine.</em>")

PSM_ALT = ("Two columns of three panels: for a binary mask and an alternating phase-shift mask, the mask amplitude, "
           "the field at the wafer and the intensity at the wafer for two openings; the binary openings merge into one "
           "bright peak, the phase-shifted openings leave a dark null between two peaks.")
PSM_CAPTION = ("<strong>Levenson's idea in one dimension.</strong> The same lens (coherent illumination, pupil cutoff "
               "0.4 per opening width) images two openings; with opposite phases the field must pass through zero "
               "between them, and intensity is the square of the field. A 1D scalar numpy model, not a highuvlith "
               "run: the engine treats an alternating PSM as binary. <em>Closed form; not the engine.</em>")

RIBBON_ALT = ("The seven history chapters as rows on one time axis from 1796 to 2027, broken before 1960: each chapter's "
              "years as a line with its dated events named beside it, from Senefelder's printing to High-NA EUV, and "
              "under it each exposure technology from its first to its last tool model in the data set.")
RIBBON_CAPTION = ("<strong>Nine exposure technologies, first to last tool model in the data set.</strong> Band ends are "
                  "sampling artefacts of an 86-tool sample, not retirement dates; the hatched contact/proximity band and "
                  "the events are dated in the chapters, and the 157 nm lane is dashed because no production "
                  "tool shipped. <em>Reported values from litho_tools.csv, not simulated.</em>")

PARALLEL_ALT = ("Nine timeline lanes from 1960 to 2025 for proximity X-ray, LIGA, electron-beam writing, electron "
                "projection, ion beams, multi-beam writers, nanoimprint, directed self-assembly and interference "
                "lithography, with dated first-report, milestone, abandoned and still-used markers and reference numbers.")
PARALLEL_CAPTION = ("<strong>Nine paths beside projection, 1960–2025.</strong> Filled dots are first reports, small "
                    "dots milestones, crossed rings an abandoned or shelved line, arrows a path still in use; every marker "
                    "carries its reference number from this chapter, and 'abandoned' appears only where a decision is "
                    "cited. <em>Reported values from the chapter's references, not simulated.</em>")


# ---------------------------------------------------------------------------------------
# Scatter charts of the tool data
# ---------------------------------------------------------------------------------------

DECADES = (1980, 1990, 2000, 2010, 2020)
WAVELENGTHS = ((13.5, "EUV"), (193, "ArF"), (248, "KrF"), (365, "i-line"), (436, "g-line"))

#: The phone twins of the tool charts. A phone shows them 336 px wide, so a unit is 0.8 px there as in the page column of
#: a desktop, and the sizes of ``plate`` (NOTE, BODY, HEAD) hold as they are.
TW, TX0, TX1 = 420, 4, 416


def class_colour(s: K.Svg, cls: str) -> str:
    return s.t["series"][hd.CLASSES[cls][0] - 1]


def plot_tools(ax: P.Axes, tools, value, r: float = 5.0, stamped: bool = False) -> None:
    """One mark per tool: shape and colour by optics class; dry tools from 2007 on open and behind the rest.

    ``stamped`` places the shapes of :func:`tool_stamps` instead of drawing each mark.
    """
    for later in (True, False):
        for t in tools:
            v = value(t)
            if v is None or t.later_dry is not later:
                continue
            shape = hd.CLASSES[t.optics][1]
            if stamped:
                ax.s.add(f'<use href="#{shape}{"h" if later else ""}" x="{K.fmt(ax.px(t.year))}" y="{K.fmt(ax.py(v))}"/>')
            else:
                ax.mark(t.year, v, class_colour(ax.s, t.optics), shape, r=r, hollow=later)


def tool_stamps(s: K.Svg, r: float) -> None:
    """The marks as shapes to place by reference: some 300 of them drawn one by one take a phone twin over its size cap."""
    first = len(s.parts)
    for cls, (_slot, shape, _label) in hd.CLASSES.items():
        for hollow in (False, True) if cls == "dry" else (False,):
            with s.group(id=shape + ("h" if hollow else "")):
                P.mark(s, 0, 0, class_colour(s, cls), shape, r=r, hollow=hollow)
    s.defs += [part.strip() for part in s.parts[first:]]
    del s.parts[first:]


def class_items(s: K.Svg) -> list[tuple[str, str, str]]:
    """The four entries of the key: dry, dry from 2007 on, immersion, EUV."""
    kinds = {"o": "dot", "s": "square", "D": "diamond"}
    items = []
    for cls, (_slot, shape, label) in hd.CLASSES.items():
        items.append((kinds[shape], class_colour(s, cls), label))
        if cls == "dry":
            items.append((kinds[shape] + "-open", class_colour(s, cls), hd.LATER_DRY_LABEL))
    return items


def class_key(s: K.Svg, y: float) -> None:
    P.key(s, P.X0, y, class_items(s))


def year_axis(ax: P.Axes, *, grid: bool = True) -> None:
    lo, hi = ax.xlim
    yb = ax.y + ax.h
    for yr in range(math.ceil(lo / 5) * 5, int(hi) + 1, 5):
        if yr % 10:
            ax.s.line(ax.px(yr), yb, ax.px(yr), yb + 4, "axis", 1.0)
    ax.xaxis([y for y in DECADES if lo <= y <= hi], grid=grid)


def draw_resolution_story(theme: str) -> str:
    s = K.Svg(P.W, 1000, theme, "Three levers of resolution, 1973 to 2025", RESOLUTION_ALT, generator=GENERATOR)
    tools = hd.load_tools()
    class_key(s, 20)
    x, w = 104, 836
    span = (1971.5, 2026.5)

    def panel(y: float, h: float, title: str, note: str, ylim, log=""):
        P.opening(s, title, note, y - 18)
        return P.Axes(s, x, y, w, h, span, ylim, log)

    ax = panel(84, 162, "1  Shorter wavelength", "λ in nm", (0, 460))
    ax.ygrid([nm for nm, _name in WAVELENGTHS], [f"{name} {nm:g}" for nm, name in WAVELENGTHS])
    year_axis(ax)
    plot_tools(ax, tools, lambda t: t.wavelength_nm)
    ax.note(2003, 157, "F₂ 157, prototype", -12, 10, anchor="end")

    ax = panel(330, 176, "2  Larger numerical aperture", "NA", (0, 1.7))
    ax.ygrid([0, 0.5, 1.0], ["0", "0.5", "1.0"])
    year_axis(ax)
    ax.refline(1.0, "NA = 1: dry-lens limit")
    ax.refline(1.44, "water at 193 nm, n ≈ 1.44")
    plot_tools(ax, tools, lambda t: t.na)

    ax = panel(590, 190, "3  Finer resolution", "vendor-stated R in nm, log scale", (6.3, 1500), "y")
    ax.ygrid([8, 13, 38, 100, 250, 500, 1000])
    year_axis(ax)
    plot_tools(ax, tools, lambda t: t.resolution_nm)

    ax = panel(864, 176, "4  Smaller process factor", "k₁ = R·NA/λ, derived from panels 1 to 3", (0.15, 0.9))
    ax.ygrid([0.4, 0.6, 0.8])
    year_axis(ax)
    ax.refline(0.25, "k₁ = 0.25: single-exposure limit for dense lines", above=False)
    plot_tools(ax, tools, lambda t: t.k1)
    ax.xtitle("Year of introduction or first shipment")
    s.h = 864 + 176 + 56
    return s.render()


def draw_resolution_story_narrow(theme: str) -> str:
    """The phone twin: the same four panels, the key in two rows and each wavelength named on its line."""
    s = K.Svg(TW, 1100, theme, "Three levers of resolution, 1973 to 2025", RESOLUTION_ALT, generator=GENERATOR)
    tools = hd.load_tools()
    for i, item in enumerate(class_items(s)):
        P.key(s, (TX0, 184)[i % 2], 16 + 24 * (i // 2), [item])
    tool_stamps(s, 4.4)
    x = 48
    top = 54.0

    def panel(h: float, title: str, note: str, ylim, log="") -> P.Axes:
        """The next panel: hairline, title and unit, then room for the plot and its years."""
        nonlocal top
        P.heading(s, TX0, top + P.TOP, title, w=TX1 - TX0)
        s.text(TX1, top + P.TOP, note, size=P.NOTE, anchor="end", color="muted")
        ax = P.Axes(s, x, top + 48, TX1 - x, h, (1971.5, 2026.5), ylim, log)
        top += h + 86
        return ax

    ax = panel(186, "1  Shorter wavelength", "λ in nm", (0, 500))
    ax.ygrid([nm for nm, _name in WAVELENGTHS])
    year_axis(ax)
    for nm, name in WAVELENGTHS:
        s.text(x + 4, ax.py(nm) - 6, name, size=P.NOTE, anchor="start", color="ink2")
    plot_tools(ax, tools, lambda t: t.wavelength_nm, stamped=True)
    ax.note(2003, 157, "F₂ 157, prototype", -10, 9, anchor="end")

    ax = panel(172, "2  Larger numerical aperture", "NA", (0, 1.7))
    ax.ygrid([0, 0.5, 1.0], ["0", "0.5", "1.0"])
    year_axis(ax)
    ax.refline(1.0, "NA = 1: dry-lens limit")
    ax.refline(1.44, "water at 193 nm, n ≈ 1.44")
    plot_tools(ax, tools, lambda t: t.na, stamped=True)

    ax = panel(184, "3  Finer resolution", "vendor-stated R in nm, log scale", (6.3, 1500), "y")
    ax.ygrid([8, 13, 38, 100, 250, 1000])
    year_axis(ax)
    plot_tools(ax, tools, lambda t: t.resolution_nm, stamped=True)

    ax = panel(172, "4  Smaller process factor", "k₁ = R·NA/λ, derived", (0.12, 0.9))
    ax.ygrid([0.4, 0.6, 0.8])
    year_axis(ax)
    ax.refline(0.25, "k₁ = 0.25: single-exposure limit for dense lines", above=False)
    plot_tools(ax, tools, lambda t: t.k1, stamped=True)
    ax.xtitle("Year of introduction or first shipment")
    s.h = ax.y + ax.h + 56
    return s.render()


def draw_na(theme: str) -> str:
    s = K.Svg(P.W, 470, theme, "Numerical aperture by year of introduction", NA_ALT, generator=GENERATOR)
    ax = P.Axes(s, 52, 84, 888, 330, (1971.5, 2026.5), (0, 1.55))
    P.opening(s, "Numerical aperture NA")
    class_key(s, 58)
    ax.ygrid([0, 0.5, 1.0], ["0", "0.5", "1.0"])
    year_axis(ax, grid=False)
    ax.refline(1.0, "NA = 1: dry-lens limit")
    ax.refline(1.44, "water at 193 nm, n ≈ 1.44")
    plot_tools(ax, hd.load_tools(), lambda t: t.na, r=5.5)
    ax.note(1973, 0.167, "Micralign 1:1 scanner, 0.167", 13, 0)
    ax.note(1978, 0.28, "GCA DSW 4800 stepper, 0.28", -6, -74)
    ax.note(1995, 0.60, "Nikon NSR-S201A scanner, 0.60", 6, -54, anchor="end")
    ax.note(2005, 1.07, "Nikon NSR-S609B, first NA > 1: 1.07", -13, -3, anchor="end")
    ax.note(2007, 1.35, "ASML XT:1900i, 1.35", 5, 22)
    ax.note(2013, 0.33, "NXE:3300B, 0.33", 0, -20, anchor="middle")
    ax.note(2023, 0.55, "EXE:5000, 0.55", 0, -21, anchor="middle")
    ax.xtitle("Year of introduction or first shipment")
    s.h = 468
    return s.render()


def draw_na_to_2000(theme: str) -> str:
    s = K.Svg(P.W, 420, theme, "Numerical aperture through the projection era", NA2000_ALT, generator=GENERATOR)
    ax = P.Axes(s, 52, 48, 888, 310, (1971.5, 2001.5), (0, 1.1))
    P.opening(s, "Numerical aperture NA", "one dot per tool model, all dry")
    ax.ygrid([0, 0.5, 1.0], ["0", "0.5", "1.0"])
    year_axis(ax, grid=False)
    ax.refline(1.0, "NA = 1: dry-lens limit")
    plot_tools(ax, [t for t in hd.load_tools() if t.year <= 2000], lambda t: t.na, r=5.5)
    ax.note(1973, 0.167, "Micralign 1:1 mirror scanner, 0.167", 14, 0)
    ax.note(1978, 0.28, "GCA DSW 4800 stepper, 0.28", -6, -74)
    ax.note(1990, 0.35, "Micrascan I, 0.35", 14, 1)
    ax.note(1994, 0.63, "Nikon NSR-2205i11D i-line, 0.63", -14, 0, anchor="end")
    ax.note(1995, 0.60, "NSR-S201A KrF scanner, 0.60", 0, 106, anchor="middle")
    ax.note(1998, 0.68, "NSR-S203B, S204B, 0.68", -14, -6, anchor="end")
    ax.note(2000, 0.75, "NSR-S205C, 0.75", 8, -20, anchor="end")
    ax.xtitle("Year of introduction or first shipment")
    s.h = 412
    return s.render()


def draw_k1(theme: str) -> str:
    s = K.Svg(P.W, 450, theme, "The process factor k1 by year of introduction", K1_ALT, generator=GENERATOR)
    ax = P.Axes(s, 52, 84, 888, 310, (1976.5, 2026.5), (0.15, 0.9))
    P.opening(s, "Process factor k₁ = R·NA/λ", "from each vendor’s stated resolution R")
    class_key(s, 58)
    ax.ygrid([0.4, 0.6, 0.8])
    year_axis(ax, grid=False)
    ax.refline(0.25, "k₁ = 0.25: single-exposure limit for dense line/space", above=False)
    plot_tools(ax, hd.load_tools(), lambda t: t.k1, r=5.5)
    ax.note(1988, 0.847, "g/i-line steppers: k₁ ≈ 0.8", 15, 0)
    ax.note(1999, 0.388, ["off-axis illumination, phase-shift", "masks and OPC take k₁ below 0.5"], -16, 14, anchor="end", line=False)
    ax.note(2013, 0.538, "EUV restarts near k₁ ≈ 0.5", -14, -1, anchor="end")
    ax.note(2014, 0.25, "immersion at NA 1.35: k₁ ≈ 0.27", 0, 0.65 * P.NOTE + 3, anchor="middle", line=False)  # on the limit's own label row
    ax.xtitle("Year of introduction or first shipment")
    s.h = 448
    return s.render()


def draw_lanes(theme: str) -> str:
    """The lanes of ``history_data.LANES``; the models that keep an older wavelength going are the point, so they are amber."""
    s = K.Svg(P.W, 380, theme, "New tool models by exposure technology", LANES_ALT, generator=GENERATOR)
    tools = hd.load_tools()
    xa, xb, y0, h = 312, 806, 66, 38
    lo, hi = 1977, 2026

    def x(yr: float) -> float:
        return xa + (yr - lo) / (hi - lo) * (xb - xa)

    yb = y0 + h * len(hd.LANES)
    s.text(P.X1, 30, "first to latest", size=P.NOTE, anchor="end", color="muted")
    for yr in DECADES:
        s.line(x(yr), 42, x(yr), yb, "grid", 1.0)
        s.text(x(yr), 30, str(yr), size=P.NOTE, color="muted")
    for i, (name, detail, test) in enumerate(hd.LANES):
        y = y0 + h * (i + 0.5)
        P.rule(s, y0 + h * i)
        sel = [t for t in tools if test(t)]
        years = hd.lane_years(tools, test)
        later = {t.year for t in sel if t.later_dry}
        s.text(P.X0, y + 5.5, name, size=P.BODY, anchor="start", weight=600)
        s.text(P.X0 + 124, y + 5.5, detail, size=P.NOTE, anchor="start", color="ink2")
        s.line(x(years[0]), y, x(years[-1]), y, "axis", 2.0)
        for yr in years:
            P.mark(s, x(yr), y, "accent" if yr in later else "ink2", r=5.0)
        s.text(P.X1, y + 5.5, f"{years[0]}–{years[-1]}", size=P.NOTE, anchor="end", color="ink2")
    P.rule(s, yb)
    P.key(s, P.X0, yb + 34, [("dot", "ink2", "a year with a new tool model in the data set"),
                             ("dot", "accent", "the same from 2007 on, for a dry tool: an older wavelength kept going")])
    s.h = yb + 44
    return s.render()


def draw_lanes_narrow(theme: str) -> str:
    """The phone twin: each technology's name and years above its lane, which has the whole width."""
    s = K.Svg(TW, 540, theme, "New tool models by exposure technology", LANES_ALT, generator=GENERATOR)
    tools = hd.load_tools()
    y0, h = 26, 58
    lo, hi = 1977, 2026

    def x(yr: float) -> float:
        return TX0 + 4 + (yr - lo) / (hi - lo) * (TX1 - TX0 - 8)

    yb = y0 + h * len(hd.LANES)
    s.text(TX1, 16, "first to latest", size=P.NOTE, anchor="end", color="muted")
    for i, (name, detail, test) in enumerate(hd.LANES):
        top = y0 + h * i
        y = top + 43
        P.rule(s, top, TX0, TX1)
        years = hd.lane_years(tools, test)
        later = {t.year for t in tools if test(t) and t.later_dry}
        s.text(TX0, top + 23, name, size=P.BODY, anchor="start", weight=600)
        s.text(TX0 + 130, top + 23, detail, size=P.NOTE, anchor="start", color="ink2")
        s.text(TX1, top + 23, f"{years[0]}–{years[-1]}", size=P.NOTE, anchor="end", color="ink2")
        for yr in DECADES:
            s.line(x(yr), y - 9, x(yr), y + 9, "grid", 1.0)
        s.line(x(years[0]), y, x(years[-1]), y, "axis", 2.0)
        for yr in years:
            P.mark(s, x(yr), y, "accent" if yr in later else "ink2", r=4.4)
    P.rule(s, yb, TX0, TX1, "axis")
    for yr in DECADES:
        s.line(x(yr), yb, x(yr), yb + 5, "axis", 1.0)
        s.text(x(yr), yb + 7 + P.NOTE, str(yr), size=P.NOTE, color="muted")
    ky = yb + 56
    P.key(s, TX0, ky, [("dot", "ink2", "a year with a new tool model in the data set")])
    P.key(s, TX0, ky + 24, [("dot", "accent", "the same from 2007 on, for a dry tool:")])
    s.text(TX0 + 18, ky + 44, "an older wavelength kept going", size=P.NOTE, anchor="start", color="ink2")
    s.h = ky + 52
    return s.render()


# ---------------------------------------------------------------------------------------
# Two closed forms
# ---------------------------------------------------------------------------------------


def draw_proximity(theme: str) -> str:
    """First-Fresnel-zone blur √(λg) for three wavelengths (a closed form, not an engine run).

    Marked points: 100 nm features at a 15 µm gap with ~1 nm X-rays (H. I. Smith and
    M. L. Schattenburg, IBM J. Res. Dev. 37, 319 (1993)); the 100 µm gap of highuvlith's
    LIGA preset (DeepXrayConfig::pmma_default); an illustrative 20 µm g-line gap.
    """
    s = K.Svg(P.W, 430, theme, "Edge blur of proximity printing against the gap", PROXIMITY_ALT, generator=GENERATOR)
    ax = P.Axes(s, 60, 50, 660, 320, (1, 1000), (0.008, 40), "xy")
    P.opening(s, "Edge blur √(λg), µm")
    ax.ygrid([0.01, 0.1, 1, 10])
    ax.xaxis([1, 10, 100, 1000], grid=True)
    ax.xtitle("Gap g between mask and resist, µm")
    cases = [  # wavelength µm, slot, name, detail, offset of these two; the marked gap µm, its note and the note's offset
        (0.436, 0, "g-line lamp, 436 nm", "contact and proximity aligners", 1, 20.0, ["20 µm gap: about 3 µm"], (12, 22)),
        (0.001, 1, "soft X-ray, 1 nm", "proximity X-ray lithography", -13, 15.0,
         ["100 nm features at a 15 µm gap", "(Smith & Schattenburg, 1993)"], (-10, -44)),
        (0.0002, 2, "hard X-ray, 0.2 nm ≈ 6 keV", "LIGA", 7, 100.0, ["100 µm gap of", "highuvlith’s LIGA preset"], (14, 26)),
    ]
    for lam, slot, name, detail, off, gap, note, (dx, dy) in cases:
        col = s.t["series"][slot]
        ax.curve([(1, math.sqrt(lam)), (1000, math.sqrt(lam * 1000))], col)
        ye = ax.py(math.sqrt(lam * 1000)) + off
        s.text(ax.x + ax.w + 12, ye, name, size=P.BODY, anchor="start", weight=600)
        s.text(ax.x + ax.w + 12, ye + 18, detail, size=P.NOTE, anchor="start", color="ink2")
        ax.mark(gap, math.sqrt(lam * gap), col, r=5.5)
        ax.note(gap, math.sqrt(lam * gap), note, dx, dy, anchor="end" if dx < 0 else "start", line=False)
    s.h = 426
    return s.render()


PSM_WIDTH, PSM_SPACING, PSM_CUTOFF = 1.0, 2.0, 0.4  #: opening width, centre spacing, pupil cutoff NA/λ (opening widths)


def psm_field(x: float, phase: int, n: int = 400) -> float:
    """Coherent image field at ``x`` of two openings, the right one multiplied by ``phase`` (±1): the inverse Fourier
    integral of the mask spectrum over the pupil |f| ≤ PSM_CUTOFF, by the midpoint rule."""
    df = PSM_CUTOFF / n
    total = 0.0
    for i in range(n):
        f = (i + 0.5) * df
        envelope = math.sin(math.pi * f * PSM_WIDTH) / (math.pi * f)  # spectrum of one opening
        left = math.cos(2 * math.pi * f * (x + PSM_SPACING / 2))
        right = math.cos(2 * math.pi * f * (x - PSM_SPACING / 2))
        total += envelope * (left + phase * right)
    return 2 * total * df


def draw_psm(theme: str) -> str:
    """Binary against alternating phase-shift mask, 1-D coherent scalar imaging (a closed form)."""
    s = K.Svg(P.W, 520, theme, "A binary and an alternating phase-shift mask", PSM_ALT, generator=GENERATOR)
    col_x, col_w = (200, 588), 348
    xs = [-3.2 + 6.4 * i / 128 for i in range(129)]
    rows = [(66, 100, "Mask amplitude", (-1.25, 1.25), [-1, 0, 1]), (204, 100, "Field at the wafer", (-1.25, 1.25), [-1, 0, 1]),
            (342, 100, "Intensity at the wafer", (0, 1.0), [0, 1])]
    d, w = PSM_SPACING / 2, PSM_WIDTH / 2
    for x0, title, phase in ((col_x[0], "Binary mask", 1), (col_x[1], "Alternating phase-shift mask", -1)):
        P.heading(s, x0, P.TOP, title, w=col_w)
        fields = [psm_field(x, phase) for x in xs]
        mask = [(-3.2, 0), (-d - w, 0), (-d - w, 1), (-d + w, 1), (-d + w, 0), (d - w, 0), (d - w, phase), (d + w, phase), (d + w, 0), (3.2, 0)]
        for (y, h, _name, ylim, ticks), pts in zip(rows, (mask, list(zip(xs, fields)), [(x, f * f) for x, f in zip(xs, fields)])):
            ax = P.Axes(s, x0, y, col_w, h, (-3.2, 3.2), ylim)
            ax.ygrid(ticks, [str(t).replace("-", "−") for t in ticks], base=False)
            s.line(x0, ax.py(0), x0 + col_w, ax.py(0), "axis", 1.2)
            light = ylim[0] == 0
            if light:
                s.polyline([(ax.px(-3.2), ax.py(0))] + [(ax.px(a), ax.py(b)) for a, b in pts] + [(ax.px(3.2), ax.py(0))], "none", 0,
                           fill=s.tint("blue", 0.22), close=True)
            ax.curve(pts, "ink2" if pts is mask else "blue")
            if pts is mask and phase < 0:
                s.text(ax.px(-d), ax.py(0) + 18, "0°", size=P.NOTE, color="ink2")
                s.text(ax.px(d), ax.py(0) - 9, "180°", size=P.NOTE, color="ink2")
            if light:
                ax.xaxis([-2, 0, 2], ["−2", "0", "2"])
                mid = fields[64] ** 2
                ax.mark(0, mid, "accent", r=5)
                s.text(ax.px(0), ax.py(0.8), "openings merge" if phase > 0 else "dark null", size=P.BODY, color="ink", weight=600)
                s.leader(ax.px(0), ax.py(0.8) + 7, ax.px(0), ax.py(mid) - 8, dot=False)
    for y, h, name, _ylim, _ticks in rows:
        s.text(P.X0, y + h / 2 + 5, name, size=P.BODY, anchor="start", weight=600)
    s.text(col_x[0], 494, "Position in opening widths", size=P.NOTE, anchor="start", color="ink2")
    s.h = 504
    return s.render()


# ---------------------------------------------------------------------------------------
# The era plate: seven chapters, their events and their tools on one axis
# ---------------------------------------------------------------------------------------

#: Exposure technologies: name, light (None: no lens, lamp of the 1960s–70s), the tools of the data set it covers or a fixed
#: (first, last) span dated in the chapter, and how the band is drawn.
LANES = {
    "contact": ("Contact / proximity", None, (1960, 1975), "hatched"),
    "micralign": ("Micralign 1:1 scanning", UV, lambda t: t.model == "Micralign", "solid"),
    "steppers": ("g / i-line steppers", UV, lambda t: t.wavelength_nm in (436, 365), "solid"),
    "krf": ("KrF 248 nm", UV, lambda t: t.wavelength_nm in (248, 250), "solid"),
    "arf": ("ArF dry 193 nm", UV, lambda t: t.wavelength_nm == 193 and t.optics == "dry", "solid"),
    "f2": ("F₂ 157 nm (prototype only)", UV, lambda t: t.wavelength_nm == 157, "dashed"),
    "193i": ("ArF immersion 193 nm", UV, lambda t: t.optics == "immersion", "solid"),
    "euv": ("EUV 13.5 nm, NA 0.25–0.33", EUV, lambda t: t.optics == "euv" and t.na is not None and t.na < 0.5, "solid"),
    "high-na": ("High-NA EUV, NA 0.55", EUV, lambda t: t.optics == "euv" and t.na is not None and t.na >= 0.5, "solid"),
}

#: The chapters with the years their leads state, each with rows of (technology or None, event or None); an event is
#: (first year, last year, what happened), dated in the chapter.
CHAPTERS = [
    ("From stone to silicon", 1796, 1973, [
        (None, (1796, 1796, "Senefelder: lithographic printing")),
        (None, (1827, 1827, "Niépce: light-hardened bitumen image")),
        ("contact", (1955, 1960, "resist on oxide, planar process and IC"))]),
    ("The projection era", 1973, 2001, [
        ("micralign", (1973, 1973, "Micralign scanning projection")),
        ("steppers", (1978, 1978, "GCA DSW 4800 wafer stepper")),
        (None, (1990, 1997, "step-and-scan"))]),
    ("Excimer lasers & deep UV", 1982, 2004, [
        ("krf", (1982, 1988, "excimers, CA resists, first KrF stepper")),
        ("arf", (1998, 1999, "first ArF scanners"))]),
    ("The 157 nm detour", 1997, 2004, [("f2", (2003, 2004, "157 nm abandoned"))]),
    ("Immersion & multipatterning", 2003, 2023, [("193i", (2004, 2007, "immersion → NA 1.35"))]),
    ("The road to EUV", 1986, 2025, [
        ("euv", (2006, 2013, "EUV demo tools")),
        (None, (2018, 2019, "EUV in volume")),
        ("high-na", (2023, 2025, "High-NA EUV"))]),
    ("Parallel paths", 1960, 2025, []),
]


def span_label(a: int, b: int) -> str:
    """``1978``, ``1982–88`` or ``1796–1973``."""
    if a == b:
        return str(a)
    return f"{a}–{b % 100:02d}" if a // 100 == b // 100 else f"{a}–{b}"


class BrokenAxis:
    """x(year) in two linear pieces, 1796–1830 from ``x0`` to ``xb`` and 1950–2027 from ``xb + gap`` to ``x1``."""

    OLD, NEW = (1796, 1830), (1950, 2027)

    def __init__(self, x0: float, xb: float, gap: float, x1: float):
        self.x0, self.xb, self.gap, self.x1 = x0, xb, gap, x1

    def x(self, year: float) -> float:
        (a, b), x0, x1 = (self.OLD, self.x0, self.xb) if year <= self.OLD[1] else (self.NEW, self.xb + self.gap, self.x1)
        return x0 + (year - a) / (b - a) * (x1 - x0)


def _axis_break(s: K.Svg, ax: BrokenAxis, y: float) -> None:
    xm = ax.xb + ax.gap / 2
    s.line(xm - 3, y, xm + 3, y, "surface", 4)
    for dx in (-3, 3):
        s.line(xm + dx - 2.5, y + 5, xm + dx + 2.5, y - 5, "accent", 1.3)


def _chapter_line(s: K.Svg, ax: BrokenAxis, y: float, a: int, b: int, rows) -> None:
    """A chapter's years as an amber line, its dated events as the thick parts of it."""
    s.line(ax.x(a), y, ax.x(b), y, "accent", 1.6)
    for _lane, (ea, eb, _text) in (r for r in rows if r[1]):
        if ax.x(eb) - ax.x(ea) < 4:
            s.circle((ax.x(ea) + ax.x(eb)) / 2, y, 4.2, fill="accent", stroke="surface", sw=1.5)
        else:
            s.line(ax.x(ea) + 2, y, ax.x(eb) - 2, y, "accent", 6.0)
    if a <= ax.OLD[1]:
        _axis_break(s, ax, y)


def _tool_band(s: K.Svg, ax: BrokenAxis, y: float, lane, tools, h: float = 10) -> None:
    """A technology from its first to its last tool model, with a tick for every year that brought one."""
    _name, light, test, style = lane
    years = [] if isinstance(test, tuple) else hd.lane_years(tools, test)
    a, b = (test if isinstance(test, tuple) else (years[0], years[-1]))
    xa, xb = ax.x(a), ax.x(b)
    if style == "hatched":
        s.rect(xa, y - h / 2, xb - xa, h, fill=s.hatch(f"h{int(y)}", s.c("muted"), 5, 1.1), stroke="muted", sw=0.9, rx=2)
    elif style == "dashed":
        s.rect(xa - 7, y - h / 2, xb - xa + 14, h, fill="none", stroke=light, sw=1.1, rx=2, dash="3 2.5")
    else:
        s.rect(xa - 3, y - h / 2, xb - xa + 6, h, fill=s.tint(light, 0.30), stroke="none", rx=2)
    for yr in years:
        s.line(ax.x(yr), y - h / 2 + 1.5, ax.x(yr), y + h / 2 - 1.5, light, 2.0)


RIBBON_KEY = {"chapter": "chapter years and dated events", "tools": "tools in the data set, a tick per year with a new model",
              "text": "dated in the text"}


def _ribbon_key(s: K.Svg, kind: str, x: float, y: float, size: float) -> None:
    """One entry of the ribbon's key: a sample 40 units wide and its words."""
    ym = y - size / 3
    if kind == "chapter":
        s.line(x, ym, x + 40, ym, "accent", 1.6)
        s.line(x + 20, ym, x + 32, ym, "accent", 6.0)
        s.circle(x + 9, ym, 4.2, fill="accent", stroke="surface", sw=1.5)
    elif kind == "tools":
        s.rect(x, ym - 5, 40, 10, fill=s.tint(UV, 0.30), stroke="none", rx=2)
        for dx in (4, 14, 20, 34):
            s.line(x + dx, ym - 3.5, x + dx, ym + 3.5, UV, 2.0)
    else:
        s.rect(x, ym - 5, 40, 10, fill=s.hatch("hkey", s.c("muted"), 5, 1.1), stroke="muted", sw=0.9, rx=2)
    s.text(x + 50, y, RIBBON_KEY[kind], size=size, anchor="start", color="ink2")


def draw_era_ribbon(theme: str) -> str:
    """Rows of name, time and dated event: nothing is labelled anywhere but in its own column."""
    s = K.Svg(P.W, 600, theme, "The whole arc on one timeline", RIBBON_ALT, generator=GENERATOR)
    tools = hd.load_tools()
    ax = BrokenAxis(238, 262, 16, 574)
    xe, xt = 602, 675  # the event column: years, then text
    head, row_c, row_t, gap = 20, 30, 24, 14
    y = head + 16
    bottom = y + sum(gap + row_c + row_t * len(rows) for *_x, rows in CHAPTERS)
    s.text(ax.x(1796), head, "1796", size=P.NOTE, anchor="middle", color="muted")
    for yr in range(1970, 2030, 10):
        s.line(ax.x(yr), y, ax.x(yr), bottom, "grid", 1.0)
        if yr % 20 == 0:
            s.text(ax.x(yr), head, str(yr), size=P.NOTE, color="muted")
    for name, a, b, rows in CHAPTERS:
        P.rule(s, y)
        yc = y + gap / 2 + row_c / 2
        s.text(P.X0, yc + 5.5, name, size=P.BODY, anchor="start", weight=600)
        _chapter_line(s, ax, yc, a, b, rows)
        s.text(xe, yc + 5.5, f"{a}–{b}", size=P.NOTE, anchor="start", weight=600, color="ink")
        yr = yc + row_c / 2
        for lane, event in rows:
            ym = yr + row_t / 2
            if lane:
                s.text(P.X0, ym + 5, LANES[lane][0], size=P.NOTE, anchor="start", color="ink2")
                _tool_band(s, ax, ym, LANES[lane], tools)
            if event:
                s.text(xe, ym + 5, span_label(event[0], event[1]), size=P.NOTE, anchor="start", color="muted")
                s.text(xt, ym + 5, event[2], size=P.NOTE, anchor="start", color="ink2")
            yr += row_t
        y += gap + row_c + row_t * len(rows)
    P.rule(s, y)
    ky = y + 30
    for kind, x in (("chapter", P.X0), ("tools", 338), ("text", 780)):
        _ribbon_key(s, kind, x, ky, P.NOTE)
    s.h = ky + 10
    return s.render()


def draw_era_ribbon_narrow(theme: str) -> str:
    """The phone twin: the same rows, each name above its band and each event on a line of its own."""
    s = K.Svg(P.NW, 1000, theme, "The whole arc on one timeline", RIBBON_ALT, generator=GENERATOR)
    tools = hd.load_tools()
    ax = BrokenAxis(P.NX0 + 6, 48, 20, P.NX1 - 8)
    f = P.NNOTE
    s.text(P.NX0, 22, "1796", size=f, anchor="start", color="muted")
    for yr in (1960, 1980, 2000, 2020):
        s.text(ax.x(yr), 22, str(yr), size=f, color="muted")
    y = 36.0
    for name, a, b, rows in CHAPTERS:
        P.rule(s, y, P.NX0, P.NX1)
        s.text(P.NX0, y + 30, name, size=P.NHEAD, anchor="start", weight=600)
        s.text(P.NX1, y + 30, f"{a}–{b}", size=f, anchor="end", color="ink2")
        y += 50
        _chapter_line(s, ax, y, a, b, rows)
        y += 10
        for lane, event in rows:
            if event:
                y += 27
                s.text(P.NX0, y, span_label(event[0], event[1]), size=f, anchor="start", color="muted")
                s.text(P.NX0 + 84, y, event[2], size=f, anchor="start", color="ink2")
        for lane, _event in rows:
            if lane:
                y += 32
                s.text(P.NX0, y, LANES[lane][0], size=P.NBODY, anchor="start", color="ink")
                y += 16
                _tool_band(s, ax, y, LANES[lane], tools, h=12)
                y += 4
        y += 18
    P.rule(s, y, P.NX0, P.NX1)
    for kind in RIBBON_KEY:
        y += 30
        _ribbon_key(s, kind, P.NX0, y, f)
    s.h = y + 8
    return s.render()


# ---------------------------------------------------------------------------------------
# The paths beside projection, with reference numbers
# ---------------------------------------------------------------------------------------

#: The lanes in order, each with its dated events: (year, kind, what happened, reference numbers of
#: docs/history/parallel-paths.md). ``kind`` is ``first``, ``note``, ``end`` (abandoned or shelved), ``end?`` (the same, the date
#: not cited exactly) or ``alive`` (still in use, drawn as the arrow at the right end).
PATHS: list[tuple[str, list[tuple[int, str, str, str]]]] = [
    ("Proximity X-ray", [
        (1972, "first", "Spears & Smith, soft X-rays", "2"),
        (1980, "note", "IBM synchrotron programme", "4"),
        (1991, "note", "Helios ring, IBM", "4"),
        (1998, "note", "SEMATECH narrows NGL", "6"),
        (2000, "end?", "never mainstream", "40")]),
    ("LIGA", [
        (1982, "first", "Becker, Ehrfeld: X-ray + plating", "7"),
        (1986, "note", "the LIGA process", "8"),
        (2025, "alive", "KIT beamlines (KARA)", "9")]),
    ("Electron-beam writing", [
        (1960, "first", "Möllenstedt micro-writer", "10"),
        (1968, "note", "PMMA", "11"),
        (1975, "note", "EBES", "12"),
        (1978, "note", "VSB", "13"),
        (2025, "alive", "mask writing", "1, 13")]),
    ("Electron projection", [
        (1990, "first", "SCALPEL", "15"),
        (1999, "note", "PREVAIL; eLITH", "16, 17"),
        (2000, "note", "eLITH closed", "17, 44"),
        (2005, "end", "Nikon stops EPL", "17")]),
    ("Ion beams", [
        (1987, "first", "FIB mask repair", "26"),
        (1998, "note", "IPL (MEDEA)", "25"),
        (2001, "end?", "IPL ends; IMS pivots", "20, 25"),
        (2006, "note", "He-ion microscope", "27"),
        (2025, "alive", "FIB repair, edit", "26")]),
    ("Multi-beam writers", [
        (2000, "first", "MAPPER", "18"),
        (2016, "note", "IMS alpha (2014), MBMW-101", "20, 22"),
        (2018, "end", "MAPPER bankrupt", "19"),
        (2025, "alive", "IMS mask writers", "21, 23")]),
    ("Nanoimprint", [
        (1995, "first", "Chou, sub-25 nm", "29, 30"),
        (1999, "note", "SFIL", "31"),
        (2014, "note", "Canon + MII", "32"),
        (2017, "note", "NAND-fab tool", "45"),
        (2023, "note", "launch; volume not confirmed", "33, 34"),
        (2025, "alive", "", "33, 34")]),  # no label of its own: the launch entry carries the references
    ("Directed self-assembly", [
        (2001, "first", "graphoepitaxy", "36"),
        (2003, "note", "chemo-epitaxy", "37"),
        (2018, "end", "shelved", "38, 39"),
        (2023, "alive", "returning (EUV)", "39")]),
    ("Interference / Talbot", [
        (1996, "first", "achromatic IL", "41"),
        (2011, "note", "DTL", "43"),
        (2025, "alive", "research use", "43")]),
]


def _path_mark(s: K.Svg, x: float, y: float, kind: str, colour: str, k: float = 1.0) -> None:
    if kind == "first":
        s.circle(x, y, 5.5 * k, fill=colour, stroke="surface", sw=1.5)
    elif kind == "note":
        s.circle(x, y, 3.4 * k, fill=colour, stroke="surface", sw=1.2)
    else:
        s.circle(x, y, 6 * k, fill="surface", stroke="ink", sw=1.7, dash="3 2.2" if kind == "end?" else None)
        a = 2.6 * k
        s.line(x - a, y - a, x + a, y + a, "ink", 1.5)
        s.line(x - a, y + a, x + a, y - a, "ink", 1.5)


def _path_track(s: K.Svg, x, y: float, events, x_end: float, k: float = 1.0) -> None:
    """A lane's line and marks: amber and open-ended where the path is still in use, grey where it stopped."""
    alive = any(kind == "alive" for _y, kind, _t, _r in events)
    colour = "accent" if alive else "muted"
    s.line(x(events[0][0]), y, x_end if alive else x(events[-1][0]), y, colour, 2.2 * k, arrow="end" if alive else None)
    for year, kind, _text, _refs in events:
        if kind != "alive":
            _path_mark(s, x(year), y, kind, colour, k)


def _path_entries(s: K.Svg, events, x: float, y: float, dx: float, step: float, size: float) -> float:
    """The dated events of one column as rows of year, text and references; returns the y of the next row."""
    for year, kind, text, refs in events:
        if kind == "alive":
            s.line(x + 2, y - size * 0.34, x + dx * 0.55, y - size * 0.34, "accent", 2.0, arrow="end")
        else:
            s.text(x, y, str(year), size=size, anchor="start", weight=600, color="ink")
        s.text(x + dx, y, f"{text} [{refs}]", size=size, anchor="start", color="ink2")
        y += step
    return y


def draw_parallel_lanes(theme: str) -> str:
    """Nine lanes: the track shows when, the rows under it say what, in the same order."""
    s = K.Svg(P.W, 900, theme, "Parallel paths beside projection", PARALLEL_ALT, generator=GENERATOR)
    xa, xb = 232, 940
    cols = (xa, 594)

    def x(year: float) -> float:
        return xa + 6 + (year - 1960) / 66 * (xb - xa - 6)

    for yr in range(1960, 2030, 10):
        s.text(x(yr), 22, str(yr), size=P.NOTE, color="muted")
    y = 36.0
    for name, events in PATHS:
        P.rule(s, y)
        for yr in range(1960, 2030, 10):
            s.line(x(yr), y + 1, x(yr), y + 34, "grid", 1.0)
        yt = y + 20
        s.text(P.X0, yt + 5.5, name, size=P.BODY, anchor="start", weight=600)
        _path_track(s, x, yt, events, xb)
        shown = [e for e in events if e[2]]
        half = (len(shown) + 1) // 2
        for col, part in zip(cols, (shown[:half], shown[half:])):
            _path_entries(s, part, col, yt + 34, 48, 20, P.NOTE)
        y = yt + 34 + 20 * half
    P.rule(s, y)
    ky = y + 32
    x0 = P.X0
    for kind, word in (("first", "first report"), ("note", "milestone"), ("end", "abandoned or shelved, decision cited"),
                       ("end?", "the same, date not cited exactly"), ("alive", "still in use")):
        if kind == "alive":
            s.line(x0, ky - 5, x0 + 26, ky - 5, "accent", 2.2, arrow="end")
            x0 += 34
        else:
            _path_mark(s, x0 + 6, ky - 5, kind, "ink2")
            x0 += 18
        s.text(x0, ky, word, size=P.NOTE, anchor="start", color="ink2")
        x0 += K.text_width(word, P.NOTE) * 0.94 + 24
    s.text(P.X0, ky + 24, "[n]: reference on this page", size=P.NOTE, anchor="start", color="muted")
    s.h = ky + 34
    return s.render()


def draw_parallel_lanes_narrow(theme: str) -> str:
    """The phone twin: one column of rows under each track."""
    s = K.Svg(P.NW, 900, theme, "Parallel paths beside projection", PARALLEL_ALT, generator=GENERATOR)
    xb = P.NX1 - 6

    def x(year: float) -> float:
        return P.NX0 + 8 + (year - 1960) / 66 * (xb - P.NX0 - 8)

    f = P.NNOTE
    for yr in range(1960, 2030, 20):
        s.text(P.NX0 if yr == 1960 else x(yr), 22, str(yr), size=f, anchor="start" if yr == 1960 else "middle", color="muted")
    y = 36.0
    P.rule(s, y, P.NX0, P.NX1)
    for name, events in PATHS:
        for yr in range(1960, 2030, 20):
            s.line(x(yr), y + 40, x(yr), y + 64, "grid", 1.0)
        s.text(P.NX0, y + 30, name, size=P.NHEAD, anchor="start", weight=600)
        s.text(P.NX1, y + 30, "in use" if events[-1][1] == "alive" else f"to {events[-1][0]}", size=f, anchor="end", color="ink2")
        _path_track(s, x, y + 52, events, xb, k=1.25)
        y = _path_entries(s, [e for e in events if e[2]], P.NX0, y + 86, 58, 26, f)
        P.rule(s, y - 4, P.NX0, P.NX1)
    x0 = P.NX0
    y += 28
    for kind, word in (("first", "first report"), ("note", "milestone"), ("end", "abandoned or shelved")):
        _path_mark(s, x0 + 8, y - 6, kind, "ink2", k=1.25)
        s.text(x0 + 24, y, word, size=f, anchor="start", color="ink2")
        x0 += 24 + K.text_width(word, f) * 0.94 + 26
    s.text(P.NX0, y + 28, "Dashed ring: date not cited exactly. [n]: reference on this page.", size=f, anchor="start", color="muted")
    s.h = y + 40
    return s.render()


# ---------------------------------------------------------------------------------------
# Generators (one per registered name) and the registry
# ---------------------------------------------------------------------------------------


def gen_resolution_story() -> list[Path]:
    return K.write_pair("resolution-story", draw_resolution_story, OUT, narrow=draw_resolution_story_narrow)


def gen_na() -> list[Path]:
    return K.write_pair("na-vs-year", draw_na, OUT)


def gen_na_to_2000() -> list[Path]:
    return K.write_pair("na-vs-year-to-2000", draw_na_to_2000, OUT)


def gen_k1() -> list[Path]:
    return K.write_pair("k1-vs-year", draw_k1, OUT)


def gen_lanes() -> list[Path]:
    return K.write_pair("tool-lanes", draw_lanes, OUT, narrow=draw_lanes_narrow)


def gen_proximity() -> list[Path]:
    return K.write_pair("proximity-gap", draw_proximity, OUT)


def gen_psm() -> list[Path]:
    return K.write_pair("psm-principle", draw_psm, OUT)


def gen_era_ribbon() -> list[Path]:
    return K.write_pair("era-ribbon", draw_era_ribbon, OUT, narrow=draw_era_ribbon_narrow)


def gen_parallel_lanes() -> list[Path]:
    return K.write_pair("parallel-lanes", draw_parallel_lanes, OUT, narrow=draw_parallel_lanes_narrow)


GENERATORS = {
    "resolution-story": gen_resolution_story,
    "na-vs-year": gen_na,
    "na-vs-year-to-2000": gen_na_to_2000,
    "k1-vs-year": gen_k1,
    "tool-lanes": gen_lanes,
    "proximity-gap": gen_proximity,
    "psm-principle": gen_psm,
    "era-ribbon": gen_era_ribbon,
    "parallel-lanes": gen_parallel_lanes,
}


def _reg(**kw) -> registry.AssetSpec:
    base = dict(group="history", subdir="history", fmt="svg", kind="figure", platform_independent=True)
    base.update(kw)
    return registry.register(registry.AssetSpec(**base), module="make_history_figures.py")


_reg(name="resolution-story", narrow=True, alt=RESOLUTION_ALT, caption=RESOLUTION_CAPTION, pages=("history/index.md",),
     generator=gen_resolution_story)
_reg(name="na-vs-year", alt=NA_ALT, caption=NA_CAPTION, pages=("nodes/90-to-28nm.md",), generator=gen_na)
_reg(name="na-vs-year-to-2000", alt=NA2000_ALT, caption=NA2000_CAPTION, pages=("history/projection-era.md",),
     generator=gen_na_to_2000)
_reg(name="k1-vs-year", alt=K1_ALT, caption=K1_CAPTION, pages=("history/excimer-duv.md",), generator=gen_k1)
_reg(name="tool-lanes", narrow=True, alt=LANES_ALT, caption=LANES_CAPTION, pages=("history/index.md",), generator=gen_lanes)
_reg(name="proximity-gap", alt=PROXIMITY_ALT, caption=PROXIMITY_CAPTION, pages=("history/origins.md",), generator=gen_proximity)
_reg(name="psm-principle", alt=PSM_ALT, caption=PSM_CAPTION, pages=("history/excimer-duv.md",), generator=gen_psm)
_reg(name="era-ribbon", kind="strip", narrow=True, alt=RIBBON_ALT, caption=RIBBON_CAPTION, pages=("history/index.md",),
     generator=gen_era_ribbon)
_reg(name="parallel-lanes", kind="strip", narrow=True, alt=PARALLEL_ALT, caption=PARALLEL_CAPTION,
     pages=("history/parallel-paths.md",), hero_on=("history/parallel-paths.md",), generator=gen_parallel_lanes)


# ---------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--table", action="store_true", help="print the tool table (column-0 GFM) with its source list")
    ap.add_argument("--write", action="store_true",
                    help="with --table: replace the block between the tool-table markers in docs/history/tool-data.md")
    ap.add_argument("--only", nargs="+", metavar="NAME", help="render only these figures")
    ap.add_argument("--list", action="store_true", help="list the registered figures")
    args = ap.parse_args(argv)
    if args.table:
        text = hd.render_table(hd.load_tools())
        if args.write:
            hd.write_table(text)
        else:
            sys.stdout.write(text)
        return 0
    if args.list:
        for name in GENERATORS:
            print(name)
        return 0
    for name in args.only or list(GENERATORS):
        if name not in GENERATORS:
            print(f"unknown figure {name!r}; one of {', '.join(GENERATORS)}")
            return 2
        for p in GENERATORS[name]():
            print(f"wrote {registry.rel_to_repo(p)} ({K.size_kb(p):.0f} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
