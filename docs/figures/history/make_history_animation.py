#!/usr/bin/env python3
"""The resolution story, animated: ``history/resolution-story-anim`` and its still.

Run from the repository root (standard library only):

    python docs/figures/history/make_history_animation.py

Writes ``docs/assets/images/history/resolution-story-anim-{light,dark}.svg`` (a two-layer
CSS-keyframe SVG: the ``.anim`` layer plays once, the ``.still`` layer is the
designed resting state, and the in-file ``prefers-reduced-motion`` rule swaps them) plus
``resolution-story-still-{light,dark}.svg`` derived from it by ``svgkit.still_of``.

What it shows: panel 3 of the static resolution-story chart on its own — the vendor-stated
resolution of every tool model in ``litho_tools.csv`` that states one, on a log axis against
the year 1973–2027. The tools appear in year order (``animation-delay = (year − Y_START) × 0.18 s``,
≈ 8.1 s, where ``Y_START`` is the first year with a plotted tool), a year counter follows, the
side panel names the tool that set each new minimum R with its λ, NA and derived k₁, and six
milestones fade in, ringed in the chart and listed beside it under the same year. The
first frame already holds the first year's tools, counter and record (and any milestone dated before
it), so the figure never opens on empty axes; the final frame is the complete panel; the still is
that final frame. Every number is read from the CSV; the
caption's tool count is computed, not typed.

Registered as ``resolution-story-anim`` (``kind="anim"``, the first figure of the history
overview). The README shows the *still*,
registered beside it as ``resolution-story-still`` — a static spec over the files this
generator writes — so ``--catalog`` gives a static ``<picture>`` and ``--sync-embeds`` never
puts the animation into the README.
"""

from __future__ import annotations

import argparse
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
GENERATOR = "docs/figures/history/make_history_animation.py"

SECONDS_PER_YEAR = 0.18
HOLD_S = 2.5
#: (year, model, what it stands for, its numbers) — the milestones; each names a CSV row, read at draw time.
MILESTONES = [
    (1978, "DSW 4800", "wafer steppers", "GCA DSW 4800, NA 0.28"),
    (1995, "NSR-S201A", "KrF step-and-scan", "NSR-S201A, 250 nm, NA 0.60"),
    (1999, "NSR-S305B", "first ArF scanners", "NSR-S305B, 110 nm, NA 0.68"),
    (2004, "TWINSCAN XT:1250i", "water immersion", "XT:1250i, NA 0.85"),
    (2010, "TWINSCAN NXE:3100", "EUV pre-production", "NXE:3100, 27 nm"),
    (2023, "TWINSCAN EXE:5000", "High-NA EUV", "EXE:5000, 8 nm, NA 0.55"),
]


def plotted(tools: list[hd.Tool]) -> list[hd.Tool]:
    return [t for t in tools if t.resolution_nm is not None]


def leaders(tools: list[hd.Tool]) -> list[hd.Tool]:
    """The CSV rows that set a new minimum stated resolution, in year order."""
    out, best = [], None
    for t in plotted(tools):
        if best is None or t.resolution_nm < best:
            best = t.resolution_nm
            out.append(t)
    return out


def t_of(year: int) -> float:
    """Seconds into the animation; the first plotted year is t = 0 (no empty lead-in), earlier years clamp to 0."""
    return max(year - Y_START, 0) * SECONDS_PER_YEAR


def total_s(tools) -> float:
    return t_of(max(t.year for t in plotted(tools))) + 0.5 + HOLD_S


N_PLOTTED = len(plotted(hd.load_tools()))
#: The first year with a plotted tool: the animation's t = 0 (it opened on ~1.3 s of empty axes before).
Y_START = min(t.year for t in plotted(hd.load_tools()))
ALT = (f"Vendor-stated resolution of {N_PLOTTED} tool models on a log axis from 2000 to 8 nm against their year from "
       "1973 to 2027, appearing in order of introduction with a year counter and a ticker naming each tool that set a "
       "new minimum, from 1000 nm in 1980 to 8 nm with High-NA EUV in 2023.")
CAPTION = (f"<strong>{N_PLOTTED} tool models with a stated resolution, in order of introduction.</strong> Vendor-stated "
           "resolution on a log scale; squares immersion, diamonds EUV, circles dry (open from 2007 on); the ticker "
           "names each tool that set a new minimum with its λ, NA and k₁ = R·NA/λ, an indicator, not a definition; a "
           "sample, not a catalogue (two Micrascan points are lamp-based). Data: the tool data page. "
           "<em>Reported values from litho_tools.csv, not simulated.</em>")
STILL_ALT = (f"Vendor-stated resolution of {N_PLOTTED} tool models on a log axis against their year, from 1000 nm in 1980 to "
             "8 nm with High-NA EUV in 2023; dry, water-immersion and EUV tools have different marks. Beside it, the "
             "smallest value, 8 nm at NA 0.55, and six milestones from the wafer steppers of 1978 on.")
STILL_CAPTION = (f"<strong>{N_PLOTTED} tool models with a stated resolution, 1980–2025.</strong> Vendor-stated resolution "
                 "on a log scale, from 1000 nm to 8 nm with High-NA EUV; squares immersion, diamonds EUV, circles dry. "
                 "<em>Reported values from litho_tools.csv, not simulated.</em>")


def ticker_lines(t: hd.Tool) -> tuple[str, str]:
    """The tool behind a new minimum and what the data set states about it (missing values are left out)."""
    parts = [f"λ {t.wavelength_nm:g} nm" if t.wavelength_nm else "", f"NA {t.na:.2f}" if t.na is not None else "",
             f"k₁ {t.k1:.2f}" if t.k1 is not None else ""]
    return f"{t.vendor} {t.model}, {t.year}", " · ".join(x for x in parts if x)


def draw(theme: str, *, animate: bool = True) -> str:
    tools = hd.load_tools()
    pts = plotted(tools)
    lead = leaders(tools)
    years = sorted({t.year for t in pts})
    T = total_s(tools)
    s = K.Svg(P.W, 522, theme, "The resolution story, animated", ALT, generator=GENERATOR)
    anim = K.Anim(s, loops=1) if animate else None
    kinds = {"o": "dot", "s": "square", "D": "diamond"}
    items = []
    for cls, (slot, shape, label) in hd.CLASSES.items():
        items.append((kinds[shape], s.t["series"][slot - 1], label))
        if cls == "dry":
            items.append((kinds[shape] + "-open", s.t["series"][slot - 1], hd.LATER_DRY_LABEL))
    P.opening(s, "Vendor-stated resolution R", "nm, log scale")
    P.key(s, P.X0, 58, items)
    ax = P.Axes(s, 56, 112, 548, 350, (1973, 2027), (7, 2000), "y")
    ax.ygrid([8, 13, 38, 100, 250, 500, 1000, 2000])
    ax.xaxis([1980, 1990, 2000, 2010, 2020])
    ax.xtitle("Year of introduction or first shipment")
    sx = 656  # the side panel: the year, the record so far, the milestones
    s.text(sx, 144, "Smallest stated R so far", size=P.NOTE, anchor="start", color="ink2")
    P.rule(s, 230, sx)
    rows = []
    for i, (yr, model, what, numbers) in enumerate(MILESTONES):
        tool = hd.find_tool(tools, model)
        assert tool.year == yr, (model, tool.year, yr)
        rows.append((yr, tool, what, numbers, 256 + i * 44))

    def draw_points(dynamic: bool) -> None:
        by_year: dict[int, list[hd.Tool]] = {}
        for t in pts:
            by_year.setdefault(t.year, []).append(t)
        for yr, group in sorted(by_year.items()):
            with s.group(cls=f"y{yr}" if dynamic else None):
                for t in group:
                    slot, shape, _label = hd.CLASSES[t.optics]
                    ax.mark(t.year, t.resolution_nm, s.t["series"][slot - 1], shape, hollow=t.later_dry)

    def draw_counter(yr: int, cls: str | None) -> None:
        s.text(sx, 116, str(yr), size=42, anchor="start", weight=600, cls=cls)

    def draw_ticker(t: hd.Tool, cls: str | None) -> None:
        name, numbers = ticker_lines(t)
        with s.group(cls=cls):
            s.text(sx, 172, f"{t.resolution_nm:.0f} nm", size=25, anchor="start", weight=600)
            s.text(sx, 194, name, size=P.NOTE, anchor="start")
            s.text(sx, 213, numbers, size=P.NOTE, anchor="start", color="ink2")

    def draw_milestones(prefix: str | None) -> None:
        for i, (yr, tool, what, numbers, y) in enumerate(rows):
            with s.group(cls=f"{prefix}{i}" if prefix else None):
                x = ax.px(yr)
                if tool.resolution_nm is None:  # above the axis, never on a scale it has no value on
                    s.circle(x, ax.y - 13, 7, stroke="accent", sw=1.6, dash="2.5 2.5")
                    s.text(x + 13, ax.y - 8, f"{yr}, no stated resolution", size=P.NOTE, anchor="start", color="ink2")
                else:
                    yp = ax.py(tool.resolution_nm)
                    s.circle(x, yp, 9.5, stroke="accent", sw=1.8)
                    near_axis = ax.y + ax.h - yp < 26
                    s.text(x - (14 if near_axis else 9), yp + (5 if near_axis else 22), str(yr), size=P.NOTE, anchor="end", halo=True)
                s.text(sx, y, str(yr), size=P.NOTE, anchor="start", weight=600)
                s.text(sx + 46, y, what, size=P.NOTE, anchor="start", weight=600)
                s.text(sx + 46, y + 20, numbers, size=P.NOTE, anchor="start", color="ink2")

    # --- the still layer (the final frame) and the animated layer
    def final_frame() -> None:
        draw_points(False)
        draw_counter(years[-1], None)
        draw_ticker(lead[-1], None)
        draw_milestones(None)

    if anim is None:
        final_frame()
        return s.render()
    with anim.layer("still"):
        final_frame()
    with anim.layer("anim"):
        draw_points(True)
        for j, yr in enumerate(years):
            draw_counter(yr, f"c{j}")
        for j, t in enumerate(lead):
            draw_ticker(t, f"k{j}")
        draw_milestones("m")
    # keyframes: one "appear" ramp shared by the per-year groups
    # Items due at t = 0 are drawn visible from the first frame (no fade, no rule).
    anim.keyframes("appear", 1.0).at(0, "opacity:0").at(1.0, "opacity:1")
    s.style(" ".join(f".y{yr}{{opacity:0}}" for yr in years if t_of(yr) > 0))
    for yr in years:
        if t_of(yr) > 0:
            anim.animate(f".y{yr}", "appear", 0.35, delay_s=t_of(yr), iterations=1)

    def staged(prefix: str, times: list[float]) -> None:
        """Show item j from times[j] until times[j+1] (the last one stays)."""
        for j, t0 in enumerate(times):
            last = j + 1 == len(times)
            t1 = times[j + 1] if not last else T
            kf = anim.keyframes(f"{prefix}{j}", T)
            if t0 > 0:
                kf.at(0, "opacity:0").at(max(t0 - 0.02, 0), "opacity:0").at(t0, "opacity:1")
            else:
                kf.at(0, "opacity:1")
            if not last:
                kf.at(max(t1 - 0.02, t0), "opacity:1").at(t1, "opacity:0").at(T, "opacity:0")
            else:
                kf.at(T, "opacity:1")
            anim.animate(f".{prefix}{j}", f"{prefix}{j}", T, iterations=1)

    staged("c", [t_of(yr) for yr in years])
    staged("k", [t_of(t.year) for t in lead])
    s.style(" ".join(f".m{i}{{opacity:0}}" for i, (yr, *_r) in enumerate(rows) if t_of(yr) > 0))
    for i, (yr, *_r) in enumerate(rows):
        if t_of(yr) > 0:
            anim.animate(f".m{i}", "appear", 0.6, delay_s=t_of(yr), iterations=1)
    anim.install()
    return s.render()


def gen() -> list[Path]:
    return K.write_pair("resolution-story-anim", lambda t: draw(t, animate=True), OUT)


_MODULE = "make_history_animation.py"
registry.register(registry.AssetSpec(
    name="resolution-story-anim", kind="anim", group="history", subdir="history", fmt="svg", animated="svg",
    alt=ALT, caption=CAPTION, pages=("history/index.md",), hero_on=("history/index.md",), generator=gen,
    platform_independent=True, extra={"loops": 1},
), module=_MODULE)
# The README's picture: the still as a static spec over the files gen() writes (see the module docstring).
registry.register(registry.AssetSpec(
    name="resolution-story-still", kind="figure", group="history", subdir="history", fmt="svg",
    alt=STILL_ALT, caption=STILL_CAPTION, pages=("README.md",), generator=None, platform_independent=True,
    extra={"still_of": "resolution-story-anim", "width": {"README.md": 820}},
), module=_MODULE)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--leaders", action="store_true", help="print the ticker rows (the tools that set a new minimum R)")
    args = ap.parse_args(argv)
    if args.leaders:
        for t in leaders(hd.load_tools()):
            print(" · ".join(ticker_lines(t)))
        return 0
    for p in gen():
        print(f"wrote {registry.rel_to_repo(p)} ({K.size_kb(p):.0f} KB)")
    print(f"{N_PLOTTED} tools plotted; plays once over {total_s(hd.load_tools()):.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
