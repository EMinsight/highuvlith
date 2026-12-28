#!/usr/bin/env python3
"""Scripted SVG schematics for the "Process Nodes" site section (standard library only).

Each figure is written as a light/dark pair into ``docs/assets/images/nodes/``, some with a second pair for phones
(``TWINS``), and registered as a :class:`registry.AssetSpec`, so ``check_figures.py --check`` verifies the files, the
pages that embed them and the caption trailers. The layout (width, columns, type sizes) comes from :mod:`plate`, the
marks from :mod:`svgkit`.

Geometry is illustrative, not to scale, and carries no measured data; numbers that matter (pitches, years) live in
the page text and tables next to their sources. The dimensions that are drawn come from one another: spacer lines from
the mandrel pitch and the film thickness, the cut's sliver and notch from the shift.

    python docs/figures/nodes/make_node_schematics.py            # write every pair
    python docs/figures/nodes/make_node_schematics.py sadp       # names containing "sadp"
    python docs/figures/nodes/make_node_schematics.py --check    # sizes and hygiene of the files
"""

from __future__ import annotations

import math
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import plate as P  # noqa: E402
import registry  # noqa: E402
import svgkit as K  # noqa: E402
from svgkit import Svg, fmt  # noqa: E402

OUT = registry.IMAGES / "nodes"
GENERATOR = "docs/figures/nodes/make_node_schematics.py"
EUV = "brand:cyan700"  #: extreme-ultraviolet light, lifted on the dark card by svgkit
PHONE_W = 432  #: a plate's phone twin, shown about 336 px wide: the type sizes of :mod:`plate` are 12 to 14 px there

#: This section's material fills beyond ``tokens.MATERIAL``: name -> (colour key, tint fraction). Amber is the one thing a
#: drawing is about: the dielectric through which a gate acts, the power network.
MATERIALS: dict[str, tuple[str, float]] = {
    "si": ("blue", 0.30),
    "sige": ("magenta", 0.32),  # the sacrificial layers of a nanosheet superlattice
    "gate": ("gray", 0.45),
    "hk": ("accent", 1.00),
    "ox": ("gray", 0.16),
    "spacer2": ("yellow", 0.55),
    "frame": ("gray", 0.40),  # of a pellicle
    "wire": ("gray", 0.30),
    "power": ("accent", 0.55),
    "maskA": ("blue", 0.45),
    "maskB": ("orange", 0.45),
    "cut": ("red", 0.30),
    "via": ("yellow", 0.75),
    "mo": ("blue", 0.60),
    "ru": ("aqua", 0.60),
}


class NodeSvg(Svg):
    """:class:`svgkit.Svg` with the nodes section's extra material names."""

    def __init__(self, width, height, theme, title, desc):
        super().__init__(width, height, theme, title, desc, generator=GENERATOR)

    def fill(self, mat: str) -> str:
        if mat in MATERIALS:
            return self.tint(*MATERIALS[mat])
        return super().fill(mat)

    def stroke(self, mat: str) -> str:
        if mat in MATERIALS:
            return self.c(MATERIALS[mat][0])
        return super().stroke(mat)


def _key(s: NodeSvg, y: float, items, x: float = P.X0) -> None:
    """The key under a drawing: ``(material, label)`` pairs."""
    P.key(s, x, y, [("fill", (s.fill(m), s.stroke(m)), label) for m, label in items])


# ---------------------------------------------------------------------------
# 1. Transistor architectures: planar -> FinFET -> GAA nanosheet -> CFET
# ---------------------------------------------------------------------------
def _sheets(s: NodeSvg, x, ys, w=96, t=13, ring=5):
    """Stacked nanosheets at ``x`` (left edge), one per y in ``ys``, each inside its ring of gate dielectric."""
    for sy in ys:
        s.rect(x - ring, sy - ring, w + 2 * ring, t + 2 * ring, "hk", sw=0)
        s.rect(x, sy, w, t, "si", sw=0.8)


TRANSISTORS = [("Planar MOSFET", "the gate acts on 1 side"), ("FinFET", "on 3 sides of each fin"),
               ("GAA nanosheet", "on all 4 sides of each sheet"), ("CFET", "nFET under pFET, one gate")]
GATE_H = (0, 112, 132, 176)  #: how far each gate stands above the isolation oxide


def _transistor_sheet(w: float, h: float, theme: str) -> NodeSvg:
    return NodeSvg(
        w,
        h,
        theme,
        "Transistor architecture evolution",
        "Four schematic cross-sections cut across the channel: a planar MOSFET with the gate on "
        "top only; a FinFET whose gate wraps three sides of two silicon fins; a gate-all-around "
        "nanosheet transistor with three stacked sheets fully surrounded by the gate; and a CFET "
        "with nFET sheets stacked under pFET sheets inside one gate.",
    )


def _transistor(s: NodeSvg, i: int, x0: float, w: float, y: float, ys: float) -> None:
    """Architecture ``i`` in one column: its name at the baseline ``y``, the cross-section on the silicon surface ``ys``."""
    P.heading(s, x0, y, *TRANSISTORS[i], w=w)
    sti, gw = 20, 150  # depth of the isolation oxide, gate width
    gx, y_ox = x0 + (w - gw) / 2, ys - sti
    s.rect(x0, ys, w, 36, "si", sw=1.0)
    if i == 0:
        s.rect(gx, y_ox, gw, sti + 1, "si", sw=0)
        for x in (x0, gx + gw):
            s.rect(x, y_ox, gx - x0, sti, "ox", sw=1.0)
        s.rect(gx, y_ox - 72, gw, 66, "gate", sw=1.0)
        s.rect(gx, y_ox - 6, gw, 6, "hk", sw=0)
        return
    s.rect(x0, y_ox, w, sti, "ox", sw=1.0)
    s.rect(gx, y_ox - GATE_H[i], gw, GATE_H[i], "gate", sw=1.0)
    xs = gx + (gw - 96) / 2
    if i == 1:
        for fx in (gx + 34, gx + gw - 34 - 24):
            s.rect(fx - 5, y_ox - 95, 34, 95, "hk", sw=0)
            s.rect(fx, y_ox - 90, 24, 90 + sti, "si", sw=0.8)
    elif i == 2:
        _sheets(s, xs, [y_ox - 108 + 38 * k for k in range(3)])
    else:
        _sheets(s, xs, [y_ox - 158, y_ox - 126])
        s.rect(gx, y_ox - 94, gw, 8, "ox", sw=0.8)
        _sheets(s, xs, [y_ox - 66, y_ox - 34])
        s.text(gx + gw + 8, y_ox - 130, "p", size=P.BODY, anchor="start", weight=600)
        s.text(gx + gw + 8, y_ox - 38, "n", size=P.BODY, anchor="start", weight=600)


def fig_transistor_evolution(theme: str) -> NodeSvg:
    s = _transistor_sheet(P.W, 362, theme)
    for i, (x0, w) in enumerate(P.columns(4)):
        _transistor(s, i, x0, w, P.TOP, 280)
    _key(s, 352, [("si", "silicon"), ("gate", "gate"), ("hk", "gate dielectric: where the gate faces the channel"), ("ox", "oxide")])
    return s


def fig_transistor_evolution_narrow(theme: str) -> NodeSvg:
    """The phone twin: two by two at the size of the wide drawing, each row as tall as its taller gate needs."""
    s, x0 = _transistor_sheet(PHONE_W, 0, theme), 4
    cols, y = P.columns(2, 24, x0, PHONE_W - x0), P.TOP
    for row in ((0, 1), (2, 3)):
        ys = y + 23 + 22 + max(GATE_H[i] for i in row) + 20  # the note, some air, the gate, the oxide
        for i, (x, w) in zip(row, cols):
            _transistor(s, i, x, w, y, ys)
        y = ys + 36 + 54
    _key(s, y - 16, [("si", "silicon"), ("gate", "gate"), ("ox", "oxide")], x0)
    _key(s, y + 10, [("hk", "gate dielectric: where the gate faces the channel")], x0)
    s.h = y + 20
    return s


# ---------------------------------------------------------------------------
# 2. Standard cell: CPP x MMP and track height (top view)
# ---------------------------------------------------------------------------
MMP, TRACKS, GATES = 42, 6, 4  #: the cell's metal pitch in units, its height in tracks and its width in gate pitches


def _cell_sheet(w: float, h: float, theme: str) -> NodeSvg:
    return NodeSvg(
        w,
        h,
        theme,
        "Standard-cell anatomy: CPP, MMP and track height",
        "Top view of a schematic logic standard cell. Vertical gate lines repeat at the contacted "
        "poly pitch (CPP); horizontal routing tracks repeat at the minimum metal pitch (MMP). "
        "Power rails run along the top and bottom edges. The cell height equals the number of "
        "tracks times the metal pitch; the cell width is a whole number of CPPs.",
    )


def _cell(s: NodeSvg, x0: float, y0: float, cpp: float, xl: float) -> tuple[float, float]:
    """The cell with its first gate at ``x0`` and its upper rail at ``y0``, rails and fins named at ``xl``; returns (width, height)."""
    cw, ch = GATES * cpp, TRACKS * MMP
    for t in range(1, TRACKS):
        s.line(x0 - 14, y0 + t * MMP, x0 + cw + 14, y0 + t * MMP, "grid", 1.0)
    for fy in (y0 + 51, y0 + 66, y0 + ch - 75, y0 + ch - 60):  # between tracks, clear of the wires
        s.rect(x0 + 20, fy, cw - 40, 9, "si", sw=0.8)
    for g in range(GATES + 1):
        dummy = g in (0, GATES)
        s.rect(x0 + g * cpp - 8, y0 + 18, 16, ch - 36, "gate", sw=1.0, dash="4 3" if dummy else None, opacity=0.5 if dummy else None)
    for t, a, b in ((1, 0.3, 2.6), (2, 1.2, 3.4), (3, 0.5, 1.6), (3, 2.4, 3.7), (4, 0.8, 3.1), (5, 1.6, 3.6)):
        s.rect(x0 + a * cpp, y0 + t * MMP - 7, (b - a) * cpp, 14, "metal", sw=1.0, rx=2)
    for yr, name in ((y0, "VDD rail"), (y0 + ch, "VSS rail")):
        s.rect(x0 - 14, yr - 10, cw + 28, 20, "metal", sw=1.0, rx=2)
        s.text(xl, yr + 5, name, size=P.NOTE, anchor="start", color="ink2")
    s.text(xl, y0 + 68, "pFET fins", size=P.NOTE, anchor="start", color="ink2")
    s.text(xl, y0 + ch - 58, "nFET fins", size=P.NOTE, anchor="start", color="ink2")
    return cw, ch


def fig_standard_cell(theme: str) -> NodeSvg:
    s, x0, y0, cpp = _cell_sheet(P.W, 0, theme), 272, 62, 105
    cw, ch = _cell(s, x0, y0, cpp, x0 + GATES * cpp + 34)
    s.dim_h(x0 + cpp, x0 + 2 * cpp, y0 - 26, "CPP, gate pitch", size=P.NOTE)
    s.dim_v(x0 + cw + 40, y0 + 2 * MMP, y0 + 3 * MMP, "MMP, metal pitch", side="right", size=P.NOTE)
    P.span(s, x0 - 40, y0, x0 - 40, y0 + ch)
    P.block(s, x0 - 54, y0 + ch / 2 - 5, ["cell height", f"= {TRACKS} tracks × MMP"], anchor="end")
    s.dim_h(x0, x0 + cw, y0 + ch + 30, f"cell width = {GATES} × CPP", above=False, size=P.NOTE)
    _key(s, y0 + ch + 86, [("gate", "gates"), ("si", "fins"), ("metal", "metal: the wires on their tracks and the two power rails")])
    s.h = y0 + ch + 96
    return s


def fig_standard_cell_narrow(theme: str) -> NodeSvg:
    """The phone twin: the cell fills the width, the height's formula stands over its dimension line."""
    s, x0, y0, cpp = _cell_sheet(PHONE_W, 0, theme), 38, 76, 68
    xl = x0 + GATES * cpp + 22
    cw, ch = _cell(s, x0, y0, cpp, xl)
    P.block(s, 4, y0 - 38 - P.NOTE * P.LEAD, ["cell height", f"= {TRACKS} tracks × MMP"])  # ends on the line of the next label
    P.span(s, 12, y0, 12, y0 + ch)
    s.dim_h(x0 + 2 * cpp, x0 + 3 * cpp, y0 - 26, "CPP, gate pitch", size=P.NOTE, clear=4)
    P.span(s, xl + 5, y0 + 2 * MMP, xl + 5, y0 + 3 * MMP)
    P.block(s, xl + 15, y0 + 2.5 * MMP - 5, ["MMP,", "metal pitch"])
    s.dim_h(x0, x0 + cw, y0 + ch + 30, f"cell width = {GATES} × CPP", above=False, size=P.NOTE)
    y = y0 + ch + 86
    _key(s, y, [("gate", "gates"), ("si", "fins")], 4)
    _key(s, y + 26, [("metal", "metal: the wires on their tracks")], 4)
    s.text(30, y + 46, "and the two power rails", size=P.NOTE, anchor="start", color="ink2")
    s.h = y + 56
    return s


# ---------------------------------------------------------------------------
# Process flows in rows: a step's name on the left, its cross-section on the right
# ---------------------------------------------------------------------------
FLOW_X, FLOW_W = 372.0, 576.0  #: the cross-sections: right-hand part of the plate, flush with its edge
FLOW_GAP = 34.0  #: the white between one row and the next
HM_H, SUB_H = 14, 14  #: hard mask and substrate


def _flow_rows(heights) -> list[float]:
    """The surface of every row, each ``heights`` tall above it: rows of different height, equal white between them."""
    bases = [4 + heights[0]]  # a label over the first row stays inside the drawing in a font with tall capitals
    for h in heights[1:]:
        bases.append(bases[-1] + HM_H + SUB_H + FLOW_GAP + h)
    return bases


def _row_text(s: NodeSvg, base, step, label, sub):
    y = base - 8
    s.text(P.X0, y, step, size=P.BODY, anchor="start", weight=600)
    s.text(P.X0 + 22, y, label, size=P.BODY, anchor="start", weight=600)
    P.block(s, P.X0 + 22, y + 21, sub)


def _hard_mask_on_substrate(s: NodeSvg, x, base, w, hm=True, k=1.0):
    """The hard mask at ``base`` (left out once it is etched) and the substrate under it, in the paints of the History
    page's pitch-splitting drawing and of the engine's LELE animation: blue on grey."""
    if hm:
        s.rect(x, base, w, HM_H * k, "mirror", sw=1.0)
    s.rect(x, base + HM_H * k, w, SUB_H * k, "substrate", sw=1.0)


SADP_STEPS = [  # number, name, what it does (the two lines of the animation's column)
    ("1", "Mandrels", ("one mask,", "printed at pitch P")),
    ("2", "Spacer film", ("the same thickness t", "on every surface")),
    ("3", "Etch-back", ("spacers survive", "on the sidewalls")),
    ("4", "Mandrel pull", ("two spacer lines", "per mandrel")),
    ("5", "Transfer", ("lines at pitch P/2,", "no second mask")),
]
SADP_P, SADP_T, SADP_H = 192.0, 30.0, 52.0  #: mandrel pitch, film thickness, mandrel height
DIM_H = 34.0  #: a dimension line over something, with its label
SADP_ROWS = _flow_rows([SADP_H + DIM_H, SADP_H + SADP_T, SADP_H, SADP_H + DIM_H, DIM_H])


def _sadp_state(s: NodeSvg, r: int, base: float, x0: float = FLOW_X, w: float = FLOW_W, k: float = 1.0, kh: float = 1.0,
                ghost: bool = False) -> None:
    """Cross-section of SADP state ``r`` (0..4) on ``base``: ``k`` times the size of the rows, the mandrels ``kh`` times as tall.

    With ``ghost`` the last state keeps the outlines of the spacers it was etched through.
    """
    p, t, h = SADP_P * k, SADP_T * k, SADP_H * kh
    m = (p - 2 * t) / 2  # uniform-pitch condition: mandrel width = gap width
    xs = [x0 + (p - m) / 2 + i * p for i in range(round(w / p))]
    _hard_mask_on_substrate(s, x0, base, w, hm=r != 4, k=k)
    if r == 1:  # conformal: one thickness on floor, sidewalls and tops
        d = f"M{fmt(x0)},{fmt(base)} V{fmt(base - t)} "
        for mx in xs:
            d += f"H{fmt(mx - t)} V{fmt(base - h - t)} H{fmt(mx + m + t)} V{fmt(base - t)} "
        s.path(d + f"H{fmt(x0 + w)} V{fmt(base)} Z", "spacer", sw=1.0, join="miter")
    if r <= 2:
        for mx in xs:
            s.rect(mx, base - h, m, h, "mandrel", sw=1.0)
    lines = [x for mx in xs for x in (mx - t, mx + m)]
    if r in (2, 3):
        for x in lines:
            s.rect(x, base - h, t, h, "spacer", sw=1.0)
    if r == 4:
        for x in lines:
            s.rect(x, base, t, HM_H * k, "mirror", sw=1.0)
            if ghost:
                s.rect(x, base - h, t, h, fill="none", stroke="muted", sw=1.0, dash="5 4")
    if r == 0:
        s.dim_h(xs[0], xs[1], base - h - 14, "P", size=P.NOTE)
    elif r == 1:  # the film's thickness beside a mandrel and on the floor
        side, floor, y = xs[0] + m, xs[0] + m + t + 0.36 * m, base - h * 0.62
        s.line(side + 1, y, side + t - 1, y, "ink", 1.1, arrow="both")
        s.text(side + t / 2, y - 9, "t", size=P.NOTE)
        s.line(floor, base - t + 1, floor, base - 1, "ink", 1.1, arrow="both")
        s.text(floor + 9, base - t / 2 + 5, "t", size=P.NOTE, anchor="start")
    elif r == 3:
        s.dim_h(lines[0], lines[1], base - h - 14, "P/2", size=P.NOTE)
        s.text(xs[0] + m / 2, base - h / 2 + 5, "core", size=P.NOTE, color="ink2")
        s.text(xs[0] + m + t + m / 2, base - h / 2 + 5, "gap", size=P.NOTE, color="ink2")
    elif r == 4:
        s.dim_h(lines[0], lines[1], base - (h if ghost else 0) - 14, "P/2", size=P.NOTE)
        if ghost:
            P.block(s, lines[0] + t / 2, base - h / 2 - 5, ["spacer,", "removed"], anchor="middle")


SADP_KEY = [("mandrel", "mandrel"), ("spacer", "spacer"), ("mirror", "hard mask"), ("substrate", "substrate")]
SADP_KEY_Y = SADP_ROWS[-1] + 72


def _sadp_rows(s: NodeSvg) -> None:
    """The five-row SADP drawing (the static figure and the animation's designed still)."""
    for r, (base, (step, label, sub)) in enumerate(zip(SADP_ROWS, SADP_STEPS)):
        _row_text(s, base, step, label, " ".join(sub))
        _sadp_state(s, r, base)
    _key(s, SADP_KEY_Y, SADP_KEY)


SADP_TITLE = "Self-aligned double patterning (SADP)"
SADP_DESC = (
    "Five-step SADP flow in cross-section. 1: mandrel lines printed at pitch P. 2: a conformal "
    "spacer film is deposited. 3: an anisotropic etch leaves spacers only on the mandrel "
    "sidewalls. 4: the mandrels are removed, leaving two spacer lines per mandrel at pitch P/2. "
    "5: the spacer pattern is etched into the hard mask."
)


def fig_sadp(theme: str) -> NodeSvg:
    s = NodeSvg(P.W, SADP_KEY_Y + 10, theme, SADP_TITLE, SADP_DESC)
    _sadp_rows(s)
    return s


def fig_sadp_anim(theme: str) -> NodeSvg:
    """The five SADP states cross-fade across the whole plate under their names (2 s holds, 3 loops, rest on the last)."""
    s = NodeSvg(P.W, SADP_KEY_Y + 10, theme, SADP_TITLE + ", step by step",
                SADP_DESC + " Animated: the five states cross-fade in one panel, two seconds each; "
                "with reduced motion the five rows are shown one under the other.")
    anim = K.Anim(s, loops=3)
    hold, fade = 2.0, 0.6
    step = hold + fade
    T = 5 * step  # 13 s per loop
    idle = 0.8  # opacity of the steps that are not on screen: their text still has a contrast of 4.5 : 1
    with anim.layer("anim"):
        for r, ((x, w), (num, label, sub)) in enumerate(zip(P.columns(5, 20), SADP_STEPS)):
            P.rule(s, 3, x, x + w, "axis", 1.0)
            s.rect(x, 1, w, 4, fill="accent", stroke="none", rx=2, cls=f"mk{r}", opacity=1.0 if r == 0 else 0.0)
            with s.group(f"tx{r}", opacity=1.0 if r == 0 else idle):
                s.text(x, 34, num, size=P.HEAD, anchor="start", weight=600)
                s.text(x + 20, 34, label, size=P.HEAD, anchor="start", weight=600)
                P.block(s, x, 58, sub)
        width = P.X1 - P.X0
        for r in range(5):  # two mandrel pitches fill the plate
            with s.group(f"st{r}", opacity=1.0 if r == 0 else 0.0):
                _sadp_state(s, r, 512.0, x0=P.X0, w=width, k=width / (2 * SADP_P), kh=4.8, ghost=True)
        _key(s, SADP_KEY_Y, SADP_KEY)
        for r in range(5):
            t0, last = r * step, r == 4

            def timeline(name: str, off: float, ramp: float) -> None:
                """Opacity 1 while step ``r`` is on screen and ``off`` otherwise, changing over ``ramp`` seconds."""
                kf = anim.keyframes(name, T)
                kf.at(0, f"opacity:{1 if r == 0 else off:g}")
                if r > 0:
                    kf.at(t0 - ramp, f"opacity:{off:g}").at(t0, "opacity:1")
                if last:
                    kf.at(T, "opacity:1")
                else:
                    kf.at(t0 + step - ramp, "opacity:1")
                    kf.at(t0 + step, f"opacity:{off:g}").at(T, f"opacity:{off:g}")
                anim.animate(f".{name}", name, T)

            timeline(f"st{r}", 0, fade)
            timeline(f"tx{r}", idle, 0.2)
            timeline(f"mk{r}", 0, 0.2)
    with anim.layer("still"):
        _sadp_rows(s)
    anim.install()
    return s


def fig_saqp(theme: str) -> NodeSvg:
    s = NodeSvg(
        P.W,
        500,
        theme,
        "Self-aligned quadruple patterning (SAQP)",
        "SAQP repeats the spacer trick twice. 1: mandrels at pitch P. 2: first spacers remain after "
        "the mandrel pull, at pitch P/2. 3: second spacers are formed on the sidewalls of the first "
        "spacers. 4: the first spacers are removed, leaving lines at pitch P/4.",
    )
    p, h = FLOW_W / 2, SADP_H
    t = p / 8  # both films: equal lines and spaces at P/4
    m = (p - 2 * t) / 2
    xs = [FLOW_X + (p - m) / 2 + k * p for k in range(2)]
    first = [x for mx in xs for x in (mx - t, mx + m)]
    rows = [
        ("1", "Mandrels", "the only mask, printed at pitch P"),
        ("2", "First spacers", "at pitch P/2, the mandrels pulled"),
        ("3", "Second spacers", "on the sidewalls of the first ones"),
        ("4", "First spacers removed", "lines at pitch P/4"),
    ]
    bases = _flow_rows([h + DIM_H, h + DIM_H, h, h + DIM_H])
    for r, (base, (step, label, sub)) in enumerate(zip(bases, rows)):
        _row_text(s, base, step, label, sub)
        _hard_mask_on_substrate(s, FLOW_X, base, FLOW_W)
        if r == 0:
            for mx in xs:
                s.rect(mx, base - h, m, h, "mandrel", sw=1.0)
            s.dim_h(xs[0], xs[1], base - h - 14, "P", size=P.NOTE)
        if r in (1, 2):
            for x in first:
                s.rect(x, base - h, t, h, "spacer", sw=1.0)
        if r in (2, 3):
            for x in first:
                for x2 in (x - t, x + t):
                    s.rect(x2, base - h, t, h, "spacer2", sw=1.0)
        if r == 1:
            s.dim_h(first[0], first[1], base - h - 14, "P/2", size=P.NOTE)
        if r == 3:
            s.dim_h(first[0] - t, first[0] + t, base - h - 14, "P/4", size=P.NOTE)
    y = bases[-1] + 72
    _key(s, y, [("mandrel", "mandrel"), ("spacer", "first spacers"), ("spacer2", "second spacers"), ("mirror", "hard mask"), ("substrate", "substrate")])
    s.h = y + 10
    return s


def fig_pitch_walk(theme: str) -> NodeSvg:
    s = NodeSvg(
        P.W,
        400,
        theme,
        "Pitch walk in SADP",
        "Three rows of SADP lines. Nominal: core spaces (where mandrels were) equal gap spaces, so "
        "the pitch is uniform. Mandrel CD error: core spaces widen by delta and gap spaces shrink "
        "by delta, so line pairs alternate and the pitch walks. Spacer-thickness error: lines "
        "widen and only the gap spaces shrink, by twice the error.",
    )
    p, t, h = 192.0, 42.0, 46.0
    m = (p - 2 * t) / 2
    rows = [  # name, what happens, mandrel error, film error, the two spaces as labelled
        ("Nominal", "every space is s", 0.0, 0.0, "s", "s"),
        ("Mandrel too wide by Δ", "core spaces widen, gaps narrow", 16.0, 0.0, "s + Δ", "s − Δ"),
        ("Film too thick by δ", "lines widen, only the gaps narrow", 0.0, 9.0, "s", "s − 2δ"),
    ]
    y = 6.0
    for label, sub, dm, dt, core, gap in rows:
        base = y + 80
        s.text(P.X0, base - 14, label, size=P.BODY, anchor="start", weight=600)
        s.text(P.X0, base + 8, sub, size=P.NOTE, anchor="start", color="ink2")
        s.rect(FLOW_X, base, FLOW_W, HM_H, "mirror", sw=1.0)
        tt, mm = t + dt, m + dm
        for k in range(3):
            mx = FLOW_X + (p - m) / 2 + k * p - dm / 2
            s.rect(mx, base - h, mm, h, fill="none", stroke="muted", sw=1.0, dash="4 3")
            s.rect(mx - tt, base - h, tt, h, "spacer", sw=1.0)
            s.rect(mx + mm, base - h, tt, h, "spacer", sw=1.0)
            if k < 2:
                for xa, xb, text, off in ((mx, mx + mm, core, dm), (mx + mm + tt, mx + p - tt, gap, -dm - 2 * dt)):
                    if off:  # the space that has changed
                        s.rect(xa + 1, base - h, xb - xa - 2, h, fill=s.tint("accent", 0.3), stroke="none")
                    s.line(xa, base - h - 12, xb, base - h - 12, "ink2", 1.1, arrow="both")
                    s.text((xa + xb) / 2, base - h - 20, text, size=P.NOTE, color="ink2")
        y = base + HM_H + 30
    P.key(s, P.X0, y + 16, [("fill", (s.fill("spacer"), s.stroke("spacer")), "spacer line"), ("dash", "muted", "where the mandrel was (core)"),
                           ("fill", (s.tint("accent", 0.3), "none"), "a space that has changed"),
                           ("fill", (s.fill("mirror"), s.stroke("mirror")), "hard mask")])
    s.h = y + 26
    return s


def fig_lele_overlay(theme: str) -> NodeSvg:
    s = NodeSvg(
        P.W,
        300,
        theme,
        "LELE double patterning and overlay",
        "Litho-etch-litho-etch splits a dense line array between two masks, A and B, each at twice "
        "the target pitch. With perfect overlay the combined pattern has equal spaces. If mask B "
        "lands shifted by an overlay error delta, the spaces alternate between s plus delta and "
        "s minus delta: overlay error becomes space-CD error one-to-one.",
    )
    p, w, h = 96.0, 42.0, 56.0
    x0 = FLOW_X + (p - w) / 2 - 9
    y = 6.0
    for label, sub, d in (("Perfect overlay", "every space is s", 0.0), ("Mask B lands δ off", "the spaces alternate", 18.0)):
        base = y + 92
        s.text(P.X0, base - 14, label, size=P.BODY, anchor="start", weight=600)
        s.text(P.X0, base + 8, sub, size=P.NOTE, anchor="start", color="ink2")
        s.rect(FLOW_X, base, FLOW_W, HM_H, "substrate", sw=1.0)
        for k in range(6):
            on_b = k % 2 == 1
            lx = x0 + k * p + (d if on_b else 0.0)
            if on_b and d:
                s.path(f"M{fmt(lx)},{fmt(base - h)} H{fmt(x0 + k * p)} V{fmt(base)}", fill="none", stroke="muted", sw=1.0, dash="4 3")
            s.rect(lx, base - h, w, h, "maskB" if on_b else "maskA", sw=1.0)
            s.text(lx + w / 2, base - h / 2 + 5, "B" if on_b else "A", size=P.NOTE, weight=600)
        for k in range(4):  # the space before a B line grows by the shift, the one after it shrinks
            shift = d if k % 2 == 0 else -d
            xa = x0 + k * p + w + (d if k % 2 else 0.0)
            s.line(xa, base - h - 12, xa + p - w + shift, base - h - 12, "ink2", 1.1, arrow="both")
            s.text(xa + (p - w + shift) / 2, base - h - 20, "s" if not d else ("s + δ" if shift > 0 else "s − δ"), size=P.NOTE, color="ink2")
        if d:
            s.line(x0 + p, base + 28, x0 + p + d, base + 28, "accent", 2.0, arrow="end")
            s.text(x0 + p + d + 8, base + 33, "δ, the overlay error", size=P.NOTE, anchor="start", color="ink2")
        y = base + HM_H + 32
    P.key(s, P.X0, y + 16, [("fill", (s.fill("maskA"), s.stroke("maskA")), "first exposure"), ("fill", (s.fill("maskB"), s.stroke("maskB")), "second exposure"),
                            ("dash", "muted", "where B should be"), ("fill", (s.fill("substrate"), s.stroke("substrate")), "substrate")])
    s.h = y + 26
    return s


# ---------------------------------------------------------------------------
# Backside power delivery
# ---------------------------------------------------------------------------
def fig_backside_power(theme: str) -> NodeSvg:
    s = NodeSvg(
        P.W,
        470,
        theme,
        "Front-side versus backside power delivery",
        "Left: conventional front-side power delivery, where power and signal wires share one "
        "metal stack above the transistors and supply current travels down through every layer. "
        "Right: backside power delivery, where the wafer is thinned and a power network on the back "
        "connects to the transistors through nano through-silicon vias, leaving the front metal "
        "stack for signals.",
    )
    dw = 268  # width of a drawing; its labels stand in the rest of the column
    layers = [(20, 34), (18, 30), (15, 26), (13, 22), (10, 18), (8, 14), (8, 14)]  # (thickness, wire width), top to bottom
    gap, y_stack = 8, 114
    y_dev = y_stack + sum(t for t, _ in layers) + gap * len(layers)

    def wires(xa: float, xb: float, y: float, t: float, ww: float) -> None:
        n = max(1, int((xb - xa + ww * 0.7) // (ww * 1.7)))
        pitch = (xb - xa - ww) / (n - 1) if n > 1 else 0
        for j in range(n):
            s.rect(xa + j * pitch, y, ww, t, "wire", sw=0.9)

    def devices(x0: float) -> None:
        for j in range(19):
            s.rect(x0 + 4 + j * 14, y_dev, 7, 12, "gate", sw=0.6)

    def label(x0: float, y: float, name: str, note=()) -> None:
        s.text(x0 + dw + 22, y + 5, name, size=P.NOTE, anchor="start", weight=600)
        P.block(s, x0 + dw + 22, y + 25, note)

    (xf, w), (xr, _) = P.columns(2, 48)
    P.heading(s, xf, P.TOP, "Front-side power", "supply current crosses every metal layer", w=w)
    P.heading(s, xr, P.TOP, "Backside power", "the supply arrives from below", w=w)
    mid = y_stack + (y_dev - y_stack) / 2 - 12

    # front side: two power towers through a stack they share with the signals
    y = y_stack
    for t, ww in layers:
        for xt in (xf + 8, xf + dw - 46):
            s.rect(xt, y, 38, t, "power", sw=0.9)
            s.rect(xt + 14, y + t, 10, gap, "power", sw=0.6)
        wires(xf + 62, xf + dw - 62, y, t, ww)
        y += t + gap
    for xt in (xf + 27, xf + dw - 27):
        s.line(xt, y_stack - 32, xt, y_stack - 4, "accent", 2.4, arrow="end")
    devices(xf)
    s.rect(xf, y_dev + 12, dw, 118, "si", sw=1.0)
    label(xf, mid, "metal stack", ["power and signals", "share every layer"])
    label(xf, y_dev + 6, "transistors")
    label(xf, y_dev + 71, "silicon wafer")

    # back side: signals above, power through the thinned wafer from below
    s.rect(xr, y_stack - 34, dw, 26, "ox", sw=1.0)
    y = y_stack
    for t, ww in layers:
        wires(xr, xr + dw, y, t, ww)
        y += t + gap
    devices(xr)
    y_si, thin = y_dev + 12, 16
    s.rect(xr, y_si, dw, thin, "si", sw=1.0)
    y_p = y_si + thin + gap
    for j in range(6):
        s.rect(xr + 20 + j * 44.8, y_si, 5, thin + gap, "power", sw=0.6)
    for t, n in ((12, 6), (18, 3), (24, 2)):
        ww = (dw - 16 * (n - 1)) / n
        for j in range(n):
            s.rect(xr + j * (ww + 16), y_p, ww, t, "power", sw=0.9)
            if t < 24:
                s.rect(xr + j * (ww + 16) + ww / 2 - 5, y_p + t, 10, gap, "power", sw=0.6)
        y_p += t + gap
    for xt in (xr + 63, xr + dw - 63):
        s.line(xt, y_p + 26, xt, y_p - 3, "accent", 2.4, arrow="end")
    label(xr, y_stack - 25, "carrier wafer", ["bonded to the front"])
    label(xr, mid, "metal stack", ["signals only"])
    label(xr, y_dev + 4, "transistors")
    label(xr, y_dev + 26, "nano-TSVs")
    label(xr, y_dev + 71, "power network", ["on the back of", "the thinned wafer"])
    _key(s, y_dev + 184, [("wire", "signal wires"), ("power", "power wires and vias"), ("si", "silicon")])
    s.h = y_dev + 194
    return s


# ---------------------------------------------------------------------------
# High-NA anamorphic field
# ---------------------------------------------------------------------------
def fig_anamorphic_field(theme: str) -> NodeSvg:
    s = NodeSvg(
        P.W,
        360,
        theme,
        "Anamorphic High-NA imaging halves the exposure field",
        "A 6-inch reticle's 104 by 132 mm image area maps to a 26 by 33 mm full field at 4x "
        "reduction in both directions (0.33 NA systems). High-NA optics reduce 4x across the scan "
        "and 8x along the scan, so the same reticle area prints a 26 by 16.5 mm half field; larger "
        "dies must be stitched from two exposures.",
    )
    k = 1.7  # units per mm on the reticle; the wafer fields are drawn four times larger, so "4×" keeps the size
    w, h, y = 104 * k, 132 * k, 80
    panels = [("6-inch reticle", "the image area, the same for both", "104 mm", "132 mm"),
              ("0.33 NA: full field", "reduced 4× in both directions", "26 mm", "33 mm"),
              ("0.55 NA: half field", "4× across, 8× along the scan", "26 mm", "16.5 mm")]
    for i, ((x0, col), (title, note, across, along)) in enumerate(zip(P.columns(3), panels)):
        P.heading(s, x0, P.TOP, title, note, w=col)
        x = x0 + 78
        if i == 0:
            s.rect(x, y, w, h, "glass", sw=1.2)
            s.line(x + w / 2, y + 40, x + w / 2, y + h - 40, "ink2", 1.4, arrow="both")
            s.text(x + w / 2 + 12, y + h / 2 + 5, "scan", size=P.NOTE, anchor="start", color="ink2")
        elif i == 1:
            s.rect(x, y, w, h, fill=s.tint("ink2", 0.14), stroke="ink2", sw=1.2)
            s.text(x + w / 2, y + h / 2 + 5, "one exposure", size=P.NOTE)
        else:
            s.rect(x, y + h / 2, w, h / 2, fill="none", stroke="ink2", sw=1.2, dash="5 4")
            s.rect(x, y, w, h / 2, fill=s.tint("accent", 0.28), stroke="accent", sw=1.4)
            s.text(x + w / 2, y + h / 4 + 5, "one exposure", size=P.NOTE)
            s.text(x + w / 2, y + 0.75 * h - 4, "a second one,", size=P.NOTE, color="ink2")
            s.text(x + w / 2, y + 0.75 * h + 16, "stitched to it", size=P.NOTE, color="ink2")
        s.dim_h(x, x + w, y + h + 18, across, above=False, size=P.NOTE)
        s.dim_v(x - 14, y, y + (h / 2 if i == 2 else h), along, side="left", size=P.NOTE)
    P.block(s, P.X0, y + h + 76, "The wafer fields are drawn at four times the scale of the reticle.", color="muted")
    s.h = y + h + 86
    return s


# ---------------------------------------------------------------------------
# Pupil / diffraction-order picture behind k1 = 0.25 (the pupil grammar of svgkit)
# ---------------------------------------------------------------------------
def fig_pupil_orders(theme: str) -> NodeSvg:
    s = NodeSvg(
        P.W,
        380,
        theme,
        "Why single-exposure k1 cannot go below 0.25",
        "Three pupil diagrams in normalized coordinates (pupil radius = NA). A line grating of pitch "
        "p splits light into diffraction orders spaced lambda over p apart. An image forms only if "
        "the zeroth order and at least one first order pass the pupil together. Left: on-axis "
        "illumination, orders fall outside and nothing is imaged. Middle: tilted (dipole) "
        "illumination puts the zeroth and minus-first orders symmetrically inside the pupil. "
        "Right: the limit, where the two orders sit at opposite pupil edges, spaced 2 NA, giving "
        "p = lambda over 2 NA, that is k1 = 0.25.",
    )
    r, cy = 88, 184
    panels = [  # title, note, orders (m, position in pupil units), source position
        ("On axis", "the first orders miss: no image", [(-1, -1.35), (0, 0.0), (1, 1.35)], 0.0),
        ("Off axis, one dipole pole", "0 and −1 pass: a two-beam image", [(-1, -0.68), (0, 0.68)], 0.68),
        ("The limit, k₁ = 0.25", "both orders just pass", [(-1, -1.0), (0, 1.0)], 1.0),
    ]
    for (x0, w), (title, note, orders, src) in zip(P.columns(3), panels):
        P.heading(s, x0, P.TOP, title, note, w=w)
        cx = x0 + 1.35 * r + 9
        s.circle(cx, cy, r, fill="surface", stroke="ink2", sw=1.6)
        s.line(cx + orders[0][1] * r, cy, cx + orders[-1][1] * r, cy, "grid", 1.0)
        for m, u in orders:
            passes = abs(u) <= 1
            s.circle(cx + u * r, cy, 7.5, fill=K.order_color(s, m) if passes else "surface", stroke="surface" if passes else "muted", sw=1.5)
            on_rim = abs(u) == 1
            s.text(cx + u * r + (14 * u if on_rim else 0), cy - 16, {-1: "−1", 0: "0", 1: "+1"}[m], size=P.NOTE, color="ink2",
                   anchor="middle" if not on_rim else ("start" if u > 0 else "end"))
        a, b = orders[0][1], orders[-1][1]
        a = a if src else 0.0
        P.span(s, cx + a * r, cy + r + 32, cx + b * r, cy + r + 32)  # what separates two neighbouring orders
        s.text(cx + (a + b) / 2 * r, cy + r + 56, "λ/p" if src < 1 else "λ/p = 2 NA, so p = λ/(2 NA)", size=P.NOTE, color="ink2")
    P.key(s, P.X0, cy + r + 100, [("dot", s.t["pupil"]["order0"], "zeroth order"), ("dot", s.t["pupil"]["order1"], "first order inside the pupil"),
                                 ("dot-open", "muted", "blocked order"), ("line", "ink2", "pupil edge, radius NA")])
    s.h = cy + r + 110
    return s


# ---------------------------------------------------------------------------
# EUV stochastic failure modes (illustrative, seeded)
# ---------------------------------------------------------------------------
def fig_stochastic_defects(theme: str) -> NodeSvg:
    s = NodeSvg(
        P.W,
        370,
        theme,
        "Stochastic failure modes",
        "Illustrative sketch of stochastic printing failures. Left: a contact-hole array with "
        "slightly different hole sizes, one missing contact and two merged (kissing) contacts. "
        "Right: dense lines with rough edges (line-edge roughness), a microbridge joining two "
        "lines and a break in one line.",
    )
    rng = random.Random(7)
    (xl, w), (xr, _) = P.columns(2, 48)
    top = 58
    P.heading(s, xl, P.TOP, "Contact holes", w=w)
    pc, hole = 54, "si"
    for i in range(6):
        for j in range(5):
            cx, cy = xl + 20 + i * pc, top + 24 + j * pc
            r = 14 + rng.uniform(-2.6, 2.6)
            if (i, j) == (5, 1):
                s.circle(cx, cy, 14, fill="none", stroke="accent", sw=1.8, dash="4 3")
            elif (i, j) not in ((4, 3), (5, 3)):
                s.circle(cx, cy, r, fill=s.fill(hole), stroke=s.stroke(hole), sw=1.0)
    x4, x5, ym = xl + 20 + 4 * pc, xl + 20 + 5 * pc, top + 24 + 3 * pc
    s.path(f"M{x4},{ym - 16} C{x4 + 18},{ym - 16} {x4 + 20},{ym - 8} {x4 + 27},{ym - 8} S{x5 - 18},{ym - 15} {x5},{ym - 15} "
           f"A15,15 0 0 1 {x5},{ym + 15} C{x5 - 18},{ym + 15} {x5 - 20},{ym + 8} {x4 + 27},{ym + 8} S{x4 + 18},{ym + 16} {x4},{ym + 16} "
           f"A16,16 0 0 1 {x4},{ym - 16} Z", fill=s.fill(hole), stroke="accent", sw=1.8)
    lab = xl + 20 + 5 * pc + 40
    for y, name in ((top + 24 + pc, "missing"), (ym, "merged")):
        s.leader(lab - 7, y, x5 + 20, y, dot=False)
        s.text(lab, y + 5, name, size=P.NOTE, anchor="start")
    s.text(lab, top + 24 + 4 * pc + 5, "uneven sizes", size=P.NOTE, anchor="start", color="ink2")

    P.heading(s, xr, P.TOP, "Dense lines", w=w)
    lp, lw, length = 48, 22, 276
    for k in range(7):
        x = xr + k * lp
        left, right = [], []
        for n in range(27):
            y = top + n * (length / 26)
            left.append((x + rng.gauss(0, 1.6), y))
            right.append((x + lw + rng.gauss(0, 1.6), y))
        spans = [(0, top + 58), (top + 84, 999)] if k == 6 else [(0, 999)]  # the last line is broken
        for lo, hi in spans:
            a, b = ([q for q in side if lo < q[1] < hi] for side in (left, right))
            s.polyline(a + b[::-1], s.stroke("si"), 1.0, fill=s.fill("si"), close=True)
    bx, by = xr + 4 * lp + lw - 2, top + 196  # the bridge from line 5 to line 6
    s.path(f"M{bx},{by} C{bx + 9},{by + 7} {bx + 19},{by + 7} {bx + 30},{by - 1} L{bx + 30},{by + 17} C{bx + 19},{by + 21} {bx + 9},{by + 21} {bx},{by + 18} Z",
           fill=s.fill("si"), stroke="accent", sw=1.8)
    s.leader(bx + 14, by + 22, bx + 14, top + length + 6, dot=False)
    s.text(bx + 14, top + length + 22, "microbridge", size=P.NOTE)
    lab = xr + 6 * lp + lw + 26
    s.leader(lab - 7, top + 71, xr + 6 * lp + lw / 2 + 4, top + 71, dot=False)
    s.text(lab, top + 76, "break", size=P.NOTE, anchor="start")
    s.text(lab, top + 196, "rough edges", size=P.NOTE, anchor="start", color="ink2")
    s.text(lab, top + 216, "on every line", size=P.NOTE, anchor="start", color="ink2")
    s.h = top + length + 32
    return s


# ---------------------------------------------------------------------------
# The EUV mask stack
# ---------------------------------------------------------------------------
def fig_euv_mask_stack(theme: str) -> NodeSvg:
    s = NodeSvg(
        P.W,
        440,
        theme,
        "An EUV mask: Mo/Si multilayer mirror, Ru cap, absorber, 6-degree chief ray, pellicle",
        "Cross-section of an EUV reticle. A low-expansion substrate carries 40 to 50 Mo/Si bilayers "
        "(eight drawn) capped with ruthenium; a tantalum-based absorber tens of nanometres thick is "
        "patterned on top. The chief ray arrives 6 degrees off normal, so the absorber casts a "
        "shadow (hatched) on the mirror beside it, and a thin pellicle above the mask is crossed "
        "twice. The simulator's mask is a thin transmittance map with none of these effects.",
    )
    x0, w, xl = P.X0, 570.0, 626.0  # the mask; the label column
    y_pel, y_cap, cap_h, ab_h = 92.0, 254.0, 8.0, 48.0
    ml_top, bil, pairs = y_cap + cap_h, 13.0, 8
    sub_top = ml_top + bil * pairs
    s.rect(x0, sub_top, w, 46, "glass", sw=1.0)
    for k in range(pairs):
        s.rect(x0, ml_top + k * bil, w, bil * 0.4, "mo", sw=0)
        s.rect(x0, ml_top + (k + 0.4) * bil, w, bil * 0.6, "si", sw=0)
    s.rect(x0, ml_top, w, bil * pairs, fill="none", stroke=s.stroke("mo"), sw=1.0)
    s.rect(x0, y_cap, w, cap_h, "ru", sw=0.8)
    s.rect(x0 + 14, y_pel - 2, w - 28, 4, fill="ink2", stroke="none")
    for fx in (x0 + 14, x0 + w - 22):
        s.rect(fx, y_pel + 2, 8, y_cap - y_pel - 2, "frame", sw=0.8)

    # the chief ray, its angle drawn larger than the real 6°; the mirror sends it back at the same angle
    ang = math.radians(20)
    hit = (x0 + 292.0, y_cap)
    up = y_cap - 24
    dx = math.tan(ang) * up
    s.line(hit[0], y_pel + 18, hit[0], y_cap, "muted", 1.0, dash="4 4")
    s.polyline([(hit[0] - dx, hit[1] - up), hit, (hit[0] + dx, hit[1] - up)], EUV, 2.4, arrow="end")
    s.path(f"M{hit[0]},{hit[1] - 74} A74,74 0 0 0 {hit[0] - 74 * math.sin(ang):.1f},{hit[1] - 74 * math.cos(ang):.1f}", fill="none",
           stroke="ink2", sw=1.2)
    s.text(hit[0] - 74 * math.sin(ang) - 16, hit[1] - 84, "6° off normal,", size=P.NOTE, anchor="end", weight=600)
    s.text(hit[0] - 74 * math.sin(ang) - 16, hit[1] - 64, "drawn larger", size=P.NOTE, anchor="end", color="ink2")
    s.text(hit[0] - dx - 12, 34, "light in", size=P.NOTE, anchor="end", color="ink2")
    s.text(hit[0] + dx + 12, 34, "light out", size=P.NOTE, anchor="start", color="ink2")

    # absorber lines, and the strip of mirror the ray cannot reach beside the one it grazes
    xs = [x0 + 60, x0 + 176, x0 + 392]
    shadow = ab_h * math.tan(ang)
    for x in xs:
        s.rect(x, y_cap - ab_h, 70, ab_h, "absorber", sw=0.8)
    s.polyline([(xs[2] - shadow, y_cap), (xs[2], y_cap - ab_h), (xs[2], y_cap)], "accent", 1.2, fill=s.hatch("shadow", s.c("accent"), 5, 1.2), close=True)

    def label(y: float, to_x: float, name: str, note=(), y_to: float | None = None) -> None:
        s.leader(xl - 8, y, to_x, y if y_to is None else y_to, dot=False)
        s.text(xl, y + 5, name, size=P.NOTE, anchor="start", weight=600)
        P.block(s, xl, y + 25, note)

    label(y_pel, x0 + w - 12, "pellicle", ["a thin membrane the light crosses twice"])
    xt = xs[2] - 2
    s.text(xt, y_cap - 114, "shadow", size=P.NOTE, anchor="start", weight=600)
    P.block(s, xt, y_cap - 94, ["the tilted ray", "misses this strip"])
    s.leader(xt - 7, y_cap - 118, xt - 7, y_cap - 14, dot=False)
    label(y_cap - 24, xs[2] + 72, "absorber, tantalum-based", [])
    label(y_cap + 4, x0 + w + 2, "ruthenium cap", [])
    label(ml_top + 34, x0 + w + 2, "40–50 Mo/Si bilayers, 8 drawn", ["about 0.3 µm thick; reflects", "about 70 % at 13.5 nm"])
    label(sub_top + 23, x0 + w + 2, "low-expansion substrate", [])
    s.h = sub_top + 50
    return s


# ---------------------------------------------------------------------------
# The nanosheet build flow
# ---------------------------------------------------------------------------
def fig_nanosheet_flow(theme: str) -> NodeSvg:
    s = NodeSvg(
        P.W,
        470,
        theme,
        "How a nanosheet transistor is built",
        "Four cross-section steps: a silicon / silicon-germanium superlattice is grown; the stack is "
        "patterned into a narrow ribbon; the silicon-germanium is etched away selectively, leaving "
        "suspended silicon sheets; the gate dielectric and metal wrap every sheet. Below, a FinFET, "
        "whose drive is quantized in whole fins, beside nanosheets whose width is "
        "a design variable.",
    )
    steps = [("1", "Superlattice", "Si and SiGe, grown in turn"), ("2", "Ribbon", "etched through a hard mask"),
             ("3", "SiGe release", "etched out between sheets"), ("4", "Gate wrap", "on all four sides")]
    hard_mask = s.hatch("hm", s.c("ink2"), 5, 1.0)
    ys, sti, sheet, spc = 234, 16, 14, 18  # silicon surface, isolation oxide, sheet and SiGe thickness
    rw = 84  # ribbon width
    for i, ((x0, w), (num, name, note)) in enumerate(zip(P.columns(4), steps)):
        P.heading(s, x0, P.TOP, f"{num}\u2002{name}", note, w=w)
        s.rect(x0, ys, w, 30, "si", sw=1.0)
        base = ys if i == 0 else ys - sti
        x, d = (x0, w) if i == 0 else (x0 + (w - rw) / 2, rw)
        if i:
            s.rect(x0, base, w, sti, "ox", sw=1.0)
        sheets = [base - (spc + sheet) * (k + 1) for k in range(3)]
        if i == 3:
            top = sheets[-1] - spc - 6
            s.rect(x - 26, top, rw + 52, base - top, "gate", sw=1.0)
            _sheets(s, x, sheets, w=rw, t=sheet)
            continue
        for y in sheets:
            s.rect(x, y, d, sheet, "si", sw=0.8)
            if i < 2:
                s.rect(x, y + sheet, d, spc, "sige", sw=0.8)
            else:
                for xi in (x - 8, x + d):  # inner spacers keep the sheets apart
                    s.rect(xi, y + sheet, 8, spc, "ox", sw=0.8)
        if i == 1:
            s.rect(x, sheets[-1] - 16, d, 16, fill=hard_mask, stroke="ink2", sw=0.8)
    (xl, w), (xr, _) = P.columns(2)
    yb = 400  # floor of the comparison
    P.heading(s, xl, 330, "Fins come in whole numbers", w=w)
    P.heading(s, xr, 330, "A sheet can have any width", w=w)
    x = xl
    for n in (1, 2, 3):
        width = 34 * n + 18
        s.rect(x, yb, width, 10, "ox", sw=0.8)
        for k in range(n):
            s.rect(x + 14 + 34 * k - 4, yb - 46, 22, 46, "hk", sw=0)
            s.rect(x + 14 + 34 * k, yb - 42, 14, 42, "si", sw=0.8)
        x += width + 36
    x = xr
    for d in (26, 44, 70, 104):
        s.rect(x, yb, d + 30, 10, "ox", sw=0.8)
        _sheets(s, x + 15, (yb - 44, yb - 20), w=d, t=10, ring=4)
        x += d + 30 + 28
    fills = [("si", "silicon"), ("sige", "SiGe, sacrificial"), ("gate", "metal gate"), ("hk", "gate dielectric"), ("ox", "oxide, spacers")]
    P.key(s, P.X0, 450, [("fill", (s.fill(m), s.stroke(m)), label) for m, label in fills] + [("fill", (hard_mask, "ink2"), "hard mask")])
    s.h = 460
    return s


# ---------------------------------------------------------------------------
# Cut, block and via masks over a spacer grating
# ---------------------------------------------------------------------------
def fig_cut_mask(theme: str) -> NodeSvg:
    s = NodeSvg(
        P.W,
        420,
        theme,
        "Cut and via masks carve a circuit out of a spacer grating",
        "Three top views. Left: the regular line grating that spacer patterning produces. Middle: "
        "cut masks remove line segments to make line ends and via masks connect the survivors to "
        "the level above. Right, enlarged: a cut that lands shifted by a few nanometres clips the neighbouring "
        "line and leaves a sliver on the intended one; the shift is dimensioned as the "
        "edge-placement error.",
    )
    cols = P.columns(3)
    top, bottom = 76, 326
    texts = [("Spacer grating", "regular lines only"), ("Cut and via masks", "cuts make line ends, vias connect up"),
             ("A cut that lands off target", "drawn larger")]
    for (x0, w), (name, note) in zip(cols, texts):
        P.heading(s, x0, P.TOP, name, note, w=w)
    lp, lw, margin = 40, 16, 11  # line pitch, line width, how far a cut opening reaches past the line it cuts

    def line(x: float, *segments, width: float = lw) -> None:
        for ya, yb in segments or ((top, bottom),):
            s.rect(x, ya, width, yb - ya, "spacer", sw=0.9)

    x0 = cols[0][0]
    for k in range(7):
        line(x0 + k * lp)
    s.dim_h(x0 + 2 * lp, x0 + 3 * lp, bottom + 16, "pitch", above=False, size=P.NOTE)

    x0 = cols[1][0]
    cuts = {1: (top + 58, top + 88), 4: (top + 128, top + 158), 2: (top + 176, top + 206)}
    for k in range(7):
        if k in cuts:
            ya, yb = cuts[k]
            line(x0 + k * lp, (top, ya), (yb, bottom))
            s.rect(x0 + k * lp - margin, ya, lw + 2 * margin, yb - ya, "cut", sw=1.2, rx=2)
        else:
            line(x0 + k * lp)
    for k, y in ((0, top + 36), (3, top + 98), (5, top + 212), (6, top + 70)):
        s.rect(x0 + k * lp - 2, y, lw + 4, lw + 4, "via", sw=1.0, rx=2)

    # Four lines at twice the size. The shift is larger than the opening's margin, so a sliver of the intended line survives,
    # and larger than what is left of the space, so the neighbour is clipped: both must actually be drawn.
    x0, z = cols[2][0], 1.9
    p2, w2, m2, shift = lp * z, lw * z, margin * z, 31.0
    assert m2 < shift < p2 - w2 and shift + m2 > p2 - w2, (m2, shift, p2 - w2)
    y_line, ya, yb = top + 44, top + 116, top + 176
    lx, nx = x0 + p2, x0 + 2 * p2
    for k in range(4):
        if k == 1:
            line(lx, (y_line, ya), (yb, bottom), width=w2)
        else:
            line(x0 + k * p2, (y_line, bottom), width=w2)
    ca, cb = lx - m2 + shift, lx - m2 + shift + w2 + 2 * m2
    s.rect(lx, ya, ca - lx, yb - ya, "spacer", sw=0.9)  # the sliver
    s.rect(nx, ya, cb - nx, yb - ya, fill="surface", stroke="none")  # the bite out of the neighbour
    s.rect(ca, ya, cb - ca, yb - ya, "cut", sw=1.2, rx=2)
    s.rect(lx - m2, ya, w2 + 2 * m2, yb - ya, fill="none", stroke="ink2", sw=1.2, dash="4 3", rx=2)
    for x in (lx - m2, ca):
        s.line(x, top + 26, x, ya, "muted", 0.9)
    s.line(lx - m2, top + 26, ca, top + 26, "accent", 2.0, arrow="both")
    s.text(lx - m2, top + 14, "edge-placement error", size=P.NOTE, anchor="start", weight=600)
    y = (ya + yb) / 2
    for n, xc, xe in ((1, x0 + w2 + (p2 - w2 - m2) / 2 - 1, (lx + ca) / 2), (2, nx + w2 + (p2 - w2) / 2, cb + 2)):
        s.line(xc + math.copysign(10, xe - xc), y, xe, y, "ink", 1.2)
        s.circle(xe, y, 2.6, fill="ink", stroke="none")
        s.circle(xc, y, 10, fill="surface", stroke="ink", sw=1.2)
        s.text(xc, y + 5, str(n), size=P.NOTE, weight=600)
    s.text(x0, bottom + 24, "1  a sliver of the cut line survives", size=P.NOTE, anchor="start", color="ink2")
    s.text(x0, bottom + 45, "2  the neighbouring line is clipped", size=P.NOTE, anchor="start", color="ink2")
    P.key(s, P.X0, bottom + 84, [("fill", (s.fill("spacer"), s.stroke("spacer")), "spacer-defined line"), ("fill", (s.fill("cut"), s.stroke("cut")), "cut mask opening"),
                                 ("fill", (s.fill("via"), s.stroke("via")), "via mask opening"), ("dash", "ink2", "where the cut should be")])
    s.h = bottom + 94
    return s


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------
FIGURES = {
    "transistor-evolution": fig_transistor_evolution,
    "standard-cell": fig_standard_cell,
    "sadp-flow": fig_sadp,
    "sadp-flow-anim": fig_sadp_anim,
    "saqp-flow": fig_saqp,
    "pitch-walk": fig_pitch_walk,
    "lele-overlay": fig_lele_overlay,
    "backside-power": fig_backside_power,
    "anamorphic-field": fig_anamorphic_field,
    "pupil-orders": fig_pupil_orders,
    "stochastic-defects": fig_stochastic_defects,
    "euv-mask-stack": fig_euv_mask_stack,
    "nanosheet-flow": fig_nanosheet_flow,
    "cut-mask": fig_cut_mask,
}


#: Phone twins, ``<name>-narrow-{light,dark}.svg``.
TWINS = {"transistor-evolution": fig_transistor_evolution_narrow, "standard-cell": fig_standard_cell_narrow}


def write(name: str) -> list[Path]:
    fn, twin = FIGURES[name], TWINS.get(name)
    paths = K.write_pair(name, lambda t: fn(t).render(), OUT, narrow=twin and (lambda t: twin(t).render()))
    for p in paths:
        print("wrote", p.relative_to(registry.REPO))
    return paths


def _gen(name: str):
    def gen() -> list[Path]:
        return write(name)

    gen.__name__ = f"gen_{name.replace('-', '_')}"
    return gen


MP_ROWS = {"multiple patterning (SADP/SAQP)": "Multiple patterning (LELE, SADP, SAQP)",
           "multiple patterning (LELE)": "Multiple patterning (LELE, SADP, SAQP)"}
MP_TRAILER = "<em>Model: multiple patterning (SADP/SAQP) 🔶 (geometric).</em>"

SPECS = [
    dict(
        name="transistor-evolution", kind="schematic", pages=("nodes/index.md",),
        alt="Four schematic transistor cross-sections cut across the channel: planar MOSFET with the gate on top; "
            "FinFET with the gate over three sides of two fins; gate-all-around nanosheet with three stacked sheets "
            "fully surrounded by gate; CFET with nFET sheets stacked under pFET sheets inside one gate.",
        caption="<strong>Each architecture gives the gate more control over the channel.</strong> Planar → FinFET → "
                "nanosheet, then CFET stacks the two transistor types to save area. highuvlith does not model "
                "transistors. <em>Schematic, not to scale.</em>",
    ),
    dict(
        name="standard-cell", kind="schematic", pages=("nodes/index.md",),
        alt="Top view of a schematic standard cell: vertical gate lines at the contacted poly pitch, horizontal "
            "routing tracks at the minimum metal pitch, power rails top and bottom, pFET and nFET fins; dimension "
            "arrows mark CPP, MMP, a six-track cell height and a four-CPP cell width.",
        caption="<strong>A standard cell is a whole number of gate pitches wide and routing tracks tall.</strong> "
                "CPP and MMP set logic density; the cell height is the track count times the metal pitch. "
                "<em>Schematic, not to scale.</em>",
    ),
    dict(
        name="sadp-flow", kind="schematic", pages=("nodes/22-to-10nm.md",),
        alt="Five cross-section steps of self-aligned double patterning: mandrels at pitch P; conformal spacer film; "
            "etch-back leaves spacers on the mandrel sidewalls; mandrel pull leaves two spacer lines per mandrel at "
            "pitch P/2; transfer into the hard mask.",
        caption="<strong>Self-aligned double patterning.</strong> One lithography step prints mandrels at pitch P; a "
                "conformal spacer, an etch-back and a mandrel pull leave lines at P/2. " + MP_TRAILER,
        extra={"model_rows": MP_ROWS},
    ),
    dict(
        name="sadp-flow-anim", kind="anim", animated="svg",
        pages=("history/immersion-multipatterning.md",),
        alt="Animated cross-section of self-aligned double patterning: mandrels printed at pitch P, a conformal "
            "spacer film, an anisotropic etch-back, the mandrel pull and the transfer into the hard mask, one "
            "state fading into the next; the still shows the five steps as rows.",
        caption="<strong>Self-aligned double patterning, step by step.</strong> Ideal conformal spacers; no deposition "
                "or etch physics. " + MP_TRAILER,
        extra={"model_rows": MP_ROWS, "duration_ms": 13000, "loops": 3},
    ),
    dict(
        name="saqp-flow", kind="schematic", pages=("nodes/22-to-10nm.md",),
        alt="Four cross-section steps of self-aligned quadruple patterning: mandrels at pitch P; first spacers at P/2 "
            "after the mandrel pull; second spacers formed on the first spacers; first spacers removed, leaving lines "
            "at P/4.",
        caption="<strong>Self-aligned quadruple patterning.</strong> The spacer step repeated on the first spacers "
                "divides the lithographic pitch by four. " + MP_TRAILER,
        extra={"model_rows": MP_ROWS},
    ),
    dict(
        name="pitch-walk", kind="schematic", pages=("nodes/22-to-10nm.md",),
        alt="Three rows of SADP spacer lines. Nominal: core and gap spaces equal. Mandrel CD larger by delta: core "
            "spaces widen by delta and gap spaces shrink by delta. Spacer thicker by delta: lines widen and gap spaces "
            "shrink by two delta while core spaces stay the same.",
        caption="<strong>Pitch walk.</strong> A mandrel CD error widens the core spaces and narrows the gaps by the "
                "same amount; a spacer-thickness error narrows only the gaps, by twice the error. " + MP_TRAILER,
        extra={"model_rows": MP_ROWS},
    ),
    dict(
        name="lele-overlay", kind="schematic", pages=("nodes/22-to-10nm.md",),
        alt="Two rows of interleaved lines labelled A and B. With perfect overlay the spaces between A and B lines are "
            "equal; with an overlay error delta on mask B the spaces alternate between s minus delta and s plus delta.",
        caption="<strong>LELE double patterning.</strong> Each exposure prints twice the final pitch, but the second "
                "mask's overlay error goes straight into the spaces. "
                "<em>Model: multiple patterning (LELE) 🔶 (two exposures, sub-pixel overlay).</em>",
        extra={"model_rows": MP_ROWS},
    ),
    dict(
        name="backside-power", kind="schematic", pages=("nodes/3nm-and-2nm.md",),
        alt="Two schematic cross-sections. Front-side power delivery: power and signal wires share one metal stack "
            "above the transistors. Backside power delivery: the wafer is thinned, a power network on the back "
            "connects through nano through-silicon vias and the front metal stack carries only signals.",
        caption="<strong>Front-side versus backside power delivery.</strong> With the power network on the back of a "
                "thinned wafer, the front metal stack — and its lithography — carries only signals. "
                "<em>Schematic, not to scale.</em>",
    ),
    dict(
        name="anamorphic-field", kind="schematic", pages=("nodes/angstrom-era.md",),
        alt="A 104 by 132 mm reticle image area maps to a 26 by 33 mm full field at 4x/4x reduction for 0.33 NA, and "
            "to a 26 by 16.5 mm half field at 4x/8x reduction for 0.55 NA, where a larger die needs a second, "
            "stitched exposure.",
        caption="<strong>Anamorphic reduction halves the field.</strong> 4× across the scan and 8× along it lets "
                "High-NA optics keep today's reticles at the price of a 26 × 16.5 mm half field; field sizes from the "
                "IRDS 2023 lithography chapter. <em>Schematic, not to scale.</em>",
    ),
    dict(
        name="pupil-orders", kind="schematic", pages=("nodes/litho-math.md",),
        alt="Three pupil diagrams: on-axis illumination leaves the first diffraction orders outside the pupil; dipole "
            "illumination puts the zeroth and minus-first orders inside; at the limit the two orders sit at opposite "
            "pupil edges, spaced 2 NA, which gives k1 = 0.25.",
        caption="<strong>Where k₁ = 0.25 comes from.</strong> Two-beam imaging with the zeroth and a first diffraction "
                "order at opposite edges of the pupil; pupil radius = NA, orders spaced λ/p. "
                "<em>Closed form; not the engine.</em>",
    ),
    dict(
        name="stochastic-defects", kind="schematic", pages=("nodes/7-and-5nm.md",),
        alt="Illustrative sketch of stochastic printing failures: a contact-hole array with varying hole sizes, a "
            "missing contact and two merged contacts; dense lines with rough edges, a microbridge between two lines "
            "and a break in one line.",
        caption="<strong>Stochastic failure modes.</strong> Size variation, missing and merged contacts, rough edges, "
                "microbridges and breaks. Sizes and positions are illustrative, not simulated. "
                "<em>Schematic, not to scale.</em>",
    ),
    dict(
        name="euv-mask-stack", kind="schematic", pages=("nodes/7-and-5nm.md", "history/euv.md"),
        alt="Cross-section of an EUV mask: a low-expansion substrate, 40 to 50 Mo/Si bilayers under a Ru cap, a "
            "tantalum-based absorber on top, the 6-degree chief ray with the absorber's shadow hatched beside it, and "
            "a pellicle membrane above that the light crosses twice.",
        caption="<strong>An EUV mask is a mirror with a patterned absorber on top.</strong> 40–50 Mo/Si bilayers under "
                "a Ru cap reflect about 70 % at 13.5 nm; the 6° chief ray makes the tens-of-nanometre absorber cast a "
                "shadow, and a pellicle's transmission counts twice. The engine's mask is a thin transmittance map: no "
                "mask 3D, pellicles not modelled. <em>Schematic, not to scale.</em>",
    ),
    dict(
        name="nanosheet-flow", kind="schematic", pages=("nodes/3nm-and-2nm.md",),
        alt="Four cross-section steps of a nanosheet transistor: a Si/SiGe superlattice, the stack patterned into a "
            "ribbon, the SiGe released to leave suspended Si sheets, and the gate wrapped around every sheet; an inset "
            "contrasts whole fins with sheets of any width.",
        caption="<strong>How a nanosheet transistor is built.</strong> A Si/SiGe superlattice is patterned into "
                "ribbons, the SiGe is released and the gate wraps every sheet; unlike whole fins, the sheet width is a "
                "design variable. highuvlith does not model transistors. <em>Schematic, not to scale.</em>",
    ),
    dict(
        name="cut-mask", kind="schematic", pages=("nodes/22-to-10nm.md",),
        alt="Three top views: a regular spacer grating; cut masks removing line segments and via masks connecting "
            "lines to the level above; a cut shifted by a few nanometres that clips the neighbouring line and leaves "
            "a sliver, with the edge-placement error dimensioned.",
        caption="<strong>Cut, block and via masks carve the circuit out of a spacer grating.</strong> A cut that lands "
                "a few nanometres off clips the neighbouring line or leaves a sliver: cut overlay is part of the "
                "edge-placement budget. <em>Schematic, not to scale.</em>",
    ),
]

for _spec in SPECS:
    registry.register(registry.AssetSpec(
        group="nodes", subdir="nodes", fmt="svg", generator=_gen(_spec["name"]), narrow=_spec["name"] in TWINS,
        platform_independent=True, **_spec,
    ), module="make_node_schematics.py")


def check() -> list[str]:
    """Sizes and hygiene of every file this module writes (the registry's rules, applied locally)."""
    errors: list[str] = []
    for name in [*FIGURES, *(f"{twin}-narrow" for twin in TWINS)]:
        for theme in ("light", "dark"):
            p = OUT / f"{name}-{theme}.svg"
            if not p.exists():
                errors.append(f"{p.name}: missing")
                continue
            kb = p.stat().st_size / 1024
            cap = 120 if name.endswith("-anim") else 40 if name.endswith("-narrow") else 60
            if kb > cap:
                errors.append(f"{p.name}: {kb:.0f} KB over the {cap} KB cap")
            text = p.read_text(encoding="utf-8")
            if "<a " in text or "<script" in text:
                errors.append(f"{p.name}: contains <a> or <script>")
            if "@keyframes" in text and "prefers-reduced-motion" not in text:
                errors.append(f"{p.name}: animated without the reduced-motion rule")
    return errors


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--check" in argv:
        errs = check()
        for e in errs:
            print("error:", e)
        print(f"make_node_schematics --check: {len(errs)} error(s)")
        return 1 if errs else 0
    names = [n for n in FIGURES if not argv or any(a in n for a in argv)]
    OUT.mkdir(parents=True, exist_ok=True)
    for name in names:
        write(name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
