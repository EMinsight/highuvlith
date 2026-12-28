"""Layout shared by the History, Process Nodes and Future figures: one width, one set of type sizes, one kind of axis.

``svgkit`` draws shapes; this module says where things go. Every drawing is :data:`W` units wide, so a size means the
same thing in all of them (one unit is 0.8 px in a figure card of the site), text starts at :data:`X0` and nothing
passes :data:`X1`. Headings and notes are set flush left, as in a book plate, because centred paragraphs have no edge
for the eye to return to.

The charts are drawn here as well (:class:`Axes`), not with matplotlib: labels are placed by hand where they
clear the data, the type is the type of the schematics beside them, and the output is byte-identical on every platform.

Standard library only.
"""

from __future__ import annotations

import math
from typing import Sequence

import svgkit as K

W = 960
X0, X1 = 12, 948  #: left and right text edges
HEAD, BODY, NOTE = 18, 16.5, 15.5  #: panel headings; names of things; everything that explains them
LEAD = 1.3  #: line height
TOP = 30  #: baseline of a panel heading that hangs from a hairline at the drawing's upper edge

#: The phone twins are 600 units wide and shown about 360 px wide: 19 units there are the size of NOTE on the desktop.
NW, NX0, NX1 = 600, 8, 592
NHEAD, NBODY, NNOTE = 21, 19.5, 18


def columns(n: int, gap: float = 36, x0: float = X0, x1: float = X1) -> list[tuple[float, float]]:
    """``n`` equal columns between two edges as (left edge, width)."""
    w = (x1 - x0 - gap * (n - 1)) / n
    return [(x0 + i * (w + gap), w) for i in range(n)]


def rows_of(text: str | Sequence[str]) -> list[str]:
    return text.split("\n") if isinstance(text, str) else list(text)


def block(s: K.Svg, x: float, y: float, text: str | Sequence[str], size: float = NOTE, color: str = "ink2",
          anchor: str = "start", lead: float = LEAD, **kw) -> float:
    """Several lines of text, the first baseline at ``y``; returns the last baseline."""
    rows = rows_of(text)
    for i, row in enumerate(rows):
        s.text(x, y + i * size * lead, row, size=size, anchor=anchor, color=color, **kw)
    return y + (len(rows) - 1) * size * lead


def heading(s: K.Svg, x: float, y: float, text: str, note: str | Sequence[str] | None = None, size: float = HEAD,
            w: float | None = None) -> float:
    """A panel heading with an optional note under it; returns the last baseline.

    ``w`` opens the panel with a hairline over its column, as ``Svg.heading`` does: the first heading's baseline is then :data:`TOP`.
    """
    if w:
        s.line(x, y - TOP + 1, x + w, y - TOP + 1, "axis", 1.0)
    s.text(x, y, text, size=size, anchor="start", weight=600)
    return block(s, x, y + 23, note) if note else y


def opening(s: K.Svg, text: str, note: str | None = None, y: float = TOP) -> None:
    """The first line of a chart: a hairline over the full width, what the chart shows, and at the right edge a quieter remark."""
    heading(s, X0, y, text, w=X1 - X0)
    if note:
        s.text(X1, y, note, size=NOTE, anchor="end", color="muted")


def rule(s: K.Svg, y: float, x0: float = X0, x1: float = X1, color: str = "grid", sw: float = 1.0) -> None:
    s.line(x0, y, x1, y, color, sw)


def span(s: K.Svg, x1: float, y1: float, x2: float, y2: float) -> None:
    """A dimension line whose name the caller sets: ``Svg.dim_h`` without the label, or, with ``x1 == x2``, ``Svg.dim_v``."""
    s.line(x1, y1, x2, y2, "ink2", 1.1, arrow="both")
    dx, dy = (6, 0) if x1 == x2 else (0, 6)
    for x, y in ((x1, y1), (x2, y2)):
        s.line(x - dx, y - dy, x + dx, y + dy, "ink2", 1.0)


def mark(s: K.Svg, x: float, y: float, color: str, shape: str = "o", r: float = 5.0, hollow: bool = False,
         dash: str | None = None) -> None:
    """A data mark: filled with a ring in the card colour, so overlapping marks stay apart, or hollow."""
    paint = dict(fill="surface", stroke=color, sw=1.8, dash=dash) if hollow else dict(fill=color, stroke="surface", sw=1.5)
    if shape == "o":
        s.circle(x, y, r, **paint)
    elif shape == "s":
        a = r * 0.92
        s.rect(x - a, y - a, 2 * a, 2 * a, rx=1, **paint)
    elif shape == "D":
        a = r * 1.28
        paint["fill"] = s.c(paint["fill"])
        s.polyline([(x, y - a), (x + a, y), (x, y + a), (x - a, y)], paint["stroke"], paint["sw"], fill=paint["fill"],
                   dash=paint.get("dash"), close=True)
    else:
        raise ValueError(f"unknown mark {shape!r}")


def key(s: K.Svg, x: float, y: float, items: Sequence[tuple], size: float = NOTE, gap: float = 26, color: str = "ink2") -> float:
    """A one-line key from ``x``; returns its right end.

    Items are ``(kind, paint, label)``: ``dot``, ``square``, ``diamond`` and their ``-open`` forms take a colour; ``line`` and
    ``dash`` a colour; ``fill`` a material, a colour or a ready ``(fill, stroke)`` pair.
    """
    shapes = {"dot": "o", "square": "s", "diamond": "D"}
    for kind, paint, label in items:
        cy = y - size * 0.34
        base = kind.removesuffix("-open")
        if base in shapes:
            mark(s, x + 6, cy, paint, shapes[base], hollow=kind.endswith("-open"))
            adv = 18.0
        elif kind in ("line", "dash"):
            s.line(x, cy, x + 22, cy, paint, 2.2, dash="5 4" if kind == "dash" else None)
            adv = 30.0
        elif kind == "fill":
            if isinstance(paint, tuple):
                s.rect(x, cy - 6, 18, 12, fill=paint[0], stroke=paint[1], sw=1.0, rx=2)
            elif paint in s.t["material"]:
                s.rect(x, cy - 6, 18, 12, paint, sw=1.0, rx=2)
            else:
                s.rect(x, cy - 6, 18, 12, fill=paint, stroke="none", rx=2)
            adv = 26.0
        else:
            raise ValueError(f"unknown key mark {kind!r}")
        s.text(x + adv, y, label, size=size, anchor="start", color=color)
        x += adv + K.text_width(label, size) * 0.94 + gap
    return x - gap


class Axes:
    """A plot area: the two scales, a hairline grid with its labels, lines and marks in data units.

    ``log`` names the logarithmic axes (``""``, ``"x"``, ``"y"`` or ``"xy"``). What an axis shows is written flush left above the
    plot (:func:`opening` or :func:`heading`) or under it (:meth:`xtitle`), never turned on its side.
    """

    def __init__(self, s: K.Svg, x: float, y: float, w: float, h: float, xlim: tuple[float, float], ylim: tuple[float, float],
                 log: str = ""):
        self.s, self.x, self.y, self.w, self.h = s, x, y, w, h
        self.xlim, self.ylim, self.log = xlim, ylim, log

    @staticmethod
    def _t(v: float, lim: tuple[float, float], log: bool) -> float:
        a, b = lim
        return (math.log(v / a) / math.log(b / a)) if log else (v - a) / (b - a)

    def px(self, v: float) -> float:
        return self.x + self.w * self._t(v, self.xlim, "x" in self.log)

    def py(self, v: float) -> float:
        return self.y + self.h * (1 - self._t(v, self.ylim, "y" in self.log))

    def ygrid(self, ticks: Sequence[float], labels: Sequence[str] | None = None, *, size: float = NOTE, base: bool = True) -> None:
        """Horizontal hairlines with labels in the left gutter; ``base`` draws the plot's lower edge as the axis."""
        for v, lab in zip(ticks, labels or [f"{t:g}" for t in ticks]):
            y = self.py(v)
            self.s.line(self.x, y, self.x + self.w, y, "grid", 1.0)
            if lab:
                self.s.text(self.x - 10, y + size * 0.35, lab, size=size, anchor="end", color="muted")
        if base:
            self.s.line(self.x, self.y + self.h, self.x + self.w, self.y + self.h, "axis", 1.2)

    def xaxis(self, ticks: Sequence[float], labels: Sequence[str] | None = None, *, size: float = NOTE, grid: bool = False) -> None:
        yb = self.y + self.h
        for v, lab in zip(ticks, labels or [f"{t:g}" for t in ticks]):
            x = self.px(v)
            if grid:
                self.s.line(x, self.y, x, yb, "grid", 1.0)
            self.s.line(x, yb, x, yb + 5, "axis", 1.0)
            if lab:
                self.s.text(x, yb + 7 + size, lab, size=size, color="muted")

    def xtitle(self, text: str, *, size: float = NOTE, anchor: str = "start") -> None:
        x = self.x if anchor == "start" else self.x + self.w
        self.s.text(x, self.y + self.h + 14 + 2.3 * size, text, size=size, anchor=anchor, color="ink2")

    def refline(self, v: float, label: str | None = None, *, side: str = "start", above: bool = True, size: float = NOTE) -> None:
        """A dashed horizontal limit with its name beside it, off the line."""
        y = self.py(v)
        self.s.line(self.x, y, self.x + self.w, y, "ink2", 1.3, dash="6 4")
        if label:
            x = self.x + 8 if side == "start" else self.x + self.w - 4
            self.s.text(x, y - 7 if above else y + size + 3, label, size=size, anchor=side, color="ink2", halo=True)

    def curve(self, points: Sequence[tuple[float, float]], color: str, sw: float = 2.2, *, dash: str | None = None,
              opacity: float | None = None, cls: str | None = None) -> None:
        self.s.polyline([(self.px(a), self.py(b)) for a, b in points], color, sw, dash=dash, opacity=opacity, cls=cls)

    def mark(self, vx: float, vy: float, color: str, shape: str = "o", **kw) -> None:
        mark(self.s, self.px(vx), self.py(vy), color, shape, **kw)

    def range(self, vx: float, lo: float, hi: float, color: str, cap: float = 7.0) -> None:
        """The range of values behind a mark, with caps wide enough to show when the mark covers the bar."""
        x, ya, yb = self.px(vx), self.py(lo), self.py(hi)
        self.s.line(x, ya, x, yb, color, 1.6)
        for y in (ya, yb):
            self.s.line(x - cap, y, x + cap, y, color, 1.6)

    def note(self, vx: float, vy: float, text: str | Sequence[str], dx: float, dy: float, *, anchor: str = "start", size: float = NOTE,
             color: str = "ink2", line: bool | None = None, r: float = 8.0, **kw) -> None:
        """A label at (``dx``, ``dy``) units from a data point, the offset reaching the first line's middle.

        A label that stands more than 24 units clear of its mark gets a leader (``line`` overrides that), upright when the
        label starts or ends within 10 units of the point.
        """
        x, y = self.px(vx), self.py(vy)
        tx, ty = x + dx, y + dy
        rows = rows_of(text)
        block(self.s, tx, ty + size * 0.35, rows, size=size, color=color, anchor=anchor, halo=True, **kw)
        if not (line if line is not None else math.hypot(dx, dy) > 24):
            return
        if abs(dx) <= 10 or anchor == "middle":
            last = ty + (len(rows) - 1) * size * LEAD
            self.s.leader(x, last + size * 0.6 if dy < 0 else ty - size * 0.75, x, y - r if dy < 0 else y + r, dot=False)
            return
        lx = tx - 5 if anchor == "start" else tx + 5
        d = math.hypot(x - lx, y - ty)
        self.s.leader(lx, ty, x - (x - lx) / d * r, y - (y - ty) / d * r, dot=False)
