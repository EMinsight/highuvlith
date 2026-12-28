"""What the explorers' fallback figures share: the live charts' look on a plate (``svgkit.PLATE_W`` units wide).

Where JavaScript does not run (github.com, print) a figure stands in for the explorer, so it is drawn the way
``linePlot`` in ``docs/javascripts/playground.js`` draws: no frame, hairlines at the y ticks, the y label above the
panel at its left edge, the x label under the right end of the axis, names beside the curves in ink, and an amber
pointer under the axis at the current setting. The series colours are read from ``docs/stylesheets/explore.css``, so
a figure and its explorer cannot drift apart. Standard library only.
"""

from __future__ import annotations

import math
import re
from typing import Callable, Sequence

import registry
import svgkit as K

_CSS = (registry.DOCS / "stylesheets" / "explore.css").read_text(encoding="utf-8")
_SLOT = re.compile(r"--huv-series-(\d): (#[0-9a-f]{6});")
_FOUND = _SLOT.findall(_CSS)
if [int(n) for n, _hex in _FOUND] != 2 * list(range(1, 9)):
    raise ValueError("explore.css: expected --huv-series-1 … -8 once for the light scheme, then once for the dark")

#: scheme -> {slot: colour}: the explorers' eight series slots
SERIES = {"light": {int(n): c for n, c in _FOUND[:8]}, "dark": {int(n): c for n, c in _FOUND[8:]}}


def num(v: float) -> str:
    """A tick number with a true minus sign."""
    return f"{v:g}".replace("-", "−")


class Panel(K.Plot):
    """A chart as the explorers draw it, on linear or log axes."""

    def __init__(self, svg: K.Svg, x: float, y: float, w: float, h: float, xlim, ylim, *, xlog=False, ylog=False):
        super().__init__(svg, x, y, w, h, xlim, ylim)
        self.xlog, self.ylog = xlog, ylog

    @staticmethod
    def _part(v: float, lim, log: bool) -> float:
        if log:
            v, lim = math.log10(v), (math.log10(lim[0]), math.log10(lim[1]))
        return (v - lim[0]) / (lim[1] - lim[0])

    def px(self, v: float) -> float:
        return self.x + self._part(v, self.xlim, self.xlog) * self.w

    def py(self, v: float) -> float:
        return self.y + self.h - self._part(v, self.ylim, self.ylog) * self.h

    def frame(self, xticks: Sequence[float], yticks: Sequence[float], xlabel: str | None, ylabel: str, *, left: float,
              xfmt: Callable[[float], str] = num, yfmt: Callable[[float], str] = num) -> None:
        """Grid, axis, ticks and labels; ``left`` is the column's edge, where the y label starts."""
        self.svg.rich(left, self.y - 13, ylabel, color="muted")
        self.yaxis([(v, yfmt(v)) for v in yticks])
        base = self.y + self.h
        self.svg.line(self.x, base, self.x + self.w, base, "axis", 1.0)
        if xlabel is None:  # a panel that shares the axis of the one below it
            return
        for v in xticks:  # the numbers hang low enough for the pointer to fit between them and the axis
            self.svg.line(self.px(v), base, self.px(v), base + 4, "axis", 1.0)
            self.svg.rich(self.px(v), base + 21, xfmt(v), anchor="middle", color="muted")
        self.svg.rich(self.x + self.w, base + 41, xlabel, anchor="end", color="ink2")

    def curve(self, pts: Sequence[tuple[float, float | None]], color: str, sw: float = 2.0, **kw) -> None:
        """A line through ``pts``, cut exactly where it leaves the panel through its top or bottom; None is a gap."""
        lo, hi = self.ylim
        run: list[tuple[float, float]] = []
        prev = None

        def flush():
            if len(run) > 1:
                super(Panel, self).curve(run, color, sw, **kw)
            run.clear()

        for xv, yv in pts:
            if yv is None:
                flush()
                prev = None
                continue
            if prev is not None:
                (xp, yp), edge = prev, lambda e: (prev[0] + (xv - prev[0]) * (e - prev[1]) / (yv - prev[1]), e)
                if (yp < lo) != (yv < lo):
                    run.append(edge(lo))
                if (yp > hi) != (yv > hi):
                    run.append(edge(hi))
            if lo <= yv <= hi:
                run.append((xv, yv))
            else:
                flush()
            prev = (xv, yv)
        flush()

    def between(self, xs: Sequence[float], lower: Sequence[float], upper: Sequence[float], fill: str) -> None:
        """The area between two curves, cut at the panel's limits."""
        lo, hi = self.ylim
        ring = [(self.px(x), self.py(min(hi, max(lo, v)))) for x, v in zip(xs, upper)]
        ring += [(self.px(x), self.py(min(hi, max(lo, v)))) for x, v in reversed(list(zip(xs, lower)))]
        self.svg.polyline(ring, "none", 0, fill=fill, close=True)

    def strips(self, spans: Sequence[tuple[float, float]], fill: str) -> None:
        """Vertical bands over the panel's height, cut at its x limits."""
        for a, b in spans:
            x0, x1 = self.px(max(a, self.xlim[0])), self.px(min(b, self.xlim[1]))
            self.svg.rect(x0, self.y, x1 - x0, self.h, fill=fill, stroke="none")

    def name(self, xv: float, yv: float, text: str, dx: float = 0, dy: float = 0, anchor: str = "start",
             color: str = "ink", *, on: str = "surface") -> None:
        """A label beside the point (xv, yv), offset in units and centred on it by height; ``on`` is its ground."""
        self.svg.rich(self.px(xv) + dx, self.py(yv) + dy + 0.35 * K.NOTE, text, anchor=anchor, color=color, halo=on)

    def dot(self, xv: float, yv: float, color: str, *, hollow: bool = False, r: float = 5) -> None:
        self.svg.circle(self.px(xv), self.py(yv), r, fill="surface" if hollow else color, stroke=color if hollow else "surface",
                        sw=1.8 if hollow else 1.5)

    def href(self, yv: float, *, dash: str = "4 4") -> None:
        """A dashed reference line across the panel."""
        self.svg.line(self.x, self.py(yv), self.x + self.w, self.py(yv), "muted", 1.0, dash=dash)

    def vref(self, xv: float, *, dash: str = "4 4") -> None:
        """A dashed reference line up the panel."""
        self.svg.line(self.px(xv), self.y, self.px(xv), self.y + self.h, "muted", 1.0, dash=dash)

    def pointer(self, xv: float) -> None:
        """The amber mark under the axis at the current setting."""
        self.svg.path(f"M{K.fmt(self.px(xv))},{K.fmt(self.y + self.h + 1.5)} l3.8,5.8 h-7.6 z", fill="accent", stroke="none", sw=0)
