#!/usr/bin/env python3
"""The six source-cluster plates, one per navigation cluster of ``Sources``.

Every family page of a cluster embeds its plate as the *Mechanism* slot of its Physics Strip (the engine slot
beside it is ``fig_sources.py`` / ``fig_sources_b.py``). A plate stacks one lane per family. A lane is a line that
runs from the pump to the illuminator pupil through one pictogram per step: pump light and electrons in ink, the
emitted light in the colour of its wavelength from the point where it is born, and spectra standing on the line as
a measurement made there. The pupil shows the engine default of the family's preset
(``SourceConfig.<preset>().illumination()``, which ``--check`` compares when the extension imports); the lab
white-beam lanes end on a mask and a resist, because a shadow print has no pupil.

* ``sources-cluster-excimer``: the excimer laser and the mercury arc lamp;
* ``sources-cluster-plasma``: laser-produced and discharge-produced plasma, both rated at the intermediate focus;
* ``sources-cluster-accelerator``: synchrotron, laser-plasma FEL and Smith-Purcell radiation;
* ``sources-cluster-tabletop``: high harmonics and the plasma soft-X-ray laser;
* ``sources-cluster-labxray``: the X-ray tube and the betatron source;
* ``sources-cluster-quantum``: the entangled-photon source and what it still lacks.

Standard library only (through ``svgkit``), so the nightly can regenerate and compare the files byte for byte.

    python docs/figures/diagrams/make_source_schematics.py              # write all six pairs
    python docs/figures/diagrams/make_source_schematics.py plasma       # only the names matching
    python docs/figures/diagrams/make_source_schematics.py --check      # self-checks (+ engine pupils)
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Callable, NamedTuple

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import registry  # noqa: E402
import svgkit as K  # noqa: E402

OUT = registry.IMAGES / "diagrams"
GENERATOR = "docs/figures/diagrams/make_source_schematics.py"
MODULE = "make_source_schematics.py"
W = K.PLATE_W

TRAILER = "<em>Schematic, not to scale.</em>"

#: lane key -> (preset factory, kwargs, shape, sigma, coherent fraction or None)
PUPILS = {
    "excimer": ("f2_laser", {}, "conventional", 0.7, None),
    "lamp": ("hg_i_line", {}, "conventional", 0.7, None),
    "lpp": ("lpp_sn_13nm5", {}, "conventional", 0.9, None),
    "dpp": ("dpp_sn_13nm5", {}, "conventional", 0.9, None),
    "synchrotron": ("synchrotron_compact_euv", {}, "coherent_gaussian", 0.1678, 0.0888),
    "lpa-fel": ("lpa_fel_bella_25nm", {}, "conventional", 0.7, 0.9),
    "smith-purcell": ("smith_purcell", {}, "conventional", 0.7, None),
    "hhg": ("hhg_ne_13nm5", {}, "coherent_gaussian", 0.0527, 0.9),
    "sxrl": ("sxrl_ag_13nm9", {}, "coherent_gaussian", 0.1118, 0.2),
    "xray-tube": ("xray_tube", {}, "conventional", 1.0, None),
    "betatron": ("betatron", {}, "conventional", 1.0, None),
    "noon": ("entangled_noon", {}, "coherent_gaussian", 0.05, 1.0),
}


# ---------------------------------------------------------------------------
# Pictograms: each is drawn from its left edge x around the lane's axis y, in a box 64 wide and 68 high.
# It returns where the line that runs through the lane arrives and leaves (offsets from x). Apparatus is
# drawn in ink; the colour ``c`` is that of the light the lane is about and marks nothing else.
# ---------------------------------------------------------------------------

BOX = 64.0


def _poly(s, pts, fill, stroke="none", sw=0.0):
    s.polyline(pts, stroke, sw, fill=fill, close=True)


def _laser(label):
    def icon(s, x, y, c):
        s.rect(x, y - 13, 46, 26, fill=s.tint("ink", 0.10), stroke="ink2", sw=1.3, rx=2)
        s.rect(x + 46, y - 5, 4, 10, fill="ink2", stroke="none")
        s.rich(x + 23, y + 4.7, label, anchor="middle", color="ink", weight=600)
        return 0, 52
    return icon


def _cavity(s, x, y, c):
    """An excimer chamber: the discharge between two long electrodes, a mirror at each end."""
    s.rect(x + 6, y - 15, 52, 30, fill=s.tint(c, 0.22), stroke="none")
    for k in range(5):
        px = x + 13 + 9.5 * k
        s.polyline([(px, y - 14), (px - 2.5, y - 5), (px + 2.5, y + 4), (px, y + 14)], c, 1.2)
    for ya in (y - 23, y + 15):
        s.rect(x + 10, ya, 44, 8, fill=s.tint("ink", 0.55), stroke="none")
    for px in (x + 1, x + 61):
        s.line(px, y - 15, px, y + 15, "ink", 2.0)
    return 0, 64


def _lamp(s, x, y, c):
    """A short-arc lamp: two electrodes in a quartz bulb."""
    cx = x + 37
    s.ellipse(cx, y, 17, 14, fill=s.tint(c, 0.20), stroke="ink2", sw=1.3)
    for side in (-1, 1):
        s.rect(cx + side * 27 - 10, y - 4, 20, 8, fill=s.tint("ink", 0.55), stroke="none")
        s.line(cx + side * 18, y, cx + side * 6, y, "ink", 2.4)
    s.circle(cx, y, 4.2, fill=c, stroke="none")
    for a in (50, 90, 130, 230, 270, 310):
        r = math.radians(a)
        s.line(cx + 20 * math.cos(r), y - 18 * math.sin(r), cx + 27 * math.cos(r), y - 26 * math.sin(r), c, 1.4)
    return 0, 74


def _base(s, x, y):
    """The baseline of a small graph that stands on the lane's line; returns its height."""
    s.line(x, y - 10, x + BOX, y - 10, "axis", 1.0)
    return y - 10


def _curve(s, x, y, c, f, sw=1.8, n=64):
    """The graph of ``f`` (0 to 1 on 0 to 1); returns the height of its baseline."""
    y0 = _base(s, x, y)
    s.polyline([(x + BOX * i / n, y0 - 30 * f(i / n)) for i in range(n + 1)], c, sw)
    return y0


def _gauss(u, at, half):
    """A Gaussian of height 1 whose half maximum lies ``half`` from its centre."""
    return math.exp(-math.log(2) * ((u - at) / half) ** 2)


def _broad(s, x, y, c):
    _curve(s, x, y, c, lambda u: _gauss(u, 0.5, 0.17))
    return 0, BOX


def _narrow(mark=None):
    """One line; ``mark`` names the width drawn on it."""
    def icon(s, x, y, c):
        y0 = _curve(s, x, y, c, lambda u: _gauss(u, 0.36, 0.055), n=100)
        if mark:
            m = x + 0.36 * BOX
            s.line(m - 3.5, y0 - 15, m + 3.5, y0 - 15, "ink", 1.2)
            s.rich(m + 9, y0 - 11, mark, color="ink")
        return 0, BOX
    return icon


def _e95(s, x, y, c):
    """A line whose central 95 % of energy is washed, its width named."""
    f = lambda u: 1 / (1 + ((u - 0.36) / 0.045) ** 2)  # noqa: E731
    y0 = _base(s, x, y)
    pts = [(x + BOX * (0.36 + k / 100), y0 - 30 * f(0.36 + k / 100)) for k in range(-22, 23, 2)]
    _poly(s, [(pts[0][0], y0), *pts, (pts[-1][0], y0)], s.tint(c, 0.35))
    s.polyline([(x + BOX * i / 100, y0 - 30 * f(i / 100)) for i in range(0, 101, 2)], c, 1.8)
    s.rich(x + 0.36 * BOX + 9, y0 - 15, "E95", color="ink")
    return 0, BOX


HG_LINES = ((253.7, 0.9), (313.2, 0.55), (365.0, 1.0), (404.7, 0.55), (435.8, 0.85), (546.1, 0.8), (577.0, 0.6))  # nm, sketched height


def _hg_lines(s, x, y, c):
    y0 = _curve(s, x, y, "muted", lambda u: 0.10 + 0.10 * _gauss(u, 0.45, 0.35), sw=1.2)
    for nm, h in HG_LINES:
        px = x + BOX * (nm - 235) / (600 - 235)
        s.line(px, y0, px, y0 - 30 * h, c if nm == 365.0 else "ink2", 2.0)
    return 0, BOX


def _prisms(s, x, y, c):
    """A line-narrowing module: two prisms widen the beam onto a grating."""
    _poly(s, [(x + 2, y + 14), (x + 12, y - 14), (x + 17, y + 14)], s.tint("ink", 0.12), "ink2", 1.2)
    _poly(s, [(x + 20, y + 20), (x + 33, y - 20), (x + 39, y + 20)], s.tint("ink", 0.12), "ink2", 1.2)
    _poly(s, [(x + 48, y + 26), (x + 58, y - 26), (x + 64, y - 26), (x + 64, y + 26)], s.tint("ink", 0.32))
    s.polyline([(x + 48 + 10 * k / 14 - (3 if k % 2 else 0), y + 26 - 52 * k / 14) for k in range(15)], "ink", 1.3)
    return 0, 66


def _lens(n):
    def icon(s, x, y, c):
        """A refractive column of ``n`` elements: the beam enters wide and leaves converging."""
        s.polyline([(x - 4, y - 17), (x + 6, y - 20), (x + 60, y - 9)], c, 1.3)
        s.polyline([(x - 4, y + 17), (x + 6, y + 20), (x + 60, y + 9)], c, 1.3)
        for k in range(n):
            px, h, b = x + 8 + 48 * k / (n - 1), 27 - 13 * k / (n - 1), 5 if k % 2 == 0 else -3
            t = 3.0 if b > 0 else 4.5
            s.path(f"M{K.fmt(px - t)},{K.fmt(y - h)} Q{K.fmt(px - t - 2 * b)},{K.fmt(y)} {K.fmt(px - t)},{K.fmt(y + h)} "
                   f"L{K.fmt(px + t)},{K.fmt(y + h)} Q{K.fmt(px + t + 2 * b)},{K.fmt(y)} {K.fmt(px + t)},{K.fmt(y - h)} Z",
                   fill=s.tint("ink", 0.12), stroke="ink2", sw=1.2)
        return 0, 60
    return icon


def _filter(s, x, y, c):
    """An interference filter: many lines arrive, one leaves."""
    s.rect(x + 28, y - 28, 8, 56, fill=s.tint("ink", 0.20), stroke="ink2", sw=1.2)
    for dy in (-20, -10, 10, 20):
        s.line(x, y + dy, x + 25, y + dy, "muted", 1.3)
    s.line(x, y, x + 25, y, c, 2.0)
    return 0, 37


def _droplet(s, x, y, c):
    _poly(s, [(x + 24, y - 34), (x + 38, y - 34), (x + 33, y - 27), (x + 29, y - 27)], s.tint("ink", 0.55))
    for dy in (-20, -10, 11, 21, 31):
        s.circle(x + 31, y + dy, 2.6, fill=s.tint("ink", 0.55), stroke="none")
    s.circle(x + 31, y, 5.4, fill="ink", stroke="none")
    s.rich(x + 42, y - 12, "Sn", color="ink")
    return 24, 40


def _plasma(s, x, y, c):
    for r, f in ((21, 0.16), (13.5, 0.42), (6.5, 1.0)):
        s.circle(x + 31, y, r, fill=s.tint(c, f), stroke="none")
    for a in range(0, 360, 45):
        r = math.radians(a + 22.5)
        s.line(x + 31 + 24 * math.cos(r), y - 24 * math.sin(r), x + 31 + 31 * math.cos(r), y - 31 * math.sin(r), c, 1.5)
    return 6, 56


def _uta(s, x, y, c):
    """The emission band of a tin plasma, its central 2 % filled."""
    f = lambda u: _gauss(u, 0.48, 0.20) * (1 + 0.10 * math.sin(38 * u))  # noqa: E731
    y0 = _base(s, x, y)
    band = [(x + BOX * k / 100, y0 - 28 * f(k / 100)) for k in range(41, 56, 2)]
    _poly(s, [(band[0][0], y0), *band, (band[-1][0], y0)], c)
    s.polyline([(x + BOX * i / 64, y0 - 28 * f(i / 64)) for i in range(65)], c, 1.6)
    return 0, BOX


def _collector(s, x, y, c):
    """A normal-incidence ellipsoid: light from the plasma at the first focus returns to the second."""
    for dy in (-24, -13, 13, 24):
        px = x + 6 + dy * dy / 62
        s.line(x + 27, y, px, y + dy, c, 1.1)
        s.line(px, y + dy, x + 78, y, c, 1.1)
    s.path(f"M{K.fmt(x + 15.5)},{K.fmt(y - 28)} Q{K.fmt(x - 4)},{K.fmt(y)} {K.fmt(x + 15.5)},{K.fmt(y + 28)}", stroke="ink", sw=3.4, cap="butt")
    s.circle(x + 27, y, 3.0, fill=c, stroke="none")
    return None, 78


def _focus(s, x, y, c):
    """The intermediate focus: a pinhole the whole cone passes."""
    _poly(s, [(x, y - 17), (x + 60, y + 17), (x + 60, y - 17), (x, y + 17)], s.tint(c, 0.20))
    s.line(x, y - 17, x + 60, y + 17, c, 1.2)
    s.line(x, y + 17, x + 60, y - 17, c, 1.2)
    for a, b in ((-30, -3.5), (3.5, 30)):
        s.line(x + 30, y + a, x + 30, y + b, "ink", 3.0)
    return None, 60


def _capacitor(s, x, y, c):
    """The energy store and the two leads that feed the electrodes of the next station."""
    for a, b in ((-24, -5), (5, 24)):
        s.line(x + 20, y + a, x + 20, y + b, "ink", 1.6)
    s.line(x + 4, y - 5, x + 36, y - 5, "ink", 3.0)
    s.line(x + 4, y + 5, x + 36, y + 5, "ink", 3.0)
    for dy in (-24, 24):
        s.line(x + 20, y + dy, x + 128, y + dy, "ink", 1.6)
    s.rich(x + 38, y - 10, "+", color="ink")
    s.rich(x + 38, y + 19, "−", color="ink")
    return None, None


def _pinch(s, x, y, c):
    """A discharge squeezed by its own field: J down the column, J × B inwards."""
    for ya in (y - 30, y + 20):
        s.rect(x + 8, ya, 44, 10, fill=s.tint("ink", 0.55), stroke="none")
    s.path(f"M{K.fmt(x + 18)},{K.fmt(y - 20)} Q{K.fmt(x + 28)},{K.fmt(y)} {K.fmt(x + 18)},{K.fmt(y + 20)} L{K.fmt(x + 42)},{K.fmt(y + 20)} "
           f"Q{K.fmt(x + 32)},{K.fmt(y)} {K.fmt(x + 42)},{K.fmt(y - 20)} Z", fill=s.tint(c, 0.55), stroke="none")
    s.line(x + 8, y, x + 21, y, "ink", 1.4, arrow="end")
    s.line(x + 52, y, x + 39, y, "ink", 1.4, arrow="end")
    s.rich(x + 57, y - 13, "J × B", color="ink")
    return None, None


def _column(dims):
    def icon(s, x, y, c):
        """A plasma column seen from the side."""
        s.rect(x + 3, y - 9, 54, 18, fill=s.tint(c, 0.30), stroke="none", rx=9)
        s.rect(x + 9, y - 3.5, 42, 7, fill=c, stroke="none", rx=3.5)
        if dims:
            s.line(x + 4, y + 19, x + 56, y + 19, "ink2", 1.0, arrow="both")
            s.rich(x + 30, y + 34, "*l*", anchor="middle", color="ink")
            s.line(x + 62, y - 9, x + 68, y - 9, "ink2", 1.0)
            s.line(x + 62, y + 9, x + 68, y + 9, "ink2", 1.0)
            s.rich(x + 71, y + 4.5, "*d*", color="ink")
        else:
            for dy in (-15, 15):
                s.line(x, y + dy, x + 60, y + dy, "ink", 2.4)
        return 0, 86 if dims else 62
    return icon


def _shells(s, x, y, c):
    """A foil debris trap, then nested grazing shells that bend the light to the focus."""
    for dy in range(-24, 25, 8):
        s.line(x, y + dy, x + 11, y + dy, "ink2", 1.5)
    for h in (25, 18, 11):
        for side in (-1, 1):
            s.line(x + 12, y + side * h * 0.86, x + 24, y + side * h, c, 1.1)
            s.line(x + 44, y + side * h * 0.86, x + 78, y, c, 1.1)
            s.path(f"M{K.fmt(x + 20)},{K.fmt(y + side * h * 0.98)} Q{K.fmt(x + 32)},{K.fmt(y + side * h * 1.04)} {K.fmt(x + 46)},{K.fmt(y + side * h * 0.82)}",
                   stroke="ink", sw=2.0)
    return None, 78


def _etendue(s, x, y, c):
    """An aperture that passes only part of the light."""
    for dy in (-22, -14, 14, 22):
        s.line(x, y + dy, x + 26, y + dy, c, 1.3, opacity=0.55)
    for dy in (-6, 0, 6):
        s.line(x, y + dy, x + 58, y + dy * 0.55, c, 1.6)
    for a, b in ((-30, -9), (9, 30)):
        s.line(x + 30, y + a, x + 30, y + b, "ink", 3.4)
    return None, 60


def _ring(s, x, y, c):
    """A storage ring touching the lane's axis: the electrons leave along the tangent."""
    cx, cy, r = x + 24, y + 17, 17.0
    s.circle(cx, cy, r, fill="none", stroke="ink2", sw=1.4)
    for a in (30, 90, 150, 210, 270, 330):
        t = math.radians(a)
        dx, dy = 6.5 * -math.sin(t), -6.5 * math.cos(t)
        px, py = cx + r * math.cos(t), cy - r * math.sin(t)
        s.line(px - dx, py - dy, px + dx, py + dy, "ink", 4.0)
    s.rich(cx, cy + 4.5, "e^−", anchor="middle", color="ink")
    return 24, 32


def _bend(s, x, y, c):
    """A bending magnet on the orbit; its broad fan is the LIGA white beam."""
    for dy in (-30, -22, -14):
        s.line(x + 28, y - 3, x + 66, y + dy, "muted", 1.3)
    s.rect(x + 8, y - 9, 40, 18, fill=s.tint("ink", 0.30), stroke="none")
    s.rich(x + 28, y + 24, "B", anchor="middle", color="ink")
    s.line(x, y, x + 60, y, "ink", 1.6)
    return 0, 58


def _undulator(s, x, y, c):
    """Magnets of alternating poles and the wavy orbit between them."""
    p = 9.0
    for k in range(7):
        for ya, up in ((y - 24, k % 2 == 0), (y + 12, k % 2 == 1)):
            s.rect(x + k * p, ya, p - 1, 12, fill=s.tint("ink", 0.62 if up else 0.22), stroke="none")
    s.polyline([(x + t, y + 6 * math.sin(math.pi * t / p)) for t in range(0, 64)], "ink", 1.6)
    s.line(x, y - 30, x + 2 * p - 1, y - 30, "ink2", 1.0)
    s.rich(x + 2 * p + 4, y - 30, "λ_u", color="ink")
    return 0, 66


def _sinc2(s, x, y, c):
    def f(u):
        a = math.pi * (u - 0.5) * 8
        return 1.0 if abs(a) < 1e-9 else (math.sin(a) / a) ** 2
    _curve(s, x, y, c, f, n=80)
    return 0, BOX


def _coherent(s, x, y, c):
    """Phase space: the beam's ellipse and, inside it, the cell λ/4π of one coherent mode."""
    s.ellipse(x + 30, y, 29, 25, fill=s.tint("ink", 0.09), stroke="ink2", sw=1.2, dash="3 3")
    s.ellipse(x + 30, y, 9, 8, fill=c, stroke="none")
    s.line(x + 35, y - 8, x + 60, y - 22, "ink2", 1.0)
    s.rich(x + 64, y - 19, "λ/4π", color="ink")
    return 0, 60


def _bunch(s, x, y, c):
    s.ellipse(x + 26, y, 24, 11, fill=s.tint("ink", 0.16), stroke="ink2", sw=1.2)
    s.rich(x + 26, y + 5, "e^−", anchor="middle", color="ink")
    return 0, 54


def _jet(s, x, y, c):
    """A gas jet: the nozzle, its plume and the driver focused in it."""
    s.ellipse(x + 26, y - 2, 13, 21, fill=s.tint("ink", 0.13), stroke="none")
    _poly(s, [(x, y - 6), (x + 26, y - 1.6), (x + 52, y - 6), (x + 52, y + 6), (x + 26, y + 1.6), (x, y + 6)], s.tint("ink", 0.42))
    _poly(s, [(x + 14, y + 34), (x + 14, y + 27), (x + 22, y + 18), (x + 30, y + 18), (x + 38, y + 27), (x + 38, y + 34)], s.tint("ink", 0.55))
    return 0, 52


def _spikes(s, x, y, c):
    """A SASE spectrum: spikes under a narrow envelope."""
    _curve(s, x, y, c, lambda u: _gauss(u, 0.5, 0.16) * (0.35 + 0.65 * abs(math.sin(23 * u) * math.cos(41 * u + 0.6))), n=120, sw=1.4)
    return 0, BOX


def _evanescent(s, x, y, c):
    """The field an electron carries: it dies away within the interaction length."""
    for k, h in enumerate((30, 22, 14, 8)):
        for side in (-1, 1):
            s.line(x + 26 + side * (2 + 6 * k), y - 0.5 * h, x + 26 + side * (2 + 6 * k), y + 0.5 * h, "ink2", 1.3, opacity=1 - 0.2 * k)
    s.line(x, y, x + 60, y, "ink", 1.6)
    s.circle(x + 26, y, 4.6, fill="ink", stroke="none")
    s.line(x + 60, y - 15, x + 60, y + 15, "ink2", 1.0, arrow="both")
    s.rich(x + 66, y - 8, "h_{int}", color="ink")
    return 0, 60


def _teeth(s, x, y, c):
    """An electron skimming a grating of period a; every tooth radiates."""
    p = 10.0
    for k in range(6):
        s.rect(x + k * p, y + 6, 5.5, 12, fill=s.tint("ink", 0.62), stroke="none")
    s.rect(x, y + 18, 5 * p + 5.5, 6, fill=s.tint("ink", 0.62), stroke="none")
    for k in range(4):
        s.line(x + 8 + 11 * k, y - 3, x + 21 + 11 * k, y - 27, c, 1.5, arrow="end")
    s.line(x + 2 * p, y + 30, x + 3 * p, y + 30, "ink", 1.2)
    s.rich(x + 3 * p + 5, y + 34, "*a*", color="ink")
    s.line(x, y, x + 62, y, "ink", 1.6)
    return 0, 60


def _angle(s, x, y, c):
    """Emission at the angle where the periods add in phase."""
    s.line(x, y + 14, x + 60, y + 14, "ink", 1.6, arrow="end")
    a = math.radians(48)
    s.line(x + 8, y + 14, x + 8 + 58 * math.cos(a), y + 14 - 58 * math.sin(a), c, 2.0, arrow="end")
    s.arc(x + 8, y + 14, 24, 0, 48, "ink2")
    s.rich(x + 37, y + 5, "θ", color="ink")
    return None, None


def _three_step(s, x, y, c):
    """The electron tunnels out (1), is driven away and back (2) and recombines (3): the photon leaves from there."""
    s.path(f"M{K.fmt(x + 9)},{K.fmt(y - 9)} C{K.fmt(x + 10)},{K.fmt(y - 38)} {K.fmt(x + 58)},{K.fmt(y - 40)} {K.fmt(x + 56)},{K.fmt(y - 22)} "
           f"C{K.fmt(x + 55)},{K.fmt(y - 11)} {K.fmt(x + 34)},{K.fmt(y - 10)} {K.fmt(x + 20)},{K.fmt(y - 5)}", stroke="ink", sw=1.5, arrow="end")
    s.circle(x + 10, y, 8.5, fill=s.tint("ink", 0.16), stroke="ink2", sw=1.2)
    s.circle(x + 10, y, 2.6, fill="ink", stroke="none")
    for dx, dy, t in ((0, -16, "1"), (62, -22, "2"), (28, -12.5, "3")):
        s.rich(x + dx, y + dy, t, color="ink")
    return None, 21


def _comb(s, x, y, c):
    """Odd harmonics: a plateau, then the cutoff."""
    y0 = _base(s, x, y)
    for k in range(9):
        px = x + 4 + 7 * k
        h = 25 if k < 6 else 25 * (0.62, 0.3, 0.12)[k - 6]
        s.line(px, y0, px, y0 - h, c, 2.2)
    return 0, BOX


def _buildup(s, x, y, c):
    """Yield against length: it grows to the absorption limit when matched and only oscillates when not."""
    y0 = _base(s, x, y)
    s.polyline([(x + t, y0 - 28 * (1 - math.exp(-t / 17)) ** 2) for t in range(0, 65, 2)], c, 2.0)
    s.polyline([(x + t, y0 - 4.5 * math.sin(math.pi * t / 16) ** 2) for t in range(0, 65, 2)], "muted", 1.3)
    return 0, BOX


def _levels(s, x, y, c):
    """Collisions lift the ground state to J = 0; the laser line drops to J = 1, which empties fast."""
    for dy, w in ((-22, 38), (4, 38), (28, 38)):
        s.line(x, y + dy, x + w, y + dy, "ink", 2.0)
    s.line(x + 8, y + 26, x + 8, y - 20, "ink2", 1.4, arrow="end")
    s.line(x + 21, y - 21, x + 21, y + 2, c, 2.2, arrow="end")
    s.line(x + 32, y + 5, x + 32, y + 26, "ink2", 1.2, dash="3 2", arrow="end")
    s.rich(x + 43, y - 17.5, "J = 0", color="ink")
    s.rich(x + 43, y + 8.5, "J = 1", color="ink")
    s.rich(x + 43, y + 32.5, "ground")
    return None, None


def _ase(s, x, y, c):
    """Spontaneous emission amplified along the column until it leaves the end as a beam."""
    s.rect(x, y - 13, 56, 26, fill=s.tint(c, 0.20), stroke="none", rx=13)
    _poly(s, [(x + 8, y), (x + 66, y - 10), (x + 66, y + 10)], c)
    return 0, 66


def _cathode(s, x, y, c):
    s.polyline([(x + 6, y - 24), (x + 14, y - 24), *[(x + 14 + (6 if k % 2 else 0), y - 18 + 6 * k) for k in range(7)], (x + 14, y + 24), (x + 6, y + 24)],
               "ink", 1.8)
    for dy in (-12, 0, 12):
        s.line(x + 26, y + dy, x + 46, y + dy, "ink2", 1.3, arrow="end")
    return 14, 52


def _accel(s, x, y, c):
    for px, t in ((x + 4, "−"), (x + 50, "+")):
        s.line(px, y - 26, px, y - 7, "ink", 3.4)
        s.line(px, y + 7, px, y + 26, "ink", 3.4)
        s.rich(px + 6, y - 16, t, color="ink")
    s.line(x, y, x + 56, y, "ink", 1.6)
    s.rich(x + 27, y + 19, "eV", anchor="middle", color="ink")
    return 0, 56


def _anode(s, x, y, c):
    """A thick target: the electrons stop in its bevelled face, the X-rays leave from there."""
    _poly(s, [(x + 26, y - 30), (x + 58, y - 30), (x + 58, y + 30), (x + 44, y + 30)], s.tint("ink", 0.45))
    for a in (112, 140, 168, 262):
        r = math.radians(a)
        s.line(x + 33 + 4 * math.cos(r), y - 4 * math.sin(r), x + 33 + 27 * math.cos(r), y - 27 * math.sin(r), c, 1.4, arrow="end")
    s.circle(x + 34, y, 3.6, fill="ink", stroke="surface", sw=1.0)
    return 28, 60


def _kramers(s, x, y, c):
    """The thick-target continuum down to zero at E₀, two characteristic lines on it."""
    y0 = _curve(s, x, y, "ink", lambda u: max(0.0, 1 - u / 0.92) * min(1.0, (u / 0.16) ** 2) * 0.85, sw=1.7)
    for u, h in ((0.44, 30), (0.50, 20)):
        s.line(x + BOX * u, y0, x + BOX * u, y0 - h, "ink", 1.9)
    s.rich(x + 0.94 * BOX, y0 - 11, "E_0", anchor="middle", color="ink")
    return 0, BOX


def _window(s, x, y, c):
    """A beryllium window stops the soft photons."""
    s.rect(x + 27, y - 29, 7, 58, fill=s.tint("ink", 0.20), stroke="ink2", sw=1.2)
    for dy, through in ((-20, True), (-10, False), (10, True), (20, False)):
        s.line(x, y + dy, x + (58 if through else 24), y + dy, c if through else "muted", 1.5 if through else 1.1, dash=None if through else "3 2",
               arrow="end" if through else None)
    s.line(x, y, x + 60, y, c, 1.6)
    s.rich(x + 30.5, y - 34, "Be", anchor="middle", color="ink")
    return 0, 60


def _isotropic(s, x, y, c):
    s.circle(x + 6, y, 3.6, fill="ink", stroke="none")
    for r in (17, 31, 45):
        s.arc(x + 6, y, r, -38, 38, c, 1.4)
    s.line(x + 9, y + 32, x + 51, y + 32, "ink2", 1.0, arrow="both")
    s.rich(x + 58, y + 36, "*d*", color="ink")
    return None, 53


def _bubble(s, x, y, c):
    """A plasma bubble: the laser pulse in front, an ion cavity behind it, electrons at its back."""
    s.ellipse(x + 30, y, 29, 20, fill=s.tint("ink", 0.10), stroke="ink2", sw=1.4)
    s.ellipse(x + 49, y, 5, 14, fill=s.tint("ink", 0.62), stroke="none")
    for dx, dy in ((7, -3), (11, 2), (13, -5), (16, 0), (12, 6)):
        s.circle(x + dx, y + dy, 1.9, fill="ink", stroke="none")
    return -2, 60


def _wiggle(s, x, y, c):
    s.polyline([(x + t, y + 11 * math.sin(2 * math.pi * t / 24)) for t in range(0, 61)], "ink", 1.7)
    s.line(x, y, x + 60, y, "muted", 0.9, dash="3 3")
    s.line(x + 66, y - 11, x + 66, y, "ink2", 1.0)
    s.rich(x + 70, y - 8, "r_β", color="ink")
    return 0, 60


def _cone(s, x, y, c):
    """The radiation cone of a strong wiggler."""
    _poly(s, [(x + 2, y), (x + 60, y - 21), (x + 60, y + 21)], s.tint(c, 0.25))
    s.polyline([(x + 60, y - 21), (x + 2, y), (x + 60, y + 21)], c, 1.4)
    s.arc(x + 2, y, 34, -20, 20, "ink2")
    s.rich(x + 41, y - 1, "θ", color="ink")
    return 0, 62


def _synchrotron_curve(s, x, y, c):
    _curve(s, x, y, c, lambda u: (u / 0.3) ** 0.6 * math.exp(0.6 - 0.6 * (u / 0.3)))
    return 0, BOX


def _crystal(s, x, y, c):
    """One pump photon in, two photons of twice its wavelength out."""
    s.rect(x + 12, y - 19, 32, 38, fill=s.tint("ink", 0.12), stroke="ink2", sw=1.3)
    s.rich(x + 28, y + 5, "χ^{(2)}", anchor="middle", color="ink")
    for side in (-1, 1):
        s.line(x + 45, y + side * 3, x + 74, y + side * 14, c, 1.8, arrow="end")
    return 11, None


def _splitter(s, x, y, c):
    """A beam splitter that leaves all N photons in one arm or all in the other."""
    for side in (-1, 1):
        s.line(x, y + side * 14, x + 24, y, c, 1.8)
        s.line(x + 24, y, x + 60, y + side * 21, c, 1.8, arrow="end")
    s.line(x + 24, y - 15, x + 24, y + 15, "ink", 2.6)
    return None, None


def _exposure(s, x, y, c):
    """Two arms cross on the resist and write fringes."""
    yb = y + 18
    for side in (-1, 1):
        s.line(x + 32 + side * 30, y - 26, x + 32 + side * 2, yb - 9, c, 1.8, arrow="end")
    s.rect(x + 2, yb - 7, 60, 9, fill=s.fill("resist"), stroke="none")
    for k in range(10):
        s.rect(x + 3.5 + 6 * k, yb - 7, 3, 9, fill=c, stroke="none")
    s.rect(x + 2, yb + 2, 60, 6, "substrate", sw=0)
    return None, None


def _no_resist(s, x, y, c):
    s.rect(x + 2, y - 13, 58, 26, fill="none", stroke="ink2", sw=1.4, dash="4 3")
    s.rich(x + 31, y + 5, "I^{ N}", anchor="middle", color="ink")
    return None, 60


def _shadow(s, x, y, c):
    """Where a white beam ends: a mask, a gap and a thick resist, no projection optic."""
    for a, b in ((-32, -19), (-9, 7), (17, 32)):
        s.rect(x + 8, y + a, 7, b - a, "absorber", sw=0)
    s.rect(x + 5, y - 32, 3, 64, fill=s.tint("ink", 0.35), stroke="none")
    s.rect(x + 28, y - 32, 30, 64, fill=s.fill("resist"), stroke="none")
    for a, b in ((-19, -9), (7, 17)):
        s.rect(x + 28, y + a, 30, b - a, fill=s.stroke("resist"), stroke="none", opacity=0.75)
    s.rect(x + 58, y - 32, 8, 64, "substrate", sw=0)
    return 2, None


# ---------------------------------------------------------------------------
# Lanes
# ---------------------------------------------------------------------------


class Station(NamedTuple):
    """One step of a lane. ``out`` is what leaves it for the next step: ``pump`` light, electrons (``e``), the lane's
    own ``light``, only the order of events (``step``), or nothing where the pictograms already touch."""

    name: str
    facts: str  # one line per "\n"; the lines are set by hand so that no fact is split from its unit
    icon: Callable
    out: str | None = None
    graph: bool = False  # a measurement on the line: the line runs on beneath it


class Lane(NamedTuple):
    key: str
    title: str
    detail: str
    wavelength_nm: float
    stations: tuple[Station, ...]
    end: str = ""       # facts of the last column, where they are not only the engine's default pupil
    pupil: bool = True  # False: the light casts a shadow, there is no projection pupil


def graph(name: str, facts: str, icon: Callable, out: str | None = None) -> Station:
    return Station(name, facts, icon, out, True)


AXIS, NAMES = 78.0, 134.0        # from a lane's top to its line, and to the baseline of the names
LEAD = 16.5
END_W, PUPIL_R = 93.0, 27.0      # the last column and the pupil in it


def _columns(n: int) -> tuple[float, float]:
    """Width of one of ``n`` stations and the step from one to the next."""
    gap = 18.0 if n < 6 else 14.0
    w = (W - END_W - n * gap) / n
    return w, w + gap


def _pupil_facts(key: str) -> str:
    _, _, shape, sigma, zeta = PUPILS[key]
    return f"top-hat σ {sigma:g},\nengine default" if shape == "conventional" else f"coherent core,\nσ {sigma:.2f}\nfrom ζ {zeta:g}"


def _end_facts(lane: Lane) -> str:
    return lane.end or _pupil_facts(lane.key)


def _lane_height(lane: Lane) -> float:
    lines = max(text.count("\n") + 1 for text in (*(st.facts for st in lane.stations), _end_facts(lane)))
    return NAMES + LEAD * lines + 28


def _pupil(s: K.Svg, x: float, y: float, key: str, c: str) -> None:
    """The illuminator pupil the engine gives this family, filled with the lane's light."""
    _, _, shape, sigma, _zeta = PUPILS[key]
    cx = x + PUPIL_R + 1
    if shape == "conventional":
        s.circle(cx, y, PUPIL_R * sigma, fill=s.tint(c, 0.34), stroke=c, sw=1.1)
    else:
        s.circle(cx, y, PUPIL_R * max(sigma, 0.10), fill=c, stroke="none")  # below 0.10 it would be a speck
    s.circle(cx, y, PUPIL_R, fill="none", stroke="ink", sw=1.6)


def _connect(s: K.Svg, kind: str, x1: float, x2: float, y: float, c: str, last: bool) -> None:
    if kind == "pump":
        s.line(x1, y, x2, y, s.tint("ink", 0.42), 3.2)
    elif kind == "e":
        s.line(x1, y, x2, y, "ink", 1.6)
    elif kind == "light":
        s.line(x1, y, x2, y, c, 2.0, arrow="end" if last else None)
    elif kind == "step":
        mid = (x1 + x2) / 2
        s.line(max(x1 + 3, mid - 9), y, min(x2 - 3, mid + 9), y, "ink2", 1.3, arrow="end")


def _draw_lane(s: K.Svg, lane: Lane, top: float) -> None:
    c = s.light(lane.wavelength_nm)
    n = len(lane.stations)
    _, step = _columns(n)
    y, xe = top + AXIS, W - END_W
    s.heading(0, top, W, lane.title)
    s.rich(W, top + 1.6 * K.HEAD, lane.detail, anchor="end")
    # the pictograms say where the line meets them; it is then laid under them
    at = len(s.parts)
    ends = [st.icon(s, i * step, y, c) for i, st in enumerate(lane.stations)]
    if lane.pupil:
        _pupil(s, xe, y, lane.key, c)
        ends.append((-3, None))
    else:
        ends.append(_shadow(s, xe, y, c))
    icons, s.parts[at:] = s.parts[at:], []
    for i, st in enumerate(lane.stations):
        if not st.out:
            continue
        j = next(k for k in range(i + 1, n + 1) if k == n or not lane.stations[k].graph or lane.stations[k].out)
        leave, arrive = 0 if st.graph else ends[i][1], ends[j][0]
        x1 = i * step + (66 if leave is None else leave)
        x2 = (xe if j == n else j * step) + (-6 if arrive is None or (j < n and lane.stations[j].graph) else arrive)
        _connect(s, st.out, x1, x2, y, c, j == n)
    s.parts += icons
    for x, name, facts in (*((i * step, st.name, st.facts) for i, st in enumerate(lane.stations)),
                           (xe, "Pupil" if lane.pupil else "No pupil", _end_facts(lane))):
        s.rich(x, top + NAMES, name, color="ink", weight=600)
        for k, line in enumerate(facts.split("\n")):
            s.rich(x, top + NAMES + LEAD * (k + 1), line)


#: ``^*`` is the star of an excited state.
LANES = {ln.key: ln for ln in (
    Lane("excimer", "Excimer laser", "KrF 248.3 · ArF 193.4 · F_2 157.63 nm (Ar_2 126 nm: hypothetical)", 193.4, (
        Station("Pulsed discharge", "Kr, Ar or F_2 + buffer,\n~ns pulses, ~1 bar", _cavity, "light"),
        graph("Excimer forms", "bound–free KrF^*,\nArF^*; bound–bound\nF_2 D′→A′", _broad),
        Station("Line narrowing", "prisms and grating:\nfree-running → pm", _prisms, "light"),
        graph("E95 bandwidth", "Gaussian, Lorentzian,\nsinc^2 at equal FWHM", _e95),
        Station("Silica or CaF_2 lens", "few-material\nrefractive column,\nN_2 purge", _lens(3), "light"),
    )),
    Lane("lamp", "Mercury arc lamp", "g 435.83 · h 404.66 · i 365.02 nm", 365.0, (
        Station("Hg arc lamp", "high-pressure\nplasma, CW", _lamp, "light"),
        graph("Broadband", "many Hg lines\nand a continuum", _hg_lines),
        Station("Interference filter", "isolates one line,\nfew-nm passband", _filter, "light"),
        graph("One line", "Gaussian, 1 spectral\nsample in the model", _narrow("3 nm FWHM")),
        Station("Multi-glass lens", "colour-corrected\nrefractive column", _lens(5), "light"),
    )),
    Lane("lpp", "Laser-produced plasma (LPP)", "Sn 13.5 nm · Gd 6.7 or Tb 6.5 nm beyond EUV", 13.5, (
        Station("Drive laser", "CO_2 at ~10 µm\n(HVM) or 1–2 µm\nsolid state", _laser("CO_2"), "pump"),
        Station("Sn droplet", "25–30 µm at\n70 m/s; pre- and\nmain pulse", _droplet, "step"),
        Station("Dense plasma", "Sn^{8+}–Sn^{14+} UTA;\nGd or Tb for\n6.x nm", _plasma, "light"),
        graph("In band, 2π sr", "P_{2π} = P_{drive} · CE\n(2 % band)", _uta),
        Station("Collector", "Mo/Si ellipsoid,\nη_{2π→IF} lumped", _collector, "light"),
        Station("Focus (IF)", "intermediate:\n250 W average,\nNXE:3400B", _focus, "light"),
    )),
    Lane("dpp", "Discharge-produced plasma (DPP, LDP)", "Xe or Sn · 13.5 nm", 13.5, (
        Station("Capacitor bank", "P_{elec}: tens of kW,\nlimited by\nelectrode heat", _capacitor),
        Station("Discharge", "pinches Xe, or\nlaser-assisted Sn\nvapour (LDP)", _pinch, "step"),
        Station("Plasma column", "*d* 0.4–1 mm,\n*l* 1–3 mm;\nXe^{10+} or Sn ions", _column(True), "light"),
        graph("At the source", "into 2π sr:\nP_{2π} = CE · P_{elec}", _uta),
        Station("Collector, trap", "grazing shells:\nsolid angle Ω_c,\nthroughput η_c", _shells, "light"),
        Station("Étendue cut", "f_G ≤ 1; sets P_{IF}\nat the scanner\nplane", _etendue, "light"),
    )),
    Lane("synchrotron", "Synchrotron", "bending magnet (LIGA white beam) or undulator (13.5 nm)", 13.5, (
        Station("Storage ring", "E, γ, current I,\nemittances ε_x, ε_y", _ring, "e"),
        Station("Bending magnet", "field B: broad\nspectrum S(E/E_c),\nwhite beam → LIGA", _bend, "e"),
        Station("Undulator", "odd harmonics,\nλ_n = λ_u(1+K^2/2)/2nγ^2", _undulator, "light"),
        graph("sinc^2 line", "zeros at ±λ/(nN);\nflux in the cone\nas I · Q_n(K)", _sinc2),
        Station("Coherent fraction", "ζ = ζ_xζ_y, from ε\nagainst λ/4π, sets a\nCoherentGaussian", _coherent, "light"),
    )),
    Lane("lpa-fel", "LPA-FEL", "lased at 420 nm (BELLA) and 27 nm (SIOM), ≤ 1 Hz; the 25 nm / 1 kHz preset is a projection", 25.0, (
        Station("Drive laser", "~100 TW, ~30 fs,\n800 nm Ti:sapphire", _laser("TW"), "pump"),
        Station("Plasma cell", "wakefield\n~100 GV/m,\nn_e ≈ 10^{18} cm^{−3}", _jet, "e"),
        Station("Electron bunch", "100–500 MeV,\nkA peak, σ_δ ≈ 1 %", _bunch, "e"),
        Station("Undulator", "λ_u ≈ cm, K tunable;\ngain only if σ_δ < ρ", _undulator, "light"),
        graph("SASE radiation", "bandwidth 2ρλ,\nor no gain (25 nm)", _spikes),
    ), "top-hat σ 0.7,\nλ a set-point"),
    Lane("smith-purcell", "Smith–Purcell", "an electron over a grating; 13.5 nm preset, demonstrated only to ~230 nm", 13.5, (
        Station("Electron beam", "SEM or TEM class,\n1–300 keV, nA–µA", _bunch, "e"),
        Station("Evanescent field", "reach h_{int} = βγλ/4π,\nsub-nm at EUV", _evanescent, "e"),
        Station("Periodic structure", "period *a*, N periods:\ngrating, vdW planes", _teeth, "step"),
        Station("In-phase emission", "λ = (a/m)(1/β−cos θ),\nangle-tuned", _angle, "light"),
        graph("Line width", "Δλ/λ ≥ 1/(mN);\npower: estimate only", _narrow()),
    )),
    Lane("hhg", "High-harmonic generation (HHG)", "Ne 13.56 nm · Ar 29.6 nm", 13.5, (
        Station("Drive laser", "fs, 800 nm,\n~10^{14} W/cm^2,\nKeldysh γ_K < 1", _laser("fs"), "pump"),
        Station("Gas jet", "Ne or Ar;\ntunnel ionization", _jet, "step"),
        Station("Three steps", "1 ionize,\n2 accelerate,\n3 recombine: I_p + KE", _three_step, "light"),
        graph("Odd harmonics", "spacing 2ħω, cutoff\nE_{max} = I_p + 3.17 U_p", _comb),
        graph("Phase matching", "ionization < η_{cr};\nη_q limited by\nabsorption", _buildup),
    )),
    Lane("sxrl", "Plasma soft-X-ray laser", "Ne-like Ar 46.9 nm · Ni-like Ag 13.9, Cd 13.2, Mo 18.9 nm", 13.9, (
        Station("Pump", "capillary discharge\n(Ar) or ps laser\n(Ag, Cd, Mo)", _laser("ps"), "pump"),
        Station("Plasma column", "Ne-like Ar^{8+};\nNi-like Ag^{19+},\nCd or Mo", _column(False), "step"),
        Station("Collisional pumping", "e^− excite ground\n→ J = 0; J = 1\ndecays radiatively", _levels, "step"),
        Station("Gain in one pass", "amplified\nspontaneous\nemission (ASE)", _ase, "light"),
        graph("Fixed atomic line", "narrow line, partially\ncoherent beam", _narrow()),
    )),
    Lane("xray-tube", "X-ray tube", "W, Mo, Cu or Rh anode · bremsstrahlung and K, L lines (LIGA)", 0.15, (
        Station("Cathode", "heated filament,\ntube current I", _cathode, "e"),
        Station("Acceleration", "V = kVp: each e^−\narrives with\nE_0 = eV", _accel, "e"),
        Station("Thick anode", "~99 % of eVI\n→ heat;\nη = 1.1×10^{−9} Z V", _anode, "step"),
        graph("Spectrum", "Kramers up to E_0;\nK, L lines if\nE_0 > edge", _kramers, "light"),
        Station("Be window", "exp(−μ_{Be}t)\nremoves soft\nphotons", _window, "light"),
        Station("Isotropic", "flux at the mask\nas 1/(4π*d*^2)", _isotropic, "light"),
    ), "shadow print:\nmask, then\nPMMA resist", False),
    Lane("betatron", "LWFA betatron", "fs keV burst, ~10 Hz · imaging, not lithography (0.5 nm preset)", 0.5, (
        Station("Drive laser", "~100 TW, fs,\n~10 Hz", _laser("TW"), "pump"),
        Station("Plasma bubble", "ion cavity; ω_p at\nn_e ≈ 10^{18} to\n10^{19} cm^{−3}", _bubble, "e"),
        Station("Electrons", "trapped, gaining\n~200 MeV\n(γ ≈ 400)", _bunch, "e"),
        Station("Oscillation", "ω_β = ω_p/√(2γ),\nr_β ≈ 1 µm", _wiggle, "e"),
        Station("Wiggler regime", "K = γk_βr_β ≫ 1;\ncone θ ≈ K/γ", _cone, "light"),
        graph("keV burst", "spectrum\nS(E/E_c), average\nµW at ~10 Hz", _synchrotron_curve),
    ), "shadow print", False),
    Lane("noon", "Entangled-photon NOON source", "degenerate pairs at 157.63 nm · 10^6–10^7 pairs/s", 157.63, (
        Station("Pump laser", "λ_p; one pump photon\n→ two at 2λ_p", _laser("pump"), "pump"),
        Station("SPDC crystal", "down-conversion,\n~10^6–10^7 pairs/s", _crystal),
        Station("NOON preparation", "interferometer and\nbeam splitters:\n|N,0⟩ + |0,N⟩", _splitter),
        Station("Exposure", "two beams; phase\ne^{iNφ} of N photons,\nfringe λ/(2N sin θ)", _exposure, "step"),
        Station("N-photon resist", "hypothetical: none\nexists; ETPA cross-\nsection disputed", _no_resist),
    )),
)}


# ---------------------------------------------------------------------------
# Plates
# ---------------------------------------------------------------------------

#: families: the pages' stems -> the lanes each of them is about; notes: headed columns under the lanes
CLUSTERS = {
    "excimer": dict(
        title="Excimer and lamp lines",
        lanes=("excimer", "lamp"),
        families={"duv-heritage": ("excimer", "lamp"), "vuv-excimer": ("excimer",)},
        pages=("sources/duv-heritage.md", "sources/vuv-excimer.md"),
        footer="Hg lines and excimer lines reach the same refractive column; the pupil fill is a user choice (engine default: top-hat σ 0.7).",
        alt=("Two lanes to a top-hat pupil of sigma 0.7: a pulsed Kr/Ar/F2 discharge forms the excimer, a prism-and-grating "
             "module narrows the line to the E95 bandwidth and a silica or CaF2 lens follows; an Hg arc lamp and an "
             "interference filter isolate the g, h or i line."),
        caption=("<strong>Two UV lanes, one top-hat pupil.</strong> The lamp's line is nanometres wide and needs a lens "
                 "corrected for colour; the laser's is narrowed to picometres, which a lens of silica or CaF₂ can focus. "
                 "For imaging, each source is a line and a pupil fill: the discharge, the arc and the narrowing are not "
                 "simulated. " + TRAILER),
    ),
    "plasma": dict(
        title="Plasma EUV",
        lanes=("lpp", "dpp"),
        families={"lpp": ("lpp",), "dpp": ("dpp",)},
        pages=("sources/lpp.md", "sources/dpp.md"),
        footer=("Powers are stated at the intermediate focus. η_{2π→IF} is a lumped LPP factor;\n"
                "the DPP collector and étendue factors are assumptions."),
        alt=("Two lanes to a top-hat pupil of sigma 0.9: a CO2 laser hits 25 to 30 micrometre Sn droplets, the plasma emits "
             "into 2 pi sr and a collector focuses it at the intermediate focus; a capacitor bank pinches Xe or Sn, grazing "
             "shells collect it and an etendue cut sets the IF power."),
        caption=("<strong>Both plasma sources deliver at the intermediate focus.</strong> A discharge column is many "
                 "times larger than a droplet plasma, so part of its light may not fit the illuminator; the étendue cut "
                 "takes that part off. The model follows the power along each lane: the plasma itself and its debris are "
                 "not simulated. " + TRAILER),
    ),
    "accelerator": dict(
        title="Accelerator EUV concepts",
        lanes=("synchrotron", "lpa-fel", "smith-purcell"),
        families={"synchrotron": ("synchrotron",), "lpa-fel": ("lpa-fel",), "smith-purcell": ("smith-purcell",)},
        pages=("sources/synchrotron.md", "sources/lpa-fel.md", "sources/smith-purcell.md"),
        footer="Smith–Purcell light is undemonstrated in the EUV; its power here is an estimate.",
        alt=("Three lanes: a storage ring feeds a bending magnet or an undulator whose sinc-squared line and coherent "
             "fraction set a coherent-core pupil; a 100 TW laser drives a wakefield bunch that lases in an undulator only "
             "if its energy spread is below rho; a keV electron skims a grating (Smith-Purcell)."),
        caption=("<strong>Ring, wakefield and grating: three electron-beam routes to EUV light.</strong> Only the "
                 "undulator's pupil follows from the machine: the ring's emittance, measured against λ/4π, sets its "
                 "coherent core. The other two lanes use a pupil the user chooses. The 25 nm FEL preset is a projection "
                 "without practical gain at its 1 % energy spread; Smith–Purcell light is undemonstrated in the EUV. "
                 + TRAILER),
    ),
    "tabletop": dict(
        title="Table-top coherent EUV",
        lanes=("hhg", "sxrl"),
        families={"hhg": ("hhg",), "soft-xray-laser": ("sxrl",)},
        pages=("sources/hhg.md", "sources/soft-xray-laser.md"),
        footer="Both are laser-like sources mapped to a coherent-core pupil through the Gaussian–Schell heuristic σ = σ_{core}/√ζ.",
        alt=("Two lanes to coherent-core pupils: a femtosecond driver in a Ne or Ar jet drives the three-step process that "
             "emits an odd-harmonic comb up to Ip plus 3.17 Up; a capillary discharge or picosecond laser pumps a plasma "
             "column that lases by amplified spontaneous emission on a fixed atomic line."),
        caption=("<strong>A harmonic comb and a lasing ion line: two table-top routes to coherent light.</strong> The gas "
                 "jet gives a comb, of which a monochromator passes one harmonic; the plasma column gives one line, fixed "
                 "by the ion. The model's wavelengths are exact, its powers are not: the harmonic yield is an "
                 "order-of-magnitude estimate and the laser's pulse energy an input. " + TRAILER),
    ),
    "labxray": dict(
        title="Lab white-beam (LIGA)",
        lanes=("xray-tube", "betatron"),
        families={"xray-tube": ("xray-tube",), "betatron": ("betatron",)},
        pages=("sources/xray-tube.md", "sources/betatron.md"),
        footer="Hard X-rays are shadow-printed through a mask into thick PMMA: no projection optic, no pupil, no TCC.",
        alt=("Two lanes ending in shadow printing with no pupil: electrons accelerated to the kVp hit a thick W, Mo, Cu or "
             "Rh anode, giving the Kramers continuum and K and L lines that a Be window hardens; a 100 TW laser drives a "
             "plasma bubble whose electrons oscillate and emit a femtosecond keV burst."),
        caption=("<strong>No projection lens: both hard X-ray sources cast shadows.</strong> The tube stops its electrons "
                 "in metal and shines steadily in all directions; the betatron source wiggles them in a plasma and sends "
                 "femtosecond bursts into a narrow cone. The tube's continuum is simplified: absorption in the anode "
                 "itself is left out. " + TRAILER),
    ),
    "quantum": dict(
        title="Entangled-photon source",
        lanes=("noon",),
        families={"entangled-photon": ("noon",)},
        pages=("sources/entangled-photon.md",),
        notes=(
            ("Never recorded in a material", "Every sub-Rayleigh demonstration used coincidence detection, not a resist."),
            ("No N-photon resist exists", "The λ/N fringe needs N photons absorbed coherently as one event."),
            ("Cross-section disputed", "σ_E bounds span 10^{−25}–10^{−17} cm^2, so the exposure times are lower bounds."),
        ),
        footer=("The pipeline images this source classically; the opt-in quantum module keeps classical I^N absorption\n"
                "apart from the idealized NOON fringe."),
        alt=("A pump laser drives a chi-2 crystal emitting degenerate photon pairs at 157.63 nm, an interferometer prepares "
             "the NOON state, and its N-photon phase would write a fringe of period lambda over 2N sin theta; the "
             "N-photon resist is hypothetical. The engine's pupil is a coherent core of sigma 0.05."),
        caption=("<strong>The NOON source needs a resist that does not exist.</strong> All N photons take one path or the "
                 "other together, so their phase runs N times faster than a single photon's, and the fringe would be N "
                 "times finer if a resist absorbed them as one event. The pipeline images the source classically; the "
                 "quantum module is an explicit opt-in. " + TRAILER),
    ),
}


def draw(cluster: str, theme: str) -> str:
    c = CLUSTERS[cluster]
    lanes = [LANES[k] for k in c["lanes"]]
    notes = c.get("notes", ())
    tops = [1.0]
    for lane in lanes:
        tops.append(tops[-1] + _lane_height(lane))
    y_foot = tops[-1] + (104 if notes else 12)
    foot = c["footer"].split("\n")
    s = K.Svg(W, y_foot + 17 * (len(foot) - 1) + 8, theme, c["title"], c["alt"], generator=GENERATOR, pad=2)
    for lane, top in zip(lanes, tops):
        _draw_lane(s, lane, top)
    for i, (title, text) in enumerate(notes):
        s.heading(275.0 * i, tops[-1], 250, title, size=K.BODY)
        s.para(275.0 * i, tops[-1] + 41, text, 250, lead=17)
    s.para(0, y_foot, c["footer"], 2 * W, lead=17)
    return s.render()


# ---------------------------------------------------------------------------
# Registration, generation, check
# ---------------------------------------------------------------------------


def _gen(cluster: str):
    name = f"sources-cluster-{cluster}"

    def gen() -> list[Path]:
        return K.write_pair(name, lambda theme: draw(cluster, theme), OUT)

    gen.__name__ = f"gen_{name.replace('-', '_')}"
    return gen


SPECS = [
    registry.AssetSpec(
        name=f"sources-cluster-{key}", kind="schematic", group="diagrams", subdir="diagrams", fmt="svg",
        alt=c["alt"], caption=c["caption"], pages=c["pages"], hero_on=c["pages"],
        generator=_gen(key), platform_independent=True,
    )
    for key, c in CLUSTERS.items()
]
for _s in SPECS:
    registry.register(_s, module=MODULE)


def _engine_pupils() -> dict[str, tuple[str, float, float | None]] | None:
    """{lane key: (shape, sigma, coherence)} from the extension, or None when it does not import."""
    try:
        import highuvlith as huv  # noqa: WPS433
    except Exception:
        return None
    out = {}
    for key, (factory, kwargs, _, _, _) in PUPILS.items():
        src = getattr(huv.SourceConfig, factory)(**kwargs)
        ill = src.illumination
        ill = ill() if callable(ill) else ill
        tc = src.transverse_coherence_fraction
        tc = tc() if callable(tc) else tc
        out[key] = (str(ill[0]), float(ill[1]), None if tc is None else float(tc))
    return out


def check() -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    drawn: set[str] = set()
    for key, c in CLUSTERS.items():
        for theme in ("light", "dark"):
            text = draw(key, theme)
            if "<a " in text or "<script" in text or "<animate" in text:
                errors.append(f"sources-cluster-{key}: forbidden element in the SVG")
        drawn |= set(c["lanes"])
        stems = {p.split("/")[-1][:-3] for p in c["pages"]}
        if stems != set(c["families"]):
            errors.append(f"sources-cluster-{key}: families {sorted(c['families'])} are not the page stems {sorted(stems)}")
        for fam, keys in c["families"].items():
            if not set(keys) <= set(c["lanes"]):
                errors.append(f"sources-cluster-{key}: family {fam!r} names a lane the plate does not draw")
    if drawn != set(LANES) or set(PUPILS) != set(LANES):
        errors.append("LANES, PUPILS and the lanes of CLUSTERS must name the same families")
    for lane in LANES.values():
        w, step = _columns(len(lane.stations))
        columns = [(st.name, st.facts, step) for st in lane.stations] + [("Pupil", _end_facts(lane), END_W)]
        for name, facts, room in columns:
            lines = facts.split("\n")
            if len(lines) > 3:
                errors.append(f"{lane.key}/{name}: {len(lines)} lines of facts (at most 3)")
            for text, weight in ((name, 600), *((line, 400) for line in lines)):
                if K.rich_width(text, K.NOTE, weight) > room:  # the estimate is on the wide side: this leaves air
                    errors.append(f"{lane.key}/{name}: {text!r} is {K.rich_width(text, K.NOTE, weight):.0f} wide in a step of {room:.0f}")
    for spec in SPECS:
        if not spec.caption.rstrip().endswith(TRAILER):
            errors.append(f"{spec.name}: caption must end with the no-badge trailer {TRAILER!r}")
        if any(g in spec.caption or g in spec.alt for g in ("✅", "🔶", "🧪", "🗺")):
            errors.append(f"{spec.name}: a schematic carries no grade glyph")
        if len(spec.alt) > 300:
            errors.append(f"{spec.name}: alt is {len(spec.alt)} characters (≤ 300)")
    # the pupil each lane draws is the preset's engine default
    engine = _engine_pupils()
    if engine is None:
        warnings.append("extension not importable: the engine-default pupil check was skipped")
    else:
        for key, (factory, _, shape, sigma, zeta) in PUPILS.items():
            e_shape, e_sigma, e_zeta = engine[key]
            if e_shape != shape or abs(e_sigma - sigma) > 5e-4:
                errors.append(f"PUPILS[{key!r}] = ({shape}, {sigma}) but SourceConfig.{factory}().illumination() = ({e_shape}, {e_sigma:.4f})")
            if zeta is not None and (e_zeta is None or abs(e_zeta - zeta) > 5e-4):
                errors.append(f"PUPILS[{key!r}] coherence {zeta} but the engine reports {e_zeta}")
    return errors, warnings


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if "--check" in argv:
        e, w = check()
        for x in w:
            print("warning:", x)
        for x in e:
            print("error:", x)
        print(f"source schematics check: {len(e)} error(s), {len(w)} warning(s)")
        return 1 if e else 0
    for spec in SPECS:
        if argv and not any(o in spec.name for o in argv):
            continue
        for p in spec.generator():
            print(f"wrote {registry.rel_to_repo(p)} ({p.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
