#!/usr/bin/env python3
"""The Talbot-carpet explorer's static fallback figure (``playground-talbot``, owner e7).

One scripted SVG pair (svgkit plus the standard library, so platform independent) that stands in
for ``docs/javascripts/explore/talbot.js`` where JavaScript does not run (github.com, print, no-JS);
the page hides it when the widget mounts. It shows the widget's opening state: the carpet behind a
100 nm binary amplitude grating, 25 % open, at 13.5 nm (orders up to ±10, exact angular-spectrum
phases), the profile at one Talbot length and the exposure averaged over a one-Talbot-length gap scan.

The physics is written here again from the equations of ``docs/processes/talbot.md``, not ported
from the JavaScript: the field is summed directly with a complex square root for k_z, the gap-scan
average is a Simpson quadrature over z (the explorer uses a closed form), and the carpet cells are
averaged by sub-sampling (the explorer integrates them analytically). ``check()`` asserts the values
``tests/explore-talbot.test.mjs`` pins, among them three engine numbers recorded on the page.
Nothing here is the engine; the caption ends in the no-badge trailer.

    python docs/figures/playground/make_talbot_figure.py           # check the pins, write the pair
    python docs/figures/playground/make_talbot_figure.py --check   # pins only; writes nothing
"""

from __future__ import annotations

import base64
import cmath
import math
import struct
import sys
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import registry  # noqa: E402
import svgkit as K  # noqa: E402

OUT = registry.IMAGES / "playground"
GENERATOR = "docs/figures/playground/make_talbot_figure.py"
TRAILER = "<em>Closed-form toy, same formulas as the explorer; not the engine. No model badge.</em>"

# ---------------------------------------------------------------------------
# The physics, from the equations
# ---------------------------------------------------------------------------

#: The explorer's opening state (talbot.js: D).
LAM, PITCH, OPEN, MAX_ORDER = 13.5, 100.0, 0.25, 10


def coefficient(m: int, f: float) -> float:
    """Fourier coefficient of an open slit of width f·p centred at x = 0 (amplitude 1, opaque elsewhere)."""
    return f if m == 0 else math.sin(math.pi * m * f) / (math.pi * m)


def gamma(m: int, lam: float, p: float, paraxial: bool = False) -> complex:
    """Phase rate (rad/nm) of order m relative to the carrier, e^{iγz}: 2π(√(ν² − f²) − ν), or −πλf² paraxially."""
    f = m / p
    if paraxial:
        return complex(-math.pi * lam * f * f)
    nu = 1.0 / lam
    return 2 * math.pi * (cmath.sqrt(nu * nu - f * f) - nu)  # evanescent: +i·√(f² − ν²) → decay


def talbot_lengths(lam: float, p: float) -> tuple[float, float]:
    """(2p²/λ, the exact 0/±1 rephasing length λ / (1 − √(1 − λ²/p²)))."""
    exact = lam / (1 - math.sqrt(1 - (lam / p) ** 2)) if lam < p else math.nan
    return 2 * p * p / lam, exact


class Grating:
    def __init__(self, lam=LAM, p=PITCH, f=OPEN, max_order=MAX_ORDER, paraxial=False):
        self.lam, self.p, self.f, self.M, self.paraxial = lam, p, f, max_order, paraxial
        self.ms = list(range(-max_order, max_order + 1))
        self.c = {m: coefficient(m, f) for m in self.ms}
        self.g = {m: gamma(m, lam, p, paraxial) for m in self.ms}

    def field(self, x: float, z: float) -> complex:
        return sum(self.c[m] * cmath.exp(2j * math.pi * m * x / self.p) * cmath.exp(1j * self.g[m] * z) for m in self.ms)

    def intensity(self, x: float, z: float) -> float:
        return abs(self.field(x, z)) ** 2

    def scan_average(self, xs, z1: float, length: float, n: int = 4000) -> list[float]:
        """Mean intensity over gaps [z1, z1 + length]: Simpson quadrature (n even) of the order-pair phasors."""
        w = [(1 if i in (0, n) else (4 if i % 2 else 2)) / (3 * n) for i in range(n + 1)]
        zs = [z1 + length * i / n for i in range(n + 1)]
        pair = {}
        for m in self.ms:
            for k in self.ms:
                if (abs(m), abs(k)) not in pair:
                    d = self.g[abs(m)] - self.g[abs(k)].conjugate()
                    pair[(abs(m), abs(k))] = sum(wi * cmath.exp(1j * d * z) for wi, z in zip(w, zs))
        out = []
        for x in xs:
            s = 0j
            for m in self.ms:
                for k in self.ms:
                    s += self.c[m] * self.c[k] * pair[(abs(m), abs(k))] * cmath.exp(2j * math.pi * (m - k) * x / self.p)
            out.append(s.real)
        return out

    def stationary(self, xs) -> list[float]:
        """Endless scan: Σ|c_m|² + 2 Σ_{m>0} c_m c_{−m} cos(4πmx/p) over the propagating orders."""
        prop = [m for m in range(0, self.M + 1) if self.paraxial or m / self.p < 1 / self.lam]
        base = sum(self.c[m] ** 2 * (1 if m == 0 else 2) for m in prop)
        return [base + sum(2 * self.c[m] * self.c[-m] * math.cos(4 * math.pi * m * x / self.p) for m in prop if m) for x in xs]


def contrast(ys) -> float:
    hi, lo = max(ys), min(ys)
    return (hi - lo) / (hi + lo)


def dft_amplitudes(ys) -> list[float]:
    """|DFT| of samples spanning exactly one period (no window), bins 0…n/2."""
    n = len(ys)
    return [abs(sum(y * cmath.exp(-2j * math.pi * k * j / n) for j, y in enumerate(ys))) / n for k in range(n // 2 + 1)]


def check() -> list[str]:
    """The values tests/explore-talbot.test.mjs pins (engine numbers from the page's verify-example)."""
    errs: list[str] = []

    def close(name, got, want, tol):
        if not abs(got - want) <= tol:
            errs.append(f"{name}: {got!r} != pinned {want!r}")

    zt, ze = talbot_lengths(LAM, PITCH)
    close("2p²/λ", zt, 1481.4814814814815, 1e-9)
    close("exact length (engine)", ze, 1474.7004433083555, 1e-8)
    z1, z2 = talbot_lengths(50.0, 100.0)
    close("ratio at λ/p = 1/2", z2 / z1, (2 + math.sqrt(3)) / 4, 1e-12)
    t20 = talbot_lengths(13.5, 20.0)
    if f"{t20[1] / t20[0]:.3f}" != "0.869":
        errs.append(f"three-beam ratio {t20[1] / t20[0]}")
    g = Grating()
    close("engine coherent_image x 12.5", g.intensity(12.5, zt), 0.4127427, 5e-8)
    close("engine coherent_image x 37.5", g.intensity(37.5, zt), 0.02497134, 5e-9)
    dtl = g.scan_average([12.5, 37.5], zt, zt)
    close("engine dtl_image x 12.5", dtl[0], 0.18575611, 2e-8)
    close("engine dtl_image x 37.5", dtl[1], 0.18131825, 2e-8)
    close("engine stationary_image x 12.5", g.stationary([12.5])[0], 0.18119972, 5e-9)
    close("energy Σ|c|² over |m| ≤ 7", g.stationary([0.0])[0] - sum(2 * g.c[m] ** 2 * math.cos(0) for m in range(1, 8)), 0.2374892660, 1e-10)
    # paraxial identities: U(z_T/2, x) = U(0, x + p/2); I(z_T/4) = (t(x)² + t(x + p/2)²) / 2
    gp = Grating(paraxial=True)

    def t(x):
        return gp.field(x, 0.0).real

    for x in (0.0, 12.5, 30.0, 61.0):
        close(f"paraxial half plane x {x}", gp.intensity(x, zt / 2), gp.intensity(x + 50, 0.0), 1e-12)
        close(f"paraxial quarter plane x {x}", gp.intensity(x, zt / 4), (t(x) ** 2 + t(x + 50) ** 2) / 2, 1e-12)
    # three beams: periodic with the exact length
    g3 = Grating(p=20.0)
    for x in (0.0, 3.0, 10.0):
        close(f"three-beam period x {x}", g3.intensity(x, 300 + t20[1]), g3.intensity(x, 300.0), 1e-12)
    o = opening_state()
    close("opening plane contrast", o["plane_contrast"], 0.97941279, 1e-7)
    close("opening scan contrast", o["scan_contrast"], 0.41376488, 1e-7)
    close("opening scan residue", o["scan_residue"], 0.02324384, 1e-6)
    if o["scan_period"] != 50.0:
        errs.append(f"opening scan period {o['scan_period']}")
    return errs


_OPENING: dict | None = None


def opening_state() -> dict:
    """The widget's opening state: plane z_T, a one-z_T gap scan from there."""
    global _OPENING
    if _OPENING is None:
        g = Grating()
        zt, ze = talbot_lengths(LAM, PITCH)
        half = [PITCH * j / 400 for j in range(201)]  # half a period: the profiles are even and p-periodic
        plane = [g.intensity(x, zt) for x in half]
        one = [PITCH * j / 64 for j in range(64)]
        amps = dft_amplitudes(g.scan_average(one, zt, zt))
        k = max(range(1, len(amps)), key=lambda i: amps[i])
        odd = max(amps[i] for i in range(1, len(amps), 2))
        _OPENING = {"zt": zt, "ze": ze, "plane_contrast": contrast(plane), "scan_contrast": contrast(g.scan_average(half, zt, zt)),
                    "scan_period": PITCH / k, "scan_residue": odd / amps[k], "mean": sum(plane) / len(plane)}
    return _OPENING


# ---------------------------------------------------------------------------
# A small PNG writer (palette PNG, stored deflate: byte-identical on every platform and zlib build)
# ---------------------------------------------------------------------------

#: Viridis stops of the explorer's heat map (explore/kit-plots.js VIRIDIS).
VIRIDIS = ("#440154", "#472d7b", "#3b528b", "#2c728e", "#21918c", "#28ae80", "#5ec962", "#addc30", "#fde725")


def viridis256() -> list[tuple[int, int, int]]:
    stops = [tuple(int(h[i:i + 2], 16) for i in (1, 3, 5)) for h in VIRIDIS]
    out = []
    for i in range(256):
        t = i / 255 * (len(stops) - 1)
        j = min(int(t), len(stops) - 2)
        f = t - j
        out.append(tuple(round(stops[j][c] * (1 - f) + stops[j + 1][c] * f) for c in range(3)))
    return out


def stored_zlib(raw: bytes) -> bytes:
    out = bytearray(b"\x78\x01")
    for i in range(0, max(1, len(raw)), 65535):
        block = raw[i:i + 65535]
        last = 1 if i + 65535 >= len(raw) else 0
        out += struct.pack("<BHH", last, len(block), len(block) ^ 0xFFFF) + block
    out += struct.pack(">I", zlib.adler32(raw) & 0xFFFFFFFF)
    return bytes(out)


def palette_png(indices: list[list[int]], palette: list[tuple[int, int, int]]) -> str:
    h, w = len(indices), len(indices[0])

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    raw = b"".join(b"\x00" + bytes(row) for row in indices)
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 3, 0, 0, 0))
           + chunk(b"PLTE", b"".join(bytes(c) for c in palette)) + chunk(b"IDAT", stored_zlib(raw)) + chunk(b"IEND", b""))
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


# ---------------------------------------------------------------------------
# The figure
# ---------------------------------------------------------------------------

CNX, CNY = 128, 96  # carpet cells (two periods × two Talbot lengths)
_CARPET: tuple | None = None


def carpet():
    """Cell means by 2 × 4 sub-sampling, rows from z = 0 (first) to 2 z_T, x from −p to p."""
    global _CARPET
    if _CARPET is None:
        g = Grating()
        zt = talbot_lengths(LAM, PITCH)[0]
        sx, sz = 2, 4
        xs = [-PITCH + 2 * PITCH * (i + 0.5) / (CNX * sx) for i in range(CNX * sx)]
        cos_t = {m: [2 * math.cos(2 * math.pi * m * x / PITCH) for x in xs] for m in range(1, MAX_ORDER + 1)}
        rows = []
        for iy in range(CNY):
            acc = [0.0] * CNX
            for b in range(sz):
                z = 2 * zt * (iy + (b + 0.5) / sz) / CNY
                a = [g.c[m] * cmath.exp(1j * g.g[m] * z) for m in range(MAX_ORDER + 1)]
                for i in range(CNX * sx):
                    u = a[0] + sum(a[m] * cos_t[m][i] for m in range(1, MAX_ORDER + 1))
                    acc[i // sx] += (u.real * u.real + u.imag * u.imag) / (sx * sz)
            rows.append(acc)
        _CARPET = (rows, max(max(r) for r in rows))
    return _CARPET


def _alt() -> str:
    o = opening_state()
    return (f"The Talbot toy's opening state: the intensity behind a 100 nm grating, 25 % open, at 13.5 nm over two periods and two "
            f"Talbot lengths, self-imaging at z_T = {o['zt']:.0f} nm; right, the profile at z_T (contrast {o['plane_contrast']:.3f}) and "
            f"the average over a one-z_T gap scan, period {o['scan_period']:.0f} nm.")


def _caption() -> str:
    o = opening_state()
    return ("<strong>The Talbot toy's opening state.</strong> A 100 nm binary amplitude grating, 25 % open, lit at 13.5 nm, orders "
            "up to ±10 with exact angular-spectrum phases: (left) the carpet over two periods and two Talbot lengths "
            f"z<sub>T</sub> = 2p²/λ = {o['zt']:.0f} nm, each cell the mean over its area, the quarter, half and full Talbot "
            f"planes marked; (right) the profile at z<sub>T</sub>, bright under the open slits again (contrast "
            f"{o['plane_contrast']:.3f}), and the exposure averaged over a one-z<sub>T</sub> gap scan from there: period "
            f"{o['scan_period']:.0f} nm, half the mask period, contrast {o['scan_contrast']:.3f}, with a "
            f"{100 * o['scan_residue']:.1f} % period-p residue. " + TRAILER)


def draw(theme: str) -> str:
    o = opening_state()
    zt = o["zt"]
    s = K.Svg(900, 460, theme, "The Talbot toy's opening state", _alt(), generator=GENERATOR)
    rows, top = carpet()
    lut = viridis256()
    idx = [[min(255, max(0, round(v / top * 255))) for v in row] for row in reversed(rows)]  # first PNG row = top = 2 z_T
    x0, y0, w, h = 78, 44, 300, 320
    s.text(x0, y0 - 14, "Carpet: intensity behind the grating", size=K.BASE, anchor="start", color="ink", weight=600)
    s.add(f'<image x="{x0}" y="{y0}" width="{w}" height="{h}" preserveAspectRatio="none" href="{palette_png(idx, lut)}"/>')
    s.rect(x0, y0, w, h, fill="none", stroke="axis", sw=1.2)

    def zy(z):
        return y0 + h - z / (2 * zt) * h

    for v in (-100, -50, 0, 50, 100):
        xx = x0 + (v + 100) / 200 * w
        s.line(xx, y0 + h, xx, y0 + h + 5, "axis", 1.0)
        s.text(xx, y0 + h + 19, f"{v:g}", size=K.SMALL, color="ink2")
    s.text(x0 + w / 2, y0 + h + 38, "x (nm); the grating lies along the bottom edge", size=K.LABEL, color="ink2")
    for v in (0, 1000, 2000):
        s.line(x0 - 5, zy(v), x0, zy(v), "axis", 1.0)
        s.text(x0 - 8, zy(v) + 4, f"{v:g}", size=K.SMALL, anchor="end", color="ink2")
    s.text(x0 - 50, y0 + h / 2, "z (nm), light travels up", size=K.LABEL, color="ink2", rotate=-90)
    for frac, label in ((0.25, "z_T/4"), (0.5, "z_T/2"), (1.0, "z_T (plane)"), (2.0, "2 z_T")):
        yy = zy(frac * zt)
        if frac < 2:
            s.line(x0, yy, x0 + w, yy, "surface", 3.0 if frac == 1 else 2.2, dash=None if frac == 1 else "5 4")
            s.line(x0, yy, x0 + w, yy, "ink", 1.4 if frac == 1 else 1.0, dash=None if frac == 1 else "5 4")
        s.text(x0 + w + 8, yy + 4, label, size=K.SMALL, anchor="start", color="ink2")
    # the one-z_T gap scan from the plane: a bracket right of the carpet
    bx = x0 + w + 96
    s.line(bx, zy(zt), bx, zy(2 * zt), "orange", 2.0)
    s.line(bx - 5, zy(zt), bx, zy(zt), "orange", 2.0)
    s.line(bx - 5, zy(2 * zt), bx, zy(2 * zt), "orange", 2.0)
    s.text(bx + 6, zy(1.5 * zt) + 4, "scan", size=K.SMALL, anchor="start", color="ink2")
    # colour bar (horizontal, under the carpet)
    cy, cw = 424, 200
    for i in range(100):
        r, gg, b = lut[round(i / 99 * 255)]
        s.rect(x0 + i * cw / 100, cy, cw / 100 + 0.6, 10, fill=f"#{r:02x}{gg:02x}{b:02x}", stroke="none")
    s.rect(x0, cy, cw, 10, fill="none", stroke="axis", sw=0.8)
    s.text(x0, cy + 26, "0", size=K.SMALL, color="ink2")
    s.text(x0 + cw, cy + 26, f"{top:.2f}", size=K.SMALL, color="ink2")
    s.text(x0 + cw + 12, cy + 10, "intensity (cell mean)", size=K.SMALL, anchor="start", color="ink2")

    # right: the profiles
    ch_x, ch_y, ch_w, ch_h = 590, 44, 285, 290
    ymax = 1.0
    s.text(ch_x, ch_y - 14, "Profiles across two periods", size=K.BASE, anchor="start", color="ink", weight=600)

    def px(v):
        return ch_x + (v + 100) / 200 * ch_w

    def py(v):
        return ch_y + ch_h - v / ymax * ch_h

    for v in (0, 0.25, 0.5, 0.75, 1.0):
        s.line(ch_x, py(v), ch_x + ch_w, py(v), "grid", 1.0)
        s.text(ch_x - 6, py(v) + 4, f"{v:g}", size=K.SMALL, anchor="end", color="ink2")
    for v in (-100, -50, 0, 50, 100):
        s.line(px(v), ch_y, px(v), ch_y + ch_h, "grid", 1.0)
        s.text(px(v), ch_y + ch_h + 16, f"{v:g}", size=K.SMALL, color="ink2")
    for centre in (-100.0, 0.0, 100.0):  # the open slits
        a, b = max(-100.0, centre - OPEN * PITCH / 2), min(100.0, centre + OPEN * PITCH / 2)
        s.rect(px(a), ch_y, px(b) - px(a), ch_h, fill=s.tint("aqua", 0.25), stroke="none")
    s.rect(ch_x, ch_y, ch_w, ch_h, fill="none", stroke="axis", sw=1.2)
    s.text(ch_x + ch_w / 2, ch_y + ch_h + 34, "x (nm)", size=K.LABEL, color="ink2")
    s.text(ch_x - 40, ch_y + ch_h / 2, "intensity (clear field = 1)", size=K.LABEL, color="ink2", rotate=-90)
    g = Grating()
    xs = [-100 + 200 * i / 240 for i in range(241)]
    plane = [g.intensity(x, zt) for x in xs]
    scan = g.scan_average(xs[::2], zt, zt, n=2000)
    s.polyline([(px(x), py(v)) for x, v in zip(xs, plane)], "blue", 2.2)
    s.polyline([(px(x), py(v)) for x, v in zip(xs[::2], scan)], "orange", 2.2, dash="7 4")
    s.swatch_legend(ch_x - 30, 402, [("blue", f"at the plane z_T (contrast {o['plane_contrast']:.3f})", "line")], size=K.SMALL)
    s.swatch_legend(ch_x - 30, 424, [("orange", f"averaged over a 1 z_T scan (period {o['scan_period']:.0f} nm)", "dash")], size=K.SMALL)
    s.swatch_legend(ch_x - 30, 446, [("aqua", "open slits of the mask", "rect")], size=K.SMALL)
    return s.render()


def gen():
    errs = check()
    if errs:
        raise AssertionError("talbot pins: " + "; ".join(errs))
    return K.write_pair("playground-talbot", draw, OUT)


registry.register(registry.AssetSpec(
    name="playground-talbot", kind="schematic", group="playground", subdir="playground", fmt="svg",
    alt=_alt(), caption=_caption(), pages=("playground/talbot-carpet.md",), generator=gen, platform_independent=True,
), module="make_talbot_figure.py")

GENERATORS = (("playground-talbot", gen),)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    errs = check()
    for e in errs:
        print("error:", e)
    print(f"talbot pins: {len(errs)} error(s)")
    if "--check" in argv or errs:
        return 1 if errs else 0
    for p in gen():
        print(f"wrote {registry.rel_to_repo(p)} ({p.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
