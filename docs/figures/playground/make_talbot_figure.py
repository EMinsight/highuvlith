#!/usr/bin/env python3
"""The Talbot-carpet explorer's static fallback figure (``playground-talbot``).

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
sys.path[:0] = [str(HERE.parent), str(HERE)]

import explorer_panel as P  # noqa: E402
import registry  # noqa: E402
import svgkit as K  # noqa: E402

OUT = registry.IMAGES / "playground"
GENERATOR = "docs/figures/playground/make_talbot_figure.py"
TRAILER = "<em>Closed-form toy, same formulas as the explorer; not the engine.</em>"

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
    return ("<strong>The Talbot toy's opening state.</strong> A 100 nm amplitude grating, 25 % open, at 13.5 nm, orders up to ±10. "
            f"Left: the carpet over two periods and two Talbot lengths z<sub>T</sub> = 2p²/λ = {o['zt']:.0f} nm. "
            f"Right: the profile at z<sub>T</sub>, bright under the slits again (contrast {o['plane_contrast']:.3f}), and the exposure "
            f"averaged over a gap scan of one z<sub>T</sub>: period {o['scan_period']:.0f} nm, contrast {o['scan_contrast']:.3f}, with a "
            f"{100 * o['scan_residue']:.1f} % residue of period p. " + TRAILER)


def draw(theme: str) -> str:
    o, c = opening_state(), P.SERIES[theme]
    zt = o["zt"]
    s = K.Svg(K.PLATE_W, 452, theme, "The Talbot toy's opening state", _alt(), generator=GENERATOR)
    # the carpet
    rows, top = carpet()
    idx = [[min(255, max(0, round(v / top * 255))) for v in row] for row in reversed(rows)]  # first PNG row = top = 2 z_T
    s.heading(0, 1, 430, "The carpet: intensity behind the grating")
    s.rich(0, 44, "the grating lies along the bottom edge; light travels up")
    ca = P.Panel(s, 45, 88, 271, 272, (-PITCH, PITCH), (0, 2 * zt))
    s.rich(0, ca.y - 13, "z (nm)", color="muted")
    s.add(f'<image x="{ca.x}" y="{ca.y}" width="{ca.w}" height="{ca.h}" preserveAspectRatio="none" href="{palette_png(idx, K.field_ramp())}"/>')
    ca.yaxis([(0, "0"), (1000, "1,000"), (2000, "2,000")], grid=False)
    ca.xaxis([(v, P.num(v)) for v in (-100, -50, 0, 50, 100)], label="x (nm)")
    for frac, label in ((0.25, "z_T/4"), (0.5, "z_T/2"), (1.0, "**z_T**"), (2.0, "2 z_T")):
        y = ca.py(frac * zt)
        if frac < 2:  # light over a dark edge, so the line shows on any cell
            s.line(ca.x, y, ca.x + ca.w, y, "#0b0b0b", 3.0, opacity=0.6)
            s.line(ca.x, y, ca.x + ca.w, y, "#ffffff", 1.6 if frac == 1 else 1.0, dash=None if frac == 1 else "5 4")
        s.rich(ca.x + ca.w + 8, y + 4.5, label, color="ink2")
    bx = ca.x + ca.w + 48  # the one-z_T gap scan from the plane
    s.path(f"M{K.fmt(bx - 5)},{K.fmt(ca.py(zt))} h5 V{K.fmt(ca.py(2 * zt))} h-5", fill="none", stroke=c[2], sw=2)
    s.rich(bx + 9, ca.py(1.5 * zt) + 4.5, "gap scan")
    s.add(f'<image x="{ca.x}" y="420" width="{ca.w}" height="9" preserveAspectRatio="none" href="{palette_png([list(range(256))], K.field_ramp())}"/>')
    for v, t, anchor in ((0, "0", "start"), (1, f"{top:.2f}", "end")):
        s.rich(ca.x + v * ca.w, 445, t, anchor=anchor, color="muted")
    s.rich(ca.x + ca.w / 2, 445, "intensity, mean of each cell", anchor="middle", color="muted")

    # the two profiles
    s.heading(462, 1, 338, "Profiles across two periods")
    s.rich(462, 44, f"at z_T, contrast **{o['plane_contrast']:.3f}**; averaged over the scan, **{o['scan_contrast']:.3f}**")
    pr = P.Panel(s, 496, 88, 292, 272, (-PITCH, PITCH), (0, 1.0))
    slit = OPEN * PITCH / 2
    pr.strips([(k * PITCH - slit, k * PITCH + slit) for k in (-1, 0, 1)], s.tint(c[3], 0.24))
    pr.frame([-100, -50, 0, 50, 100], [0, 0.25, 0.5, 0.75, 1.0], "x (nm)", "intensity (clear field = 1)", left=462)
    g = Grating()
    xs = [-100 + 200 * i / 240 for i in range(241)]
    pr.curve([(x, g.intensity(x, zt)) for x in xs], c[1], 2.2)
    pr.curve(list(zip(xs[::2], g.scan_average(xs[::2], zt, zt, n=2000))), c[2], 2.2, dash="7 4")
    s.swatch_legend(462, 425, [(c[1], "at z", "line")], size=K.NOTE)
    s.rich(462 + 22 + K.text_width("at z", K.NOTE) - 1, 428, "T", size=K.MIN_TEXT)
    s.swatch_legend(530, 425, [(c[2], "averaged over the scan", "dash"), (c[3], "open slits", "rect")], size=K.NOTE, gap=16)
    s.rich(462, 445, f"Averaged, the period is **{o['scan_period']:.0f} nm**: half the mask's.")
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
