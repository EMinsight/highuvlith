#!/usr/bin/env python3
"""Explorer e8 · the static fallback figure of the resist-blur explorer (``docs/playground/resist-blur.md``).

One scripted SVG pair (svgkit, standard library only → platform independent) that stands in for the
widget where JavaScript does not run; the page hides it when the widget mounts. The physics is the
closed-form toy ``docs/javascripts/explore/resistblur.js`` computes in the browser, written here a
second way: the JS takes the harmonics of the core toy's image by a DFT of its samples, this script
builds them from the diffraction orders directly,

    I_q = (1/J) Σ_j Σ_m c_{m+q} c_m        (m and m + q both inside the pupil for source point s_j),

then applies the Gaussian transfer function G_q = exp(−2π²σ_b²q²/p²), develops through
T = 1/(1 + (Ĩ/t)^n) with n = 4γ/ln 10, and asserts the numbers ``tests/explore-resistblur.test.mjs``
pins (``check()``, run before every write and by ``--check``). Nothing here is the engine; the caption
ends in the no-badge trailer.

    python docs/figures/playground/make_resistblur_figure.py           # check the pins, write the pair
    python docs/figures/playground/make_resistblur_figure.py --check   # pins only; writes nothing
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import registry  # noqa: E402
import svgkit as K  # noqa: E402

OUT = registry.IMAGES / "playground"
GENERATOR = "docs/figures/playground/make_resistblur_figure.py"
NAME = "playground-resistblur"
TRAILER = "<em>Closed-form toy, same formulas as the explorer; not the engine. No model badge.</em>"

# ---------------------------------------------------------------------------
# The toy physics, from the equations
# ---------------------------------------------------------------------------

SOURCE_COUNT = 41  # the core toy's midpoint samples of the 1-D source


def source_points(sigma_in: float, sigma_out: float) -> list[float]:
    """Midpoint samples of σ_in ≤ |s| ≤ σ_out: one segment (conventional) or two poles."""
    lo, hi = max(0.0, min(sigma_in, sigma_out)), max(0.0, sigma_out)
    if hi == 0:
        return [0.0]
    segments = [(-hi, hi)] if lo == 0 else [(-hi, -lo), (lo, hi)]
    per = max(1, round(SOURCE_COUNT / len(segments)))
    pts: list[float] = []
    for a, b in segments:
        pts += [a] if a == b else [a + (j + 0.5) * (b - a) / per for j in range(per)]
    return pts


def mask_order(m: int, duty: float) -> float:
    """Fourier coefficient of opaque lines (width duty·p, centred at 0) on a clear background."""
    return 1.0 - duty if m == 0 else -math.sin(math.pi * m * duty) / (math.pi * m)


def harmonics(wavelength: float, na: float, pitch: float, duty: float, sigma_out: float, sigma_in: float = 0.0) -> dict[int, float]:
    """Cosine coefficients I_q (q ≥ 0, I(x) = I_0 + 2 Σ_{q>0} I_q cos 2πqx/p) of the in-focus image."""
    fc = na / wavelength
    pts = source_points(sigma_in, sigma_out)
    m_top = int((1 + max(sigma_in, sigma_out)) * fc * pitch) + 2
    acc: dict[int, float] = {}
    for s in pts:
        inside = [m for m in range(-m_top, m_top + 1) if abs(m / pitch + s * fc) <= fc * (1 + 1e-12)]
        for m in inside:
            for k in inside:
                if m - k >= 0:
                    acc[m - k] = acc.get(m - k, 0.0) + mask_order(m, duty) * mask_order(k, duty) / len(pts)
    return acc


def gauss(sigma: float, pitch: float, q: int = 1) -> float:
    return math.exp(-2.0 * (math.pi * sigma * q / pitch) ** 2)


def image(h: dict[int, float], pitch: float, sigma: float, x: float) -> float:
    return h.get(0, 0.0) + 2.0 * sum(v * gauss(sigma, pitch, q) * math.cos(2 * math.pi * q * x / pitch) for q, v in h.items() if q > 0)


def slope(h: dict[int, float], pitch: float, sigma: float, x: float) -> float:
    k = 2 * math.pi / pitch
    return -2.0 * sum(v * gauss(sigma, pitch, q) * q * k * math.sin(q * k * x) for q, v in h.items() if q > 0)


def thickness(i: float, threshold: float, gamma: float) -> float:
    return 1.0 if i <= 0 else 1.0 / (1.0 + (i / threshold) ** (4 * gamma / math.log(10)))


def contrast(h: dict[int, float], pitch: float, sigma: float, samples: int = 2000) -> float:
    ys = [image(h, pitch, sigma, pitch * i / samples) for i in range(samples)]
    hi, lo = max(ys), min(ys)
    return (hi - lo) / (hi + lo) if hi + lo > 0 else 0.0


def printed_cd(h: dict[int, float], pitch: float, sigma: float, threshold: float) -> float:
    """Width around x = 0 where Ĩ < t (the image rises from the line centre to the space centre here)."""
    f = lambda x: image(h, pitch, sigma, x) - threshold  # noqa: E731
    if f(0) >= 0:
        return 0.0
    if f(pitch / 2) < 0:
        return pitch
    a, b = 0.0, pitch / 2
    for _ in range(200):
        mid = 0.5 * (a + b)
        a, b = (mid, b) if f(mid) < 0 else (a, mid)
    return a + b  # twice the half-width


def half_contrast_pitch(sigma: float) -> float:
    return math.pi * sigma * math.sqrt(2 / math.log(2))


def lens_cutoff(wavelength: float, na: float, sigma_out: float) -> float:
    return wavelength / ((1 + sigma_out) * na)


#: The explorer's opening state (resistblur.js DEFAULTS; preset euv = 13.5 nm, NA 0.33)
OPEN = dict(wavelength=13.5, na=0.33, pitch=32.0, duty=0.5, sigma_out=0.7, blur=5.0, gamma=5.0, threshold=0.3)


def opening():
    o = OPEN
    h = harmonics(o["wavelength"], o["na"], o["pitch"], o["duty"], o["sigma_out"])
    p, s, t = o["pitch"], o["blur"], o["threshold"]
    w = o["duty"] * p
    ib = image(h, p, s, w / 2)
    return {
        "h": h, "ca": contrast(h, p, 0.0), "cb": contrast(h, p, s), "cd_aerial": printed_cd(h, p, 0.0, t),
        "cd": printed_cd(h, p, s, t), "nils": w * abs(slope(h, p, s, w / 2)) / ib, "mean": h[0],
        "line": thickness(image(h, p, s, 0), t, o["gamma"]), "space": thickness(image(h, p, s, p / 2), t, o["gamma"]),
        "half": half_contrast_pitch(s), "cutoff": lens_cutoff(o["wavelength"], o["na"], o["sigma_out"]),
    }


def check() -> list[str]:
    """The numbers tests/explore-resistblur.test.mjs pins, recomputed from the orders."""
    errs: list[str] = []

    def close(name, got, want, tol=1e-6):
        if not abs(got - want) <= tol * max(1.0, abs(want)):
            errs.append(f"{name}: {got!r} != pinned {want!r}")

    o = opening()
    f = 24 / 41  # hand count: 12 of the 20 positive midpoints s = 1.4m/41 satisfy s ≥ λ/(p·NA) − 1 = 0.2784
    close("source fraction", sum(1 for s in source_points(0, 0.7) if abs(s) >= 13.5 / (32 * 0.33) - 1) / 41, f, 1e-15)
    close("mean I0 = 1/4 + f/pi^2", o["mean"], 0.25 + f / math.pi**2, 1e-12)
    close("aerial contrast (two-beam closed form)", o["ca"], (f / math.pi) / (0.25 + f / math.pi**2), 1e-9)
    close("aerial contrast pin", o["ca"], 0.6023981, 2e-7)
    close("G_1(5 nm, 32 nm)", gauss(5, 32), 0.6176000, 1e-7)
    close("blurred contrast pin", o["cb"], 0.3720411, 2e-7)
    close("blurred NILS = pi * contrast", o["nils"], math.pi * o["cb"], 1e-9)
    close("printed CD pin", o["cd"], 15.17503, 1e-6)
    close("aerial CD (closed form)", o["cd_aerial"], 32 / math.pi * math.acos((0.25 + f / math.pi**2 - 0.3) / (f / math.pi)), 1e-9)
    close("p_half(2)", half_contrast_pitch(2), 10.67289, 1e-6)
    close("thickness at the line centre", o["line"], 0.977597, 1e-6)
    close("thickness at the space centre", o["space"], 0.046851, 1e-5)
    hb = harmonics(193.0, 1.35, 112.0, 0.5, 0.7)
    close("193i 112 nm aerial contrast = EUV 32 nm", contrast(hb, 112.0, 0.0), o["ca"], 1e-9)
    close("G_1(5, 112)", gauss(5, 112), 0.9614238, 1e-7)
    close("G_1(30, 112)", gauss(30, 112), 0.2426251, 1e-7)
    close("p_half(5)", half_contrast_pitch(5), 26.68223, 1e-6)
    close("p_half(30)", half_contrast_pitch(30), 160.0934, 1e-6)
    close("G at p_half", gauss(30, half_contrast_pitch(30)), 0.5, 1e-12)
    close("cutoff EUV", o["cutoff"], 24.06417, 1e-6)
    close("cutoff 193i", lens_cutoff(193.0, 1.35, 0.7), 84.09586, 1e-6)
    # the dipole pin of huv-physics: k1 0.30, sigma = 1/(4 k1), ArF 193 / 0.93, under a 10 nm blur
    pd = 0.6 * 193 / 0.93
    hd = harmonics(193.0, 0.93, pd, 0.5, 5 / 6, 5 / 6)
    close("dipole aerial", contrast(hd, pd, 0.0), (2 / math.pi) / (0.5 + 2 / math.pi**2), 1e-6)
    close("dipole blurred", contrast(hd, pd, 10.0), 0.7977260, 1e-6)
    # low gamma: the same CD (the thickness at the threshold is 1/2 for any gamma), a thinner line
    close("low-gamma line", thickness(image(o["h"], 32, 5, 0), 0.3, 1.5), 0.756351, 1e-6)
    close("low-gamma space", thickness(image(o["h"], 32, 5, 16), 0.3, 1.5), 0.288262, 1e-6)
    # the engine's Gaussian bake measured exp(-2 pi^2 s^2 / p^2) on its own aerial images (resist-blur.md, In the engine)
    for blur, p, ratio in ((5, 32, 0.6176), (5, 112, 0.9614), (30, 112, 0.2426)):
        close(f"engine ratio {blur} nm at {p} nm", round(gauss(blur, p), 4), ratio, 1e-12)
    return errs


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------

class Chart:
    def __init__(self, svg: K.Svg, x, y, w, h, xlim, ylim):
        self.s, self.x, self.y, self.w, self.h, self.xlim, self.ylim = svg, x, y, w, h, xlim, ylim

    def px(self, v):
        return self.x + (v - self.xlim[0]) / (self.xlim[1] - self.xlim[0]) * self.w

    def py(self, v):
        return self.y + self.h - (v - self.ylim[0]) / (self.ylim[1] - self.ylim[0]) * self.h

    def frame(self, xticks, yticks, xlabel, ylabel, *, title=None, fmt=lambda v: f"{v:g}"):
        s = self.s
        for v in yticks:
            s.line(self.x, self.py(v), self.x + self.w, self.py(v), "grid", 1.0)
            s.text(self.x - 6, self.py(v) + 4, fmt(v), size=K.SMALL, anchor="end", color="ink2")
        for v in xticks:
            s.line(self.px(v), self.y, self.px(v), self.y + self.h, "grid", 1.0)
            if xlabel is not None:
                s.text(self.px(v), self.y + self.h + 16, fmt(v).replace("-", "−"), size=K.SMALL, color="ink2")
        s.rect(self.x, self.y, self.w, self.h, fill="none", stroke="axis", sw=1.2)
        if xlabel:
            s.text(self.x + self.w / 2, self.y + self.h + 34, xlabel, size=K.LABEL, color="ink2")
        s.text(self.x - 40, self.y + self.h / 2, ylabel, size=K.LABEL, color="ink2", rotate=-90)
        if title:
            s.text(self.x, self.y - 10, title, size=K.BASE, anchor="start", color="ink", weight=600)

    def curve(self, pts, color, *, dash=None, sw=2.0):
        self.s.polyline([(self.px(a), self.py(b)) for a, b in pts], color, sw, dash=dash)


_O = opening()
ALT = (f"Resist-blur explorer opening state, EUV 13.5 nm, NA 0.33, 32 nm pitch, 5 nm blur: left, the aerial image (contrast "
       f"{_O['ca']:.3f}) and the blurred one ({_O['cb']:.3f}) with the threshold, above the developed resist, {_O['cd']:.1f} nm wide "
       "at half thickness; right, contrast against pitch for no blur, 5 and 10 nm.")
CAPTION = (f"<strong>The resist-blur explorer's opening state.</strong> EUV 13.5 nm, NA 0.33, σ 0.7, 16 nm lines on a 32 nm pitch: "
           f"a 5 nm Gaussian blur multiplies the image's first harmonic by exp(−2π²σ<sub>b</sub>²/p²) = {gauss(5, 32):.3f}, so the "
           f"contrast falls from {_O['ca']:.3f} to {_O['cb']:.3f} while the mean stays put; a resist of contrast γ 5 then leaves "
           f"{100 * _O['line']:.0f} % of the film on the line and {100 * _O['space']:.1f} % in the space, and the line is "
           f"{_O['cd']:.1f} nm wide at half thickness. Right: the same blur pulls contrast down most at small pitch and halves it at "
           f"{_O['half']:.1f} nm, just above the lens cutoff λ/((1 + σ)NA) = {_O['cutoff']:.1f} nm. " + TRAILER)


def draw(theme: str) -> str:
    o, s = OPEN, K.Svg(900, 450, theme, "Resist blur and contrast: the explorer's opening state", ALT, generator=GENERATOR)
    p, sb, t, g = o["pitch"], o["blur"], o["threshold"], o["gamma"]
    h = _O["h"]
    xs = [-p + 2 * p * i / 400 for i in range(401)]
    top = Chart(s, 70, 44, 360, 170, (-p, p), (0.0, 0.6))
    top.frame([-p, -p / 2, 0, p / 2, p], [0, 0.2, 0.4, 0.6], None, "intensity", title="Image before and after blur")
    for centre in (-p, 0.0, p):  # the opaque lines of the mask
        x0, x1 = max(-p, centre - o["duty"] * p / 2), min(p, centre + o["duty"] * p / 2)
        s.rect(top.px(x0), top.y, top.px(x1) - top.px(x0), top.h, fill=s.tint("ink", 0.06), stroke="none")
    s.line(top.x, top.py(t), top.x + top.w, top.py(t), "muted", 1.2, dash="5 3")
    s.text(top.x + top.w + 6, top.py(t) - 2, "threshold", size=K.SMALL, anchor="start", color="ink2")
    s.text(top.x + top.w + 6, top.py(t) + 12, f"t = {t:g}", size=K.SMALL, anchor="start", color="ink2")
    top.curve([(x, image(h, p, 0.0, x)) for x in xs], "blue", dash="6 4", sw=1.8)
    top.curve([(x, image(h, p, sb, x)) for x in xs], "orange", sw=2.4)
    s.text(top.x + 6, top.y + 16, f"aerial {_O['ca']:.3f} → blurred {_O['cb']:.3f}", size=K.SMALL, anchor="start", color="ink2", halo=True)

    bot = Chart(s, 70, 236, 360, 110, (-p, p), (0.0, 1.0))
    bot.frame([-p, -p / 2, 0, p / 2, p], [0, 0.5, 1], "x (nm), line centred at 0", "resist left", fmt=lambda v: f"{v:g}")
    res = [(x, thickness(image(h, p, sb, x), t, g)) for x in xs]
    poly = [(bot.px(xs[0]), bot.py(0))] + [(bot.px(a), bot.py(b)) for a, b in res] + [(bot.px(xs[-1]), bot.py(0))]
    s.polyline(poly, "aqua", 1.6, fill=s.tint("aqua", 0.45), close=True)
    s.line(bot.x, bot.py(0.5), bot.x + bot.w, bot.py(0.5), "muted", 1.0, dash="3 3")
    s.dim_h(bot.px(-_O["cd"] / 2), bot.px(_O["cd"] / 2), bot.py(0.5), f"{_O['cd']:.1f} nm", color="ink", size=K.SMALL)

    pitches = [18 + (100 - 18) * i / 240 for i in range(241)]
    right = Chart(s, 520, 44, 350, 302, (18, 100), (0.0, 1.0))
    right.frame([20, 40, 60, 80, 100], [0, 0.2, 0.4, 0.6, 0.8, 1.0], "pitch (nm), line width half the pitch", "contrast",
                title="Contrast against pitch")
    hs = [harmonics(o["wavelength"], o["na"], q, o["duty"], o["sigma_out"]) for q in pitches]
    right.curve([(q, contrast(hq, q, 0.0, 200)) for q, hq in zip(pitches, hs)], "blue", dash="6 4", sw=1.8)
    right.curve([(q, contrast(hq, q, 5.0, 200)) for q, hq in zip(pitches, hs)], "orange", sw=2.4)
    right.curve([(q, contrast(hq, q, 10.0, 200)) for q, hq in zip(pitches, hs)], "yellow", dash="7 4", sw=2.0)
    right.curve([(q, gauss(5.0, q)) for q in pitches], "magenta", dash="2 3", sw=1.8)
    for xv in (_O["cutoff"], _O["half"]):
        s.line(right.px(xv), right.y, right.px(xv), right.y + right.h, "muted", 1.0, dash="4 3")
    for k, line in enumerate((f"dashed verticals: lens cutoff {_O['cutoff']:.1f} nm,", f"5 nm blur halves the contrast at {_O['half']:.1f} nm",
                              "(steps: the 41 source points pass in turn)")):
        s.text(right.x + right.w - 8, right.py(0.2) + 16 * k, line, size=K.SMALL, anchor="end", color="ink2", halo=True)
    s.circle(right.px(p), right.py(_O["cb"]), 4.5, fill="orange", stroke="surface", sw=1.5)
    s.swatch_legend(70, 400, [("blue", "aerial image", "dash"), ("orange", "after 5 nm blur", "line"), ("aqua", "resist left", "rect")],
                    size=K.SMALL, gap=18)
    s.swatch_legend(520, 400, [("blue", "aerial", "dash"), ("orange", "5 nm", "line"), ("yellow", "10 nm", "dash"),
                               ("magenta", "5 nm blur alone", "dash")], size=K.SMALL, gap=14)
    s.text(70, 432, "1-D scalar image (41 source points), Gaussian blur of the image, contrast curve T = 1/(1 + (Ĩ/t)^n), n = 4γ/ln 10 — a toy",
           size=K.SMALL, anchor="start", color="muted")
    return s.render()


def gen():
    errs = check()
    if errs:
        raise AssertionError("resistblur pins: " + "; ".join(errs))
    return K.write_pair(NAME, draw, OUT)


registry.register(registry.AssetSpec(
    name=NAME, kind="schematic", group="playground", subdir="playground", fmt="svg",
    alt=ALT, caption=CAPTION, pages=("playground/resist-blur.md",), generator=gen, platform_independent=True,
), module="make_resistblur_figure.py")

GENERATORS = ((NAME, gen),)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    errs = check()
    for e in errs:
        print("error:", e)
    print(f"resistblur pins: {len(errs)} error(s)")
    if "--check" in argv or errs:
        return 1 if errs else 0
    for p in gen():
        print(f"wrote {registry.rel_to_repo(p)} ({p.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
