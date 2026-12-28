#!/usr/bin/env python3
"""The static fallback figure of the resist-blur explorer (``docs/playground/resist-blur.md``).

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
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]

import explorer_panel as P  # noqa: E402
import registry  # noqa: E402
import svgkit as K  # noqa: E402

OUT = registry.IMAGES / "playground"
GENERATOR = "docs/figures/playground/make_resistblur_figure.py"
NAME = "playground-resistblur"
TRAILER = "<em>Closed-form toy, same formulas as the explorer; not the engine.</em>"

# ---------------------------------------------------------------------------
# The toy physics, from the equations
# ---------------------------------------------------------------------------

SOURCE_COUNT = 41  # the core toy's midpoint samples of the 1-D source
CURVE_COUNT = 2001  # for the curves against pitch: fine enough to stand for a continuous source


def source_points(sigma_in: float, sigma_out: float, count: int = SOURCE_COUNT) -> list[float]:
    """Midpoint samples of σ_in ≤ |s| ≤ σ_out: one segment (conventional) or two poles."""
    lo, hi = max(0.0, min(sigma_in, sigma_out)), max(0.0, sigma_out)
    if hi == 0:
        return [0.0]
    segments = [(-hi, hi)] if lo == 0 else [(-hi, -lo), (lo, hi)]
    per = max(1, round(count / len(segments)))
    pts: list[float] = []
    for a, b in segments:
        pts += [a] if a == b else [a + (j + 0.5) * (b - a) / per for j in range(per)]
    return pts


def mask_order(m: int, duty: float) -> float:
    """Fourier coefficient of opaque lines (width duty·p, centred at 0) on a clear background."""
    return 1.0 - duty if m == 0 else -math.sin(math.pi * m * duty) / (math.pi * m)


def harmonics(wavelength: float, na: float, pitch: float, duty: float, sigma_out: float, sigma_in: float = 0.0,
              count: int = SOURCE_COUNT) -> dict[int, float]:
    """Cosine coefficients I_q (q ≥ 0, I(x) = I_0 + 2 Σ_{q>0} I_q cos 2πqx/p) of the in-focus image."""
    fc = na / wavelength
    pts = source_points(sigma_in, sigma_out, count)
    m_top = int((1 + max(sigma_in, sigma_out)) * fc * pitch) + 2
    acc: dict[int, float] = {}
    passing = Counter(tuple(m for m in range(-m_top, m_top + 1) if abs(m / pitch + s * fc) <= fc * (1 + 1e-12)) for s in pts)
    for inside, share in passing.items():
        for m in inside:
            for k in inside:
                if m - k >= 0:
                    acc[m - k] = acc.get(m - k, 0.0) + mask_order(m, duty) * mask_order(k, duty) * share / len(pts)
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


def sweep_harmonics(pitch: float) -> dict[int, float]:
    """The opening state at another pitch, from a source fine enough to stand for a continuous one."""
    o = OPEN
    return harmonics(o["wavelength"], o["na"], pitch, o["duty"], o["sigma_out"], count=CURVE_COUNT)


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
    share = (0.7 - (13.5 / (32 * 0.33) - 1)) / 0.7  # of a continuous source, for the curve
    close("aerial contrast on the curve", contrast(sweep_harmonics(32.0), 32.0, 0.0), (share / math.pi) / (0.25 + share / math.pi**2), 1e-3)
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

_O = opening()
ALT = (f"Resist-blur explorer opening state, EUV 13.5 nm, NA 0.33, 32 nm pitch, 5 nm blur: left, the aerial image (contrast "
       f"{_O['ca']:.3f}) and the blurred one ({_O['cb']:.3f}) with the threshold, above the developed resist, {_O['cd']:.1f} nm wide "
       "at half thickness; right, contrast against pitch for no blur, 5 and 10 nm.")
CAPTION = (f"<strong>The resist-blur explorer's opening state.</strong> EUV 13.5 nm, NA 0.33, σ 0.7, 16 nm lines on a 32 nm pitch. "
           f"A 5 nm Gaussian blur cuts the contrast from {_O['ca']:.3f} to {_O['cb']:.3f}; a resist of contrast γ 5 then keeps "
           f"{100 * _O['line']:.0f} % of the film on the line and {100 * _O['space']:.1f} % in the space. Right: the same blur halves "
           f"the contrast at {_O['half']:.1f} nm pitch, just above the lens cutoff of {_O['cutoff']:.1f} nm. " + TRAILER)


def draw(theme: str) -> str:
    o, s = OPEN, K.Svg(K.PLATE_W, 482, theme, "Resist blur and contrast: the explorer's opening state", ALT, generator=GENERATOR)
    p, sb, t, g, h = o["pitch"], o["blur"], o["threshold"], o["gamma"], _O["h"]
    c = P.SERIES[theme]
    xs = [-p + 2 * p * i / 400 for i in range(401)]
    s.heading(0, 1, 430, "The image, before and after blur, and the resist it leaves")
    s.rich(0, 44, f"a {sb:g} nm blur takes the contrast from {_O['ca']:.3f} to **{_O['cb']:.3f}**")
    top = P.Panel(s, 34, 88, 384, 160, (-p, p), (0.0, 0.6))
    half = o["duty"] * p / 2
    top.strips([(k * p - half, k * p + half) for k in (-1, 0, 1)], s.tint("ink", 0.07))  # the opaque lines of the mask
    top.frame([], [0, 0.2, 0.4, 0.6], None, "intensity (clear field = 1)", left=0)
    top.href(t)
    top.curve([(x, image(h, p, 0.0, x)) for x in xs], c[1], 1.8, dash="6 4")
    top.curve([(x, image(h, p, sb, x)) for x in xs], c[2], 2.6)
    top.name(p / 2, image(h, p, 0.0, p / 2), "aerial image", dy=-11, anchor="middle")
    top.name(p / 2, image(h, p, sb, p / 2), "blurred", dy=17, anchor="middle")
    top.name(0, t, f"threshold {t:g}", dy=-10, anchor="middle", color="ink2", on=s.tint("ink", 0.07))
    bot = P.Panel(s, 34, 292, 384, 104, (-p, p), (0.0, 1.0))
    left_ = [(x, thickness(image(h, p, sb, x), t, g)) for x in xs]
    bot.area(left_, s.tint(c[3], 0.24))
    bot.frame([-p, -p / 2, 0, p / 2, p], [0, 0.5, 1], "x (nm), a line at 0", "resist left, fraction of the film", left=0)
    bot.curve(left_, c[3])
    s.dim_h(bot.px(-_O["cd"] / 2), bot.px(_O["cd"] / 2), bot.py(0.5), "", color="ink", size=K.NOTE)
    bot.name(0, 0.5, f"**{_O['cd']:.1f} nm**", dy=-12, anchor="middle", on=s.tint(c[3], 0.24))

    pitches = [18 + (100 - 18) * i / 240 for i in range(241)]
    s.heading(462, 1, 338, "Contrast against pitch")
    s.rich(462, 44, "1:1 lines at three blurs, from a continuous source")
    right = P.Panel(s, 496, 88, 292, 308, (18, 100), (0.0, 1.0))
    right.frame([20, 40, 60, 80, 100], [0, 0.2, 0.4, 0.6, 0.8, 1.0], "pitch (nm)", "contrast", left=462)
    right.vref(_O["cutoff"])
    right.pointer(p)
    hs = [sweep_harmonics(q) for q in pitches]
    right.curve([(q, gauss(5.0, q)) for q in pitches], c[5], 1.8, dash="2 3")
    right.curve([(q, contrast(hq, q, 0.0, 200)) for q, hq in zip(pitches, hs)], c[1], 1.8, dash="6 4")
    right.curve([(q, contrast(hq, q, 10.0, 200)) for q, hq in zip(pitches, hs)], c[4], 1.8, dash="10 3 2 3")
    right.curve([(q, contrast(hq, q, 5.0, 200)) for q, hq in zip(pitches, hs)], c[2], 2.6)
    here = contrast(sweep_harmonics(p), p, sb)  # on the curve; the readout's 41 points give a little less
    right.dot(p, here, c[2])
    right.dot(_O["half"], 0.5, c[5], hollow=True, r=4)
    right.name(41, 0.85, "no blur", dx=-13, dy=1, anchor="end")
    right.name(p, here, "5 nm", dx=9, dy=3)
    right.name(62, 0.63, "10 nm", dx=8, dy=8)
    right.name(_O["cutoff"], 1.0, f"cutoff {_O['cutoff']:.1f} nm", dx=5, dy=12, color="ink2")
    s.swatch_legend(462, 452, [(c[5], f"5 nm blur alone; ring: half, at {_O['half']:.1f} nm", "dash")], size=K.NOTE)
    s.rich(0, 476, "Shaded: the opaque lines. 1D scalar image, 41 source points; Gaussian blur; contrast curve 1/(1 + (I/t)^{n}), n = 4γ/ln 10.", color="muted")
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
