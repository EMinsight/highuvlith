#!/usr/bin/env python3
"""Explorer e2 · the phase-shift-mask explorer's static fallback figure (``playground-psm``).

The opening state of ``docs/javascripts/explore/psm.js`` (ArF 193 nm, NA 0.93, k₁ 0.40, σ 0.5, lines of half the
pitch): left the 1-D aerial images of a binary mask, a 6 %/180° attenuated PSM and an alternating PSM over two
pitches with the three masks drawn underneath; right the image contrast of each against k₁ at the same σ, with
the cut-offs 1/(2(1 + σ)) and 0.25.

The physics is written here from the equations, not ported from the JavaScript: each mask is a list of
constant-amplitude segments over its period, its Fourier coefficients come from integrating those segments
(no hand-simplified sinc formulas), and the image is Abbe's field sum over the toy's 41 midpoint source points
(the JavaScript sums an intensity Fourier series instead). ``check()`` asserts the closed forms and the numbers
the explorer's tests pin and the page quotes, before anything is written. Nothing here is the engine.

    python docs/figures/playground/make_psm_figure.py           # check the pins, write the pair
    python docs/figures/playground/make_psm_figure.py --check   # pins only; writes nothing
"""

from __future__ import annotations

import cmath
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import registry  # noqa: E402
import svgkit as K  # noqa: E402

OUT = registry.IMAGES / "playground"
GENERATOR = "docs/figures/playground/make_psm_figure.py"
TRAILER = "<em>Closed-form toy, same formulas as the explorer; not the engine. No model badge.</em>"

# ---------------------------------------------------------------------------
# Masks as segments, coefficients by integration, Abbe field sum
# ---------------------------------------------------------------------------

MASKS = ("binary", "att", "alt")
TITLES = {"binary": "binary", "att": "attenuated PSM (6 %, 180°)", "alt": "alternating PSM"}


def segments(mask: str, pitch: float, w: float, t: float = 0.06, phase_deg: float = 180.0):
    """(period, [(x0, x1, amplitude)]) covering one period starting at −period/2; lines centred on multiples of p."""
    if mask == "alt":
        # period 2p over [−p, p): half line at −p, a π space, the line at 0, a 0 space, half line at +p
        return 2 * pitch, [(-pitch, -pitch + w / 2, 0), (-pitch + w / 2, -w / 2, -1), (-w / 2, w / 2, 0),
                           (w / 2, pitch - w / 2, 1), (pitch - w / 2, pitch, 0)]
    a = 0 if mask == "binary" else math.sqrt(t) * cmath.exp(1j * math.radians(phase_deg))
    return pitch, [(-pitch / 2, -w / 2, 1), (-w / 2, w / 2, a), (w / 2, pitch / 2, 1)]


def coefficient(n: int, period: float, segs) -> complex:
    """c_n = (1/P) ∫ t(x) e^{−2πinx/P} dx over one period, segment by segment."""
    total = 0j
    for x0, x1, amp in segs:
        if n == 0:
            total += amp * (x1 - x0)
        else:
            k = 2 * math.pi * n / period
            total += amp * (cmath.exp(-1j * k * x1) - cmath.exp(-1j * k * x0)) / (-1j * k)
    return total / period


def source(sigma: float, count: int = 41) -> list[float]:
    return [0.0] if sigma <= 0 else [-sigma + (j + 0.5) * 2 * sigma / count for j in range(count)]


class Image:
    """I(x) = mean_j |Σ_n c_n e^{iφ_nj} e^{2πinx/P}|² over the orders with |n/P + s_j·NA/λ| ≤ NA/λ."""

    def __init__(self, mask, wavelength, na, pitch, duty, sigma, *, n=1.0, defocus=0.0, t=0.06, phase_deg=180.0):
        self.pitch, self.duty = pitch, duty
        period, segs = segments(mask, pitch, duty * pitch, t, phase_deg)
        self.period = period
        fc, kmed = na / wavelength, n / wavelength
        top = int((1 + sigma) * fc * period) + 2
        coef = {m: coefficient(m, period, segs) for m in range(-top, top + 1)}
        self.fields = []
        for s in source(sigma):
            terms = []
            for m, c in coef.items():
                f = m / period + s * fc
                if abs(f) > fc * (1 + 1e-12) or abs(c) < 1e-13:
                    continue
                phi = 2 * math.pi * defocus * (kmed - math.sqrt(kmed * kmed - f * f))  # Φ_z of pipeline.md
                terms.append((m, c * cmath.exp(1j * phi)))
            self.fields.append(terms)
        self.c0 = coef[0]

    def at(self, x: float) -> float:
        tot = 0.0
        for terms in self.fields:
            tot += abs(sum(c * cmath.exp(2j * math.pi * m * x / self.period) for m, c in terms)) ** 2
        return tot / len(self.fields)

    def metrics(self, samples: int = 801) -> dict:
        ys = [self.at(-self.pitch / 2 + self.pitch * i / (samples - 1)) for i in range(samples)]
        imax, imin = max(ys), min(ys)
        edge, h = self.duty * self.pitch / 2, self.pitch * 1e-6
        i_edge = self.at(edge)
        slope = (self.at(edge + h) - self.at(edge - h)) / (2 * h)
        return {"imax": imax, "imin": imin, "contrast": (imax - imin) / (imax + imin) if imax + imin > 0 else 0.0,
                "nils": self.duty * self.pitch * abs(slope) / i_edge if i_edge > 1e-12 else math.nan}


#: the explorer's opening state (psm.js defaults): ArF dry preset, k₁ 0.40, σ 0.5, w/p 0.5, T 6 %, φ 180°, z 0
LAM, NA, K1, SIGMA, DUTY = 193.0, 0.93, 0.40, 0.5, 0.5


def pitch_of(k1: float) -> float:
    return 2 * k1 * LAM / NA


def image(mask: str, k1: float = K1, sigma: float = SIGMA, **kw) -> Image:
    return Image(mask, LAM, NA, kw.pop("pitch", pitch_of(k1)), kw.pop("duty", DUTY), sigma, **kw)


def check() -> list[str]:
    errs: list[str] = []

    def close(name, got, want, tol=1e-9):
        if not abs(got - want) <= tol * max(1.0, abs(want)):
            errs.append(f"{name}: {got!r} != {want!r}")

    rt = math.sqrt(0.06)
    # coefficients from the segment integrals against the closed forms of the page
    p = 100.0
    per, segs = segments("att", p, 30.0)
    close("att c0 = 1 − (1 + √T)·w/p", coefficient(0, per, segs).real, 1 - (1 + rt) * 0.3, 1e-12)
    close("att c1", coefficient(1, per, segs).real, -(1 + rt) * math.sin(0.3 * math.pi) / math.pi, 1e-12)
    per, segs = segments("alt", p, 30.0)
    close("alt c0", abs(coefficient(0, per, segs)), 0.0, 1e-12)
    close("alt c2", abs(coefficient(2, per, segs)), 0.0, 1e-12)
    close("alt c1 = −i·(2/π)·sin(0.35π)", coefficient(1, per, segs).imag, -(2 / math.pi) * math.sin(0.35 * math.pi), 1e-12)
    # coherent three-beam binary and attenuated, two-beam alternating (k₁ 0.6 / 0.4, σ 0)
    b = image("binary", 0.6, 0)
    close("binary I(0)", b.at(0), (0.5 - 2 / math.pi) ** 2, 1e-12)
    close("binary I(p/2)", b.at(b.pitch / 2), (0.5 + 2 / math.pi) ** 2, 1e-12)
    close("binary NILS 8", b.metrics()["nils"], 8.0, 1e-6)
    c0, c1 = 1 - (1 + rt) / 2, (1 + rt) / math.pi
    a = image("att", 0.6, 0)
    close("att I(p/2)", a.at(a.pitch / 2), (c0 + 2 * c1) ** 2, 1e-12)
    close("att NILS 4π|c1|/c0", a.metrics()["nils"], 4 * math.pi * c1 / c0, 1e-6)
    for k1 in (0.26, 0.5, 0.74):
        al = image("alt", k1, 0)
        x = 0.17 * al.pitch
        close(f"alt two-beam at k1 {k1}", al.at(x), 16 / math.pi ** 2 * math.sin(math.pi / 4) ** 2 * math.sin(math.pi * x / al.pitch) ** 2, 1e-12)
    close("alt NILS π", image("alt", 0.4, 0).metrics()["nils"], math.pi, 1e-6)
    close("alt flat below 0.25", image("alt", 0.24, 0).metrics()["contrast"], 0.0, 1e-12)
    # two-beam count at k₁ 0.45, σ 0.7 (34 of 41 points) and the explorer's pins
    f = 34 / 41
    close("binary k1 .45 σ .7", image("binary", 0.45, 0.7).metrics()["contrast"], 2 * f * 0.5 / math.pi / (0.25 + f / math.pi ** 2), 1e-8)
    close("att k1 .45 σ .7", image("att", 0.45, 0.7).metrics()["contrast"], 2 * f * c0 * c1 / (c0 ** 2 + f * c1 ** 2), 1e-8)
    for mask, want in zip(MASKS, ("0.5186", "0.6661", "0.8611")):
        got = f"{image(mask).metrics()['contrast']:.4f}"
        if got != want:
            errs.append(f"opening contrast {mask}: {got} != {want}")
    for mask, want in zip(MASKS, ("0.519", "0.666", "0.861")):  # the page's engine comparison, p 166 nm
        got = f"{image(mask, pitch=166.0).metrics()['contrast']:.3f}"
        if got != want:
            errs.append(f"p 166 contrast {mask}: {got} != {want}")
    for mask, want in (("binary", ("0.0187", "1.2919")), ("att", ("0.1723", "1.3691"))):  # near-coherent, p 249 nm
        im = image(mask, sigma=0.02, pitch=249.0)
        got = (f"{im.at(0):.4f}", f"{im.metrics()['imax']:.4f}")
        if got != want:
            errs.append(f"p 249 σ 0.02 {mask}: {got} != {want}")
    for z, want in ((-100.0, "0.234"), (0.0, "0.845"), (100.0, "0.559")):  # the page's phase-error comparison, p 187 nm
        got = f"{image('att', sigma=0.5, pitch=187.0, defocus=z, phase_deg=150.0).metrics()['contrast']:.3f}"
        if got != want:
            errs.append(f"p 187 150° z {z}: {got} != {want}")
    # scenario notes
    pins = (("focus: binary at 100 nm", image("binary", 0.55, 0, defocus=100.0).metrics()["contrast"], "0.47"),
            ("phase 150° at −100 nm", image("att", 0.45, 0.5, defocus=-100.0, phase_deg=150.0).metrics()["contrast"], "0.23"),
            ("phase 150° at +100 nm", image("att", 0.45, 0.5, defocus=100.0, phase_deg=150.0).metrics()["contrast"], "0.56"))
    for name, got, want in pins:
        if f"{got:.2f}" != want:
            errs.append(f"{name}: {got:.4f} != {want}")
    return errs


# ---------------------------------------------------------------------------
# The figure
# ---------------------------------------------------------------------------

COLOR = {"binary": "blue", "att": "orange", "alt": "aqua"}
DASH = {"binary": None, "att": "7 5", "alt": "2 4"}
_P = pitch_of(K1)
_IMG = {m: image(m) for m in MASKS}
_MET = {m: _IMG[m].metrics() for m in MASKS}
_K1S = [0.15 + 0.01 * i for i in range(86)]
_LIM = 1 / (2 * (1 + SIGMA))

PSM_ALT = (f"The phase-shift-mask explorer's opening state, ArF 193 nm, NA 0.93, σ {SIGMA:g}, k₁ {K1:.2f}: left the images of a "
           f"binary mask (contrast {_MET['binary']['contrast']:.2f}), a 6 % attenuated PSM ({_MET['att']['contrast']:.2f}) and an "
           f"alternating PSM ({_MET['alt']['contrast']:.2f}); right their contrast against k₁, the first two vanishing below "
           f"{_LIM:.3f}, the alternating one below 0.25.")
PSM_CAPTION = (f"<strong>The phase-shift-mask explorer's opening state.</strong> ArF 193 nm, NA 0.93, σ {SIGMA:g}, opaque or "
               f"attenuating lines of half the pitch at k₁ {K1:.2f} ({_P:.0f} nm): left, the 1-D scalar Abbe images of a binary mask "
               f"(contrast {_MET['binary']['contrast']:.3f}), a 6 % / 180° attenuated PSM ({_MET['att']['contrast']:.3f}) and an "
               f"alternating PSM ({_MET['alt']['contrast']:.3f}); right, contrast against k₁ at the same σ: the binary and "
               f"attenuated images vanish below 1/(2(1 + σ)) = {_LIM:.3f}, the alternating image, which has no zeroth order, "
               "only below 0.25. " + TRAILER)


def _frange(a, b, n):
    return [a + (b - a) * i / (n - 1) for i in range(n)]


def _poly(s, pts, color, dash, sw):
    if len(pts) > 1:
        s.polyline(pts, color, sw, dash=dash)


def draw_psm(theme: str) -> str:
    s = K.Svg(900, 430, theme, "Phase-shift masks: the explorer's opening state", PSM_ALT, generator=GENERATOR)
    # left: images over two pitches
    x0, y0, w, h = 70, 44, 370, 250
    ymax = 1.0
    xs = _frange(-_P, _P, 241)
    sx = lambda v: x0 + (v + _P) / (2 * _P) * w  # noqa: E731
    sy = lambda v: y0 + h - v / ymax * h  # noqa: E731
    s.text(x0, y0 - 12, f"Aerial images, k₁ {K1:.2f}, σ {SIGMA:g}", size=K.BASE, anchor="start", color="ink", weight=600)
    for v in (0, 0.25, 0.5, 0.75, 1.0):
        s.line(x0, sy(v), x0 + w, sy(v), "grid", 1.0)
        s.text(x0 - 6, sy(v) + 4, f"{v:g}", size=K.SMALL, anchor="end", color="ink2")
    for v in (-_P, -_P / 2, 0, _P / 2, _P):
        s.line(sx(v), y0, sx(v), y0 + h, "grid", 1.0)
        s.text(sx(v), y0 + h + 16, f"{v:.0f}", size=K.SMALL, color="ink2")
    s.rect(x0, y0, w, h, fill="none", stroke="axis", sw=1.2)
    s.text(x0 + w / 2, y0 + h + 34, "x (nm)", size=K.LABEL, color="ink2")
    s.text(x0 - 44, y0 + h / 2, "intensity (clear field = 1)", size=K.LABEL, color="ink2", rotate=-90)
    for m in MASKS:
        pts = [(sx(x), sy(min(ymax, _IMG[m].at(x)))) for x in xs]
        _poly(s, pts, COLOR[m], DASH[m], 2.2)
    # the three masks under the axis: dark = opaque, half-tone = absorber, hatched = π space
    lw = DUTY * _P
    for row, m in enumerate(MASKS):
        yy = y0 + h + 48 + row * 15
        s.text(x0 - 6, yy + 9, ("bin.", "att.", "alt.")[row], size=K.SMALL, anchor="end", color="ink2")
        s.rect(x0, yy, w, 10, fill=s.tint("ink", 0.06), stroke="none")
        for k in (-1, 0, 1):
            a, b = max(-_P, k * _P - lw / 2), min(_P, k * _P + lw / 2)
            s.rect(sx(a), yy, sx(b) - sx(a), 10, fill=s.tint("ink", 0.25 if m == "att" else 0.55), stroke="none")
        if m == "alt":
            a, b = -_P + lw / 2, -lw / 2  # the space centred at −p/2 carries π, the one at +p/2 carries 0
            s.rect(sx(a), yy, sx(b) - sx(a), 10, fill="none", stroke="ink2", sw=1.0, dash="2 2")
            s.text((sx(a) + sx(b)) / 2, yy + 9, "π", size=K.SMALL, color="ink")
            a, b = lw / 2, _P - lw / 2
            s.text((sx(a) + sx(b)) / 2, yy + 9, "0", size=K.SMALL, color="ink2")
    # right: contrast against k₁
    cx0, cw = 520, 350
    kx = lambda v: cx0 + (v - 0.15) / 0.85 * cw  # noqa: E731
    s.text(cx0, y0 - 12, f"Contrast against k₁, σ {SIGMA:g}", size=K.BASE, anchor="start", color="ink", weight=600)
    for v in (0, 0.25, 0.5, 0.75, 1.0):
        s.line(cx0, sy(v), cx0 + cw, sy(v), "grid", 1.0)
        s.text(cx0 - 6, sy(v) + 4, f"{v:g}", size=K.SMALL, anchor="end", color="ink2")
    for v in (0.2, 0.4, 0.6, 0.8, 1.0):
        s.line(kx(v), y0, kx(v), y0 + h, "grid", 1.0)
        s.text(kx(v), y0 + h + 16, f"{v:.1f}", size=K.SMALL, color="ink2")
    s.rect(cx0, y0, cw, h, fill="none", stroke="axis", sw=1.2)
    s.text(cx0 + cw / 2, y0 + h + 34, "k₁ of the half-pitch", size=K.LABEL, color="ink2")
    s.text(cx0 - 40, y0 + h / 2, "image contrast", size=K.LABEL, color="ink2", rotate=-90)
    for v, lab, anchor, dx in ((_LIM, f"{_LIM:.3f}", "start", 4), (0.25, "0.25", "end", -4)):
        s.line(kx(v), y0, kx(v), y0 + h, "muted", 1.0, dash="4 4")
        s.text(kx(v) + dx, y0 + 16, lab, size=K.SMALL, anchor=anchor, color="muted", halo=True)
    s.line(kx(K1), y0, kx(K1), y0 + h, "axis", 1.0, dash="3 3")
    for m in MASKS:
        pts = [(kx(k), sy(min(ymax, image(m, k).metrics(201)["contrast"]))) for k in _K1S]
        _poly(s, pts, COLOR[m], DASH[m], 2.2)
    s.swatch_legend(cx0, y0 + h + 66, [(COLOR["binary"], "binary", "line"), (COLOR["att"], "attenuated 6 %", "dash"),
                                       (COLOR["alt"], "alternating (dotted)", "dash")], size=K.SMALL, gap=14)
    s.text(cx0, y0 + h + 92, "long dashes: the cut-offs · short dashes: k₁ 0.40", size=K.SMALL, anchor="start", color="muted")
    s.text(cx0, y0 + h + 110, "scalar, thin mask, 41 source points (the explorer's model)", size=K.SMALL,
           anchor="start", color="muted")
    return s.render()


def _gen():
    errs = check()
    if errs:
        raise AssertionError("psm pins: " + "; ".join(errs))
    return K.write_pair("playground-psm", draw_psm, OUT)


gen_psm = _gen

registry.register(registry.AssetSpec(
    name="playground-psm", kind="schematic", group="playground", subdir="playground", fmt="svg",
    alt=PSM_ALT, caption=PSM_CAPTION, pages=("playground/phase-shift-masks.md",),
    generator=gen_psm, platform_independent=True,
), module="make_psm_figure.py")

GENERATORS = (("playground-psm", gen_psm),)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    errs = check()
    for e in errs:
        print("error:", e)
    print(f"psm pins: {len(errs)} error(s)")
    if "--check" in argv or errs:
        return 1 if errs else 0
    for p in gen_psm():
        print(f"wrote {registry.rel_to_repo(p)} ({p.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
