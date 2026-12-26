#!/usr/bin/env python3
"""Explorer e1 · the process-window toy's static fallback figure (``playground-window-{light,dark}.svg``).

Stands in for the ``window`` explorer (``docs/javascripts/explore/window.js``) where JavaScript does not run
(github.com, print, no-JS); the page hides it when the widget mounts. Standard library + svgkit only.

The physics is written here from the equations on ``docs/playground/process-window.md``, not ported from the
JavaScript: a 1-D scalar Abbe image of opaque lines (thin mask, exact defocus phase, the core toy's 41 source
points on one pupil diameter), a constant-threshold resist at relative dose E (edge at I = t_s/E, t_s chosen so the
line prints on size in focus at E = 1), and the in-spec window E_lo(z) = t_s/I(w(1+tol)/2; z),
E_hi(z) = t_s/I(w(1−tol)/2; z), valid while the image rises monotonically from the line centre (asserted).
Where the JavaScript searches rectangles on a refined focus grid, this script uses the symmetry of an aberration-free
window: the best rectangle of focus extent F is centred, so the DOF at an EL is found by bisection in continuous
focus. ``check()`` asserts the values ``tests/explore-window.test.mjs`` pins (run before every write and by --check).

    python docs/figures/playground/make_window_figure.py           # check the pins, write the pair
    python docs/figures/playground/make_window_figure.py --check   # pins only; writes nothing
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
GENERATOR = "docs/figures/playground/make_window_figure.py"
TRAILER = "<em>Closed-form toy, same formulas as the explorer; not the engine. No model badge.</em>"

#: The explorer's presets used here (huv-physics.js PRESETS): λ (nm), NA, medium index n.
PRESETS = {"arf": (193.0, 0.93, 1.0), "euv": (13.5, 0.33, 1.0), "hna": (13.5, 0.55, 1.0)}


# ---------------------------------------------------------------------------
# The toy, from the equations
# ---------------------------------------------------------------------------


class Toy:
    """One grating, optics and source. Lengths in nm; intensity in units of the clear field."""

    def __init__(self, preset="arf", k1=0.45, duty=0.5, sigma_in=0.0, sigma_out=0.7, tol=0.10):
        self.lam, self.na, self.n = PRESETS[preset]
        self.pitch = 2 * k1 * self.lam / self.na
        self.w = duty * self.pitch
        self.tol = tol
        self.unit = self.lam / self.na ** 2                 # λ/NA²
        self.reach = 1.5 * self.n * self.unit                # the explorer's focus range: ±1.5 nλ/NA²
        self.src = self._sources(sigma_in, sigma_out)
        fc = self.na / self.lam
        top = int((1 + max(sigma_in, sigma_out)) * fc * self.pitch) + 1
        # (order m, its coefficient c_m, and per source point the pupil frequency f) for the orders that pass
        self.passing = []
        for s in self.src:
            row = []
            for m in range(-top, top + 1):
                f = m / self.pitch + s * fc
                if abs(f) <= fc * (1 + 1e-12):
                    row.append((m, self._coef(m), f))
            self.passing.append(row)
        self.ts = self.intensity(self.w / 2, 0.0)            # threshold that prints w in focus at E = 1

    def _coef(self, m):
        """Fourier coefficient of an opaque line of width w centred on x = 0, clear elsewhere."""
        r = self.w / self.pitch
        return 1 - r if m == 0 else -math.sin(math.pi * m * r) / (math.pi * m)

    @staticmethod
    def _sources(sin, sout, count=41):
        """Midpoint samples over σ_in ≤ |s| ≤ σ_out. The core rounds count/segments half-up (41 → 21 per pole) and
        a zero-width pole is a single point; matching that keeps this script on the explorer's source."""
        if sin <= 0:
            return [-sout + (j + 0.5) * 2 * sout / count for j in range(count)]
        if sin >= sout:
            return [-sout, sout]
        per = int(count / 2 + 0.5)
        out = []
        for a, b in ((-sout, -sin), (sin, sout)):
            out += [a + (j + 0.5) * (b - a) / per for j in range(per)]
        return out

    def intensity(self, x, z):
        k = self.n / self.lam
        total = 0.0
        for row in self.passing:
            field = 0j
            for m, c, f in row:
                phase = 2 * math.pi * z * (k - math.sqrt(k * k - f * f))  # the engine's Φ_z sign (pipeline.md)
                field += c * cmath.exp(1j * (phase + 2 * math.pi * m * x / self.pitch))
            total += abs(field) ** 2
        return total / len(self.passing)

    def rising(self, z, samples=96):
        """True if I(x; z) never falls between the line centre and the space centre (the formulas below need it)."""
        prev = -1.0
        for i in range(samples + 1):
            v = self.intensity(self.pitch / 2 * i / samples, z)
            if v < prev - 1e-12:
                return False
            prev = v
        return True

    def limits(self, z):
        """In-spec relative doses at focus z: the line is w(1 ± tol) wide where I = t_s/E."""
        return self.ts / self.intensity(self.w * (1 + self.tol) / 2, z), self.ts / self.intensity(self.w * (1 - self.tol) / 2, z)

    def cd(self, z, dose):
        """Printed line width 2·x₁ at dose E (x₁ = first x ≥ 0 with I ≥ t_s/E); None if no line or the space closed."""
        t = self.ts / dose
        if self.intensity(0.0, z) >= t:
            return None
        a, b = 0.0, None
        for i in range(1, 49):
            x = self.pitch / 2 * i / 48
            if self.intensity(x, z) >= t:
                a, b = self.pitch / 2 * (i - 1) / 48, x
                break
        if b is None:
            return None
        for _ in range(40):
            mid = 0.5 * (a + b)
            if self.intensity(mid, z) < t:
                a = mid
            else:
                b = mid
        return a + b


def el_pct(lo, hi):
    return 200 * (hi - lo) / (hi + lo) if hi > lo else 0.0


def dof_at_el(toy: Toy, el: float) -> float:
    """Largest centred focus extent whose dose interval still has EL ≥ el (bisection on the half-extent)."""
    a, b = 0.0, toy.reach
    for _ in range(60):
        mid = 0.5 * (a + b)
        if el_pct(*toy.limits(mid)) >= el:
            a = mid
        else:
            b = mid
    return 2 * a


def centred_is_best(toy: Toy, half: float, steps: int = 24) -> bool:
    """The centred rectangle is optimal when E_lo never falls and E_hi never rises with |z| (the window is even)."""
    prev = toy.limits(0.0)
    for i in range(1, steps + 1):
        cur = toy.limits(half * i / steps)
        if cur[0] < prev[0] - 1e-12 or cur[1] > prev[1] + 1e-12:
            return False
        prev = cur
    return True


def check() -> list[str]:
    """The values tests/explore-window.test.mjs pins. The engine, run on the toy's images, agrees within 0.5 nm."""
    errs: list[str] = []

    def close(name, got, want, tol):
        if not abs(got - want) <= tol:
            errs.append(f"{name}: {got!r} != pinned {want!r} (±{tol})")

    t = Toy()
    if not all(t.rising(z) for z in (0.0, 150.0, 300.0)):
        errs.append("opening state: the image is not monotone, the closed-form limits do not apply")
    close("pitch", t.pitch, 186.7742, 1e-4)
    close("t_s", t.ts, 0.334022, 5e-7)
    lo, hi = t.limits(0.0)
    close("E_lo(0)", lo, 0.88998, 1e-5)
    close("E_hi(0)", hi, 1.14106, 1e-5)
    close("EL at best focus", el_pct(lo, hi), 24.725, 1e-3)
    if not centred_is_best(t, 200.0):
        errs.append("opening state: the window is not even and unimodal")
    close("DOF at 5 % EL", dof_at_el(t, 5.0), 375.682, 0.01)
    # 1:1 lines, no source point with both first orders: I(p/4; z) is the same at every focus, so E = 1 is iso-focal.
    close("iso-focal dose (1:1)", t.ts / t.intensity(t.pitch / 4, 250.0), 1.0, 1e-9)

    tight = Toy(k1=0.32)
    close("tight EL", el_pct(*tight.limits(0.0)), 7.203, 1e-3)
    close("tight DOF", dof_at_el(tight, 5.0), 153.231, 0.01)

    sm = 1 / (4 * 0.32)
    dip = Toy(k1=0.32, sigma_in=sm, sigma_out=sm)
    a, b = 0.25 + 1 / math.pi ** 2, 1 / math.pi
    s = math.sin(0.05 * math.pi)
    close("dipole EL (two-beam closed form)", el_pct(*dip.limits(0.0)), el_pct(1 / (a + b * s), 1 / (a - b * s)), 1e-9)
    close("dipole EL value", el_pct(*dip.limits(0.0)), 28.347, 1e-3)
    for z in (100.0, 300.0):
        close(f"dipole flat at {z:g} nm", dip.intensity(20.0, z), dip.intensity(20.0, 0.0), 1e-12)

    euv, hna = Toy(preset="euv", k1=0.4), Toy(preset="hna", k1=0.4)
    close("EUV EL", el_pct(*euv.limits(0.0)), 20.097, 1e-3)
    close("High-NA EL = EUV EL", el_pct(*hna.limits(0.0)), el_pct(*euv.limits(0.0)), 1e-9)
    d_euv, d_hna = dof_at_el(euv, 5.0), dof_at_el(hna, 5.0)
    close("EUV DOF", d_euv, 236.560, 0.01)
    close("High-NA DOF", d_hna, 81.045, 0.01)
    close("EUV DOF / (λ/NA²)", round(d_euv / euv.unit, 2), 1.91, 1e-9)
    close("High-NA DOF / (λ/NA²)", round(d_hna / hna.unit, 2), 1.82, 1e-9)

    sparse = Toy(duty=0.4)
    close("sparse iso-focal dose t_s/I(p/4)", round(sparse.ts / sparse.intensity(sparse.pitch / 4, 0.0), 2), 0.79, 1e-9)
    close("sparse I(p/4) focus-independent", sparse.intensity(sparse.pitch / 4, 120.0), sparse.intensity(sparse.pitch / 4, 0.0), 1e-12)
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

    def frame(self, xticks, yticks, xlabel, ylabel, title, yfmt):
        s = self.s
        for v in yticks:
            s.line(self.x, self.py(v), self.x + self.w, self.py(v), "grid", 1.0)
            s.text(self.x - 6, self.py(v) + 4, yfmt(v), size=K.SMALL, anchor="end", color="ink2")
        for v in xticks:
            s.line(self.px(v), self.y, self.px(v), self.y + self.h, "grid", 1.0)
            s.text(self.px(v), self.y + self.h + 16, f"{v:g}".replace("-", "−"), size=K.SMALL, color="ink2")
        s.rect(self.x, self.y, self.w, self.h, fill="none", stroke="axis", sw=1.2)
        s.text(self.x + self.w / 2, self.y + self.h + 34, xlabel, size=K.LABEL, color="ink2")
        s.text(self.x - 48, self.y + self.h / 2, ylabel, size=K.LABEL, color="ink2", rotate=-90)
        s.text(self.x, self.y - 10, title, size=K.BASE, anchor="start", color="ink", weight=600)

    def inside(self, xv, yv):
        return self.xlim[0] <= xv <= self.xlim[1] and self.ylim[0] <= yv <= self.ylim[1]

    def curves(self, pts, color, *, dash=None, sw=2.0):
        """Polylines through the points, broken at gaps (None) and outside the frame."""
        run = []
        for xv, yv in pts + [(None, None)]:
            if yv is not None and self.inside(xv, yv):
                run.append((self.px(xv), self.py(yv)))
                continue
            if len(run) > 1:
                self.s.polyline(run, color, sw, dash=dash)
            run = []


DOSES = [1 + (k - 3) * 0.05 for k in range(7)]
EL_REQ = 5.0
_T = Toy()
_LO0, _HI0 = _T.limits(0.0)
_EL0 = el_pct(_LO0, _HI0)
_DOF = dof_at_el(_T, EL_REQ)
_FOCUS = [-_T.reach + 2 * _T.reach * i / 60 for i in range(61)]

ALT = (f"The toy's opening state, ArF 193 nm, NA 0.93, σ 0.7, {_T.w:.1f} nm lines on a {_T.pitch:.1f} nm pitch: left, "
       f"Bossung curves of line width against focus for doses 0.85 to 1.15, the dose-to-size curve flat; right, the "
       f"focus–dose window, {_EL0:.1f} % exposure latitude in focus, and the 5 % latitude rectangle, {_DOF:.0f} nm wide.")
CAPTION = (f"<strong>The process-window toy's opening state.</strong> ArF 193 nm, NA 0.93, conventional σ 0.7, "
           f"{_T.w:.1f} nm lines on a {_T.pitch:.1f} nm pitch (k₁ 0.45), a constant-threshold resist and a ±10 % CD "
           f"tolerance: (a) Bossung curves at doses 0.85 to 1.15 of the dose-to-size; (b) the in-spec window, "
           f"{_EL0:.1f} % exposure latitude at best focus, and the widest rectangle with 5 % exposure latitude, "
           f"{_DOF:.0f} nm of focus. " + TRAILER)


def draw(theme: str) -> str:
    t = _T
    s = K.Svg(900, 456, theme, "Bossung curves and the process window of the toy", ALT, generator=GENERATOR)
    R = t.reach
    xt = [-300, -200, -100, 0, 100, 200, 300]
    left = Chart(s, 78, 44, 340, 290, (-R, R), (50.0, 140.0))
    right = Chart(s, 540, 44, 330, 290, (-R, R), (0.80, 1.20))
    left.frame(xt, [60, 80, 100, 120, 140], "focus z (nm)", "printed CD (nm)", "(a) Bossung curves", lambda v: f"{v:g}")
    right.frame(xt, [0.8, 0.9, 1.0, 1.1, 1.2], "focus z (nm)", "relative dose E", "(b) Focus–exposure window",
                lambda v: f"{v:.1f}")

    # (a) tolerance band, then one curve per dose with its dose written at the right end
    s.rect(left.x, left.py(t.w * 1.1), left.w, left.py(t.w * 0.9) - left.py(t.w * 1.1), fill=s.tint("aqua", 0.25), stroke="none")
    for dose in DOSES:
        col = "violet" if abs(dose - 1) < 1e-9 else ("blue" if dose < 1 else "orange")
        pts = [(z, t.cd(z, dose)) for z in _FOCUS]
        left.curves(pts, col, dash="6 4" if dose < 1 - 1e-9 else None, sw=3.0 if abs(dose - 1) < 1e-9 else 1.8)
    s.text(left.x + left.w / 2, left.y + 16, "E = 0.85, 0.90, 0.95 (dashed, top)", size=K.SMALL, color="ink2", halo=True)
    s.text(left.x + left.w / 2, left.y + left.h - 8, "E = 1.05, 1.10, 1.15 (bottom)", size=K.SMALL, color="ink2", halo=True)
    s.text(left.x + 6, left.py(t.w * 1.1) - 6, "±10 % band", size=K.SMALL, anchor="start", color="ink2", halo=True)

    # (b) the window, its two boundary curves and the 5 % EL rectangle
    zs = [-R + 2 * R * i / 120 for i in range(121)]
    lims = [t.limits(z) for z in zs]
    poly = [(right.px(z), right.py(min(1.2, hi))) for z, (lo, hi) in zip(zs, lims)]
    poly += [(right.px(z), right.py(max(0.8, lo))) for z, (lo, hi) in reversed(list(zip(zs, lims)))]
    s.polyline(poly, "aqua", 0.0, fill=s.tint("aqua", 0.30), close=True)
    right.curves([(z, hi) for z, (lo, hi) in zip(zs, lims)], "aqua", sw=2.0)
    right.curves([(z, lo) for z, (lo, hi) in zip(zs, lims)], "aqua", sw=2.0)
    rlo, rhi = t.limits(_DOF / 2)
    s.rect(right.px(-_DOF / 2), right.py(rhi), right.px(_DOF / 2) - right.px(-_DOF / 2), right.py(rlo) - right.py(rhi),
           fill="none", stroke="red", sw=1.8, dash="6 4")
    s.text(right.px(0), right.py(rhi) - 6, f"5 % EL: {_DOF:.0f} nm", size=K.SMALL, color="ink", halo=True)
    s.text(right.px(0), right.py(_HI0) + 18, f"{_EL0:.1f} % EL in focus", size=K.SMALL, color="ink2", halo=True)
    s.swatch_legend(78, 390, [("blue", "under-dose", "dash"), ("violet", "dose-to-size E = 1", "line"), ("orange", "over-dose", "line"),
                              ("aqua", "±10 % CD band", "rect")], size=K.SMALL, gap=18)
    s.swatch_legend(78, 414, [("aqua", "in spec: upper edge CD −10 %, lower edge CD +10 %", "rect"),
                              ("red", "widest rectangle with 5 % EL", "dash")], size=K.SMALL, gap=18)
    s.text(78, 440, "1-D scalar Abbe image, 41 source points, thin mask, constant-threshold resist; no aberrations, flare or blur.",
           size=K.SMALL, anchor="start", color="muted")
    return s.render()


def gen():
    errs = check()
    if errs:
        raise AssertionError("window pins: " + "; ".join(errs))
    return K.write_pair("playground-window", draw, OUT)


registry.register(registry.AssetSpec(
    name="playground-window", kind="schematic", group="playground", subdir="playground", fmt="svg",
    alt=ALT, caption=CAPTION, pages=("playground/process-window.md",), generator=gen, platform_independent=True,
), module="make_window_figure.py")

GENERATORS = (("playground-window", gen),)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    errs = check()
    for e in errs:
        print("error:", e)
    print(f"window pins: {len(errs)} error(s)")
    if "--check" in argv or errs:
        return 1 if errs else 0
    for p in gen():
        print(f"wrote {registry.rel_to_repo(p)} ({p.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
