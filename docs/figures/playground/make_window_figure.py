#!/usr/bin/env python3
"""The process-window toy's static fallback figure (``playground-window-{light,dark}.svg``).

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
sys.path[:0] = [str(HERE.parent), str(HERE)]

import explorer_panel as P  # noqa: E402
import registry  # noqa: E402
import svgkit as K  # noqa: E402

OUT = registry.IMAGES / "playground"
GENERATOR = "docs/figures/playground/make_window_figure.py"
TRAILER = "<em>Closed-form toy, same formulas as the explorer; not the engine.</em>"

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
    t, R = _T, _T.reach
    c = P.SERIES[theme]
    spec = K.tokens.mix(c[3], K.tokens.theme(theme)["surface"], 0.24)
    s = K.Svg(K.PLATE_W, 392, theme, "Bossung curves and the process window of the toy", ALT, generator=GENERATOR)
    xt = [-300, -200, -100, 0, 100, 200, 300]

    # (a) the tolerance band, then one curve per dose
    s.heading(0, 1, 384, "Bossung curves", "a")
    s.rich(0, 44, "printed width through focus at doses in steps of 0.05")
    left = P.Panel(s, 34, 88, 350, 232, (-R, R), (50.0, 140.0))
    s.rect(left.x, left.py(t.w * 1.1), left.w, left.py(t.w * 0.9) - left.py(t.w * 1.1), fill=spec, stroke="none")
    left.frame(xt, [60, 80, 100, 120, 140], "focus z (nm)", "printed CD (nm)", left=0)
    for dose in DOSES:
        nominal = abs(dose - 1) < 1e-9
        left.curve([(z, t.cd(z, dose)) for z in _FOCUS], c[7] if nominal else (c[1] if dose < 1 else c[2]), 2.6 if nominal else 1.75,
                   dash="6 4" if dose < 1 - 1e-9 else None)
    left.name(0, t.cd(0, DOSES[0]), f"E = {DOSES[0]:.2f}", dy=-11, anchor="middle")
    left.name(0, t.cd(0, DOSES[-1]), f"E = {DOSES[-1]:.2f}", dy=12, anchor="middle")
    left.name(R, t.w, "E = 1", dx=-5, dy=-11, anchor="end", on=spec)
    left.name(-R, t.w * 1.1, "±10 %", dx=5, dy=-10, color="ink2")

    # (b) the window, its two edges and the 5 % EL rectangle
    s.heading(416, 1, 384, "Focus–exposure window", "b")
    s.rich(416, 44, "the doses that print in spec; EL is the exposure latitude")
    right = P.Panel(s, 446, 88, 354, 232, (-R, R), (0.80, 1.20))
    zs = [-R + 2 * R * i / 120 for i in range(121)]
    lo, hi = zip(*(t.limits(z) for z in zs))
    right.between(zs, lo, hi, spec)
    right.frame(xt, [0.8, 0.9, 1.0, 1.1, 1.2], "focus z (nm)", "relative dose E", left=416, yfmt=lambda v: f"{v:.1f}")
    for edge in (hi, lo):
        right.curve(list(zip(zs, edge)), c[3])
    rlo, rhi = t.limits(_DOF / 2)
    s.rect(right.px(-_DOF / 2), right.py(rhi), right.px(_DOF / 2) - right.px(-_DOF / 2), right.py(rlo) - right.py(rhi),
           fill="none", stroke=c[8], sw=1.6, dash="6 4")
    right.name(0, (rlo + rhi) / 2, f"**{_DOF:.0f} nm** at 5 % EL", anchor="middle", on=spec)
    right.name(0, _HI0, f"**{_EL0:.1f} %** EL in focus", dy=-11, anchor="middle")

    s.rich(0, 388, "1D scalar Abbe image, 41 source points, thin mask, constant-threshold resist; no aberrations, flare or blur.", color="muted")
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
