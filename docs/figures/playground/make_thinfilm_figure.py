#!/usr/bin/env python3
"""The static fallback figure of the thin-film explorer (``docs/playground/thin-film.md``).

One scripted SVG pair (svgkit, standard library only, so platform independent) showing the explorer's opening
state: 150 nm of resist on silicon at 157.63 nm with the engine database's constants. Three panels: the standing
wave |E(z)|² through the resist, the swing curve (reflectance and absorbed fraction against resist thickness)
and the reflectance into the resist against BARC thickness.

The physics is written here independently of ``docs/javascripts/explore/thinfilm.js``: the browser uses the 2×2
characteristic matrix and a closed-form depth integral; this script uses the Airy recursion for the generalised
reflection coefficients, forward and backward wave amplitudes matched at each interface, Simpson integration and
its own minimum search. ``check()`` asserts the same pins as ``tests/explore-thinfilm.test.mjs`` (engine values,
hand values, and the explorer's own readouts), and runs before every write and under ``--check``.

    python docs/figures/playground/make_thinfilm_figure.py           # check the pins, write the pair
    python docs/figures/playground/make_thinfilm_figure.py --check   # pins only; writes nothing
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
GENERATOR = "docs/figures/playground/make_thinfilm_figure.py"
TRAILER = "<em>Closed-form toy, same formulas as the explorer; not the engine. No model badge.</em>"

# ---------------------------------------------------------------------------
# Physics: Airy recursion, normal incidence, N = n + ik (k >= 0), fields e^{i(kz - wt)}
# ---------------------------------------------------------------------------

#: The explorer's opening state: huv.refractive_index("VUV_resist" | "VUV_BARC" | "Si", 157.63), printed on the page.
LAM = 157.63
RESIST = complex(1.65, 0.015)
BARC = complex(1.5, 0.25)
SI = complex(0.8842, 2.1042)
D0 = 150.0
#: The explorer's illustrative presets (the engine database has no entries at these wavelengths).
KRF = (248.0, complex(1.75, 0.01), complex(1.6, 0.4), complex(1.6, 3.6))
ARF = (193.0, complex(1.7, 0.02), complex(1.8, 0.35), complex(0.9, 2.8))


def fresnel(n1: complex, n2: complex) -> complex:
    return (n1 - n2) / (n1 + n2)


def rho_tops(lam: float, n0: complex, layers: list[tuple[float, complex]], sub: complex) -> list[complex]:
    """b/a at the top of each layer (just inside it), from the substrate up; then r at the stack top."""
    media = [n0] + [n for _d, n in layers] + [sub]
    rho_below = 0j  # the substrate has no backward wave
    out: list[complex] = []
    for j in range(len(layers), 0, -1):
        d, n = layers[j - 1]
        r = fresnel(media[j], media[j + 1])
        gamma = (r + rho_below) / (1 + r * rho_below)  # at the bottom of layer j, looking down
        rho_below = gamma * cmath.exp(2j * 2 * math.pi * n * d / lam)  # carried up to the top of layer j
        out.insert(0, rho_below)
    r0 = fresnel(media[0], media[1])
    top = (r0 + rho_below) / (1 + r0 * rho_below) if layers else r0
    return out + [top]


def amplitudes(lam, n0, layers, sub):
    """r and the forward amplitude a_j of every layer (E_j(z') = a_j (e^{iκz'} + ρ_j e^{-iκz'})), by E continuity."""
    rhos = rho_tops(lam, n0, layers, sub)
    r = rhos[-1]
    e_top = 1 + r  # E just below the stack top
    out = []
    for (d, n), rho in zip(layers, rhos[:-1]):
        a = e_top / (1 + rho)
        out.append((a, rho))
        kap = 2 * math.pi * n / lam
        e_top = a * (cmath.exp(1j * kap * d) + rho * cmath.exp(-1j * kap * d))
    return r, out, e_top  # e_top is now E at the substrate surface


def e2_at(lam, layers, sub, z, n0=1.0):
    r, amps, _ = amplitudes(lam, n0, layers, sub)
    top = 0.0
    for (d, n), (a, rho) in zip(layers, amps):
        if z <= top + d + 1e-12:
            kap = 2 * math.pi * n / lam
            zz = z - top
            return abs(a * (cmath.exp(1j * kap * zz) + rho * cmath.exp(-1j * kap * zz))) ** 2
        top += d
    raise ValueError("z below the stack")


def stack(d=D0, barc=0.0, lam=LAM, res=RESIST, bar=BARC, sub=SI):
    layers = [(d, res)] + ([(barc, bar)] if barc > 0 else [])
    return lam, layers, sub


def refl(d=D0, barc=0.0, **kw) -> float:
    lam, layers, sub = stack(d, barc, **kw)
    return abs(rho_tops(lam, 1.0, layers, sub)[-1]) ** 2


def simpson(f, a, b, n=1200):
    h = (b - a) / n
    return h / 3 * sum((1 if i in (0, n) else (4 if i % 2 else 2)) * f(a + i * h) for i in range(n + 1))


def mean_e2(d=D0, barc=0.0, **kw) -> float:
    lam, layers, sub = stack(d, barc, **kw)
    return simpson(lambda z: e2_at(lam, layers, sub, z), 0.0, d)


def absorbed(d=D0, barc=0.0, lam=LAM, res=RESIST, **kw) -> float:
    alpha = 4 * math.pi * res.imag / lam
    return alpha * res.real * mean_e2(d, barc, lam=lam, res=res, **kw)


def absorbed_ref(d=D0, lam=LAM, res=RESIST) -> float:
    """Absorbed in the resist if nothing came back from below: T_top (1 - e^{-αd})."""
    t_top = res.real * abs(2 / (1 + res)) ** 2
    return t_top * (1 - math.exp(-4 * math.pi * res.imag * d / lam))


def dose_factor(d=D0, barc=0.0, lam=LAM, res=RESIST, **kw) -> float:
    ref = simpson(lambda z: abs(2 / (1 + res)) ** 2 * math.exp(-4 * math.pi * res.imag * z / lam), 0.0, d)
    return mean_e2(d, barc, lam=lam, res=res, **kw) / ref


def swing(d=D0, barc=0.0, lam=LAM, res=RESIST, **kw) -> dict:
    """Max/min of R and of the dose factor over one period λ/2n centred on d (97 samples, as the explorer)."""
    per = lam / (2 * res.real)
    lo = max(1.0, d - per / 2)
    ds = [lo + per * i / 96 for i in range(97)]
    rs = [refl(x, barc, lam=lam, res=res, **kw) for x in ds]
    gs = [dose_factor(x, barc, lam=lam, res=res, **kw) for x in ds]
    return {"period": per, "rmin": min(rs), "rmax": max(rs), "ratio": (max(gs) - min(gs)) / ((max(gs) + min(gs)) / 2)}


def bottom_r(barc, lam=LAM, res=RESIST, bar=BARC, sub=SI) -> float:
    """Reflectance into the resist from the BARC and substrate below it."""
    layers = [(barc, bar)] if barc > 0 else []
    return abs(rho_tops(lam, res, layers, sub)[-1]) ** 2


def hand_swing(d=D0, barc=0.0, lam=LAM, res=RESIST, **kw) -> float:
    rho = abs(fresnel(res, 1.0)) * math.sqrt(bottom_r(barc, lam=lam, res=res, **kw)) * math.exp(-4 * math.pi * res.imag * d / lam)
    return 4 * rho / (1 + rho * rho)


def barc_minima(hi=200.0, **kw) -> list[tuple[float, float]]:
    """Interior local minima of bottom_r on a 0.05 nm grid, refined by a three-point parabola, then bisection on the slope."""
    step = 0.05
    xs = [i * step for i in range(int(round(hi / step)) + 1)]
    ys = [bottom_r(x, **kw) for x in xs]
    out = []
    for i in range(1, len(xs) - 1):
        if ys[i] < ys[i - 1] and ys[i] <= ys[i + 1]:
            lo, hi_ = xs[i - 1], xs[i + 1]
            for _ in range(60):  # bisection on the sign of the central-difference slope
                mid = (lo + hi_) / 2
                h = 1e-6
                if bottom_r(mid + h, **kw) - bottom_r(mid - h, **kw) > 0:
                    hi_ = mid
                else:
                    lo = mid
            x = (lo + hi_) / 2
            out.append((x, bottom_r(x, **kw)))
    return out


# ---------------------------------------------------------------------------
# Pins (the same values tests/explore-thinfilm.test.mjs asserts)
# ---------------------------------------------------------------------------


def check() -> list[str]:
    errs: list[str] = []

    def near(name, got, want, tol):
        if not abs(got - want) <= tol:
            errs.append(f"{name}: {got!r} vs {want!r} (tol {tol})")

    def fmt(name, got, want):
        if got != want:
            errs.append(f"{name}: {got} vs {want}")

    # Engine values (FilmStackConfig, docs/processes/thin-film.md) and hand values.
    near("engine default 157", abs(rho_tops(157.0, 1.0, [(150.0, RESIST)], 0.88 + 2.10j)[-1]) ** 2, 0.258433, 5e-7)
    near("engine default 157.63", abs(rho_tops(157.63, 1.0, [(150.0, RESIST)], 0.88 + 2.10j)[-1]) ** 2, 0.274712, 5e-7)
    fmt("engine ARC", f"{abs(rho_tops(157.63, 1.0, [(150.0, RESIST), (60.0, 1.8 + 0.3j)], 0.88 + 2.10j)[-1]) ** 2:.4f}", "0.0423")
    fmt("Airy 50 nm k 0.3", f"{abs(rho_tops(157.0, 1.0, [(50.0, 1.65 + 0.3j)], 0.88 + 2.10j)[-1]) ** 2:.3f}", "0.135")
    near("Fresnel 1.5", abs(rho_tops(193.0, 1.0, [], 1.5)[-1]) ** 2, 0.04, 1e-15)
    near("quarter wave", abs(rho_tops(200.0, 1.0, [(200 / 6, 1.5)], 2.25)[-1]) ** 2, 0.0, 1e-15)
    lossless = [(73.0, 1.46), (41.0, 2.1), (120.0, 1.7)]
    r, _amps, e_sub = amplitudes(248.0, 1.0, lossless, 3.2)
    near("R + T", abs(r) ** 2 + 3.2 * abs(e_sub) ** 2, 1.0, 1e-12)
    nb = math.sqrt(1.5 * 2.4)
    qm = barc_minima(200.0, lam=200.0, res=1.5, bar=nb, sub=2.4)
    near("BARC quarter-wave minimum", qm[0][0], 200 / (4 * nb), 1e-5)
    near("BARC quarter-wave null", qm[0][1], 0.0, 1e-12)

    # The explorer's readouts at its opening state and in its scenarios.
    fmt("R", f"{refl():.4f}", "0.2748")
    fmt("absorbed", f"{absorbed():.4f}", "0.2445")
    fmt("absorbed ref", f"{absorbed_ref():.4f}", "0.1543")
    sw = swing()
    fmt("swing ratio", f"{sw['ratio']:.4f}", "0.5353")
    fmt("swing rmin", f"{sw['rmin']:.4f}", "0.1309")
    fmt("swing rmax", f"{sw['rmax']:.4f}", "0.5156")
    fmt("period", f"{sw['period']:.1f}", "47.8")
    fmt("hand swing", f"{hand_swing():.4f}", "0.5421")
    fmt("bottom R bare", f"{bottom_r(0.0):.3f}", "0.454")
    mins = barc_minima()
    deepest = min(mins, key=lambda m: m[1])
    fmt("first BARC minimum", f"{mins[0][0]:.1f} {mins[0][1]:.4f}", "37.0 0.0387")
    fmt("deepest BARC minimum", f"{deepest[0]:.1f} {deepest[1]:.2e}", "86.9 2.27e-04")
    e2 = [e2_at(*stack(), z * 0.1) for z in range(1501)]
    fmt("|E|² range", f"{min(e2):.4f} {max(e2):.4f}", "0.0726 1.5720")
    fmt("R with BARC", f"{refl(barc=86.9):.4f}", "0.0661")
    fmt("swing with BARC", f"{swing(barc=86.9)['ratio']:.4f}", "0.0126")
    lam, res, bar, sub = KRF
    fmt("KrF period", f"{lam / (2 * res.real):.1f}", "70.9")
    fmt("KrF bottom R", f"{bottom_r(0.0, lam=lam, res=res, bar=bar, sub=sub):.3f}", "0.532")
    fmt("KrF swing", f"{swing(lam=lam, res=res, bar=bar, sub=sub)['ratio']:.3f}", "0.708")
    lam, res, bar, sub = ARF
    fmt("ArF period", f"{lam / (2 * res.real):.1f}", "56.8")
    adeep = min(barc_minima(lam=lam, res=res, bar=bar, sub=sub), key=lambda m: m[1])
    fmt("ArF deepest BARC", f"{adeep[0]:.1f}", "81.4")
    if not swing(barc=81.4, lam=lam, res=res, bar=bar, sub=sub)["ratio"] < 1e-3:
        errs.append("ArF swing with its BARC is not below 0.1 %")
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

    def frame(self, xticks, yticks, xlabel, ylabel, title, yfmt=lambda v: f"{v:g}"):
        s = self.s
        for v in yticks:
            s.line(self.x, self.py(v), self.x + self.w, self.py(v), "grid", 1.0)
            s.text(self.x - 6, self.py(v) + 4, yfmt(v), size=K.SMALL, anchor="end", color="ink2")
        for v in xticks:
            s.line(self.px(v), self.y, self.px(v), self.y + self.h, "grid", 1.0)
            s.text(self.px(v), self.y + self.h + 16, f"{v:g}", size=K.SMALL, color="ink2")
        s.rect(self.x, self.y, self.w, self.h, fill="none", stroke="axis", sw=1.2)
        s.text(self.x + self.w / 2, self.y + self.h + 34, xlabel, size=K.SMALL, color="ink2")
        s.text(self.x - 38, self.y + self.h / 2, ylabel, size=K.SMALL, color="ink2", rotate=-90)
        s.text(self.x, self.y - 10, title, size=K.BASE, anchor="start", color="ink", weight=600)

    def curve(self, pts, color, dash=None, sw=2.0):
        pts = [(self.px(a), self.py(b)) for a, b in pts]
        self.s.polyline(pts, color, sw, dash=dash)


def _summary():
    sw = swing()
    mins = barc_minima()
    deepest = min(mins, key=lambda m: m[1])
    return sw, mins, deepest


SW, MINS, DEEPEST = _summary()
ALT = (f"Three panels for 150 nm of resist on silicon at 157.63 nm: the standing wave |E|² through the resist, minima "
       f"{SW['period']:.1f} nm apart; the swing curve, reflectance {100 * refl():.1f} % at 150 nm; and the reflectance into the "
       f"resist against BARC thickness, lowest at {DEEPEST[0]:.1f} nm.")
CAPTION = (f"<strong>The explorer's opening state.</strong> 150 nm of resist on silicon at 157.63 nm with the engine database's "
           f"constants: (a) |E(z)|² through the resist, solid, against the light with nothing coming back from below, dashed; "
           f"(b) the swing curve, reflectance {100 * refl():.1f} % at 150 nm, and the fraction absorbed in the resist; (c) the "
           f"reflectance into the resist against the thickness of a BARC (1.5 + 0.25i), first minimum {100 * MINS[0][1]:.1f} % at "
           f"{MINS[0][0]:.1f} nm, deepest {100 * DEEPEST[1]:.2f} % at {DEEPEST[0]:.1f} nm. " + TRAILER)


def draw(theme: str) -> str:
    s = K.Svg(900, 430, theme, "Standing waves and swing curves: the explorer's opening state", ALT, generator=GENERATOR)
    lam, layers, sub = stack()
    # (a) standing wave
    a = Chart(s, 62, 44, 218, 270, (0, D0), (0, 1.75))
    a.frame([0, 50, 100, 150], [0, 0.5, 1.0, 1.5], "depth in the resist (nm)", "|E|² (incident = 1)", "(a) Standing wave")
    zs = [i * D0 / 300 for i in range(301)]
    t2 = abs(2 / (1 + RESIST)) ** 2
    a.curve([(z, t2 * math.exp(-4 * math.pi * RESIST.imag * z / LAM)) for z in zs], "orange", dash="5 4", sw=1.6)
    a.curve([(z, e2_at(lam, layers, sub, z)) for z in zs], "blue")
    s.text(a.x + a.w - 4, a.y + 16, f"minima {SW['period']:.1f} nm apart", size=K.SMALL, anchor="end", color="ink2", halo=True)
    # (b) swing curve
    b = Chart(s, 352, 44, 218, 270, (20, 500), (0, 0.7))
    b.frame([20, 140, 260, 380, 500], [0, 0.2, 0.4, 0.6], "resist thickness d (nm)", "fraction of the incident light",
            "(b) Swing curve")
    ds = [20 + i for i in range(0, 481, 2)]
    b.curve([(d, absorbed(d)) for d in ds], "green", sw=1.6)
    b.curve([(d, refl(d)) for d in ds], "blue")
    s.line(b.px(D0), b.y, b.px(D0), b.y + b.h, "muted", 1.0, dash="3 3")
    s.circle(b.px(D0), b.py(refl()), 4.5, fill="blue", stroke="surface", sw=1.5)
    s.text(b.px(D0) + 8, b.py(refl()) - 8, f"R {100 * refl():.1f} %", size=K.SMALL, anchor="start", color="ink2", halo=True)
    # (c) BARC curve
    c = Chart(s, 642, 44, 218, 270, (0, 200), (0, 0.5))
    c.frame([0, 50, 100, 150, 200], [0, 0.1, 0.2, 0.3, 0.4, 0.5], "BARC thickness (nm)", "reflectance into the resist",
            "(c) Adding a BARC")
    bs = [i * 0.5 for i in range(401)]
    c.curve([(x, bottom_r(x)) for x in bs], "violet")
    for x, y in (MINS[0], DEEPEST):
        s.circle(c.px(x), c.py(y), 4.5, fill="violet", stroke="surface", sw=1.5)
    s.text(c.px(MINS[0][0]) - 9, c.py(MINS[0][1]) + 5, f"{MINS[0][0]:.1f} nm", size=K.SMALL, anchor="end", color="ink2", halo=True)
    s.text(c.px(DEEPEST[0]) + 6, c.py(DEEPEST[1]) - 12, f"{DEEPEST[0]:.1f} nm", size=K.SMALL, anchor="start", color="ink2", halo=True)
    s.swatch_legend(62, 384, [("blue", "|E|² / reflectance", "line"), ("orange", "no reflection from below", "dash"),
                              ("green", "absorbed in the resist", "line"), ("violet", "into the resist, BARC below", "line")],
                    size=K.SMALL, gap=18)
    s.text(62, 414, "Normal incidence, air above; constants from the engine's materials database at 157.63 nm; a teaching toy.",
           size=K.SMALL, anchor="start", color="muted")
    return s.render()


def generate():
    errs = check()
    if errs:
        raise AssertionError("thinfilm pins: " + "; ".join(errs))
    return K.write_pair("playground-thinfilm", draw, OUT)


registry.register(registry.AssetSpec(
    name="playground-thinfilm", kind="schematic", group="playground", subdir="playground", fmt="svg",
    alt=ALT, caption=CAPTION, pages=("playground/thin-film.md",), generator=generate, platform_independent=True,
), module="make_thinfilm_figure.py")


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    errs = check()
    for e in errs:
        print("error:", e)
    print(f"thinfilm pins: {len(errs)} error(s)")
    if "--check" in argv or errs:
        return 1 if errs else 0
    for p in generate():
        print(f"wrote {registry.rel_to_repo(p)} ({p.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
