#!/usr/bin/env python3
"""Explorers · the stochastic-failures explorer's static fallback figure (``playground-stochastics``).

One scripted SVG pair (svgkit, standard library only → platform independent) standing in for
``docs/javascripts/explore/stochastics.js`` where JavaScript does not run (github.com, print, no-JS);
the page hides it when the widget mounts. Nothing here is the engine; the caption ends in the
no-badge trailer.

The physics is written again from the equations, not ported from the JS, and by a different
algorithm: the JS evaluates the regularized upper incomplete gamma Q(a, μ) with a series or a
continued fraction; here Q(f + n, μ) = Q(f, μ) + Σ_{j<n} μ^(f+j) e^(−μ) / Γ(f + j + 1) is summed
term by term in log space (``math.lgamma``), with the remainder Q(f, μ), 0 < f ≤ 1, by quadrature.
``check()`` asserts the numbers the JS tests pin (50-digit ``decimal`` sums, the stochastic-frontier
page's values, the explorer's opening state), and recomputes a few of the exact sums with
``decimal`` itself.

* left: log₁₀ of the failure probability against dose for 14, 20 and 28 nm contacts at 13.5 nm
  (f_abs 0.16, margin 0.2), the normal approximation dashed, the 10⁻¹² target;
* right: the dose that reaches the target against contact diameter (the contour of the explorer's
  map), for the organic (0.16) and tin-like (0.41) absorbed fractions: it rises as 1/d².

    python docs/figures/playground/make_stochastics_figure.py           # check the pins, write the pair
    python docs/figures/playground/make_stochastics_figure.py --check   # pins only; writes nothing
"""

from __future__ import annotations

import math
import sys
from decimal import Decimal, getcontext
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]

import explorer_panel as P  # noqa: E402
import registry  # noqa: E402
import svgkit as K  # noqa: E402

OUT = registry.IMAGES / "playground"
GENERATOR = "docs/figures/playground/make_stochastics_figure.py"
TRAILER = "<em>Closed-form toy, same formulas as the explorer; not the engine.</em>"

# ---------------------------------------------------------------------------
# Physics, from the equations
# ---------------------------------------------------------------------------

PLANCK_C_EV_NM = 1239.84193      # h·c (CODATA), eV·nm
JOULE_PER_EV = 1.602176634e-19   # exact (SI 2019)


def absorbed_photons(wavelength_nm: float, dose_mj_cm2: float, area_nm2: float, f_abs: float) -> float:
    """Mean absorbed photons: dose [J/nm²] / photon energy [J] × area × absorbed fraction (1 mJ/cm² = 1e-17 J/nm²)."""
    photon_j = PLANCK_C_EV_NM / wavelength_nm * JOULE_PER_EV
    return dose_mj_cm2 * 1e-17 / photon_j * area_nm2 * f_abs


def contact_area(diameter_nm: float) -> float:
    return math.pi * diameter_nm ** 2 / 4


def _q_fraction(f: float, mu: float, steps: int = 4000) -> float:
    """Q(f, μ) for 0 < f ≤ 1 by Simpson quadrature of e^(−μ)/Γ(f) ∫₀^∞ (μ + u)^(f−1) e^(−u) du (u ≤ 60)."""
    if f == 1.0:
        return math.exp(-mu)
    h = 60.0 / steps
    s = 0.0
    for i in range(steps + 1):
        u = i * h
        w = 1 if i in (0, steps) else (4 if i % 2 else 2)
        s += w * (mu + u) ** (f - 1) * math.exp(-u)
    return math.exp(-mu - math.lgamma(f)) * s * h / 3


def log10_q(a: float, mu: float) -> float:
    """log₁₀ Q(a, μ) for a ≥ 1 and a − 1 < μ: the top terms of the recurrence, summed downwards until negligible."""
    n = math.ceil(a) - 1          # a = f + n with 0 < f ≤ 1
    f = a - n
    logs = []
    for j in range(n - 1, -1, -1):
        t = (f + j) * math.log(mu) - mu - math.lgamma(f + j + 1)
        logs.append(t)
        if t < logs[0] - 60:      # terms fall geometrically (ratio (f + j)/μ < 1): the rest is < e^−55 relative
            break
    else:
        rest = _q_fraction(f, mu)
        if rest > 0:
            logs.append(math.log(rest))
    if not logs:
        return math.log10(_q_fraction(f, mu))
    top = max(logs)
    return (top + math.log(sum(math.exp(t - top) for t in logs))) / math.log(10)


def log10_fail(mean: float, margin: float) -> float:
    """The toy's failure probability: Q((1 − m)·N̄ + 1, N̄), the exact P(N ≤ (1 − m)N̄) at whole thresholds."""
    return min(0.0, log10_q((1 - margin) * mean + 1, mean))


def _log10_normal_asymptotic(z: float) -> float:
    series = 1 - 1 / z ** 2 + 3 / z ** 4 - 15 / z ** 6 + 105 / z ** 8 - 945 / z ** 10
    return (-z * z / 2 - 0.5 * math.log(2 * math.pi) - math.log(z) + math.log(series)) / math.log(10)


def log10_normal(z: float) -> float:
    """log₁₀ Φ(−z): math.erfc while it is representable, then the asymptotic Mills series."""
    if z < 30:
        return math.log10(0.5 * math.erfc(z / math.sqrt(2)))
    return _log10_normal_asymptotic(z)


def mean_for_target(margin: float, log10_target: float) -> float:
    lo, hi = 1.0, 1e7
    for _ in range(100):
        mid = math.sqrt(lo * hi)
        if log10_fail(mid, margin) > log10_target:
            lo = mid
        else:
            hi = mid
    return math.sqrt(lo * hi)


def exact_decimal(k: int, mu: int) -> Decimal:
    """P(N ≤ k | μ) by exact summation at 50 digits (a third, slow, method)."""
    getcontext().prec = 50
    m = Decimal(mu)
    term = total = Decimal(1)
    for j in range(1, k + 1):
        term = term * m / j
        total += term
    return total * (-m).exp()


#: The explorer's opening state (stochastics.js defaults).
OPEN = dict(wavelength=13.5, dose=30.0, diameter=20.0, f_abs=0.16, margin=0.2, target=-12.0)
TIN_F_ABS = 0.41


def opening() -> dict:
    o = OPEN
    mean = absorbed_photons(o["wavelength"], o["dose"], contact_area(o["diameter"]), o["f_abs"])
    need = mean_for_target(o["margin"], o["target"])
    return {"mean": mean, "log10": log10_fail(mean, o["margin"]), "normal": log10_normal(o["margin"] * math.sqrt(mean)),
            "need": need, "dose_for_target": o["dose"] * need / mean}


def check() -> list[str]:
    errs: list[str] = []

    def near(name, got, want, tol):
        if not abs(got - want) <= tol:
            errs.append(f"{name}: {got!r} != {want!r} (± {tol})")

    # exact whole-threshold values (log10), from 50-digit sums; the JS tests pin the same numbers. The
    # lgamma-based terms carry an absolute error of about 1e-16 × μ in ln, hence the looser tolerance at large μ.
    for k, mu, want in ((1, 10, -3.3015521338742932), (5, 10, -1.1733683424528462), (25, 50, -4.1450434675051580),
                        (50, 100, -7.6195007291790124), (800, 1000, -10.490812439878566), (500, 1000, -68.080721337784441),
                        (99000, 100000, -3.1111463677327959), (90000, 100000, -226.64727007472481),
                        (990000, 1000000, -23.188575346677487)):
        near(f"P(N ≤ {k} | {mu})", log10_q(k + 1, mu), want, max(1e-11, 1e-15 * mu))
    for k, mu in ((1, 10), (50, 100), (500, 1000)):  # and recompute three of them here
        near(f"decimal P(N ≤ {k} | {mu})", log10_q(k + 1, mu), float(exact_decimal(k, mu).log10()), 1e-11)
    # the stochastic-frontier page: P(X ≤ μ/2) = 2.4e-8, 2.4e-11, 3.7e-15; thresholds 122 and 166 (even μ)
    for mu, want in ((100, "2.4e-08"), (144, "2.4e-11"), (200, "3.7e-15")):
        if f"{10 ** log10_fail(mu, 0.5):.1e}" != want:
            errs.append(f"page value at μ = {mu}: {10 ** log10_fail(mu, 0.5):.2e} != {want}")
    for t, page in ((-9, 122), (-12, 166)):
        n = mean_for_target(0.5, t)
        if not page - 2 < n <= page:
            errs.append(f"N̄ for 1e{t}: {n:.2f} not in ({page - 2}, {page}]")
    # non-whole thresholds: the values stochastics.js computes (14 significant digits), by the other algorithm
    for mu, m, js in ((1024.8206, 0.2, -10.727544524889), (163.97, 0.5, -11.986089165695), (57.3, 0.37, -2.7388103900663),
                      (12.2, 0.8, -3.0528336775214), (3.5, 0.3, -0.37886548478573), (25000, 0.05, -15.095979406658)):
        near(f"smooth tail at N̄ {mu}, m {m}", log10_fail(mu, m), js, 1e-9)
    # normal approximation: the asymptotic series against erfc where both work, and a classic value
    near("Φ(−30) both ways", _log10_normal_asymptotic(30.0), math.log10(0.5 * math.erfc(30 / math.sqrt(2))), 1e-12)
    near("Φ(−1)", 10 ** log10_normal(1.0), 0.15865525393145707, 1e-15)
    # the opening state the page, the caption and the JS tests quote
    o = opening()
    near("opening N̄", o["mean"], 1024.8213518682, 1e-9)
    near("opening log10 P", o["log10"], -10.727551694174, 1e-9)
    near("opening normal", o["normal"], -10.116944061089, 1e-9)
    near("opening N̄ for 1e-12", o["need"], 1158.43414909, 1e-6)
    near("opening dose for 1e-12", o["dose_for_target"], 33.9113001591, 1e-7)
    if f"{10 ** o['log10']:.1e}" != "1.9e-11":
        errs.append("opening P is not 1.9e-11")
    return errs


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------


FLOOR = -30.0
SIZES = ((14.0, 2), (20.0, 1), (28.0, 3))  # diameter (nm), the explorer's series slot
_O = opening()


_SUP = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def sci(l10: float) -> str:
    """'1.9 × 10⁻¹¹' from a log10 value (the explorer's format)."""
    e = math.floor(l10)
    mant = 10 ** (l10 - e)
    if mant >= 9.95:
        mant, e = 1.0, e + 1
    return f"{mant:.1f} × 10{str(e).translate(_SUP)}"


ALT = ("Two charts for round contacts at 13.5 nm. Left: log10 failure probability against dose for 14, 20 and 28 nm, "
       f"near-straight falling lines, the 20 nm one at {sci(_O['log10'])} at 30 mJ/cm². Right: the dose for 10⁻¹² against "
       f"diameter, {_O['dose_for_target']:.1f} mJ/cm² at 20 nm, rising as one over the area.")
CAPTION = ("<strong>The explorer's opening state.</strong> Round contacts at 13.5 nm that absorb 0.16 of the light and fail, by an "
           "assumed rule, with 20 % fewer photons than their mean. Left: the exact Poisson failure probability against dose (dashed: "
           f"normal approximation; dotted: the 10⁻¹² target); at 30 mJ/cm² the 20 nm contact absorbs {_O['mean']:.0f} photons and "
           f"fails with probability {sci(_O['log10'])}. Right: the dose that reaches the target, {_O['dose_for_target']:.1f} mJ/cm² at "
           "20 nm, scales as 1/d². " + TRAILER)


def draw(theme: str) -> str:
    s = K.Svg(K.PLATE_W, 392, theme, "Stochastic failures: the explorer's opening state", ALT, generator=GENERATOR)
    o, c = OPEN, P.SERIES[theme]
    s.heading(0, 1, 384, "Failure probability against dose")
    s.rich(0, 44, "one contact, by diameter; dashed: the normal approximation")
    left = P.Panel(s, 42, 88, 336, 232, (0, 200), (FLOOR, 0))
    left.frame([0, 50, 100, 150, 200], [-30, -24, -18, -12, -6, 0], "dose (mJ/cm²)", "probability, log scale", left=0,
               yfmt=lambda v: f"10^{{{P.num(v)}}}" if v else "1")
    left.href(o["target"], dash="1.5 3.5")
    left.name(200, o["target"], "target 10⁻¹²", dy=-10, anchor="end", color="ink2")
    left.pointer(o["dose"])
    doses = [0.5 * i for i in range(1, 401)]
    for d, slot in SIZES:
        photons = absorbed_photons(o["wavelength"], 1.0, contact_area(d), o["f_abs"])
        pts = [(x, log10_fail(photons * x, o["margin"])) for x in doses]
        left.curve(pts, c[slot], 2.6 if d == o["diameter"] else 1.75)
        if d == o["diameter"]:
            left.curve([(x, log10_normal(o["margin"] * math.sqrt(photons * x))) for x in doses], c[slot], 1.6, dash="6 4")
    left.name(31, -21, "28 nm", dx=-6, anchor="end")
    left.name(67, -21, "20 nm", dx=10)
    left.name(126, -21, "14 nm", dx=10)
    left.dot(o["dose"], _O["log10"], c[1])
    left.name(o["dose"], _O["log10"], f"**{sci(_O['log10'])}** at 30 mJ/cm²", dx=26, dy=-46)
    s.line(left.px(o["dose"]) + 4, left.py(_O["log10"]) - 6, left.px(o["dose"]) + 24, left.py(_O["log10"]) - 38, "muted", 0.9)

    s.heading(416, 1, 384, "Dose for the target")
    s.rich(416, 44, "mJ/cm² for 10⁻¹² per contact: it scales as 1/d²")
    right = P.Panel(s, 454, 88, 334, 232, (8, 50), (1, 1000), xlog=True, ylog=True)
    right.frame([8, 10, 14, 20, 28, 40, 50], [1, 10, 100, 1000], "contact diameter (nm)", "mJ/cm², log scale", left=416,
                yfmt=lambda v: f"{v:,g}")
    right.pointer(o["diameter"])
    ds = [8 * (50 / 8) ** (i / 120) for i in range(121)]
    for f_abs, slot, dash in ((o["f_abs"], 1, None), (TIN_F_ABS, 3, "6 4")):
        right.curve([(d, _O["need"] / absorbed_photons(o["wavelength"], 1.0, contact_area(d), f_abs)) for d in ds], c[slot], 2.2, dash=dash)
    right.dot(o["diameter"], _O["dose_for_target"], c[1])
    right.name(o["diameter"], _O["dose_for_target"], f"**{_O['dose_for_target']:.1f}** at 20 nm", dx=9, dy=-9)
    right.name(10.5, _O["dose_for_target"] * (20 / 10.5) ** 2, "f_{abs} 0.16", dx=8, dy=-8)
    right.name(10.5, 14, "f_{abs} 0.41", anchor="middle")
    s.rich(0, 386, "Photon shot noise only; the failure rule (at most 0.8 × the mean count) is an assumption, not resist physics.", color="muted")
    return s.render()


def generate():
    errs = check()
    if errs:
        raise AssertionError("stochastics pins: " + "; ".join(errs))
    return K.write_pair("playground-stochastics", draw, OUT)


registry.register(registry.AssetSpec(
    name="playground-stochastics", kind="schematic", group="playground", subdir="playground", fmt="svg",
    alt=ALT, caption=CAPTION, pages=("playground/stochastic-failures.md",), generator=generate, platform_independent=True,
), module="make_stochastics_figure.py")


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    errs = check()
    for e in errs:
        print("error:", e)
    print(f"stochastics pins: {len(errs)} error(s)")
    if "--check" in argv or errs:
        return 1 if errs else 0
    for p in generate():
        print(f"wrote {registry.rel_to_repo(p)} ({p.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
