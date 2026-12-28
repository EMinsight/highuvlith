#!/usr/bin/env python3
"""The imaging-physics schematics (scripted SVG, svgkit's pupil grammar).

Standard library only (svgkit), so every file here is *platform independent* and the
nightly can regenerate and diff it byte for byte. Written to ``docs/assets/images/diagrams/``:

* ``pupil-orders-anim`` — a two-layer CSS animation: the orders of a 1:1 grating enter
  and leave the pupil as the pitch shrinks (k₁ 1.0 → 0.28 under a conventional σ 0.7 fill,
  then an x-dipole at σ_c = 1/(4k₁) from k₁ 0.5 down to the 0.25 two-beam limit), with the
  1-D aerial cut and the image contrast of the closed-form partially coherent toy beneath.
  The toy is the same Abbe sum ``docs/javascripts/huv-physics.js`` uses
  (c₀ = 1 − w/p, c_m = −sin(πmw/p)/(πm), source points on a midpoint rule) and is asserted
  against the values its tests pin (:func:`check_toy`). The designed still
  (``pupil-orders-still``) shows three pupils side by side: σ 0.7 at k₁ 0.40 · the dipole
  at k₁ 0.30 · the 0.25 limit — and is also registered on its own for the pages that show
  the still (``masks.md``, the playground fallback).
* ``optics-pupil-cone`` — the last lens element, the image-side ray cone in air
  (NA 0.93 = sin 68.4°) and in water (NA 1.35 = 1.437·sin 70°) at their true angles, the pupil
  coordinate ρ = n sin θ / NA as a scale over the lens and the exact defocus phase Φ_z(ρ) as a chart.
* ``vector-two-beam`` — two plane waves at ±θ with their field vectors: TE fields stay parallel
  (full fringe), TM fields overlap as cos 2θ (zero at 45°, NA = 1/√2 in air, reversed beyond);
  refracted into n = 1.7 the angle shrinks and TM recovers.

    python docs/figures/diagrams/make_physics_schematics.py            # write every pair
    python docs/figures/diagrams/make_physics_schematics.py pupil      # names containing "pupil"
    python docs/figures/diagrams/make_physics_schematics.py --check    # the toy against the JS pins, sizes
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import registry  # noqa: E402
import svgkit as K  # noqa: E402

OUT = registry.IMAGES / "diagrams"
GENERATOR = "docs/figures/diagrams/make_physics_schematics.py"

# ---------------------------------------------------------------------------
# The closed-form partially coherent toy (the same model as huv-physics.js aerialModel)
# ---------------------------------------------------------------------------


def mask_coefficient(m: int, w_over_p: float = 0.5) -> float:
    """Fourier coefficient c_m of a bright-field grating: opaque lines of width w on pitch p."""
    if m == 0:
        return 1.0 - w_over_p
    return -math.sin(math.pi * m * w_over_p) / (math.pi * m)


def source_points(sigma_in: float, sigma_out: float, count: int = 41) -> list[float]:
    """1-D source: ``count`` midpoint-rule points over σ_in ≤ |s| ≤ σ_out (two poles when σ_in > 0)."""
    lo = max(0.0, min(sigma_in, sigma_out))
    hi = max(0.0, sigma_out)
    if hi == 0:
        return [0.0]
    segments = [(-hi, hi)] if lo == 0 else [(-hi, -lo), (lo, hi)]
    per = max(1, round(count / len(segments)))
    pts: list[float] = []
    for a, b in segments:
        width = b - a
        if width == 0:
            pts.append(a)
            continue
        for j in range(per):
            pts.append(a + (j + 0.5) * width / per)
    return pts


class Toy:
    """1-D aerial image of a line/space grating by Abbe's method, in pupil units.

    ``k1`` = (p/2)·NA/λ, so order m sits at u_m = m/(2k₁) (units of NA/λ) and passes for
    source point s when |u_m + s| ≤ 1. Scalar, thin mask, in focus; clear field = 1.
    """

    def __init__(self, k1: float, *, sigma_in: float = 0.0, sigma_out: float = 0.0, count: int = 41,
                 w_over_p: float = 0.5):
        self.k1 = k1
        self.spacing = 1.0 / (2.0 * k1)
        self.sources = source_points(sigma_in, sigma_out, count)
        smax = max(abs(sigma_in), abs(sigma_out))
        mmax = int((1.0 + smax) / self.spacing) + 1
        self.fields: list[list[tuple[int, float]]] = []
        for s in self.sources:
            orders = []
            for m in range(-mmax, mmax + 1):
                if abs(m * self.spacing + s) > 1.0 + 1e-12:
                    continue
                orders.append((m, mask_coefficient(m, w_over_p)))
            self.fields.append(orders)

    def at(self, x_over_p: float) -> float:
        total = 0.0
        for orders in self.fields:
            re = im = 0.0
            for m, c in orders:
                ph = 2.0 * math.pi * m * x_over_p
                re += c * math.cos(ph)
                im += c * math.sin(ph)
            total += re * re + im * im
        return total / len(self.fields)

    def contrast(self, samples: int = 401) -> float:
        vals = [self.at(-0.5 + i / (samples - 1)) for i in range(samples)]
        hi, lo = max(vals), min(vals)
        return (hi - lo) / (hi + lo) if hi + lo > 0 else 0.0

    def passes_first_order(self) -> bool:
        return any(m != 0 for orders in self.fields for m, _c in orders)


def check_toy() -> list[str]:
    """The toy against the values ``docs/javascripts/tests/physics.test.mjs`` pins (three k₁ points)."""
    errors: list[str] = []

    def close(actual, expected, rel, label):
        if abs(actual - expected) > rel * max(1.0, abs(expected)):
            errors.append(f"toy: {label}: expected {expected}, got {actual}")

    # (1) coherent three-beam image, λ 193 nm, NA 0.93, pitch 300 nm, cd 150 nm → k₁ = 0.7228
    t = Toy(150.0 * 0.93 / 193.0)
    close(t.at(0.0), 0.018664962201769754, 1e-12, "coherent at(0)")
    close(t.at(37.5 / 300), 0.0024842092061225034, 1e-9, "coherent at(37.5)")
    close(t.at(75 / 300), 0.25, 1e-12, "coherent at(75)")
    close(t.at(150 / 300), 1.2919045069369328, 1e-12, "coherent at(150)")
    # (2) below λ/((1+σ)NA): pitch 100 nm, σ 0.7 → k₁ = 0.241, no first order, flat at c₀² = 0.25
    t = Toy(50.0 * 0.93 / 193.0, sigma_out=0.7)
    if t.passes_first_order():
        errors.append("toy: a first order passes below λ/((1+σ)NA)")
    close(t.contrast(), 0.0, 1e-12, "sub-cutoff contrast")
    close(max(t.at(x / 100) for x in range(0, 100, 5)), 0.25, 1e-12, "sub-cutoff Imax")
    # (3) the cutoffs of pupil-orders-anim: conventional σ 0.7 stops at k₁ = 1/(2(1+σ)); the matched dipole at 0.25
    kc = 1.0 / (2.0 * 1.7)
    if not Toy(kc + 0.004, sigma_out=0.7).contrast() > 0.02:
        errors.append("toy: σ 0.7 has no contrast just above its cutoff")
    close(Toy(kc - 0.002, sigma_out=0.7).contrast(), 0.0, 1e-12, "σ 0.7 contrast below the cutoff")
    for k1 in (0.5, 0.3, 0.251):
        sc = 1.0 / (4.0 * k1)
        if not Toy(k1, sigma_in=sc, sigma_out=sc).contrast() > 0.85:
            errors.append(f"toy: the matched dipole has no two-beam contrast at k₁ {k1}")
    sc = 1.0 / (4.0 * 0.249)
    close(Toy(0.249, sigma_in=sc, sigma_out=sc).contrast(), 0.0, 1e-12, "dipole contrast past the 0.25 limit")
    return errors


# ---------------------------------------------------------------------------
# pupil-orders-anim: the timeline
# ---------------------------------------------------------------------------

W, H2 = K.PLATE_W, 414
PCX, PCY, PR = 172, 222, 88  # the animated pupil: centre and radius (1 pupil unit = PR units)
SIGMA = 0.7
INV_LO, INV_HI = 1.0, 4.2  # the k₁ ruler is linear in 1/k₁ (the order spacing), 1.0 → 0.238
RX, RX0, RX1 = 400, 430, W  # right column: its left edge, and the plots' frame
CUT_Y0, CUT_Y1 = 44, 150  # the 1-D cut
CH_Y0, CH_Y1 = 238, 340  # the contrast chart
CH_TOP = 1.15
T_A = 5.0  # phase A ends (k₁ 1.0 → 0.28)
T_LIMIT = 8.5  # the dipole reaches the 0.25 limit
T_PAST = 9.0  # a hair past it (k₁ 0.24)
T_BACK = 9.5  # back on the limit; hold until T_END
T_END = 12.0
INV_A_END = 1.0 / 0.28
SIGC_PAST = 1.04


def scene(t: float) -> dict:
    """The toy's parameters at time ``t`` of the 12-s timeline (``T_A`` itself is the first instant of phase B)."""
    if t < T_A:
        inv = INV_LO + (INV_A_END - INV_LO) * t / T_A
        return dict(phase="A", inv=inv, k1=1.0 / inv, sigma_in=0.0, sigma_out=SIGMA, count=201)
    if t <= T_LIMIT:
        sc = 0.5 + 0.5 * (t - T_A) / (T_LIMIT - T_A)
    elif t <= T_PAST:
        sc = 1.0 + (SIGC_PAST - 1.0) * (t - T_LIMIT) / (T_PAST - T_LIMIT)
    elif t <= T_BACK:
        sc = SIGC_PAST - (SIGC_PAST - 1.0) * (t - T_PAST) / (T_BACK - T_PAST)
    else:
        sc = 1.0
    return dict(phase="B", inv=4.0 * sc, k1=1.0 / (4.0 * sc), sigma_in=sc, sigma_out=sc, count=2)


def toy_at(t: float) -> Toy:
    sc = scene(t)
    return Toy(sc["k1"], sigma_in=sc["sigma_in"], sigma_out=sc["sigma_out"], count=sc["count"])


def ruler_x(inv: float) -> float:
    return RX0 + (inv - INV_LO) / (INV_HI - INV_LO) * (RX1 - RX0)


def chart_y(c: float) -> float:
    return CH_Y1 - c / CH_TOP * (CH_Y1 - CH_Y0)


def cut_points(toy: Toy, x0: float, x1: float, y_base: float, height: float, n: int = 33,
               imax: float = 1.3) -> list[tuple[float, float]]:
    """One period of the cut (x/p from −1 to 0, drawn from x0 to x1), to a tenth of a unit; a ``<use>`` repeats it."""
    pts = []
    for i in range(n):
        xp = -1.0 + i / (n - 1)
        pts.append((round(x0 + (xp + 1) * (x1 - x0), 1), round(y_base - min(toy.at(xp), imax) / imax * height, 1)))
    return pts


def cut_element(s: K.Svg, uid: str, pts: list[tuple[float, float]], half: float) -> None:
    """The one-period polyline plus its shifted copy (two periods for the price of one)."""
    s.add(f'<polyline id="{uid}" points="{" ".join(f"{K.fmt(x)},{K.fmt(y)}" for x, y in pts)}" fill="none" '
          f'stroke="{s.c("ink")}" stroke-width="2" stroke-linejoin="round"/>')
    s.add(f'<use href="#{uid}" x="{K.fmt(half)}"/>')


def mask_lines(s: K.Svg, x0: float, x1: float, y: float) -> None:
    """The opaque lines of the 1:1 mask under a two-period cut."""
    per = (x1 - x0) / 2
    for k in (0, 1, 2):
        a, b = max(x0, x0 + (k - 0.25) * per), min(x1, x0 + (k + 0.25) * per)
        s.rect(a, y, b - a, 5, "absorber", stroke="none")


def snapshot_times(step: float = 0.05, tol: float = 0.02, max_gap: float = 1.5) -> list[float]:
    """Times whose cut differs from the previous kept one by about a stroke width (so a cross-fade never looks double);
    before a jump (an order lost at the limit) the last cut is kept too, so it stands until the jump."""
    kept = [0.0]
    last = before = [toy_at(0.0).at(-1 + 2 * i / 32) for i in range(33)]
    t = step
    while t <= T_BACK + 1e-9:
        cur = [toy_at(t).at(-1 + 2 * i / 32) for i in range(33)]
        if max(abs(a - b) for a, b in zip(cur, before)) > 0.1 and round(t - step, 2) > kept[-1]:
            kept.append(round(t - step, 2))
        if max(abs(a - b) for a, b in zip(cur, last)) > tol or t - kept[-1] >= max_gap - 1e-9:
            kept.append(round(t, 2))
            last = cur
        before = cur
        t = round(t + step, 6)
    if kept[-1] < T_BACK:
        kept.append(T_BACK)
    return kept


def _order(s: K.Svg, cls: str, m: int, u0: float, color: str, *, dot: float = 4.5) -> None:
    """One moving order at ``u0`` pupil units (local origin = the pupil centre): stem (scaled) + dot (translated)."""
    with s.group(cls + "g"):
        s.add(f'<line x1="0" y1="0" x2="{math.copysign(PR, m):g}" y2="0" stroke="{color}" stroke-width="1.2" '
              f'stroke-linecap="round" opacity="0.5" class="{cls}s"/>')
        with s.group(cls + "d", transform=f"translate({K.fmt(u0 * PR)} 0)"):
            s.circle(0, 0, dot, fill=color, stroke="surface", sw=1.2, cls=cls + "f")
            s.circle(0, 0, dot, fill="surface", stroke=s.t["pupil"]["outside"], sw=1.4, cls=cls + "h")
            # set outwards by a hair: at the end of its run the dot rests just past the dashed circle
            s.text(math.copysign(6, m), -dot - 5, f"{'+' if m > 0 else '−'}{abs(m)}", size=K.NOTE, color="ink2")


def _pole(s: K.Svg, sign: int, *, live: bool = False) -> None:
    """A dipole pole with the order that lands on it (local origin = the pole); its labels sit on the inner side,
    clear of the pupil rim. ``live`` adds the hollow state for the instant past the limit."""
    pf = s.t["pupil"]
    s.circle(0, 0, 0.1 * PR, fill=pf["fill"], stroke=s.t["pupil_stroke"]["fill"], sw=1.0)
    s.circle(0, 0, 4.5, fill=pf["order0"] if sign < 0 else pf["order1"], stroke="surface", sw=1.2, cls="b1f" if live and sign > 0 else None)
    if live and sign > 0:
        s.circle(0, 0, 4.5, fill="surface", stroke=pf["outside"], sw=1.4, cls="b1h")
    x, anchor = -sign * 15, "start" if sign < 0 else "end"
    s.text(x, -8, "0" if sign < 0 else "+1", size=K.NOTE, anchor=anchor, color="ink2")
    s.rich(x, 19, "−σ_c" if sign < 0 else "+σ_c", anchor=anchor)


def _still_panel(s: K.Svg, x: float, k1: float, sc: float | None, title: str, note: str) -> None:
    """One of the three resting pupils (``sc`` None: the conventional fill) with its image."""
    w, r = 250, 68
    cx, cy = x + w / 2, 180
    s.heading(x, 1, w, title)
    s.rich(x, 44, note)
    if sc is None:
        s.circle(cx, cy, (1 + SIGMA) * r, stroke=s.t["pupil"]["support"], sw=1.2, dash="5 4")
        s.rich(cx, cy + 1.42 * r + 4, "(1+σ)·NA/λ", anchor="middle")
        K.pupil(s, cx, cy, r, sigma=SIGMA)
        u = 1 / (2 * k1)
        K.orders(s, cx, cy, r, [(0, 0.0, 0.0), (1, u, 0.0), (-1, -u, 0.0)], support=1 + SIGMA, dot=4.5)
        toy = Toy(k1, sigma_out=SIGMA)
    else:
        K.pupil(s, cx, cy, r, fill=None)
        s.line(cx - sc * r, cy, cx + sc * r, cy, K.order_color(s, 1), 1.2, opacity=0.5)
        for sign in (-1, 1):
            with s.group(transform=f"translate({K.fmt(cx + sign * sc * r)} {cy})"):
                _pole(s, sign)
        if sc >= 1.0:
            s.dim_h(cx - r, cx + r, cy + r + 20, "λ/p = 2·NA, so p = λ/(2·NA)", size=K.NOTE, above=False, clear=5)
        toy = Toy(k1, sigma_in=sc, sigma_out=sc, count=2)
    s.text(cx, cy - r + 15, "NA/λ", size=K.NOTE, color="muted")
    yb, hh = 372, 56
    s.line(x, yb, x + w, yb, "axis", 1.0)
    cut_element(s, f"qs{x:g}", cut_points(toy, x, x + w / 2, yb, hh), w / 2)
    mask_lines(s, x, x + w, yb + 4)
    s.rich(x, yb + 29, "image, two periods")
    s.text(x + w, yb + 29, f"contrast {toy.contrast():.2f}", size=K.NOTE, anchor="end", weight=600)


def draw_pupil_orders(theme: str) -> str:
    s = K.Svg(W, H2, theme, "Where the k₁ limits come from", PUPIL_ALT, generator=GENERATOR, pad=2)
    anim = K.Anim(s, loops=3)
    pf = s.t["pupil"]
    c0, c1, c3 = pf["order0"], pf["order1"], pf["order2"]
    times = snapshot_times()
    grid = [round(0.5 * i, 2) for i in range(int(T_A / 0.5))]
    conv_curve = [(inv, Toy(1.0 / inv, sigma_out=SIGMA, count=201).contrast()) for inv in [INV_LO + (INV_A_END - INV_LO) * i / 72 for i in range(73)]]
    dip_c = Toy(0.3, sigma_in=1 / 1.2, sigma_out=1 / 1.2, count=2).contrast()

    # ======================= the animated layer ==========================================
    with anim.layer("anim"):
        # -- the pupil scene (left) --
        s.heading(0, 1, 345, "Orders in the pupil")
        with s.group("phA"):
            s.rich(0, 44, "conventional source, σ = 0.7 (shaded)")
            s.circle(PCX, PCY, (1 + SIGMA) * PR, stroke=pf["support"], sw=1.2, dash="5 4")
            s.rich(PCX, PCY + 1.4 * PR + 4, "(1+σ)·NA/λ", anchor="middle")
        with s.group("phB"):
            s.rich(0, 44, "x-dipole, poles at σ_c = 1/(4k₁)")
        K.pupil(s, PCX, PCY, PR, fill=None)
        with s.group("phA", transform=f"translate({PCX} {PCY})"):
            s.circle(0, 0, SIGMA * PR, fill=pf["fill"], stroke=s.t["pupil_stroke"]["fill"], sw=1.0)
            s.circle(0, 0, 4.5, fill=c0, stroke="surface", sw=1.2)
            s.text(0, -9.5, "0", size=K.NOTE, color="ink2")
            for cls, m, col in (("p1", 1, c1), ("m1", -1, c1), ("p3", 3, c3), ("m3", -3, c3)):
                _order(s, cls, m, 0.5 * m, col, dot=4.5 if abs(m) == 1 else 3.8)
        with s.group("phB", transform=f"translate({PCX} {PCY})"):
            s.add(f'<line x1="{-PR}" y1="0" x2="{PR}" y2="0" stroke="{c1}" stroke-width="1.2" stroke-linecap="round" '
                  f'opacity="0.5" class="bstem"/>')
            for sign, cls in ((-1, "bl"), (1, "br")):
                with s.group(cls, transform=f"translate({K.fmt(sign * 0.5 * PR)} 0)"):
                    _pole(s, sign, live=True)
        s.text(PCX, PCY - PR + 15, "NA/λ", size=K.NOTE, color="muted")
        with s.group("phA"):
            s.para(0, 394, "Orders sit at m/(2k₁); hollow ones are past the dashed circle and add nothing.", 352, lead=17)
        with s.group("phB"):
            s.para(0, 394, "Each pole sends its 0 order and one first order to mirror positions: two beams.", 352, lead=17)
        # -- the cut --
        s.heading(RX, 1, W - RX, "Aerial image, two periods")
        s.rich(W, 25, "1 = clear field", anchor="end", color="muted")
        y1 = CUT_Y1 - (CUT_Y1 - CUT_Y0) / 1.3
        s.line(RX0, y1, RX1, y1, "grid", 1.0)
        s.line(RX0, CUT_Y1, RX1, CUT_Y1, "axis", 1.0)
        for v, y in (("1", y1), ("0", CUT_Y1)):
            s.text(RX0 - 9, y + 4.5, v, size=K.NOTE, anchor="end", color="muted")
        mask_lines(s, RX0, RX1, CUT_Y1 + 4)
        s.rich(RX0, CUT_Y1 + 26, "mask lines, p/2 wide")
        s.rich(RX1, CUT_Y1 + 26, "x from −p to +p", anchor="end")
        half = (RX1 - RX0) / 2
        for i, t in enumerate(times):
            with s.group(f"c{i}", opacity=1.0 if i == 0 else 0.0):
                cut_element(s, f"q{i}", cut_points(toy_at(t), RX0, RX0 + half, CUT_Y1, CUT_Y1 - CUT_Y0), half)
        # -- the contrast chart --
        s.heading(RX, 200, W - RX, "Image contrast as the pitch shrinks")
        s.line(RX0, chart_y(0.5), RX1, chart_y(0.5), "grid", 1.0)
        s.line(RX0, CH_Y1, RX1, CH_Y1, "axis", 1.0)
        for c in (0, 0.5, 1):
            s.text(RX0 - 9, chart_y(c) + 4.5, f"{c:g}", size=K.NOTE, anchor="end", color="muted")
        cutoffs = {2.0: "coherent", 2 * (1 + SIGMA): "σ 0.7", 4.0: "two beams"}
        for inv, label in ((1.0, "1"), (1 / 0.7, "0.7"), (2.0, "0.5"), (2.5, "0.4"), (2 * (1 + SIGMA), "0.29"), (4.0, "0.25")):
            x = ruler_x(inv)
            s.line(x, CH_Y1, x, CH_Y1 + 5, "ink2" if inv in cutoffs else "axis", 1.0)
            s.text(x, CH_Y1 + 19, label, size=K.NOTE, color="ink" if inv in cutoffs else "muted")
        s.rich(RX, CH_Y1 + 37, "cutoffs", color="muted")
        for inv, label in cutoffs.items():
            last = inv == 4.0
            s.rich(W if last else ruler_x(inv), CH_Y1 + 37, label, anchor="end" if last else "middle", color="ink")
        s.rich(W, CH_Y1 + 62, "k₁ = (p/2)·NA/λ, on an axis linear in λ/p", anchor="end")
        s.polyline([(ruler_x(inv), chart_y(c)) for inv, c in conv_curve] + [(ruler_x(4.2), CH_Y1)], "muted", 2.0)
        s.polyline([(ruler_x(2.0), chart_y(dip_c)), (ruler_x(4.0), chart_y(dip_c)), (ruler_x(4.0), CH_Y1)], "ink", 2.0)
        s.rich(RX0 + 8, chart_y(0.62), "conventional, σ 0.7")
        s.rich(ruler_x(4.0) - 4, chart_y(dip_c) - 8, "dipole matched to the pitch", anchor="end", color="ink")
        with s.group("cur"):
            s.rect(RX0 - 1.5, CH_Y1 - 5, 3, 10, fill="accent", stroke="none", rx=1.5)
        with s.group("dot", transform=f"translate({RX0} {K.fmt(chart_y(conv_curve[0][1]))})"):
            s.circle(0, 0, 5.5, fill="accent", stroke="surface", sw=1.5)

    # ======================= the still layer =============================================
    with anim.layer("still"):
        _still_panel(s, 0, 0.40, None, "Conventional, k₁ = 0.40", "±1 inside the dashed support: it images")
        _still_panel(s, 275, 0.30, 1 / 1.2, "Dipole, k₁ = 0.30", "0 and +1 land symmetrically")
        _still_panel(s, 550, 0.25, 1.0, "The limit, k₁ = 0.25", "pole and order on opposite rims")

    # ======================= keyframes ===================================================
    T = T_END
    anim.keyframes("phA", T).at(0, "opacity:1").at(T_A - 0.02, "opacity:1").at(T_A, "opacity:0").at(T, "opacity:0")
    anim.animate(".phA", "phA", T)
    anim.keyframes("phB", T).at(0, "opacity:0").at(T_A - 0.02, "opacity:0").at(T_A, "opacity:1").at(T, "opacity:1")
    anim.animate(".phB", "phB", T)
    # phase A: the ±1 and ±3 orders move linearly in λ/p (stem = scaleX, dot = translateX)
    u_end = INV_A_END / 2

    def t_at(u: float) -> float:
        """When an order of index 1 reaches ``u`` pupil units."""
        return T_A * (u - 0.5) / (u_end - 0.5)

    for cls, m in (("p1", 1), ("m1", -1), ("p3", 3), ("m3", -3)):
        a, b = abs(m) * 0.5, abs(m) * u_end
        sgn = 1 if m > 0 else -1
        anim.keyframes(cls + "s", T).at(0, f"transform:scaleX({K.fmt(a)})").at(T_A, f"transform:scaleX({K.fmt(b)})").at(T, f"transform:scaleX({K.fmt(b)})")
        anim.animate(f".{cls}s", cls + "s", T)
        anim.keyframes(cls + "d", T).at(0, f"transform:translateX({K.fmt(sgn * a * PR)}px)").at(T_A, f"transform:translateX({K.fmt(sgn * b * PR)}px)").at(T, f"transform:translateX({K.fmt(sgn * b * PR)}px)")
        anim.animate(f".{cls}d", cls + "d", T)
        # hollow once outside the support circle (contribution gone)
        t_out = t_at((1 + SIGMA) / abs(m))
        anim.keyframes(cls + "h", T).at(0, "opacity:0").at(t_out - 0.02, "opacity:0").at(t_out, "opacity:1").at(T, "opacity:1")
        anim.animate(f".{cls}h", cls + "h", T)
    # the third orders fade before they reach the panel's edge
    anim.keyframes("off", T).at(0, "opacity:1").at(t_at(1.74 / 3), "opacity:1").at(t_at(1.92 / 3), "opacity:0").at(T, "opacity:0")
    anim.animate(".p3g,.m3g", "off", T)

    # phase B: the poles move apart (σ_c 0.5 → 1.0 → 1.04 → 1.0); the +1 order goes hollow past the rim
    def sc_at(t: float) -> float:
        return scene(t)["sigma_out"]

    for cls, sgn in (("bl", -1), ("br", 1)):
        kfb = anim.keyframes(cls, T)
        for t in (0.0, T_A, T_LIMIT, T_PAST, T_BACK, T):
            kfb.at(t, f"transform:translateX({K.fmt(sgn * sc_at(max(t, T_A)) * PR)}px)")
        anim.animate(f".{cls}", cls, T)
    kfb = anim.keyframes("bstem", T)
    for t in (0.0, T_A, T_LIMIT, T_PAST, T_BACK, T):
        kfb.at(t, f"transform:scaleX({K.fmt(sc_at(max(t, T_A)))})")
    anim.animate(".bstem", "bstem", T)
    anim.keyframes("b1h", T).at(0, "opacity:0").at(T_LIMIT, "opacity:0").at(T_LIMIT + 0.03, "opacity:1").at(T_BACK - 0.03, "opacity:1").at(T_BACK, "opacity:0").at(T, "opacity:0")
    anim.animate(".b1h", "b1h", T)
    # the cut snapshots cross-fade
    for i, t in enumerate(times):
        kfc = anim.keyframes(f"c{i}", T)
        prev = times[i - 1] if i > 0 else None
        nxt = times[i + 1] if i + 1 < len(times) else None
        if prev is None:
            kfc.at(0, "opacity:1")
        else:
            kfc.at(0, "opacity:0").at(prev, "opacity:0").at(t, "opacity:1")
        if nxt is None:
            kfc.at(T, "opacity:1")
        else:
            kfc.at(nxt, "opacity:0").at(T, "opacity:0")
        anim.animate(f".c{i}", f"c{i}", T)
    # the reader's place: a mark on the axis (linear per phase) and a dot on the active curve
    kfx = anim.keyframes("cur", T)
    for t in (0.0, T_A - 0.02, T_A, T_LIMIT, T_PAST, T_BACK, T):
        inv = scene(min(t, T_A - 0.02) if t < T_A else t)["inv"]
        kfx.at(t, f"transform:translateX({K.fmt(ruler_x(inv) - ruler_x(INV_LO))}px)")
    anim.animate(".cur", "cur", T)
    kfd = anim.keyframes("dot", T)
    for t in grid + [T_A - 0.02, T_A, T_LIMIT, T_LIMIT + 0.03, T_PAST, T_BACK - 0.03, T_BACK, T]:
        tt = min(t, T_A - 0.02) if t < T_A else t
        sc = scene(tt)
        c = toy_at(tt).contrast() if sc["phase"] == "A" else (dip_c if sc["sigma_out"] <= 1.0 + 1e-9 else 0.0)
        kfd.at(t, f"transform:translate({K.fmt(round(ruler_x(sc['inv']), 1))}px,{K.fmt(round(chart_y(c), 1))}px)")
    anim.animate(".dot", "dot", T)
    anim.install()
    return s.render()


PUPIL_ALT = ("Animated pupil diagram: the orders of a 1:1 grating slide outward as k1 falls from 1.0 to 0.28 under a "
             "sigma 0.7 fill and the image contrast beneath drops to zero at k1 = 0.29; a matched dipole then keeps "
             "two-beam contrast down to the 0.25 limit, where pole and order sit on opposite rims.")
PUPIL_CAPTION = ("<strong>The k₁ limits are geometry: an image needs two orders through the lens.</strong> An order inside "
                 "the dashed circle still passes for some points of the source, so a fill of radius σ images down to "
                 "k₁ = 1/(2(1+σ)). Image and contrast come from the playground's closed-form 1D toy; the dashed circle is "
                 "the engine's (1+σ)·NA/λ rule. <em>Closed form and geometry; not the engine.</em>")
PUPIL_STILL_ALT = ("Three pupil diagrams: a sigma 0.7 fill at k1 0.40 with the first orders inside the support circle, "
                   "a matched dipole at k1 0.30 with its zeroth and first order placed symmetrically, and the k1 = 0.25 "
                   "limit with pole and order on opposite rims; the toy's image cut and contrast sit under each.")
PUPIL_STILL_CAPTION = ("<strong>A grating prints only while two of its orders pass the lens.</strong> An order inside the "
                       "dashed circle still passes for some points of the source; the dipole's poles sit at "
                       "±σ<sub>c</sub>, matched to the pitch. Below k₁ = 0.25 no dense grating prints in one exposure. The "
                       "curves are the playground toy's closed-form image, drawn over the mask lines. "
                       "<em>Closed form and geometry; not the engine.</em>")


# ---------------------------------------------------------------------------
# optics-pupil-cone
# ---------------------------------------------------------------------------

N_WATER = 1.437
LAMBDA_ARF = 193.0  # the rays' colour


def defocus_phase(rho: float, na: float, n: float) -> float:
    """Φ_z(ρ) in units of 2πz/λ: n · (1 − √(1 − (NA·ρ/n)²)), the engine's rule."""
    return n * (1 - math.sqrt(1 - (na * rho / n) ** 2))


def _cone(s: K.Svg, x0: float, w: float, *, na: float, n: float, medium: str) -> None:
    """The last lens element, its image-side cone at the true angle, the wafer and a defocused plane."""
    ray = s.light(LAMBDA_ARF)
    cx, y_lens, y_focus = x0 + w / 2, 142, 208
    theta = math.asin(na / n)
    half = (y_focus - y_lens) * math.tan(theta)
    # the pupil coordinate: a scale over the lens, projected onto its flat face by the marginal rays
    y_rho = 82
    s.line(cx - half, y_rho, cx + half, y_rho, "ink2", 1.0)
    for rho, label in ((-1.0, "−1"), (-0.5, ""), (0.0, "ρ = 0"), (0.5, ""), (1.0, "1")):
        x = cx + rho * half
        s.line(x, y_rho - 4, x, y_rho + 4, "ink2", 1.0)
        if label:
            s.rich(x, y_rho - 9, label, anchor="middle")
    for sg in (-1, 1):
        s.line(cx + sg * half, y_rho + 7, cx + sg * half, y_lens - 3, "muted", 1.0, dash="2 4")
    if n > 1:
        s.rect(x0, y_lens, w, y_focus - y_lens, "water", stroke="none")
    lw = w / 2 - 4
    s.path(f"M{K.fmt(cx - lw)},{y_lens} A{K.fmt(lw)},42 0 0,1 {K.fmt(cx + lw)},{y_lens} z", "glass", sw=1.2)
    s.rich(cx, y_lens - 14, "last lens element", anchor="middle")
    s.polyline([(cx - half, y_lens), (cx, y_focus), (cx + half, y_lens)], "none", 0, fill=ray, close=True, opacity=0.12)
    for rho in (-1.0, -0.6, -0.3, 0.3, 0.6, 1.0):
        s.line(cx + rho * half, y_lens, cx, y_focus, ray, 2.0 if abs(rho) == 1 else 1.0, opacity=None if abs(rho) == 1 else 0.6)
    s.line(cx, y_lens, cx, y_focus, "ink2", 1.0, dash="3 3")
    s.arc(cx, y_focus, 32, 90, 90 - math.degrees(theta), "ink", 1.2)
    s.text(cx + 78, y_focus - 10, f"θ = {math.degrees(theta):.1f}°", size=K.NOTE, anchor="start", weight=600)
    s.line(cx + 36, y_focus - 10, cx + 73, y_focus - 13, "muted", 0.9)
    s.rich(x0 + 8, y_focus - 10, medium)
    s.rect(x0, y_focus, w, 8, "substrate", sw=1.0)
    s.rich(x0 + 8, y_focus + 24, "wafer at best focus")
    yz = y_focus + 44
    s.line(x0, yz, x0 + w, yz, "ink2", 1.1, dash="5 4")
    s.rich(x0 + 8, yz + 17, "defocused by z")
    xd = x0 + w - 16
    s.line(xd, y_focus + 10, xd, yz - 1, "ink2", 1.1, arrow="both")
    s.rich(xd - 9, (y_focus + yz) / 2 + 9, "*z*", anchor="end", size=K.BODY, color="ink")


def draw_pupil_cone(theme: str) -> str:
    s = K.Svg(W, 438, theme, "The image-side cone and the pupil coordinate", CONE_ALT, generator=GENERATOR, pad=2)
    col, x2 = 385, 415
    s.heading(0, 1, col, "Dry: NA = sin θ = 0.93")
    s.rich(0, 44, "air caps the NA below 1")
    s.heading(x2, 1, col, "Immersion: NA = n·sin θ = 1.35")
    s.rich(x2, 44, "a 70° cone in water carries what no cone in air can")
    _cone(s, 0, col, na=0.93, n=1.0, medium="air, n = 1")
    _cone(s, x2, col, na=1.35, n=N_WATER, medium=f"water, n = {N_WATER}")
    # the phase a defocus adds: the formula on the left, its shape on the right
    y = 300
    s.heading(0, y, col, "Defocus phase across the pupil")
    s.rich(0, y + 56, "Φ_z(ρ) = (2πn/λ) · z · (1 − √(1 − (NA·ρ/n)²))", size=K.HEAD, color="ink")
    s.para(0, y + 82, "The engine's rule. ρ = n·sin θ/NA is the pupil coordinate, so the marginal ray sits at ρ = 1, where Φ_z is steepest.",
           col, lead=18)
    s.heading(x2, y, col, "Φ_z in units of 2πz/λ")
    plot = K.Plot(s, x2 + 26, y + 40, col - 26 - 40, 74, (0, 1), (0, 1))
    plot.yaxis([(0, "0"), (0.5, "0.5"), (1, "1")])
    plot.xaxis([(0, "ρ = 0"), (0.5, "0.5"), (1, "1")])
    for na, n, col_ in ((0.93, 1.0, "ink2"), (1.35, N_WATER, "ink")):
        pts = [(i / 40, defocus_phase(i / 40, na, n)) for i in range(41)]
        plot.curve(pts, col_, 2.0)
        s.text(plot.x + plot.w + 8, plot.py(pts[-1][1]) + 4.5, f"{pts[-1][1]:.2f}", size=K.NOTE, anchor="start", color=col_, weight=600)
    s.rich(plot.px(0.76), plot.py(0.62), "water", anchor="end", color="ink")
    s.rich(plot.px(0.80), plot.py(0.12), "dry", anchor="start")
    return s.render()


CONE_ALT = ("Two ray cones under the last lens element, converging on a wafer: in air the marginal ray of NA 0.93 stands at 68.4 "
            "degrees, in water (n 1.437) a 70-degree cone carries NA 1.35. The pupil coordinate rho runs from −1 to 1 over the "
            "lens, a dashed plane marks a defocus z, and a chart plots its phase.")
CONE_CAPTION = ("<strong>Water lets the cone carry an NA that air cannot.</strong> Out of focus by z, each ray differs from "
                "the axial one by the phase Φ<sub>z</sub>, the marginal ray the most. The water curve ends higher only "
                "because its NA is larger; at equal NA it would run below the dry one. Angles are true, lengths are not. "
                "<em>Schematic, not to scale.</em>")


# ---------------------------------------------------------------------------
# vector-two-beam
# ---------------------------------------------------------------------------

THETA_DEG = 35.0
N_RESIST = 1.7


def _wave_panel(s: K.Svg, x0: float, w: float, *, tm: bool) -> None:
    """Two plane waves at ±θ with their field vectors, and the fringe they make."""
    th = math.radians(THETA_DEG)
    s.heading(x0, 1, w, "TM: E in the plane of the rays" if tm else "TE: E along the lines")
    s.para(x0, 44, "E lies across the lines, and the two fields tilt apart" if tm else "E points out of the page, and the two fields stay parallel",
           w, lead=17)
    cx, y_meet, ln = x0 + w / 2, 214, 128
    s.line(cx, y_meet - ln * math.cos(th) - 6, cx, y_meet, "muted", 1.0, dash="3 3")
    for sign in (-1, 1):
        xs, ys = cx + sign * ln * math.sin(th), y_meet - ln * math.cos(th)
        s.line(xs, ys, cx + sign * 2, y_meet - 3, "ink2", 1.6, arrow="end")
        s.rich(xs + sign * 9, ys + 5, f"k_{2 if sign > 0 else 1}", anchor="start" if sign > 0 else "end", color="ink", size=K.BODY)
        for f in (0.14, 0.37, 0.60):
            px, py = xs + (cx - xs) * f, ys + (y_meet - ys) * f
            if tm:  # E ⊥ k: E₁ = (cos θ, 0, −sin θ) for the ray from the left (z points down the page), E₂ mirrored
                ex, ey = 15 * math.cos(th), sign * 15 * math.sin(th)
                s.line(px - ex, py - ey, px + ex, py + ey, "accent", 1.6, arrow="both")
            else:
                s.circle(px, py, 5.5, fill="surface", stroke="accent", sw=1.6)
                s.circle(px, py, 1.8, fill="accent", stroke="none")
    s.arc(cx, y_meet, 34, 90, 90 - THETA_DEG, "ink", 1.2)
    s.rich(cx + 32, y_meet - 15, f"θ = {THETA_DEG:g}°", color="ink")
    for k, line in enumerate(("E_1 = (cos θ, 0, −sin θ)", "E_2 = (cos θ, 0, +sin θ)") if tm else ("E_1 = E_2 = (0, 1, 0)", "a dot is a field out of the page")):
        s.rich(x0, 244 + 18 * k, line)
    # the fringe: I = 1 + V cos(2k x sin θ)
    v = math.cos(2 * th) if tm else 1.0
    s.rich(x0, 303, "contrast V = cos 2θ" if tm else "contrast V")
    s.text(x0 + w, 303, f"{v:.2f}", size=K.BODY, anchor="end", weight=600)
    plot = K.Plot(s, x0 + 16, 316, w - 16, 58, (0, 1), (0, 2))
    for tick in (0, 2):  # on the column's left edge, like every line of text above
        s.text(x0, plot.py(tick) + 4.5, str(tick), size=K.NOTE, anchor="start", color="muted")
    plot.xaxis()
    plot.curve([(i / 120, 1 - v * math.cos(6 * math.pi * i / 120)) for i in range(121)], "ink", 2.0)


def draw_two_beam(theme: str) -> str:
    s = K.Svg(W, 432, theme, "Two-beam interference: TE against TM", TWOBEAM_ALT, generator=GENERATOR, pad=2)
    _wave_panel(s, 0, 240, tm=False)
    _wave_panel(s, 270, 240, tm=True)
    # |cos 2θ| against θ in air and inside a resist
    x0, w = 540, 260
    s.heading(x0, 1, w, "Contrast against the angle")
    s.para(x0, 44, "In air TM vanishes at 45°, where NA\u00a0=\u00a01/√2, and reverses beyond; in a resist the rays refract and TM recovers", w, lead=17)
    plot = K.Plot(s, x0 + 26, 128, w - 26 - 12, 246, (0, 90), (0, 1))
    s.rect(plot.px(45), plot.y, plot.px(90) - plot.px(45), plot.h, fill=s.tint("ink", 0.05), stroke="none")
    plot.yaxis([(0, "0"), (0.5, "0.5"), (1, "1")])
    plot.xaxis([(0, "0°"), (THETA_DEG, f"{THETA_DEG:g}°"), (45, ""), (60, "60°"), (90, "")])
    s.rich(W, plot.y + plot.h + 5 + K.NOTE, "90°", anchor="end", color="muted")  # held by the plate's edge, not centred over it
    s.rich(W, plot.y + plot.h + 38, "half-angle θ in air", anchor="end")
    s.line(plot.x, plot.y, plot.x + plot.w, plot.y, "ink2", 1.4, dash="5 4")
    s.rich(plot.x, plot.y - 8, "TE: 1 at every angle")

    def tm(deg: float, n: float) -> float:
        return abs(math.cos(2 * math.asin(math.sin(math.radians(deg)) / n)))

    plot.curve([(d, tm(d, N_RESIST)) for d in range(91)], "ink2", 2.0)
    plot.curve([(d, tm(d, 1.0)) for d in range(91)], "ink", 2.0)
    s.rich(plot.px(4), plot.py(0.42), "TM in air", color="ink")
    s.rich(plot.px(88), plot.py(0.21), "TM in resist,", anchor="end")
    s.rich(plot.px(88), plot.py(0.21) + 17, f"n = {N_RESIST}", anchor="end")
    v = tm(THETA_DEG, 1.0)
    s.line(plot.px(THETA_DEG), plot.py(v) + 6, plot.px(THETA_DEG), plot.py(0), "accent", 1.0, dash="2 3")
    s.circle(plot.px(THETA_DEG), plot.py(v), 5, fill="accent", stroke="surface", sw=1.5)
    s.text(plot.px(THETA_DEG) - 11, plot.py(v) + 4.5, f"{v:.2f}", size=K.NOTE, anchor="end", weight=600)
    s.rich(0, 404, "I(x) = 1 + V·cos(2kx·sin θ), V the normalized product of the two field vectors:")
    s.rich(0, 422, "1 for TE, cos 2θ for TM, (1 + cos 2θ)/2 for unpolarized light.")
    return s.render()


TWOBEAM_ALT = ("Three panels: two TE plane waves at plus and minus 35 degrees with dot-marked fields and a full-contrast "
               "fringe; the same TM waves with in-plane field arrows and a fringe of contrast 0.34; and TM contrast "
               "cos 2 theta against the angle, zero at 45 degrees in air and higher in a resist of index 1.7.")
TWOBEAM_CAPTION = ("<strong>TM fringes fade as the beams open up; TE fringes never do.</strong> Two equal plane waves "
                   "interfere only through the part of the field they share: all of it for TE, cos 2θ of it for TM. The "
                   "chart shows the size of the contrast; in its shaded part, past 45°, the TM fringes in air are "
                   "reversed, bright for dark. <em>Closed form; not the engine.</em>")


# ---------------------------------------------------------------------------
# Registration, generation, check
# ---------------------------------------------------------------------------


def gen_pupil_orders() -> list[Path]:
    errs = check_toy()
    if errs:
        raise SystemExit("\n".join(errs))
    return K.write_pair("pupil-orders-anim", draw_pupil_orders, OUT)


def gen_pupil_cone() -> list[Path]:
    return K.write_pair("optics-pupil-cone", draw_pupil_cone, OUT)


def gen_two_beam() -> list[Path]:
    return K.write_pair("vector-two-beam", draw_two_beam, OUT)


registry.register(registry.AssetSpec(
    name="pupil-orders-anim", kind="anim", group="diagrams", subdir="diagrams", fmt="svg", animated="svg",
    alt=PUPIL_ALT, caption=PUPIL_CAPTION,
    pages=("nodes/litho-math.md", "history/excimer-duv.md"),
    generator=gen_pupil_orders, platform_independent=True,
), module="make_physics_schematics.py")

#: The designed still on its own, for the pages that show the resting frame rather than the animation
#: (the playground's aerial-toy fallback and masks.md; pipeline.md shows the animation's home instead); the files are the
#: ``pupil-orders-still-*.svg`` that ``gen_pupil_orders`` derives from the animation.
registry.register(registry.AssetSpec(
    name="pupil-orders-still", kind="schematic", group="diagrams", subdir="diagrams", fmt="svg",
    alt=PUPIL_STILL_ALT, caption=PUPIL_STILL_CAPTION,
    pages=("playground/aerial-image.md", "masks.md"),
    generator=gen_pupil_orders, platform_independent=True,
), module="make_physics_schematics.py")

registry.register(registry.AssetSpec(
    name="optics-pupil-cone", kind="schematic", group="diagrams", subdir="diagrams", fmt="svg",
    alt=CONE_ALT, caption=CONE_CAPTION, pages=("optics.md",),
    generator=gen_pupil_cone, platform_independent=True,
), module="make_physics_schematics.py")

registry.register(registry.AssetSpec(
    name="vector-two-beam", kind="schematic", group="diagrams", subdir="diagrams", fmt="svg",
    alt=TWOBEAM_ALT, caption=TWOBEAM_CAPTION, pages=("vector-imaging.md",),
    generator=gen_two_beam, platform_independent=True,
), module="make_physics_schematics.py")


def check() -> tuple[list[str], list[str]]:
    errors = check_toy()
    warnings: list[str] = []
    for name, cap in (("pupil-orders-anim", 72), ("pupil-orders-still", 24), ("optics-pupil-cone", 20), ("vector-two-beam", 20)):
        for theme in ("light", "dark"):
            p = OUT / f"{name}-{theme}.svg"
            if not p.exists():
                warnings.append(f"{name}: {p.name} not rendered yet")
            elif K.size_kb(p) > cap:
                errors.append(f"{name}: {p.name} is {K.size_kb(p):.0f} KB, over its {cap} KB budget")
    return errors, warnings


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if "--check" in argv:
        e, w = check()
        for x in w:
            print("warning:", x)
        for x in e:
            print("error:", x)
        print(f"physics schematics check: {len(e)} error(s), {len(w)} warning(s)")
        return 1 if e else 0
    only = [a for a in argv if not a.startswith("--")]
    for name, fn in (("pupil-orders-anim", gen_pupil_orders), ("optics-pupil-cone", gen_pupil_cone), ("vector-two-beam", gen_two_beam)):
        if only and not any(o in name for o in only):
            continue
        for p in fn():
            print(f"wrote {registry.rel_to_repo(p)} ({p.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
