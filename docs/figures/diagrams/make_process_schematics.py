#!/usr/bin/env python3
"""The process-page mechanism schematics.

Scripted SVG through ``svgkit`` (standard library only — no plotting library is imported
anywhere in this module, so every asset is ``platform_independent=True`` and the nightly
can regenerate and diff it), light/dark pairs written to ``docs/assets/images/diagrams/``.
Each one is the *Mechanism* slot of its page's Physics Strip; the engine figure beside it
is drawn by ``fig_deep.py`` / ``fig_deep_b.py`` / ``fig_ghost.py``. None of them carries a
model badge: they draw geometry and closed forms, so every caption ends in "Schematic, not
to scale." (the ghost writer's adds "no such writer exists": ``TRAILERS``).

* ``thinfilm-layer-stack`` — superstrate / top coat / resist / BARC / substrate, one row per layer
  through three columns: the forward and backward waves, the layer's matrix, and the intensity S(z)
  of period λ/2n on the stack's own depth scale (``processes/thin-film.md``);
* ``resist-chain-schematic`` — photon → PAC/PAG → acid → bake diffusion → deprotection →
  dissolution rate as one row, the depth-averaged 2-D path above it and the z-resolved
  volumetric path below, both entering at exposure and leaving at development
  (``processes/resist-models.md``);
* ``grayscale-mechanism`` — transmittance → dose → contrast curve → height, one row, computed
  through with the doses of the page's worked example (``processes/grayscale.md``);
* ``interference-beam-geometry`` — two, three and four beams: their wavevectors in the x–z plane at
  their true lengths (so the equal transverse part on both sides of the interface can be read off),
  the same vectors from above, and the pattern they write (``processes/interference-volumetric.md``);
* ``talbot-schemes`` — fixed gap · DTL · ATL · two-grating EUV-IL, the light behind the grating
  computed from its orders and the lines each scheme prints (``processes/talbot.md``);
* ``liga-geometry`` — bending magnet → Be window → filters → Ti/Au mask → gap → thick PMMA; under
  each station the spectrum it leaves, under the resist the dose against depth
  (``processes/liga-deep-xray.md``, ``future/beyond-euv.md``);
* ``ghost-writer-schemes`` — three heralded electron writers side by side (mask and bucket
  detector · addressed · scanned probe): the electron column through the emitter, the
  photon arm, the herald click that opens the gate, the energy filter and the demagnifying
  lens. Everything the pair experiments did not have — the gate, the filter and the lens as
  a writer column, the herald camera with its quota, the exposed resist — is drawn dashed
  and labelled as assumed (``processes/ghost-lithography.md``,
  ``future/quantum-and-exotic.md``).

    python docs/figures/diagrams/make_process_schematics.py            # write all seven pairs
    python docs/figures/diagrams/make_process_schematics.py talbot     # only the names matching
    python docs/figures/diagrams/make_process_schematics.py --check    # self-checks of the drawn physics

The plates are :data:`svgkit.PLATE_W` units wide, which a page shows at about one CSS pixel per unit.
What they draw is computed where a closed form exists; ``--check`` re-derives it.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import registry  # noqa: E402
import svgkit as K  # noqa: E402
import tokens  # noqa: E402

OUT = registry.IMAGES / "diagrams"
GENERATOR = "docs/figures/diagrams/make_process_schematics.py"
MODULE = "make_process_schematics.py"
W = K.PLATE_W

TRAILER = "<em>Schematic, not to scale.</em>"


# ---------------------------------------------------------------------------
# thinfilm-layer-stack
# ---------------------------------------------------------------------------

STACK = [  # (layer, its quantities, height, matrix row or None)
    ("superstrate", "air or water: n_0, η_0", 92, None),
    ("top coat", "n_1, d_1", 42, "**M_1**   q_1, η_1, δ_1 = k_0q_1d_1"),
    ("resist", "n_2, d_2", 152, "**M_2**   q_2, η_2, δ_2 = k_0q_2d_2"),
    ("BARC", "n_3, d_3", 46, "**M_3**   q_3, η_3, δ_3 = k_0q_3d_3"),
    ("substrate", "n_s, η_s", 62, None),
]
#: Refraction angles (degrees from the normal) drawn in the five media — illustrative, decreasing
#: into denser media; the stack is not drawn to any particular index.
STACK_ANGLES = (32.0, 24.0, 20.0, 17.0, 12.0)
STACK_PERIODS = 3.2  # standing-wave periods in the resist: a 150 nm film holds about that many at 47.6 nm


def draw_thinfilm(theme: str) -> str:
    s = K.Svg(W, 488, theme, "Thin-film stack: forward and backward waves, admittances and the standing wave",
              THINFILM_ALT, generator=GENERATOR, pad=2)
    xa, xb, xc, xd = 0, 142, 440, 668  # names · stack · matrices · intensity
    x1 = 412  # the stack's right edge
    s.heading(xa, 1, x1, "Forward and backward waves")
    s.heading(xc, 1, xd - xc - 24, "One matrix per layer")
    s.heading(xd, 1, W - xd, "Intensity S(z)")
    top = [42.0]
    for _n, _q, h, _m in STACK:
        top.append(top[-1] + h)
    fills = (None, s.tint("ink", 0.07), s.fill("resist"), s.tint("ink", 0.20), s.fill("substrate"))
    for (name, q, h, matrix), y, fill in zip(STACK, top, fills):
        if fill:
            s.rect(xb, y, x1 - xb, h, fill=fill, stroke="none")
        ym = y + h / 2
        s.text(xa, ym - 4, name, size=K.BODY, anchor="start", weight=600)
        s.rich(xa, ym + 14, q)
        if matrix:
            s.rich(xc, ym + 5, matrix)
    for y in top[1:-1]:  # the interfaces, carried through the table as hairlines
        s.line(xa, y, xb - 10, y, "grid", 1.0)
        s.line(xb, y, x1, y, "ink2", 1.2)
        s.line(xc, y, W, y, "grid", 1.0)
    # the rays: in every film one goes down to the lower interface and one comes back up from it
    xi, y0, y1 = 252.0, top[0] + 8, top[1]
    dx = (y1 - y0) * math.tan(math.radians(STACK_ANGLES[0]))
    s.line(xi, y0, xi, y1, "muted", 1.0, dash="3 3")
    s.line(xi - dx, y0, xi, y1, "ink", 2.0, arrow="end")
    s.line(xi, y1, xi + dx, y0, "ink2", 1.6, arrow="end")
    s.arc(xi, y1, 34, 90, 90 + STACK_ANGLES[0], "ink2")
    s.rich(xi - 13, y1 - 40, "θ_0", anchor="middle", color="ink")
    s.rich(xi - dx - 8, y0 + 12, "incident", anchor="end", color="ink")
    s.rich(xi - dx - 8, y0 + 29, "TE or TM", anchor="end")
    s.rich(xi + dx + 8, y0 + 12, "reflected, *r*", color="ink")
    x = xi
    for j in (1, 2, 3):
        ya, yb = top[j], top[j + 1]
        d = (yb - ya) * math.tan(math.radians(STACK_ANGLES[j]))
        s.line(x, ya, x + d, yb, "ink", 2.0, arrow="end")
        s.line(x + d, yb, x + 2 * d, ya, "ink2", 1.6, arrow="end")
        if j == 2:
            s.text(x + d / 2 - 11, (ya + yb) / 2 + 5, "+", size=K.HEAD, anchor="end", weight=600)
            s.text(x + 1.5 * d + 11, (ya + yb) / 2 + 5, "−", size=K.HEAD, anchor="start", weight=600)
            s.rich(xb + 12, ya + 22, "+  forward", color="ink")
            s.rich(xb + 12, ya + 40, "−  backward", color="ink")
        x += d
    ya, yb = top[4], top[5]
    s.line(x, ya, x + (yb - ya - 10) * math.tan(math.radians(STACK_ANGLES[4])), yb - 10, "ink", 2.0, dash="6 4",
           arrow="end")
    s.rich(x - 12, ya + 26, "transmitted, *t*", anchor="end", color="ink")
    s.rich(x - 12, ya + 44, "Beer–Lambert decay", anchor="end")
    # the matrices: their product, and the fields it starts from
    s.rich(xc, y0 + 12, "M = M_1M_2M_3, top to bottom,", color="ink")
    s.rich(xc, y0 + 29, "gives *r* and *t*", color="ink")
    s.rich(xc, top[1] - 10, "U_0 = 1 + r,  V_0 = η_0(1 − r)", color="ink")
    # S(z) on the stack's own depth scale
    ya, yb = top[1], top[4]
    s.rect(xd, top[2], W - xd, top[3] - top[2], fill=s.tint(s.stroke("resist"), 0.10), stroke="none")
    s.line(xd, ya, xd, yb + 14, "ink2", 1.1, arrow="end")
    period = (top[3] - top[2]) / STACK_PERIODS
    pts = []
    for i in range(161):
        z = ya + (yb - ya) * i / 160
        pts.append((xd + 40 * (1.0 + 0.55 * math.exp(-(z - ya) / 420) * math.cos(2 * math.pi * (z - top[3]) / period)), z))
    s.polyline(pts, "accent", 2.2)
    s.rich(xd, y0 + 12, "(n_r/n_0) · |E(z)|^2")
    z2 = top[3] - period
    s.line(xd + 78, z2 - period + 1, xd + 78, z2 - 1, "ink2", 1.1, arrow="both")
    s.rich(xd + 88, z2 - period / 2 + 5, "λ/2n", color="ink")
    s.rich(xd + 8, yb + 14, "*z*")
    s.rich(xd + 32, top[4] + 26, "the mean of S")
    s.rich(xd + 32, top[4] + 44, "swings with d_2")
    y = top[-1] + 24
    s.rich(0, y, "q_j = √(n_j^2 − s^2) with Im q_j ≥ 0;  s = n_0 sin θ_0 is the same in every layer;  "
                 "η_j = q_j (TE) or n_j^2/q_j (TM)")
    s.rich(0, y + 19, "R = |r|^2;  T = Re η_s |t|^2 / Re η_0;  fields e^{i(kz − ωt)}, n_j = n + ik with k ≥ 0")
    return s.render()


THINFILM_ALT = ("Stack of superstrate, top coat, resist, BARC and substrate with the incident, reflected and transmitted "
                "rays and a forward and a backward wave in each film; beside each film its matrix, above them the "
                "stack-top fields U₀ = 1 + r and V₀ = η₀(1 − r), and the standing wave of period λ/2n in the resist.")
THINFILM_CAPTION = (
    "<strong>One matrix per layer gives r, t and the standing wave.</strong> The layer matrices are used twice: their product "
    "gives r and t, and their inverses carry the fields at the top to every depth. S(z) ripples where light reflected from "
    "below meets the light coming in; the bottom anti-reflective coating (BARC) weakens that reflection. Rays and curve are "
    "illustrative, not a solved stack. "
    + TRAILER
)


# ---------------------------------------------------------------------------
# resist-chain-schematic
# ---------------------------------------------------------------------------

CHAIN_STEPS = [  # (title, line 1, line 2)
    ("Photon", "dose D × I(x, y),", "mJ/cm^2 × relative"),
    ("PAC or PAG", "m = exp(−C·D·I)", "Dill kinetics"),
    ("Acid", "h_0 = 1 − m (CAR)", "or PAC m (DNQ)"),
    ("Bake", "Gaussian, σ = L_D,", "or h, q react–diffuse"),
    ("Deprotection", "protected m", "after the bake"),
    ("Dissolution", "R(m): Mack", "or threshold"),
]
#: The two routes through the chain: (exposure block, development block), each (title, formula, note).
CHAIN_ROUTES = (
    (("2D path: depth-averaged exposure", "I_{eff} = I_{aer} · (1 − e^{−αd}) / αd", "one Beer–Lambert coupling scalar; bleaching frozen at m = 1"),
     ("2D develop(): centre row, vertical etch", "h(x) = max(d − R(m(x, y_c))·t, 0)", "a 1D cross-section: no lateral front, no sidewall, no depth variation")),
    (("Volumetric path: z-resolved exposure", "I(x, y, z) = I_{aer}(x, y; d_0 + z/n_r) · S(z)", "exact thin-film standing wave S(z); split-step bleaching"),
     ("3D development: depth map, FMM, level set", "|∇T| = 1/R  or  φ_t + R|∇φ| = 0", "sidewalls, undercut, surface inhibition, developer ageing and loading")),
)


def _step_icon(s: K.Svg, i: int, x: float, cy: float) -> None:
    """What a chain step does, about 48 wide, its left edge at x."""
    if i == 0:  # a photon
        s.polyline([(x + k, cy - 6 * math.sin(k * math.pi / 6)) for k in range(37)], "ink", 1.7)
        s.line(x + 36, cy, x + 50, cy, "ink", 1.7, arrow="end")
    elif i == 1:  # molecules, some of them spent
        for k in range(4):
            s.circle(x + 5 + 13 * k, cy, 4.6, fill=s.stroke("resist") if k < 2 else "none", stroke=s.stroke("resist"), sw=1.5)
    elif i == 2:  # acid
        for dx, dy in ((7, -5), (22, 5), (37, -4)):
            s.circle(x + dx, cy + dy, 6.5, fill="none", stroke="ink2", sw=1.1)
            s.line(x + dx - 3, cy + dy, x + dx + 3, cy + dy, "ink", 1.5)
            s.line(x + dx, cy + dy - 3, x + dx, cy + dy + 3, "ink", 1.5)
    elif i == 3:  # diffusion: a sharp profile becomes a wide one
        s.polyline([(x, cy + 10), (x + 17, cy + 10), (x + 17, cy - 12), (x + 31, cy - 12), (x + 31, cy + 10), (x + 48, cy + 10)], "muted", 1.2, dash="3 3")
        s.polyline([(x + k, cy + 10 - 17 * math.exp(-((k - 24) ** 2) / 130.0)) for k in range(0, 49, 2)], "ink", 1.8)
    elif i == 4:  # the resist, deprotected where the acid was
        s.rect(x, cy - 10, 48, 20, "resist", sw=1.0)
        s.rect(x + 16, cy - 10, 16, 20, fill="surface", stroke=s.stroke("resist"), sw=1.0, dash="3 2")
    else:  # the rate curve R(m)
        s.line(x, cy + 12, x + 48, cy + 12, "axis", 1.0)
        s.polyline([(x + k, cy - 11 + 21 / (1 + math.exp(-(k - 26) / 3.4))) for k in range(0, 49, 2)], "ink", 1.8)


def _route_icon(s: K.Svg, volumetric: bool, develops: bool, x: float, y: float) -> None:
    """The film as one route sees it, 58 × 36 with its top left corner at (x, y)."""
    if develops:
        slope = 7 if volumetric else 0
        for pts in ([(0, 0), (16, 0), (16 + slope, 28), (0, 28)], [(42, 0), (58, 0), (58, 28), (42 - slope, 28)]):
            s.polyline([(x + a, y + b) for a, b in pts], s.stroke("resist"), 1.0, fill=s.fill("resist"), close=True)
    else:
        s.rect(x, y, 58, 28, "resist", sw=1.0)
        if volumetric:
            for k in range(3):
                s.rect(x + 1, y + 3 + 9 * k, 56, 4, fill=s.stroke("resist"), stroke="none", opacity=0.75)
    s.rect(x, y + 28, 58, 8, "substrate", sw=1.0)


def draw_resist_chain(theme: str) -> str:
    s = K.Svg(W, 424, theme, "The resist chain: one chemistry, a 2D and a volumetric path",
              RESIST_ALT, generator=GENERATOR, pad=2)
    step = 136.0
    xs = [k * step for k in range(6)]
    bw = 388
    x_out = W - bw
    y_top, y_chain, y_low = 1, 158, 322
    for (left, right), y, volumetric in ((CHAIN_ROUTES[0], y_top, False), (CHAIN_ROUTES[1], y_low, True)):
        for (title, formula, note), x, develops in ((left, 0, False), (right, x_out, True)):
            s.heading(x, y, bw, title)
            s.rich(x, y + 49, formula, size=K.BODY, color="ink")
            s.para(x, y + 70, note, bw - 84, lead=17)
            _route_icon(s, volumetric, develops, x + bw - 58, y + 38)
    # the shared chemistry
    s.rich(0, y_chain - 22, "shared chemistry", color="muted")
    for i, (title, l1, l2) in enumerate(CHAIN_STEPS):
        x = xs[i]
        _step_icon(s, i, x + 1, y_chain + 12)
        if i < 5:
            s.line(x + 64, y_chain + 12, x + step - 14, y_chain + 12, "ink2", 1.3, arrow="end")
        s.text(x, y_chain + 50, title, size=K.BODY, anchor="start", weight=600)
        s.rich(x, y_chain + 69, l1)
        s.rich(x, y_chain + 86, l2)
    # exposure enters at the second step, development leaves at the last
    x_in, x_dev = xs[1] + 25, xs[5] + 25
    s.line(x_in, 104, x_in, y_chain - 8, "accent", 1.6, arrow="end")
    s.line(x_dev, y_chain - 8, x_dev, 104, "accent", 1.6, arrow="end")
    s.line(x_in, y_low - 10, x_in, y_chain + 98, "accent", 1.6, arrow="end")
    s.line(x_dev, y_chain + 98, x_dev, y_low - 10, "accent", 1.6, arrow="end")
    s.rich(x_in + 10, y_chain - 22, "exposure enters here")
    s.rich(x_dev - 10, y_chain - 22, "development leaves here", anchor="end")
    return s.render()


RESIST_ALT = ("Six-step resist chain from photon to dissolution rate (photon, PAC or PAG decomposition, acid, bake "
              "diffusion, deprotection, Mack or threshold rate) with the depth-averaged 2D path above it and the "
              "z-resolved volumetric path below it, entering at exposure and leaving at development.")
RESIST_CAPTION = (
    "<strong>One chemistry, fed in 2D from above or in 3D from below.</strong> The two paths differ in the light that enters "
    "and in how the resist dissolves; sidewalls and standing waves need the volumetric one. PAC is the photo-active compound of "
    "a DNQ resist, PAG the photo-acid generator of a chemically amplified one (CAR), with acid h and quencher q; FMM is fast "
    "marching. "
    + TRAILER
)


# ---------------------------------------------------------------------------
# grayscale-mechanism
# ---------------------------------------------------------------------------

GRAY_PERIODS = 3
GRAY_DOSE, GRAY_TH, GRAY_CLEAR = 100.0, 20.0, 80.0  # mJ/cm²: exposure, threshold and clearing dose of the page's figure
GRAY_ORDERS = 6  # harmonics of the grating the drawn optics pass, falling linearly to zero at the next


def contrast(dose: float) -> float:
    """f(D): the removed fraction of the resist, log-linear between the threshold and the clearing dose."""
    return min(1.0, max(0.0, math.log10(dose / GRAY_TH) / math.log10(GRAY_CLEAR / GRAY_TH)))


def blaze_transmittance(u: float) -> float:
    """T = D_req/D_exp for a blaze whose removed depth grows linearly over each period (u in periods)."""
    f = u - math.floor(u)
    return GRAY_TH * (GRAY_CLEAR / GRAY_TH) ** f / GRAY_DOSE


def _imaged(samples: list[float]) -> list[float]:
    """One period of ``samples`` through optics that pass :data:`GRAY_ORDERS` harmonics (their mean is kept)."""
    n = len(samples)
    out = [sum(samples) / n] * n
    for k in range(1, GRAY_ORDERS + 1):
        c = 2 / n * sum(v * math.cos(2 * math.pi * k * i / n) for i, v in enumerate(samples))
        d = 2 / n * sum(v * math.sin(2 * math.pi * k * i / n) for i, v in enumerate(samples))
        gain = 1 - k / (GRAY_ORDERS + 1)
        for i in range(n):
            out[i] += gain * (c * math.cos(2 * math.pi * k * i / n) + d * math.sin(2 * math.pi * k * i / n))
    return out


def draw_grayscale(theme: str) -> str:
    s = K.Svg(W, 306, theme, "Grayscale lithography: transmittance, dose, contrast curve, height",
              GRAYSCALE_ALT, generator=GENERATOR, pad=2)
    pw, step = 176.0, 208.0
    xs = [k * step for k in range(4)]
    y0, y1 = 98.0, 228.0  # every panel's plot stands on y1
    for x, title, formula in zip(xs, ("Transmittance T(x)", "Dose D(x)", "Contrast curve f(D)", "Height h(x)"),
                                 ("T = D_{req}/D_{exp}, amplitude √T", "D = D_{exp} · I(x)", "f = removed depth / T_r", "h = T_r · (1 − f(D))")):
        s.heading(x, 1, pw, title)
        s.rich(x, 45, formula)
    for x in xs[1:]:
        s.line(x - 25, (y0 + y1) / 2, x - 9, (y0 + y1) / 2, "ink2", 1.4, arrow="end")
    n = 60
    period = [blaze_transmittance((i + 0.5) / n) for i in range(n)]
    dose = [GRAY_DOSE * v for v in _imaged(period)]
    height = lambda v: y1 - (y1 - y0) * v  # noqa: E731

    # 1 · the mask in ten gray levels per ramp (brighter passes more), and the transmittance it stands for
    x, levels = xs[0], 10
    cell = pw / (GRAY_PERIODS * levels)
    for p in range(GRAY_PERIODS):
        for lv in range(levels):
            t = blaze_transmittance((lv + 0.5) / levels)
            s.rect(x + (p * levels + lv) * cell, 66, cell + 0.4, 16, stroke="none",
                   fill=s.tint("ink", 0.06 + t if s.theme == "dark" else 0.94 - t))
    s.line(x, y1, x + pw, y1, "axis", 1.0)
    ramp = []
    for p in range(GRAY_PERIODS):
        ramp += [(x + pw * (p + u) / GRAY_PERIODS, height(blaze_transmittance(min(u, 0.9999)))) for u in (i / 12 for i in range(13))]
    s.polyline(ramp, "ink", 2.0)
    s.rich(x, y1 + 20, "continuous tone or pixels")

    # 2 · the dose behind the optics
    x = xs[1]
    s.line(x, y1, x + pw, y1, "axis", 1.0)
    along = [(p + (i + 0.5) / n, dose[i]) for p in range(GRAY_PERIODS) for i in range(0, n, 2)]  # periods, mJ/cm²
    s.polyline([(x + pw * u / GRAY_PERIODS, height(v / GRAY_DOSE)) for u, v in along], "ink", 2.0)
    s.rich(x, y1 + 20, "the optics round the cusps")

    # 3 · the contrast curve on a log-dose axis
    x = xs[2]
    xth, xcl, yf = x + pw * 0.16, x + pw * 0.50, height(1.0)
    s.line(x, y1, x + pw, y1, "axis", 1.0)
    s.line(x, yf, x + pw, yf, "grid", 1.0)
    s.polyline([(x, y1), (xth, y1), (xcl, yf), (x + pw, yf)], "accent", 2.2)
    for xx, label in ((xth, "D_{th}"), (xcl, "D_{clear}")):
        s.line(xx, y1, xx, y1 + 5, "axis", 1.0)
        s.rich(xx, y1 + 20, label, anchor="middle")
    s.rich(x + pw, y1 + 20, "log D", anchor="end", color="muted")
    s.rich(x, yf - 7, "f = 1", color="muted")
    s.rich(x + pw * 0.40, 172, "slope γ =", color="ink")
    s.rich(x + pw * 0.40, 190, "1/log_{10}(D_{clear}/D_{th})", color="ink")

    # 4 · the relief that dose leaves through that curve: a blazed grating
    x, rw = xs[3], pw - 28
    base = y1 - 10
    pts = [(x + rw * u / GRAY_PERIODS, base - (base - y0) * (1 - contrast(v))) for u, v in along]
    s.polyline([(x, base), (x, pts[0][1]), *pts, (x + rw, pts[-1][1]), (x + rw, base)], s.stroke("resist"), 1.2,
               fill=s.fill("resist"), close=True)
    s.rect(x, base, rw, 10, "substrate", sw=1.0)
    s.line(x + rw + 10, y0 + 1, x + rw + 10, base - 1, "ink2", 1.1, arrow="both")
    s.rich(W, (y0 + base) / 2 + 5, "T_r", anchor="end", color="ink")
    s.rich(x, y1 + 20, "a blaze in positive resist")
    s.rich(0, 294, "The fast 2.5-D path, per pixel: no standing waves, no bake, no lateral development.")
    return s.render()


GRAYSCALE_ALT = ("Four panels in a row: a continuous-tone mask transmittance T(x), the band-limited local dose D(x) it "
                 "images to, the log-linear contrast curve rising from D_th to D_clear with slope γ, and the resulting "
                 "blazed resist relief h = T_r·(1 − f(D)) on its substrate.")
GRAYSCALE_CAPTION = (
    "<strong>Transmittance sets the dose; the contrast curve turns dose into height.</strong> The mask goes through the same "
    "diffraction engine as a binary one. The curve is clamped: below D<sub>th</sub> nothing dissolves, above "
    "D<sub>clear</sub> the film is gone. The 2.5-D path is per pixel: standing waves, bake and lateral development belong to "
    "the volumetric path. "
    + TRAILER
)


# ---------------------------------------------------------------------------
# interference-beam-geometry
# ---------------------------------------------------------------------------

N_RESIST = 1.6                  # the engine figure's resist index
THETA_AIR = (30.0, 30.0, 60.0)  # air-side half-angles of the three presets drawn (two-beam, hex, umbrella)
#: Azimuths of the oblique beams of each preset; the umbrella has a central beam (k along z, E along x) as well.
AZIMUTHS = ((0.0, 180.0), (0.0, 120.0, 240.0), (0.0, 120.0, 240.0))
K_AIR = 78.0                    # units: the length of the wavevector 2π/λ in air (n times that in the resist)
TILE_LAMBDA = 24.0              # units per vacuum wavelength in the three pattern tiles


def snell_med(theta_air_deg: float, n: float = N_RESIST) -> float:
    """In-medium half-angle (degrees) for an air-side half-angle."""
    return math.degrees(math.asin(math.sin(math.radians(theta_air_deg)) / n))


def projected(theta_deg: float, azimuth_deg: float) -> tuple[float, float]:
    """(x, z) of the unit vector at polar angle θ and azimuth φ: its projection on the x–z plane."""
    th, ph = math.radians(theta_deg), math.radians(azimuth_deg)
    return math.sin(th) * math.cos(ph), math.cos(th)


def lattice(which: int) -> tuple[tuple[float, float, float], ...]:
    """Translations (x, y, z), in vacuum wavelengths, that leave the pattern of preset ``which`` unchanged:
    the period of the grating, two steps of the hexagonal lattice, or three of the umbrella's 3-D lattice."""
    s = math.sin(math.radians(THETA_AIR[which]))
    if which == 0:
        return ((1 / (2 * s), 0.0, 0.0),)
    if which == 1:
        a = 2 / (3 * s)
        return ((a, 0.0, 0.0), (a / 2, a * math.sqrt(3) / 2, 0.0))
    axial = 1 / (N_RESIST * (1 - math.cos(math.radians(snell_med(THETA_AIR[which])))))
    return ((1 / s, 1 / (s * math.sqrt(3)), 0.0), (0.0, 2 / (s * math.sqrt(3)), 0.0), (-2 / (3 * s), 0.0, axial / 3))


def _intensity(which: int, r: tuple[float, float, float]) -> float:
    """|Σ e exp(i k·r)|² of the preset's unit plane waves in the resist (TE beams, the central one along x)."""
    th = math.radians(snell_med(THETA_AIR[which]))
    waves = [((math.sin(th) * math.cos(p), math.sin(th) * math.sin(p), math.cos(th)), (-math.sin(p), math.cos(p)))
             for p in map(math.radians, AZIMUTHS[which])]
    if which == 2:
        waves.append(((0.0, 0.0, 1.0), (1.0, 0.0)))
    total = 0.0
    for c in (0, 1):
        ph = [(e[c], 2 * math.pi * N_RESIST * sum(a * b for a, b in zip(k, r))) for k, e in waves]
        total += sum(a * math.cos(q) for a, q in ph) ** 2 + sum(a * math.sin(q) for a, q in ph) ** 2
    return total


def _e_out(s: K.Svg, x: float, y: float, ground: str = "surface") -> None:
    """E out of the drawing plane (TE, along y): a ring with a dot."""
    s.circle(x, y, 5.5, fill=ground, stroke="ink", sw=1.4)
    s.circle(x, y, 1.7, fill="ink", stroke="none")


def _e_in(s: K.Svg, x: float, y: float, half: float = 13.0) -> None:
    """E in the drawing plane, along x: a double arrow."""
    s.line(x - half, y, x + half, y, "ink", 1.3, arrow="both")


def _panel_interference(s: K.Svg, x: float, w: float, which: int) -> None:
    """One preset: its wavevectors in the x–z plane above, seen from above and the pattern they write below."""
    y_i, y_bot = 166.0, 310.0  # the interface and the resist's lower edge
    xc = x + w / 2
    th_air, th_med = THETA_AIR[which], snell_med(THETA_AIR[which])
    resist = s.fill("resist")
    s.heading(x, 1, w, f"{('Two', 'Three', 'Four')[which]} beams: a {('1D grating', '2D lattice', '3D lattice')[which]}", "abc"[which])
    s.para(x, 45, ("at ±30° in one plane of incidence,\nTE polarized", "at 30° and φ = 0°, 120°, 240°;\nbeams 2 and 3 overlap in this view",
                   "the same azimuths at 60°, and a centre\nbeam with k along z and E along x")[which], w, lead=17)
    s.rect(x, y_i, w, y_bot - y_i, fill=resist, stroke="none")
    s.line(x, y_i, x + w, y_i, "ink2", 1.2)
    s.rich(x + 10, y_i - 9, "air, n = 1")
    s.rich(x + 10, y_i + 20, f"resist, n = {N_RESIST:g}", color="ink")
    s.line(xc, y_i - K_AIR, xc, y_bot, "muted", 1.0, dash="3 3")

    def vector(theta: float, az: float, n: float) -> tuple[float, float]:
        """A wavevector of index ``n`` at its true length: the end that is not on the interface."""
        ux, uz = projected(theta, az)
        side = -1.0 if n == 1.0 else 1.0
        px, py = xc + side * n * K_AIR * ux, y_i + side * n * K_AIR * uz
        ends = (px, py, xc, y_i) if n == 1.0 else (xc, y_i, px, py)
        s.line(*ends, "ink", 2.0, arrow="end")
        return px, py

    tails, tips = [], []
    for k, az in enumerate(AZIMUTHS[which][:2]):  # the third beam of the lattices lies exactly behind the second
        tails.append(vector(th_air, az, 1.0))
        tips.append(vector(th_med, az, N_RESIST))
        for (px, py), f, ground in ((tails[-1], 0.60, "surface"), (tips[-1], 0.62, resist)):
            ex, ey = xc + f * (px - xc), y_i + f * (py - y_i)
            if which == 0 or k == 0:
                _e_out(s, ex, ey, ground)
            else:
                _e_in(s, ex, ey)
    if which == 2:
        s.line(xc, y_i - K_AIR, xc, y_i, "ink", 2.0, arrow="end")
        s.line(xc, y_i, xc, y_i + N_RESIST * K_AIR, "ink", 2.0, arrow="end")
        _e_in(s, xc, y_i - 62)
        _e_in(s, xc, y_i + 96)
    # the angle of beam 1 on both sides
    s.arc(xc, y_i, 28, 90, 90 + th_air, "ink2")
    s.arc(xc, y_i, 54, 270, 270 + th_med, "ink2")
    if which == 2:
        s.rich(xc - 25, y_i - 32, f"{th_air:g}°", anchor="middle", color="ink")
    else:
        s.rich(xc - 21, y_i - 17, f"{th_air:g}°", anchor="end", color="ink")
    s.rich(xc + 56 * math.sin(math.radians(th_med)) + 9, y_i + 54, f"{th_med:.1f}°", color="ink")
    names = ("beam 1", "beam 2" if which == 0 else "beams 2, 3")
    for (px, py), name, side in zip(tails, names, (-1, 1)):
        s.rich(px + 8 * side, py + 5, name, anchor="end" if side < 0 else "start", color="ink")
    if which == 0:  # the transverse part of beam 1's wavevector: the same length above and below
        for x1, x2, y in ((tails[0][0], xc, tails[0][1] - 9), (xc, tips[0][0], tips[0][1] + 11)):
            s.line(x1, y, x2, y, "accent_ink", 2.0, arrow="end")
        s.rich((tails[0][0] + xc) / 2, tails[0][1] - 17, "k_⊥", anchor="middle", color="ink")
        s.rich(tips[0][0] + 8, tips[0][1] + 15, "k_⊥", color="ink")
        s.line(x + 14, y_bot - 40, x + 14, y_bot - 14, "ink2", 1.1, arrow="end")
        s.line(x + 14, y_bot - 40, x + 40, y_bot - 40, "ink2", 1.1, arrow="end")
        s.rich(x + 46, y_bot - 36, "*x*")
        s.rich(x + 21, y_bot - 11, "*z*")


def _pattern(s: K.Svg, x: float, y: float, w: float, h: float, which: int) -> None:
    """The lattice preset ``which`` writes, all three tiles to one scale: from above (x–y), the umbrella's in x–z."""
    lat = lattice(which)
    L = TILE_LAMBDA
    s.rect(x, y, w, h, fill=s.tint("accent", 0.12), stroke="none")
    with s.group(extra=f'clip-path="{s.clip_rect(x, y, w, h)}"'):
        if which == 0:
            p = lat[0][0] * L
            for k in range(int(w / p) + 1):
                s.rect(x + (k + 0.25) * p, y, p / 2, h, fill="accent", stroke="none")
            return
        step = lat[0][0] * L
        dy, shift = (lat[1][1] * L, lat[1][0] * L) if which == 1 else (lat[2][2] * L, lat[2][0] * L)
        for j in range(math.ceil((h + 6) / dy - 0.35)):  # one row per layer of the lattice, each displaced by ``shift``
            for i in range(int(w / step) + 2):
                px, py = x + (0.5 * step + j * shift) % step + (i - 1) * step, y + (j + 0.35) * dy
                if -7 < px - x < w + 7:
                    s.ellipse(px, py, 7.0 if which == 1 else 5.5, 7.0 if which == 1 else 9.0, fill="accent", stroke="none")


def draw_interference(theme: str) -> str:
    s = K.Svg(W, 522, theme, "Interference-lithography beam geometries projected on the x–z plane",
              INTERFERENCE_ALT, generator=GENERATOR, pad=2)
    y0, h = 330.0, 86.0
    for i, x in enumerate((0, 275, 550)):
        _panel_interference(s, x, 250, i)
        # the transverse wavevectors seen from above, their lengths to one scale
        cx, cy, r = x + 40, y0 + h / 2, 34.0 * math.sin(math.radians(THETA_AIR[i])) / math.sin(math.radians(60))
        for k, az in enumerate(AZIMUTHS[i]):
            ux, uy = math.cos(math.radians(az)), -math.sin(math.radians(az))
            s.line(cx, cy, cx + r * ux, cy + r * uy, "accent_ink", 1.7, arrow="end")
            s.rich(cx + (r + 9) * ux, cy + (r + 9) * uy + 4.5, str(k + 1), anchor="middle")
        if i == 2:
            s.circle(cx, cy, 3.2, fill="ink", stroke="none")
        s.para(x, y0 + h + 19, "k_⊥ seen\nfrom above", 90, lead=17)
        _pattern(s, x + 112, y0, 138, h, i)
        s.para(x + 112, y0 + h + 19, ("lines of period\nΛ = λ/(2 sin θ_{air})", "hexagonal in x–y,\ninvariant in z",
                                      "3D lattice,\nstaggered in x–z")[i], 160, lead=17)
    y = y0 + h + 64
    s.rich(0, y, "k_⊥ = (2π/λ) sin θ_{air} = (2πn/λ) sin θ_{res} is the same on both sides of the interface, "
                 "so n drops out of the period Λ.", color="ink")
    _e_out(s, 6, y + 16.5)
    s.rich(20, y + 21, "E out of the plane (TE, along y)")
    _e_in(s, 288, y + 16.5)
    s.rich(309, y + 21, "projection of E in the plane")
    s.rich(0, y + 40, "Ideal infinite plane waves: no Fresnel coefficients, no substrate reflection.")
    return s.render()


INTERFERENCE_ALT = (
    "Three panels of interference beams entering a resist of index 1.6: two beams at ±30°, whose transverse wavevector is "
    "equal on both sides of the interface, write lines; three at azimuths 0°, 120° and 240° write a hexagonal lattice; a "
    "central beam and three at 60° write a 3D lattice.")
INTERFERENCE_CAPTION = (
    "<strong>Two, three or four beams write a 1D, 2D or 3D lattice.</strong> The differences between the beams' wavevectors "
    "set the lattice. Beams at one common angle do not differ along z, so (a) and (b) are the same at every depth; the centre "
    "beam makes (c) repeat in depth too. The beams are ideal plane waves at the engine figure's angles and index. "
    + TRAILER
)


# ---------------------------------------------------------------------------
# talbot-schemes
# ---------------------------------------------------------------------------

TALBOT_P = 22.0         # units per grating period
TALBOT_Z = 170.0        # units per Talbot length (a, b), and per z_A (c)
TALBOT_OPEN = 0.25      # the engine figure's open fraction: a half-open grating has no image at z_T/4
TALBOT_N = 4            # diffraction orders kept on either side of the zeroth
TALBOT_BAND = 1 / 4     # Δλ/λ drawn in (c): z_A is then four Talbot lengths
TALBOT_LEVELS = (0.09, 0.18, 0.30, 0.44, 0.60)  # intensity steps of the filled contours (1 in an ideal opening) …
TALBOT_TINTS = (0.16, 0.34, 0.54, 0.76, 1.0)    # … and the strength of the accent each is painted in


def _order(n: int) -> float:
    """Amplitude of order n of a binary grating, open over ``TALBOT_OPEN`` of its period."""
    return TALBOT_OPEN if n == 0 else math.sin(math.pi * n * TALBOT_OPEN) / (math.pi * n)


def talbot_intensity(x: float, z: float, band: float = 0.0) -> float:
    """The paraxial carpet at x (periods) and z (Talbot lengths), averaged over a Gaussian spectrum of relative
    width ``band`` (full width at half maximum): each pair of orders keeps its phase only while the band lets it."""
    total = 0.0
    amp = [(n, _order(n)) for n in range(-TALBOT_N, TALBOT_N + 1)]
    for n, a in amp:
        for m, b in amp:
            d = n * n - m * m
            blur = 2 * math.pi * d * z * band / 2.3548
            total += a * b * math.cos(2 * math.pi * ((n - m) * x - d * z)) * math.exp(-0.5 * blur * blur)
    return total


def _contours(f, nx: int, ny: int, level: float) -> list[list[tuple[float, float]]]:
    """Closed iso-lines of the node values ``f[j][i]`` at ``level``, in node coordinates (marching squares; the
    region beyond the grid counts as lower, so a contour closes along the edge)."""
    low = -1e9
    at = lambda i, j: f[j][i] if 0 <= i <= nx and 0 <= j <= ny else low  # noqa: E731
    cut = lambda a, b: (level - a) / (b - a)  # noqa: E731
    point: dict[tuple, tuple[float, float]] = {}
    link: dict[tuple, list[tuple]] = {}
    for j in range(-1, ny + 1):
        for i in range(-1, nx + 1):
            c = (at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1))
            up = [v >= level for v in c]
            if all(up) or not any(up):
                continue
            edges = []
            for k, key in enumerate((("h", i, j), ("v", i + 1, j), ("h", i, j + 1), ("v", i, j))):
                a, b = ((0, 1), (1, 2), (3, 2), (0, 3))[k]
                if up[a] != up[b]:
                    t = cut(c[a], c[b])
                    point[key] = (key[1] + t, key[2]) if key[0] == "h" else (key[1], key[2] + t)
                    edges.append(key)
            if len(edges) == 4 and (sum(c) / 4 >= level) == up[0]:  # a saddle: join across the higher diagonal
                edges = [edges[0], edges[1], edges[2], edges[3]]
            elif len(edges) == 4:
                edges = [edges[3], edges[0], edges[1], edges[2]]
            for a, b in zip(edges[::2], edges[1::2]):
                link.setdefault(a, []).append(b)
                link.setdefault(b, []).append(a)
    loops = []
    while link:
        start = min(link)
        loop, prev, cur = [], None, start
        while cur in link:
            loop.append((min(max(point[cur][0], 0.0), nx), min(max(point[cur][1], 0.0), ny)))
            nxt = link.pop(cur)
            prev, cur = cur, (nxt[0] if nxt[0] != prev else nxt[1])
        loops.append(loop)
    return loops


def _thin(pts: list[tuple[float, float]], tol: float) -> list[tuple[float, float]]:
    """The polyline without the points that lie within ``tol`` of the line between those kept (Douglas–Peucker)."""
    if len(pts) < 3:
        return pts
    (x0, y0), (x1, y1) = pts[0], pts[-1]
    dx, dy = x1 - x0, y1 - y0
    norm = math.hypot(dx, dy)
    far, k = 0.0, 0
    for i in range(1, len(pts) - 1):
        px, py = pts[i][0] - x0, pts[i][1] - y0
        d = abs(px * dy - py * dx) / norm if norm > 1e-9 else math.hypot(px, py)
        if d > far:
            far, k = d, i
    if far <= tol:
        return [pts[0], pts[-1]]
    return _thin(pts[: k + 1], tol)[:-1] + _thin(pts[k:], tol)


def _carpet_paths(z_max: float, band: float, height: float) -> list[str]:
    """One grating period of the carpet from the mask to ``z_max`` as filled contours, lowest level first."""
    nx, ny, over = 22, round(height / 3), 0.4  # ``over``: the tile laps over its neighbours, so no seam shows
    f = [[talbot_intensity((-over + (TALBOT_P + 2 * over) * i / nx) / TALBOT_P, z_max * j / ny, band) for i in range(nx + 1)]
         for j in range(ny + 1)]
    out = []
    for level in TALBOT_LEVELS:
        d = ""
        for loop in _contours(f, nx, ny, level):
            xy = [(-over + (TALBOT_P + 2 * over) * u / nx, height * v / ny) for u, v in loop]
            half = len(xy) // 2
            xy = _thin(xy[: half + 1], 0.12)[:-1] + _thin(xy[half:] + xy[:1], 0.12)[:-1]
            d += "M" + " ".join(f"{x:.1f},{y:.1f}" for x, y in xy) + "z"
        out.append(d)
    return out


def _carpet(s: K.Svg, uid: str, x: float, y: float, w: float, h: float, *, define: list[str] | None = None) -> None:
    """The carpet ``uid`` clipped to a rectangle; ``define`` puts its one-period contours into the file."""
    if define:
        for k, d in enumerate(define):
            s.defs.append(f'<path id="{uid}{k}" d="{d}" fill="{s.tint("accent", TALBOT_TINTS[k])}" fill-rule="evenodd"/>')
    with s.group(extra=f'clip-path="{s.clip_rect(x, y, w, h)}"'):
        for k in range(len(TALBOT_LEVELS)):
            for i in range(math.ceil(w / TALBOT_P) + 1):
                s.add(f'<use href="#{uid}{k}" x="{K.fmt(x + (i - 0.5) * TALBOT_P)}" y="{K.fmt(y)}"/>')


def _light_in(s: K.Svg, x: float, y1: float, y2: float) -> None:
    s.line(x, y1, x, y2, "ink", 1.5, arrow="end")


def _grating(s: K.Svg, x: float, y: float, w: float, first: float = TALBOT_P / 2, h: float = 8.0) -> None:
    """The mask grating: absorber bars on a membrane line, open around ``first`` + k periods."""
    edge, centre = x, x + first
    while edge < x + w - 0.01:
        a, b = centre - TALBOT_OPEN * TALBOT_P / 2, centre + TALBOT_OPEN * TALBOT_P / 2
        if a > edge:
            s.rect(edge, y, min(a, x + w) - edge, h, "absorber", sw=0)
        edge, centre = max(edge, b), centre + TALBOT_P
    s.line(x, y, x + w, y, "ink2", 1.0)


def _relief(s: K.Svg, x: float, y: float, w: float, period: float) -> None:
    """The printed grating: resist lines of ``period`` on the wafer."""
    k = 0
    while (k + 0.75) * period <= w + 0.01:
        s.rect(x + (k + 0.25) * period, y - 14, period / 2, 14, "resist", sw=1.0)
        k += 1
    s.rect(x, y, w, 8, "substrate", sw=0)


def draw_talbot(theme: str) -> str:
    s = K.Svg(W, 530, theme, "Four Talbot-family schemes behind a transmission grating",
              TALBOT_ALT, generator=GENERATOR, pad=2)
    cw, step, w = 6 * TALBOT_P, 206.0, 182.0
    yg, y0 = 92.0, 100.0           # the grating and its exit face
    depth = 1.2 * TALBOT_Z
    y_end, y_print = y0 + depth, 352.0
    titles = ("Fixed gap", "Displacement Talbot", "Achromatic Talbot", "Two gratings")
    subs = ("the wafer sits at one plane", "DTL: the gap is scanned", "ATL: a band Δλ, beyond z_A", "EUV-IL: +*m* meets −*m*")
    prints = ("period p", "period p/2", "period p/2", "period p/2*m*")
    notes = (
        "z_T = 2p^2/λ. Halfway the image is shifted by p/2; at z_T/4 its period is halved. Fragile: it changes within a fraction of z_T.",
        "The gap sweeps one Talbot length during the exposure. The time-integrated image does not depend on the gap.",
        "Beyond z_A = 2p^2/Δλ the band has washed the carpet out into a stationary image.",
        "sin θ = *m*λ/p. The +*m* order of one grating meets the −*m* of the other; the fringes do not depend on λ.",
    )
    for i in range(4):
        x = i * step
        s.heading(x, 1, w, titles[i], "abcd"[i])
        s.rich(x, 45, subs[i])
        for f in ((1 / 6, 1 / 2, 5 / 6) if i < 3 else (0.2, 0.8)):
            _light_in(s, x + cw * f, 62, yg - 5)
    lab = cw + 10
    # (a) the wafer at the first self-image
    x = 0.0
    y_t = y0 + TALBOT_Z
    _carpet(s, "tc", x, y0, cw, TALBOT_Z, define=_carpet_paths(depth / TALBOT_Z, 0.0, depth))
    _grating(s, x, yg, cw)
    s.rect(x, y_t, cw, 8, "substrate", sw=0)
    for f, t in ((0.25, "z_T/4"), (0.5, "z_T/2"), (0.75, "3z_T/4"), (1.0, "g = z_T")):
        y = y0 + f * TALBOT_Z
        s.line(x + cw + 2, y, x + cw + 8, y, "axis", 1.0)
        s.rich(x + lab + 2, y + 4.5, t, color="ink" if f == 1.0 else "ink2")
    s.rich(x, y_t + 24, "wafer")
    s.line(x + 1.5 * TALBOT_P, yg - 7, x + 2.5 * TALBOT_P, yg - 7, "ink2", 0.9, arrow="both")
    s.rich(x + 2 * TALBOT_P, yg - 13, "p", anchor="middle", color="ink")
    # (b) the wafer travels through one Talbot length
    x = step
    y1 = y_end - TALBOT_Z
    _carpet(s, "tc", x, y0, cw, depth)
    _grating(s, x, yg, cw)
    s.rect(x, y1, cw, 8, fill="surface", stroke="ink2", sw=1.1, dash="3 3")
    s.rect(x, y_end, cw, 8, "substrate", sw=0)
    s.line(x + lab, y1 + 4, x + lab, y_end + 2, "ink", 1.5, arrow="both")
    s.rich(x + lab + 9, (y1 + y_end) / 2, "scan", color="ink")
    s.rich(x + lab + 9, (y1 + y_end) / 2 + 17, "z_T", color="ink")
    # (c) a band of wavelengths washes the carpet out
    x = 2 * step
    y_a = y0 + TALBOT_Z
    _carpet(s, "ta", x, y0, cw, depth, define=_carpet_paths(depth / TALBOT_Z / TALBOT_BAND, TALBOT_BAND, depth))
    _grating(s, x, yg, cw)
    s.rect(x, y_end, cw, 8, "substrate", sw=0)
    s.line(x, y_a, x + cw + 14, y_a, "ink", 1.2, dash="5 4")
    s.line(x + lab, y0 + 1, x + lab, y_a - 2, "ink2", 1.2, arrow="both")
    s.rich(x + lab + 9, (y0 + y_a) / 2 + 5, "z_A", color="ink")
    bx = x + lab
    s.polyline([(bx + k, 84 - 20 * math.exp(-((k - 18) / 8.5) ** 2)) for k in range(0, 37, 2)], "ink", 1.5)
    s.line(bx, 84, bx + 36, 84, "axis", 1.0)
    s.line(bx + 11, 74, bx + 25, 74, "ink2", 1.0)
    s.rich(bx + 18, 99, "Δλ", anchor="middle", color="ink")
    # (d) two orders cross
    x = 3 * step
    gw = 2.5 * TALBOT_P
    x2 = x + cw - gw
    shift = (cw - gw) / 2
    pt = lambda gx, t, side: (gx + side * shift * t, y0 + depth * t)  # noqa: E731 — a grating's edge followed down its order
    left = [pt(x, 0, 1), pt(x + gw, 0, 1), pt(x + gw, 1, 1), pt(x, 1, 1)]
    right = [pt(x2, 0, -1), pt(x2 + gw, 0, -1), pt(x2 + gw, 1, -1), pt(x2, 1, -1)]
    for poly in (left, right):
        s.polyline(poly, "none", 0, fill=s.tint("accent", 0.16), close=True)
    t0 = (x2 - x - gw) / (2 * shift)
    cross = [pt(x + gw, t0, 1), pt(x + gw, 1, 1), pt(x, 1, 1)]
    s.defs.append('<clipPath id="cross"><polygon points="' + " ".join(f"{K.fmt(a)},{K.fmt(b)}" for a, b in cross)
                  + '"/></clipPath>')
    with s.group(extra='clip-path="url(#cross)"'):
        s.rect(x + shift, y0, gw, depth, fill=s.tint("accent", 0.34), stroke="none")
        k = 0
        while k * TALBOT_P / 2 < gw:
            s.rect(x + cw / 2 - TALBOT_P / 8 + (k - 2) * TALBOT_P / 2, y0, TALBOT_P / 4, depth, fill="accent",
                   stroke="none")
            k += 1
    for gx, side, name in ((x, 1, "+*m*"), (x2, -1, "−*m*")):
        _grating(s, gx, yg, gw, TALBOT_P / 4)
        c = gx + gw / 2
        s.line(c, y0 + 2, c + side * shift * 0.52, y0 + depth * 0.52, "ink", 1.5, arrow="end")
        s.line(c, y0 + 2, c, y0 + 66, "muted", 1.0, dash="3 3")
        s.rich(c + side * (shift * 0.40 - 8), y0 + depth * 0.40, name, anchor="end" if side > 0 else "start", color="ink")
    s.rect(x, y_end, cw, 8, "substrate", sw=0)
    # what each scheme prints
    for i in range(4):
        x = i * step
        _relief(s, x, y_print, cw, TALBOT_P if i == 0 else TALBOT_P / 2)
        s.rich(x, y_print + 27, prints[i], color="ink", size=K.BODY, weight=600)
        s.para(x, y_print + 48, notes[i], w, lead=17)
    s.para(0, 502, "One scalar thin-mask grating model, coherent normal illumination.\n(a) to (c) share the same orders; (d) converts into a two-beam setup.", W, lead=17)
    return s.render()


TALBOT_ALT = (
    "Four schemes behind a transmission grating and the lines each prints: a fixed gap inside the Talbot carpet (period p); "
    "the gap scanned over one Talbot length (p/2); a broad band beyond z_A = 2p²/Δλ (p/2); two gratings whose +m and −m "
    "orders cross at ±θ (p/2m).")
TALBOT_CAPTION = (
    "<strong>Four ways to copy a grating without a lens; three escape the fragile fixed gap.</strong> In (b) and (c) the carpet "
    "averages out to half the mask's period; in (d) only two beams cross, and their fringes do not change with height. The "
    "carpets use the paraxial orders 0 to ±4 of a grating 25 % open, with Δλ = λ/4 in (c). "
    + TRAILER
)


# ---------------------------------------------------------------------------
# liga-geometry
# ---------------------------------------------------------------------------

#: The toy behind the small plots: energies in units of E_c, attenuation ∝ E⁻³ (photoabsorption), one e-fold of the
#: window at 0.3 E_c, of the filters at 0.85 E_c, and a resist whose far side is 1.6 attenuation lengths deep at E_c.
LIGA_BE, LIGA_FILTER, LIGA_DEPTH = 0.30, 0.85, 1.6


def bend_g1(y: float) -> float:
    """G₁(y) = y ∫_y^∞ K_{5/3}: photons per ln E from a bending magnet at y = E/E_c."""
    n, top = 240, math.acosh(1 + 40 / y)
    f = lambda t: math.exp(-y * math.cosh(t)) * math.cosh(5 * t / 3) / math.cosh(t)  # noqa: E731
    return y * top / n * (0.5 * f(0.0) + sum(f(top * i / n) for i in range(1, n)))


def liga_spectrum(e: float, station: int) -> float:
    """Photons per ln E at energy ``e`` (in E_c): 0 at the ring, 1 after the window, 2 after the filters too."""
    cut = (0.0, LIGA_BE ** 3, LIGA_BE ** 3 + LIGA_FILTER ** 3)[station]
    return bend_g1(e) * math.exp(-cut / e ** 3)


def liga_dose(u: float, station: int) -> float:
    """Dose at the relative depth ``u`` of the resist, relative to its top, for the beam of ``station``."""
    es = [0.05 * 1.12 ** k for k in range(52)]

    def at(v: float) -> float:
        return sum(liga_spectrum(e, station) * e * e ** -3 * math.exp(-v * LIGA_DEPTH / e ** 3) for e in es)

    return at(u) / at(0.0)


def draw_liga(theme: str) -> str:
    s = K.Svg(W, 474, theme, "LIGA shadow printing: bending magnet, window, filters, mask, gap and thick resist",
              LIGA_ALT, generator=GENERATOR, pad=2)
    yb, half = 172.0, 76.0           # the beam axis; half the height of mask and resist
    xm, xr, wr = 486.0, 560.0, 160.0  # the mask's exit face, the resist's surface and its thickness
    s.heading(0, 1, 432, "The beam hardens: soft photons go first")
    s.para(0, 45, "White beam: multi-keV, broadband, almost no diffraction.", 432)
    s.heading(462, 1, W - 462, "No optic: a 1:1 shadow")
    s.para(462, 45, "Shadow printing, not projection: no pupil, no TCC.\nMask and substrate scan together through the fan.", W - 462, lead=17)
    # the ring, its magnet and the beam that leaves along the tangent
    cx, cy, r = 50.0, yb + 170, 170.0
    a0, a1 = math.radians(106), math.radians(88)
    s.path(f"M{K.fmt(cx + r * math.cos(a0))},{K.fmt(cy - r * math.sin(a0))} A{K.fmt(r)},{K.fmt(r)} 0 0,1 "
           f"{K.fmt(cx + r * math.cos(a1))},{K.fmt(cy - r * math.sin(a1))}", stroke=s.tint("ink", 0.24), sw=48, cap="butt")
    s.arc(cx, cy, r, 112, 66, "ink2", 1.2, arrow="end")
    s.rich(cx + 46, yb + 28, "e^−", anchor="middle")
    s.polyline([(cx + 4, yb - 2), (xm - 22, yb - 21), (xm - 22, yb + 21), (cx + 4, yb + 2)], "none", 0,
               fill=s.tint("ink", 0.13), close=True)
    s.line(cx + 4, yb, xm - 26, yb, "ink", 1.4, arrow="end")
    for x, w, f in ((186.0, 6, 0.22), (310.0, 9, 0.50), (324.0, 6, 0.34)):
        s.rect(x - w / 2, yb - 34, w, 68, fill=s.tint("ink", f), stroke="ink2", sw=0.8)
    y_n = yb + half + 24
    for x, name, sub in ((0.0, "bending magnet", "storage ring: E, B, I"), (154.0, "Be window", ""),
                         (286.0, "filters", "Al, Kapton")):
        s.text(x, y_n, name, size=K.NOTE, anchor="start", weight=600)
        if sub:
            s.rich(x, y_n + 17, sub)
    # the mask: a membrane that carries the absorber on its exit face; the resist behind the gap
    top, bot = yb - half, yb + half
    openings = ((top + 12, top + 32), (yb - 14, yb + 14), (bot - 40, bot - 16))
    s.rect(xm - 21, top, 5, 2 * half, fill=s.tint("ink", 0.34), stroke="none")
    y = top
    for a, b in (*openings, (bot, bot)):
        s.rect(xm - 16, y, 16, a - y, "absorber", sw=0)
        y = b
    s.rect(xr, top, wr, 2 * half, fill=s.fill("resist"), stroke="none")
    s.rect(xr + wr, top, 22, 2 * half, "substrate", sw=0)
    stops = [(u / 8, tokens.mix(s.c("accent"), s.fill("resist"), 0.95 * liga_dose(u / 8, 2))) for u in range(9)]
    dose = s.gradient_h("liga-dose", stops)
    for a, b in openings:
        s.rect(xr, a, wr, b - a, fill=dose, stroke="none")
    s.line(xm + 4, yb, xr - 4, yb, "ink", 1.4, arrow="end")
    s.rich(xm - 30, top + 12, "Ti membrane, 2 µm", anchor="end", color="ink")
    s.rich(xm - 30, top + 29, "Au absorber, 20 µm", anchor="end", color="ink")
    s.rich(xr, top - 10, "PMMA, 10–1000 µm", color="ink")
    s.rich(xr + wr + 11, bot + 18, "substrate", anchor="middle")
    s.line(xr + wr + 40, top + 14, xr + wr + 40, bot - 14, "ink2", 1.4, arrow="both")
    s.rich(W, yb + 5, "scan", anchor="end")
    # the gap, the depth and the distance the shadow travels
    xz = xr + 0.56 * wr
    for x, y2 in ((xm, bot + 46), (xr, bot + 24), (xz, bot + 46)):
        s.line(x, bot + 4 if x != xz else yb, x, y2, "muted", 0.9, dash="2 2" if x == xz else None)
    s.circle(xz, yb, 2.6, fill="ink", stroke="none")
    for x1, x2, y, t in ((xm, xr, bot + 18, "gap *g*"), (xr, xz, bot + 18, "*z*"), (xm, xz, bot + 40, "*d* = *g* + *z*")):
        s.line(x1 + 1, y, x2 - 1, y, "ink2", 1.1, arrow="both")
        s.rich((x1 + x2) / 2, y - 6 if y < bot + 30 else y + 16, t, anchor="middle", color="ink")
    # what the beam looks like after each element, and the dose it leaves
    y0, h = yb + half + 78, 66.0
    base = [(0.05 * (200 ** (i / 60)), 0) for i in range(61)]
    peak = max(liga_spectrum(e, 0) for e, _ in base)
    for k, (x, t1, t2) in enumerate(((80.0, "at the ring", "as G_1(E/E_c)"), (206.0, "after Be", ""),
                                     (340.0, "after the filters", ""))):
        p = K.Plot(s, x, y0, 84, h, (0, 60), (0, 1.08))
        s.line(x + 42, yb + 24, x + 42, y0 - 4, "axis", 0.9)
        if k:
            p.curve([(i, liga_spectrum(e, 0) / peak) for i, (e, _) in enumerate(base)], "muted", 1.0, dash="3 3")
        p.curve([(i, liga_spectrum(e, k) / peak) for i, (e, _) in enumerate(base)], "ink", 2.0)
        p.xaxis()
        s.rich(x, y0 + h + 18, t1, color="ink")
        if t2:
            s.rich(x, y0 + h + 35, t2)
    s.rich(0, y0 + 14, "photons")
    s.rich(0, y0 + 31, "per ln E")
    s.rich(170, y0 + h + 4, "log E")
    p = K.Plot(s, xr, y0 + 6, wr, h - 6, (0, 1), (0, 1.0))
    p.curve([(u / 40, liga_dose(u / 40, 1)) for u in range(41)], "muted", 1.2, dash="3 3")
    p.curve([(u / 40, liga_dose(u / 40, 2)) for u in range(41)], "accent", 2.2)
    p.xaxis()
    s.rich(xr - 10, y0 + 14, "dose *D*(*z*)", anchor="end", color="ink")
    s.para(xr, y0 + h + 18, "falls with depth, more slowly\nonce the filters harden the beam", W - xr, lead=17)
    s.rich(0, 466, "Simulation ends at the developed resist: electroforming and moulding are not modelled.")
    return s.render()


LIGA_ALT = (
    "Beam path of LIGA shadow printing: a storage-ring bending magnet, a Be window and filters, a Ti-membrane mask with "
    "20 µm Au absorbers, a gap g and a 10–1000 µm PMMA resist that scans with the mask; below them the spectrum hardening "
    "at each station and the dose falling with depth.")
LIGA_CAPTION = (
    "<strong>No optic: a 1:1 shadow cast deep into PMMA.</strong> The shadow's edge blurs by diffraction over the distance d "
    "from the mask, least at the top of the resist. Dashed curves: the spectrum at the ring, and the dose without the filters; "
    "both doses are scaled to the same top value. Simulation ends at the developed resist: electroforming and moulding are not "
    "modelled. "
    + TRAILER
)


# ---------------------------------------------------------------------------
# ghost-writer-schemes
# ---------------------------------------------------------------------------

#: The outline of everything the pair experiments did not have (the gate, the energy filter and the
#: lens as a writer column, the herald camera and its quota, the exposed resist): assumed, never built.
GHOST_DASH = "4 3"

GHOST_PANELS = (
    ("Mask and bucket detector",
     "Gated electrons would print a\ndemagnified image of a mask they\nnever touch.",
     "The click counts only the field total:\nPoisson dose in every pixel."),
    ("Addressed",
     "The camera says where each partner\nlands; a quota of gates per pixel\nadmits it.",
     "No mask: every electron is located\nand counted."),
    ("Scanned probe",
     "One guided mode: the click counts\nthe electron and carries no image.",
     "The pattern comes from the scan:\ncounted dose at the probe."),
)
#: The experiments did energy-filter their electrons; what was never built is a filter, gate and column as a writer.
GHOST_FOOTER = ("Dashed: assumed as parts of a writer. The experiments energy-filtered, recorded coincidences and imaged; "
                "nothing was gated and no resist was exposed.")


def _photon(s: K.Svg, x1: float, y1: float, x2: float, y2: float, *, amp: float = 3.2, wavelength: float = 11.0,
            sw: float = 1.7, lead: float = 13.0) -> None:
    """A photon: a whole number of sine periods along the segment, then a straight arrowed lead into (x2, y2)."""
    length = math.hypot(x2 - x1, y2 - y1)
    ux, uy = (x2 - x1) / length, (y2 - y1) / length
    run = length - lead
    waves = max(1, round(run / wavelength))
    pts = []
    for i in range(waves * 12 + 1):
        t = run * i / (waves * 12)
        off = amp * math.sin(2 * math.pi * i / 12)
        pts.append((x1 + ux * t - uy * off, y1 + uy * t + ux * off))
    s.polyline(pts, "accent", sw)
    s.line(x1 + ux * run, y1 + uy * run, x2, y2, "accent", sw, arrow="end")


def _assumed(s: K.Svg, x: float, y: float, w: float, h: float, *, rx: float = 2.0) -> None:
    """A part that was never built: outline only, dashed."""
    s.rect(x, y, w, h, fill="surface", stroke="ink2", sw=1.3, dash=GHOST_DASH, rx=rx)


def _panel_ghost(s: K.Svg, x: float, w: float, which: int) -> None:
    """One writer: the electron column on the left, the photon arm on the right, the herald line between them."""
    cx, px = x + 38.0, x + 222.0     # the electron column's axis and the photon arm's
    lx, arm = x + 77.0, px - 28.0    # where the column's labels start and the arm's end
    half = 18.0
    y_gun, y_mem, y_ph = 44.0, 112.0, 88.0
    y_lens1, y_mask, y_det = 134.0, 160.0, 188.0
    y_gate, y_filter, y_lens, y_wafer = 280.0, 348.0, 406.0, 458.0
    broad = which != 2
    title, note, dose = GHOST_PANELS[which]
    s.heading(x, 1, w, title, "abc"[which])
    # the beam: a broad band through a membrane, or a probe that skims a photonic chip
    if broad:
        s.polyline([(cx - 9, y_gun + 12), (cx + 9, y_gun + 12), (cx + half, y_gun + 30), (cx + half, y_mem),
                    (cx - half, y_mem), (cx - half, y_gun + 30)], "none", 0, fill=s.tint("ink", 0.16), close=True)
        s.rect(cx - half, y_mem, 2 * half, y_gate - y_mem, fill=s.tint("ink", 0.16), stroke="none")
        s.rect(cx - half, y_gate, 2 * half, y_lens - y_gate, fill=s.tint("ink", 0.08), stroke="none")
        s.polyline([(cx - half, y_lens), (cx + half, y_lens), (cx + 4, y_wafer), (cx - 4, y_wafer)], "none", 0,
                   fill=s.tint("ink", 0.08), close=True)
    s.rect(cx - 11, y_gun, 22, 12, fill=s.tint("ink", 0.62), stroke="none", rx=2)
    y_born = y_mem - 5 if broad else y_ph
    s.line(cx, y_gun + 14, cx, y_born - 6, "ink", 1.6, arrow="end")
    s.line(cx, y_born + 6, cx, y_filter - 14, "ink", 1.6, arrow="end")
    s.line(cx, y_filter + 13, cx, y_lens - 9, "ink", 1.6, arrow="end")
    s.line(cx, y_lens + 9, cx, y_wafer - 2, "ink", 1.6, arrow="end")
    s.rich(cx + 20, y_gun + 11, "electron beam" if broad else "electron probe", color="ink")
    # the emitter and the photon arm
    if broad:
        s.rect(cx - 32, y_mem - 2.5, 64, 5, fill=s.stroke("substrate"), stroke="none")
        _photon(s, cx + 5, y_born - 1, px - 5, y_ph)
        s.line(px - 9, y_ph - 9, px + 9, y_ph + 9, "ink", 3.0)  # the collecting mirror
        s.line(px, y_ph + 5, px, y_lens1 - 6, "accent", 1.7)
        s.ellipse(px, y_lens1, 19, 5, fill="surface", stroke="ink", sw=1.4)
        s.rich((cx + px) / 2 - 4, y_ph - 9, "photon (the herald)", anchor="middle", color="ink")
        s.rich(lx, y_mem + 6, "membrane (emitter)", color="ink")
        s.rich(arm, y_lens1 + 5, "lens", anchor="end", color="ink")
    if which == 0:
        s.line(px, y_lens1 + 6, px, y_det - 2, "accent", 1.7, arrow="end")
        for k in range(4):
            s.rect(px - 19 + 10 * k, y_mask - 3, 7, 6, "absorber", sw=0)
        s.rect(px - 17, y_det, 34, 20, fill=s.tint("accent", 0.28), stroke="accent", sw=1.3, rx=4)
        s.rich(arm, y_mask + 4, "optical mask", anchor="end", color="ink")
        s.rich(arm, y_det + 9, "bucket detector", anchor="end", color="ink")
        s.rich(arm, y_det + 26, "no spatial resolution", anchor="end")
    elif which == 1:
        s.line(px, y_lens1 + 6, px, y_mask - 8, "accent", 1.7, arrow="end")
        _assumed(s, px - 22, y_mask - 7, 44, 13)
        for k in (-11, 0, 11):
            s.line(px + k, y_mask - 5, px + k, y_mask + 4, "ink2", 1.0)
        s.line(px, y_mask + 8, px, y_det - 1, "accent", 1.5, dash=GHOST_DASH, arrow="end")
        _assumed(s, px - 25, y_det, 50, 20)
        s.rich(px, y_det + 14.5, "quota", anchor="middle")
        s.rich(arm, y_mask + 2, "camera", anchor="end", color="ink")
        s.rich(arm, y_mask + 18, "position-resolving", anchor="end")
        s.rich(arm - 3, y_det + 15, "per address pixel", anchor="end", color="ink")
    else:
        s.rect(cx + 9, y_ph - 18, 42, 40, fill=s.tint("ink", 0.10), stroke="ink2", sw=1.1, rx=2)
        s.circle(cx + 30, y_ph, 10, fill="none", stroke="accent", sw=1.9)
        s.path(f"M{K.fmt(cx + 13)},{K.fmt(y_ph + 14)} L{K.fmt(px - 22)},{K.fmt(y_ph + 14)} Q{K.fmt(px)},{K.fmt(y_ph + 14)} "
               f"{K.fmt(px)},{K.fmt(y_ph + 36)} L{K.fmt(px)},{K.fmt(y_det - 2)}", stroke="accent", sw=1.7, arrow="end")
        s.circle(px - 11, 152, 11, fill="none", stroke="accent", sw=1.7)
        s.rect(px - 17, y_det, 34, 20, fill=s.tint("accent", 0.28), stroke="accent", sw=1.3, rx=4)
        s.rich(cx + 60, y_ph - 6, "photonic chip", color="ink")
        s.rich(cx + 60, y_ph + 31, "one guided mode")
        s.rich(arm, 156, "fibre", anchor="end", color="ink")
        s.rich(arm, y_det + 14, "detector", anchor="end", color="ink")
    s.circle(cx, y_born, 3.4, fill="accent", stroke="surface", sw=1.2)  # where the pair is born
    # the click that opens the gate
    s.polyline([(px, y_det + 21), (px, y_gate), (cx + 35, y_gate)], "accent", 1.5, dash=GHOST_DASH, arrow="end")
    # gate, energy filter, lens and resist: all assumed
    _assumed(s, cx - 30, y_gate - 14, 7, 28, rx=1)
    _assumed(s, cx + 23, y_gate - 14, 7, 28, rx=1)
    _assumed(s, cx - 28, y_filter - 11, 56, 22)
    s.rich(cx, y_filter + 5, "ΔE", anchor="middle", color="ink")
    s.ellipse(cx, y_lens, 30, 7, fill="surface", stroke="ink2", sw=1.3, dash=GHOST_DASH)
    s.rect(cx - 32, y_wafer, 64, 6, "resist", sw=0.8, dash=GHOST_DASH)
    s.rect(cx - 32, y_wafer + 6, 64, 9, "substrate", sw=0)
    for y, name, sub in (
        (y_gate + 22, "gate (blanker)", "the click opens it"),
        (y_filter + 1, "energy filter", "passes the partner electron"),
        (y_lens - 1, "demagnifying lens" if broad else "probe-forming lens",
         "emitter plane to resist, 1/D" if broad else "probe size = address blur"),
    ):
        s.rich(lx, y, name, color="ink")
        s.rich(lx, y + 17, sub)
    s.rich(lx, y_wafer + 12, "resist", color="ink")
    if not broad:
        s.line(cx - 26, y_wafer + 25, cx + 26, y_wafer + 25, "ink2", 1.3, arrow="both")
        s.rich(lx, y_wafer + 29.5, "scan", color="ink")
    s.para(x, 516, note, w, lead=17)
    s.para(x, 516 + 3 * 17 + 4, dose, w, lead=17, color="ink")


def draw_ghost(theme: str) -> str:
    s = K.Svg(W, 652, theme, "Three heralded electron writers: mask and bucket detector, addressed, scanned probe",
              GHOST_ALT, generator=GENERATOR, pad=2)
    y = 230.0
    s.rect(0, y, W, 494 - y, fill=s.tint("ink", 0.035), stroke="none")
    s.line(0, y, W, y, "ink2", 1.1, dash=GHOST_DASH)
    for i, x in enumerate((0.0, 275.0, 550.0)):
        _panel_ghost(s, x, 250.0, i)
    s.rich(77, y + 20, "**Assumed:** never")
    s.rich(77, y + 37, "built as a writer")
    s.para(0, 626, GHOST_FOOTER, W, lead=17)
    return s.render()


GHOST_ALT = ("Three electron columns: a beam crosses an emitter; the photon born there reaches a detector whose click "
             "opens a gate for the partner electron, which passes an energy filter and a lens to the resist. Photon arms: "
             "mask and bucket detector; camera and quota; chip and fibre. Gate, filter, lens: assumed.")
GHOST_TRAILER = "<em>Schematic, not to scale; dashed parts are assumed and no such writer exists.</em>"
GHOST_CAPTION = (
    "<strong>Three photon arms, three ways a heralded electron could write.</strong> Each detected photon, the herald, would "
    "open a gate for its partner electron. Behind a mask (a) only the field's total would be counted, leaving each pixel its "
    "Poisson noise; a camera (b) or scanned probe (c) would count pixel by pixel. The experiments only detected such pairs in "
    "coincidence and imaged with them. "
    + GHOST_TRAILER
)


# ---------------------------------------------------------------------------
# Registration, generation, check
# ---------------------------------------------------------------------------

DRAWERS = {
    "thinfilm-layer-stack": draw_thinfilm,
    "resist-chain-schematic": draw_resist_chain,
    "grayscale-mechanism": draw_grayscale,
    "interference-beam-geometry": draw_interference,
    "talbot-schemes": draw_talbot,
    "liga-geometry": draw_liga,
    "ghost-writer-schemes": draw_ghost,
}

#: The no-badge trailer every caption ends with; a schematic of something that was never built says so there.
TRAILERS = {"ghost-writer-schemes": GHOST_TRAILER}


def _gen(name: str):
    def gen() -> list[Path]:
        return K.write_pair(name, DRAWERS[name], OUT)

    gen.__name__ = f"gen_{name.replace('-', '_')}"
    return gen


def _spec(name: str, alt: str, caption: str, pages: tuple[str, ...], hero_on: tuple[str, ...] = ()) -> registry.AssetSpec:
    return registry.AssetSpec(
        name=name, kind="schematic", group="diagrams", subdir="diagrams", fmt="svg",
        alt=alt, caption=caption, pages=pages, hero_on=hero_on,
        generator=_gen(name), platform_independent=True,
    )


SPECS = [
    _spec("thinfilm-layer-stack", THINFILM_ALT, THINFILM_CAPTION, ("processes/thin-film.md",), ("processes/thin-film.md",)),
    _spec("resist-chain-schematic", RESIST_ALT, RESIST_CAPTION, ("processes/resist-models.md",), ("processes/resist-models.md",)),
    _spec("grayscale-mechanism", GRAYSCALE_ALT, GRAYSCALE_CAPTION, ("processes/grayscale.md",), ("processes/grayscale.md",)),
    _spec("interference-beam-geometry", INTERFERENCE_ALT, INTERFERENCE_CAPTION, ("processes/interference-volumetric.md",),
          ("processes/interference-volumetric.md",)),
    _spec("talbot-schemes", TALBOT_ALT, TALBOT_CAPTION, ("processes/talbot.md",), ("processes/talbot.md",)),
    _spec("liga-geometry", LIGA_ALT, LIGA_CAPTION, ("processes/liga-deep-xray.md", "future/beyond-euv.md"),
          ("processes/liga-deep-xray.md",)),
    _spec("ghost-writer-schemes", GHOST_ALT, GHOST_CAPTION, ("processes/ghost-lithography.md", "future/quantum-and-exotic.md"),
          ("processes/ghost-lithography.md",)),
]
for _s in SPECS:
    registry.register(_s, module=MODULE)


def check() -> tuple[list[str], list[str]]:
    """What the plates draw, re-derived: refraction, the lattices, the Talbot planes, the grayscale chain, the hardening."""
    errors: list[str] = []
    warnings: list[str] = []

    def need(ok: bool, name: str, what: str) -> None:
        if not ok:
            errors.append(f"{name}: {what}")

    name = "interference-beam-geometry"
    for which, th in enumerate(THETA_AIR):
        tm = snell_med(th)
        need(abs(projected(th, 0.0)[0] - N_RESIST * projected(tm, 0.0)[0]) < 1e-12, name, f"k_⊥ is not conserved at {th}°")
        need(abs(projected(tm, 120.0)[0] - projected(tm, 240.0)[0]) < 1e-12, name, "beams 2 and 3 must coincide in projection")
        for step in lattice(which):
            for r in ((0.11, 0.23, 0.31), (0.57, -0.36, 0.80)):
                moved = tuple(p + q for p, q in zip(r, step))
                need(abs(_intensity(which, r) - _intensity(which, moved)) < 1e-9, name,
                     f"panel {'abc'[which]}: {step} is not a period of the pattern")
    name = "talbot-schemes"
    for x in (0.03, 0.17, 0.41):
        at = talbot_intensity
        need(abs(at(x, 0.0) - at(x, 1.0)) < 1e-9, name, "no self-image at z_T")
        need(abs(at(x, 0.0) - at(x + 0.5, 0.5)) < 1e-9, name, "the image at z_T/2 is not the shifted one")
        need(abs(at(x, 0.25) - at(x + 0.5, 0.25)) < 1e-9, name, "the period at z_T/4 is not halved")
        scan = [sum(at(u, k / 64) for k in range(64)) / 64 for u in (x, x + 0.5)]
        need(abs(scan[0] - scan[1]) < 1e-9, name, "the scanned image has not half the period")
        far = [talbot_intensity(u, 1 / TALBOT_BAND, TALBOT_BAND) for u in (x, x + 0.5)]
        need(abs(far[0] - far[1]) < 0.03, name, "the achromatic image is not stationary at z_A")
    name = "grayscale-mechanism"
    for u in (0.0, 0.25, 0.7):
        need(abs(contrast(GRAY_DOSE * blaze_transmittance(u)) - u) < 1e-12, name, "the mask does not invert the contrast curve")
    ramp = [blaze_transmittance((i + 0.5) / 60) for i in range(60)]
    need(abs(sum(_imaged(ramp)) - sum(ramp)) < 1e-9, name, "the optics must keep the mean dose")
    name = "liga-geometry"
    need(abs(bend_g1(1.0) - 0.6514) < 2e-3, name, f"G₁(1) = {bend_g1(1.0):.4f}, expected 0.651")
    mean = []
    for station in range(3):
        es = [0.05 * 1.1 ** k for k in range(56)]
        flux = [liga_spectrum(e, station) for e in es]
        mean.append(sum(e * f for e, f in zip(es, flux)) / sum(flux))
    need(mean[0] < mean[1] < mean[2], name, "the beam must harden from station to station")
    need(liga_dose(0.5, 1) < liga_dose(0.5, 2) < 1.0, name, "the hardened beam's dose must fall more slowly")
    for spec in SPECS:
        trailer = TRAILERS.get(spec.name, TRAILER)
        if not trailer.startswith(TRAILER[: -len(".</em>")]):
            errors.append(f"{spec.name}: its trailer must open with 'Schematic, not to scale'")
        if not spec.caption.rstrip().endswith(trailer):
            errors.append(f"{spec.name}: caption must end with the no-badge trailer {trailer!r}")
        if any(g in spec.caption or g in spec.alt for g in ("✅", "🔶", "🧪", "🗺")):
            errors.append(f"{spec.name}: a schematic carries no grade glyph")
        if len(spec.alt) > 300:
            errors.append(f"{spec.name}: alt is {len(spec.alt)} characters (≤ 300)")
    return errors, warnings


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if "--check" in argv:
        e, w = check()
        for x in w:
            print("warning:", x)
        for x in e:
            print("error:", x)
        print(f"process schematics check: {len(e)} error(s), {len(w)} warning(s)")
        return 1 if e else 0
    only = [a for a in argv if not a.startswith("--")]
    for spec in SPECS:
        if only and not any(o in spec.name for o in only):
            continue
        for p in spec.generator():
            print(f"wrote {registry.rel_to_repo(p)} ({p.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
