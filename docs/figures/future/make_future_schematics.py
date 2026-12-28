#!/usr/bin/env python3
"""SVG schematics for "The Future" section (docs/future/) — svgkit and ``plate`` only, standard library.

Every drawing is an :class:`registry.AssetSpec` (``kind="schematic"`` or ``"strip"``),
written as a light/dark pair into ``docs/assets/images/future/`` through
``svgkit.write_pair``, with ``<title>`` + ``<desc>`` = the alt, no ``<a>``, no SMIL.
Platform independent: the nightly regenerates and diffs them byte for byte.

Colour says what a thing is: cyan is EUV light, red the infrared lasers, ink the electrons; amber marks the one
thing a drawing is about.

* ``anamorphic-why``   — incident / reflected cones at an EUV mask for 0.33 NA · 4×, 0.55 NA · 4×
  (overlap) and 0.55 NA · 8× in scan; half-angles ``asin(NA/M)`` are computed, every angle is
  drawn ``ANGLE_GAIN`` × larger, the 6° chief-ray angle is illustrative.
* ``ssmb-concept``     — the steady-state-microbunching storage ring.
* ``erl-fel-loop``     — the energy-recovery-linac FEL loop.
* ``ics-collision``    — inverse Compton scattering, head-on, before / after.
* ``five-limits`` (strip + narrow twin) — the five constraints of ``future/index.md``, each with a
  small drawing and its equation as text; the page carries the link row under it.
* ``field-size``       — mask and wafer field to scale: 26 × 33 mm at 4×, the 26 × 16.5 mm anamorphic
  half field, the 6 × 12-inch mask restoring 26 × 33.
* ``choosing-a-method`` (+ narrow twin) — the decision tree of ``future/alternative-patterning.md``: what has to be
  patterned, and the methods that do it.

    python docs/figures/future/make_future_schematics.py            # write every pair
    python docs/figures/future/make_future_schematics.py --check    # the geometry asserts
    python docs/figures/future/make_future_schematics.py five-limits field-size   # a subset
"""

from __future__ import annotations

import math
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import plate as P  # noqa: E402
import registry  # noqa: E402
import svgkit as K  # noqa: E402

OUT = registry.IMAGES / "future"
GENERATOR = "docs/figures/future/make_future_schematics.py"
EUV = "brand:cyan700"  #: extreme-ultraviolet light, lifted on the dark card by svgkit
LASER = "red"  #: the infrared lasers (≈ 1 µm) that drive the accelerator sources
BEAM = "ink2"  #: electrons


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def undulator(s: K.Svg, x: float, y: float, w: float, poles: int, gap: float = 24.0, h: float = 14.0) -> None:
    """Magnets above and below a beam axis at height ``y``: the poles alternate along the beam and across the gap."""
    pw = w / poles
    for i in range(poles):
        for below in (0, 1):
            s.rect(x + i * pw + 0.75, y + gap / 2 if below else y - gap / 2 - h, pw - 1.5, h,
                   fill=s.tint("ink2", 0.28 if (i + below) % 2 else 0.80), rx=1)


def wave(s: K.Svg, x1: float, x2: float, y: float, amp: float, wl: float, color: str, sw: float = 1.8, half: float | None = None,
         **kw) -> None:
    """A sine about the height ``y``; with ``half`` a light pulse, its envelope a Gaussian that ends ``half`` units from the middle."""
    n = max(24, int(abs(x2 - x1) / 1.6))
    xm = (x1 + x2) / 2
    pts = []
    for i in range(n + 1):
        x = x1 + (x2 - x1) * i / n
        env = math.exp(-(((x - xm) / (0.46 * half)) ** 2)) if half else 1.0
        pts.append((x, y - amp * env * math.sin(2 * math.pi * (x - x1) / wl)))
    s.polyline(pts, color, sw, **kw)


def machine(s: K.Svg, x: float, y: float, w: float, h: float, label: str = "", rx: float = 4) -> None:
    """A part of the accelerator that is only named, not explained: a neutral block."""
    s.rect(x, y, w, h, fill=s.tint("ink2", 0.12), stroke="ink2", sw=1.2, rx=rx)
    if label:
        s.text(x + w / 2, y + h / 2 + 5.5, label, size=P.NOTE)


def light_cone(s: K.Svg, x1: float, x2: float, y: float, half: float) -> None:
    """EUV light that spreads from the axis at ``x1`` to ``half`` units either side of it at ``x2``, on the left, and fades there."""
    fill = s.gradient_h("euv", [(0.0, s.c("surface")), (0.25, s.tint(EUV, 0.34)), (1.0, s.tint(EUV, 0.34))])
    s.path(f"M{K.fmt(x1)},{K.fmt(y)} L{K.fmt(x2)},{K.fmt(y - half)} V{K.fmt(y + half)} Z", fill=fill, stroke="none")


# ---------------------------------------------------------------------------
# 1. Why High-NA is anamorphic
# ---------------------------------------------------------------------------
ANGLE_GAIN = 3.0
#: Illumination (chief-ray) angle at the reticle: ~6° is the commonly quoted value for 0.33 NA
#: tools (SemiEngineering 2021; Levinson, JJAP 61, SD0803 (2022)). Illustrative in every panel.
CRA_DEG = 6.0
PANELS_ANAMORPHIC = [
    ("NA 0.33, 4×", "the NXE scanners", 0.33, 4.0, "The cones stay apart."),
    ("NA 0.55, 4×", "not built", 0.55, 4.0, "The cones overlap: the mask\nwould shadow its own light path."),
    ("NA 0.55, 8× along the scan", "the EXE scanners", 0.55, 8.0, "The cones are apart again."),
]


def half_angle_deg(na: float, mag: float) -> float:
    return math.degrees(math.asin(na / mag))


ANAMORPHIC_ALT = ("Incident and reflected light cones at an EUV mask in three panels: separate at NA 0.33 and 4x (mask-side "
                  "half-angle 4.7 degrees), overlapping around the normal at NA 0.55 and 4x (7.9 degrees), separate again with "
                  "8x in the scan direction (3.9 degrees); angles drawn three times larger than real.")
ANAMORPHIC_CAPTION = ("<strong>Why High-NA optics are anamorphic.</strong> The mask-side half-angles asin(NA/M) are computed — "
                      "4.7° (0.33 NA, 4×), 7.9° (0.55 NA, 4×), 3.9° (0.55 NA, 8× in scan); every panel uses the same "
                      "illustrative 6° chief-ray angle and every angle is drawn 3× larger than real. "
                      "<em>Schematic, not to scale.</em>")


def draw_anamorphic(theme: str) -> str:
    s = K.Svg(P.W, 450, theme, "Why High-NA EUV optics are anamorphic", ANAMORPHIC_ALT, generator=GENERATOR)
    ym, r = 328, 200  # the mask surface; the length of the cones
    for i, ((x0, w), (title, note, na, mag, verdict)) in enumerate(zip(P.columns(3), PANELS_ANAMORPHIC)):
        P.heading(s, x0, P.TOP, title, note, w=w)
        cx, alpha = x0 + w / 2, half_angle_deg(na, mag)

        def at(deg: float, dist: float) -> tuple[float, float]:
            """The point ``dist`` units from the spot on the mask, ``deg`` from its normal in the exaggerated scale."""
            t = math.radians(ANGLE_GAIN * deg)
            return cx + dist * math.sin(t), ym - dist * math.cos(t)

        def cone(a: float, b: float) -> str:
            (xa, ya), (xb, yb) = at(a, r), at(b, r)
            return f"M{K.fmt(cx)},{ym} L{K.fmt(xa)},{K.fmt(ya)} A{r},{r} 0 0 1 {K.fmt(xb)},{K.fmt(yb)} Z"

        for side in (-1, 1):
            s.path(cone(side * CRA_DEG - alpha, side * CRA_DEG + alpha), fill=s.tint(EUV, 0.18), stroke=EUV, sw=1.3)
        if alpha > CRA_DEG:
            s.path(cone(CRA_DEG - alpha, alpha - CRA_DEG), fill=s.tint("accent", 0.5), stroke="accent", sw=1.6)
        s.line(cx, ym, *at(0, r + 30), "muted", 1.1, dash="5 4")
        s.line(*at(-CRA_DEG, r), *at(-CRA_DEG, 4), EUV, 2.0, arrow="end")
        s.line(cx, ym, *at(CRA_DEG, r), EUV, 2.0, arrow="end")
        for a, b, label in ((0, CRA_DEG, f"{CRA_DEG:g}°"), (CRA_DEG, CRA_DEG + alpha, f"{alpha:.1f}°")):
            s.arc(cx, ym, r + 11, 90 - ANGLE_GAIN * a, 90 - ANGLE_GAIN * b, arrow="both")
            tx, ty = at((a + b) / 2, r + 29)
            s.text(tx, ty + 5, label, size=P.BODY if a else P.NOTE, color="ink" if a else "ink2", weight=600 if a else 400)
        for k in range(5):  # the multilayer
            s.rect(cx - 112, ym + 4 * k, 224, 4, "mirror" if k % 2 == 0 else "substrate", sw=0.6)
        if i == 0:
            P.block(s, x0, ym - 62, "from the\nilluminator")
            P.block(s, x0 + w, ym - 62, "to the\noptics", anchor="end")
            s.text(cx - 8, ym - r - 18, "mask normal", size=P.NOTE, anchor="end", color="muted")
            s.text(cx, ym + 41, "multilayer mask", size=P.NOTE, color="muted")
        P.block(s, x0, ym + 76, verdict, size=P.BODY, color="ink")
    P.block(s, P.X0, ym + 134, "The angles are drawn three times larger than they are.", color="muted")
    s.h = ym + 144
    return s.render()


# ---------------------------------------------------------------------------
# 2. SSMB storage ring concept
# ---------------------------------------------------------------------------
SSMB_ALT = ("A phase-locked laser co-propagates with the electrons through a modulator undulator and imprints an energy "
            "modulation; the ring lattice turns it into microbunches at a radiator undulator that emits coherent EUV at a laser "
            "harmonic on every turn; inset: microbunches spaced by the laser wavelength.")
SSMB_CAPTION = ("<strong>The SSMB concept.</strong> A phase-locked laser imprints an energy modulation in the modulator, the "
                "ring lattice turns it into microbunches at the radiator and re-forms them on every turn, so the beam "
                "radiates coherently at a laser harmonic (coherent power ∝ N²|bₙ|²). <em>Schematic, not to scale.</em>")


def draw_ssmb(theme: str) -> str:
    s = K.Svg(P.W, 470, theme, "Steady-state microbunching (SSMB) storage-ring concept", SSMB_ALT, generator=GENERATOR)
    xl, xr, yt, yb, r = 300, 934, 84, 384, 104  # the ring; the beam runs anticlockwise
    ux, uw = 513, 208  # both undulators, centred on the straights
    ue, cx = ux + uw, ux + uw / 2
    # light under the beam: the laser joins the lower straight, the EUV leaves the upper one, both along the electrons' path
    infrared = s.gradient_h("ir", [(0.0, s.tint(LASER, 0.26)), (0.85, s.tint(LASER, 0.26)), (1.0, s.c("surface"))])
    s.rect(P.X0 + 90, yb - 6, xr - r - P.X0 - 90, 12, fill=infrared)
    light_cone(s, ue, P.X0 + 10, yt, 12)
    s.line(P.X0 + 90, yb, xl + r - 40, yb, LASER, 2.0, arrow="end")
    s.line(xl + r - 40, yt, P.X0, yt, EUV, 2.2, arrow="end")
    s.path(f"M{xl + r},{yb} H{xr - r} A{r},{r} 0 0 0 {xr},{yb - r} V{yt + r} A{r},{r} 0 0 0 {xr - r},{yt} H{xl + r} "
           f"A{r},{r} 0 0 0 {xl},{yt + r} V{yb - r} A{r},{r} 0 0 0 {xl + r},{yb} Z", stroke=BEAM, sw=2.4)
    for xa, ya, dx, dy in ((ue + 62, yb, 18, 0), (ux - 62, yt, -18, 0), (xr, yt + r + 58, 0, -18)):
        s.line(xa, ya, xa + dx, ya + dy, BEAM, 2.4, arrow="end")
    undulator(s, ux, yt, uw, 16)
    undulator(s, ux, yb, uw, 16)
    s.rect(xl - 13, (yt + yb) / 2 - 22, 26, 44, fill="surface", stroke="none")
    machine(s, xl - 13, (yt + yb) / 2 - 22, 26, 44, rx=6)
    s.rect(P.X0, yb - 20, 92, 40, fill=s.tint(LASER, 0.16), stroke=LASER, sw=1.3, rx=4)
    s.text(P.X0 + 46, yb + 5.5, "laser", size=P.BODY)
    s.text(cx, yt - 38, "radiator", size=P.BODY, weight=600)
    s.text(cx, yb + 52, "modulator", size=P.BODY, weight=600)
    s.text(xl + 24, (yt + yb) / 2 + 5, "RF cavity", size=P.NOTE, anchor="start", color="ink2")
    s.text(P.X0, yt + 38, "coherent EUV", size=P.BODY, anchor="start", weight=600)
    P.block(s, P.X0, yt + 60, "at a harmonic of the laser\n(simulator preset:\n1053 nm / 78 = 13.5 nm)")
    P.block(s, P.X0, yb - 56, "phase-locked, ≈ 1 µm:\nimprints an energy modulation")
    s.text(xr - 18, 202, "ring lattice", size=P.BODY, anchor="end", weight=600)
    P.block(s, xr - 18, 224, "turns the modulation\ninto microbunches\nand undoes them before\nthe next turn", anchor="end")
    # the beam along its length at the two undulators, on one scale: a microbunch in every laser period
    wl, y_density, y_energy = uw / 4, 206, 306
    s.line(ux, y_density, ue, y_density, "axis", 1.0)
    s.polyline([(ux + wl * k / 40, y_density - 58 * math.exp(-(((k / 40) % 1.0 - 0.5) ** 2) / 0.0016)) for k in range(161)],
               "accent", 1.8, fill=s.tint("accent", 0.35))
    P.span(s, ux + 1.5 * wl, y_density + 18, ux + 2.5 * wl, y_density + 18)
    s.text(cx, y_density + 42, "laser wavelength", size=P.NOTE, color="ink2")
    s.line(ux, y_energy, ue, y_energy, "axis", 1.0)
    wave(s, ux, ue, y_energy, 18, wl, BEAM)
    P.block(s, ux - 14, y_density - 22, "density at\nthe radiator", anchor="end")
    P.block(s, ux - 14, y_energy - 5, "energy after\nthe modulator", anchor="end")
    s.h = yb + 62
    return s.render()


# ---------------------------------------------------------------------------
# 3. Energy-recovery-linac FEL loop
# ---------------------------------------------------------------------------
ERL_ALT = ("An injector feeds a superconducting linac through a merger; the accelerated beam is turned by an arc into a long "
           "undulator that emits EUV to the scanners, a return arc brings the spent beam back half an RF period late so the "
           "linac decelerates it and recovers its energy before a low-energy beam dump.")
ERL_CAPTION = ("<strong>Energy-recovery-linac FEL: accelerate, lase, then decelerate the same beam in the same cavities.</strong> "
               "The spent beam returns half an RF period late and hands its energy back before a low-energy dump, so the beam "
               "current — and the average FEL power — can far exceed what single-pass RF power would allow. "
               "<em>Schematic, not to scale.</em>")


def cavities(s: K.Svg, x: float, y: float, cells: int, cw: float, iris: float, belly: float) -> None:
    """A multi-cell accelerating cavity from the side: narrow irises between bellied cells."""
    c = 2 * belly - iris  # the control height that puts the crest of each quadratic at ``belly``
    top = " ".join(f"Q{K.fmt(x + (i + 0.5) * cw)},{K.fmt(y - c)} {K.fmt(x + (i + 1) * cw)},{K.fmt(y - iris)}" for i in range(cells))
    low = " ".join(f"Q{K.fmt(x + (i - 0.5) * cw)},{K.fmt(y + c)} {K.fmt(x + (i - 1) * cw)},{K.fmt(y + iris)}" for i in range(cells, 0, -1))
    s.path(f"M{K.fmt(x)},{K.fmt(y - iris)} {top} V{K.fmt(y + iris)} {low} Z", fill=s.tint("ink2", 0.12), stroke="ink2", sw=1.2)


def draw_erl(theme: str) -> str:
    s = K.Svg(P.W, 480, theme, "Energy-recovery linac (ERL) driven free-electron laser", ERL_ALT, generator=GENERATOR)
    yt, yb = 84, 364
    r = (yb - yt) / 2
    x1, x2 = 372, 716  # the straights; the beam runs anticlockwise
    cx = (x1 + x2) / 2
    ux, uw, lw = cx - 125, 250, 280
    fresh, spent = BEAM, "accent"
    light_cone(s, ux + uw, P.X0 + 10, yt, 13)
    s.line(x1 - 40, yt, P.X0, yt, EUV, 2.2, arrow="end")
    cavities(s, cx - lw / 2, yb, 8, lw / 8, 12, 30)
    # the fresh beam: injector, linac, right-hand arc, undulator
    s.path(f"M{P.X0 + 100},{yb + 66} C{x1 - 110},{yb + 66} {x1 - 80},{yb + 4} {x1 + 6},{yb + 4}", stroke=fresh, sw=1.6)
    s.path(f"M{x1 + 6},{yb + 4} H{x2} A{r + 2},{r + 2} 0 0 0 {x2},{yt} H{ux + uw / 2}", stroke=fresh, sw=2.4)
    # the spent beam: left-hand arc, the linac a second time, dump
    s.path(f"M{ux + uw / 2},{yt} H{x1} A{r - 2},{r - 2} 0 0 0 {x1},{yb - 4} H{x2 - 6}", stroke=spent, sw=2.4)
    s.path(f"M{x2 - 6},{yb - 4} C{x2 + 80},{yb - 4} {x2 + 104},{yb + 66} {P.X1 - 102},{yb + 66}", stroke=spent, sw=1.6, arrow="end")
    for x, y, dx, c in ((x2 - 6, yt, -18, fresh), (ux - 14, yt, -18, spent), (x1 + 2, yb - 4, 16, spent)):
        s.line(x, y, x + dx, y, c, 2.4, arrow="end")
    undulator(s, ux, yt, uw, 20)
    machine(s, P.X0, yb + 46, 100, 40, "injector")
    machine(s, P.X1 - 100, yb + 46, 100, 40, "beam dump")
    s.text(P.X1 - 50, yb + 106, "low energy", size=P.NOTE, color="ink2")
    s.text(x1 - 62, yb + 68, "merger", size=P.NOTE, color="ink2")
    s.text(cx, yt - 38, "undulator (FEL)", size=P.BODY, weight=600)
    s.text(cx, yb + 62, "superconducting linac", size=P.BODY, weight=600)
    P.block(s, P.X0, yt + 38, "EUV to one or\nseveral scanners")
    P.block(s, x1 - r + 20, yt + r - 4, "spent beam, half\nan RF period late")
    # the field in the cavities and where on it each beam rides
    wl, amp, x0, y0 = 168.0, 30, cx - 74, yt + r + 6
    s.line(x0, y0, x0 + 1.25 * wl, y0, "axis", 1.0)
    wave(s, x0, x0 + 1.25 * wl, y0, amp, wl, "muted", 1.6)
    P.mark(s, x0 + 0.25 * wl, y0 - amp, fresh, r=6)
    P.mark(s, x0 + 0.75 * wl, y0 + amp, spent, r=6)
    s.text(x0 + 0.25 * wl, y0 - amp - 16, "pass 1 gains energy", size=P.NOTE, color="ink2")
    s.text(x0 + 0.75 * wl, y0 + amp + 26, "pass 2 gives it back", size=P.NOTE, color="ink2")
    P.block(s, x0 + 1.25 * wl + 14, y0 - 5, "field in\nthe cavities", color="muted")
    s.h = yb + 116
    return s.render()


# ---------------------------------------------------------------------------
# 4. Inverse Compton scattering, head-on
# ---------------------------------------------------------------------------
ICS_LASER_NM = 1030.0
ICS_A0 = 0.1  # SourceConfig.ics_compact_euv_13nm5(): 13.5 nm target, 1030 nm laser, a0 = 0.1 (ics.rs)
ICS_TARGET_NM = 13.5
# γ and E_kin derived from the target wavelength exactly as the engine preset does: γ = 4.3783, E_kin = 1.7263 MeV
ICS_GAMMA = math.sqrt(ICS_LASER_NM * (1 + ICS_A0 ** 2 / 2) / (4 * ICS_TARGET_NM))
ICS_E_MEV = (ICS_GAMMA - 1.0) * 0.51099895
ICS_ALT = ("Inverse Compton scattering, before and after: an electron bunch meets a counter-propagating laser pulse; scattered "
           "photons leave in a forward cone of half-angle 1 over gamma, 4 gamma squared shorter in wavelength — 1030 nm on "
           "1.73 MeV electrons gives 13.5 nm in a 13 degree cone.")
ICS_CAPTION = ("<strong>Inverse Compton scattering, head-on.</strong> A 1030 nm laser on 1.73 MeV electrons (γ ≈ 4.4) gives "
               "13.5 nm on axis inside a cone of half-angle 1/γ ≈ 13°, and the wavelength changes across the cone. "
               "<em>Schematic, not to scale.</em>")


def ics_on_axis_nm(laser_nm: float = ICS_LASER_NM, gamma: float = ICS_GAMMA, a0: float = ICS_A0) -> float:
    return laser_nm * (1 + a0 * a0 / 2) / (4 * gamma * gamma)


def draw_ics(theme: str) -> str:
    s = K.Svg(P.W, 330, theme, "Inverse Compton scattering, head-on geometry", ICS_ALT, generator=GENERATOR)
    (xa, w), (xb, _) = P.columns(2, gap=40)
    P.heading(s, xa, P.TOP, "Before", w=w)
    P.heading(s, xb, P.TOP, "After", w=w)
    y = 138

    def bunch(cx: float, rx: float, ry: float) -> None:
        s.ellipse(cx, y, rx, ry, fill=s.tint(BEAM, 0.14), stroke=BEAM, sw=1.3)
        for k in range(1, 34):  # sunflower order: even, but not a grid
            q, t = math.sqrt(k / 34), k * 2.39996
            s.circle(cx + (rx - 6) * q * math.cos(t), y + (ry - 5) * q * math.sin(t), 1.6, fill=BEAM, stroke="none")

    bunch(xa + 62, 58, 24)
    s.line(xa + 134, y, xa + 184, y, BEAM, 2.2, arrow="end")
    s.circle(xa + w / 2, y, 3.5, fill="ink", stroke="none")
    s.text(xa + w / 2, y - 18, "interaction point", size=P.NOTE, color="muted")
    wave(s, xa + w - 124, xa + w, y, 28, 13, LASER, half=62)
    s.line(xa + w - 134, y, xa + w - 184, y, LASER, 2.2, arrow="end")
    s.text(xa, y + 60, "electron bunch", size=P.BODY, anchor="start", weight=600)
    s.text(xa, y + 82, f"{ICS_E_MEV:.2f} MeV, γ ≈ {ICS_GAMMA:.2f}", size=P.NOTE, anchor="start", color="ink2")
    s.text(xa + w, y + 60, "laser pulse", size=P.BODY, anchor="end", weight=600)
    s.rich(xa + w, y + 82, f"λ_L = {ICS_LASER_NM:.0f} nm, a_0 = {ICS_A0:g}", size=P.NOTE, anchor="end")
    # after: the light leaves in a cone about the electrons' direction, its wavelength longest at the rim
    px, half = xb + 122, 1 / ICS_GAMMA
    length = xb + w - px
    for frac, tint in ((1.0, 0.13), (0.68, 0.24), (0.36, 0.38)):
        dx, dy = length * math.cos(half * frac), length * math.sin(half * frac)
        s.path(f"M{K.fmt(px)},{y} L{K.fmt(px + dx)},{K.fmt(y - dy)} A{K.fmt(length)},{K.fmt(length)} 0 0 1 {K.fmt(px + dx)},{K.fmt(y + dy)} Z",
               fill=s.tint(EUV, tint), stroke="none")
    for sign in (-1, 1):
        s.line(px, y, px + length * math.cos(half), y + sign * length * math.sin(half), EUV, 1.3)
    s.line(px, y, px + length - 2, y, EUV, 2.0, arrow="end")
    s.circle(px, y, 3.5, fill="ink", stroke="none")
    bunch(px + 150, 44, 15)
    wave(s, xb, xb + 100, y, 18, 13, LASER, 1.5, half=50, opacity=0.7)
    s.arc(px, y, 236, 0, math.degrees(half), arrow="both")
    s.text(px + 216, y - 64, f"1/γ ≈ {math.degrees(half):.0f}°", size=P.BODY, anchor="end", weight=600)
    s.text(xb, y + 60, "unscattered light", size=P.NOTE, anchor="start", color="ink2")
    s.text(px + 150, y + 82, "electrons, slightly slower", size=P.NOTE, color="ink2")
    s.leader(px + 150, y + 68, px + 150, y + 17, dot=False)
    P.rule(s, y + 112)
    s.rich(P.X0, y + 146, "λ_X ≈ λ_L (1 + a_0^2/2 + γ^2θ^2) / 4γ^2", size=19, color="ink", weight=600)
    s.text(xb, y + 145, f"{ics_on_axis_nm():.1f} nm on the axis, longer towards the rim of the cone", size=P.NOTE, anchor="start", color="ink2")
    s.h = y + 160
    return s.render()


# ---------------------------------------------------------------------------
# 5. The five limits
# ---------------------------------------------------------------------------
LIMITS = [
    ("Diffraction", "HP = k₁ λ / NA", "k₁ ≥ 0.25 per exposure"),
    ("Photons", "N ∝ λ³ / NA²", "at fixed dose and k₁"),
    ("Resist trade-off", "Z = HP³ · LER² · D", "pick two of three"),
    ("Electron blur", "σ ≈ 2 nm", "set by transport, not λ"),
    ("Throughput", "t = t₀ + D·A / P", "dose buys output"),
]
LIMITS_ALT = ("Five drawings over their equations: diffraction HP = k1 lambda over NA, k1 at least 0.25; photons per feature "
              "proportional to lambda cubed over NA squared; the resist trade-off Z = HP cubed times LER squared times dose; "
              "electron blur, about 2 nm; throughput t = t0 plus dose times area over power.")
LIMITS_CAPTION = ("<strong>Five constraints frame every page of this section.</strong> Diffraction (k₁ ≥ 0.25), photons per "
                  "feature ∝ λ³/NA², the resolution–roughness–dose trade-off Z = HP³·LER²·D, an electron blur of about 2 nm "
                  "that does not shrink with λ, and a throughput t = t₀ + D·A/P that dose buys. "
                  "<em>Closed form; not the engine.</em>")


def _limit_drawing(s: K.Svg, i: int, x: float, y: float, w: float, h: float, size: float) -> None:
    """The small drawing of limit ``i`` in the box (x, y, w, h); amber is the quantity that sets the limit."""
    if i == 0:  # two-beam fringes: a half-pitch is half a period
        n, per = 3, w / 3
        pts = [(x + w * k / 90, y + h - (h - 22) * (0.5 - 0.5 * math.cos(2 * math.pi * n * k / 90))) for k in range(91)]
        s.polyline([(x, y + h)] + pts + [(x + w, y + h)], "ink2", 1.5, fill=s.tint("ink2", 0.14))
        P.span(s, x + per / 2, y + 10, x + per, y + 10)
        s.text(x + per + 9, y + 15, "HP", size=size, anchor="start", color="ink2")
    elif i == 1:  # the same dose on a smaller feature: fewer photons
        rng = random.Random(4)
        for x0, a, n in ((x, h, 90), (x + h + 22, h * 0.5, 22)):
            s.rect(x0, y + h - a, a, a, fill="none", stroke="ink2", sw=1.3)
            pts = []
            while len(pts) < n:
                p = (rng.uniform(4, a - 4), rng.uniform(4, a - 4))
                if all((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 > 16 for q in pts):
                    pts.append(p)
            for px, py in pts:
                s.circle(x0 + px, y + h - py, 1.5, fill="accent", stroke="none")
    elif i == 2:  # three corners, of which two can be had
        cx = x + w / 2
        a, b, c = (cx, y + 20), (cx - 46, y + h - 6), (cx + 46, y + h - 6)
        s.polyline([a, b, c], "ink2", 1.5, close=True)
        for (px, py), hollow in ((a, False), (b, False), (c, True)):
            P.mark(s, px, py, s.c("accent") if hollow else s.c("ink2"), hollow=hollow, r=5.5)
        s.text(cx, y + 9, "resolution", size=size, color="ink2")
        s.text(cx - 58, y + h - 1, "LER", size=size, anchor="end", color="ink2")
        s.text(cx + 58, y + h - 1, "dose", size=size, anchor="start", color="ink2")
    elif i == 3:  # the spot an absorbed photon leaves
        cx, base = x + w / 2, y + h
        s.polyline([(cx + u, base - (h - 8) * math.exp(-((u / 26) ** 2) / 2)) for u in range(-80, 81, 2)], "accent", 1.8,
                   fill=s.tint("accent", 0.28))
        s.line(x, base, x + w, base, "axis", 1.0)
        s.line(cx, base, cx, y + 2, "ink2", 1.1, dash="4 3")
        ys = base - (h - 8) * math.exp(-0.5)
        P.span(s, cx, ys, cx + 26, ys)
        s.text(cx + 36, ys + 5, "σ", size=size, anchor="start", color="ink2")
    else:  # a wafer, field by field
        cx, cy, rad = x + h / 2, y + h / 2, h / 2
        s.circle(cx, cy, rad, fill=s.tint("ink2", 0.10), stroke="ink2", sw=1.3)
        fw, fh = 0.115 * h, 0.146 * h
        fields = [(c * fw, r * fh) for r in range(-3, 4) for c in range(-4, 5)
                  if math.hypot(abs(c) * fw + fw / 2, abs(r) * fh + fh / 2) < rad - 1.5]
        for k, (dx, dy) in enumerate(fields):
            s.rect(cx + dx - fw / 2 + 0.7, cy + dy - fh / 2 + 0.7, fw - 1.4, fh - 1.4,
                   fill=s.tint("accent", 0.75) if k < 0.6 * len(fields) else s.tint("ink2", 0.26))


def _equation(s: K.Svg, x: float, y: float, eq: str, size: float) -> None:
    """An equation in semibold. ``∝`` is drawn: the text fonts lack it, and the one that steps in sets it too small to read."""
    left, sign, right = eq.partition(" ∝ ")
    s.rich(x, y, left, size=size, color="ink", weight=600)
    if not sign:
        return
    xs, w, top, bottom = x + K.rich_width(left, size, 600) + 0.3 * size, 0.68 * size, y - 0.55 * size, y - 0.13 * size

    def at(u: float, y_: float) -> str:
        return f"{K.fmt(xs + u * w)},{K.fmt(y_)}"

    s.path(f"M{at(1, top)} C{at(0.55, top)} {at(0.5, bottom)} {at(0.22, bottom)} C{at(-0.07, bottom)} {at(-0.07, top)} {at(0.22, top)} "
           f"C{at(0.5, top)} {at(0.55, bottom)} {at(1, bottom)}", fill="none", stroke="ink", sw=0.11 * size)
    s.rich(xs + w + 0.3 * size, y, right, size=size, color="ink", weight=600)


def draw_limits(theme: str, narrow: bool = False) -> str:
    """Five columns; the phone twin sets them two across at phone sizes."""
    if narrow:
        W, cols, f_title, f_eq, f_note = P.NW, P.columns(2, gap=24, x0=P.NX0, x1=P.NX1), P.NHEAD, 21, P.NNOTE
        dy_draw, dh, dy_eq, step = 24, 74, 134, 218
    else:
        W, cols, f_title, f_eq, f_note = P.W, P.columns(5, gap=26), P.HEAD, 18, P.NOTE
        dy_draw, dh, dy_eq, step = 22, 68, 122, 0
    rows = math.ceil(len(LIMITS) / len(cols))
    s = K.Svg(W, (rows - 1) * step + P.TOP + dy_eq + 38, theme, "The five limits that frame the future of lithography", LIMITS_ALT, generator=GENERATOR)
    for i, (title, eq, note) in enumerate(LIMITS):
        row, col = divmod(i, len(cols))
        x, w = cols[col]
        y = P.TOP + row * step
        P.heading(s, x, y, title, size=f_title, w=w)
        _limit_drawing(s, i, x, y + dy_draw, w, dh, f_note if narrow else P.NOTE)
        _equation(s, x, y + dy_eq, eq, f_eq)
        s.rich(x, y + dy_eq + f_note * 1.5, note, size=f_note, color="ink2")
    return s.render()


# ---------------------------------------------------------------------------
# 6. Field size
# ---------------------------------------------------------------------------
FIELD_FULL_MM = (26.0, 33.0)
FIELD_HALF_MM = (26.0, 16.5)
INCH_MM = 25.4
FIELD_ALT = ("Masks and the wafer fields they print, to scale: a 6-inch mask gives 26 by 33 mm at 4x; at 8x along the scan it "
             "gives only 26 by 16.5 mm, so a larger die needs a second, stitched exposure; a 6 by 12-inch mask, announced for a "
             "2031 pilot line and production by 2033, restores 26 by 33 mm.")
FIELD_CAPTION = ("<strong>Half the field, then a new mask to get it back.</strong> A 6-inch mask exposes 26 × 33 mm at 4×, "
                 "anamorphic optics 26 × 16.5 mm (dies larger than a half field are stitched across a seam), and a 6 × 12-inch "
                 "mask restores 26 × 33 mm; 175 → ~125 wafers per hour with stitching is press-reported and TSMC's dates are "
                 "announced plans. <em>Reported values from the chapter's references, not simulated.</em>")
FIELD_PANELS = [  # title, note, mask length in inches, reduction along the scan, field length in mm, readiness
    ("0.33 NA: 4× both ways", "NXE with a 6-inch mask", 6, 4, FIELD_FULL_MM[1], "In production"),
    ("0.55 NA: 8× along the scan", "EXE with a 6-inch mask", 6, 8, FIELD_HALF_MM[1],
     "In production on selected layers;\nlarger dies are stitched from two"),
    ("0.55 NA with a larger mask", "EXE with a 6 × 12-inch mask", 12, 8, FIELD_FULL_MM[1],
     "Announced: pilot line in 2031,\nproduction by 2033 (TSMC)"),
]


def draw_field(theme: str) -> str:
    s = K.Svg(P.W, 480, theme, "High-NA field size: full field, anamorphic half field, 6 × 12-inch mask", FIELD_ALT,
              generator=GENERATOR)
    k = 0.90  # units per mm on the mask; the wafer is drawn four times larger, so an image reduced 4× keeps its size
    across, side = FIELD_FULL_MM[0] * 4 * k, 6 * INCH_MM * k
    y_mask, y_field = 78, 78 + side + 46
    for i, ((x0, w), (title, note, inches, mag, along, rung)) in enumerate(zip(P.columns(3), FIELD_PANELS)):
        P.heading(s, x0, P.TOP, title, note, w=w)
        pattern, field = along * mag * k, along * 4 * k
        px, py = x0 + (inches * INCH_MM * k - pattern) / 2, y_mask + (side - across) / 2
        s.rect(x0, y_mask, inches * INCH_MM * k, side, fill=s.tint("ink2", 0.10), stroke="ink2", sw=1.2)
        s.rect(px, py, pattern, across, "glass", sw=1.2)
        for a, b in ((px, px), (px + pattern, px + field)):
            s.line(a, py + across, b, y_field, "muted", 1.0, dash="4 3")
        s.text(px + (pattern + field) / 4, (y_mask + side + y_field) / 2 + 6, f"{mag}×", size=P.NOTE, color="ink2")
        half = along < FIELD_FULL_MM[1]
        if half:
            s.rect(px + field, y_field, field, across, fill="none", stroke="ink2", sw=1.2, dash="5 4")
            s.text(px + 1.5 * field, y_field + across / 2 + 5, "2nd", size=P.NOTE, color="ink2")
        s.rect(px, y_field, field, across, fill=s.tint("accent", 0.28) if half else s.tint("ink2", 0.14),
               stroke="accent" if half else "ink2", sw=1.3)
        s.text(px + field / 2, y_field + across / 2 + 5, "1st" if half else "one exposure", size=P.NOTE)
        s.dim_h(px, px + field, y_field + across + 18, f"{along:g} mm", above=False, size=P.NOTE)
        s.dim_v(px + FIELD_FULL_MM[1] * 4 * k + 16, y_field, y_field + across, f"{FIELD_FULL_MM[0]:g} mm", side="right", size=P.NOTE)
        if i == 0:
            s.line(px + 24, py + across / 2 + 14, px + pattern - 24, py + across / 2 + 14, "ink2", 1.3, arrow="both")
            s.text(px + pattern / 2, py + across / 2 - 4, "scan", size=P.NOTE)
            s.text(x0 + side + 14, y_mask + side / 2 + 5, "mask", size=P.NOTE, anchor="start", color="muted")
        P.block(s, x0, y_field + across + 78, f"{FIELD_FULL_MM[0]:g} × {along:g} mm per exposure", size=P.BODY, color="ink", weight=600)
        P.block(s, x0, y_field + across + 101, rung)
    y = y_field + across + 158
    P.block(s, P.X0, y, "The wafer fields are drawn at four times the scale of the masks.", color="muted")
    s.h = y + 10
    return s.render()


# ---------------------------------------------------------------------------
# 7. Choosing a method
# ---------------------------------------------------------------------------
#: What has to be patterned, examples, and the methods for it: when to take one (where there is a choice), its name, what it brings.
CHOICES = [
    ("Only periodic arrays", "gratings, dot and hole lattices", [
        ("", "Interference, Talbot, DTL", "no projection lens, very large depth of field"),
        ("on a printed guide", "Directed self-assembly", "density multiplication or line rectification"),
    ]),
    ("Arbitrary 2D layouts", "circuits", [
        ("many wafers, critical layers", "Projection", "EUV or ArF immersion, plus multipatterning"),
        ("memory-like layers, cost-driven", "Nanoimprint", "1× template, overlay by mechanics"),
        ("one of a kind: masks, prototypes", "Electron beam", "multi-beam for masks"),
        ("self-aligned additions", "Area-selective deposition", "the pattern already there is the mask"),
    ]),
    ("Free-form 3D objects", "microdevices, microfluidics", [
        ("", "Two-photon writing", "sub-diffraction voxels, slow"),
        ("", "Tomographic or xolographic printing", "fast, tens to hundreds of micrometres"),
    ]),
    ("Individual atoms or dopants", "quantum and dopant devices", [
        ("", "STM hydrogen-depassivation lithography", "one lattice site, one tip"),
    ]),
]
CHOICE_ALT = ("A decision tree from what has to be patterned to the method. Periodic arrays: interference, Talbot or DTL, or "
              "directed self-assembly. Arbitrary layouts: projection, nanoimprint, electron beam, area-selective deposition. "
              "3D objects: two-photon, tomographic or xolographic. Atoms: STM.")
CHOICE_CAPTION = ("<strong>The pattern picks the method; for circuits, the number of wafers does.</strong> Projection serves "
                  "many wafers, nanoimprint the layers where cost decides, electron beams single pieces; area-selective "
                  "deposition adds to what any of them printed. Periodic arrays, 3D objects and single atoms have methods of "
                  "their own. <em>Qualitative, from the text of this page; not simulated.</em>")


def _pattern(s: K.Svg, i: int, x: float, y: float, a: float) -> None:
    """What branch ``i`` patterns, as a small picture in a square of side ``a``."""
    on = s.tint("accent", 0.75)
    s.rect(x, y, a, a, fill=s.tint("ink2", 0.10), stroke="none")
    if i == 0:  # a grating beside a lattice of dots
        for k in range(4):
            s.rect(x + (0.08 + 0.11 * k) * a, y + 0.08 * a, 0.055 * a, 0.84 * a, fill=on, stroke="none")
        for row in range(7):
            for col in range(4):
                s.circle(x + (0.585 + 0.11 * col) * a, y + (0.11 + 0.13 * row) * a, 0.032 * a, fill=on, stroke="none")
    elif i == 1:  # a wiring layer
        for u, v, w, h in ((8, 8, 8, 50), (8, 50, 34, 8), (24, 8, 8, 34), (40, 8, 8, 24), (40, 24, 28, 8), (60, 8, 32, 8), (84, 8, 8, 40),
                           (50, 40, 42, 8), (50, 40, 8, 34), (8, 66, 34, 8), (34, 66, 8, 26), (8, 84, 18, 8), (50, 84, 42, 8), (66, 56, 8, 36), (84, 56, 8, 20)):
            s.rect(x + u / 100 * a, y + v / 100 * a, w / 100 * a, h / 100 * a, fill=on, stroke="none")
    elif i == 2:  # a vase, layer by layer
        n = 17
        for k in range(n):
            t = k / (n - 1)
            r = (0.27 + 0.11 * math.sin(2 * math.pi * (0.08 + 0.84 * t))) * a
            s.ellipse(x + a / 2, y + (0.80 - 0.62 * t) * a, r, 0.34 * r, fill=s.tint("accent", 0.35 + 0.45 * t), stroke=s.tint("ink2", 0.10), sw=0.9)
    else:  # one site of a lattice
        for row in range(6):
            for col in range(6):
                hit = (row, col) == (2, 3)
                s.circle(x + (0.10 + 0.16 * col) * a, y + (0.10 + 0.16 * row) * a, (0.075 if hit else 0.05) * a,
                         fill="accent" if hit else s.tint("ink2", 0.35), stroke="none")


def draw_choice(theme: str) -> str:
    """A row per branch: its pattern on the left, a line to each of its methods on the right."""
    s = K.Svg(P.W, 700, theme, "Choosing a method: what has to be patterned?", CHOICE_ALT, generator=GENERATOR)
    a, x_name, x_spine, x_method, pitch = 74, P.X0 + 94, 360, 620, 52
    P.heading(s, P.X0, P.TOP, "What has to be patterned?", w=P.X1 - P.X0)
    s.text(x_method, P.TOP, "Method", size=P.HEAD, anchor="start", weight=600)
    y = P.TOP + 14
    for i, (name, examples, methods) in enumerate(CHOICES):
        if i:
            P.rule(s, y)
        _pattern(s, i, P.X0, y + 16, a)
        ya = y + 34
        s.text(x_name, ya + 5.5, name, size=P.BODY, anchor="start", weight=600)
        s.text(x_name, ya + 26, examples, size=P.NOTE, anchor="start", color="ink2")
        s.line(x_name + 0.94 * K.text_width(name, P.BODY, 600) + 10, ya, x_method - 10, ya, "muted", 1.1)
        if len(methods) > 1:
            s.line(x_spine, ya, x_spine, ya + pitch * (len(methods) - 1), "muted", 1.1)
        for k, (when, method, brings) in enumerate(methods):
            yk = ya + pitch * k
            if k:
                s.line(x_spine, yk, x_method - 10, yk, "muted", 1.1)
            if when:
                s.text(x_spine + 12, yk - 7, when, size=P.NOTE, anchor="start", color="ink2")
            s.text(x_method, yk + 5.5, method, size=P.BODY, anchor="start", weight=600)
            s.text(x_method, yk + 26, brings, size=P.NOTE, anchor="start", color="ink2")
        y += max(a + 32, 34 + pitch * (len(methods) - 1) + 44)
    s.h = y - 6
    return s.render()


def draw_choice_narrow(theme: str) -> str:
    """The same tree for phones, on a narrower canvas for larger type: the methods hang under the picture of their pattern."""
    x0, x1, a = 4, 476, 72
    s = K.Svg(480, 1200, theme, "Choosing a method: what has to be patterned?", CHOICE_ALT, generator=GENERATOR)
    x, spine = x0 + a + 16, x0 + a / 2
    P.heading(s, x0, P.TOP, "What has to be patterned?", size=P.NHEAD, w=x1 - x0)
    y = P.TOP + 18
    for i, (name, examples, methods) in enumerate(CHOICES):
        if i:
            P.rule(s, y, x0, x1)
        _pattern(s, i, x0, y + 20, a)
        s.text(x, y + 50, name, size=P.NHEAD, anchor="start", weight=600)
        s.text(x, y + 77, examples, size=P.NNOTE, anchor="start", color="ink2")
        top = y = y + 20 + a
        for when, method, brings in methods:
            y += 38
            if when:
                s.text(x, y, when, size=P.NNOTE, anchor="start", color="ink2", italic=True)
                y += 26
            y_arm = y - 6
            s.line(spine, y_arm, x - 8, y_arm, "muted", 1.3)
            s.text(x, y, method, size=19, anchor="start", weight=600)
            y += 25
            s.text(x, y, brings, size=P.NNOTE, anchor="start", color="ink2")
        s.line(spine, top + 8, spine, y_arm, "muted", 1.3)
        y += 26
    s.h = y - 14
    return s.render()


# ---------------------------------------------------------------------------
# generators + registry
# ---------------------------------------------------------------------------


def gen_anamorphic() -> list[Path]:
    return K.write_pair("anamorphic-why", draw_anamorphic, OUT)


def gen_ssmb() -> list[Path]:
    return K.write_pair("ssmb-concept", draw_ssmb, OUT)


def gen_erl() -> list[Path]:
    return K.write_pair("erl-fel-loop", draw_erl, OUT)


def gen_ics() -> list[Path]:
    return K.write_pair("ics-collision", draw_ics, OUT)


def gen_limits() -> list[Path]:
    return K.write_pair("five-limits", draw_limits, OUT, narrow=lambda t: draw_limits(t, narrow=True))


def gen_field() -> list[Path]:
    return K.write_pair("field-size", draw_field, OUT)


def gen_choice() -> list[Path]:
    return K.write_pair("choosing-a-method", draw_choice, OUT, narrow=draw_choice_narrow)


def _spec(name, kind, alt, caption, pages, gen, **kw) -> registry.AssetSpec:
    return registry.AssetSpec(name=name, kind=kind, group="future", subdir="future", fmt="svg", alt=alt, caption=caption,
                              pages=pages, generator=gen, platform_independent=True, **kw)


registry.register(_spec("anamorphic-why", "schematic", ANAMORPHIC_ALT, ANAMORPHIC_CAPTION,
                        ("future/high-na-and-hyper-na.md",), gen_anamorphic), module="make_future_schematics.py")
registry.register(_spec("ssmb-concept", "schematic", SSMB_ALT, SSMB_CAPTION,
                        ("future/accelerator-light-sources.md", "sources/ssmb.md"), gen_ssmb), module="make_future_schematics.py")
registry.register(_spec("erl-fel-loop", "schematic", ERL_ALT, ERL_CAPTION,
                        ("future/accelerator-light-sources.md", "sources/xfel.md"), gen_erl), module="make_future_schematics.py")
registry.register(_spec("ics-collision", "schematic", ICS_ALT, ICS_CAPTION,
                        ("future/accelerator-light-sources.md", "sources/inverse-compton.md"), gen_ics), module="make_future_schematics.py")
registry.register(_spec("five-limits", "strip", LIMITS_ALT, LIMITS_CAPTION, ("future/index.md",), gen_limits, narrow=True),
                  module="make_future_schematics.py")
registry.register(_spec("field-size", "schematic", FIELD_ALT, FIELD_CAPTION, ("future/high-na-and-hyper-na.md",), gen_field),
                  module="make_future_schematics.py")
registry.register(_spec("choosing-a-method", "schematic", CHOICE_ALT, CHOICE_CAPTION, ("future/alternative-patterning.md",), gen_choice, narrow=True),
                  module="make_future_schematics.py")

GENERATORS = {
    "anamorphic-why": gen_anamorphic, "ssmb-concept": gen_ssmb, "erl-fel-loop": gen_erl, "ics-collision": gen_ics,
    "five-limits": gen_limits, "field-size": gen_field, "choosing-a-method": gen_choice,
}


def check() -> tuple[list[str], list[str]]:
    """Geometry asserts: the computed half-angles and the ICS example match the captions."""
    errors: list[str] = []
    warnings: list[str] = []
    want = {(0.33, 4.0): 4.7, (0.55, 4.0): 7.9, (0.55, 8.0): 3.9}
    for (na, mag), deg in want.items():
        got = round(half_angle_deg(na, mag), 1)
        if got != deg:
            errors.append(f"anamorphic-why: asin({na}/{mag:g}) = {got}°, caption says {deg}°")
    if abs(ics_on_axis_nm() - 13.5) > 0.2:
        errors.append(f"ics-collision: {ICS_LASER_NM} nm (1 + a0²/2) / 4γ² = {ics_on_axis_nm():.2f} nm, not 13.5")
    if f"{ICS_E_MEV:.2f}" != "1.73" or f"{ICS_E_MEV:.2f} MeV" not in ICS_CAPTION:
        errors.append(f"ics-collision: E_kin {ICS_E_MEV:.4f} MeV does not print as the caption's 1.73 MeV")
    if round(math.degrees(1 / ICS_GAMMA)) != 13:
        errors.append(f"ics-collision: 1/γ = {math.degrees(1 / ICS_GAMMA):.1f}°, caption says 13°")
    if FIELD_HALF_MM[1] * 2 != FIELD_FULL_MM[1]:
        errors.append("field-size: the half field is not half the full field")
    page = registry.DOCS / "future" / "index.md"
    if page.exists():
        text = page.read_text(encoding="utf-8")
        for needle in ("k_1 \\ge 0.25", "LER", "2 nm", "t_0 + D A"):
            if needle not in text:
                warnings.append(f"five-limits: future/index.md no longer states {needle!r}")
    return errors, warnings


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if "--check" in argv:
        e, w = check()
        for x in w:
            print("warning:", x)
        for x in e:
            print("error:", x)
        print(f"future schematics check: {len(e)} error(s), {len(w)} warning(s)")
        return 1 if e else 0
    only = [a for a in argv if not a.startswith("--")]
    for name, fn in GENERATORS.items():
        if only and name not in only:
            continue
        for p in fn():
            print(f"wrote {registry.rel_to_repo(p)} ({p.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
