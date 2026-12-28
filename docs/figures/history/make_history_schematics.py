#!/usr/bin/env python3
"""SVG schematics for the History section of the highuvlith site (docs/history/).

Run from the repository root (standard library, plus numpy for the ``printing-modes``
intensity profiles):

    python docs/figures/history/make_history_schematics.py            # every pair
    python docs/figures/history/make_history_schematics.py --only mirror-staircase

Every figure is written twice into ``docs/assets/images/history/`` (``<name>-light.svg``,
``<name>-dark.svg``; transparent background, ink from ``tokens.theme``) through
``svgkit.write_pair``, on the grid of ``plate.py``, and registered as an ``AssetSpec``. The
pupils of ``illumination-oai`` use the pupil grammar of ``svgkit`` so the same iconography
appears wherever a pupil is drawn.

All drawings but one are schematics and not to scale, and their captions say so;
``stepper-vs-scanner`` is geometry, drawn to scale from two field sizes. The only other
computed content is the set of 1-D scalar intensity profiles in ``printing-modes``
(Fresnel propagation across a gap for proximity printing, a partially coherent low-pass
image for projection) — the shape of each effect in arbitrary units, not measured data and
not an engine run. The ``mirror-staircase`` numbers are arithmetic on the cited 70 % and
64.1 % reflectances (0.70¹² = 1.4 %).
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIGURES = HERE.parent
for _p in (str(FIGURES), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import plate as P  # noqa: E402
import registry  # noqa: E402
import svgkit as K  # noqa: E402
import tokens  # noqa: E402

OUT = registry.IMAGES / "history"
GENERATOR = "docs/figures/history/make_history_schematics.py"
UV, EUV = "brand:violet600", "brand:cyan700"  #: ultraviolet and extreme-ultraviolet light, lifted on the dark card by svgkit


# ---------------------------------------------------------------------------------------
# Alt texts and captions
# ---------------------------------------------------------------------------------------

PRINTING_ALT = ("Three panels: contact printing with the mask on the resist, proximity printing with a gap g that "
                "blurs the edges, and projection printing through a lens onto a reduced image field; under each, the "
                "intensity reaching the resist against the mask pattern.")
PRINTING_CAPTION = ("<strong>Three ways to transfer a mask pattern.</strong> Contact copies sharply but damages mask "
                    "and wafer; a gap protects the mask and diffraction blurs edges over roughly √(λg); a lens images "
                    "the mask at R = k₁λ/NA and nothing touches the wafer. The profiles are a 1D scalar model in "
                    "arbitrary units (Fresnel propagation averaged over ±20 % of λg; a partially coherent band-limited "
                    "image). <em>Schematic, not to scale.</em>")

STEPPER_ALT = ("The same 28.3 mm lens circle three times, to scale. A stepper prints the 20 by 20 mm square inscribed in "
               "it. A scanner lights a slit 26 mm long and 11 mm high with its corners on the circle. Swept over 33 mm, "
               "the slit prints 26 by 33 mm, 2.1 times the area of the square.")
STEPPER_CAPTION = ("<strong>Scanning doubles the field of the same lens.</strong> A stepper's square has to fit in the "
                   "round image field of its lens: 20 × 20 mm, as in 1990, takes a circle of 28.3 mm. A slit in that "
                   "circle can be 26 mm long, and 33 mm of scan makes it the standard 26 × 33 mm field. "
                   "<em>Geometry to scale, not simulated.</em>")

THREE_WAYS_ALT = ("Three panels: the Micralign 1:1 scanning projection aligner with an Offner two-mirror relay, an arc "
                  "slit and a carriage moving mask and wafer together; a step-and-repeat stepper lighting a whole "
                  "reticle field; a step-and-scan system sweeping a slit while reticle and wafer scan oppositely.")
THREE_WAYS_CAPTION = ("<strong>Three ways to move the image.</strong> The Micralign scans mask and wafer together "
                      "through a 1:1 ring-field mirror relay; a stepper exposes a whole reduced field and steps; a "
                      "step-and-scan tool sweeps a slit while reticle and wafer scan at 4v and v. "
                      "<em>Schematic, not to scale.</em>")

IMMERSION_ALT = ("Two panels of the last lens element above a wafer: in air a steep ray is totally internally "
                 "reflected at the glass face because n sin theta cannot exceed 1, so NA stays below 1; with water "
                 "(n about 1.44 at 193 nm) in the gap the same ray reaches the wafer and NA = n sin theta can reach "
                 "about 1.35.")
IMMERSION_CAPTION = ("<strong>The immersion principle.</strong> Ray angles follow Snell's law with n ≈ 1.56 for the "
                     "fused-silica lens and 1.44 for water at 193 nm: the steep ray that air reflects back into the "
                     "glass, water lets through, and NA = n·sin θ reaches 1.35. <em>Schematic, not to scale.</em>")

EUV_PATH_ALT = ("Schematic EUV scanner: a CO2 laser hits tin droplets, an ellipsoidal collector focuses the 13.5 nm "
                "light to an intermediate focus, facet mirrors shape it onto a reflective mask at oblique incidence, "
                "and six projection mirrors demagnify the pattern four times onto the wafer, all in vacuum.")
EUV_PATH_CAPTION = ("<strong>An EUV scanner, schematically.</strong> Tin-plasma source and collector, faceted "
                    "illuminator, reflective mask at oblique incidence, six-mirror 4× projection optics and wafer, all "
                    "in vacuum; real tools differ in geometry and use more illuminator mirrors. "
                    "<em>Schematic, not to scale.</em>")
DROPLET_ALT = ("Five steps of an EUV source: a tin droplet about 25 micrometres across flies at 70 m/s; a weak laser "
               "pre-pulse hits it; it flattens into a thin disc; a powerful CO2 main pulse hits the disc; the plasma "
               "radiates 13.5 nm light, which the collector mirror sends towards the intermediate focus.")
DROPLET_CAPTION = ("<strong>Each tin droplet takes two laser pulses: a weak one flattens it, a powerful one makes it a "
                   "plasma.</strong> Highly charged tin ions then emit in the band around 13.5 nm that Mo/Si mirrors "
                   "reflect. Only the in-band light the collector catches reaches the intermediate focus, and every "
                   "later mirror takes its 30 % cut. <em>Schematic, not to scale.</em>")

MULTIPATTERNING_ALT = ("Top row, litho-etch-litho-etch: two exposures shifted by half a pitch print lines at pitch "
                       "P/2 that depend on overlay. Bottom row, self-aligned double patterning: mandrels at pitch P, a "
                       "conformal film, etch-back leaving sidewall spacers, mandrel removal and transfer at pitch P/2.")
MULTIPATTERNING_CAPTION = ("<strong>Pitch splitting.</strong> LELE needs two exposures and ties the result to their "
                           "overlay; SADP needs one exposure plus deposition and etch steps and is self-aligned, with "
                           "the spacer pitch set by mandrel width and film thickness. "
                           "<em>Model: Multiple patterning (LELE, SADP, SAQP) 🔶 (SADP geometric; LELE as two "
                           "thresholded exposures).</em>")

ILLUMINATION_ALT = ("Top: conventional, annular, dipole and quadrupole illumination shapes inside the projection "
                    "pupil. Bottom: for a dense grating, on-axis light passes only the zero order and images nothing; "
                    "a tilted pole puts the zero and one first order inside the pupil and they image the grating.")
ILLUMINATION_CAPTION = ("<strong>Why off-axis illumination helps.</strong> Every shape shown is an engine illumination "
                        "fill; order spacing is λ/pitch in pupil units, filled orders are transmitted, open ones blocked. "
                        "<em>Model: Illumination pupil fills ✅.</em>")

MIRROR_ALT = ("A staircase of twelve light bars shrinking by 30 percent at each multilayer reflection, from the "
              "collector through four illuminator mirrors, the mask and six projection mirrors, ending at 1.4 percent; "
              "grey bars beside them show the 64 percent La/B record falling to 0.5 percent.")
MIRROR_CAPTION = ("<strong>Twelve reflections at 70 %: 1.4 % of the light left.</strong> 70 % is the cited best case "
                  "and twelve is the count the EUV chapter and this staircase use; the Beyond-EUV reflectance chart "
                  "and the throughput model's chain count eleven, ten mirrors and the mask (the throughput model also "
                  "takes the mask at 0.65, a stated assumption); the grey bars are the 64.1 % La/B record "
                  "at 6.7 nm. <em>Model: EUV/BEUV multilayer mirrors ✅.</em>")

TWO_LANES_ALT = ("Two dated lanes: printing and photography from Senefelder's 1796 lithography through Niépce's 1827 "
                 "bitumen image to Poitevin's 1855 carbon process, and silicon from the 1955 oxide mask to the first "
                 "planar integrated circuit in 1960; below, the steps both lead to: coat, expose, develop, etch.")
TWO_LANES_CAPTION = ("<strong>Two lanes to the planar integrated circuit.</strong> Lithography the printing craft and "
                     "light-hardened coatings on one side; oxide masking, photoresist and the planar process on the "
                     "other, joined by the loop every chip layer still runs: coat · expose · develop · etch. Dates are as "
                     "cited on the page, with ranges where sources differ. "
                     "<em>Reported values from the chapter's references, not simulated.</em>")

CHANGED_ALT = ("A four-row before-and-after table for the move to 248 nm: light source from a mercury lamp to a "
               "KrF excimer laser, lens glass from BK7 and quartz to fused silica with calcium fluoride, resist from "
               "DNQ-novolac to chemically amplified, and masks from plain chrome to chrome with OPC and phase shift.")
CHANGED_CAPTION = ("<strong>What had to change at 248 nm.</strong> Leaving the mercury lamp meant a new source, a new "
                   "lens material, a new resist chemistry and, soon after, corrected masks: four qualitative rows, "
                   "each summarizing the paragraph it cites. <em>Schematic, not to scale.</em>")


# ---------------------------------------------------------------------------------------
# 1. Contact vs proximity vs projection printing
# ---------------------------------------------------------------------------------------

OPENINGS = (-60.0, 0.0, 60.0)  # mask openings (drawing units), 26 wide, 60 pitch
OPEN_W = 26.0


def printing_profiles() -> dict[str, tuple[list[float], list[float]]]:
    """1-D scalar intensity just above the resist for the three printing modes (numpy)."""
    import numpy as np  # noqa: PLC0415

    n, domain = 8192, 1600.0
    x = (np.arange(n) - n / 2) * (domain / n)
    u0 = np.zeros(n)
    for c in OPENINGS:
        u0[np.abs(x - c) <= OPEN_W / 2] = 1.0
    f = np.fft.fftfreq(n, d=domain / n)
    spec = np.fft.fft(u0)
    # Contact: the mask pattern itself, with a sub-pixel blur for drawing.
    k = np.exp(-0.5 * (x / 0.8) ** 2)
    contact = np.real(np.fft.ifft(np.fft.fft(u0) * np.fft.fft(np.fft.ifftshift(k / k.sum()))))
    # Proximity: paraxial Fresnel propagation over the gap, H(f) = exp(-iπλg f²), with √(λg) = 15 drawing
    # units (Fresnel number w²/(λg) ≈ 3), averaged over a ±20 % spread of λg as a broadband lamp would do.
    prox = np.zeros(n)
    spread = np.linspace(0.8, 1.2, 9) * 15.0**2
    for lam_g in spread:
        prox += np.abs(np.fft.ifft(spec * np.exp(-1j * np.pi * lam_g * f**2))) ** 2
    prox /= len(spread)
    # Projection: partially coherent 1-D image, pupil cutoff 1.25/pitch, σ 0.5 (21 tilted plane waves).
    fc = 1.25 / 60.0
    tilts = np.linspace(-0.5, 0.5, 21) * fc
    proj = np.zeros(n)
    for sh in tilts:
        proj += np.abs(np.fft.ifft(spec * (np.abs(f + sh) <= fc))) ** 2
    proj /= len(tilts)
    keep = np.abs(x) <= 100
    out = {}
    for name, arr in (("mask", u0), ("contact", contact), ("proximity", prox), ("projection", proj)):
        out[name] = ([float(v) for v in x[keep]], [round(float(v), 4) for v in arr[keep]])
    return out


def draw_mask(s: K.Svg, cx: float, y_bottom: float, half: float = 100) -> float:
    """A glass plate with chrome on its underside, the chrome ending at ``y_bottom``; returns the y of the plate's top."""
    glass_h, chrome_h = 24, 6
    s.rect(cx - half, y_bottom - chrome_h - glass_h, 2 * half, glass_h, "glass", sw=1.2)
    edges = [cx - half]
    for c in OPENINGS:
        edges += [cx + c - OPEN_W / 2, cx + c + OPEN_W / 2]
    edges.append(cx + half)
    for a, b in zip(edges[0::2], edges[1::2]):
        s.rect(a, y_bottom - chrome_h, b - a, chrome_h, "absorber", sw=0.8)
    return y_bottom - chrome_h - glass_h


def draw_printing_modes(theme: str) -> str:
    """Three panels on one wafer plane, the intensity at the resist lined up under each mask."""
    s = K.Svg(P.W, 420, theme, "Contact, proximity and projection printing", PRINTING_ALT, generator=GENERATOR)
    prof = printing_profiles()
    wafer, base = 246.0, 372.0
    panels = [("contact", "Contact printing", "the mask touches the resist"),
              ("proximity", "Proximity printing", "edges blur over about √(λg)"),
              ("projection", "Projection printing", "a lens images the mask, R = k₁λ/NA")]
    for (x0, w), (name, title, note) in zip(P.columns(3), panels):
        P.heading(s, x0, P.TOP, title, note, w=w)
        cx, xl = x0 + 100, x0 + 214
        y_mask = {"contact": wafer, "proximity": wafer - 34, "projection": 132.0}[name]
        top = y_mask - 30
        for i in range(5):
            s.line(cx - 84 + 42 * i, 72, cx - 84 + 42 * i, top - 5, UV, 1.8, arrow="end")
        if name == "projection":
            ly = 180
            s.polyline([(cx - 73, y_mask), (cx + 73, y_mask), (cx + 80, ly), (cx + 33, wafer), (cx - 33, wafer), (cx - 80, ly)],
                       "none", 0, fill=UV, close=True, opacity=0.14)
            s.path(f"M{cx - 92},{ly} Q{cx},{ly - 32} {cx + 92},{ly} Q{cx},{ly + 32} {cx - 92},{ly} Z", "glass", sw=1.2)
            s.text(xl, ly + 5, "lens", size=P.NOTE, anchor="start", color="ink2")
        draw_mask(s, cx, y_mask)
        s.rect(x0, wafer, 200, 12, "resist", sw=1.0)
        s.rect(x0, wafer + 12, 200, 22, "substrate", sw=1.0)
        if name == "projection":  # the image, reduced like the light cone
            for c in OPENINGS:
                s.line(cx + 0.45 * c - 4.5, wafer, cx + 0.45 * c + 4.5, wafer, UV, 3.5)
        if name == "proximity":
            s.line(xl - 5, y_mask + 1, xl - 5, wafer - 1, "ink2", 1.1, arrow="both")
            s.text(xl + 7, (y_mask + wafer) / 2 + 5, "gap g", size=P.NOTE, anchor="start", color="ink2")
        s.text(xl, y_mask - 13, "mask", size=P.NOTE, anchor="start", color="ink2")
        s.text(xl, wafer + 10, "resist", size=P.NOTE, anchor="start", color="ink2")
        s.text(xl, wafer + 29, "wafer", size=P.NOTE, anchor="start", color="ink2")
        s.line(x0, base, x0 + 200, base, "axis", 1.2)
        xi, ui = prof["mask"]
        s.polyline([(cx + x, base - 42 * u) for x, u in zip(xi[::4], ui[::4])], "muted", 1.2, dash="3 3")
        xp, up = prof[name]
        s.polyline([(cx + x, base - 42 * u) for x, u in zip(xp[::2], up[::2])], UV, 2.2)
    P.key(s, P.X0, base + 32, [("line", UV, "intensity at the resist, drawn at the scale of the mask"), ("dash", "muted", "mask pattern")])
    s.h = base + 42
    return s.render()


# ---------------------------------------------------------------------------------------
# 2. Ways to move the image: the Micralign, the stepper and the scanner
# ---------------------------------------------------------------------------------------


class Plane:
    """A horizontal plane in isometric view: ``u`` runs to the lower right, ``v`` (the scan axis) to the upper right."""

    def __init__(self, cx: float, cy: float):
        self.cx, self.cy = cx, cy

    def __call__(self, u: float, v: float) -> tuple[float, float]:
        return self.cx + 0.866 * (u + v), self.cy + 0.5 * (u - v)

    def quad(self, u0: float, u1: float, v0: float, v1: float) -> list[tuple[float, float]]:
        """Corners from the leftmost: left, bottom, right, top."""
        return [self(u0, v0), self(u1, v0), self(u1, v1), self(u0, v1)]


def _shift(p: tuple[float, float], dy: float) -> tuple[float, float]:
    return p[0], p[1] + dy


RETICLE = (46.0, 60.0)  #: half width across the slit and half length along the scan
WAFER_R = 92.0


def draw_exposure(s: K.Svg, cx: float, top: float, scanning: bool) -> dict[str, tuple[float, float]]:
    """Reticle, reduction lens and wafer in isometric view; returns anchor points for the labels.

    The stepper lights the whole reticle field and steps; the scanner lights a slit while the reticle runs along the scan
    axis four times faster than the wafer and, because the lens inverts the image, the other way.
    """
    a, b = RETICLE
    ret = Plane(cx, top + 34 + (a + b) / 2)
    y_lens = ret.cy + (a + b) / 2 + 26
    waf = Plane(cx, y_lens + 46 + 104)
    lit = (-6.0, 6.0) if scanning else (-b + 7, b - 7)

    # the wafer: its rim, its fields, the one being exposed
    r = WAFER_R
    rx, ry = 1.2247 * r, 0.7071 * r
    s.path(f"M{cx - rx:.1f},{waf.cy} A{rx:.1f},{ry:.1f} 0 0 0 {cx + rx:.1f},{waf.cy} v7 A{rx:.1f},{ry:.1f} 0 0 1 {cx - rx:.1f},{waf.cy + 7} Z",
           "substrate", sw=1.0)
    s.ellipse(cx, waf.cy, rx, ry, fill=s.fill("substrate"), stroke=s.stroke("substrate"), sw=1.2)
    fw, fh = (20.0, 26.0) if scanning else (24.0, 24.0)
    done = tokens.mix(s.c("ink"), s.fill("substrate"), 0.3)
    for j in range(-4, 5):
        for i in range(-5, 6):
            q = ((i - 0.5) * fw, (i + 0.5) * fw, (j - 0.5) * fh, (j + 0.5) * fh)
            if any(math.hypot(u, v) > r - 3 for u in q[:2] for v in q[2:]):
                continue
            s.polyline(waf.quad(*q), s.stroke("substrate"), 0.8, fill=done if j > 0 or (j == 0 and i < 0) else "none", close=True)
    field = waf.quad(-fw / 2, fw / 2, -fh / 2, fh / 2)
    spot = waf.quad(-fw / 2, fw / 2, -2.5, 2.5) if scanning else field

    # light: down on the reticle, through the lens, onto the field
    q = ret.quad(-a + 7, a - 7, *lit)
    y_in, y_out = y_lens, y_lens + 46
    s.polyline([_shift(q[0], 7), _shift(q[1], 7), _shift(q[2], 7), (cx + 50, y_in), (cx - 50, y_in)], "none", 0, fill=UV, close=True,
               opacity=0.16)
    s.polyline([(cx - 34, y_out), (cx + 34, y_out), spot[2], spot[1], spot[0]], "none", 0, fill=UV, close=True, opacity=0.2)
    s.polyline(spot, "none", 0, fill=UV, close=True, opacity=0.75)
    s.polyline(field, "accent", 2.2, close=True)

    # the lens barrel
    lx, le = 60, 19
    s.path(f"M{cx - lx},{y_in} A{lx},{le} 0 0 0 {cx + lx},{y_in} V{y_out} A{lx},{le} 0 0 1 {cx - lx},{y_out} Z", "glass", sw=1.2)
    s.ellipse(cx, y_in, lx, le, fill=tokens.mix(s.fill("glass"), s.c(UV), 0.75), stroke=s.stroke("glass"), sw=1.2)

    # the reticle: a glass slab, its lit part, its chrome
    left, bottom, right, topc = ret.quad(-a, a, -b, b)
    s.polyline([left, bottom, right, _shift(right, 7), _shift(bottom, 7), _shift(left, 7)], s.stroke("glass"), 1.0,
               fill=tokens.mix(s.fill("glass"), s.stroke("glass"), 0.7), close=True)
    s.polyline([left, bottom, right, topc], s.stroke("glass"), 1.0, fill=s.fill("glass"), close=True)
    s.polyline(q, "none", 0, fill=UV, close=True, opacity=0.6 if scanning else 0.38)
    for u, v0, v1 in ((-33, -46, 46), (-20, -46, 8), (-20, 20, 46), (-7, -46, 46), (6, -46, -18), (6, -6, 46), (19, -46, 46), (32, -46, 20)):
        s.polyline(ret.quad(u - 3, u + 3, v0, v1), "none", 0, fill=s.fill("absorber"), close=True)
    s.polyline([_shift(q[0], -34), _shift(q[3], -34), _shift(q[2], -34), q[2], q[1], q[0]], "none", 0, fill=UV, close=True, opacity=0.16)

    def arrow(m: Plane, u0: float, v0: float, u1: float, v1: float) -> None:
        (xa, ya), (xb, yb) = m(u0, v0), m(u1, v1)
        s.line(xa, ya, xb, yb, "accent", 2.4, arrow="end")

    if scanning:
        arrow(ret, a + 16, -48, a + 16, 48)
        arrow(waf, r + 15, 14, r + 15, -14)
    else:
        arrow(waf, fw * 0.62, 0, fw * 1.75, 0)
    return {"reticle": ret(a, b), "lens": (cx + lx, (y_in + y_out) / 2), "wafer": (cx + rx, waf.cy), "4v": ret(a + 16, 0),
            "v": waf(r + 15, 0), "bottom": (cx, waf.cy + ry + 7)}


def draw_micralign(s: K.Svg, x0: float, top: float) -> None:
    """The Micralign: a 1:1 Offner relay with mask and wafer on one carriage, drawn from the relay's own geometry.

    Both mirrors are spheres about the point where the axis meets the object plane. A ray parallel to the axis at height
    ``h`` leaves the concave primary towards the axis, meets the convex secondary there and returns symmetrically.
    """
    cx, plane, h, rp = x0 + 118, top + 66, 74.0, 205.0
    theta = math.asin(h / rp)
    rs = rp / (2 * math.cos(theta))  # where the reflected ray crosses the axis
    y_hit = plane + rp * math.cos(theta)

    def arc(radius: float, half: float) -> str:
        y = plane + math.sqrt(radius**2 - half**2)
        return f"M{cx - half:.1f},{y:.1f} A{radius:.1f},{radius:.1f} 0 0 0 {cx + half:.1f},{y:.1f}"

    # the light: lamp to mask, then the relay
    s.line(cx - h, top, cx - h, plane - 16, UV, 2.2, arrow="end")
    s.polyline([(cx - h, plane + 4), (cx - h, y_hit), (cx, plane + rs), (cx + h, y_hit), (cx + h, plane + 7)], UV, 2.2, arrow="end")
    # mask and wafer in one carriage
    for xa, xb in ((cx - 118, cx - h - 36), (cx - h + 36, cx + h - 36), (cx + h + 36, cx + 118)):
        s.rect(xa, plane - 9, xb - xa, 9, fill=s.tint("muted", 0.45), stroke="muted", sw=1.0)
    s.rect(cx - h - 36, plane - 12, 72, 11, "glass", sw=1.0)
    for k in range(5):
        if k != 2:  # the lit slit
            s.rect(cx - h - 33 + 14 * k, plane - 1, 9, 4, "absorber", sw=0)
    s.rect(cx + h - 36, plane - 12, 72, 11, "substrate", sw=1.0)
    s.rect(cx + h - 36, plane - 1, 72, 5, "resist", sw=0.8)
    s.line(cx - 28, plane - 26, cx + 28, plane - 26, "accent", 2.4, arrow="end")
    # the mirrors, their glass on the side away from the light
    for radius, half, off in ((rp, 112.0, 4.0), (rs, 24.0, -4.0)):
        s.path(arc(radius + off, half), fill="none", stroke=s.stroke("mirror"), sw=8.5, cap="butt")
        s.path(arc(radius + off, half), fill="none", stroke=s.fill("mirror"), sw=6, cap="butt")
    s.text(cx - h + 10, top + 12, "arc lamp", size=P.NOTE, anchor="start", color="ink2")
    s.text(cx - h + 9, plane + 24, "mask", size=P.NOTE, anchor="start", color="ink2")
    s.text(cx + h - 9, plane + 24, "wafer", size=P.NOTE, anchor="end", color="ink2")
    s.text(cx, plane + rs - 16, "convex secondary", size=P.NOTE, color="ink2", halo=True)
    s.text(cx, plane + rp + 28, "concave primary", size=P.NOTE, color="ink2")
    # what the lamp lights, seen from above
    ya = plane + rp + 58
    s.rect(cx - 118, ya, 72, 62, "glass", sw=1.0)
    s.path(f"M{cx - 110},{ya + 22} Q{cx - 82},{ya + 50} {cx - 54},{ya + 22}", fill="none", stroke=UV, sw=5, cap="butt")
    P.block(s, cx - 32, ya + 16, ["mask from above: the relay", "is sharp only in a thin ring,", "so the slit is an arc"])


def draw_three_ways(theme: str) -> str:
    s = K.Svg(P.W, 512, theme, "Three ways to move the image", THREE_WAYS_ALT, generator=GENERATOR)
    cols = P.columns(3, 42)
    texts = [("Micralign, 1:1 scanning", ["mask and wafer share one carriage", "and pass an arc-shaped slit"]),
             ("Stepper", ["one flash prints a whole field,", "then the wafer steps to the next"]),
             ("Scanner", ["a slit crosses the reticle, which", "scans at 4v while the wafer scans at v"])]
    for (x0, w), (title, note) in zip(cols, texts):
        P.heading(s, x0, P.TOP, title, note, w=w)
    draw_micralign(s, cols[0][0], 98)
    for (x0, _w), scanning in zip(cols[1:], (False, True)):
        at = draw_exposure(s, x0 + 114, 94, scanning)
        for name, key in (("reticle", "reticle"), ("4:1 lens" if scanning else "10:1 lens,\nlater 4:1", "lens"), ("wafer", "wafer")):
            P.block(s, at[key][0] + 9, at[key][1] + (-2 if key == "reticle" else 5), name)
        if scanning:
            for name in ("4v", "v"):
                s.text(at[name][0] + 8, at[name][1] + 15, name, size=P.NOTE, anchor="start", color="ink", weight=600)
        s.h = at["bottom"][1] + 12
    return s.render()


STEPPER_MM = 20.0  #: side of a 1990 stepper's square field
CIRCLE_MM = STEPPER_MM * math.sqrt(2)  #: the image field of the lens that prints it: the square's corners lie on the circle
SLIT_MM, SCAN_MM = 26.0, 33.0  #: the field of a scanner, along the slit and along the scan
SLIT_H_MM = math.sqrt(CIRCLE_MM**2 - SLIT_MM**2)  #: the highest slit of that length in the same circle
FIELD_STEPS = [  # heading, what it says, the result
    ("Stepper: a square", "the whole field is lit at once, so it has to fit in the lens circle", f"{STEPPER_MM**2:.0f} mm² in one flash"),
    ("Scanner: a slit", f"a slit in the same circle can be {100 * (SLIT_MM / STEPPER_MM - 1):.0f}\u00a0% longer than the square's side",
     "only the slit\nhas to be sharp"),
    ("Scanner: the whole field", "the stages sweep the field through the slit, as far as they travel", f"{SLIT_MM * SCAN_MM:.0f} mm² in one sweep"),
]


def draw_field_step(s: K.Svg, x: float, cy: float, y_dim: float, k: float, step: int, size: float) -> None:
    """The image field of the lens at ``k`` units per millimetre, its left edge at ``x``, and what is exposed in it; a width
    marked at ``y_dim``, labels of ``size``. The amber outline is the printed field."""
    r = CIRCLE_MM / 2 * k
    cx, half = x + r, SCAN_MM / 2 * k
    w, h = (STEPPER_MM, STEPPER_MM) if step == 0 else (SLIT_MM, SLIT_H_MM)
    xl, yt = cx - w / 2 * k, cy - h / 2 * k  # the lit part: its upper left corner
    s.circle(cx, cy, r, fill=s.fill("glass"), stroke=s.stroke("glass"), sw=1.2)
    if step == 2:
        s.rect(xl, cy - half, w * k, yt - cy + half, fill=s.tint(UV, 0.22), stroke="none")
    s.rect(xl, yt, w * k, h * k, fill=s.tint(UV, 0.45), stroke="none")
    if step == 2:
        s.rect(xl, cy - half, w * k, 2 * half, fill="none", stroke="accent", sw=2.2)
        s.line(cx, cy + 0.88 * half, cx, cy + 0.44 * half, "accent", 2.4, arrow="end")
        s.text(cx + 10, cy + 0.72 * half, "scan", size=size, anchor="start", color="ink2")
        s.dim_v(cx + r + 10, cy - half, cy + half, f"{SCAN_MM:g} mm", size=size, side="right")
        s.dim_h(xl, xl + w * k, y_dim, f"{w:g} mm", above=False, size=size)
    else:
        s.rect(xl, yt, w * k, h * k, fill="none", stroke=UV if step else "accent", sw=1.4 if step else 2.2)
        s.dim_h(x, x + 2 * r, y_dim, f"{CIRCLE_MM:.1f} mm", above=False, size=size)
    s.text(cx, cy + size * 0.35, "slit" if step == 2 else f"{w:g} × {h:.0f} mm", size=size)


def draw_stepper_scanner(theme: str) -> str:
    """Why a scanner prints a larger field than a stepper with the same lens: three steps at one scale."""
    s = K.Svg(P.W, 470, theme, "The field of a stepper and of a scanner in the same lens circle", STEPPER_ALT, generator=GENERATOR)
    k = 7.6
    half = SCAN_MM / 2 * k
    cy = 98 + half
    y = cy + half + 18
    for step, ((x0, w), (title, note, result)) in enumerate(zip(P.columns(3, 42), FIELD_STEPS)):
        P.heading(s, x0, P.TOP, title, w=w)
        s.para(x0, P.TOP + 23, note, w, P.NOTE, P.NOTE * P.LEAD)
        draw_field_step(s, x0 + 1, cy, y, k, step, P.NOTE)
        s.text(x0, y + 56, result.replace("\n", " "), size=P.BODY, anchor="start", weight=600)
    s.h = y + 66
    return s.render()


def draw_stepper_scanner_narrow(theme: str) -> str:
    """The three steps under each other, their words beside them, on a narrower canvas for larger type."""
    x0, x1, xt, y, k = 4, 476, 262, P.TOP, 6.0
    s = K.Svg(480, 1100, theme, "The field of a stepper and of a scanner in the same lens circle", STEPPER_ALT, generator=GENERATOR)
    for step, (title, note, result) in enumerate(FIELD_STEPS):
        half = (SCAN_MM if step == 2 else CIRCLE_MM) / 2 * k
        cy = y + 24 + half
        P.heading(s, x0, y, title, size=P.NHEAD, w=x1 - x0)
        draw_field_step(s, x0 + 1, cy, cy + half + 18, k, step, P.NNOTE)
        yt = s.para(xt, cy - 56, note, x1 - xt, P.NNOTE, P.NNOTE * P.LEAD)
        P.block(s, xt, yt + 10, result, P.NNOTE, "ink", weight=600)
        y = cy + half + 90
    s.h = y - 38
    return s.render()


# ---------------------------------------------------------------------------------------
# 3. Immersion principle
# ---------------------------------------------------------------------------------------

N_GLASS = 1.56  # fused silica near 193 nm
N_WATER = 1.44  # water at 193 nm


def draw_immersion(theme: str) -> str:
    """The same two rays in air and in water; every angle follows Snell's law."""
    s = K.Svg(P.W, 380, theme, "Why water immersion raises the numerical aperture", IMMERSION_ALT, generator=GENERATOR)
    half, dome, y_face, gap = 158.0, 150.0, 260.0, 52.0  # lens half-width and height, its flat face, the gap below it
    y_w = y_face + gap

    def entry(x_hit: float, theta: float) -> tuple[float, float]:
        """Where a ray that leaves the flat face at ``x_hit`` entered the dome (a half-ellipse), relative to the axis."""
        dx, dy = math.sin(theta), math.cos(theta)
        qa = (dx / half) ** 2 + (dy / dome) ** 2
        qb = 2 * x_hit * dx / half**2
        qc = (x_hit / half) ** 2 - 1
        k = (-qb + math.sqrt(qb * qb - 4 * qa * qc)) / (2 * qa)
        return x_hit + k * dx, k * dy

    panels = [("Dry", "the steep ray is reflected back, so NA stays below 1", 1.0),
              ("Immersion", "water lets the same ray through, and NA can reach about 1.35", N_WATER)]
    for (x0, w), (title, note, n_med) in zip(P.columns(2, 48), panels):
        cx, xl = x0 + half, x0 + 2 * half + 12
        P.heading(s, x0, P.TOP, title, note, w=w)
        s.path(f"M{cx - half},{y_face} A{half},{dome} 0 0 1 {cx + half},{y_face} Z", "glass", sw=1.2)
        if n_med > 1:
            s.rect(x0, y_face, 2 * half, gap, "water", sw=1.0)
        s.rect(x0, y_w, 2 * half, 11, "resist", sw=1.0)
        s.rect(x0, y_w + 11, 2 * half, 22, "substrate", sw=1.0)
        s.line(cx, y_face - dome + 14, cx, y_w, "muted", 1.0, dash="4 4")
        for na, color, sides in ((0.90, UV, (-1, 1)), (1.25, "accent", (1,))):
            passes = na < n_med
            x_hit = gap * math.tan(math.asin(na / (n_med if passes else N_WATER)))
            th = math.asin(na / N_GLASS)
            ex, ey = entry(x_hit, th)
            for sgn in sides:
                pts = [(cx + sgn * ex, y_face - ey), (cx + sgn * x_hit, y_face)]
                if passes:
                    s.polyline(pts + [(cx, y_w - 1)], color, 2.4, arrow="end")
                else:  # total internal reflection at the flat face
                    back = entry(-x_hit, th)  # the mirror image of the way in, continued to the far side of the dome
                    s.polyline(pts, color, 2.4)
                    s.line(cx + x_hit, y_face, cx + x_hit - 0.94 * (x_hit + back[0]), y_face - 0.94 * back[1], color, 2.4, dash="6 4", arrow="end")
            yl = y_face - ey + (-9 if color == UV else 9)  # the two rays enter close together in the dry lens
            s.text(xl, yl + 5, f"n·sin θ = {na:.2f}", size=P.NOTE, anchor="start", color="ink2")
            if xl - (cx + ex) > 30:
                s.leader(xl - 6, yl, cx + ex + 7, yl + 6, dot=False)
        th = math.asin((1.25 if n_med > 1 else 0.90) / n_med)  # the steepest of the rays that reach the resist
        s.path(f"M{cx},{y_w - 30} A30,30 0 0 1 {cx + 30 * math.sin(th):.1f},{y_w - 30 * math.cos(th):.1f}", fill="none", stroke="ink2", sw=1.2)
        s.text(cx + 13, y_w - 35, "θ", size=P.NOTE, italic=True)
        s.text(xl, y_face - 6, "lens, n ≈ 1.56", size=P.NOTE, anchor="start", color="ink2")
        s.text(xl, y_face + gap / 2 + 5, "water, n ≈ 1.44" if n_med > 1 else "air, n = 1", size=P.NOTE, anchor="start", weight=600)
        s.text(xl, y_w + 10, "resist", size=P.NOTE, anchor="start", color="ink2")
        s.text(xl, y_w + 29, "wafer", size=P.NOTE, anchor="start", color="ink2")
    s.h = y_w + 40
    return s.render()


# ---------------------------------------------------------------------------------------
# 4. EUV: the reflective optical path, and one droplet of the source
# ---------------------------------------------------------------------------------------



def fold_mirror(s: K.Svg, c, a, b, length: float = 46.0, thick: float = 8.0) -> None:
    """Flat multilayer mirror at point c reflecting light arriving from a toward b."""
    def unit(p):
        d = math.hypot(p[0] - c[0], p[1] - c[1])
        return (p[0] - c[0]) / d, (p[1] - c[1]) / d

    ua, ub = unit(a), unit(b)
    n = (ua[0] + ub[0], ua[1] + ub[1])
    d = math.hypot(*n)
    n = (n[0] / d, n[1] / d)
    tan = (-n[1], n[0])
    p1 = (c[0] + tan[0] * length / 2, c[1] + tan[1] * length / 2)
    p2 = (c[0] - tan[0] * length / 2, c[1] - tan[1] * length / 2)
    back = [(p[0] - n[0] * thick, p[1] - n[1] * thick) for p in (p2, p1)]
    s.polyline([p1, p2, *back], s.stroke("mirror"), 1.0, fill=s.fill("mirror"), close=True)


def draw_euv_path(theme: str) -> str:
    s = K.Svg(P.W, 560, theme, "EUV scanner light path", EUV_PATH_ALT, generator=GENERATOR)
    zones = ((P.X0, 428, "Source", "a tin plasma that radiates 13.5 nm light"), (468, 672, "Illuminator", "shapes the light on the mask"),
             (712, P.X1, "Projection optics", "six mirrors, 4× reduction"))
    for xa, xb, title, note in zones:
        P.heading(s, xa, P.TOP, title, note, w=xb - xa)

    # The collector is the left end of an ellipse with the plasma in one focus and the intermediate focus in the other.
    axis, f1, f2 = 262.0, 156.0, 404.0
    centre, c = (f1 + f2) / 2, (f2 - f1) / 2
    a = c + 62.0
    b = math.sqrt(a * a - c * c)

    def on_mirror(deg: float) -> tuple[float, float]:
        t = math.radians(deg)
        return centre - a * math.cos(t), axis - b * math.sin(t)

    for sgn in (1, -1):
        edge = [on_mirror(sgn * d) for d in range(11, 44)]
        for deg in (17, 40):
            m = on_mirror(sgn * deg)
            s.line(f1, axis, m[0], m[1], EUV, 1.2)
            s.line(m[0], m[1], f2, axis, EUV, 2)
        inner, outer = on_mirror(sgn * 17), on_mirror(sgn * 40)
        s.polyline([inner, outer, (f2, axis)], "none", 0, fill=EUV, close=True, opacity=0.12)
        s.polyline([(x - 3.5, y) for x, y in edge], s.stroke("mirror"), 9)
        s.polyline([(x - 3.5, y) for x, y in edge], s.fill("mirror"), 6.5)
    s.line(P.X0, axis, f1 - 12, axis, "red", 3, arrow="end")
    P.block(s, P.X0, axis - 36, ["CO₂ laser", "10.6 µm"], color="ink2")
    for k in range(6):
        s.circle(f1, axis - 20 - 22 * k, 3, fill="muted", stroke="none")
    s.text(f1 + 12, axis - 128, "tin droplets", size=P.NOTE, anchor="start", color="ink2")
    s.circle(f1, axis, 8, fill="accent", stroke="surface", sw=1.5)
    s.text(f1 + 16, axis + 5, "plasma", size=P.NOTE, anchor="start", color="ink2")
    s.text(P.X0, axis + 144, "collector, an ellipsoidal mirror", size=P.NOTE, anchor="start", color="ink2")
    s.text(f2 + 6, axis - 66, "intermediate focus", size=P.NOTE, anchor="end", color="ink2")
    s.leader(f2, axis - 58, f2, axis - 9, dot=False)

    # Illuminator and projection optics: one ray, folded at every mirror.
    field, pupil, mask = (556.0, 420.0), (620.0, 196.0), (836.0, 118.0)
    path = [(f2, axis), field, pupil, mask, (884.0, 196.0), (786.0, 244.0), (888.0, 296.0), (780.0, 346.0), (878.0, 396.0),
            (802.0, 440.0), (836.0, 496.0)]
    s.polyline(path, EUV, 8, opacity=0.16)
    s.polyline(path, EUV, 2, arrow="end")
    s.circle(f2, axis, 3.5, fill=EUV, stroke="none")
    fold_mirror(s, field, path[0], pupil, length=74)
    fold_mirror(s, pupil, field, mask, length=64)
    s.text(field[0] - 30, field[1] + 44, "field facet mirror", size=P.NOTE, anchor="middle", color="ink2")
    s.text(pupil[0] - 12, pupil[1] - 34, "pupil facet mirror", size=P.NOTE, anchor="middle", color="ink2")
    s.rect(746, 82, 180, 24, "glass", sw=1.0)
    s.rect(746, 106, 180, 7, "mirror", sw=1.0)
    for k in range(6):
        if k != 3:  # where the light lands
            s.rect(754 + 30 * k, 113, 15, 5, "absorber", sw=0)
    s.text(738, 100, "mask", size=P.NOTE, anchor="end", color="ink2")
    for k in range(4, 10):
        fold_mirror(s, path[k], path[k - 1], path[k + 1], length=42, thick=7)
        right = path[k][0] > 836
        s.text(path[k][0] + (22 if right else -22), path[k][1] + 5, f"M{k - 3}", size=P.NOTE, anchor="start" if right else "end",
               color="ink2")
    s.rect(766, 498, 140, 8, "resist", sw=1.0)
    s.rect(766, 506, 140, 16, "substrate", sw=1.0)
    s.text(758, 514, "wafer", size=P.NOTE, anchor="end", color="ink2")
    s.h = 532
    return s.render()


DROPLET_STEPS = (
    ("Droplet", ("tin from a generator,", "50,000 a second")),
    ("Pre-pulse", ("a weak laser pulse", "hits the droplet")),
    ("Pancake", ("the droplet flattens", "into a thin disc")),
    ("Main pulse", ("a powerful CO₂ pulse", "vaporizes the disc")),
    ("Plasma", ("tin ions emit light", "around 13.5 nm")),
)


def droplet_step(s: K.Svg, n: int, x: float, y: float, w: float, size: float) -> None:
    """Step ``n`` of :data:`DROPLET_STEPS` between ``x`` and ``x + w``, the laser's axis at ``y``."""
    r, half = 20.0, 58.0  # radius of the droplet, half the height of the disk

    def pulse(x0: float, x1: float, amplitude: float, sw: float, hit: float) -> None:
        """A laser pulse on its way to ``hit``: a wave packet from ``x0`` to ``x1`` behind its arrowhead."""
        wave = []
        for k in range(161):
            u = k / 160
            swing = amplitude * math.exp(-(((u - 0.5) / 0.2) ** 2)) * math.sin(2 * math.pi * (x1 - x0) * u / 13)
            wave.append((x0 + (x1 - x0) * u, y - swing))
        s.polyline(wave, "red", sw)
        s.line(x1, y, hit - 5, y, "red", sw, arrow="end")

    def disk(cx: float) -> None:
        """The flattened droplet, seen a little from the side the laser comes from."""
        rx, depth = 9.0, 5.0
        s.path(f"M{cx:.1f},{y - half:.1f} A{rx},{half} 0 0 0 {cx:.1f},{y + half:.1f} h{depth} "
               f"A{rx},{half} 0 0 0 {cx + depth:.1f},{y - half:.1f} Z", fill=s.tint("muted", 0.6), stroke="none")
        s.ellipse(cx, y, rx, half, fill="muted", stroke="none")

    if n == 0:
        cx = x + 0.36 * w
        s.circle(cx, y - 60, r, fill="muted", stroke="none", opacity=0.45)
        s.circle(cx, y, r, fill="muted", stroke="none")
        s.dim_h(cx - r, cx + r, y + r + 16, "about 25 µm", size=size, above=False)
        s.line(cx + 42, y - 62, cx + 42, y + 4, "ink2", 1.4, arrow="end")
        s.text(cx + 52, y - 24, "70 m/s", size=size, anchor="start", color="ink2")
    elif n == 1:
        cx = x + 0.72 * w
        s.circle(cx, y, r, fill="muted", stroke="none")
        pulse(x, cx - r - 24, 9, 1.8, cx - r)
    elif n == 2:
        cx = x + 0.5 * w
        disk(cx)
        s.circle(cx, y, r, fill="none", stroke="ink2", sw=1.1, dash="4 3")
    elif n == 3:
        cx = x + 0.86 * w
        disk(cx)
        pulse(x, cx - 9 - 26, 46, 2.4, cx - 9)
    else:  # the collector: the near end of an ellipse whose far focus lies outside the drawing
        cx, far, reach = x + 0.52 * w, 560.0, 56.0
        c = far / 2
        a = c + reach
        b = math.sqrt(a * a - c * c)

        def on_mirror(deg: float) -> tuple[float, float]:
            t = math.radians(deg)
            return cx + c - a * math.cos(t), y - b * math.sin(t)

        for radius, opacity in ((38, 0.14), (25, 0.26)):
            s.circle(cx, y, radius, fill="accent", stroke="none", opacity=opacity)
        for sgn in (1, -1):
            for deg in (8, 19):
                mx, my = on_mirror(sgn * deg)
                s.line(cx, y, mx, my, EUV, 1.2)
                end = x + w
                s.line(mx, my, end, my + (y - my) * (end - mx) / (cx + far - mx), EUV, 2, arrow="end")
            edge = [on_mirror(sgn * d / 2) for d in range(9, 45)]
            s.polyline([(px - 3.5, py) for px, py in edge], s.stroke("mirror"), 9)
            s.polyline([(px - 3.5, py) for px, py in edge], s.fill("mirror"), 6.5)
        s.circle(cx, y, 11, fill="accent", stroke="none")
        s.text(x, y + 96, "collector", size=size, anchor="start", color="ink2")
        s.text(x + w, y - 68, "to the scanner", size=size, anchor="end", color="ink2")


def draw_droplet(theme: str) -> str:
    s = K.Svg(P.W, 306, theme, "How a tin droplet becomes EUV light", DROPLET_ALT, generator=GENERATOR)
    for n, ((x, w), (title, note)) in enumerate(zip(P.columns(5, 24), DROPLET_STEPS)):
        P.heading(s, x, P.TOP, f"{n + 1}", w=w)
        s.text(x + 20, P.TOP, title, size=P.HEAD, anchor="start", weight=600)
        P.block(s, x, P.TOP + 24, note)
        droplet_step(s, n, x, 194.0, w, P.NOTE)
    return s.render()


def draw_droplet_narrow(theme: str) -> str:
    """One step to a row, its name on the left; narrower than ``P.NW``, because a name and a drawing need no more."""
    w, x, row = 440, 222.0, 164.0
    s = K.Svg(w, 5 * row + 40, theme, "How a tin droplet becomes EUV light", DROPLET_ALT, generator=GENERATOR)
    for n, (title, note) in enumerate(DROPLET_STEPS):
        y = row * n
        s.line(4, y + 1, w - 4, y + 1, "axis", 1.0)
        s.text(4, y + 30, f"{n + 1}", size=P.HEAD, anchor="start", weight=600)
        s.text(24, y + 30, title, size=P.HEAD, anchor="start", weight=600)
        P.block(s, 24, y + 54, note)
        droplet_step(s, n, x, y + 98, w - 4 - x, P.NOTE)
    return s.render()


# ---------------------------------------------------------------------------------------
# 5. Multiple patterning: LELE vs SADP
# ---------------------------------------------------------------------------------------


def draw_multipatterning(theme: str) -> str:
    """Two rows of cross-sections on one five-column grid: every panel shows exactly two litho pitches."""
    s = K.Svg(P.W, 440, theme, "Pitch splitting: LELE versus SADP", MULTIPATTERNING_ALT, generator=GENERATOR)
    cols = P.columns(5, 28)
    w = cols[0][1]
    pitch, film = w / 2, 12.0
    q = pitch / 4  # line width of one exposure
    first = [q / 2, q / 2 + pitch]
    second = [x + pitch / 2 for x in first]
    wm = pitch / 2 - film  # mandrel width: spacers land on an even pitch when mandrel + film = P/2
    mand = [(pitch - wm) / 2, (pitch - wm) / 2 + pitch]
    spacers = [x + d for x in mand for d in (-film, wm)]

    def stack(x0: float, y: float, *, mask: list[tuple[float, float]] | None = None) -> None:
        """Substrate at ``y`` with the hard mask on it: a full film, or only the given (x, width) lines."""
        s.rect(x0, y, w, 20, "substrate", sw=1.0)
        for x, d in mask if mask is not None else [(0.0, w)]:
            s.rect(x0 + x, y - 11, d, 11, "mirror", sw=0.8)

    def lines_on(x0: float, y: float, xs, width: float, mat: str, h: float = 26) -> None:
        for x in xs:
            s.rect(x0 + x, y - 11 - h, width, h, mat, sw=0.8)

    def pitch_mark(xa: float, xb: float, y: float, label: str) -> None:
        s.line(xa, y, xb, y, "ink2", 1.1, arrow="both")
        s.text((xa + xb) / 2, y + 18, label, size=P.NOTE, color="ink2")

    def step(x0: float, y: float, n: int, text: str) -> None:
        s.text(x0, y, f"{n}", size=P.NOTE, anchor="start", weight=600)
        s.text(x0 + 15, y, text, size=P.NOTE, anchor="start", color="ink2")

    P.heading(s, P.X0, P.TOP, "LELE: two exposures", w=P.X1 - P.X0)
    y, yl = 144.0, 66.0
    xs = [x for x, _ in cols]
    hm = lambda pts: [(x, q) for x in pts]  # noqa: E731
    step(xs[0], yl, 1, "expose, develop")
    stack(xs[0], y)
    lines_on(xs[0], y, first, q, "resist")
    step(xs[1], yl, 2, "etch, strip")
    stack(xs[1], y, mask=hm(first))
    step(xs[2], yl, 3, "expose again")
    stack(xs[2], y, mask=hm(first))
    for x in second:  # on the layer itself: the first etch has cleared the hard mask here
        s.rect(xs[2] + x, y - 37, q, 37, "resist", sw=0.8)
    step(xs[3], yl, 4, "etch both, strip")
    comb = "".join(f"H{xs[3] + x:.1f} V{y} H{xs[3] + x + q:.1f} V{y + 11} " for x in sorted(first + second))
    s.path(f"M{xs[3]:.1f},{y + 20} V{y + 11} {comb}H{xs[3] + w:.1f} V{y + 20} Z", "substrate", sw=1.0, join="miter")
    pitch_mark(xs[0] + first[0] + q / 2, xs[0] + first[1] + q / 2, y + 36, "P")
    pitch_mark(xs[3] + first[0] + q / 2, xs[3] + second[0] + q / 2, y + 36, "P/2")
    for x in second:  # where the second exposure lands is an overlay question
        xm = xs[2] + x + q / 2
        s.line(xm - 17, y - 48, xm + 17, y - 48, "accent", 2.0, arrow="both")
    s.text(xs[2] + w / 2, y + 54, "overlay error shifts these", size=P.NOTE, color="ink2")

    P.heading(s, P.X0, 260, "SADP: one exposure, self-aligned spacers", w=P.X1 - P.X0)
    y, yl = 380.0, 296.0
    step(xs[0], yl, 1, "mandrels at pitch P")
    stack(xs[0], y)
    lines_on(xs[0], y, mand, wm, "mandrel")
    step(xs[1], yl, 2, "deposit a film")
    stack(xs[1], y)
    x0, yb, top = xs[1], y - 11, y - 37
    d = f"M{x0:.1f},{yb - film:.1f} "
    for x in mand:
        d += (f"L{x0 + x - film:.1f},{yb - film:.1f} L{x0 + x - film:.1f},{top - film:.1f} L{x0 + x + wm + film:.1f},{top - film:.1f} "
              f"L{x0 + x + wm + film:.1f},{yb - film:.1f} ")
    s.path(d + f"L{x0 + w:.1f},{yb - film:.1f} L{x0 + w:.1f},{yb:.1f} L{x0:.1f},{yb:.1f} Z", "spacer", sw=0.8, join="miter")
    lines_on(xs[1], y, mand, wm, "mandrel")
    step(xs[2], yl, 3, "etch it back")
    stack(xs[2], y)
    lines_on(xs[2], y, mand, wm, "mandrel")
    lines_on(xs[2], y, spacers, film, "spacer")
    step(xs[3], yl, 4, "remove mandrels")
    stack(xs[3], y)
    lines_on(xs[3], y, spacers, film, "spacer")
    step(xs[4], yl, 5, "transfer")
    stack(xs[4], y, mask=[(x, film) for x in spacers])
    pitch_mark(xs[0] + mand[0] + wm / 2, xs[0] + mand[1] + wm / 2, y + 36, "P")
    pitch_mark(xs[4] + spacers[0] + film / 2, xs[4] + spacers[1] + film / 2, y + 36, "P/2")
    P.key(s, P.X0, 476, [("fill", "resist", "resist"), ("fill", "mandrel", "mandrel"), ("fill", "spacer", "film, then spacers"),
                         ("fill", "mirror", "hard mask"), ("fill", "substrate", "substrate")])
    s.h = 486
    return s.render()


# ---------------------------------------------------------------------------------------
# 6. Illumination pupils and off-axis imaging (the pupil grammar of svgkit)
# ---------------------------------------------------------------------------------------


def draw_illumination(theme: str) -> str:
    s = K.Svg(P.W, 440, theme, "Illumination shapes and why off-axis illumination helps", ILLUMINATION_ALT, generator=GENERATOR)
    r = 62
    P.heading(s, P.X0, P.TOP, "Four illumination shapes", "the light source as the lens sees it; the circle is the lens aperture (NA)",
              w=P.X1 - P.X0)
    quad = tuple((0.62 * math.cos(math.radians(a)), 0.62 * math.sin(math.radians(a)), 0.2) for a in (45, 135, 225, 315))
    shapes = [("conventional", dict(fill="conventional", sigma=0.6)), ("annular", dict(fill="annular", sigma=0.85, sigma_inner=0.55)),
              ("dipole", dict(fill="dipole", poles=((0.62, 0.0, 0.22), (-0.62, 0.0, 0.22)))), ("quadrupole", dict(fill="quadrupole", poles=quad))]
    for (x0, _w), (label, kw) in zip(P.columns(4), shapes):
        K.pupil(s, x0 + r + 1, 138, r, **kw)
        s.text(x0 + 1, 222, label, size=P.NOTE, anchor="start", color="ink2")
    P.heading(s, P.X0, 284, "A dense grating", "which of its diffraction orders get through the lens; their spacing is λ/pitch",
              w=P.X1 - P.X0)
    cases = [(0.0, "On axis", ["only the 0 order passes:", "no image"]), (-0.65, "Off axis, one dipole pole", ["the 0 and +1 orders pass", "and interfere: an image"])]
    cy, spacing = 392, 1.3
    for (x0, _w), (src, title, note) in zip(P.columns(2), cases):
        cx = x0 + 1.95 * r + 9
        s.circle(cx, cy, r, fill="surface", stroke="ink2", sw=1.6)
        pos = [(m, src + m * spacing) for m in (-1, 0, 1) if abs(src + m * spacing) < 2]
        s.line(cx + pos[0][1] * r, cy, cx + pos[-1][1] * r, cy, "grid", 1.0)
        for m, p in pos:
            passes = abs(p) <= 1
            s.circle(cx + p * r, cy, 7.5, fill=K.order_color(s, m) if passes else "surface",
                     stroke="surface" if passes else "muted", sw=1.5)
            s.text(cx + p * r, cy + 27, {-1: "−1", 0: "0", 1: "+1"}[m], size=P.NOTE, color="ink2")
        xt = cx + 1.3 * r + 30
        s.text(xt, cy - 12, title, size=P.BODY, anchor="start", weight=600)
        P.block(s, xt, cy + 11, note)
    s.h = cy + r + 8
    return s.render()


# ---------------------------------------------------------------------------------------
# 7. The mirror staircase: twelve reflections at 70 % → 1.4 %
# ---------------------------------------------------------------------------------------

MIRRORS = ["collector", "1", "2", "3", "4", "mask", "1", "2", "3", "4", "5", "6"]
R_MOSI, R_LAB = 0.70, 0.641


def mirror_fractions(r: float, n: int = 12) -> list[float]:
    """Light left after each of ``n`` reflections at reflectance ``r`` (arithmetic, not the engine)."""
    return [r ** (k + 1) for k in range(n)]


def draw_mirror_staircase(theme: str) -> str:
    """Bars for 13.5 nm with the 6.7 nm record beside them, and the numbers in rows under the bars they belong to."""
    s = K.Svg(P.W, 470, theme, "Twelve reflections at 70 percent", MIRROR_ALT, generator=GENERATOR)
    rows = [("13.5 nm, Mo/Si", "70 % per mirror", EUV, [1.0] + mirror_fractions(R_MOSI)),
            ("6.7 nm, La/B", "64.1 % per mirror", "muted", [1.0] + mirror_fractions(R_LAB))]
    assert abs(rows[0][3][-1] - 0.0138) < 5e-4, rows[0][3][-1]
    x0, n = 176.0, len(MIRRORS) + 1
    slot = (P.X1 - x0) / n
    xs = [x0 + slot * (k + 0.5) - (0 if k else 8) for k in range(n)]  # the source, no reflection, stands a little apart
    top, base = 62.0, 302.0
    P.opening(s, "Light left after each reflection")
    for pct in (0, 25, 50, 75, 100):
        y = base - (base - top) * pct / 100
        s.line(x0, y, P.X1, y, "axis" if pct == 0 else "grid", 1.2 if pct == 0 else 1.0)
        s.text(x0 - 12, y + 5, f"{pct} %", size=P.NOTE, anchor="end", color="muted")

    def share(f: float) -> str:
        return f"{100 * f:.0f} %" if f >= 0.095 else f"{100 * f:.1f} %"

    for k in range(n):
        xm = xs[k]
        for (_name, _per, colour, fr), dx, wd in zip(rows, (-17.0, 5.0), (20.0, 12.0)):
            h = (base - top) * fr[k]
            s.rect(xm + dx, base - h, wd, h, fill=s.c(colour) if colour == EUV else s.tint("muted", 0.6), stroke="none", rx=1.5)
        s.text(xm, base + 22, "source" if k == 0 else MIRRORS[k - 1], size=P.NOTE, color="ink2")
    for k0, k1, text in ((2, 5, "illuminator mirrors"), (7, 12, "projection mirrors")):
        xa, xb = x0 + slot * k0 + 12, x0 + slot * (k1 + 1) - 12
        s.line(xa, base + 32, xb, base + 32, "axis", 1.0)
        s.text((xa + xb) / 2, base + 49, text, size=P.NOTE, color="ink2")
    y = base + 72
    for name, per, colour, fr in rows:
        P.rule(s, y)
        s.rect(P.X0, y + 13, 12, 12, fill=s.c(colour) if colour == EUV else s.tint("muted", 0.6), stroke="none", rx=2)
        s.text(P.X0 + 20, y + 24, name, size=P.NOTE, anchor="start", weight=600)
        s.text(P.X0 + 20, y + 42, per, size=P.NOTE, anchor="start", color="ink2")
        for k, f in enumerate(fr):
            last = k == n - 1
            s.text(xs[k], y + 33, share(f), size=P.NOTE, color="ink" if last else "ink2", weight=600 if last else 400)
        y += 56
    P.rule(s, y)
    s.text(P.X1, top + 47, "1.4 %", size=34, anchor="end", weight=600)
    s.text(P.X1, top + 80, "of the 13.5 nm light reaches the wafer", size=P.NOTE, anchor="end", color="ink2")
    s.h = y + 4
    return s.render()


# ---------------------------------------------------------------------------------------
# 8. Two lanes to the planar integrated circuit
# ---------------------------------------------------------------------------------------

PRINT_LANE = [  # (year, year label, text, reference)
    (1796, "c. 1796", "Senefelder invents lithographic printing", "1, 2"),
    (1827, "1826–27", "Niépce’s light-hardened bitumen image", "3, 4"),
    (1839, "1839", "Ponton: dichromate is light-sensitive", "4"),
    (1852, "1852", "Talbot patents dichromated gelatin", "4"),
    (1855, "1855", "Poitevin’s carbon process", "5"),
]
SILICON_LANE = [
    (1955, "1955", "Frosch & Derick: oxide as a diffusion mask", "6, 7"),
    (1957, "1957", "Lathrop & Nall pattern metal with photoresist", "8, 9"),
    (1959, "1959", "Hoerni’s planar process (filed May 1959)", "10"),
    (1960, "1960", "first planar integrated circuits (26 May)", "11"),
]


def _loop_step(s: K.Svg, x: float, y: float, w: float, step: str) -> None:
    """One step of the patterning loop as a cross-section: substrate, a film to pattern, resist."""
    gaps = ((w * 0.22, w * 0.16), (w * 0.62, w * 0.16))  # the two openings (x, width)

    def layer(yt: float, h: float, mat: str, cut: bool) -> None:
        edges = [0.0, *(e for g in gaps for e in (g[0], g[0] + g[1])), w] if cut else [0.0, w]
        for a, b in zip(edges[0::2], edges[1::2]):
            s.rect(x + a, yt, b - a, h, mat, sw=0.8)

    s.rect(x, y, w, 18, "substrate", sw=0.8)
    layer(y - 9, 9, "mirror", cut=step == "etch")
    layer(y - 23, 14, "resist", cut=step in ("develop", "etch"))
    if step == "expose":
        layer(y - 52, 6, "absorber", cut=True)
        for a, b in gaps:
            s.rect(x + a, y - 70, b, 47, fill=UV, stroke="none", opacity=0.16)
            s.line(x + a + b / 2, y - 70, x + a + b / 2, y - 27, UV, 2.0, arrow="end")
            s.rect(x + a, y - 23, b, 14, fill=UV, stroke="none", opacity=0.45)


def draw_two_lanes(theme: str) -> str:
    s = K.Svg(P.W, 560, theme, "Two lanes to the planar integrated circuit", TWO_LANES_ALT, generator=GENERATOR)
    xa, xb = 232.0, 940.0
    lanes = [(["Printing and", "photography"], 1790, 1862, range(1800, 1861, 10), 20, PRINT_LANE),
             (["Silicon"], 1954.5, 1960.5, range(1955, 1961), 1, SILICON_LANE)]
    y = 24.0
    for name, lo, hi, ticks, every, events in lanes:
        P.rule(s, y - 23, color="axis")
        def x(year: float) -> float:
            return xa + 6 + (year - lo) / (hi - lo) * (xb - xa - 6)

        yt = y + 30
        for t in ticks:
            s.line(x(t), yt - 14, x(t), yt + 10, "grid", 1.0)
            if (t - ticks[0]) % every == 0:
                s.text(x(t), y + 5, str(t), size=P.NOTE, color="muted")
        P.block(s, P.X0, yt + 5.5, name, size=P.BODY, color="ink", weight=600)
        s.line(x(events[0][0]), yt, x(events[-1][0]), yt, "accent", 2.2)
        y = yt + 38
        for year, label, text, ref in events:
            P.mark(s, x(year), yt, "accent", r=5.5)
            s.text(xa, y, label, size=P.NOTE, anchor="start", weight=600)
            s.text(xa + 78, y, text, size=P.NOTE, anchor="start", color="ink2")
            s.text(P.X1, y, f"[{ref}]", size=P.NOTE, anchor="end", color="muted")
            y += 23
        y += 28
    P.rule(s, y - 23, color="axis")
    # what both lanes lead to
    s.text(P.X0, y + 62, "The loop every", size=P.BODY, anchor="start", weight=600)
    s.text(P.X0, y + 82, "layer still runs", size=P.BODY, anchor="start", weight=600)
    steps = ("coat", "expose", "develop", "etch")
    for (x0, w), step in zip(P.columns(4, 40, xa, P.X1), steps):
        _loop_step(s, x0, y + 78, w, step)
        s.text(x0, y + 118, step, size=P.NOTE, anchor="start", color="ink2")
        if step != steps[-1]:
            s.line(x0 + w + 9, y + 66, x0 + w + 31, y + 66, "ink2", 1.6, arrow="end")
    s.h = y + 128
    return s.render()


# ---------------------------------------------------------------------------------------
# 9. What had to change at 248 nm (a table of four rows, + narrow twin)
# ---------------------------------------------------------------------------------------

CHANGES = [  # (what, before, after, why, reference)
    ("Light source", "mercury lamp", "KrF excimer laser",
     "A lamp emits ~1/30 as much at 248 nm as in its other UV bands; the laser is line-narrowed to picometres.", "2, 3, 8"),
    ("Lens glass", "BK7, quartz", "fused silica + CaF₂",
     "Below 300 nm ordinary glass absorbs: every element had to be fused silica, with CaF₂ for colour correction.", "1"),
    ("Resist", "DNQ / novolac", "chemically amplified",
     "DNQ/novolac absorbs too strongly at 248 nm; one photon releases an acid that catalyses many reactions.", "2, 10, 17"),
    ("Mask", "chrome on quartz", "chrome + OPC, PSM",
     "Near the limit the print no longer follows the mask: phase shift (1982) and OPC pre-distort it.", "3, 15, 16"),
]


def _wrap_words(text: str, size: float, max_w: float) -> list[str]:
    out, cur = [], ""
    for word in text.split():
        cand = (cur + " " + word).strip()
        if K.text_width(cand, size) * 0.94 <= max_w or not cur:
            cur = cand
        else:
            out.append(cur)
            cur = word
    return out + ([cur] if cur else [])


def draw_changed_248(theme: str) -> str:
    s = K.Svg(P.W, 330, theme, "What had to change at 248 nm", CHANGED_ALT, generator=GENERATOR)
    x_before, x_after, x_why = 144, 326, 526
    s.text(x_before, 20, "mercury lamp era", size=P.NOTE, anchor="start", color="muted")
    s.text(x_after, 20, "KrF, 248 nm", size=P.NOTE, anchor="start", color="muted")
    s.text(x_why, 20, "why", size=P.NOTE, anchor="start", color="muted")
    y = 36.0
    for what, before, after, why, ref in CHANGES:
        P.rule(s, y)
        s.text(P.X0, y + 28, what, size=P.BODY, anchor="start", weight=600)
        s.text(x_before, y + 28, before, size=P.BODY, anchor="start", color="ink2")
        s.line(x_after - 34, y + 23, x_after - 12, y + 23, "accent", 2.0, arrow="end")
        s.text(x_after, y + 28, after, size=P.BODY, anchor="start", weight=600)
        P.block(s, x_why, y + 28, _wrap_words(f"{why} [{ref}]", P.NOTE, P.X1 - x_why))
        y += 64
    P.rule(s, y)
    s.h = y + 4
    return s.render()


def draw_changed_248_narrow(theme: str) -> str:
    s = K.Svg(P.NW, 700, theme, "What had to change at 248 nm", CHANGED_ALT, generator=GENERATOR)
    y = 0.0
    for what, before, after, why, ref in CHANGES:
        s.text(P.NX0, y + 32, what, size=P.NHEAD, anchor="start", weight=600)
        s.text(P.NX0, y + 64, before, size=P.NBODY, anchor="start", color="ink2")
        xa = P.NX0 + K.text_width(before, P.NBODY) * 0.94 + 10
        s.line(xa, y + 58, xa + 30, y + 58, "accent", 2.4, arrow="end")
        s.text(xa + 44, y + 64, after, size=P.NBODY, anchor="start", weight=600)
        y = P.block(s, P.NX0, y + 94, _wrap_words(f"{why} [{ref}]", P.NNOTE, P.NX1 - P.NX0), size=P.NNOTE, lead=1.3) + 20
        P.rule(s, y, P.NX0, P.NX1)
    s.h = y + 4
    return s.render()


# ---------------------------------------------------------------------------------------
# Generators and the registry
# ---------------------------------------------------------------------------------------


def gen_printing_modes() -> list[Path]:
    return K.write_pair("printing-modes", draw_printing_modes, OUT)


def gen_stepper_scanner() -> list[Path]:
    return K.write_pair("stepper-vs-scanner", draw_stepper_scanner, OUT, narrow=draw_stepper_scanner_narrow)


def gen_three_ways() -> list[Path]:
    return K.write_pair("three-ways-to-move", draw_three_ways, OUT)


def gen_immersion() -> list[Path]:
    return K.write_pair("immersion-principle", draw_immersion, OUT)


def gen_euv_path() -> list[Path]:
    return K.write_pair("euv-optical-path", draw_euv_path, OUT)


def gen_droplet() -> list[Path]:
    return K.write_pair("euv-source-droplet", draw_droplet, OUT, narrow=draw_droplet_narrow)


def gen_multipatterning() -> list[Path]:
    return K.write_pair("multipatterning-lele-sadp", draw_multipatterning, OUT)


def gen_illumination() -> list[Path]:
    return K.write_pair("illumination-oai", draw_illumination, OUT)


def gen_mirror_staircase() -> list[Path]:
    return K.write_pair("mirror-staircase", draw_mirror_staircase, OUT)


def gen_two_lanes() -> list[Path]:
    return K.write_pair("two-lanes-timeline", draw_two_lanes, OUT)


def gen_changed_248() -> list[Path]:
    return K.write_pair("what-changed-at-248", draw_changed_248, OUT, narrow=draw_changed_248_narrow)


GENERATORS = {
    "printing-modes": gen_printing_modes,
    "stepper-vs-scanner": gen_stepper_scanner,
    "three-ways-to-move": gen_three_ways,
    "immersion-principle": gen_immersion,
    "euv-optical-path": gen_euv_path,
    "euv-source-droplet": gen_droplet,
    "multipatterning-lele-sadp": gen_multipatterning,
    "illumination-oai": gen_illumination,
    "mirror-staircase": gen_mirror_staircase,
    "two-lanes-timeline": gen_two_lanes,
    "what-changed-at-248": gen_changed_248,
}

_MODULE = "make_history_schematics.py"


def _reg(**kw) -> registry.AssetSpec:
    base = dict(group="history", subdir="history", fmt="svg", kind="schematic", platform_independent=True)
    base.update(kw)
    return registry.register(registry.AssetSpec(**base), module=_MODULE)


_reg(name="printing-modes", alt=PRINTING_ALT, caption=PRINTING_CAPTION, pages=("history/origins.md",),
     generator=gen_printing_modes)
_reg(name="stepper-vs-scanner", narrow=True, alt=STEPPER_ALT, caption=STEPPER_CAPTION, pages=("history/projection-era.md",),
     generator=gen_stepper_scanner)
_reg(name="three-ways-to-move", alt=THREE_WAYS_ALT, caption=THREE_WAYS_CAPTION, pages=("history/projection-era.md",),
     hero_on=("history/projection-era.md",), generator=gen_three_ways)
_reg(name="immersion-principle", alt=IMMERSION_ALT, caption=IMMERSION_CAPTION,
     pages=("history/immersion-multipatterning.md", "nodes/90-to-28nm.md"),
     hero_on=("history/immersion-multipatterning.md",), generator=gen_immersion)
_reg(name="euv-optical-path", alt=EUV_PATH_ALT, caption=EUV_PATH_CAPTION, pages=("history/euv.md",),
     hero_on=("history/euv.md",), generator=gen_euv_path)
_reg(name="euv-source-droplet", narrow=True, alt=DROPLET_ALT, caption=DROPLET_CAPTION, pages=("history/euv.md",),
     generator=gen_droplet)
_reg(name="multipatterning-lele-sadp", alt=MULTIPATTERNING_ALT, caption=MULTIPATTERNING_CAPTION,
     pages=("history/immersion-multipatterning.md",), generator=gen_multipatterning)
_reg(name="illumination-oai", alt=ILLUMINATION_ALT, caption=ILLUMINATION_CAPTION, pages=("history/excimer-duv.md",),
     generator=gen_illumination)
_reg(name="mirror-staircase", alt=MIRROR_ALT, caption=MIRROR_CAPTION, pages=("history/euv.md", "future/beyond-euv.md"),
     generator=gen_mirror_staircase)
_reg(name="two-lanes-timeline", alt=TWO_LANES_ALT, caption=TWO_LANES_CAPTION, pages=("history/origins.md",),
     hero_on=("history/origins.md",), generator=gen_two_lanes)
_reg(name="what-changed-at-248", kind="strip", narrow=True, alt=CHANGED_ALT, caption=CHANGED_CAPTION,
     pages=("history/excimer-duv.md",), hero_on=("history/excimer-duv.md",), generator=gen_changed_248)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--only", nargs="+", metavar="NAME", help="render only these figures")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args(argv)
    if args.list:
        for name in GENERATORS:
            print(name)
        return 0
    for name in args.only or list(GENERATORS):
        if name not in GENERATORS:
            print(f"unknown figure {name!r}; one of {', '.join(GENERATORS)}")
            return 2
        for p in GENERATORS[name]():
            print(f"wrote {registry.rel_to_repo(p)} ({K.size_kb(p):.0f} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
