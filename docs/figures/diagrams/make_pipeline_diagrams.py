#!/usr/bin/env python3
"""The pipeline stages, the architecture layers and the power planes.

Scripted SVG (svgkit, standard library only → platform independent), light/dark pairs
with narrow twins, written to ``docs/assets/images/diagrams/``:

* ``pipeline-stages`` — the seven stages Source · Optics · Mask · Image · Film · Resist · Metrics, each a small
  picture over its name and the grade of the matrix row named in ``STAGE_ROWS`` (so a grade change reflows the
  plate); under them the three routes that leave out the projection optics (LIGA · interference · Talbot);
* ``architecture-layers`` — notebooks → Python package → ``highuvlith-py`` → ``highuvlith-core``, with the CLI and
  the GUI linked to the core directly, and the core's five blocks as rows of modules; ``CORE_BLOCKS`` and ``TRAITS``
  are checked against ``crates/highuvlith-core/src/``;
* ``power-planes`` — one unfolded light path from the drive to the wafer with the five planes power is quoted at,
  and two worked chains (``CHAINS``: the tin LPP and tin DPP presets, as stated on ``sources/lpp.md``,
  ``sources/dpp.md`` and ``sources/index.md``), each factor with the word for where it comes from.

    python docs/figures/diagrams/make_pipeline_diagrams.py            # write all three pairs and their narrow twins
    python docs/figures/diagrams/make_pipeline_diagrams.py --check    # rows resolve, modules and traits exist, chains multiply out
"""

from __future__ import annotations

import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "reference"))

import matrix_parse  # noqa: E402
import registry  # noqa: E402
import svgkit as K  # noqa: E402
import tokens  # noqa: E402

REPO = registry.REPO
OUT = registry.IMAGES / "diagrams"
GENERATOR = "docs/figures/diagrams/make_pipeline_diagrams.py"
CORE_SRC = REPO / "crates" / "highuvlith-core" / "src"

W, NW = K.PLATE_W, 400  # the plate and its narrow twin
CHIP = K.NOTE / tokens.CHIP["font_scale"]  # chip text at the note size

# ---------------------------------------------------------------------------
# pipeline-stages data: stage -> (subtitle, matrix row whose headline grade is the chip)
# ---------------------------------------------------------------------------

STAGE_ROWS: dict[str, tuple[str, str]] = {
    "Source": ("sampled fill", "Illumination pupil fills"),
    "Optics": ("pupil and\ndefocus", "Refractive projection optics (dry)"),
    "Mask": ("exact spectrum", "Exact thin-mask spectrum"),
    "Image": ("Hopkins, SOCS", "Hopkins imaging (factorized TCC/SOCS)"),
    "Film": ("standing waves", "Thin-film transfer matrix"),
    "Resist": ("bake, develop", "Volumetric (z-resolved) exposure"),
    "Metrics": ("CD, NILS,\nMEEF", "CD / ILS / NILS / MEEF metrics"),
}
#: Wing of the site -> the stages its pages cover.
WINGS = {"Sources wing": ("Source",), "Processes wing": ("Film", "Resist", "Metrics")}
#: Routes that leave out the projection optics: label -> (matrix row, enters at stage)
BYPASS: dict[str, tuple[str, str]] = {
    "LIGA shadow print": ("LIGA / deep X-ray depth dose and exposure time", "Film"),
    "Interference": ("Multi-beam interference / two-photon", "Resist"),
    "Talbot": ("Talbot / DTL / ATL proximity lithography", "Resist"),
}

# ---------------------------------------------------------------------------
# architecture-layers data: core blocks -> the files/directories under crates/highuvlith-core/src/
# ---------------------------------------------------------------------------

CORE_BLOCKS: list[tuple[str, tuple[str, ...]]] = [
    ("Imaging", ("aerial.rs", "mask.rs", "metrics.rs", "math", "compute")),
    ("Optics & materials", ("optics", "materials", "thinfilm.rs")),
    ("Sources", ("source.rs", "source_models")),
    ("Process & deep layers", ("resist.rs", "volumetric.rs", "process.rs", "deep_xray.rs", "interference.rs",
                               "talbot.rs", "grayscale.rs", "ghost.rs")),
    ("Optimization & research", ("ilt.rs", "opc.rs", "sraf.rs", "double_patterning.rs", "dsa.rs", "stochastic.rs",
                                 "ptychography.rs", "quantum.rs", "mnsl.rs")),
]
#: Crate plumbing that no block claims (checked so the list stays complete).
CORE_INFRA = ("lib.rs", "error.rs", "types.rs", "io")
#: Front end -> where it lives. The first two reach the core through the bindings, the others link it.
FRONT_ENDS = {"Notebooks": "examples/notebooks", "Python": "python/highuvlith",
              "CLI": "crates/highuvlith-cli", "GUI": "crates/highuvlith-gui"}
#: The seams of the imaging code: trait -> the file that declares it.
TRAITS = {"LithographySource": "source.rs", "OpticalSystem": "optics/mod.rs"}

# ---------------------------------------------------------------------------
# power-planes data: the planes, and two chains through them as stated on the source pages
# ---------------------------------------------------------------------------

PLANES = ("Drive", "Into 2π sr", "Collected", "Intermediate focus", "Wafer")
IF_PLANE = 3
T_WAFER = 0.70**10 * 0.65  # ten 0.70 mirrors and a 0.65 mask: sources/index.md § Dose-limited throughput
OMEGA_C, ETA_C = 1.5, 0.4  # the DPP collector: sources/dpp.md § Real machines
_TRAIN = ("× 0.70^{10} · 0.65", "illustrative", T_WAFER)
#: chain -> (reference, watts per plane (None: not separate), factors (from plane, to plane, label, where it comes from, value))
CHAINS = [
    ("Tin LPP", "NXE:3400B source", (21500.0, 1290.0, None, 250.0, 4.59), (
        (0, 1, "× CE = 6 %", "reported", 0.06),  # sources/lpp.md § Key equations
        (1, 3, "× η · f_{étendue}  (η = 250/1290, f = 1)", "calibrated; collector and losses in one", 250 / 1290),
        (3, 4, *_TRAIN))),
    ("Tin DPP", "TRINITI anchor", (18000.0, 360.0, 34.4, 34.4, 0.63), (
        (0, 1, "× CE = 2 %", "order of magnitude", 0.02),  # sources/dpp.md § Key equations and § Real machines
        (1, 2, "× Ω_c/2π · η_c", "assumed", OMEGA_C / (2 * math.pi) * ETA_C),
        (2, 3, "× f_{étendue} = 1", "assumed", 1.0),
        (3, 4, *_TRAIN))),
]


def _watts(v: float) -> str:
    """Power as the pages print it: ``21.5 kW``, ``1290 W``, ``4.59 W``."""
    return f"{v / 1000:g} kW" if v >= 10000 else f"{v:g} W"


def _grade(row_name: str) -> str:
    row = matrix_parse.find(row_name)
    if row is None:
        raise SystemExit(f"no matrix row named {row_name!r}")
    return row.slug


# ---------------------------------------------------------------------------
# pipeline-stages
# ---------------------------------------------------------------------------


def _stage_icon(s: K.Svg, stage: str, x: float, y: float) -> None:
    """What the stage works on, in a 72 × 52 box with its top left corner at (x, y)."""
    cy = y + 26
    if stage == "Source":  # the filled pupil
        K.pupil(s, x + 27, cy, 25, sigma=0.62)
    elif stage == "Optics":  # a lens and its focus
        for k in (-1, 0, 1):
            s.line(x, cy + 17 * k, x + 24, cy + 17 * k, "ink2", 1.1)
            s.line(x + 24, cy + 17 * k, x + 68, cy, "ink2", 1.1)
        s.path(f"M{K.fmt(x + 24)},{K.fmt(y + 2)} q11,24 0,48 q-11,-24 0,-48 z", "glass", sw=1.4)
    elif stage == "Mask":  # a plate with its absorber
        s.rect(x, y + 10, 70, 16, "glass", sw=1.2)
        for k in range(4):
            s.rect(x + 5 + 17 * k, y + 26, 9, 7, "absorber", stroke="none")
        for k in range(3):
            s.line(x + 18 + 17 * k, y + 36, x + 18 + 17 * k, y + 50, "ink2", 1.1, arrow="end")
    elif stage == "Image":  # an aerial image
        pts = [(x + 70 * i / 60, y + 44 - 34 * math.sin(math.pi * 2.5 * i / 60) ** 2) for i in range(61)]
        s.line(x, y + 48, x + 70, y + 48, "axis", 1.0)
        s.polyline(pts, "ink", 1.8)
    elif stage == "Film":  # a standing wave in the resist, on a layer stack
        s.rect(x, y + 6, 70, 26, "resist", sw=1.0)
        s.rect(x, y + 32, 70, 6, "glass", sw=1.0)
        s.rect(x, y + 38, 70, 12, "substrate", sw=1.0)
        s.polyline([(x + 35 + 15 * math.sin(2 * math.pi * i / 13), y + 6 + i) for i in range(27)], "ink", 1.6)
    elif stage == "Resist":  # developed lines
        for k in range(3):
            s.rect(x + 7 + 23 * k, y + 12, 11, 28, "resist", sw=1.0)
        s.rect(x, y + 40, 70, 10, "substrate", sw=1.0)
    else:  # Metrics: a line and its width
        s.rect(x + 22, y + 20, 26, 20, "resist", sw=1.0)
        s.rect(x, y + 40, 70, 10, "substrate", sw=1.0)
        s.line(x + 22, y + 10, x + 48, y + 10, "ink", 1.2, arrow="both")
        for dx in (22, 48):
            s.line(x + dx, y + 4, x + dx, y + 17, "ink2", 1.0)


def draw_pipeline(theme: str) -> str:
    s = K.Svg(W, 326, theme, "The seven simulation stages", PIPELINE_ALT, generator=GENERATOR, pad=2)
    stages = list(STAGE_ROWS)
    step = 114.5
    at = {st: k * step for k, st in enumerate(stages)}
    for label, members in WINGS.items():
        x0, x1 = at[members[0]], (at[members[-1]] + step - 1 if len(members) == 1 else W)
        s.eyebrow(x0, 12, label, size=K.NOTE, color="muted")
        s.line(x0, 21, x1, 21, "axis", 1.0)
    y = 36
    for k, st in enumerate(stages):
        x = at[st]
        sub, row = STAGE_ROWS[st]
        _stage_icon(s, st, x, y)
        if k < len(stages) - 1:
            s.line(x + 82, y + 26, x + step - 10, y + 26, "ink2", 1.3, arrow="end")
        s.add(f'<text x="{K.fmt(x)}" y="{y + 80}" font-size="{K.HEAD}" fill="{s.c("ink")}" font-weight="600">'
              f'<tspan fill="{s.c("muted")}">{k + 1}</tspan><tspan dx="7">{st}</tspan></text>')
        s.para(x, y + 99, sub, step)
        K.chip(s, x, y + 134, _grade(row), size=CHIP)
    # the three routes: one trunk from the source, one branch each, into the stage they enter
    y_foot, y0, dy = y + 147, y + 214, 30
    s.rich(at["Optics"], y0 - 38, "Three routes leave out the projection optics", color="muted")
    trunk = at["Source"] + 12
    s.line(trunk, y_foot, trunk, y0 + 2 * dy, "ink2", 1.3, dash="5 4")
    enter: dict[str, float] = {}
    for k, (label, (row, stage)) in enumerate(BYPASS.items()):
        yy, xe = y0 + dy * k, at[stage] + 12
        s.line(trunk, yy, xe, yy, "ink2", 1.3, dash="5 4")
        enter[stage] = yy
        s.rich(at["Optics"], yy - 7, label, color="ink", weight=600)
        K.chip(s, at["Optics"] + 136, yy - 11.5, _grade(row), size=CHIP)
    for stage, yy in enter.items():
        s.line(at[stage] + 12, yy, at[stage] + 12, y_foot, "ink2", 1.3, dash="5 4", arrow="end")
    return s.render()


def draw_pipeline_narrow(theme: str) -> str:
    dy, x_chip = 62, 292
    s = K.Svg(NW, 610, theme, "The seven simulation stages", PIPELINE_ALT, generator=GENERATOR, pad=2)
    first = {members[0]: label for label, members in WINGS.items()}
    y = 0.0
    for k, (st, (sub, row)) in enumerate(STAGE_ROWS.items()):
        if st in first:
            y += 8 if k else 0
            s.eyebrow(0, y + 12, first[st], size=K.NOTE, color="muted")
            y += 22
        s.line(0, y, NW, y, "axis" if st in first else "grid", 1.0)
        with s.group(transform=f"translate(0 {K.fmt(y + 10)}) scale(0.8)"):
            _stage_icon(s, st, 1, 0)
        s.add(f'<text x="78" y="{K.fmt(y + 27)}" font-size="{K.HEAD}" fill="{s.c("ink")}" font-weight="600">'
              f'<tspan fill="{s.c("muted")}">{k + 1}</tspan><tspan dx="7">{st}</tspan></text>')
        s.rich(78, y + 46, sub.replace("\n", " "))
        K.chip(s, x_chip, y + 22, _grade(row), size=CHIP)
        y += dy
    y += 12
    s.line(0, y, NW, y, "axis", 1.0)
    s.rich(0, y + 22, "Three routes leave out the projection optics", color="muted")
    y += 46
    for label, (row, stage) in BYPASS.items():
        s.rich(0, y, label, color="ink", weight=600)
        s.rich(142, y, f"enters at {stage}")
        K.chip(s, x_chip, y - 4.5, _grade(row), size=CHIP)
        y += 27
    return s.render()


PIPELINE_ALT = ("The seven stages of a simulation in a row, Source, Optics, Mask, Image, Film, Resist and Metrics, each with "
                "a small picture and its grade; dashed routes for LIGA, interference and Talbot leave the source and join at "
                "the film or resist stage without passing the optics.")
PIPELINE_CAPTION = ("<strong>Every simulation runs the same seven stages.</strong> Each stage carries its grade from the "
                    "capability matrix; three routes skip the projection optics. <em>Grades copied from the matrix.</em>")


# ---------------------------------------------------------------------------
# architecture-layers
# ---------------------------------------------------------------------------


def _module(f: str) -> str:
    """A crate entry as its Rust module name: ``aerial.rs`` -> ``aerial``, a directory -> ``math/``."""
    return f[:-3] if f.endswith(".rs") else f + "/"


def _mono_lines(words: list[str], width: float, size: float = K.NOTE, gap: int = 2) -> list[str]:
    """Module names set in lines of the monospace face (0.602 em per character), ``gap`` spaces apart."""
    room = int(width / (0.602 * size))
    lines: list[str] = []
    for w in words:
        if lines and len(lines[-1]) + gap + len(w) <= room:
            lines[-1] += " " * gap + w
        else:
            lines.append(w)
    return [ln.replace(" ", "\u00a0") for ln in lines]


def _core(s: K.Svg, y: float, w: float, x_mod: float) -> None:
    """The physics crate: its name under the amber rule, a row per block (names at ``x_mod``, or under the title), the traits."""
    s.line(0, y, w, y, "accent", 2.0)
    s.text(0, y + 26, "highuvlith-core", size=K.HEAD + 2, anchor="start", weight=600)
    s.rich(146, y + 26, "every physics computation", size=K.BODY)
    y += 42
    rows = [(title, [_module(f) for f in files]) for title, files in CORE_BLOCKS] + [("Extension traits", list(TRAITS))]
    for k, (title, names) in enumerate(rows):
        s.line(0, y, w, y, "axis" if k == len(CORE_BLOCKS) else "grid", 1.0)
        s.text(0, y + 20, title, size=K.BODY, anchor="start", weight=600)
        y += 20 if x_mod else 39
        for ln in _mono_lines(names, w - x_mod):
            s.text(x_mod, y, ln, size=K.NOTE, anchor="start", color="ink2", mono=True)
            y += 18
        y += -18 + 11


def draw_architecture(theme: str) -> str:
    s = K.Svg(W, 384, theme, "One physics crate, thin adapters", ARCH_ALT, generator=GENERATOR, pad=2)
    step, cw = 205.0, 185
    y_core = 160
    s.eyebrow(0, 12, "Front ends", size=K.NOTE, color="muted")
    for k, (name, where) in enumerate(FRONT_ENDS.items()):
        x = k * step
        s.heading(x, 22, cw, name)
        s.text(x, 65, where, size=K.NOTE, anchor="start", color="ink2", mono=True)
    s.line(K.text_width("Notebooks", K.HEAD, 600) + 6, 41, step - 8, 41, "ink2", 1.3, arrow="end")
    # Python reaches the core through the bindings crate
    xb = step + 12
    s.line(xb, 76, xb, 96, "ink2", 1.3, arrow="end")
    s.text(step, 115, "highuvlith-py", size=K.HEAD, anchor="start", weight=600)
    s.rich(step, 133, "PyO3 bindings")
    s.line(xb, 142, xb, y_core - 3, "ink2", 1.3, arrow="end")
    for k in (2, 3):
        s.line(k * step + 12, 76, k * step + 12, y_core - 3, "ink2", 1.3, arrow="end")
        s.rich(k * step + 24, 115, "links the core directly", color="muted")
    _core(s, y_core, W, 174)
    return s.render()


def draw_architecture_narrow(theme: str) -> str:
    s = K.Svg(NW, 588, theme, "One physics crate, thin adapters", ARCH_ALT, generator=GENERATOR, pad=2)
    s.eyebrow(0, 12, "Front ends", size=K.NOTE, color="muted")
    col = 210
    (nb, nb_at), (py, py_at), *linked = FRONT_ENDS.items()
    y_core = 218
    for y, name, where in ((22, nb, nb_at), (88, py, py_at)):
        s.heading(0, y, 186, name)
        s.text(0, y + 43, where, size=K.NOTE, anchor="start", color="ink2", mono=True)
        s.line(12, y + 51, 12, y + (63 if name == nb else 67), "ink2", 1.3, arrow="end")
    s.text(0, 172, "highuvlith-py", size=K.HEAD, anchor="start", weight=600)
    s.rich(0, 190, "PyO3 bindings")
    s.line(12, 198, 12, y_core - 3, "ink2", 1.3, arrow="end")
    for y, (name, where) in zip((22, 88), linked):
        s.heading(col, y, NW - col, name)
        s.text(col, y + 43, where, size=K.NOTE, anchor="start", color="ink2", mono=True)
    s.rich(col + 12, 172, "both link the core directly", color="muted")
    s.line(col, 142, col, y_core - 3, "ink2", 1.3, arrow="end")
    _core(s, y_core, NW, 0)
    return s.render()


ARCH_ALT = ("Notebooks call the Python package, which reaches the physics crate through the PyO3 bindings; the command line and "
            "the desktop app link it directly. The crate lists its modules in five rows (imaging, optics and materials, sources, "
            "processes, optimization and research) and its two traits.")
ARCH_CAPTION = ("<strong>One physics crate, thin adapters.</strong> Python and the notebooks go through the bindings, the CLI "
                "and the GUI link the core directly; nothing in a front end computes physics. "
                "<em>Schematic of the crate layout.</em>")


# ---------------------------------------------------------------------------
# power-planes
# ---------------------------------------------------------------------------


def _light_path(s: K.Svg, xs: list[float], cy: float, h: float) -> None:
    """The unfolded path: drive → plasma → half space → collector → intermediate focus → mirrors and mask → wafer."""
    ray = s.light(13.5)
    wash = s.tint(ray, 0.16)
    x_drive, x_2pi, x_col, x_if, x_w = xs
    xp = x_2pi - 62  # the plasma
    r = h / 2 - 2
    s.path(f"M{K.fmt(xp)},{K.fmt(cy - r)} a{K.fmt(r)},{K.fmt(r)} 0 0,1 0,{K.fmt(2 * r)} z", fill=s.tint(ray, 0.10), stroke="none")
    a = 0.62 * r  # half height of the collected beam at the collector
    s.polyline([(xp, cy), (x_col, cy - a), (x_if, cy), (x_col, cy + a)], "none", 0, fill=wash, close=True)
    b = 0.30 * r
    xm = (x_if + x_w) / 2
    s.polyline([(x_if, cy), (xm - 40, cy - b), (xm + 40, cy - b), (x_w, cy), (xm + 40, cy + b), (xm - 40, cy + b)], "none", 0, fill=wash, close=True)
    for sg in (-1, 1):
        s.polyline([(xp, cy), (x_col, cy + sg * a), (x_if, cy), (xm - 40, cy + sg * b), (xm + 40, cy + sg * b), (x_w, cy)], ray, 1.4)
    for deg in range(-75, 76, 25):  # emission into the half space
        c, sn = math.cos(math.radians(deg)), math.sin(math.radians(deg))
        s.line(xp + 14 * c, cy - 14 * sn, xp + 0.8 * r * c, cy - 0.8 * r * sn, ray, 1.1, arrow="end", opacity=0.9)
    s.line(x_drive, cy, xp - 10, cy, "ink", 1.6, arrow="end")
    s.circle(xp, cy, 4.5, fill="ink", stroke="none")
    s.path(f"M{K.fmt(x_col - 7)},{K.fmt(cy - a - 9)} q15,{K.fmt(a + 9)} 0,{K.fmt(2 * a + 18)} l6,0 q15,{K.fmt(-a - 9)} 0,{K.fmt(-2 * a - 18)} z",
           "mirror", sw=1.2)
    pitch = 9.6
    for k in range(11):  # four illuminator mirrors, the mask, six projection mirrors
        x = xm + (k - 5) * pitch
        if k == 4:
            s.rect(x - 1.8, cy - b - 11, 3.6, 2 * b + 22, "absorber", stroke="none")
        else:
            s.rect(x - 1.4, cy - b - 7, 2.8, 2 * b + 14, "mirror", sw=0.8)
    s.rect(x_w - 1, cy - 20, 6, 40, "substrate", sw=1.0)
    s.circle(x_if, cy, 3.4, fill="accent", stroke="none")


def draw_power_planes(theme: str) -> str:
    s = K.Svg(W, 326, theme, "The same watt, five planes", PLANES_ALT, generator=GENERATOR, pad=2)
    xs = [146.0, 292.0, 438.0, 584.0, 766.0]
    y_name, y_rows, dy = 140, 176, 66
    cy, h = 58, 104
    for k, x in enumerate(xs):
        s.line(x, 4, x, y_name - 16, "accent" if k == IF_PLANE else "axis", 1.6 if k == IF_PLANE else 1.0)
    _light_path(s, xs, cy, h)
    s.rich(0, y_name, "Plane", color="muted")
    for k, (name, x) in enumerate(zip(PLANES, xs)):
        x, anchor = (W, "end") if k == len(xs) - 1 else (x, "middle")
        s.text(x, y_name, name, size=K.BODY, anchor=anchor, weight=600, color="accent_ink" if k == IF_PLANE else "ink")
    for i, (name, ref, watts, factors) in enumerate(CHAINS):
        y = y_rows + 16 + dy * i
        s.line(0, y - 32, W, y - 32, "axis" if i == 0 else "grid", 1.0)
        s.text(0, y, name, size=K.BODY, anchor="start", weight=600)
        s.rich(0, y + 18, ref)
        half = [0.0] * len(xs)
        for k, (x, w) in enumerate(zip(xs, watts)):
            if w is None:
                continue
            half[k] = K.text_width(_watts(w), K.BODY, 600) / 2
            last = k == len(xs) - 1
            s.text(W if last else x, y, _watts(w), size=K.BODY, anchor="end" if last else "middle", weight=600)
        for a, b, label, prov, _v in factors:
            x0 = xs[a] + half[a] + 6
            x1 = (W - 2 * half[b] if b == len(xs) - 1 else xs[b] - half[b]) - 6
            s.line(x0, y - 5, x1, y - 5, "ink2", 1.1, arrow="end")
            s.rich((x0 + x1) / 2, y - 14, label, anchor="middle", color="ink")
            s.rich((x0 + x1) / 2, y + 14, prov, anchor="middle", color="muted")
    y = y_rows + dy * len(CHAINS)
    s.line(0, y - 16, W, y - 16, "axis", 1.0)
    text = "At the wafer, power = dose × area / time: the throughput model"
    s.rich(0, y + 8, text)
    K.chip(s, K.rich_width(text) + 16, y + 3.5, _grade("Dose-limited wafer throughput"), size=CHIP)
    s.rich(W, y + 8, "Schematic, not to scale", anchor="end", color="muted")
    return s.render()


def draw_power_planes_narrow(theme: str) -> str:
    s = K.Svg(NW, 492, theme, "The same watt, five planes", PLANES_ALT, generator=GENERATOR, pad=2)
    _light_path(s, [0.0, 100.0, 178.0, 262.0, 392.0], 40, 76)
    cols, half = (200, 334), 62
    for (name, ref, _w, _f), x in zip(CHAINS, cols):
        s.text(x, 108, name, size=K.BODY, weight=600)
        s.rich(x, 125, ref, anchor="middle", color="muted")
    y0, dy = 156, 70
    for k, name in enumerate(PLANES):
        y = y0 + dy * k
        hot = k == IF_PLANE
        edge = 0.0
        for (_n, _r, watts, _f), x in zip(CHAINS, cols):
            if watts[k] is None:  # this chain has no number here: its factor spans the plane, so the plane's line opens
                s.line(edge, y - 18, x - half, y - 18, "axis", 1.0)
                edge = x + half
            else:
                s.text(x, y, _watts(watts[k]), size=K.BODY, weight=600)
        s.line(edge, y - 18, NW, y - 18, "accent" if hot else "axis", 1.6 if hot else 1.0)
        s.text(0, y, name.replace("Intermediate focus", "At the IF"), size=K.BODY, anchor="start", weight=600,
               color="accent_ink" if hot else "ink")
    for (_n, _r, _w, factors), x in zip(CHAINS, cols):
        for a, b, label, prov, _v in factors:
            y = y0 + dy * (a + b) / 2 - 31
            head, _, detail = label.partition("  (")
            lines = [(head, "ink")] + ([(detail.split(",")[0], "ink")] if detail else []) + [(prov.split(";")[0], "muted")]
            for i, (line, col) in enumerate(lines):
                s.rich(x, y + 16 * (i + 1) - (8 if detail else 0) + 1, line, anchor="middle", color=col)
    y = y0 + dy * len(PLANES) - 44
    s.line(0, y, NW, y, "axis", 1.0)
    s.rich(0, y + 23, "Power = dose × area / time at the wafer")
    K.chip(s, 300, y + 18.5, _grade("Dose-limited wafer throughput"), size=CHIP)
    return s.render()


PLANES_ALT = ("An unfolded light path with five marked planes: a drive hits a plasma, which radiates into a half space; a "
              "collector focuses part of it at the intermediate focus, in amber; ten mirrors and the mask lead to the wafer. "
              "Below, tin LPP falls from 21.5 kW to 4.59 W and tin DPP from 18 kW to 0.63 W.")
PLANES_CAPTION = ("<strong>The same watt, five planes.</strong> Numbers on this site always say which plane they are in. "
                  "The two chains are the code's tin presets: η is calibrated to a reported pair, the DPP collector and étendue are "
                  "assumed, and the train of ten mirrors at 0.70 and a mask at 0.65 is illustrative. "
                  "<em>Schematic.</em>")


# ---------------------------------------------------------------------------
# Registration, generation, check
# ---------------------------------------------------------------------------


def gen_pipeline() -> list[Path]:
    return K.write_pair("pipeline-stages", draw_pipeline, OUT, narrow=draw_pipeline_narrow)


def gen_architecture() -> list[Path]:
    return K.write_pair("architecture-layers", draw_architecture, OUT, narrow=draw_architecture_narrow)


def gen_power_planes() -> list[Path]:
    return K.write_pair("power-planes", draw_power_planes, OUT, narrow=draw_power_planes_narrow)


registry.register(registry.AssetSpec(
    name="pipeline-stages", kind="strip", group="diagrams", subdir="diagrams", fmt="svg", narrow=True,
    alt=PIPELINE_ALT, caption=PIPELINE_CAPTION,
    pages=("pipeline.md", "simulator/index.md", "processes/index.md", "README.md"),
    hero_on=("simulator/index.md",), generator=gen_pipeline, platform_independent=True,
    extra={"width": {"README.md": 820}},  # the width of the README's <picture>
), module="make_pipeline_diagrams.py")

registry.register(registry.AssetSpec(
    name="architecture-layers", kind="schematic", group="diagrams", subdir="diagrams", fmt="svg", narrow=True,
    alt=ARCH_ALT, caption=ARCH_CAPTION,
    pages=("architecture.md", "extending.md", "README.md"), hero_on=("architecture.md", "extending.md"),
    generator=gen_architecture, platform_independent=True,
    extra={"width": {"README.md": 820}},  # the width of the README's <picture>
), module="make_pipeline_diagrams.py")

registry.register(registry.AssetSpec(
    name="power-planes", kind="schematic", group="diagrams", subdir="diagrams", fmt="svg", narrow=True,
    alt=PLANES_ALT, caption=PLANES_CAPTION,
    pages=("sources/index.md",), generator=gen_power_planes, platform_independent=True,
), module="make_pipeline_diagrams.py")


def check() -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    for stage, (_sub, row) in STAGE_ROWS.items():
        if matrix_parse.find(row) is None:
            errors.append(f"pipeline-stages: STAGE_ROWS[{stage!r}] names no matrix row: {row!r}")
    for label, (row, enters) in BYPASS.items():
        if matrix_parse.find(row) is None:
            errors.append(f"pipeline-stages: BYPASS[{label!r}] names no matrix row: {row!r}")
        if enters not in STAGE_ROWS:
            errors.append(f"pipeline-stages: BYPASS[{label!r}] enters unknown stage {enters!r}")
    if CORE_SRC.exists():
        listed = {f for _t, files in CORE_BLOCKS for f in files}
        present = {p.name for p in CORE_SRC.iterdir() if not p.name.startswith(".")}
        for f in sorted(listed - present):
            errors.append(f"architecture-layers: CORE_BLOCKS lists {f!r}, absent from crates/highuvlith-core/src/")
        for f in sorted(present - listed - set(CORE_INFRA)):
            errors.append(f"architecture-layers: crates/highuvlith-core/src/{f} is in no CORE_BLOCKS entry")
        for trait, f in TRAITS.items():
            if not re.search(rf"\bpub trait {trait}\b", (CORE_SRC / f).read_text(encoding="utf-8")):
                errors.append(f"architecture-layers: no `pub trait {trait}` in crates/highuvlith-core/src/{f}")
        for name, where in FRONT_ENDS.items():
            if not (REPO / where).is_dir():
                errors.append(f"architecture-layers: {name} lives in {where!r}, which does not exist")
    else:
        warnings.append("architecture-layers: crates/highuvlith-core/src/ not found; the crate layout is not checked")
    for name, _ref, watts, factors in CHAINS:
        for a, b, label, _prov, value in factors:
            got = watts[a] * value
            if abs(got / watts[b] - 1) > 0.005:
                errors.append(f"power-planes: {name}: {watts[a]:g} W {label} = {got:.4g} W, drawn as {watts[b]:g} W")
    return errors, warnings


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if "--check" in argv:
        e, w = check()
        for x in w:
            print("warning:", x)
        for x in e:
            print("error:", x)
        print(f"pipeline diagrams check: {len(e)} error(s), {len(w)} warning(s)")
        return 1 if e else 0
    only = [a for a in argv if not a.startswith("--")]
    for name, fn in (("pipeline-stages", gen_pipeline), ("architecture-layers", gen_architecture), ("power-planes", gen_power_planes)):
        if only and not any(o in name for o in only):
            continue
        for p in fn():
            print(f"wrote {registry.rel_to_repo(p)} ({p.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
