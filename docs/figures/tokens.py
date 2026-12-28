#!/usr/bin/env python3
"""The one palette / ink / typography source for every figure and for the site CSS.

Three consumers read this module and nothing else for colours:

* ``docs/figures/sim/style.py`` and every matplotlib figure script (``THEMES``,
  ``SERIES``, ``ORDINAL``, ``FIELD_ANCHORS_OKLCH``, ``DIVERGING``, ``FONT_MPL``,
  ``chip()``);
* ``docs/figures/svgkit.py`` and every scripted SVG (``theme()``, ``PUPIL``,
  ``MATERIAL``, ``GRADES``, ``FONT_SVG``, ``TYPE``, ``CHIP``);
* ``docs/stylesheets/extra.css``, whose token block between ``/* huv-tokens:start */``
  and ``/* huv-tokens:end */`` is *generated* by ``python docs/figures/tokens.py --css``
  and pinned byte-for-byte by ``docs/hooks/test_tokens.py`` (so the palette cannot fork).

The module imports nothing beyond the standard library at import time: the stdlib SVG
scripts and the CSS emitter must be able to use it without numpy or matplotlib.
``chip(ax, ...)`` draws on a matplotlib axes it is given; it imports nothing itself.

**The yellow room.** Lithography bays are lit amber because resist
does not see it. The dark scheme, the default, is that room: warm near-black surfaces and one
amber accent for the site's own voice (eyebrows, rules, the primary button, the reader's place).
Blue marks links. The violet-to-cyan spectrum is kept for one meaning, wavelength. The four
grades keep one hue each and never lend it to anything else. The light scheme is the same page
on warm paper.

Figures sit on the page as raised cards: ``THEMES[...]["surface"]`` is the card colour of
``SITE["surface"]``, so an opaque PNG and a transparent SVG look alike in the frame.

Contrast (WCAG AA: 4.5:1 text, 3:1 graphics and control outlines) is computed, not judged:
``python docs/figures/tokens.py --contrast`` prints every pair and exits 1 when one is short;
``docs/hooks/test_tokens.py`` runs it. Re-run the dataviz palette validator before changing
``SERIES``.
"""

from __future__ import annotations

import math
import sys

# ---------------------------------------------------------------------------
# Brand and grades
# ---------------------------------------------------------------------------

BRAND = {
    "violet900": "#26145f",
    "violet800": "#3a1f8f",
    "violet600": "#5b36c9",
    "violet300": "#b5a1ff",
    "cyan700": "#0e7490",
    "cyan300": "#22d3ee",
    "cyan200": "#5ee8ff",
}

#: Header rule and the λ colouring of every spectrum strip: (position 0..1, colour).
SPECTRUM = [(0.00, "#7c4dff"), (0.30, "#5b36c9"), (0.75, "#0e7490"), (1.00, "#22d3ee")]

#: slug -> (glyph, word, light, dark). The only colours ever used as chip fills/tints.
GRADES = {
    "implemented": ("✅", "Implemented", "#17703a", "#56c79c"),
    "simplified": ("🔶", "Simplified", "#a5401a", "#f0946c"),
    "theoretical": ("🧪", "Theoretical", "#6b2fa0", "#b9acf6"),
    "planned": ("🗺️", "Planned", "#1c5cab", "#7db0ee"),
}

#: glyph (with or without the U+FE0F selector) -> slug.
GLYPH_TO_GRADE = {g[0].replace("️", ""): slug for slug, g in GRADES.items()}
GRADE_ORDER = ("implemented", "simplified", "theoretical", "planned")

#: slug -> the grade's mark on a 16 x 16 grid: (path data, stroke width or 0 for a filled path, dash). The site draws
#: the same marks as CSS masks (``--huv-mark`` in extra.css; pinned by docs/hooks/test_tokens.py).
MARKS = {
    "implemented": ("M8 .8a7.2 7.2 0 1 0 0 14.4A7.2 7.2 0 0 0 8 .8Zm4 5.1-5 5.4-3-2.8 1.2-1.3 1.7 1.6L10.7 4.7Z", 0, ""),
    "simplified": ("M8 .5 15.5 8 8 15.5.5 8Zm0 2.5v10L13 8Z", 0, ""),
    "theoretical": ("M5 1h6v1.6h-.9v3.5l4 6.5A1.6 1.6 0 0 1 12.7 15H3.3a1.6 1.6 0 0 1-1.4-2.4l4-6.5V2.6H5Zm2.5 1.6v4L6 9h4L8.5 6.6v-4Z", 0, ""),
    "planned": ("M1.7 8a6.3 6.3 0 1 0 12.6 0a6.3 6.3 0 1 0-12.6 0Z", 1.7, "3 1.95"),
}

#: The accent of each section: (light, dark). Every section wears the same amber;
#: the keys stay because figure scripts ask for "the hue of section X".
SECTION_HUES = {name: ("#855200", "#e2a93f") for name in
                ("home", "history", "nodes", "future", "simulator", "reference")}

#: The seven readiness rungs, in order of distance from volume manufacturing.
RUNGS = ["In production", "Shipping", "Announced", "Demonstrated", "Roadmap", "Proposed", "Speculative"]

# ---------------------------------------------------------------------------
# Chart chrome: the figure card, its inks, grid and axis
# ---------------------------------------------------------------------------

THEMES = {
    "light": dict(surface="#ffffff", ink="#0b0b0b", ink2="#52514e", muted="#6b6a65", grid="#e1e0d9",
                  axis="#c3c2b7", band="#f0efec"),
    "dark": dict(surface="#1a1a19", ink="#f0efec", ink2="#c3c1b9", muted="#928f88", grid="#33332f",
                 axis="#615f59", band="#242422"),
}

#: Categorical slots 1–8 (identity: assign in order, never cycle). ``highuvlith.viz.style``
#: and the explorers (``explore.css``) carry the same eight hexes per theme; ``tests/docs/test_viz_tokens.py`` pins
#: that, with the checks the palette was chosen by: every line reads on its card, and neighbours, and any two of the
#: first five, stay apart for colour-blind readers.
SERIES = {
    "light": ("#2a78d6", "#eb6834", "#116c63", "#864900", "#c6669f", "#008300", "#4a3aa7", "#e34948"),
    "dark": ("#4690ea", "#e5642e", "#3accab", "#d8c740", "#d272a6", "#2e952e", "#9a8ff0", "#ec6f6f"),
}

#: Names for the eight slots (the order above), used by the schematic MATERIAL table.
SERIES_NAMES = ("blue", "orange", "aqua", "yellow", "magenta", "green", "violet", "red")

#: Areas are tints of a colour, and need no contrast of their own: these three slots mix them from the plainer hue, so
#: that metal stays gold and a spacer green.
TINTS = {
    "light": {"aqua": "#1baf7a", "yellow": "#eda100", "magenta": "#e87ba4"},
    "dark": {"aqua": "#1fab78", "yellow": "#c98f00", "magenta": "#df5f8d"},
}

#: Ordinal ramps (ordered classes such as doses): one hue, monotone lightness.
ORDINAL = {
    "light": ("#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281"),
    "dark": ("#2d68b8", "#3d82dc", "#5c9ced", "#86b8f2", "#b4d3f7"),
}

#: Documented blue ramp (steps 100..700), light -> dark; the field ramp's documented core.
FIELD_RAMP = (
    "#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5",
    "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b",
)

#: Field-ramp anchors (OKLCH L, C, h), dark -> light, for 2-D images of intensity, dose and
#: height (mode-invariant: dark = no light, light = full).
FIELD_ANCHORS_OKLCH = (
    (0.150, 0.035, 257.5), (0.197, 0.055, 257.4), (0.244, 0.075, 257.2), (0.291, 0.090, 257.1),
    (0.338, 0.103, 256.9), (0.385, 0.118, 256.7), (0.433, 0.128, 256.5), (0.480, 0.142, 256.1),
    (0.527, 0.150, 255.9), (0.575, 0.163, 255.5), (0.622, 0.161, 255.1), (0.671, 0.136, 253.8),
    (0.717, 0.118, 253.6), (0.764, 0.097, 253.2), (0.812, 0.079, 253.4), (0.858, 0.057, 254.1),
    (0.905, 0.041, 252.8), (0.950, 0.022, 253.0), (0.985, 0.008, 253.0),
)

#: Diverging pair per theme: (blue, neutral midpoint, red).
DIVERGING = {
    "light": ("#2a78d6", "#f0efec", "#e34948"),
    "dark": ("#3987e5", "#383835", "#e66767"),
}

# ---------------------------------------------------------------------------
# The pupil grammar and the schematic material fills
# ---------------------------------------------------------------------------

#: (brand hue, tint fraction) or a SERIES slot index (1-based) or a chrome key.
PUPIL = {
    "fill": ("violet600", 0.22),
    "coherent_core": ("cyan700", 0.35),
    "order0": 1,
    "order1": 2,
    "order2": 3,
    "outside": "muted",
    "support": "ink2",
}

#: Schematic fills: material -> (series name or chrome key, tint fraction into the surface).
MATERIAL = {
    "resist": ("orange", 0.30),
    "substrate": ("gray", 0.35),
    "water": ("cyan700", 0.25),
    "glass": ("blue", 0.18),
    "mirror": ("blue", 0.40),
    "absorber": ("ink", 0.85),
    "spacer": ("aqua", 0.55),
    "mandrel": ("violet", 0.40),
    "metal": ("yellow", 0.50),
}

#: One drawing vocabulary for honesty marks; every chart that uses it carries the legend.
PROVENANCE = {
    "measured": dict(fill=True),
    "calibrated": dict(fill=True, ring=True),
    "reported": dict(fill=True, alpha=0.6),
    "assumed": dict(hatch="///"),
    "announced": dict(fill=False),
    "projection": dict(fill=False, dash=(4, 3)),  # also "roadmap"
}
PROVENANCE["roadmap"] = PROVENANCE["projection"]

# ---------------------------------------------------------------------------
# Typography and the chip geometry
# ---------------------------------------------------------------------------

#: matplotlib font stack (Helvetica Neue exists on the figure machine).
FONT_MPL = ["Helvetica Neue", "Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"]
#: Hand-built SVG ``<text>``: the reader's system sans. An SVG shown through ``<img>`` cannot use the
#: page's web fonts, so naming one here would only work where it happens to be installed.
FONT_SVG = "system-ui, -apple-system, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif"
TYPE = {"svg_base": 15.5, "svg_small": 14, "svg_label": 14.5, "mpl_base_pt": 9.5, "mpl_small_pt": 8.5}
#: Shared chip geometry (CSS ``.huv-chip``, ``svgkit.chip()``, ``tokens.chip()``). On the page a chip is a tinted
#: pill, because it links to the matrix; in a figure it is the mark and the word alone, unless ``pill=True``.
CHIP = dict(pad_x=0.55, pad_y=0.08, radius=999, font_scale=0.9, weight=600, tint=0.07, tint_dark=0.15,
            border=0.35, border_dark=0.45)

# ---------------------------------------------------------------------------
# Site chrome
# ---------------------------------------------------------------------------

#: role -> (light, dark). The stylesheets name roles only; no other file holds a chrome colour.
#: Every dark value is emitted inside ``@media screen``, as Material scopes its slate palette, so
#: a page printed from the dark scheme comes out in the light values.
SITE = {
    "page": ("#f7f6f2", "#131312"),
    "chrome": ("#f1f0eb", "#0f0f0e"),           # header, sidebar, footer
    "surface": ("#ffffff", "#1a1a19"),          # cards, figure frames, callouts (= THEMES surface)
    "surface-2": ("#f1f0eb", "#222220"),        # raised again: hover, the pressed segment, table heads
    "overlay": ("#ffffff", "#232321"),          # search panel, tooltips, previews (with a shadow)
    "code": ("#fcfcfb", "#0e0e0d"),
    "border": ("#e1e0d9", "#2c2c2a"),           # hairlines that only separate
    "border-strong": ("#c9c8c0", "#3a3a37"),
    "line": ("#8b897f", "#6f6d66"),             # outlines that identify a control: 3:1
    "ink-strong": ("#0b0b0b", "#f0efec"),       # headings, table heads, the caption lead
    "ink": ("#2b2a27", "#d8d6cf"),
    "ink-2": ("#52514e", "#b6b4ac"),            # captions, cells, labels
    "ink-3": ("#686660", "#928f88"),            # eyebrows, notes, the quietest text
    "link": ("#1c5cab", "#7db0ee"),
    "accent": ("#b87400", "#e2a93f"),           # rules, markers, fills: never small text
    "accent-ink": ("#855200", "#ecbd62"),       # the accent as text
    "on-accent": ("#ffffff", "#1b1306"),        # text on an accent-ink (light) or accent (dark) fill
    "selection": ("#f3d9a4", "#5c4516"),
    "shadow": ("#281e0a29", "#00000080"),
}

#: Material's variables in terms of the roles above, the same for both schemes.
MATERIAL_VARS = {
    "default-bg-color": "page", "default-fg-color": "ink", "default-fg-color--light": "ink-3",
    "default-fg-color--lighter": "line", "default-fg-color--lightest": "border",
    "primary-fg-color": "chrome", "primary-fg-color--light": "surface-2", "primary-fg-color--dark": "chrome",
    "primary-bg-color": "ink-strong", "primary-bg-color--light": "ink-2",
    "accent-fg-color": "accent-ink", "accent-bg-color": "on-accent", "accent-bg-color--light": "on-accent",
    "typeset-color": "ink", "typeset-a-color": "link", "typeset-table-color": "border",
    "typeset-table-color--light": "surface-2",
    "code-bg-color": "code", "code-fg-color": "ink", "code-hl-color": "accent",
    "admonition-bg-color": "surface", "admonition-fg-color": "ink",
    "footer-bg-color": "chrome", "footer-bg-color--dark": "chrome", "footer-fg-color": "ink-strong",
    "footer-fg-color--light": "ink-2", "footer-fg-color--lighter": "ink-3",
    "mermaid-node-bg-color": "surface-2", "mermaid-node-fg-color": "ink", "mermaid-edge-color": "ink-3",
    "mermaid-label-bg-color": "page", "mermaid-label-fg-color": "ink",
}

#: Syntax colours on the code surface: token -> (light, dark). Comments are also italic in dark.
SYNTAX = {
    "keyword": ("#a5401a", "#f0946c"), "string": ("#17703a", "#8ecf9f"), "number": ("#7a5300", "#e6b450"),
    "function": ("#1c5cab", "#7db0ee"), "constant": ("#5b3fb5", "#b9acf6"), "special": ("#a3325f", "#e895b4"),
    "comment": ("#686660", "#928f88"), "operator": ("#52514e", "#b6b4ac"), "punctuation": ("#52514e", "#b6b4ac"),
    "generic": ("#52514e", "#b6b4ac"), "variable": ("#2b2a27", "#d8d6cf"),
}

#: Rhythm, type scale and shape tokens of the site CSS. 1 rem is 20 px in Material: body text is
#: 0.95 rem = 19 px, small text 0.72 rem = 14.4 px, micro 0.62 rem = 12.4 px.
SPACE = {"s1": "0.4rem", "s2": "0.8rem", "s3": "1.2rem", "s4": "1.6rem", "s6": "2.4rem", "s8": "3.2rem"}
FONT_SIZES = {"h1": "2.4rem", "h2": "1.45rem", "h3": "1.1rem", "h4": "0.85rem", "lead": "1.1rem", "body": "0.95rem",
              "small": "0.72rem", "micro": "0.62rem"}
SHAPE = {"measure": "33rem", "radius": "0.5rem", "radius-s": "0.25rem", "radius-pill": "999px",
         "hairline": "0.05rem", "rule": "0.15rem", "motion": "160ms"}

# ---------------------------------------------------------------------------
# Colour helpers (pure Python)
# ---------------------------------------------------------------------------


def _hex(c: str) -> tuple[int, int, int]:
    c = c.lstrip("#")
    return int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16)


def hex_to_rgb(c: str) -> tuple[float, float, float]:
    """``#rrggbb`` -> (r, g, b) in 0..1."""
    r, g, b = _hex(c)
    return r / 255, g / 255, b / 255


def mix(hex_color: str, hex_bg: str, frac: float) -> str:
    """Blend ``frac`` of ``hex_color`` into ``hex_bg`` (both ``#rrggbb``); moved from make_node_schematics.py."""
    a, b = _hex(hex_color), _hex(hex_bg)
    return "#%02x%02x%02x" % tuple(round(frac * x + (1 - frac) * y) for x, y in zip(a, b))


def _lin(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def luminance(hex_color: str) -> float:
    """Relative luminance (WCAG) of a hex colour."""
    r, g, b = hex_to_rgb(hex_color)
    return 0.2126 * _lin(r) + 0.7152 * _lin(g) + 0.0722 * _lin(b)


def contrast_ratio(a: str, b: str) -> float:
    """WCAG contrast ratio between two hex colours."""
    la, lb = luminance(a), luminance(b)
    hi, lo = max(la, lb), min(la, lb)
    return (hi + 0.05) / (lo + 0.05)


def text_on(hex_fill: str) -> str:
    """Ink for text set inside a coloured fill: near-black or white by luminance."""
    return "#0b0b0b" if luminance(hex_fill) > 0.25 else "#ffffff"


def spectrum_color(t: float) -> str:
    """Colour of the brand gradient at position ``t`` in 0..1 (linear sRGB interpolation of the stops)."""
    t = min(1.0, max(0.0, t))
    for (p0, c0), (p1, c1) in zip(SPECTRUM, SPECTRUM[1:]):
        if t <= p1:
            f = 0.0 if p1 == p0 else (t - p0) / (p1 - p0)
            return mix(c1, c0, f)
    return SPECTRUM[-1][1]


def wavelength_color(wavelength_nm: float, lo_nm: float = 13.5, hi_nm: float = 436.0, muted: str | None = None) -> str:
    """Brand-gradient colour for a wavelength on a log axis: ``hi_nm`` -> first stop, ``lo_nm`` -> last stop.

    Below ``lo_nm`` the colour fades towards ``muted`` (the X-ray end of a strip);
    above ``hi_nm`` it stays at the first stop.
    """
    if wavelength_nm >= hi_nm:
        return SPECTRUM[0][1]
    if wavelength_nm >= lo_nm or muted is None:
        t = (math.log10(hi_nm) - math.log10(max(wavelength_nm, 1e-9))) / (math.log10(hi_nm) - math.log10(lo_nm))
        return spectrum_color(min(1.0, t))
    # one decade below lo_nm the strip is fully muted
    f = min(1.0, (math.log10(lo_nm) - math.log10(max(wavelength_nm, 1e-9))) / 1.0)
    return mix(muted, SPECTRUM[-1][1], f)


# ---------------------------------------------------------------------------
# One merged theme for the SVG / matplotlib consumers
# ---------------------------------------------------------------------------


def theme(name: str) -> dict:
    """Merged THEMES + SERIES + GRADES + SECTION_HUES + PUPIL + MATERIAL for one theme.

    Keys: ``name, surface, ink, ink2, muted, grid, axis, band, series (tuple of 8),
    blue … red (the eight named slots), tints {slot name: the hue its areas are mixed from, where it differs},
    grades {slug: hex}, hues {section: hex},
    accent, accent_ink, brand {…}, pupil {fill, coherent_core, order0, order1, order2, outside, support},
    material {name: fill hex}, diverging (blue, mid, red), chip_tint, chip_border``.
    """
    if name not in THEMES:
        raise KeyError(f"unknown theme {name!r}; expected one of {tuple(THEMES)}")
    t = dict(THEMES[name])
    t["name"] = name
    t["series"] = SERIES[name]
    for slot, nm in zip(SERIES[name], SERIES_NAMES):
        t[nm] = slot
    t["gray"] = t["muted"]
    t["tints"] = TINTS[name]
    idx = 0 if name == "light" else 1
    t["accent"], t["accent_ink"] = SITE["accent"][idx], SITE["accent-ink"][idx]
    t["grades"] = {slug: g[2 + idx] for slug, g in GRADES.items()}
    t["hues"] = {sec: v[idx] for sec, v in SECTION_HUES.items()}
    t["brand"] = dict(BRAND)
    # On the dark surface the deep brand hues are too dark for strokes and tints: lift them.
    brand_t = dict(BRAND)
    if name == "dark":
        brand_t["violet600"] = BRAND["violet300"]
        brand_t["cyan700"] = BRAND["cyan300"]
    t["diverging"] = DIVERGING[name]
    t["chip_tint"] = CHIP["tint"] if name == "light" else CHIP["tint_dark"]
    t["chip_border"] = CHIP["border"] if name == "light" else CHIP["border_dark"]

    def resolve(spec):
        if isinstance(spec, int):
            return SERIES[name][spec - 1]
        if isinstance(spec, tuple):
            hue, frac = spec
            base = brand_t.get(hue) or t["tints"].get(hue) or t.get(hue)
            if base is None:
                raise KeyError(f"unknown hue {hue!r}")
            return mix(base, t["surface"], frac)
        return t[spec]

    t["pupil"] = {k: resolve(v) for k, v in PUPIL.items()}
    t["pupil_stroke"] = {"fill": brand_t["violet600"], "coherent_core": brand_t["cyan700"]}
    t["material"] = {k: resolve(v) for k, v in MATERIAL.items()}
    t["material_stroke"] = {k: (brand_t.get(v[0]) or t["tints"].get(v[0]) or t[v[0]]) for k, v in MATERIAL.items()}
    return t


def grade_of(text: str) -> str | None:
    """Slug of the first grade glyph in ``text`` (None when there is none)."""
    for ch in text:
        slug = GLYPH_TO_GRADE.get(ch)
        if slug:
            return slug
    return None


#: The grade marks of the site (``--huv-mark`` in ``extra.css``) as closed polygons in a 16 x 16 box with y
#: downwards. The second polygon of a mark is cut out of the first; "planned" is a dashed ring, no polygon.
CHIP_MARKS = {
    "implemented": ("disc", ((12, 5.9), (7, 11.3), (4, 8.5), (5.2, 7.2), (6.9, 8.8), (10.7, 4.7))),
    "simplified": (((8, 0.5), (15.5, 8), (8, 15.5), (0.5, 8)), ((8, 3), (8, 13), (13, 8))),
    "theoretical": (((5, 1), (11, 1), (11, 2.6), (10.1, 2.6), (10.1, 6.1), (14.1, 12.6), (14.2, 13.9), (12.7, 15),
                     (3.3, 15), (1.8, 13.9), (1.9, 12.6), (5.9, 6.1), (5.9, 2.6), (5, 2.6)),
                    ((7.5, 2.6), (7.5, 6.6), (6, 9), (10, 9), (8.5, 6.6), (8.5, 2.6))),
    "planned": None,
}


def _draw_mark(area, slug: str, size: float, colour: str) -> None:
    """The mark of one grade in a matplotlib ``DrawingArea`` of ``size`` points."""
    from matplotlib.patches import Circle, PathPatch  # noqa: PLC0415
    from matplotlib.path import Path  # noqa: PLC0415

    k = size / 16
    if CHIP_MARKS[slug] is None:
        area.add_artist(Circle((8 * k, 8 * k), 6.3 * k, facecolor="none", edgecolor=colour, linewidth=1.7 * k,
                               linestyle=(0, (3 / 1.7, 1.95 / 1.7)), capstyle="butt"))
        return

    def ring(points, clockwise: bool):
        turn = sum((bx - ax_) * (by + ay) for (ax_, ay), (bx, by) in zip(points, [*points[1:], points[0]]))
        points = points if (turn > 0) == clockwise else points[::-1]
        points = [(x * k, (16 - y) * k) for x, y in points]
        return Path([*points, points[0]], [Path.MOVETO] + [Path.LINETO] * (len(points) - 1) + [Path.CLOSEPOLY])

    outer, inner = CHIP_MARKS[slug]
    if outer == "disc":
        outer = [(8 + 7.2 * math.cos(math.tau * i / 72), 8 + 7.2 * math.sin(math.tau * i / 72)) for i in range(72)]
    # opposite windings: the non-zero fill rule leaves the inner shape open
    path = Path.make_compound_path(ring(list(outer), True), ring(list(inner), False))
    area.add_artist(PathPatch(path, facecolor=colour, edgecolor="none", linewidth=0))


def chip(ax, grade: str, xy, theme_: dict | str, *, size_pt: float | None = None, word: bool = True,
         ha: str = "left", va: str = "center", zorder: float = 5, outlined: bool = False, label: str | None = None, pill: bool = False):
    """Draw one grade (or rung) chip on a matplotlib axes: the site's mark and its word.

    ``grade`` is a slug (``implemented`` …), a glyph, or — with ``outlined=True`` — a
    readiness rung word (outlined slate pill, never a grade colour). A grade is its mark and
    word in the grade colour; ``pill=True`` adds the page chip's tinted outline. ``xy`` is in data
    coordinates; the chip is laid out in points so it survives any axis scale. Returns
    the annotation box. matplotlib is imported here, so reading the tokens never needs it.
    """
    from matplotlib.offsetbox import AnnotationBbox, DrawingArea, HPacker, TextArea  # noqa: PLC0415

    th = theme(theme_) if isinstance(theme_, str) else theme_
    size_pt = size_pt or TYPE["mpl_small_pt"]
    style = "solid"
    parts = []
    if outlined:
        colour, face, edge, text = th["ink2"], "none", th["axis"], label or grade
    else:
        slug = grade if grade in GRADES else grade_of(grade) or "implemented"
        colour = th["grades"][slug]
        text = label or (GRADES[slug][1] if word else "")
        face = mix(colour, th["surface"], th["chip_tint"])
        edge = mix(colour, th["surface"], th["chip_border"])
        style = (0, (3, 2)) if slug == "planned" else "solid"
        mark = 0.95 * size_pt
        area = DrawingArea(mark, mark)
        _draw_mark(area, slug, mark, colour)
        parts.append(area)
    if text:
        parts.append(TextArea(text, textprops=dict(color=colour, fontsize=size_pt, fontweight=CHIP["weight"])))
    row = HPacker(children=parts, align="center", pad=0, sep=0.36 * size_pt)
    box = AnnotationBbox(row, xy, xycoords=ax.transData, frameon=pill or outlined, zorder=zorder, annotation_clip=False,
                         box_alignment=({"left": 0.0, "center": 0.5, "right": 1.0}[ha],
                                        {"bottom": 0.0, "center": 0.5, "top": 1.0}[va]),
                         fontsize=size_pt, pad=0.0,
                         bboxprops=dict(boxstyle="round,pad=0.32,rounding_size=0.8", facecolor=face, edgecolor=edge,
                                        linewidth=0.72, linestyle=style))
    ax.add_artist(box)
    return box


# ---------------------------------------------------------------------------
# The CSS token block
# ---------------------------------------------------------------------------


def _vars(prefix: str, items, per_line: int = 5) -> str:
    items = [f"--{prefix}{k}:{v};" for k, v in items]
    return "".join("  " + " ".join(items[i:i + per_line]) + "\n" for i in range(0, len(items), per_line))


def css() -> str:
    """The token block that ``extra.css`` carries verbatim: light in ``:root``, dark for screens only."""
    stops = ",".join(f"{c} {int(round(p * 100))}%" for p, c in SPECTRUM)
    shared = [(k.replace("violet", "violet-").replace("cyan", "cyan-"), v) for k, v in BRAND.items()]
    light = [(k, v[0]) for k, v in SITE.items()] + [(slug, g[2]) for slug, g in GRADES.items()]
    dark = [(k, v[1]) for k, v in SITE.items()] + [(slug, g[3]) for slug, g in GRADES.items()]
    light += [("chip-tint", f"{int(CHIP['tint'] * 100)}%"), ("chip-border", f"{int(CHIP['border'] * 100)}%")]
    dark += [("chip-tint", f"{int(CHIP['tint_dark'] * 100)}%"), ("chip-border", f"{int(CHIP['border_dark'] * 100)}%")]
    return (
        "/* huv-tokens:start — generated by `python docs/figures/tokens.py --css`; do not edit by hand */\n"
        ":root {\n"
        + _vars("huv-", shared, 7)
        + f"  --huv-spectrum:linear-gradient(90deg,{stops});\n"
        + _vars("huv-", SPACE.items(), 6)
        + _vars("huv-fs-", FONT_SIZES.items(), 8)
        + _vars("huv-", SHAPE.items(), 7)
        + _vars("huv-", light)
        + "}\n"
        "@media screen { [data-md-color-scheme=\"slate\"] {   /* screen only: print stays light */\n"
        + _vars("huv-", dark)
        + "} }\n"
        ":root, [data-md-color-scheme] {   /* Material's variables, from the roles above */\n"
        "  --huv-section:var(--huv-accent); --huv-section-ink:var(--huv-accent-ink);\n"
        + _vars("md-", [(k, f"var(--huv-{v})") for k, v in MATERIAL_VARS.items()], 3)
        + "  --md-accent-fg-color--transparent:color-mix(in srgb,var(--huv-accent) 12%,transparent);\n"
        + _vars("md-code-hl-", [(f"{k}-color", v[0]) for k, v in SYNTAX.items()], 4)
        + "}\n"
        "@media screen { [data-md-color-scheme=\"slate\"] {\n"
        + _vars("md-code-hl-", [(f"{k}-color", v[1]) for k, v in SYNTAX.items()], 4)
        + "} }\n"
        "/* huv-tokens:end */\n"
    )


#: What --contrast checks: (ink role, surface roles, minimum ratio).
CONTRAST = [
    ("ink-strong", ("page", "chrome", "surface", "surface-2", "overlay", "code"), 7.0),
    ("ink", ("page", "surface", "surface-2", "overlay", "code"), 7.0),
    ("ink-2", ("page", "chrome", "surface", "surface-2", "overlay"), 4.5),
    ("ink-3", ("page", "chrome", "surface", "surface-2", "overlay", "code"), 4.5),
    ("link", ("page", "chrome", "surface", "surface-2", "overlay"), 4.5),
    ("accent-ink", ("page", "chrome", "surface", "surface-2", "overlay"), 4.5),
    ("accent", ("page", "chrome", "surface"), 3.0),
    ("line", ("page", "chrome", "surface", "surface-2"), 3.0),
]


def contrast_rows():
    """(scheme, foreground, background, ratio, minimum) for every pair the site relies on."""
    for i, scheme in enumerate(("light", "dark")):
        role = {k: v[i] for k, v in SITE.items()}
        for ink, grounds, floor in CONTRAST:
            for ground in grounds:
                yield scheme, ink, ground, contrast_ratio(role[ink], role[ground]), floor
        fill = role["accent-ink"] if scheme == "light" else role["accent"]
        yield scheme, "on-accent", "button fill", contrast_ratio(role["on-accent"], fill), 4.5
        yield scheme, "ink-strong", "selection", contrast_ratio(role["ink-strong"], role["selection"]), 4.5
        tint = CHIP["tint"] if scheme == "light" else CHIP["tint_dark"]
        for slug, grade in GRADES.items():
            for ground in ("page", "surface", "surface-2"):
                yield scheme, slug, f"its chip on {ground}", contrast_ratio(grade[2 + i], mix(grade[2 + i], role[ground], tint)), 4.5
        for token, pair in SYNTAX.items():
            yield scheme, f"syntax {token}", "code", contrast_ratio(pair[i], role["code"]), 4.5
        theme_ = THEMES[scheme]
        for ink in ("ink", "ink2", "muted"):
            yield scheme, f"figure {ink}", "figure surface", contrast_ratio(theme_[ink], theme_["surface"]), 4.5
    for k, colour in enumerate(SERIES["dark"], 1):
        yield "dark", f"series {k}", "figure surface", contrast_ratio(colour, THEMES["dark"]["surface"]), 3.0


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if "--css" in argv:
        sys.stdout.write(css())
        return 0
    if "--contrast" in argv:
        short = 0
        for scheme, ink, ground, ratio, floor in contrast_rows():
            bad = ratio < floor
            short += bad
            print(f"{scheme:5s} {ink:18s} on {ground:24s} {ratio:5.2f}:1  (needs {floor}){'  SHORT' if bad else ''}")
        print(f"{short} pair(s) short")
        return 1 if short else 0
    print(__doc__.split("\n\n")[0])
    print("usage: tokens.py --css | --contrast")
    return 0


if __name__ == "__main__":
    sys.exit(main())
