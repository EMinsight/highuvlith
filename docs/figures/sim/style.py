"""One visual language for every simulator-driven figure (README, site, notebooks).

Every script in ``docs/figures/sim/`` draws through this module. The palette, chrome and ramps come
from ``docs/figures/tokens.py`` — the single source the site CSS, the scripted SVGs and
``highuvlith.viz`` share — so a chart reads the same wherever it appears.

Surfaces
    Figures are drawn on a transparent background and validated against the two card surfaces they
    sit on: ``#ffffff`` and, in the dark scheme, ``#1a1a19``. They also read on github.com's
    ``#ffffff`` / ``#0d1117``.

Width and type
    A page figure is exactly ``COLUMN_PX`` = 782 px wide, the inside of a figure card in the text
    column at a 1400 px window, so a point size means the same number of pixels in every figure:
    titles 14.6 px, labels 13.2 px, ticks and notes 11.8 px, and :func:`finish` refuses text under
    ``MIN_TEXT_PX`` = 11 px. The face is the site's sans (HUV Sans, ``fonts/``): regular for
    everything, semibold for panel titles. Secondary ink for labels, primary ink for titles; text
    never wears a series colour, identity comes from the mark beside it.

The head of a panel
    :func:`finish` stacks it from the plot upwards, all of it horizontal and left-aligned with the
    axes: the unit line (the y-axis label on the left, a colour bar's label on the right), the key
    (:func:`key`), the title. Nothing is set sideways and no legend floats over the data; a line
    that has room at its end is named there (:func:`end_labels`) and needs no key.

Categorical palette (identity; assign slots in order, never cycle)
    ``tokens.SERIES``. On the dark surface every slot is 4.52-6.27:1; adjacent pairs pass in both
    schemes (worst CVD Delta E, OKLab x100, Machado 2009 protan/deutan: 9.1 light / 8.9 dark; normal
    vision 19.6 / 18.7); the first three slots also pass all-pairs under protan/deutan (scatter).
    In the light scheme aqua, yellow and magenta sit below 3:1 on white, so charts that use them
    carry direct labels. The numbers are in the figures README.

Field ramp (2D images of intensity, dose, height; mode-invariant)
    One blue hue, OKLab-interpolated through ``tokens.FIELD_ANCHORS_OKLCH``. Dark means "no light /
    no dose", light means "full" in BOTH schemes: these images depict light, so brightness carries
    the quantity. Every such image has a colour bar.

Diverging pair
    ``tokens.DIVERGING``: blue <-> red with a neutral grey midpoint (light ``#f0efec``, dark ``#383835``).

Marks and chrome
    Lines 2 px, markers >= 8 px with a 2 px surface ring, hairline solid grid on the value axis only,
    dashes only for limits, thresholds and projections. Dark chrome on its surface: ink 15.2:1,
    secondary ink 9.7:1, muted 5.4:1, axis 2.7:1, grid 1.4:1; light: 19.7, 7.9, 5.4, 1.8 and 1.3:1.

Outputs (``save_figure`` / ``render_variants``)
    A matplotlib figure -> 2x PNG (a palette PNG when 256 colours reproduce it to within ``PALETTE_ERROR``,
    metadata in the ``Source`` chunk) or SVG; an SVG *string* (svgkit) -> written verbatim, with the designed
    still derived for a two-layer animation; a *list of figures* -> an APNG (``-anim-<theme>.png``, 2x, opaque
    on the theme surface, one 8-bit palette, every frame after the first only the pixels that change), the
    resting frame as ``-still-<theme>.png`` and, with ``extra={"gif": True}``, a README GIF (1x, <= 128
    colours, no dithering, opaque on github.com's surface ``README_SURFACE``). Loop policy: APNG and GIF play
    ``ANIM_PLAYS`` (3) times and every play ends on the designed still held ``REST_HOLD_MS``. Pillow is
    imported lazily inside the writers, so ``--check`` and ``--verify`` never need it.
"""

from __future__ import annotations

import io
import math
import re
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.lines  # noqa: E402
import matplotlib.patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.transforms  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, to_rgb  # noqa: E402

_HERE = Path(__file__).resolve().parent
if str(_HERE.parent) not in sys.path:
    sys.path.insert(0, str(_HERE.parent))
import tokens  # noqa: E402

# ---------------------------------------------------------------------------
# Tokens (read from docs/figures/tokens.py)
# ---------------------------------------------------------------------------

#: The figure face: static cuts of the site's sans, built by ``fonts/make_static.py``.
FONT = "HUV Sans"
for _ttf in sorted((_HERE / "fonts").glob("HUVSans-*.ttf")):
    font_manager.fontManager.addfont(_ttf)

FONT_STACK = [FONT, *(f for f in tokens.FONT_MPL if f != FONT)]


def font_families() -> list[str]:
    """The installed members of ``FONT_STACK``, in order, ending with DejaVu Sans.

    Used as an explicit ``font.family`` list so matplotlib falls back glyph by
    glyph for the few signs the figure face lacks.
    """
    installed = {f.name for f in font_manager.fontManager.ttflist}
    fams = [f for f in FONT_STACK if f in installed]
    return fams if "DejaVu Sans" in fams else fams + ["DejaVu Sans"]


#: Logical resolution (CSS px per inch) at which sizes are specified; PNGs are
#: written at 2x this for sharp rendering on high-density screens.
LOGICAL_DPI = 100
EXPORT_SCALE = 2

#: The inside of a figure card in the site's text column at a 1400 px window, in CSS px. A page
#: figure is authored, fitted and written at this width, so its type is never scaled on a desktop
#: page; ``check_figures.py --check`` measures label sizes at it.
COLUMN_PX = 782
PAGE_WIDTH = COLUMN_PX / LOGICAL_DPI

#: Animation frames are page figures (``canvas`` + ``finish``), written at 2x like the stills and at 1x in a
#: README GIF; at most this many of them.
MAX_FRAMES = 48
ANIM_WIDTH_PX = COLUMN_PX

#: Loop policy for raster animations: play ``ANIM_PLAYS`` times, then rest on
#: the designed still. The writers append the still frame with a ``REST_HOLD_MS`` hold, so every
#: play ends on it and playback stops there. The two formats count differently: an APNG's acTL
#: ``num_plays`` is the number of plays (Pillow ``loop=3`` = three plays); a GIF's NETSCAPE2.0
#: count is the number of *repeats* after the first play (Pillow ``loop=2`` = three plays in
#: Chromium, Firefox and WebKit). ``loop=0`` would mean forever in both.
ANIM_PLAYS = 3
GIF_LOOP = ANIM_PLAYS - 1
REST_HOLD_MS = 2000

#: The page surface a README GIF is flattened onto, per theme: github.com's own, not the site's.
#: A GIF has no alpha worth the name, so it is opaque on the surface it is made for.
README_SURFACE = {"light": "#ffffff", "dark": "#0d1117"}


@dataclass(frozen=True)
class Theme:
    """Colour tokens for one page surface."""

    name: str
    surface: str
    ink: str
    ink2: str
    muted: str
    grid: str
    axis: str
    series: tuple[str, ...]
    diverging_mid: str
    band: str  # faint fill for tolerance bands / windows (mark-free areas)

    def s(self, slot: int) -> str:
        """Categorical colour for 1-based ``slot`` (fixed order, never cycled)."""
        if not 1 <= slot <= len(self.series):
            raise ValueError(f"categorical slot {slot} outside 1..{len(self.series)}")
        return self.series[slot - 1]

    @property
    def grades(self) -> dict[str, str]:
        """Grade colours of this theme (slug -> hex), for chips drawn with ``tokens.chip``."""
        return tokens.theme(self.name)["grades"]


def _theme(name: str) -> Theme:
    t = tokens.THEMES[name]
    return Theme(name=name, surface=t["surface"], ink=t["ink"], ink2=t["ink2"], muted=t["muted"], grid=t["grid"],
                 axis=t["axis"], series=tuple(tokens.SERIES[name]), diverging_mid=tokens.DIVERGING[name][1], band=t["band"])


LIGHT = _theme("light")
DARK = _theme("dark")
THEMES = (LIGHT, DARK)
#: Lines drawn on a field take these colours in both schemes: the ramp of a field is the same in both, and too dark
#: for the light scheme's slots 3 and 4.
ON_FIELD = DARK

#: Ordinal ramps (ordered classes such as doses): one hue, monotone lightness,
#: validated with the palette checker's --ordinal mode on each surface. Light
#: mode runs light -> dark (more = darker); dark mode runs dark -> light.
ORDINAL = tokens.ORDINAL


def ordinal(theme: "Theme", n: int) -> list[str]:
    """``n`` (<= 5) evenly spaced steps of the theme's ordinal ramp, low -> high."""
    ramp = ORDINAL[theme.name]
    if not 1 <= n <= len(ramp):
        raise ValueError(f"ordinal ramp has {len(ramp)} validated steps, asked for {n}")
    if n == 1:
        return [ramp[2]]
    return [ramp[round(i * (len(ramp) - 1) / (n - 1))] for i in range(n)]

#: Documented blue ramp (steps 100..700), light -> dark.
BLUE_RAMP = tokens.FIELD_RAMP

# Field-ramp anchors (OKLCH L, C, h), dark -> light.
_FIELD_ANCHORS_OKLCH = tokens.FIELD_ANCHORS_OKLCH


# ---------------------------------------------------------------------------
# Colour maths (OKLab <-> sRGB) for the ramps
# ---------------------------------------------------------------------------


def _lin_to_srgb(c: float) -> float:
    c = min(1.0, max(0.0, c))
    return 12.92 * c if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055


def _srgb_to_lin(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def oklab_to_rgb(lab: tuple[float, float, float]) -> tuple[float, float, float]:
    """OKLab -> gamma-encoded sRGB in [0, 1] (clipped)."""
    L, a, b = lab
    l_ = (L + 0.3963377774 * a + 0.2158037573 * b) ** 3
    m_ = (L - 0.1055613458 * a - 0.0638541728 * b) ** 3
    s_ = (L - 0.0894841775 * a - 1.2914855480 * b) ** 3
    r = 4.0767416621 * l_ - 3.3077115913 * m_ + 0.2309699292 * s_
    g = -1.2684380046 * l_ + 2.6097574011 * m_ - 0.3413193965 * s_
    bb = -0.0041960863 * l_ - 0.7034186147 * m_ + 1.7076147010 * s_
    return (_lin_to_srgb(r), _lin_to_srgb(g), _lin_to_srgb(bb))


def rgb_to_oklab(rgb: tuple[float, float, float]) -> tuple[float, float, float]:
    """Gamma-encoded sRGB in [0, 1] -> OKLab."""
    r, g, b = (_srgb_to_lin(c) for c in rgb)
    l_ = (0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b) ** (1 / 3)
    m_ = (0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b) ** (1 / 3)
    s_ = (0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b) ** (1 / 3)
    return (
        0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_,
        1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_,
        0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_,
    )


def _oklch_to_oklab(lch: tuple[float, float, float]) -> tuple[float, float, float]:
    L, C, h = lch
    return (L, C * math.cos(math.radians(h)), C * math.sin(math.radians(h)))


def _ramp_from_oklab(anchors: Sequence[tuple[float, float, float]], name: str, n: int = 256) -> LinearSegmentedColormap:
    """Colormap interpolated linearly in OKLab through ``anchors`` (evenly spaced)."""
    k = len(anchors) - 1
    colours = []
    for i in range(n):
        t = i / (n - 1) * k
        j = min(int(t), k - 1)
        f = t - j
        lab = tuple(anchors[j][c] * (1 - f) + anchors[j + 1][c] * f for c in range(3))
        colours.append(oklab_to_rgb(lab))  # type: ignore[arg-type]
    return LinearSegmentedColormap.from_list(name, colours, N=n)


def field_cmap() -> LinearSegmentedColormap:
    """Mode-invariant single-hue ramp for 2D fields: dark = 0, light = maximum."""
    return _ramp_from_oklab([_oklch_to_oklab(a) for a in _FIELD_ANCHORS_OKLCH], "huv_field")


def diverging_cmap(theme: Theme) -> LinearSegmentedColormap:
    """blue <-> neutral <-> red, interpolated in OKLab (equal arms)."""
    blue = rgb_to_oklab(to_rgb(theme.s(1)))
    red = rgb_to_oklab(to_rgb(theme.s(8)))
    mid = rgb_to_oklab(to_rgb(theme.diverging_mid))
    return _ramp_from_oklab([blue, mid, red], f"huv_div_{theme.name}")


def mix(a: str, b: str, t: float) -> str:
    """sRGB mix of two hex colours (t = 0 -> a, 1 -> b)."""
    ra, rb = to_rgb(a), to_rgb(b)
    return "#%02x%02x%02x" % tuple(round(255 * (x * (1 - t) + y * t)) for x, y in zip(ra, rb))


def sci(value: float, digits: int = 2) -> str:
    """Readable number for labels: plain for 0.01..1e4, mathtext ``a×10^b`` otherwise."""
    if value == 0 or not math.isfinite(value):
        return f"{value:g}"
    if 1e-2 <= abs(value) < 1e4:
        return f"{float(f'{value:.3g}'):g}"
    exp = int(math.floor(math.log10(abs(value))))
    mant = value / 10 ** exp
    if round(mant, digits - 1) >= 10:
        mant /= 10
        exp += 1
    return rf"${mant:.{digits - 1}f}\times10^{{{exp}}}$"


def chip(ax, grade: str, xy, theme: Theme, **kw):
    """A grade / rung chip on ``ax`` with the shared CHIP geometry (see ``tokens.chip``)."""
    return tokens.chip(ax, grade, xy, theme.name, **kw)


# ---------------------------------------------------------------------------
# matplotlib setup
# ---------------------------------------------------------------------------

#: Points per logical (CSS) pixel: every size below is thought of in pixels.
PX = 72 / LOGICAL_DPI
BASE_PT = tokens.TYPE["mpl_base_pt"]
SMALL_PT = tokens.TYPE["mpl_small_pt"]
TITLE_PT = 10.5
MIN_TEXT_PX = 11.0
LINE_PT = 2.0 * PX
HAIR_PT = 1.0 * PX
MARKER_PT = 8.4 * PX
RING_PT = 2.0 * PX


def rc(theme: Theme) -> dict[str, object]:
    """rcParams for ``theme`` (transparent background, recessive chrome)."""
    return {
        "font.family": font_families(),
        "font.sans-serif": FONT_STACK,
        "font.size": BASE_PT,
        "axes.titlesize": TITLE_PT,
        "axes.titleweight": "semibold",
        "axes.titlelocation": "left",
        "axes.titlepad": 8.0,
        "axes.titlecolor": theme.ink,
        "axes.labelsize": SMALL_PT,
        "axes.labelcolor": theme.ink2,
        "axes.labelpad": 5.0,
        "axes.edgecolor": theme.axis,
        "axes.linewidth": HAIR_PT,
        "axes.facecolor": "none",
        "axes.grid": False,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.prop_cycle": matplotlib.cycler(color=list(theme.series)),
        "grid.color": theme.grid,
        "grid.linewidth": HAIR_PT,
        "grid.linestyle": "-",
        "hatch.linewidth": 0.9 * PX,
        "xtick.color": theme.axis,
        "ytick.color": theme.axis,
        "xtick.labelcolor": theme.ink2,
        "ytick.labelcolor": theme.ink2,
        "xtick.labelsize": SMALL_PT,
        "ytick.labelsize": SMALL_PT,
        "xtick.major.size": 4.0 * PX,
        "ytick.major.size": 4.0 * PX,
        "xtick.major.pad": 4.0 * PX,
        "ytick.major.pad": 6.0 * PX,
        "xtick.major.width": HAIR_PT,
        "ytick.major.width": HAIR_PT,
        "xtick.minor.size": 0.0,
        "ytick.minor.size": 0.0,
        "lines.linewidth": LINE_PT,
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
        "lines.markersize": MARKER_PT,
        "lines.markeredgewidth": RING_PT,
        "legend.frameon": False,
        "legend.fontsize": SMALL_PT,
        "legend.labelcolor": theme.ink2,
        "legend.handlelength": 1.5,
        "legend.handletextpad": 0.6,
        "legend.columnspacing": 1.5,
        "legend.borderaxespad": 0.2,
        "figure.facecolor": "none",
        "figure.edgecolor": "none",
        "figure.dpi": LOGICAL_DPI,
        "figure.max_open_warning": 0,  # an animation draws all its frames before the writer closes them
        "savefig.facecolor": "none",
        "savefig.edgecolor": "none",
        "savefig.transparent": True,
        "image.interpolation": "nearest",
        "image.interpolation_stage": "data",  # an image then shows the steps of its ramp and nothing in between
        "mathtext.default": "regular",
        "mathtext.fontset": "custom",
        "mathtext.rm": FONT,
        "mathtext.it": FONT,
        "mathtext.bf": f"{FONT}:semibold",
        "mathtext.sf": FONT,
        "mathtext.fallback": "stixsans",
        "text.color": theme.ink,
        "text.hinting": "none",
        "svg.fonttype": "path",
        "svg.hashsalt": "highuvlith-sim",
    }


@contextmanager
def use(theme: Theme) -> Iterator[Theme]:
    """Context manager applying ``theme``'s rcParams."""
    with matplotlib.rc_context(rc(theme)):
        yield theme


def style_axes(ax, theme: Theme, grid: str | None = "y") -> None:
    """Recessive axes: a hairline grid on the value axis and a baseline, no box.

    ``grid`` names the value axis (``"y"``, ``"x"`` for horizontal bars, ``"both"`` for a map of two
    quantities). The axis that has a grid needs neither spine nor tick marks; the other keeps both.
    """
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(theme.axis)
    if grid:
        ax.grid(True, axis=grid, color=theme.grid, linewidth=HAIR_PT, linestyle="-")
    if grid in ("y", "both"):
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", which="both", length=0)
    if grid in ("x", "both"):
        ax.tick_params(axis="x", which="both", length=0)
    if grid == "x":
        ax.spines["bottom"].set_visible(False)


def image_axes(ax, theme: Theme) -> None:
    """Axes that frame a 2D field: a hairline frame, ticks outside."""
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_color(theme.axis)
        ax.spines[side].set_linewidth(HAIR_PT)


def bare(ax) -> None:
    """Hide everything but the data of ``ax`` (a drawing in data coordinates, not a chart)."""
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def halo(theme: Theme, width_px: float = 3.0) -> list:
    """Path effects that keep a label legible where a line or the grid passes under it."""
    from matplotlib import patheffects  # noqa: PLC0415

    return [patheffects.withStroke(linewidth=width_px * PX, foreground=theme.surface)]


def canvas(height_px: float):
    """A page figure laid out by hand in CSS pixels: ``(fig, ground)``.

    ``ground`` covers the figure with x to the right and y **down** from the top-left corner, one data unit
    per pixel, for text and rules; :func:`place` puts a chart at a pixel box. ``finish`` keeps the canvas as it
    is, and refuses content that runs over its edge.
    """
    fig = plt.figure(figsize=(PAGE_WIDTH, height_px / LOGICAL_DPI))
    ground = fig.add_axes([0, 0, 1, 1], zorder=-1)
    bare(ground)
    ground.set_xlim(0, COLUMN_PX)
    ground.set_ylim(height_px, 0)
    fig._huv_canvas = height_px
    return fig, ground


def place(fig, x: float, y: float, w: float, h: float, **kw):
    """Axes at the pixel box ``(x, y, w, h)`` of a :func:`canvas` figure, measured from the top-left corner."""
    height = fig._huv_canvas
    return fig.add_axes([x / COLUMN_PX, 1 - (y + h) / height, w / COLUMN_PX, h / height], **kw)


def pupil_disk(ax, theme: Theme, *, fill=None, extent: float = 1.0, sigma: float | None = None,
               sigma_inner: float | None = None, poles: Sequence[tuple[float, float, float]] | None = None,
               coherent: float | None = None, support: float | None = None, rim: bool = True, threshold: float = 0.0,
               zorder: float = 2.0) -> dict:
    """A binary pupil on ``ax`` in the look of ``svgkit.pupil`` (one pupil vocabulary on the site).

    The source region is a flat ``tokens.theme(theme)["pupil"]["fill"]`` with a
    ``pupil_stroke`` outline, the pupil rim (radius 1 = NA) is a ``ink2`` circle and the
    optional ``support`` circle (radius in pupil units, normally 1 + σ) is dashed in the pupil
    ``support`` colour. The region is either

    * ``fill``: a sampled 2-D array (an engine ``pupil_fill``, rows = y, first row = bottom,
      covering ``[-extent, extent]²``) drawn where it exceeds ``threshold``, outlined by its
      contour; or
    * a drawn shape: ``sigma`` (a conventional disc), ``sigma`` + ``sigma_inner`` (annular),
      ``poles`` = ``[(sx, sy, radius), …]`` in pupil units.

    ``coherent`` adds the near-coherent core tint (radius in pupil units). The axes get an
    equal aspect; limits and ticks are the caller's. Returns the theme's pupil palette.
    """
    from matplotlib.colors import ListedColormap  # noqa: PLC0415
    from matplotlib.patches import Circle, Wedge  # noqa: PLC0415

    t = tokens.theme(theme.name)
    pal, stroke = t["pupil"], t["pupil_stroke"]
    edge = dict(edgecolor=stroke["fill"], linewidth=HAIR_PT, zorder=zorder)
    if fill is not None:
        a = np.asarray(fill, dtype=float)
        on = a > threshold
        ax.imshow(np.ma.masked_where(~on, np.ones_like(a)), origin="lower", extent=[-extent, extent, -extent, extent],
                  cmap=ListedColormap([pal["fill"]]), vmin=0, vmax=1, interpolation="nearest", zorder=zorder)
        if on.any() and not on.all():
            ny, nx = a.shape
            xs = np.linspace(-extent, extent, nx)
            ys = np.linspace(-extent, extent, ny)
            ax.contour(xs, ys, on.astype(float), levels=[0.5], colors=[stroke["fill"]], linewidths=HAIR_PT,
                       zorder=zorder + 0.05)
    elif poles:
        for sx, sy, pr in poles:
            ax.add_patch(Circle((sx, sy), pr, facecolor=pal["fill"], **edge))
    elif sigma is not None and sigma_inner is not None:
        ax.add_patch(Wedge((0, 0), sigma, 0, 360, width=sigma - sigma_inner, facecolor=pal["fill"], **edge))
    elif sigma is not None:
        ax.add_patch(Circle((0, 0), sigma, facecolor=pal["fill"], **edge))
    if coherent:
        ax.add_patch(Circle((0, 0), coherent, facecolor=pal["coherent_core"], edgecolor=stroke["coherent_core"],
                            linewidth=HAIR_PT, zorder=zorder + 0.1))
    if support:
        ax.add_patch(Circle((0, 0), support, facecolor="none", edgecolor=pal["support"], linestyle=(0, (4, 3)),
                            linewidth=HAIR_PT * 1.2, zorder=zorder + 0.2))
    if rim:
        ax.add_patch(Circle((0, 0), 1.0, facecolor="none", edgecolor=theme.ink2, linewidth=1.6 * 72 / LOGICAL_DPI,
                            zorder=zorder + 0.3))
    ax.set_aspect("equal")
    return pal


class _BesideImage:
    """Axes locator: a strip of fixed pixel width beside one or more image axes, exactly as tall as they are."""

    def __init__(self, axes, gap_px: float, width_px: float):
        self.axes, self.gap_px, self.width_px = axes, gap_px, width_px

    def __call__(self, cax, renderer):  # noqa: ARG002 - the locator protocol
        fig = cax.figure
        boxes = [a.get_position(original=False) for a in self.axes]
        to_fig = LOGICAL_DPI * fig.get_figwidth()
        return matplotlib.transforms.Bbox.from_extents(
            max(b.x1 for b in boxes) + self.gap_px / to_fig, min(b.y0 for b in boxes),
            max(b.x1 for b in boxes) + (self.gap_px + self.width_px) / to_fig, max(b.y1 for b in boxes))


def colorbar(fig, mappable, ax, theme: Theme, label: str, *, gap_px: float = 8.0, width_px: float = 9.0, **kw):
    """A slim colour bar beside ``ax`` (or beside a row of axes), exactly as tall as the image.

    Its label joins the unit line above the last axes instead of standing on its side. ``kw`` goes to
    ``fig.colorbar`` (``ticks``, ``extend``, ``format`` …).
    """
    axes = [a for a in (ax if isinstance(ax, (list, tuple)) or hasattr(ax, "ravel") else [ax])]
    host = axes[-1]
    cax = host.inset_axes([1.02, 0.0, 0.04, 1.0])
    cax.set_axes_locator(_BesideImage(axes, gap_px, width_px))
    cb = fig.colorbar(mappable, cax=cax, **kw)
    cb.outline.set_edgecolor(theme.axis)
    cb.outline.set_linewidth(HAIR_PT)
    cax.tick_params(which="both", colors=theme.axis, labelcolor=theme.ink2, labelsize=SMALL_PT, width=HAIR_PT,
                    length=3.0 * PX, pad=3.0 * PX)
    cax.minorticks_off()
    cax._huv_bar = True
    if label:
        text = host.text(1.0, 1.0, label, ha="right", va="baseline", fontsize=SMALL_PT, color=theme.ink2)
        host._huv_bar_label = (text, cax)
    return cb


def _offset(ax, dx_px: float = 0.0, dy_px: float = 0.0, base=None):
    """``base`` transform shifted by a fixed screen offset in logical pixels."""
    from matplotlib.transforms import offset_copy  # noqa: PLC0415

    return offset_copy(base if base is not None else ax.transData, fig=ax.figure,
                       x=dx_px * PX, y=dy_px * PX, units="points")


def limit_line(ax, value: float, theme: Theme, label: str | None = None, axis: str = "x", where: float = 0.98,
               side: str = "left", va: str = "top", gap_px: float = 5.0, **kw):
    """Dashed reference line (a limit / threshold / projection) with its name beside it.

    The name is horizontal: for a vertical line (``axis="x"``) it stands on ``side`` of the line at the
    height ``where`` (axes fraction); for a horizontal one it sits above (``va="bottom"``) or below the
    line, ending (``side="left"``) or starting at ``where``. Break a long name with a newline.
    """
    line_kw = dict(color=theme.ink2, linewidth=HAIR_PT * 1.3, linestyle=(0, (4, 3)), zorder=1.5)
    line_kw.update(kw)
    text_kw = dict(color=theme.ink2, fontsize=SMALL_PT, ha="right" if side == "left" else "left", va=va,
                   linespacing=1.25, path_effects=halo(theme), zorder=6)
    if axis == "x":
        ax.axvline(value, **line_kw)
        if label:
            dx = -gap_px if side == "left" else gap_px
            return ax.text(value, where, label, transform=_offset(ax, dx, 0, ax.get_xaxis_transform()), **text_kw)
    else:
        ax.axhline(value, **line_kw)
        if label:
            dy = gap_px if va == "bottom" else -gap_px
            return ax.text(where, value, label, transform=_offset(ax, 0, dy, ax.get_yaxis_transform()), **text_kw)
    return None


def pointers(ax, xs: Sequence[float], colors: Sequence[str], theme: Theme) -> None:
    """Small triangles standing on the x axis at ``xs``: a limit of each series, in that series' colour."""
    for x, color in zip(xs, colors):
        ax.plot([x], [0.0], transform=_offset(ax, 0, 5.5, ax.get_xaxis_transform()), linestyle="none", marker="^",
                markersize=9.0 * PX, markerfacecolor=color, markeredgecolor=theme.surface, markeredgewidth=1.2 * PX,
                clip_on=False, zorder=5)


def mask_strip(ax, spans: Sequence[tuple[float, float]], theme: Theme, label: str | None = "absorber",
               height_px: float = 6.0) -> None:
    """The mask above its image: the absorber intervals ``spans`` as blocks along the upper edge of the plot.

    The image is dark under a block. ``label`` names the strip in the right margin.
    """
    low = 1.0 - height_px / (ax.get_position().height * ax.figure.get_figheight() * LOGICAL_DPI)
    for a, b in spans:
        ax.add_patch(matplotlib.patches.Rectangle((a, low), b - a, 1.0 - low, transform=ax.get_xaxis_transform(),
                                                  facecolor=theme.axis, linewidth=0, zorder=2))
    if label:
        ax.text(1.0, (1.0 + low) / 2, label, transform=_offset(ax, 8.0, 0, ax.transAxes), ha="left",
                va="center_baseline", fontsize=SMALL_PT, color=theme.ink2)


def scales(ax, theme: Theme, *rows: tuple[str, Sequence[tuple[float, str]]], pitch_px: float = 16.0) -> None:
    """Several scales under one x axis: each row is ``(unit, [(x, label), …])``, the first one next to the axis.

    The unit stands to the left of its row, so the axis needs no label and no second line on top of the plot.
    """
    ax.set_xticks([x for x, _label in rows[0][1]], [""] * len(rows[0][1]))
    ax.minorticks_off()
    for k, (unit, marks) in enumerate(rows):
        drop = -11.0 - pitch_px * k  # the lowest label of the y axis hangs beside the first row
        kw = dict(fontsize=SMALL_PT, color=theme.ink2, va="top")
        ax.text(0.0, 0.0, unit, transform=_offset(ax, -8.0, drop, ax.transAxes), ha="right", **kw)
        for x, label in marks:
            ax.text(x, 0.0, label, transform=_offset(ax, 0.0, drop, ax.get_xaxis_transform()), ha="center", **kw)


def note(ax, xy, text: str, theme: Theme, dx_px: float = 0.0, dy_px: float = 0.0, *, leader: bool = False, **kw):
    """A short annotation at ``xy`` (data coordinates) moved by a pixel offset, in secondary ink.

    ``leader`` ties it back to the point with a hairline. The halo keeps it legible over the grid.
    """
    kw.setdefault("color", theme.ink2)
    kw.setdefault("fontsize", SMALL_PT)
    kw.setdefault("ha", "left" if dx_px > 0 else "right" if dx_px < 0 else "center")
    kw.setdefault("va", "center" if dy_px == 0 else "bottom" if dy_px > 0 else "top")
    kw.setdefault("linespacing", 1.25)
    kw.setdefault("path_effects", halo(theme))
    kw.setdefault("zorder", 6)
    arrow = dict(arrowstyle="-", color=theme.muted, lw=HAIR_PT, shrinkA=2, shrinkB=4) if leader else None
    return ax.annotate(text, xy, xytext=(dx_px * PX, dy_px * PX), textcoords="offset points", annotation_clip=False,
                       arrowprops=arrow, **kw)


def end_label(ax, x: float, y: float, text: str, theme: Theme, dx_px: float = 7.0, dy_px: float = 0.0, **kw):
    """Direct label at a line end, in secondary ink (never the series colour)."""
    kw.setdefault("ha", "left")
    kw.setdefault("va", "center")
    return note(ax, (x, y), text, theme, dx_px, dy_px, **kw)


def _spread(wanted: Sequence[float], gaps: Sequence[float]) -> list[float]:
    """Positions as close as possible to ``wanted`` whose neighbours keep the given distance.

    ``gaps[i]`` is the room item ``i`` needs (its own height); two neighbours stay half the sum of
    theirs apart. Overlapping runs are pushed apart around their common centre.
    """
    order = sorted(range(len(wanted)), key=lambda i: wanted[i])
    clusters = [[i] for i in order]

    def spans(cl):
        off, at = [0.0], 0.0
        for a, b in zip(cl, cl[1:]):
            at += (gaps[a] + gaps[b]) / 2
            off.append(at)
        base = sum(wanted[i] - o for i, o in zip(cl, off)) / len(cl)
        return [base + o for o in off]

    k = 0
    while k < len(clusters) - 1:
        low, high = clusters[k], clusters[k + 1]
        if spans(high)[0] - spans(low)[-1] < (gaps[low[-1]] + gaps[high[0]]) / 2 - 1e-9:
            clusters[k:k + 2] = [low + high]
            k = max(0, k - 1)
        else:
            k += 1
    placed = [0.0] * len(wanted)
    for cl in clusters:
        for i, y in zip(cl, spans(cl)):
            placed[i] = y
    return placed


def _curve_color(ax, x: float, y: float, default: str) -> str:
    """Colour of the curve that has a vertex at a data point (within 2 px), else ``default``."""
    point, reach, found = ax.transData.transform((x, y)), 2.0 * ax.figure.dpi / LOGICAL_DPI, default
    for line in ax.get_lines():
        if line.get_linestyle() == "None" or not len(line.get_xydata()):
            continue
        gap = float(np.nanmin(np.hypot(*(line.get_transform().transform(line.get_xydata()) - point).T)))
        if gap < reach:
            reach, found = gap, line.get_color()
    return found


def end_labels(ax, items, theme: Theme, min_gap_px: float = 15.0, dx_px: float = 8.0, column: float | None = None, **kw):
    """Direct labels for several line ends without collisions.

    ``items`` is a list of ``(x, y, text)`` in data coordinates. Labels keep their natural heights where
    possible; overlapping ones are spread apart around their common centre and get a hairline leader, in the
    colour of the curve, back to their line end. ``column`` sets all of them flush at that axes fraction instead
    of beside their points (points inside the plot, labels in its margin); their leaders are grey, since a long
    coloured one would read as a curve. A label of several lines takes that many times ``min_gap_px``.
    :func:`finish` places them again once the layout is final.
    """
    props = dict(color=theme.ink2, fontsize=SMALL_PT, va="center", ha="left", linespacing=1.2,
                 path_effects=halo(theme), zorder=6)
    props.update(kw)
    notes = [ax.annotate(text, (x, y), xytext=(dx_px * PX, 0), textcoords="offset points", annotation_clip=False, **props)
             for x, y, text in items]
    ax.figure.canvas.draw()
    # the leaders are lines in figure inches: they join two points that are only known on the final layout
    leaders = [ax.add_artist(matplotlib.lines.Line2D([], [], transform=ax.figure.dpi_scale_trans, clip_on=False,
                                                     color=_curve_color(ax, x, y, theme.axis) if column is None else theme.axis,
                                                     linewidth=HAIR_PT, zorder=props["zorder"] - 1)) for x, y, _text in items]
    rooms = [min_gap_px * (1 + text.count("\n") * 0.93) for _x, _y, text in items]

    def place() -> None:
        scale = ax.figure.dpi / LOGICAL_DPI
        points = [ax.transData.transform((x, y)) / scale for x, y, _t in items]
        edge = None if column is None else ax.transAxes.transform((column, 0))[0] / scale
        side = 1 if dx_px >= 0 else -1
        for ann, leader, (px, py), got in zip(notes, leaders, points, _spread([p[1] for p in points], rooms)):
            dx, dy = dx_px if edge is None else edge + dx_px - px, got - py
            ann.set_position((dx * PX, dy * PX))
            far = abs(dy) > 2.5 or abs(dx) > abs(dx_px) + 6
            ends = ([px + 3 * side, px + dx - 2 * side], [py, got]) if far else ([], [])
            leader.set_data(*([c / LOGICAL_DPI for c in v] for v in ends))

    place()
    _on_layout(ax.figure, place)
    return notes


def dot(ax, x, y, color: str, theme: Theme, size_px: float = 8.4, zorder: float = 3, marker: str = "o",
        filled: bool = True, **kw):
    """Marker(s) ``size_px`` across; a filled one has a 2 px surface ring around it, so that it stays legible over
    lines, and an open one is drawn a pixel larger, which makes the two look alike."""
    kw = dict(clip_on=False, markersize=(size_px + (2.0 if filled else -0.6)) * PX,
              markerfacecolor=color if filled else theme.surface, markeredgecolor=theme.surface if filled else color,
              markeredgewidth=RING_PT if filled else 1.6 * PX) | kw
    return ax.plot(x, y, linestyle="none", marker=marker, zorder=zorder, **kw)


class RoundedBar(matplotlib.patches.Patch):
    """A thin bar from ``base`` to ``value`` with a 4 px rounded data end.

    Geometry is computed in display space at draw time (so it survives any
    layout change, log axes, and the 2x export): thickness and corner radius
    are in logical pixels, the baseline end stays square.
    """

    def __init__(self, pos: float, value: float, base: float, thickness_px: float, radius_px: float,
                 horizontal: bool, **kw):
        super().__init__(**kw)
        self._geom = (pos, value, base, thickness_px, radius_px, horizontal)

    def get_transform(self):
        return matplotlib.transforms.IdentityTransform()

    def get_path(self):
        from matplotlib.path import Path as MPath

        pos, value, base, thickness_px, radius_px, horizontal = self._geom
        scale = self.figure.dpi / LOGICAL_DPI if self.figure is not None else 1.0
        trans = self.axes.transData
        half = thickness_px * scale / 2
        if horizontal:
            (b, c) = trans.transform((base, pos))
            (v, _) = trans.transform((value, pos))
        else:
            (c, b) = trans.transform((pos, base))
            (_, v) = trans.transform((pos, value))
        sgn = 1.0 if v >= b else -1.0
        r = min(radius_px * scale, half, abs(v - b))
        # (along, across) outline: baseline square, rounded corners at the data end
        pts = [(b, c - half), (v - sgn * r, c - half), (v, c - half), (v, c - half + r),
               (v, c + half - r), (v, c + half), (v - sgn * r, c + half), (b, c + half), (b, c - half)]
        codes = [MPath.MOVETO, MPath.LINETO, MPath.CURVE3, MPath.CURVE3, MPath.LINETO, MPath.CURVE3,
                 MPath.CURVE3, MPath.LINETO, MPath.CLOSEPOLY]
        verts = pts if horizontal else [(a, bb) for (bb, a) in pts]
        return MPath(verts, codes)


def rounded_bars(ax, positions, values, color: str, theme: Theme, thickness_px: float = 18.0,
                 horizontal: bool = True, base: float = 0.0, radius_px: float = 4.0, zorder: float = 2):
    """Thin bars (<= 24 px) growing from one baseline with a 4 px rounded data end.

    On a log value axis pass a positive ``base``. Non-finite / non-positive-on-log
    values are skipped (the caption or table carries them). Axis limits are not
    updated: set them explicitly.
    """
    bars = []
    for pos, val in zip(positions, values):
        if val is None or not math.isfinite(val):
            continue
        bar = RoundedBar(pos, val, base, thickness_px, radius_px, horizontal, facecolor=color,
                         edgecolor="none", linewidth=0, zorder=zorder)
        ax.add_patch(bar)
        bars.append(bar)
    return bars


# ---------------------------------------------------------------------------
# The house layout: panel heads, and the figure fitted to the column
# ---------------------------------------------------------------------------


def _on_layout(fig, place: Callable[[], None]) -> None:
    """Have :func:`finish` call ``place`` whenever the axes have moved (labels placed in screen space)."""
    if not hasattr(fig, "_huv_placers"):
        fig._huv_placers = []
    fig._huv_placers.append(place)


def key(ax, handles=None, labels=None, *, ncol: int | None = None, **kw):
    """The key of a panel: one row (or few) between its title and its plot, left-aligned with the axes.

    Handles and labels default to the artists that carry a label. ``finish`` fits the number of columns to
    the width of the axes unless ``ncol`` is given.
    """
    if handles is None:
        handles, labels = ax.get_legend_handles_labels()
    elif labels is None:
        labels = [h.get_label() for h in handles]
    ax._huv_key = dict(handles=list(handles), labels=list(labels), ncol=ncol, kw=kw)


def _draw_key(ax, theme: Theme, lift_px: float, room_px: float, renderer) -> float:
    """(Re)build the key of ``ax`` with its bottom ``lift_px`` above the axes; returns its height in px."""
    spec = ax._huv_key
    k = ax.figure.dpi / LOGICAL_DPI
    counts = [spec["ncol"]] if spec["ncol"] else range(len(spec["labels"]), 0, -1)
    for n in counts:
        opts = dict(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=n, borderpad=0.0, borderaxespad=0.0,
                    labelspacing=0.35, bbox_transform=_offset(ax, 0, lift_px, ax.transAxes))
        opts.update(spec["kw"])
        leg = ax.legend(spec["handles"], spec["labels"], **opts)
        leg.set_zorder(6)
        box = leg.get_window_extent(renderer)
        if box.width / k <= room_px + 2 or n == 1:
            break
    return max(box.height / k, 16.5 * math.ceil(len(spec["labels"]) / n) - 4.0)


_LETTER = re.compile(r"^\(([a-z])\)\s*")
_UPRIGHT = (90, 270)
#: Line height of small text. Heads are stacked by it and not by the ink of their words, so that the
#: titles of neighbouring panels share a baseline.
_LINE_PX = 14.0


def _lettered(text: str) -> str:
    """A title with its panel letter, "(a)", in the regular weight: the letter is an address, not part of the title."""
    m = _LETTER.match(text)
    return rf"$\mathrm{{({m.group(1)})}}$  " + text[m.end():] if m else text


def heading(ground, x: float, y: float, text: str, theme: Theme, **kw):
    """A panel title on the ground of a :func:`canvas` figure, for panels that are not one pair of axes."""
    return ground.text(x, y, _lettered(text), **(dict(fontsize=TITLE_PT, fontweight="semibold", color=theme.ink) | kw))


def key_row(ground, x: float, y: float, handles, labels, **kw):
    """One key for several panels, on the ground of a :func:`canvas` figure: a row centred on pixel height ``y``."""
    leg = ground.legend(handles, labels, **(dict(loc="center left", bbox_to_anchor=(x, y), bbox_transform=ground.transData,
                                                 ncol=len(labels), borderpad=0.0, borderaxespad=0.0) | kw))
    ground.legend_ = None  # the axes keep one legend only: as an artist of the ground a key stays beside the next one
    ground.add_artist(leg)
    return leg


def swatch(color: str, theme: Theme, kind: str = "line", *, filled: bool = True, size_px: float = 8.4):
    """A handle for a key: ``"line"``, ``"dash"`` (a limit), ``"box"`` or any matplotlib marker."""
    from matplotlib.lines import Line2D  # noqa: PLC0415
    from matplotlib.patches import Patch  # noqa: PLC0415

    if kind == "line":
        return Line2D([], [], color=color, linewidth=LINE_PT)
    if kind == "dash":
        return Line2D([], [], color=color, linewidth=HAIR_PT * 1.3, linestyle=(0, (4, 3)))
    if kind == "box":
        return Patch(facecolor=color, edgecolor="none")
    return Line2D([], [], linestyle="none", marker=kind, markersize=(size_px if filled else size_px - 0.6) * PX,
                  markerfacecolor=color if filled else theme.surface, markeredgecolor=color,
                  markeredgewidth=0.0 if filled else 1.6 * PX)


def table(ground, y: float, columns: Sequence[tuple[float, str, str]], rows: Sequence[tuple[dict | None, Sequence[str]]],
          theme: Theme, *, row_px: float = 24.0, right: float = COLUMN_PX) -> float:
    """A small table on the ground of a :func:`canvas` figure; returns the y of its lower edge.

    ``columns`` are ``(x, ha, heading)``; a row is ``(mark, cells)``, where ``mark`` holds the line kwargs of the
    mark in front of the name (``None`` for no mark). The rules run from the first column to ``right``.
    """
    left = min(c[0] for c in columns)
    marked = any(mark for mark, _cells in rows)
    for k, (x, ha, name) in enumerate(columns):
        ground.text(x + (16 if marked and k == 0 else 0), y + 12, name, ha=ha, fontsize=SMALL_PT, color=theme.ink2)
    y += 20
    for mark, cells in rows:
        ground.plot([left, right], [y, y], color=theme.grid, linewidth=HAIR_PT, solid_capstyle="butt")
        if mark:
            ground.plot([left + 5], [y + row_px / 2], **(dict(linestyle="none", marker="o", markersize=MARKER_PT,
                                                              markeredgewidth=0) | mark))
        for k, ((x, ha, _name), cell) in enumerate(zip(columns, cells)):
            ground.text(x + (16 if marked and k == 0 else 0), y + row_px / 2 + 4.5, cell, ha=ha, fontsize=SMALL_PT,
                        color=theme.ink)
        y += row_px
    return y


def _wrap(artist, width_px: float, renderer, k: float) -> None:
    """Break the artist's text at spaces so that it fits ``width_px``, with lines of similar length."""
    if not hasattr(artist, "_huv_text"):
        artist._huv_text = artist.get_text()
    source = artist._huv_text
    artist.set_text(source)
    if "\n" in source or artist.get_window_extent(renderer).width / k <= width_px:
        return
    words = source.split(" ")

    def lines_for(limit: float) -> list[str]:
        lines, line = [], words[0]
        for word in words[1:]:
            artist.set_text(f"{line} {word}")
            if artist.get_window_extent(renderer).width / k <= limit:
                line = f"{line} {word}"
            else:
                lines.append(line)
                line = word
        return lines + [line]

    best = lines_for(width_px)
    for limit in (width_px * f for f in (0.92, 0.84, 0.76, 0.68, 0.6)):  # as narrow as the line count allows
        trial = lines_for(limit)
        if len(trial) > len(best):
            break
        best = trial
    artist.set_text("\n".join(best))


def wrap(artist, width_px: float) -> float:
    """Break a text artist at spaces to fit ``width_px``; returns the height it then takes, in pixels."""
    fig = artist.get_figure()
    renderer, k = fig.canvas.get_renderer(), fig.dpi / LOGICAL_DPI
    _wrap(artist, width_px, renderer, k)
    return artist.get_window_extent(renderer).height / k


def text_width(artist) -> float:
    """Width of a drawn text or chip, in pixels (to set the next thing beside it)."""
    fig = artist.get_figure()
    return artist.get_window_extent(fig.canvas.get_renderer()).width * LOGICAL_DPI / fig.dpi


def _unit_line(ax):
    """The y label of ``ax`` when it goes above the plot, else ``None``."""
    unit = ax.yaxis.label
    if unit.get_text() and ax.yaxis.get_visible() and not getattr(ax, "_huv_keep_ylabel", False) and (
            unit.get_rotation() in _UPRIGHT or getattr(unit, "_huv_unit", False)):
        return unit
    return None


def _unit_rows(ax) -> int:
    """Text lines between the plot and its key or title: the unit and the name of the colour bar share them."""
    texts = [t.get_text() for t in (_unit_line(ax), getattr(ax, "_huv_bar_label", (None,))[0]) if t is not None]
    return max((1 + t.count("\n") for t in texts), default=0)


def _head(ax, theme: Theme, renderer, unit_rows: int) -> None:
    """Stack the unit line, the key and the title of one axes above it.

    ``unit_rows`` is the largest number of unit lines in the row of panels the axes stand in: a panel without one
    leaves the room empty, so that the titles of the row share a baseline.
    """
    k = ax.figure.dpi / LOGICAL_DPI
    box = ax.get_window_extent(renderer)
    room = box.width / k
    family = [*ax._twinned_axes.get_siblings(ax), *ax.child_axes]
    top = 0.0  # what already stands on the upper edge: a second x axis, its ticks and its label
    for a in family:
        if a.xaxis.get_visible() and (a.xaxis.get_ticks_position() == "top" or a.xaxis.get_label_position() == "top"):
            ext = a.xaxis.get_tightbbox(renderer)
            if ext is not None:
                top = max(top, (ext.y1 - box.y1) / k)
    lift = top + 6.0

    unit = _unit_line(ax)
    if unit is not None:
        unit._huv_unit = True
        right = ax.yaxis.get_label_position() == "right"
        unit.set(rotation=0, ha="right" if right else "left", va="baseline", rotation_mode="default")
        ax.yaxis.set_label_coords(1.0 if right else 0.0, 1.0, transform=_offset(ax, 0, lift + 3.0, ax.transAxes))
        if not right:
            _wrap(unit, max(room, 90.0), renderer, k)
    bar = getattr(ax, "_huv_bar_label", None)
    if bar is not None:
        text, cax = bar
        edge = cax.get_tightbbox(renderer).x1
        text.set_transform(_offset(ax, (edge - box.x1) / k, lift + 3.0, ax.transAxes))
    if unit_rows:
        lift += _LINE_PX * unit_rows + 6.0
    if getattr(ax, "_huv_key", None):
        lift += _draw_key(ax, theme, lift, room, renderer) + 7.0
    for title in (ax._left_title, ax.title, ax._right_title):
        if not title.get_text():
            continue
        if not hasattr(title, "_huv_text"):
            title.set_text(_lettered(title.get_text()))
        _wrap(title, max(room, 120.0), renderer, k)
        ax._set_title_offset_trans((lift + (2.0 if unit_rows or getattr(ax, "_huv_key", None) else 3.0)) * PX)


def _legible(fig) -> None:
    """Refuse a figure that carries text under ``MIN_TEXT_PX`` (subscripts inside a label are exempt)."""
    from matplotlib.text import Text  # noqa: PLC0415

    small = sorted({(round(t.get_fontsize() / PX, 1), t.get_text()[:40]) for t in fig.findobj(Text)
                    if t.get_visible() and t.get_text().strip() and t.get_fontsize() / PX < MIN_TEXT_PX - 0.01})
    if small:
        raise ValueError("text under %g px: %s" % (MIN_TEXT_PX, "; ".join(f"{s} px {t!r}" for s, t in small[:6])))


def _whole(fig, box) -> None:
    """Refuse a canvas whose content ``box`` (inches) runs over an edge, where the file would cut it off."""
    width, height = fig.get_size_inches()
    over = {"left": -box.x0, "right": box.x1 - width, "lower": -box.y0, "upper": box.y1 - height}
    edge = max(over, key=over.get)
    if over[edge] * LOGICAL_DPI > 0.5:
        raise ValueError(f"the drawing runs {over[edge] * LOGICAL_DPI:.1f} px over the {edge} edge of its canvas")


def finish(fig, theme: Theme, *, width_px: float = COLUMN_PX, margin_px: float = 1.0):
    """Give a drawn figure the house layout: a head on every panel, then exactly ``width_px`` wide.

    The figure is widened or narrowed until everything in it (labels included) spans the column; the height
    is whatever the content takes. All type therefore keeps its size, and every figure on the site ends at the
    same two edges. :func:`save_figure` writes the box computed here.
    """
    fig.set_dpi(LOGICAL_DPI * EXPORT_SCALE)
    renderer = fig.canvas.get_renderer()
    target = (width_px - 2 * margin_px) / LOGICAL_DPI
    place = getattr(fig, "_huv_placers", [])

    def layout() -> matplotlib.transforms.Bbox:
        fig.canvas.draw()
        panels = [(ax, round(ax.get_window_extent(renderer).y1 / EXPORT_SCALE)) for ax in fig.axes
                  if ax.get_visible() and not getattr(ax, "_huv_bar", False)]
        for ax, edge in panels:
            _head(ax, theme, renderer, max(_unit_rows(other) for other, top in panels if abs(top - edge) <= 1))
        for fn in place:
            fn()
        return fig.get_tightbbox(renderer)

    layout()
    if hasattr(fig, "_huv_canvas"):
        _whole(fig, layout())
        _legible(fig)
        fig._huv_box = matplotlib.transforms.Bbox.from_extents(0, 0, fig.get_figwidth() + 5e-6,
                                                               fig.get_figheight() + 5e-6)
        return fig
    width, content = fig.get_figwidth(), layout().width
    slope = 1.0
    for _ in range(8):
        miss = target - content
        if abs(miss) * LOGICAL_DPI < 0.25:
            break
        step = miss / slope
        fig.set_figwidth(max(1.0, width + step))
        now = layout().width
        slope = (now - content) / step if abs(now - content) > 1e-6 else 0.0
        width, content = fig.get_figwidth(), now
        if not 0.2 < slope < 5.0:
            break  # the content does not follow the figure width (a lone image): it is centred below
    box = layout()
    _legible(fig)
    fig.set_layout_engine("none")
    per_in = LOGICAL_DPI * EXPORT_SCALE
    x0 = round((box.x0 + box.x1 - width_px / LOGICAL_DPI) / 2 * per_in)
    y0, y1 = math.floor((box.y0 - 0.02) * per_in), math.ceil((box.y1 + 0.02) * per_in)
    hair = 1e-3 / per_in  # the writer truncates to whole pixels: stay clear of the boundary
    fig._huv_box = matplotlib.transforms.Bbox.from_extents(
        x0 / per_in, y0 / per_in, (x0 + width_px * EXPORT_SCALE) / per_in + hair, y1 / per_in + hair)
    return fig


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

#: A drawing is stored as a palette PNG when the palette reproduces it to within the first number of 8-bit steps
#: per channel on average, and to within the second for all but the third, a share of its pixels; otherwise it
#: stays truecolour.
PALETTE_ERROR = (1.0, 8.0, 0.006)
#: An opaque colour with at least this many pixels belongs to a flat area or to a ramp, not to a soft edge.
FLAT_PX = 200


def _colours(img):
    """The colours of ``img`` (RGBA) as packed integers: the distinct ones, where each pixel finds its own, and
    how many pixels each covers."""
    rgba = np.asarray(img).astype(np.uint32)
    rgba[rgba[..., 3] == 0] = 0  # what lies under full transparency is never seen
    packed = (rgba[..., 0] << 24 | rgba[..., 1] << 16 | rgba[..., 2] << 8 | rgba[..., 3]).ravel()
    return np.unique(packed, return_inverse=True, return_counts=True)


def _palette(colours, counts, colours_max: int, *, force: bool = False):
    """``(palette, entry of each colour)`` for the packed ``colours``, or None where ``colours_max`` entries would show.

    The colours of flat areas and the steps of a field image's ramp cover many pixels each and get entries of
    their own, so that a gradient shows no bands: up to three quarters of the palette, fewer when the soft edges
    of lines and letters need the room. The rest is clustered: a weighted k-means on the premultiplied colours,
    started from the ones reproduced worst. Deterministic. ``force`` settles for the best one found.
    """
    table = np.stack([(colours >> s) & 255 for s in (24, 16, 8, 0)], axis=1).astype(np.float64)
    alpha = table[:, 3:] / 255
    pre = np.concatenate([table[:, :3] * alpha, table[:, 3:]], axis=1)

    def nearest(centres):
        best, which = np.full(len(pre), np.inf), np.zeros(len(pre), dtype=np.int64)
        for start in range(0, len(centres), 64):
            d = ((pre[:, None, :] - centres[None, start:start + 64, :]) ** 2).sum(axis=2)
            j = d.argmin(axis=1)
            v = d[np.arange(len(pre)), j]
            better = v < best
            best[better], which[better] = v[better], start + j[better]
        return best, which

    def cluster(exact: int):
        """The palette with the ``exact`` most frequent colours kept, and how far it stays from the drawing."""
        centres = pre[common[:exact]]
        dist, _w = nearest(centres)
        while len(centres) < colours_max:  # add the colours the palette reproduces worst, a few at a time
            pick = np.argsort(-dist * weight, kind="stable")[: min(16, colours_max - len(centres))]
            fresh = pre[pick]
            centres = np.concatenate([centres, fresh])
            dist = np.minimum(dist, ((pre[:, None, :] - fresh[None, :, :]) ** 2).sum(axis=2).min(axis=1))
        for _ in range(10):
            _d, which = nearest(centres)
            total = np.bincount(which, weights=weight, minlength=colours_max)
            total[:exact] = 0
            for c in range(4):
                mean = np.bincount(which, weights=weight * pre[:, c], minlength=colours_max) / np.maximum(total, 1e-9)
                centres[:, c] = np.where(total > 0, mean, centres[:, c])
        a = np.clip(np.round(centres[:, 3]), 0, 255)
        rgb = np.where(a[:, None] > 0, centres[:, :3] * 255 / np.maximum(a[:, None], 1), 0)
        palette = np.concatenate([np.clip(np.round(rgb), 0, 255), a[:, None]], axis=1)
        snapped = np.concatenate([palette[:, :3] * palette[:, 3:] / 255, palette[:, 3:]], axis=1)
        _d, which = nearest(snapped)
        off = np.abs(pre - snapped[which])
        worst = np.maximum(off[:, :3], np.abs(off[:, :3] - off[:, 3:])).max(axis=1)
        mean, most, share = PALETTE_ERROR
        return palette, which, max(np.average(worst, weights=counts) / mean,
                                   np.average(worst > most, weights=counts) / share)

    palette, which = table, np.arange(len(colours))
    if len(colours) > colours_max:
        weight = np.sqrt(counts.astype(np.float64))
        flat = (counts >= FLAT_PX) & ((table[:, 3] == 255) | (table[:, 3] == 0))
        common = np.lexsort((-counts, ~flat))
        best = np.inf
        for exact in sorted({max(48, min(int(flat.sum()), colours_max * k // 16)) for k in (12, 9, 6, 3)}, reverse=True):
            found = cluster(exact)
            if found[2] < best:
                palette, which, best = found
            if best <= 1.0:
                break
        if best > 1.0 and not force:
            return None
    order = np.lexsort((palette[:, 0], palette[:, 1], palette[:, 2], palette[:, 3]))
    rank = np.empty(len(order), dtype=np.int64)
    rank[order] = np.arange(len(order))
    return palette[order].astype(np.uint8), rank[which].astype(np.uint8)


def _palette_image(entries, size: tuple[int, int], palette):
    """The palette image whose pixels, in reading order, are the ``entries`` of ``palette``."""
    from PIL import Image  # noqa: PLC0415

    out = Image.fromarray(entries.reshape(size[1], size[0]), mode="P")
    out.putpalette(palette[:, :3].tobytes())
    return out


def _to_palette(img, colours_max: int = 256):
    """``img`` (RGBA) as an 8-bit palette image with alpha, or None where ``colours_max`` colours would show."""
    colours, inverse, counts = _colours(img)
    found = _palette(colours, counts, colours_max) if len(colours) <= 60_000 else None
    if found is None:
        return None
    palette, which = found
    out = _palette_image(which[inverse], img.size, palette)
    out.info["transparency"] = palette[:, 3].tobytes()
    return out


def _write_png(buf: bytes, meta: dict[str, str], colours_max: int = 256) -> bytes:
    """Re-encode a matplotlib PNG: a palette image where that is visually lossless, text metadata, full zlib effort."""
    from PIL import Image, PngImagePlugin  # noqa: PLC0415 - Pillow only where a PNG is written

    img = Image.open(io.BytesIO(buf))
    img.load()
    small = _to_palette(img.convert("RGBA"), colours_max) if colours_max else None
    kw = {}
    if small is not None:
        img, kw["transparency"] = small, small.info["transparency"]
    info = PngImagePlugin.PngInfo()
    for k, v in meta.items():
        info.add_text(k, v)
    out = io.BytesIO()
    img.save(out, format="PNG", optimize=True, pnginfo=info, **kw)
    return out.getvalue()


def save_figure(fig, path: Path, meta: dict[str, str] | None = None, fmt: str = "png", *, palette: int = 256) -> Path:
    """Write ``fig`` to ``path`` and close it: a 2x PNG, a matplotlib SVG, or — when ``fig`` is a string —
    that SVG text verbatim (svgkit output). A figure that went through :func:`finish` is written in the
    box computed there, any other is cropped to its content. A PNG gets a palette of at most ``palette``
    colours where the eye cannot tell; 0 keeps every colour."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = dict(meta or {})
    if isinstance(fig, str):
        path.write_text(fig, encoding="utf-8")
        return path
    box = getattr(fig, "_huv_box", None)
    crop = dict(bbox_inches="tight", pad_inches=0.08) if box is None else dict(bbox_inches=box, pad_inches=0)
    if fmt == "svg":
        fig.savefig(path, format="svg", metadata={"Title": meta.get("Title", path.stem), "Date": None}, **crop)
    else:
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=LOGICAL_DPI * EXPORT_SCALE, **crop)
        path.write_bytes(_write_png(buf.getvalue(), meta, palette))
    plt.close(fig)
    return path


def _frame_image(fig, scale: float):
    """Render ``fig`` at ``scale`` × LOGICAL_DPI as a Pillow RGBA image (figure left open)."""
    from PIL import Image  # noqa: PLC0415

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=LOGICAL_DPI * scale, bbox_inches=None)
    img = Image.open(buf)
    img.load()
    return img.convert("RGBA")


def _durations(duration_ms: int | Sequence[int], n: int) -> list[int]:
    """One duration per frame: a single value repeated, or a storyboard list (padded with its last value)."""
    if isinstance(duration_ms, (list, tuple)):
        d = [int(v) for v in duration_ms][:n]
        return d + [d[-1] if d else 100] * (n - len(d))
    return [int(duration_ms)] * n


def _rest_on_still(images: list, durations: list[int], still_frame: int, plays: int) -> tuple[list, list[int]]:
    """The loop policy: every play ends on the designed still, held ``REST_HOLD_MS``.

    When the still is the last frame its duration is raised to the hold; otherwise a copy of the
    still frame is appended with the hold, so playback stops on it after the last play. With
    ``plays=0`` (loop forever, the old behaviour) nothing is added.
    """
    if plays == 0 or not images:
        return images, durations
    if still_frame % len(images) == len(images) - 1:
        return images, durations[:-1] + [max(durations[-1], REST_HOLD_MS)]
    return images + [images[still_frame]], durations + [REST_HOLD_MS]


def _flatten(images: list, surface: str) -> list:
    """RGBA frames composited onto an opaque ``surface`` (RGB), so every frame can share one palette."""
    from PIL import Image  # noqa: PLC0415

    base = Image.new("RGBA", images[0].size, surface)
    return [Image.alpha_composite(base, im).convert("RGB") for im in images]


def _shared_palette(flat: list, colours_max: int) -> list:
    """The opaque frames ``flat`` on one palette of ``colours_max`` colours, counted over all of them."""
    found = [_colours(im.convert("RGBA")) for im in flat]
    colours, where = np.unique(np.concatenate([f[0] for f in found]), return_inverse=True)
    counts = np.bincount(where, weights=np.concatenate([f[2] for f in found]))
    palette, which = _palette(colours, counts, colours_max, force=True)
    return [_palette_image(which[np.searchsorted(colours, own)[inverse]], im.size, palette)
            for (own, inverse, _n), im in zip(found, flat)]


def _save_apng(path: Path, images: list, durations: list[int], *, surface: str, plays: int, meta: dict[str, str]) -> Path:
    """An APNG flattened onto ``surface``; after the first frame each one holds only the pixels that change.

    A pixel that stays as it is points to a transparent palette entry and is blended over the frame before, so
    that axes and labels are stored once. That halves the file, which pays for frames at 2x.
    """
    from PIL import PngImagePlugin  # noqa: PLC0415

    same = 255
    flat = _shared_palette(_flatten(images, surface), same)
    palette = np.zeros((256, 3), dtype=np.uint8)
    used = np.array(flat[0].getpalette(), dtype=np.uint8).reshape(-1, 3)[:same]
    palette[: len(used)] = used
    entries = [np.asarray(im) for im in flat]
    changes = [entries[0]] + [np.where(b == a, same, b).astype(np.uint8) for a, b in zip(entries, entries[1:])]
    first, *rest = (_palette_image(e, flat[0].size, palette) for e in changes)
    info = PngImagePlugin.PngInfo()
    for k, v in meta.items():
        info.add_text(k, v)
    first.save(path, format="PNG", save_all=True, append_images=rest, duration=durations, loop=plays, optimize=True,
               pnginfo=info, transparency=same, disposal=0, blend=1)
    return path


def _save_gif(path: Path, images: list, durations: list[int], *, surface: str, plays: int) -> Path:
    """A GIF (<= 128 colours, no dithering) flattened onto ``surface``; ``plays`` per the loop policy."""
    g = _shared_palette(_flatten(images, surface), 128)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    kw = {} if plays == 1 else {"loop": 0 if plays == 0 else plays - 1}
    g[0].save(path, format="GIF", save_all=True, append_images=g[1:], duration=durations, optimize=True,
              disposal=1, **kw)
    if path.stat().st_size > 1024 * 1024:
        print(f"  note  {path.name} is {path.stat().st_size / 1024:.0f} KB (> 1 MB): reduce to 36 frames before "
              "touching resolution or colours")
    return path


def write_frames(frames: Sequence, stem_anim: Path, stem_still: Path, *, theme_name: str, still_frame: int = 0,
                 duration_ms: int | Sequence[int] = 100, gif: Path | None = None, meta: dict[str, str] | None = None,
                 frames_limit: int | None = None, plays: int = ANIM_PLAYS, gif_surface: str | None = None) -> list[Path]:
    """The APNG / still / GIF writer (Pillow imported here, never at module level).

    ``frames`` is a list of finished matplotlib figures (:func:`finish`), ``ANIM_WIDTH_PX`` CSS px wide;
    at most ``MAX_FRAMES``. Writes ``stem_anim`` (an APNG at 2x, stored as .png), ``stem_still`` (frame
    ``still_frame`` at 2x, transparent, through the PNG optimiser) and, when ``gif`` is given, a
    README GIF at 1x with <= 128 colours and no dithering. Every figure is closed afterwards.
    ``duration_ms`` is one value or one per frame (a storyboard's holds).

    Loop policy: the APNG and the GIF play ``plays`` times (default ``ANIM_PLAYS`` = 3; ``0`` =
    forever) and every play ends on the designed still held ``REST_HOLD_MS`` (appended as one
    extra frame when ``still_frame`` is not the last), so playback stops on the still.

    The animation frames are flattened onto the theme surface and share **one** 8-bit palette, counted
    over all of them: an APNG stores a single palette, and a frame can only say what changed against an
    opaque one. So the APNG and the GIF are opaque while the designed still keeps its alpha. The GIF is
    flattened onto ``gif_surface`` when given (``render_variants`` passes ``README_SURFACE[theme]``,
    github.com's page colour), else onto the theme surface.
    """
    frames = list(frames)
    if frames_limit:
        frames = frames[:frames_limit]
    if not frames:
        raise ValueError("write_frames: no frames")
    if len(frames) > MAX_FRAMES:
        raise ValueError(f"write_frames: {len(frames)} frames; the budget is {MAX_FRAMES}")
    still_frame = max(0, min(still_frame, len(frames) - 1))
    stem_anim, stem_still = Path(stem_anim), Path(stem_still)
    stem_anim.parent.mkdir(parents=True, exist_ok=True)
    meta = dict(meta or {})
    # the designed still at 2x, straight from its figure (before the frames are rasterised)
    still_buf = io.BytesIO()
    frames[still_frame].savefig(still_buf, format="png", dpi=LOGICAL_DPI * EXPORT_SCALE, bbox_inches=None)
    stem_still.write_bytes(_write_png(still_buf.getvalue(), {**meta, "Title": stem_still.stem}))
    durations = _durations(duration_ms, len(frames))
    images = [_frame_image(f, EXPORT_SCALE) for f in frames]
    small = [_frame_image(f, 1.0) for f in frames] if gif is not None else []
    for f in frames:
        plt.close(f)
    w, _h = images[0].size
    if w != ANIM_WIDTH_PX * EXPORT_SCALE:
        print(f"  note  {stem_anim.name}: frames are {w} px wide, not {ANIM_WIDTH_PX * EXPORT_SCALE}")
    surface = _theme(theme_name).surface
    held, times = _rest_on_still(images, durations, still_frame, plays)
    out = [_save_apng(stem_anim, held, times, surface=surface, plays=plays, meta={**meta, "Title": stem_anim.stem}),
           stem_still]
    if gif is not None:
        held, times = _rest_on_still(small, durations, still_frame, plays)
        out.append(_save_gif(Path(gif), held, times, surface=gif_surface or surface, plays=plays))
    return out


def write_gif(frames: Sequence, path: Path, *, theme_name: str, duration_ms: int | Sequence[int] = 100,
              frames_limit: int | None = None, plays: int = ANIM_PLAYS, still_frame: int = -1,
              surface: str | None = None) -> Path:
    """A README GIF alone (<= 128 colours, no dithering) for an animated SVG whose site form is vector.

    Same rasterisation as :func:`write_frames` (1x, flattened onto ``surface`` or the theme surface,
    one palette) and the same loop policy (``plays``, resting on ``still_frame``,
    by default the last frame), without the APNG and the raster still: the spec's still is its SVG still.
    """
    frames = list(frames)[: frames_limit or None]
    if not frames or len(frames) > MAX_FRAMES:
        raise ValueError(f"write_gif: {len(frames)} frames; the budget is 1..{MAX_FRAMES}")
    durations = _durations(duration_ms, len(frames))
    images = [_frame_image(f, 1.0) for f in frames]
    for f in frames:
        plt.close(f)
    still_frame = still_frame % len(images)
    images, durations = _rest_on_still(images, durations, still_frame, plays)
    return _save_gif(Path(path), images, durations, surface=surface or _theme(theme_name).surface, plays=plays)


def write_crop(src: Path, dst: Path, box: tuple[float, float, float, float], meta: dict[str, str] | None = None, *,
               palette: int = 256) -> Path:
    """Write the pixel box (x, y, w, h) of a rendered PNG, or the sub-viewBox of an SVG, as ``dst``."""
    src, dst = Path(src), Path(dst)
    if src.suffix == ".svg":
        import svgkit  # noqa: PLC0415

        dst.write_text(svgkit._crop_svg(src.read_text(encoding="utf-8"), box), encoding="utf-8")
        return dst
    from PIL import Image  # noqa: PLC0415

    x, y, w, h = (int(round(v)) for v in box)
    img = Image.open(src)
    img.load()
    out = io.BytesIO()
    img.crop((x, y, x + w, y + h)).save(out, format="PNG")
    dst.write_bytes(_write_png(out.getvalue(), dict(meta or {}), palette))
    return dst


def render_variants(draw: Callable[[object, Theme], object], data: object, out_stem: Path,
                    meta: dict[str, str] | None = None, fmt: str = "png", *, spec=None,
                    crops: dict[str, tuple[float, float, float, float]] | None = None,
                    frames_limit: int | None = None) -> list[Path]:
    """Draw ``data`` once per theme and write every variant of the spec.

    ``draw`` may return a matplotlib figure (PNG / SVG), an SVG string (written verbatim;
    for a two-layer animation the still is derived with ``svgkit.still_of``), or a list of
    figures (the APNG / still / GIF set). ``crops`` = {crop: box} also writes
    ``<stem>-<crop>-<theme>.<ext>`` from the rendered output.

    README GIFs (``extra["gif"]`` and ``extra["readme_frames"]``) are flattened onto
    ``README_SURFACE[theme]`` (github.com's page colour) unless the spec sets ``extra["gif_surface"]``;
    an SVG animation's README frames rest on ``extra["readme_still_frame"]`` (default: the last).
    ``extra["palette"]`` is the most colours a PNG may have (0: all of them, for pictures shown as evidence).
    """
    import registry  # noqa: PLC0415

    out_stem = Path(out_stem)
    out_dir = out_stem.parent.parent if spec is not None and getattr(spec, "subdir", "") else out_stem.parent
    palette = spec.extra.get("palette", 256) if spec is not None else 256
    paths: list[Path] = []
    for theme in THEMES:
        with use(theme):
            result = draw(data, theme)
        if isinstance(result, str):
            main = registry.main_file(spec, theme.name, out_dir) if spec is not None else Path(f"{out_stem}-{theme.name}.svg")
            paths.append(save_figure(result, main, meta, "svg"))
            if spec is not None and spec.narrow:
                with use(theme):
                    twin = spec.extra["draw_narrow"](data, theme)
                paths.append(save_figure(twin, registry.narrow_file(spec, theme.name, out_dir), meta, "svg"))
            if spec is not None and registry.is_animated(spec):
                import svgkit  # noqa: PLC0415

                still = registry.still_file(spec, theme.name, out_dir)
                still.write_text(svgkit.still_of(result), encoding="utf-8")
                paths.append(still)
            rf = spec.extra.get("readme_frames") if spec is not None else None
            if rf is not None and spec.extra.get("readme_fmt") == "gif" and "README.md" in spec.pages:
                with use(theme):
                    frames = rf(data, theme)
                rd = spec.extra.get("readme_duration_ms", 100)
                paths.append(write_gif(frames, registry.readme_file(spec, theme.name, out_dir), theme_name=theme.name,
                                       duration_ms=rd(data) if callable(rd) else rd, frames_limit=frames_limit,
                                       still_frame=spec.extra.get("readme_still_frame", -1),
                                       surface=spec.extra.get("gif_surface", README_SURFACE[theme.name])))
        elif isinstance(result, (list, tuple)):
            if spec is not None:
                anim = registry.main_file(spec, theme.name, out_dir)
                still = registry.still_file(spec, theme.name, out_dir)
                gif = registry.gif_file(spec, theme.name, out_dir)
                sf = getattr(spec, "still_frame", 0)
                dur = spec.extra.get("duration_ms", 100)
                dur = [int(v) for v in dur] if isinstance(dur, (list, tuple)) else int(dur)
            else:
                anim, still = Path(f"{out_stem}-anim-{theme.name}.png"), Path(f"{out_stem}-still-{theme.name}.png")
                gif, sf, dur = None, 0, 100
            gs = spec.extra.get("gif_surface", README_SURFACE[theme.name]) if spec is not None else None
            paths += write_frames(result, anim, still, theme_name=theme.name, still_frame=sf, duration_ms=dur, gif=gif,
                                  meta=meta, frames_limit=frames_limit, gif_surface=gs)
        else:
            main = Path(f"{out_stem}-{theme.name}.{fmt}")
            with use(theme):
                paths.append(save_figure(finish(result, theme), main, meta, fmt, palette=palette))
            for crop, box in (crops or {}).items():
                if box is None:
                    continue
                parent_name = out_stem.name
                dst = out_stem.parent / f"{parent_name}-{crop}-{theme.name}.{fmt}"
                paths.append(write_crop(main, dst, box, meta, palette=palette))
    return paths
