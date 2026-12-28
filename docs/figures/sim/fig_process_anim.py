"""Process sequences: from photon to pattern (flagship), LIGA exposure to development, LELE.

Every step up to and including development is engine output (``compute()`` runs the engine
once; the physical asserts live there, so ``make_all.py --verify --only photon-to-pattern-anim``
exercises them without drawing). The engine stops at the developed resist (capability matrix:
"Etch and pattern transfer" 🗺️ Planned), so every etch, strip or electroplating step here is a
**schematic**: an idealized vertical transfer of the engine's developed profile. Its title says
that it is not modelled, the rule over its head is dashed, and so is the outline of whatever it
removes or adds.

All three are two-layer animated SVGs on one storyboard (:class:`Board`), and with reduced
motion each shows its steps side by side on one sheet.

* ``photon-to-pattern-anim`` — the canonical process scene of ``fig_deep`` (F₂ 157.63 nm, NA
  0.75, σ 0.7, 150 nm lines on a 300 nm pitch, 150 nm of the default resist on Si) at
  16 mJ/cm², the dose at which this illustrative resist clears its spaces with no development
  warning, walked through nine steps: pupil fill → mask orders in the pupil → aerial image
  through focus → standing waves in the film → latent image → bake → level-set development →
  schematic etch → schematic strip.
* ``liga-exposure-sequence`` — a LIGA bending-magnet exposure of 500 µm PMMA accumulating over
  the engine's absolute exposure time; the threshold-developable region deepens with the dose,
  then the engine's developed depth map; electroforming drawn as a schematic.
* ``lele-sequence`` — litho-etch-litho-etch of 38 nm lines at 76 nm pitch (dry ArF NA 0.93):
  both exposures and the printed union from ``simulate_lele``; the two etches are schematic.
"""

from __future__ import annotations

import base64
import re
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
from contourpy import contour_generator

import style as S
import svgkit as K
import tokens
from common import FigureSpec, native, register, stated
from fig_deep import palette_png, past_the_end, sw_amplitude, to_the_edges

F2_NM = 157.63
ON_FIELD = "#ffffff"  # words and lines on a field, whose ramp starts dark in both schemes


def _intervals(mask_row: np.ndarray, x: np.ndarray) -> list[tuple[float, float]]:
    """Runs of True in a periodic row as (x0, x1) cell-edge intervals."""
    dx = float(x[1] - x[0])
    out, start = [], None
    for i, v in enumerate(mask_row):
        if v and start is None:
            start = i
        if (not v or i == len(mask_row) - 1) and start is not None:
            end = i if not v else i + 1
            out.append((float(x[start] - dx / 2), float(x[end - 1] + dx / 2)))
            start = None
    return out


# ---------------------------------------------------------------------------
# The storyboard the three sequences share
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Step:
    """One step of a sequence. ``models`` pairs each model, named as in the caption, with its grade."""

    head: str
    title: str
    models: tuple[tuple[str, str], ...]
    computed: bool = True  #: False for a step the engine does not model: a drawing
    tile: str = ""         #: a longer head for the sheet of all steps, where there is room


class Board:
    """A row of step heads, under it the title and the models of the step on screen, then its drawing.

    The row is the one of the SADP animation on the node pages, with the accent bar at the reader's place, so that every
    sequence of the site is read the same way. ``beats`` is the timeline: (step, beat of that step, seconds).
    """

    GAP, FADE = 8, 0.12

    def __init__(self, name: str, theme: S.Theme, height: float, title: str, spec_text: tuple[str, str], steps, beats):
        alt, caption = spec_text
        for step in steps:  # the caption's grades are the ones the figure check compares with the capability matrix
            for model, grade in step.models:
                named = f"{model} {tokens.GRADES[grade][0]}"
                assert named.lower() in caption.lower(), f"{name}: the caption does not say {named!r}"
        self.s = K.Svg(S.COLUMN_PX, height, theme.name, title, alt, generator=f"docs/figures/sim/fig_process_anim.py ({name})")
        self.steps, self.anim, self.at = steps, K.Anim(self.s, loops=S.ANIM_PLAYS), {}
        self.T = 0.0
        for step, beat, seconds in beats:
            self.at[step, beat] = (self.T, self.T + seconds)
            self.T += seconds

    def span(self, first: int, last: int | None = None) -> tuple[float, float]:
        """When the steps ``first`` to ``last`` are on screen."""
        inside = [at for (step, _beat), at in self.at.items() if first <= step <= (first if last is None else last)]
        return inside[0][0], inside[-1][1]

    @contextmanager
    def shown(self, name: str, t0: float, t1: float, fade: float = FADE, out: float | None = None):
        """A group visible from ``t0`` to ``t1`` of every play. It takes ``fade`` seconds to come and ``out`` (the same) to go."""
        k = self.anim.keyframes(name, self.T).at(0, f"opacity:{0 if t0 > 0 else 1}")
        if t0 > 0:
            k.at(t0 - fade, "opacity:0").at(t0, "opacity:1")
        k.at(t1, "opacity:1")
        if t1 < self.T:
            k.at(t1 + (fade if out is None else out), "opacity:0").at(self.T, "opacity:0")
        self.anim.animate(f".{name}", name, self.T)
        with self.s.group(name):
            yield

    def turn(self, name: str, t0: float, t1: float, fade: float = FADE):
        """Like :meth:`shown` for words: gone before the next ones come, so that two texts are never on top of each other."""
        return self.shown(name, t0 + fade if t0 > 0 else 0.0, t1 - fade if t1 < self.T else t1, fade)

    @contextmanager
    def step(self, i: int):
        """What stays for the whole of step ``i``: its title, the models behind it, and what the caller draws."""
        with self.turn(f"s{i}", *self.span(i)):
            self.s.text(0, 65, self.steps[i].title, size=K.HEAD, anchor="start", weight=600)
            x = float(S.COLUMN_PX)
            for model, grade in reversed(self.steps[i].models):
                x -= K.chip(self.s, x, 60, grade, size=14.4, label=model + (", planned" if grade == "planned" else ""), anchor="end") + 18
            yield

    def beat(self, i: int, k: int, stays: bool = False, fade: float = 0.02, words: bool = False):
        """What belongs to beat ``k`` of step ``i``; with ``stays`` it remains until the step is over."""
        t0, t1 = self.at[i, k]
        return (self.turn if words else self.shown)(f"s{i}{'w' if words else 'b'}{k}", t0, self.span(i)[1] if stays else t1, fade)

    @contextmanager
    def growing(self, name: str, y: float, t0: float, seconds: float, first: int = 0, last: int = 1):
        """A group whose height above the level ``y`` goes from the share ``first`` to ``last``, over ``seconds`` from ``t0``."""
        k = self.anim.keyframes(name, self.T)
        for t, share in ((0, first), (t0, first), (t0 + seconds, last), (self.T, last)):
            k.at(t, f"transform:scaleY({share})")
        self.anim.animate(f".{name}", name, self.T)
        self.s.style(f".{name}{{transform-origin:0 {K.fmt(y)}px}}")
        with self.s.group(name):
            yield

    def heads(self) -> None:
        s, n = self.s, len(self.steps)
        w = (S.COLUMN_PX - self.GAP * (n - 1)) / n
        place = self.anim.keyframes("place", self.T)
        for i, step in enumerate(self.steps):
            x, (t0, t1) = i * (w + self.GAP), self.span(i)
            self._rule(x, 3, w, step)
            k = self.anim.keyframes(f"h{i}", self.T).at(0, f"opacity:{0.72 if i else 1}")
            if i:
                k.at(t0 - 0.2, "opacity:.72").at(t0, "opacity:1")
            k.at(t1, "opacity:1")
            if t1 < self.T:
                k.at(t1 + 0.2, "opacity:.72").at(self.T, "opacity:.72")
            self.anim.animate(f".h{i}", f"h{i}", self.T)
            with s.group(f"h{i}"):
                s.text(x, 26, f"({chr(97 + i)}) {step.head}", size=K.NOTE, anchor="start", weight=600)
            for t in (t0, t1 - 0.3 if t1 < self.T else t1):
                place.at(t, f"transform:translateX({K.fmt(x)}px)")
        self.anim.animate(".place", "place", self.T, timing="ease-in-out")
        s.rect(0, 1, w, 4, fill="accent", stroke="none", rx=2, cls="place")

    def tile(self, i: int, pitch: float, cols: int = 3, gap: float = 28) -> tuple[float, float, float]:
        """The heading of step ``i`` on the sheet of all steps; returns left edge, top and width of its drawing."""
        s, step = self.s, self.steps[i]
        w = (S.COLUMN_PX - gap * (cols - 1)) / cols
        x, y = i % cols * (w + gap), i // cols * pitch
        self._rule(x, y + 3, w, step)
        s.text(x, y + 24, f"({chr(97 + i)}) {step.tile or step.head}", size=K.BODY, anchor="start", weight=600)
        K.chip(s, x + w, y + 19, step.models[-1][1], size=14.4, anchor="end", label=None if step.computed else "Schematic")
        return x, y + 34, w

    def _rule(self, x: float, y: float, w: float, step: Step) -> None:
        self.s.line(x, y, x + w, y, "axis", 1.0, dash=None if step.computed else "4 4")

    # -- drawing ----------------------------------------------------------

    def trace(self, points, color: str, sw: float = 2.0, dash: str | None = None) -> None:
        """A curve through ``points`` in pixels; ``dash`` in tenths of a pixel."""
        extra = f' stroke-dasharray="{dash}"' if dash else ""
        self.s.add(f'<path {_tenths(points)} fill="none" stroke="{self.s.c(color)}" stroke-width="{K.fmt(10 * sw)}"{extra} stroke-linejoin="round"/>')

    def field(self, values, vmax: float, x: float, y: float, w: float, h: float) -> None:
        """A field through the site's field ramp, as a small image that the browser smooths when it enlarges it."""
        self.s.add(f'<image x="{K.fmt(x)}" y="{K.fmt(y)}" width="{K.fmt(w)}" height="{K.fmt(h)}" preserveAspectRatio="none" '
                   f'href="{_field_uri(values, vmax)}"/>')

    def outline(self, name: str, section, field, level: float, to_px, color: str, sw: float) -> None:
        """A line round each region of a cross-section where ``field`` is below ``level``."""
        self._walls(self._regions(name, section, field, level, to_px), color, sw)

    @contextmanager
    def without(self, name: str, section, field, level: float, to_px, color: str, sw: float):
        """What is drawn inside is gone where ``field`` is below ``level``, with a line along the walls.

        The openings are holes and not painted over: the page behind them has another colour on the site than on GitHub.
        """
        places = self._regions(name, section, field, level, to_px)
        if not places:
            yield
            return
        everything = f'<rect width="{K.fmt(self.s.w)}" height="{K.fmt(self.s.h)}" fill="#fff"/>'
        self.s.add(f'<mask id="{name}m" fill="#000">{everything}{places}</mask><g mask="url(#{name}m)">')
        yield
        self.s.add("</g>")
        bottom = K.fmt(to_px(np.array([[section[0][0], section[1][-1]]]))[0][1])
        clip = f'<clipPath id="to{bottom}"><rect width="{K.fmt(self.s.w)}" height="{bottom}"/></clipPath>'
        if clip not in self.s.defs:
            self.s.defs.append(clip)
        self._walls(places, color, sw, f' clip-path="url(#to{bottom})"')

    def _regions(self, name: str, section, field, level: float, to_px) -> str:
        """Stores the outline of the regions where ``field`` is below ``level``; returns the elements that put it in its places.

        The mask is periodic, so its openings are copies of each other and one outline does for all of them. It is defined
        in the layer that uses it, so that the still carries only its own.
        """
        first, *others = _openings(*section, field, level) or [None]
        if first is None:
            return ""
        self.s.add(f'<defs><path id="{name}" {_tenths(to_px(first))}/></defs>')
        places = f'<use href="#{name}"/>'
        for other in others:
            step = other[0] - first[0]
            assert other.shape == first.shape and np.allclose(other - step, first, atol=0.05), "the openings differ: draw each"
            places += f'<use href="#{name}" x="{K.fmt(to_px(other)[0][0] - to_px(first)[0][0])}"/>'
        return places

    def _walls(self, places: str, color: str, sw: float, extra: str = "") -> None:
        if places:
            self.s.add(f'<g fill="none" stroke="{self.s.c(color)}" stroke-width="{K.fmt(10 * sw)}" stroke-linejoin="round"{extra}>{places}</g>')

    def substrate(self, x: float, y: float, w: float, h: float, trenches=(), depth: float = 0.0) -> None:
        """The wafer under a cross-section; ``trenches``, each a left and a right edge, are cut ``depth`` pixels into its surface."""
        cuts = "".join(f"H{K.fmt(a)}v{K.fmt(depth)}H{K.fmt(c)}v-{K.fmt(depth)}" for a, c in trenches)
        self.s.path(f"M{K.fmt(x)},{K.fmt(y)}{cuts}H{K.fmt(x + w)}v{K.fmt(h)}H{K.fmt(x)}z", fill=self.s.t["material"]["substrate"], stroke="none")

    def etched(self, y: float, trenches, depth: float, t0: float, seconds: float = 1.6) -> None:
        """What fills the trenches of :meth:`substrate` until ``t0``, and then sinks to their floor."""
        with self.growing("dig", y + depth, t0, seconds, 1, 0):
            for a, c in trenches:
                self.s.rect(a - 0.5, y, c - a + 1, depth + 0.5, fill=self.s.t["material"]["substrate"], stroke="none")

    def trench_outlines(self, y: float, trenches, depth: float) -> None:
        """Dashed, like all that the engine does not compute."""
        down = K.fmt(depth)
        for a, c in trenches:
            self.s.path(f"M{K.fmt(a)},{K.fmt(y)}v{down}H{K.fmt(c)}v-{down}", fill="none", stroke="ink2", sw=1.2, dash="5 3")

    def render(self) -> str:
        """The file. What most labels have in common is stated once, on the root, where they inherit it: a tenth of the bytes."""
        self.anim.install()
        shared = f' font-size="{K.NOTE}" text-anchor="start" fill="{self.s.c("ink2")}"'
        svg = re.sub(r"<text [^>]*>", lambda m: "<text" + _without(m[0][5:], shared), self.s.render())
        return svg.replace("<svg ", f"<svg{shared} ", 1)

    def ticks_x(self, y: float, ticks, unit: str = "", x0: float = 0.0) -> None:
        """Ticks and numbers under a plot whose lower edge is ``y``; the quantity on the next line, from ``x0``."""
        for x, label in ticks:
            self.s.line(x, y, x, y + 4, "axis", 1.0)
            self.s.rich(x, y + 18, label, anchor="middle")
        if unit:
            self.s.rich(x0, y + 36, unit)

    def ticks_y(self, x: float, ticks) -> None:
        for y, label in ticks:
            self.s.line(x - 4, y, x, y, "axis", 1.0)
            self.s.rich(x - 8, y + 4.5, label, anchor="end")

    def note(self, x: float, y: float, w: float, text: str, head: str = "") -> None:
        """A few sentences beside a drawing. A number and its unit stay on one line."""
        if head:
            self.s.rich(x, y, f"**{head}**")
        self.s.para(x, y + (22 if head else 0), re.sub(r"(\d) (?=(nm|µm|kJ|%))", "\\1\u00a0", text), w)


def _without(attributes: str, shared: str) -> str:
    for attribute in re.findall(r' [\w-]+="[^"]*"', shared):
        attributes = attributes.replace(attribute, "")
    return attributes


def _field_uri(values, vmax: float) -> str:
    """128 levels: the browser blends between neighbouring samples, so more of them would only add bytes."""
    rows = (np.clip(np.asarray(values) / vmax, 0, 1) * 127).round().astype(np.uint8)
    return "data:image/png;base64," + base64.b64encode(palette_png(rows, K.field_ramp(128))).decode("ascii")


def _tenths(points) -> str:
    """The attributes of a path through ``points`` in pixels.

    Vertices that lie within 0.15 px of the line without them are dropped, and the rest is written in tenths of a pixel
    relative to the point before: a third of the bytes of plain coordinates, with no visible difference.
    """
    p = np.round(np.asarray(_simplify(points, 0.15)) * 10).astype(int)
    rel = " ".join(f"{a},{b}" for a, b in np.diff(p, axis=0) if a or b)
    return f'transform="scale(.1)" d="M{p[0][0]},{p[0][1]}l{rel}"'


def _simplify(points, eps: float) -> list:
    """Ramer–Douglas–Peucker: the vertices of a polyline that are needed to stay within ``eps`` of all the others."""
    p = np.asarray(points, dtype=float)
    keep = np.zeros(len(p), dtype=bool)
    keep[0] = keep[-1] = True
    stack = [(0, len(p) - 1)]
    while stack:
        i, j = stack.pop()
        if j <= i + 1:
            continue
        ab, seg = p[j] - p[i], p[i + 1:j] - p[i]
        n = float(np.hypot(*ab))
        off = np.abs(ab[0] * seg[:, 1] - ab[1] * seg[:, 0]) / n if n > 0 else np.hypot(seg[:, 0], seg[:, 1])
        k = int(np.argmax(off))
        if off[k] > eps:
            m = i + 1 + k
            keep[m] = True
            stack += [(i, m), (m, j)]
    return p[keep].tolist()


def _openings(x, z, field, level: float) -> list[np.ndarray]:
    """The regions of a cross-section where ``field`` is below ``level``, each as an outline that is open at the surface.

    An opening that has reached the substrate has two walls. They are joined a little below the interface, out of sight, so that
    one path can carry both the cut and the line along its walls.
    """
    top, bottom = z[0], z[-1]
    lines = sorted(contour_generator(x, z, field).lines(level), key=lambda ln: ln[:, 0].mean())
    ends = [[ln[0, 1], ln[-1, 1]] for ln in lines]
    if np.allclose(ends, top):
        return lines
    assert np.allclose(ends, [[top, bottom], [bottom, top]] * (len(lines) // 2)), f"the walls of the openings do not pair up: {ends}"
    below = bottom + 0.02 * (bottom - top)
    return [np.vstack([left, [[left[-1, 0], below], [right[0, 0], below]], right]) for left, right in zip(lines[::2], lines[1::2])]


# ---------------------------------------------------------------------------
# From photon to pattern: the scene (fig_deep's canonical process scene at a clearing dose)
# ---------------------------------------------------------------------------

PP_CD, PP_PITCH, PP_NA, PP_SIGMA = 150.0, 300.0, 0.75, 0.7
PP_DOSE, PP_NZ, PP_GRID = 16.0, 48, 128
PP_PEB_XY, PP_PEB_Z = 20.0, 10.0
PP_T_DEV, PP_RATE_RATIO, PP_INHIB_NM = 30.0, 0.3, 15.0
PP_FOCUS = (0.0, 150.0, 300.0, 0.0, -150.0, -300.0, 0.0)  # the aerial stage's through-focus sweep (nm)
PP_BAKE_FRAC = (0.25, 0.5, 1.0)                           # bake time fractions: σ ∝ √t
PP_DEV_FRAMES = 10
PP_ETCH_NM = 80.0                                          # schematic trench depth (illustrative, not computed)

PP_STEPS = (
    Step("Pupil", "Illumination: the source fills the pupil", (("Illumination pupil fills", "implemented"),), tile="Illumination"),
    Step("Mask", "Mask: its diffraction orders meet the pupil", (("Exact thin-mask spectrum", "implemented"),), tile="Mask orders"),
    Step("Image", "Aerial image, through focus",
         (("Hopkins imaging", "implemented"), ("Defocus / through-focus imaging", "implemented")), tile="Aerial image"),
    Step("Film", "Light in the resist film: standing waves",
         (("Thin-film transfer matrix", "implemented"), ("Volumetric exposure", "simplified")), tile="Standing waves"),
    Step("Latent", "Exposure: the latent image (Dill)", (("Volumetric exposure", "simplified"),), tile="Latent image"),
    Step("Bake", "Post-exposure bake: the standing waves fade", (("Post-exposure bake", "implemented"),)),
    Step("Develop", "Development: the front clears the spaces", (("3D development (level set)", "implemented"),), tile="Development"),
    Step("Etch", "Etch: a schematic, not modelled", (("Etch and pattern transfer", "planned"),), computed=False),
    Step("Strip", "Strip: a schematic, not modelled", (("Etch and pattern transfer", "planned"),), computed=False),
)


_PP_CACHE: dict = {}


def pp_compute(fast: bool):
    key = bool(fast)
    if key in _PP_CACHE:
        return _PP_CACHE[key]
    huv = native()
    import highuvlith.api as api  # noqa: PLC0415

    src = huv.SourceConfig.f2_laser(PP_SIGMA)
    optics = huv.OpticsConfig(numerical_aperture=PP_NA)
    mask = huv.MaskConfig.line_space(PP_CD, PP_PITCH)
    n = 64 if fast else PP_GRID
    nz = 24 if fast else PP_NZ
    grid = mask.commensurate_grid(n, 2 * PP_PITCH / n)
    res = huv.ResistConfig()
    fs = huv.FilmStackConfig()
    out: dict = {"na": PP_NA, "sigma": PP_SIGMA, "thickness": res.thickness_nm}

    # (a) the pupil fill and the engine's source-point count
    eng = huv.SimulationEngine(src, optics, mask, grid=grid, max_kernels=20)
    out["pupil"] = np.asarray(src.pupil_fill(161, 1.0), dtype=float).copy()
    out["n_source"] = int(len(eng.source_points()[0]))
    # (b) the exact mask spectrum: |c_m| / |c_0| of the orders m = -3..3 (order m sits at FFT index 2m: two periods)
    spec = np.asarray(mask.spectrum(grid))
    c0 = abs(spec[0, 0])
    out["orders"] = [(m, m * F2_NM / (PP_PITCH * PP_NA), float(abs(spec[0, (2 * m) % n]) / c0)) for m in range(-3, 4)]
    assert abs(out["orders"][4][2] - 2 / np.pi) < 1e-3, "50 % duty: |c1|/|c0| must be 2/π"
    out["mask_row"] = np.real(np.asarray(mask.rasterize(grid)))[n // 2].copy()
    # (c) the aerial cut through focus, clear-field normalised, and contrast vs focus
    clear = eng.clear_field_intensity()
    planes = eng.compute_through_focus([float(z) for z in PP_FOCUS])
    out["x_img"] = np.asarray(planes[0].x_nm, dtype=float).copy()
    out["cuts"] = [np.asarray(p.intensity)[n // 2] / clear for p in planes]
    out["contrast"] = [p.image_contrast() for p in planes]
    curve_z = np.linspace(-400.0, 400.0, 17 if fast else 33)
    out["curve_z"] = curve_z
    out["curve"] = np.array([p.image_contrast() for p in eng.compute_through_focus([float(z) for z in curve_z])])
    assert abs(out["contrast"][2] - out["contrast"][5]) < 0.01, "symmetric source: contrast symmetric in focus"
    assert out["contrast"][0] > out["contrast"][1] > out["contrast"][2], "contrast falls with defocus"
    # (d) the exposing intensity in the film: I_aer(x; z/n_r) · S(z), S = (n_r/n_0)|E(z)|² (the separable model)
    n_r, n_0 = fs.layers[0][2], fs.superstrate.real
    lat = huv.expose_volumetric(src, optics, mask, fs, res, grid, dose_mj_cm2=PP_DOSE, nz=nz, n_defocus_planes=4,
                                dose_steps=5)
    x, z = np.asarray(lat.x_nm, dtype=float).copy(), np.asarray(lat.z_nm, dtype=float).copy()
    out["x"], out["z"] = x, z
    zs = np.linspace(0.0, res.thickness_nm, 601)
    S_fine = (n_r / n_0) * np.asarray(fs.intensity_profile(F2_NM, list(zs)))
    S_z = (n_r / n_0) * np.asarray(fs.intensity_profile(F2_NM, list(z)))
    depth_planes = eng.compute_through_focus([float(zz / n_r) for zz in z])
    I_xz = np.array([np.asarray(p.intensity)[n // 2] / clear for p in depth_planes]) * S_z[:, None]
    period = F2_NM / (2 * n_r)
    maxima = zs[1:-1][(S_fine[1:-1] > S_fine[:-2]) & (S_fine[1:-1] >= S_fine[2:])]
    spacing = float(np.mean(np.diff(maxima)))
    assert abs(spacing - period) < 0.03 * period, f"standing-wave period {spacing:.1f} nm ≠ λ/2n = {period:.1f} nm"
    out.update(zs=zs, S=S_fine, maxima=maxima, period=period, I_xz=I_xz, R=fs.reflectance(F2_NM))
    # (e) the latent image (exposed fraction 1 − m) on the centre row
    mid = lat.values.shape[1] // 2
    out["latent"] = 1 - np.asarray(lat.values)[:, mid, :]
    # (f) the bake: exact Gaussian with σ ∝ √t at three times; the standing-wave harmonic must shrink monotonically
    a0 = sw_amplitude(out["latent"].mean(axis=1), z, period)
    bakes, amps = [], []
    for f in PP_BAKE_FRAC:
        b = huv.peb_gaussian(lat, PP_PEB_XY * np.sqrt(f), vertical_nm=PP_PEB_Z * np.sqrt(f))
        field = 1 - np.asarray(b.values)[:, mid, :]
        bakes.append(field)
        amps.append(sw_amplitude(field.mean(axis=1), z, period) / a0)
        baked = b
    closed = float(np.exp(-2 * np.pi ** 2 * PP_PEB_Z ** 2 / period ** 2))
    assert all(p > q for p, q in zip([1.0] + amps, amps)), f"bake does not smooth the standing wave monotonically: {amps}"
    assert abs(amps[-1] - closed) < 0.08, f"bake damping {amps[-1]:.3f} vs closed form {closed:.3f}"
    out.update(bakes=bakes, sw_amps=amps)
    # (g) level-set development of the fully baked image; the developed region grows monotonically in time
    ls = huv.develop_level_set(baked, res, PP_T_DEV, surface_rate_ratio=PP_RATE_RATIO, inhibition_depth_nm=PP_INHIB_NM)
    times = np.linspace(0.0, PP_T_DEV, 6 if fast else PP_DEV_FRAMES)
    dev = [np.asarray(ls.developed(float(t)).values)[:, mid, :].astype(bool).copy() for t in times]
    areas = [int(d.sum()) for d in dev]
    assert areas[0] == 0 and all(a <= b for a, b in zip(areas, areas[1:])), f"developed area not monotone: {areas}"
    arr = np.asarray(ls.arrival_times.values)[:, mid, :]
    arr = np.where(np.isfinite(arr), arr, 1e9)
    i_space = int(np.argmin(np.abs(x - PP_PITCH / 2)))     # a space centre (x = +150 nm)
    dz = float(z[1] - z[0])
    cleared = [float((d[:, i_space]).sum() * dz) for d in dev]
    assert all(a <= b + 1e-9 for a, b in zip(cleared, cleared[1:])), "front depth not monotone in time"
    assert cleared[-1] >= res.thickness_nm - dz - 1e-6, "the space does not clear to the substrate"
    final = dev[-1]
    cd_frame = [None if c is None else float(c) for c in
                huv.VolumetricResult.from_array(final[:, None, :].astype(float).repeat(1, axis=1),
                                                (float(x[0] - (x[1] - x[0]) / 2), float(x[-1] + (x[1] - x[0]) / 2)),
                                                (-1.0, 1.0), (0.0, float(z[-1] + dz / 2))).cd_at_z(0.5)]
    # the engine's printed CD for the same run (one-call API): the frames must reproduce it slice by slice
    p = api.simulate_volumetric(src, optics, mask, huv.FilmStackConfig(), res, grid, dose_mj_cm2=PP_DOSE, nz=nz,
                                n_defocus_planes=4, dose_steps=5, peb="gaussian", peb_lateral_nm=PP_PEB_XY,
                                peb_vertical_nm=PP_PEB_Z, develop="level_set", dev_time_s=PP_T_DEV,
                                surface_rate_ratio=PP_RATE_RATIO, inhibition_depth_nm=PP_INHIB_NM)
    api_cd = [None if c is None else float(c) for c in p.developed_cd_nm]
    assert not p.notes, f"the clearing dose must not trip the development diagnostics: {p.notes}"
    k_mid = len(api_cd) // 2
    assert api_cd[k_mid] is not None and cd_frame[k_mid] is not None and abs(api_cd[k_mid] - cd_frame[k_mid]) < 1e-6, \
        f"frame CD {cd_frame[k_mid]} ≠ simulate_volumetric CD {api_cd[k_mid]} at mid-height"
    assert abs((api_cd[-1] or 0) - (cd_frame[-1] or 0)) < 1e-6, "bottom CD differs from simulate_volumetric"
    # the schematic etch: openings where the bottom slice cleared (the line straddling x = 0 is resist)
    openings = _intervals(final[-1], x)
    if not fast:  # the numbers in the drawing, here and below: a coarse run comes close, but not to every digit
        for value, text in ((period, "47.8"), (amps[-1], "0.43"), (closed, "0.42"), (api_cd[-1], "131")):
            stated(value, text)
    out.update(arrival=arr, i_space=i_space, cd_bottom=api_cd[-1], openings=openings)
    _PP_CACHE[key] = out
    return out


PP_ALT = ("Animation in nine stages for 150 nm lines at 300 nm pitch: pupil fill, mask orders, aerial image through "
          "focus, standing waves in the resist, latent image, bake, a level-set front clearing the spaces to leave "
          "131 nm lines, then a labelled schematic etch and strip.")

PP_CAPTION = (
    "<strong>From photon to pattern, one exposure in nine stages.</strong> 150 nm lines at 300 nm pitch are exposed at "
    "157.63 nm (F<sub>2</sub>, NA 0.75, σ 0.7, 16 mJ/cm²) in 150 nm of the default, illustrative resist on silicon. "
    "Etch and strip are a schematic, an idealized vertical transfer of the developed profile, not computed. <em>Model: "
    "Illumination pupil fills ✅ · Exact thin-mask spectrum ✅ · Hopkins imaging ✅ · Defocus / through-focus imaging ✅ · "
    "Thin-film transfer matrix ✅ · volumetric exposure 🔶 (separable I<sub>aer</sub>·S(z)) · post-exposure bake ✅ · 3D "
    "development (level set) ✅ (🔶 first-order front) · Etch and pattern transfer 🗺️ (schematic only).</em>")

PP_FRONT_S = 2.0  # development time between two drawn fronts


def pp_beats() -> list[tuple[int, int, float]]:
    """(step, beat, seconds): long enough to read each step once; the front advances in quick beats."""
    beats = [(0, 0, 3.2), (1, 0, 1.2), (1, 1, 1.4), (1, 2, 2.6)]
    beats += [(2, k, 1.2 if k in (0, len(PP_FOCUS) - 1) else 0.7) for k in range(len(PP_FOCUS))]
    beats += [(3, 0, 3.2), (4, 0, 2.6)]
    beats += [(5, k, 1.1 if k < len(PP_BAKE_FRAC) - 1 else 2.0) for k in range(len(PP_BAKE_FRAC))]
    last = int(PP_T_DEV / PP_FRONT_S)
    beats += [(6, k, 0.2 if k < last else 2.6) for k in range(last + 1)]
    return beats + [(7, 0, 3.4), (8, 0, 3.4)]


def _signed(v: float) -> str:
    return f"{v:+.0f}".replace("-", "−") if v else "0"


def _plain(v: float) -> str:
    """A number on an axis: a true minus sign, no plus."""
    return f"{v:g}".replace("-", "−")


def pp_draw(d, theme: S.Theme) -> str:
    b = Board("photon-to-pattern-anim", theme, 424, "From photon to pattern", (PP_ALT, PP_CAPTION), PP_STEPS, pp_beats())
    s, t = b.s, tokens.theme(theme.name)
    x0, y0, w, h = 40, 112, 480, 270   # the main panel
    kx, kz = w / (2 * PP_PITCH), 1.1   # pixels per nm of the cross-section, across and in depth
    sx, sw = 572, 196                  # the panel beside it, on the same vertical scale
    T = d["thickness"]
    resist_h = kz * T
    material, edge = t["material"], t["material_stroke"]

    # -- the parts that the animation and the sheet of all steps both draw --------

    def pupil(cx: float, cy: float, r: float) -> None:
        """The pupil circle, the source in it, and the dashed circle of all mask frequencies that some source point brings in."""
        s.circle(cx, cy, r * (1 + d["sigma"]), stroke="ink2", sw=1.0, dash="5 4")
        s.circle(cx, cy, r * source_r, fill=t["pupil"]["fill"], stroke=t["pupil_stroke"]["fill"], sw=1.0)
        s.circle(cx, cy, r, stroke="ink2", sw=1.6)

    def order(cx: float, cy: float, r: float, m: int, u: float, lens: str) -> None:
        """Order ``m``: a copy of the source around it, strong where it passes the pupil."""
        color = t["pupil"][{0: "order0", 1: "order1"}.get(abs(m), "outside")]
        if m:
            s.circle(cx + u * r, cy, r * source_r, fill=color, stroke=color, sw=1.0, opacity=0.22)
            s.add(f'<g clip-path="{lens}">')
            s.circle(cx + u * r, cy, r * source_r, fill=color, stroke="none", opacity=0.3)
            s.add("</g>")
        s.circle(cx + u * r, cy, max(2.5, 0.055 * r), fill=color, stroke="surface", sw=1.0)

    def lens(name: str, cx: float, cy: float, r: float) -> str:
        s.defs.append(f'<clipPath id="{name}"><circle cx="{K.fmt(cx)}" cy="{K.fmt(cy)}" r="{K.fmt(r)}"/></clipPath>')
        return f"url(#{name})"

    def mask_bars(x: float, y: float, width: float, height: float) -> None:
        """The opaque lines of the mask, two periods over ``width``."""
        per_nm = width / (2 * PP_PITCH)
        for a, c in _intervals(d["mask_row"] < 0.5, d["x_img"]):
            s.rect(x + (a + PP_PITCH) * per_nm, y, (c - a) * per_nm, height, fill=material["absorber"], stroke="none")

    def trenches(x: float, ax: float) -> list[tuple[float, float]]:
        return [(x + (a + PP_PITCH) * ax, x + (c + PP_PITCH) * ax) for a, c in d["openings"]]

    def developed(name: str, x: float, y: float, ax: float, az: float, at: float, color: str, sw: float = 1.8):
        """What is drawn inside loses the resist that is gone by the time ``at``."""
        return b.without(name, front[:2], front[2], at, lambda p: np.c_[x + (p[:, 0] + PP_PITCH) * ax, y + p[:, 1] * az], color, sw)

    # the source is a disc: its radius in pupil units from the area of the engine's sampled fill
    fill = d["pupil"]
    source_r = float(np.sqrt((fill > 0).sum() / np.pi)) / ((fill.shape[0] - 1) / 2)
    front = to_the_edges(d, past_the_end(d["arrival"], PP_T_DEV))
    orders = {m: (u, amp) for m, u, amp in d["orders"]}
    for name, values, vmax in (("film", d["I_xz"], float(d["I_xz"].max())), ("latent", d["latent"], 0.6), ("bake", d["bakes"][-1], 0.6)):
        s.defs.append(f'<image id="{name}" width="{w}" height="{K.fmt(resist_h)}" preserveAspectRatio="none" href="{_field_uri(values, vmax)}"/>')

    def use(name: str, x: float, y: float, scale: str = "") -> None:
        s.add(f'<use href="#{name}" transform="translate({K.fmt(x)} {K.fmt(y)}){scale}"/>')

    def X(v: float) -> float:
        return x0 + (v + PP_PITCH) * kx

    def Z(v: float) -> float:
        return y0 + v * kz

    def I(v: float) -> float:  # noqa: E743 (the intensity and the contrast, both from 0 to 1)
        return y0 + h - 250 * v

    def unit(text: str, right: str = "", side: str = "", value: str = "") -> None:
        """The line above the panels: what they show at the left of each, what it is at the moment at the right."""
        for x, words, anchor in ((x0, text, "start"), (x0 + w, right, "end"), (sx, side, "start"), (sx + sw, value, "end")):
            if words:
                s.rich(x, y0 - 10, words, anchor=anchor)

    def beside(points, color: str, scale: float, sw_: float = 2.0, dash: str | None = None) -> None:
        """A profile over depth in the side panel, on the depth axis of the cross-section."""
        b.trace([(sx + sw * v / scale, Z(z)) for v, z in points], color, sw_, dash=dash)

    with b.anim.layer("anim"):
        b.heads()
        cx, cy, r = x0 + w / 2, y0 + h / 2, 76
        clip = lens("lens", cx, cy, r)
        with b.shown("pupil", *b.span(0, 1)):
            pupil(cx, cy, r)
            s.rich(cx, cy - r + 17, f"NA {d['na']}", anchor="middle")
            s.rich(cx, cy + r * (1 + d["sigma"]) - 10, "(1 + σ)·NA", anchor="middle")
        with b.step(0):
            s.rich(cx, cy + 5, f"σ {d['sigma']}", anchor="middle", color="ink")
            b.note(sx, y0 + 12, sw, f"{d['n_source']:,} source points inside σ·NA, and a set of Hopkins/SOCS kernels for each plane of focus.",
                   "What the engine samples")
            b.note(sx, y0 + 114, sw, "Dashed: the reach of the source. No mask frequency beyond it gets into the image.")
        with b.step(1):
            unit("", side=f"**The mask**, {PP_CD:.0f} nm lines")
            mask_bars(sx, y0 + 2, sw, 12)
            cols = ((sx, "start"), (sx + 92, "end"), (sx + 138, "end"), (sx + sw, "end"))
            for (x, anchor), words in zip(cols, ("order", "at (NA)", "|c|", "passes")):
                s.rich(x, y0 + 46, words, anchor=anchor, color="muted")
            s.line(sx, y0 + 54, sx + sw, y0 + 54, "axis", 1.0)
            for k, found in ((1, (1,)), (0, (0,)), (2, (2, 3))):  # the centre dot goes over the discs of ±1
                with b.beat(1, k, stays=True, fade=0.3):
                    for m in found:
                        u, amp = orders[m]
                        passes = "whole" if u + source_r <= 1 + 1e-6 else "no" if u - source_r >= 1 else "in part"
                        for (x, anchor), words in zip(cols, (f"±{m}" if m else "0", f"{u:.2f}", f"{amp:.2f}", passes if amp > 1e-6 else "–")):
                            s.rich(x, y0 + 74 + 23 * m, words, anchor=anchor, color="ink")
                        for sign in (() if amp < 1e-6 else (1, -1) if m else (1,)):
                            order(cx, cy, r, sign * m, sign * u, clip)
                            if m:  # at the inner side of the dot, clear of the circles
                                s.rich(cx + sign * (u * r - 9), cy + 4.5, _signed(sign * m), anchor="end" if sign > 0 else "start", color="ink")
                            else:
                                s.rich(cx, cy - 11, "0", anchor="middle", color="ink")
                    if k == 2:
                        b.note(sx, y0 + 174, sw, "|c|: amplitude, with order 0 as 1. Equal lines and spaces send nothing into ±2, and ±3 falls "
                               "outside the dashed circle.")
        with b.step(2):
            unit("Intensity (clear field = 1)", side="Image contrast")
            s.rich(x0 - 8, y0 + 9, "mask", anchor="end")
            mask_bars(x0, y0, w, 8)
            for v, label in ((0, "0"), (0.5, "0.5"), (1, "1")):
                for x, width in ((x0, w), (sx, sw)):
                    s.line(x, I(v), x + width, I(v), "grid" if v else "axis", 1.0)
            b.ticks_y(x0, [(I(v), label) for v, label in ((0, "0"), (0.5, "0.5"), (1, "1"))])
            focus = [(sx + sw * (z + 400) / 800, I(c)) for z, c in zip(d["curve_z"], d["curve"])]
            b.trace(focus, "blue")
            b.ticks_x(y0 + h, [(sx + sw * (z + 400) / 800, _plain(z)) for z in (-400, 0, 400)], "Defocus (nm)", sx)
            in_focus = [(X(x), I(v)) for x, v in zip(d["x_img"], d["cuts"][0])]
            b.trace(in_focus, "ink2", 1.2, dash="40 40")
            s.rich(X(-PP_PITCH / 2), I(d["cuts"][0].max()) - 9, "in focus", anchor="middle")
            for k, z in enumerate(PP_FOCUS):
                with b.beat(2, k, fade=0.2):
                    b.trace([(X(x), I(v)) for x, v in zip(d["x_img"], d["cuts"][k])], "blue", 2.2)
                    s.circle(sx + sw * (z + 400) / 800, I(d["contrast"][k]), 5, fill="blue", stroke="surface", sw=1.5)
                with b.beat(2, k, words=True, fade=0.08):
                    unit("", f"**{'in focus' if z == 0 else f'defocus {_signed(z)} nm'}**", value=f"**{d['contrast'][k]:.2f}**")
        for name, step in (("film", 3), ("latent", 4)):
            with b.shown(name, *b.span(step), 0.3):
                use(name, x0, y0)
        for k in range(len(PP_BAKE_FRAC) - 1):
            with b.shown(f"bake{k}", b.at[5, k][0], b.at[5, k][1], 0.3):
                b.field(d["bakes"][k], 0.6, x0, y0, w, resist_h)
        with b.shown("bake", b.at[5, k + 1][0], b.span(5)[1], 0.3, out=0.02):
            use("bake", x0, y0)
        with b.step(3):
            unit("Depth (nm)", "Exposing intensity", "Standing wave")
            beside(zip(d["S"], d["zs"]), "blue", 2.8)
            b.ticks_x(Z(T), [(sx + sw * v / 2.8, f"{v}") for v in (0, 1, 2)], "S(z) = (n_{r}/n_{0})·|E(z)|^{2}", sx)
            first, second = d["maxima"][:2]
            s.line(sx + sw - 6, Z(first), sx + sw - 6, Z(second), "ink2", 1.0, arrow="both")
            s.rich(sx + sw - 14, Z((first + second) / 2) + 4, f"λ/2n = {d['period']:.1f} nm", anchor="end", color="ink")
            b.note(sx, Z(T) + 62, sw, f"Light from the silicon meets the light going down. The whole stack reflects {100 * d['R']:.0f} %.")
        latent = list(zip(d["latent"][:, d["i_space"]], d["z"]))
        with b.shown("dose", *b.span(4, 5)):  # the axis that the latent image and the bake share
            b.ticks_x(Z(T), [(sx + sw * v / 0.6, f"{v:g}") for v in (0, 0.2, 0.4, 0.6)], "Exposed fraction 1 − m", sx)
        with b.step(4):
            unit("Depth (nm)", "Exposed fraction 1 − m", "At the space centre")
            beside(latent, "blue", 0.6)
            b.note(sx, Z(T) + 62, sw, "The dose prints the bands into the resist, one every λ/2n.")
        with b.step(5):
            unit("Depth (nm)", side="At the space centre")
            beside(latent, "ink2", 0.6, 1.2, "40 40")
            s.rich(sx, Z(T) + 62, "Dashed: before the bake")
            s.rich(sx, Z(T) + 80, "Height of the bands")
            for k, fraction in enumerate(PP_BAKE_FRAC):
                with b.beat(5, k, fade=0.3):
                    beside(zip(d["bakes"][k][:, d["i_space"]], d["z"]), "blue", 0.6, 2.2)
                with b.beat(5, k, words=True):
                    root = np.sqrt(fraction)
                    unit("", f"Diffusion of **{PP_PEB_XY * root:.0f} nm** across, **{PP_PEB_Z * root:.0f} nm** in depth")
                    s.rich(sx + sw, Z(T) + 80, f"**×{d['sw_amps'][k]:.2f}**", anchor="end")
        with b.step(6):
            unit("Depth (nm)", side="Front at the space centre")
            arrival = [(float(a), float(z)) for a, z in zip(d["arrival"][:, d["i_space"]], d["z"])] + [(PP_T_DEV, T)]
            arrival.insert(0, (0.0, 0.0))
            arrival.insert(-1, (arrival[-2][0], T))
            beside(arrival, "axis", PP_T_DEV, 1.4)
            b.ticks_x(Z(T), [(sx + sw * v / PP_T_DEV, f"{v}") for v in (0, 10, 20, 30)], "Development time (s)", sx)
            for k in range(int(PP_T_DEV / PP_FRONT_S) + 1):
                now = k * PP_FRONT_S
                last = now >= PP_T_DEV
                depth = float(np.interp(now, *zip(*arrival)))
                with b.beat(6, k):
                    with developed(f"front{k}", x0, y0, kx, kz, now, "orange", 2.2):
                        use("bake", x0, y0)
                    if k:
                        beside([p for p in arrival if p[0] < now] + [(now, depth)], "orange", PP_T_DEV, 2.2)
                    unit("", f"**{now:.0f} s**")
                    s.circle(sx + sw * now / PP_T_DEV, Z(depth), 5, fill="orange", stroke="surface", sw=1.5)
                    if last:
                        half = d["cd_bottom"] / 2
                        s.line(X(-half), Z(T) - 10, X(half), Z(T) - 10, ON_FIELD, 1.0, arrow="both")
                        s.rich(X(0), Z(T) - 17, f"{d['cd_bottom']:.0f} nm", anchor="middle", color=ON_FIELD)
        t_etch, t_strip = b.span(7)[0], b.span(8)[0]
        with b.shown("resist", t_etch, t_strip, 0.3, out=0.8):
            with developed("walls", x0, y0, kx, kz, PP_T_DEV, edge["resist"]):
                s.rect(x0, y0, w, resist_h, fill=material["resist"], stroke="none")
            s.rich(X(0), Z(T / 2) + 5, "resist", anchor="middle", color="ink")
        with b.shown("section", *b.span(3, 8)):
            b.substrate(x0, Z(T), w, h - resist_h, trenches(x0, kx), kz * PP_ETCH_NM)
            b.etched(Z(T), trenches(x0, kx), kz * PP_ETCH_NM, t_etch + 0.4)
            s.rich(X(0), Z(T) + 60, "silicon", anchor="middle", color="ink")
            b.ticks_y(x0, [(Z(v), str(v)) for v in (0, 50, 100, 150)])
        with b.shown("depths", *b.span(3, 6)):
            for v in (0, 50, 100, 150):
                s.line(sx, Z(v), sx + sw, Z(v), "axis" if v == T else "grid", 1.0)
        with b.shown("x", *b.span(2, 8)):
            b.ticks_x(y0 + h, [(X(v), _plain(v)) for v in range(-300, 301, 100)], "x (nm)", x0)
        with b.shown("trench", *b.span(7, 8)):
            b.trench_outlines(Z(T), trenches(x0, kx), kz * PP_ETCH_NM)
        with b.step(7):
            unit("Depth (nm)")
            b.note(sx, y0 + 12, sw, "The developed resist, as the engine computed it, is the mask. Vertical walls through its openings; "
                   "no etch rate, selectivity, erosion, loading or bias. The depth is illustrative.", "Not simulated")
        with b.step(8):
            unit("Depth (nm)")
            half = d["cd_bottom"] / 2
            s.line(X(-half), Z(T) + 18, X(half), Z(T) + 18, "ink", 1.0, arrow="both")
            s.rich(X(0), Z(T) + 34, f"{d['cd_bottom']:.0f} nm", anchor="middle", color="ink")
            b.note(sx, y0 + 12, sw, f"The resist is gone. Lines at {PP_PITCH:.0f} nm pitch stand in the silicon, as wide as the developed line was at "
                   "the substrate. A real etch adds bias and slope.", "Not simulated")

    with b.anim.layer("still"):
        for i, step in enumerate(PP_STEPS):
            x, y, width = b.tile(i, 141)
            height, k = 95.0, width / w
            if i < 2:
                cx, cy, r = x + width / 2, y + height / 2, 28.0
                pupil(cx, cy, r)
                if i == 1:
                    clip = lens("lens2", cx, cy, r)
                    for m in (3, 1, 0):
                        for sign in (1, -1) if m else (1,):
                            order(cx, cy, r, sign * m, sign * orders[m][0], clip)
                continue
            if i == 2:
                mask_bars(x, y, width, 5)
                for color, sw_, cut in (("ink2", 1.0, 2), ("blue", 2.0, 0)):
                    b.trace([(x + (a + PP_PITCH) * k * kx, y + height - 84 * v) for a, v in zip(d["x_img"], d["cuts"][cut])], color, sw_)
                s.rich(x + width / 2, y + height - 84 * d["cuts"][2].min() - 7, f"±{abs(PP_FOCUS[2]):.0f} nm", anchor="middle")
                s.line(x, y + height, x + width, y + height, "axis", 1.0)
                continue
            az = 0.38  # pixels per nm in depth: near the true proportions
            small = f" scale({k:.4f} {az / kz:.4f})"
            if i < 6:
                use(("film", "latent", "bake")[i - 3], x, y, small)
            elif i < 8:
                with developed(f"walls{i}", x, y, k * kx, az, PP_T_DEV, "orange" if i == 6 else edge["resist"], 1.6):
                    if i == 6:
                        use("bake", x, y, small)
                    else:
                        s.rect(x, y, width, az * T, fill=material["resist"], stroke="none")
            cuts = () if step.computed else trenches(x, k * kx)
            b.substrate(x, y + az * T, width, height - az * T, cuts, az * PP_ETCH_NM)
            b.trench_outlines(y + az * T, cuts, az * PP_ETCH_NM)
    return b.render()


register(FigureSpec(
    name="photon-to-pattern-anim",
    group="anim",
    compute=pp_compute,
    draw=pp_draw,
    alt=PP_ALT,
    caption=PP_CAPTION,
    pages=("pipeline.md", "README.md"),
    subdir="anim",
    fmt="svg",
    extra={"width": S.COLUMN_PX,
           "model_rows": {"Hopkins imaging": "Hopkins imaging (factorized TCC/SOCS)",
                          "volumetric exposure": "Volumetric (z-resolved) exposure",
                          "post-exposure bake": "Post-exposure bake (anisotropic Gaussian)"}},
))


# ---------------------------------------------------------------------------
# LIGA: a filtered bending-magnet exposure accumulating, threshold development, schematic electroforming
# ---------------------------------------------------------------------------

LG_CD_UM, LG_PITCH_UM, LG_T_UM = 100.0, 200.0, 500.0
LG_FILTER = [("Al", 20.0)]
LG_FRACS = (0.15, 0.3, 0.45, 0.6, 0.75, 0.9, 1.0)
LG_PLATE_UM = 400.0  # schematic electroform height (illustrative)

_LG_DOSE = ("LIGA / deep X-ray depth dose and exposure time", "implemented")
LG_STEPS = (
    Step("Depth dose", f"Dose against depth in {LG_T_UM:.0f} µm of PMMA", (_LG_DOSE,)),
    Step("Exposure", "The dose builds up", (_LG_DOSE, ("LIGA proximity diffraction", "implemented"))),
    Step("Development", "Where the clearing dose is reached, PMMA dissolves", (_LG_DOSE,)),
    Step("Electroforming", "Electroforming: a schematic, not modelled", (("Etch and pattern transfer", "planned"),), computed=False),
    Step("Strip", "Strip: a schematic, not modelled", (("Etch and pattern transfer", "planned"),), computed=False),
)


def liga_seq_compute(fast: bool):
    huv = native()
    import highuvlith.api as api  # noqa: PLC0415

    n = 64 if fast else 128
    bm = huv.SourceConfig.synchrotron_liga_bending_magnet()
    r = api.simulate_liga(source=bm, source_distance_m=15.0, vertical_scan_mm=50.0, resist_thickness_um=LG_T_UM,
                          filters=LG_FILTER, cd_nm=LG_CD_UM * 1e3, pitch_nm=LG_PITCH_UM * 1e3, grid_size=n,
                          pixel_nm=2 * LG_PITCH_UM * 1e3 / n, nz=32 if fast else 64, warn=False)
    vol = np.asarray(r.volume.values)
    mid = vol.shape[1] // 2
    D = vol[:, mid, :].copy()                       # absolute dose after the full exposure (kJ/cm³)
    x = np.asarray(r.volume.x_nm) / 1e3
    z = np.asarray(r.volume.z_nm) / 1e3
    dz = float(z[1] - z[0])
    zd, Dd = (np.asarray(a, dtype=float).copy() for a in r.depth_dose)
    th = float(r.bottom_dose_kj_cm3)                 # the clearing (threshold) dose the engine develops at
    T = float(r.exposure_time_s)

    def depth(Dxz):                                  # develop_depth's rule: dissolved from the top while D ≥ threshold
        below = Dxz < th
        first = np.where(below.any(axis=0), below.argmax(axis=0), Dxz.shape[0])
        return first * dz

    depths = [depth(D * f) for f in LG_FRACS]
    eng_depth = np.asarray(r.developed_depth.values)[mid] / 1e3
    assert np.allclose(depths[-1], eng_depth, atol=1e-6), "threshold depth at t = T differs from the engine's developed_depth"
    assert all(np.all(a <= b + 1e-9) for a, b in zip(depths, depths[1:])), "developable depth not monotone in exposure time"
    assert float(depths[-1].max()) >= LG_T_UM - dz, "the open columns do not clear to the substrate at t = T"
    assert abs(T - 996) < 20 and r.top_dose_kj_cm3 < 20.0 and not r.exceeds_damage_ceiling, (T, r.top_dose_kj_cm3)
    assert abs(Dd[-1] - th) < 1e-6 * th, "the bottom dose is the clearing dose by construction"
    i_open = int(np.argmin(np.abs(x - LG_PITCH_UM / 2)))
    if not fast:
        stated(T, "996")
        stated(r.top_dose_kj_cm3, "8.6")
    return {"x": x, "z": z, "D": D, "zd": zd, "Dd": Dd, "th": th, "T": T, "depths": depths, "top": r.top_dose_kj_cm3,
            "ceiling": 20.0, "ratio": r.dose_ratio, "E": (r.mean_energy_top_kev, r.mean_energy_bottom_kev),
            "i_open": i_open}


LG_ALT = ("Animation of a LIGA exposure of 500 micrometre PMMA through 100 micrometre lines: the filtered depth dose, the "
          "dose building up over the 996 s scan as the clearing-dose contour descends to the substrate, the developed "
          "openings, then a labelled schematic electroforming and strip.")

LG_CAPTION = (
    "<strong>LIGA from exposure to developed PMMA: the clearing-dose contour descends to the substrate.</strong> A "
    "2.5 GeV / 1.5 T bending magnet at 15 m exposes the PMMA in a 50 mm scan, through a 20 µm Al filter and a mask "
    "with 20 µm Au absorbers. Development is a threshold, without kinetics. Electroforming and strip are a schematic, "
    "not computed. <em>Model: LIGA / deep X-ray depth dose and exposure time ✅ · LIGA proximity diffraction ✅ (🔶 "
    "thin-screen absorber; pixel-averaged here) · Etch and pattern transfer 🗺️ (electroforming and strip "
    "schematic).</em>")


def liga_seq_draw(d, theme: S.Theme) -> str:
    beats = [(0, 0, 3.8)] + [(1, k, 0.7 if f < 1 else 2.2) for k, f in enumerate(LG_FRACS)] + [(2, 0, 3.0), (3, 0, 3.6), (4, 0, 3.4)]
    b = Board("liga-exposure-sequence", theme, 436, "LIGA: exposure to developed PMMA", (LG_ALT, LG_CAPTION), LG_STEPS, beats)
    s, t = b.s, tokens.theme(theme.name)
    material, edge = t["material"], t["material_stroke"]
    x0, y0, w, kx, kz = 40, 112, 480, 1.2, 0.46  # pixels per µm across and in depth
    sx, sw = 572, 196
    opens = _intervals(d["depths"][-1] >= LG_T_UM - (d["z"][1] - d["z"][0]), d["x"])
    vmax, clearing = float(d["D"].max()), d["th"]

    def bars(x: float, y: float, ax: float, height: float) -> None:
        """The gold absorbers of the 1:1 mask over the resist."""
        for c in (-LG_PITCH_UM, 0.0, LG_PITCH_UM):
            left, right = max(c - LG_CD_UM / 2, -LG_PITCH_UM), min(c + LG_CD_UM / 2, LG_PITCH_UM)
            s.rect(x + (left + LG_PITCH_UM) * ax, y, (right - left) * ax, height, fill=material["absorber"], stroke="none")

    def cleared(x: float, y: float, ax: float, az: float, share: float = 1.0) -> tuple:
        """Where the dose after ``share`` of the exposure has reached the clearing dose, for a drawing with its corner at (x, y).

        At the end the lowest slice is at that dose to five digits, by construction. The level is a hair below it, because
        a contour exactly on it would trace the numerical ripple of the slice.
        """
        *section, field = to_the_edges(d, -share * d["D"])
        return section, field, -clearing * (1 - 1e-4), lambda p: np.c_[x + (p[:, 0] + LG_PITCH_UM) * ax, y + p[:, 1] * az]

    def pmma(name: str, x: float, y: float, ax: float, az: float, sw: float) -> None:
        """What is left of the PMMA after the development."""
        with b.without(name, *cleared(x, y, ax, az), edge["resist"], sw):
            s.rect(x, y, 2 * LG_PITCH_UM * ax, LG_T_UM * az, fill=material["resist"], stroke="none")

    def metal(x: float, y: float, ax: float, az: float) -> None:
        """The electroformed metal, standing on the substrate whose surface is ``y``."""
        for a, c in opens:
            s.rect(x + (a + LG_PITCH_UM) * ax, y - LG_PLATE_UM * az, (c - a) * ax, LG_PLATE_UM * az, fill=material["metal"], stroke="none")

    def metal_outline(x: float, y: float, ax: float, az: float) -> None:
        for a, c in opens:
            left, right, up = x + (a + LG_PITCH_UM) * ax, x + (c + LG_PITCH_UM) * ax, y - LG_PLATE_UM * az
            s.path(f"M{K.fmt(left)},{K.fmt(y)}V{K.fmt(up)}H{K.fmt(right)}V{K.fmt(y)}", fill="none", stroke="ink2", sw=1.2, dash="5 3")

    def limit(x: float, top: float, bottom: float, color: str) -> None:
        s.line(x, top, x, bottom, color, 1.3, dash="5 4")

    top = y0 + 16  # the resist's surface; the mask is just above it
    bottom = top + kz * LG_T_UM

    def X(v: float) -> float:
        return x0 + (v + LG_PITCH_UM) * kx

    def Z(v: float) -> float:
        return top + v * kz

    with b.anim.layer("anim"):
        b.heads()
        with b.step(0):
            kd = w / 22  # pixels per kJ/cm³
            s.rich(x0, top - 10, "Depth (µm)")
            for v in (0, 5, 10, 15, 20):
                s.line(x0 + kd * v, top, x0 + kd * v, bottom, "axis" if v == 0 else "grid", 1.0)
            s.line(x0, bottom, x0 + w, bottom, "axis", 1.0)
            b.ticks_x(bottom, [(x0 + kd * v, str(v)) for v in (0, 5, 10, 15, 20)], "Absorbed dose at the end of the exposure (kJ/cm³)", x0)
            limit(x0 + kd * clearing, top, bottom, "orange")
            limit(x0 + kd * d["ceiling"], top, bottom, "ink2")
            curve = [(x0 + kd * v, Z(z)) for v, z in zip(d["Dd"], d["zd"])]
            b.trace(curve, "blue", 2.2)
            at = float(np.interp(150, d["zd"], d["Dd"]))
            s.rich(x0 + kd * at + 12, Z(150) + 4, f"after {d['T']:.0f} s", color="ink")
            s.rich(x0 + kd * clearing + 16, Z(470), f"clearing dose, {clearing:.0f} kJ/cm³")
            s.rich(x0 + kd * d["ceiling"] - 8, Z(60), f"damage ceiling, {d['ceiling']:.0f} kJ/cm³", anchor="end")
            s.rich(sx, top - 10, "**From the ring and the scan**")
            rows = (("Exposure", f"{d['T']:.0f} s"), ("Dose at the top", f"{d['top']:.1f} kJ/cm³"), ("Top to bottom", f"{d['ratio']:.2f} : 1"),
                    ("Mean photon, top", f"{d['E'][0]:.1f} keV"), ("Mean photon, bottom", f"{d['E'][1]:.1f} keV"))
            for i, (what, value) in enumerate(rows):
                s.rich(sx, top + 16 + 23 * i, what)
                s.rich(sx + sw, top + 16 + 23 * i, value, anchor="end", color="ink")
            b.note(sx, top + 148, sw, "The beam hardens on its way down: its soft photons are absorbed first.")
        with b.step(1):
            kd = sw / 9
            s.rich(x0, y0 - 10, "Depth (µm)")
            for v in (0, 3, 6, 9):
                s.line(sx + kd * v, top, sx + kd * v, bottom, "axis" if v == 0 else "grid", 1.0)
            s.line(sx, bottom, sx + sw, bottom, "axis", 1.0)
            b.ticks_x(bottom, [(sx + kd * v, str(v)) for v in (0, 3, 6, 9)], "Dose in the opening (kJ/cm³)", sx)
            limit(sx + kd * clearing, top, bottom, "orange")
            b.trace([(sx + kd * v, Z(z)) for v, z in zip(d["Dd"], d["zd"])], "muted", 1.2)
            s.rich(sx + kd * float(np.interp(250, d["zd"], d["Dd"])) + 9, Z(250) + 4, f"at {d['T']:.0f} s")
            for k, share in enumerate(LG_FRACS):
                with b.beat(1, k, fade=0.3):
                    b.field(share * d["D"], vmax, x0, top, w, bottom - top)
                    b.outline(f"dose{k}", *cleared(x0, top, kx, kz, share), "orange", 2.2)
                    b.trace([(sx + kd * share * v, Z(z)) for v, z in zip(d["Dd"], d["zd"])], "blue", 2.2)
                with b.beat(1, k, words=True):
                    s.rich(x0 + w, y0 - 10, f"**{share * d['T']:.0f} s** of {d['T']:.0f} s", anchor="end")
                    s.rich(sx, y0 - 10, f"Clears to **{d['depths'][k][d['i_open']]:.0f} µm**")
        t_plate, t_strip = b.span(3)[0], b.span(4)[0]
        with b.shown("pmma", b.span(2)[0], t_strip, 0.3, out=0.8):
            pmma("walls", x0, top, kx, kz, 1.8)
            s.rich(X(0), Z(LG_T_UM / 2) + 5, "PMMA", anchor="middle", color="ink")
        with b.step(2):
            s.rich(x0, y0 - 10, "Depth (µm)")
            b.note(sx, top + 10, sw, f"PMMA is gone wherever the dose is {clearing:.0f} kJ/cm³ or more: the engine's developed depth map, without "
                   f"development kinetics. The edges are averages over {d['x'][1] - d['x'][0]:.0f} µm pixels.", "A threshold")
        with b.shown("metal", *b.span(3, 4)):
            with b.growing("grow", bottom, t_plate + 0.4, 2.0):
                metal(x0, bottom, kx, kz)
            metal_outline(x0, bottom, kx, kz)
        for i, words in ((3, "Metal grows from the conductive substrate into the developed openings. No current density, voids or stress; "
                             "the height is illustrative."),
                         (4, f"The PMMA is gone. Metal structures {LG_PITCH_UM - LG_CD_UM:.0f} µm wide remain, {LG_PLATE_UM:.0f} µm tall "
                             "here, usable as a moulding insert.")):
            with b.step(i):
                s.rich(x0, top - 10, "Depth (µm)")
                b.note(sx, top + 10, sw, words, "Not simulated")
                for a, c in opens:
                    s.rich(X((a + c) / 2), Z(LG_T_UM - 60), "metal", anchor="middle", color="ink")
        with b.shown("mask", *b.span(1, 2)):
            s.rich(x0 - 8, y0 + 5, "mask", anchor="end")
            bars(x0, y0 - 4, kx, 9)
        with b.shown("depths", *b.span(0, 4)):
            b.ticks_y(x0, [(Z(v), str(v)) for v in range(0, 501, 100)])
        with b.shown("section", *b.span(1, 4)):
            b.substrate(x0, bottom, w, 36)
            s.rich(X(0), bottom + 23, "substrate", anchor="middle", color="ink")
            b.ticks_x(bottom + 36, [(X(v), _plain(v)) for v in range(-200, 201, 100)], "x (µm)", x0)

    with b.anim.layer("still"):
        for i in range(len(LG_STEPS)):
            x, y, width = b.tile(i, 217)
            ax, az, up, low = width / (2 * LG_PITCH_UM), 0.25, y + 9, y + 134
            if i == 0:
                kd = width / 22
                for v, color in ((clearing, "orange"), (d["ceiling"], "ink2")):
                    limit(x + kd * v, up, low, color)
                s.line(x, up, x, low, "axis", 1.0)
                s.line(x, low, x + width, low, "axis", 1.0)
                b.trace([(x + kd * v, up + az * z) for v, z in zip(d["Dd"], d["zd"])], "blue", 2.0)
                s.rich(x + kd * clearing, low + 18, f"{clearing:.0f}", anchor="middle")
                s.rich(x + width, low + 18, f"{d['ceiling']:.0f} kJ/cm³", anchor="end")
                continue
            if i in (1, 2):
                bars(x, y, ax, 5)
            if i == 1:
                b.field(LG_FRACS[3] * d["D"], vmax, x, up, width, low - up)
                b.outline("half", *cleared(x, up, ax, az, LG_FRACS[3]), "orange", 1.8)
                s.rich(x + width / 2, up + 70, f"{LG_FRACS[3] * d['T']:.0f} s", anchor="middle", color=ON_FIELD)
            elif i < 4:
                pmma(f"walls{i}", x, up, ax, az, 1.6)
            b.substrate(x, low, width, 18)
            if i > 2:
                metal(x, low, ax, az)
                metal_outline(x, low, ax, az)
        x, y = 2 * (S.COLUMN_PX + 28) / 3, 217 + 30  # the free sixth place: the key
        for k, (name, label) in enumerate((("absorber", "gold absorber"), ("resist", "PMMA"), ("metal", "metal"), ("substrate", "substrate"))):
            s.rect(x, y + 24 * k, 18, 12, name, sw=1.0, rx=2)
            s.rich(x + 28, y + 10 + 24 * k, label)
        s.line(x, y + 102, x + 18, y + 102, "orange", 2.0)
        s.rich(x + 28, y + 106, f"clearing dose, {clearing:.0f} kJ/cm³")
        s.line(x, y + 126, x + 18, y + 126, "ink2", 1.3, dash="5 4")
        s.rich(x + 28, y + 130, f"damage ceiling, {d['ceiling']:.0f} kJ/cm³")
    return b.render()


register(FigureSpec(
    name="liga-exposure-sequence",
    group="anim",
    compute=liga_seq_compute,
    draw=liga_seq_draw,
    alt=LG_ALT,
    caption=LG_CAPTION,
    pages=("processes/liga-deep-xray.md",),
    subdir="anim",
    kind="anim",
    fmt="svg",
    animated="svg",
))


# ---------------------------------------------------------------------------
# LELE: two engine exposures, threshold printing, schematic etches into a hard mask and the substrate
# ---------------------------------------------------------------------------

LE_CD, LE_PITCH, LE_NA, LE_SIGMA = 38.0, 76.0, 0.93, 0.8
LE_OVERLAY = 3.0
LE_HM, LE_RES, LE_SUB, LE_ETCH = 14.0, 40.0, 46.0, 28.0   # schematic stack heights (nm, illustrative)

_LE_PRINT = ("Multiple patterning", "simplified")
_LE_ETCH = (("Etch and pattern transfer", "planned"),)
LE_STEPS = (
    Step("Expose 1", f"Exposure 1: every other line, at {2 * LE_PITCH:.0f} nm pitch", (("Hopkins imaging", "implemented"), _LE_PRINT)),
    Step("Develop 1", "Development 1: resist stays where the image is below the threshold", (_LE_PRINT,)),
    Step("Etch 1", "Etch 1, into the hard mask: a schematic, not modelled", _LE_ETCH, computed=False),
    Step("Expose 2", f"Exposure 2: one pitch over, with a {LE_OVERLAY:.0f} nm overlay error", (("Hopkins imaging", "implemented"), _LE_PRINT)),
    Step("Develop 2", "Development 2: the lines in between", (_LE_PRINT,)),
    Step("Etch 2", "Etch 2, through both masks: a schematic, not modelled", _LE_ETCH, computed=False),
)


def lele_seq_compute(fast: bool):
    huv = native()
    src = huv.SourceConfig.arf_laser(LE_SIGMA)
    opt = huv.OpticsConfig(numerical_aperture=LE_NA)
    grid = huv.GridConfig(256, 1.1875)               # 304 nm: two double pitches
    res = huv.simulate_lele(src, opt, grid, LE_CD, LE_PITCH, overlay_x_nm=LE_OVERLAY)
    x = np.asarray(res.x_nm, dtype=float).copy()
    a1 = np.asarray(res.aerial1)
    a2 = np.asarray(res.aerial2_overlay)
    row = a1.shape[0] // 2
    d1, d2 = res.doses_mj_cm2
    I1, I2 = d1 * a1[row], d2 * a2[row]

    def mean_width(eth):
        ls = res.lines(eth)
        return float(np.mean([b - a for a, b in ls])) if ls else 0.0

    lo, hi = float(min(I1.min(), I2.min())), float(max(I1.max(), I2.max()))
    for _ in range(60):                               # dose-to-size: printed lines 38 nm wide
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if mean_width(mid) < LE_CD else (lo, mid)
    eth = (lo + hi) / 2
    p1, p2 = I1 < eth, I2 < eth                       # each exposure developed on its own (the engine's rule)
    union = np.asarray(res.printed_pattern(eth))[row].astype(bool)
    assert np.array_equal(union, p1 | p2), "per-exposure thresholds do not reproduce the engine's printed union"
    lines = res.lines(eth)
    widths = [b - a for a, b in lines]
    centres = sorted((a + b) / 2 for a, b in lines)
    pitches = np.diff(centres)
    assert len(lines) >= 3 and max(abs(w - LE_CD) for w in widths) < 0.5, f"line widths {widths}"
    walk = float(pitches.max() - pitches.min())
    assert abs(walk - 2 * LE_OVERLAY) < 0.2, f"pitch walk {walk:.2f} nm ≠ 2 × overlay"
    stated(pitches.min(), "73")
    stated(pitches.max(), "79")
    stated(LE_PITCH / 2 * LE_NA / src.wavelength_nm, "0.18")  # k₁ of the undivided pitch
    return {"x": x, "I1": I1 / d1, "I2": I2 / d2, "eth": eth / d1, "p1": p1, "p2": p2, "union": union, "lines": lines,
            "walk": walk}


LE_ALT = ("Animation of litho-etch-litho-etch for 38 nm lines at 76 nm pitch, dry ArF: exposure 1 and its printed resist "
          "lines, a schematic hard-mask etch, exposure 2 one pitch over with a 3 nm overlay error, and a schematic etch "
          "of the union whose pitch alternates 73 and 79 nm.")

LE_CAPTION = (
    "<strong>Two exposures one pitch apart print the split lines; a 3 nm overlay error walks the pitch, not the "
    "widths.</strong> The 38 nm lines at 76 nm pitch (k<sub>1</sub> = 0.18, unprintable in one dry ArF exposure) are "
    "split into two 152 nm-pitch exposures (NA 0.93, σ 0.8), each printed by a constant threshold. All etches and "
    "strips are a schematic, not computed. <em>Model: Hopkins imaging ✅ · multiple patterning 🔶 (two engine exposures, "
    "constant-threshold resist) · Etch and pattern transfer 🗺️ (schematic only).</em>")


class _Wafer:
    """The wafer of the LELE sequence in cross-section, ``w`` pixels wide; ``y`` is the surface of its substrate."""

    def __init__(self, board: Board, d, x0: float, y: float, w: float, scale: float):
        self.board, self.s, self.x0, self.y, self.w, self.scale = board, board.s, x0, y, w, scale
        half = (d["x"][1] - d["x"][0]) / 2
        self.lo, self.hi = float(d["x"][0] - half), float(d["x"][-1] + half)
        # each exposure leaves its own lines; what neither covers is etched
        self.first, self.second, self.spaces = (_intervals(m, d["x"]) for m in (d["p1"], d["p2"], ~d["union"]))
        self.everywhere = [(self.lo, self.hi)]

    def X(self, v: float) -> float:
        return self.x0 + (v - self.lo) / (self.hi - self.lo) * self.w

    def layer(self, material: str, lines, bottom: float, height: float) -> None:
        """Material from ``bottom`` nm above the substrate, ``height`` nm thick, over (left, right) intervals."""
        for a, b in lines:
            self.s.rect(self.X(a), self.y - (bottom + height) * self.scale, self.X(b) - self.X(a), height * self.scale, material, sw=0.8)

    def hard_mask(self, lines) -> None:
        self.layer("mirror", lines, 0, LE_HM)

    def resist(self, lines, bottom: float) -> None:
        self.layer("resist", lines, bottom, LE_HM + LE_RES - bottom)

    @property
    def trenches(self) -> tuple[list[tuple[float, float]], float]:
        return [(self.X(a), self.X(b)) for a, b in self.spaces], LE_ETCH * self.scale

    def substrate(self, etched: bool) -> None:
        self.board.substrate(self.x0, self.y, self.w, LE_SUB * self.scale, *(self.trenches if etched else ()))

    def pitches(self, lines) -> None:
        """The distances between the middles of the finished lines."""
        middles, y = [(a + b) / 2 for a, b in lines], self.y - 14
        for m in middles:
            self.s.line(self.X(m), y - 6, self.X(m), self.y, "ink", 1.0)
        for m, n in zip(middles, middles[1:]):
            self.s.line(self.X(m), y, self.X(n), y, "ink", 1.0, arrow="both")
            self.s.rich((self.X(m) + self.X(n)) / 2, y - 8, f"{n - m:.0f} nm", anchor="middle", color="ink")


def lele_seq_draw(d, theme: S.Theme) -> str:
    beats = [(0, 0, 3.4), (1, 0, 3.2), (2, 0, 2.2), (2, 1, 1.8), (3, 0, 3.4), (4, 0, 3.0), (5, 0, 3.0), (5, 1, 4.0)]
    b = Board("lele-sequence", theme, 426, "LELE: litho-etch-litho-etch", (LE_ALT, LE_CAPTION), LE_STEPS, beats)
    s = b.s
    x0, y0, w = 40, 112, 728
    wafer = _Wafer(b, d, x0, y0 + 126 + 81, w, 1.5)
    top = wafer.y - (LE_HM + LE_RES) * wafer.scale
    X = wafer.X
    one, two = (("I1", "blue", 2.2),), (("I2", "orange", 2.2),)
    done = lambda *names: tuple((name, "muted", 1.2) for name in names)  # noqa: E731 (exposures that are over)
    images = (one, one, done("I1"), done("I1") + two, two, done("I1", "I2"))

    def plot(i: int, view: _Wafer, y: float, height: float, full: bool = True) -> None:
        """The images of step ``i`` between 0.4 and 0.75 of the clear field, and the threshold of its exposure."""

        def I(v: float) -> float:  # noqa: E743 (the intensity)
            return y + height * (0.75 - v) / 0.35

        for name, color, sw in images[i]:
            b.trace([(view.X(x), I(v)) for x, v in zip(d["x"], d[name])], color, sw if full else 0.8 * sw)
        if not LE_STEPS[i].computed:
            return
        level = I(d["eth"])
        s.line(view.x0, level, view.x0 + view.w, level, "ink2", 1.2, dash="5 4")
        if full:
            # named over a space between two lines, where neither image comes down to it
            left, right = next((p, q) for p, q in view.spaces if p > 0)
            s.rich(view.X((left + right) / 2), level + 17, "threshold", anchor="middle")
            if LE_STEPS[i].head.startswith("Develop"):  # from each crossing down to the wall that it prints
                lines = view.first if i == 1 else view.second
                for v in sorted({v for line in lines for v in line if view.lo < v < view.hi}):
                    s.line(view.X(v), level, view.X(v), top, "muted", 1.0, dash="2 3")

    def inside(x: float, height: float, name: str) -> None:
        """The name of a layer, set in the layer at ``height`` nm above the substrate."""
        s.rich(X(x), wafer.y - height * wafer.scale + 4.5, name, anchor="middle", color="ink")

    middle_2 = [(p + q) / 2 for p, q in wafer.second]
    with b.anim.layer("anim"):
        b.heads()
        with b.shown("axes", *b.span(0, 5)):
            s.rich(x0, y0 - 10, "Intensity (clear field = 1)")
            for v in (0.5, 0.6, 0.7):
                y = y0 + 96 * (0.75 - v) / 0.35
                s.line(x0, y, x0 + w, y, "grid", 1.0)
                b.ticks_y(x0, [(y, f"{v}")])
            wafer.substrate(etched=True)
            b.etched(wafer.y, *wafer.trenches, b.span(5)[0] + 0.4)
            inside(0, -(LE_ETCH + LE_SUB) / 2, "substrate")  # below the trenches
            b.ticks_x(wafer.y + LE_SUB * wafer.scale, [(X(v), _plain(v)) for v in range(-150, 151, 50)], "x (nm)", x0)
            s.rich(x0 + w, wafer.y + LE_SUB * wafer.scale + 36, "Layer heights illustrative", anchor="end")
        for i in range(len(LE_STEPS)):
            with b.step(i):
                plot(i, wafer, y0, 96)
        # the layers, each for as long as it is on the wafer
        with b.shown("film", *b.span(0, 1)):
            wafer.hard_mask(wafer.everywhere)
        with b.shown("coat1", *b.span(0)):
            wafer.resist(wafer.everywhere, LE_HM)
        with b.shown("lines1", b.span(1)[0], b.at[2, 0][1], 0.3):
            wafer.resist(wafer.first, LE_HM)
        with b.shown("coat2", *b.span(3)):  # the second resist also fills the spaces between the hard-mask lines
            wafer.resist(wafer.everywhere, 0)
            inside(middle_2[0], LE_HM + LE_RES / 2, "resist 2")
        with b.shown("lines2", b.span(4)[0], b.at[5, 0][1], 0.3):
            wafer.resist(wafer.second, 0)
            for x in middle_2:
                inside(x, LE_HM + LE_RES / 2, "resist 2")
        with b.shown("mask", b.span(2)[0], b.at[5, 0][1], 0.3):
            wafer.hard_mask(wafer.first)
        with b.shown("names", b.span(0)[0], b.at[2, 0][1]):
            inside(0, LE_HM + LE_RES / 2, "resist")
        with b.shown("name", b.span(0)[0], b.at[5, 0][1]):
            inside(0, LE_HM / 2, "hard mask")
        with b.shown("trench", *b.span(5)):
            b.trench_outlines(wafer.y, *wafer.trenches)
        with b.beat(5, 1, fade=0.3):
            wafer.pitches(d["lines"])
            for p, q in d["lines"]:
                inside((p + q) / 2, -11, f"{q - p:.0f} nm")
            s.rich(x0 + w, top, f"Pitch walk **{d['walk']:.0f} nm**, twice the overlay error; widths unchanged", anchor="end")
    with b.anim.layer("still"):
        for i in range(len(LE_STEPS)):
            x, y, width = b.tile(i, 216)
            small = _Wafer(b, d, x, y + 114, width, 1.0)
            small.substrate(etched=i == 5)
            if i == 5:
                b.trench_outlines(small.y, *small.trenches)
                small.pitches(d["lines"])
                continue
            plot(i, small, y + 2, 44, full=False)
            if i == 3:
                small.resist(small.everywhere, 0)
            small.hard_mask(small.everywhere if i < 2 else small.first)
            if i in (0, 1):
                small.resist(small.everywhere if i == 0 else small.first, LE_HM)
            elif i == 4:
                small.resist(small.second, 0)
    return b.render()


register(FigureSpec(
    name="lele-sequence",
    group="anim",
    compute=lele_seq_compute,
    draw=lele_seq_draw,
    alt=LE_ALT,
    caption=LE_CAPTION,
    pages=("research-modules.md",),
    subdir="anim",
    kind="anim",
    fmt="svg",
    animated="svg",
    extra={"model_rows": {"Hopkins imaging": "Hopkins imaging (factorized TCC/SOCS)",
                          "multiple patterning": "Multiple patterning (LELE, SADP, SAQP)"}},
))
