"""Home-page figures: "Five generations, one pattern" and the first run beside its code.

The first: five engine-computed aerial images of equal lines and spaces, one per exposure
generation, all at the same k₁ = 0.35 under an x-dipole, so the tiles look alike while
the pitch they print shrinks from 217 nm (KrF, NA 0.80) to 17.2 nm (High-NA EUV, NA 0.55).
The wavelengths and numerical apertures are the published ones; nothing here is a model of
a particular tool. The second: mask, image and intensity cut of the page's own code example on
one x axis. Every number printed on a figure comes from the engine call that drew it.

Both are SVG: the image of a line pattern varies along x only, so a gradient through the
computed intensities is the image. The home page's column is wider than the page column and
its code sits beside a narrower one, so each figure has a width of its own, and a twin for phones.
"""

from __future__ import annotations

import numpy as np

import style as S
import svgkit as K
import tokens
from common import FigureSpec, native, register
from fig_imaging import first_image_compute

#: CSS px: the inside of a figure card across the home page's column, beside its code (``.huv-beside``), on a phone
WIDE, BESIDE, PHONE = 1058, 528, 342
GENERATOR = "docs/figures/sim/fig_home.py"
RAMP = K.field_ramp()

K1 = 0.35
#: x-dipole: pole centre at σ_c = 1/(4 k₁) (two-beam geometry: 0 and −1 orders symmetric about the axis), pole radius 0.15
DIPOLE_SIGMA_C = 1.0 / (4.0 * K1)
DIPOLE_RADIUS = 0.15
#: Published wavelength / NA pairs; the engine factories supply λ, the optics presets supply NA and n.
GENERATIONS = (
    # key, label, source factory, optics factory
    ("krf", "KrF", lambda huv: huv.SourceConfig.krf_laser(0.9), lambda huv: huv.OpticsConfig(numerical_aperture=0.80, flare_fraction=0.0)),
    ("arf", "ArF dry", lambda huv: huv.SourceConfig.arf_laser(0.9), lambda huv: huv.OpticsConfig(numerical_aperture=0.93, flare_fraction=0.0)),
    ("arfi", "ArF immersion", lambda huv: huv.SourceConfig.arf_laser(0.9),
     lambda huv: huv.OpticsConfig.immersion(numerical_aperture=1.35, immersion_index=1.437, flare_fraction=0.0)),
    ("euv", "EUV", lambda huv: huv.SourceConfig.lpp_sn_13nm5(0.9), lambda huv: huv.OpticsConfig.euv_nxe()),
    ("hna", "High-NA EUV", lambda huv: huv.SourceConfig.lpp_sn_13nm5(0.9), lambda huv: huv.OpticsConfig.euv_high_na()),
)
#: Largest allowed spread of the five contrasts: the tiles must look alike.
CONTRAST_SPREAD_MAX = 0.15


def _along_x(intensity) -> np.ndarray:
    """The intensity along x of an image of lines, closed periodically; an image that varies along y is refused."""
    if float(np.ptp(intensity, axis=0).max()) > 1e-9:
        raise AssertionError("the image of a line pattern must not vary along the lines")
    row = np.asarray(intensity)[0]
    return np.append(row, row[0])


def generations_compute(fast: bool):
    huv = native()
    size = 64 if fast else 128
    tiles = []
    for key, label, make_source, make_optics in GENERATIONS:
        src = make_source(huv).with_illumination("dipole", DIPOLE_SIGMA_C, DIPOLE_RADIUS, 0.0)
        optics = make_optics(huv)
        lam, na = src.wavelength_nm, optics.numerical_aperture
        pitch = 2.0 * K1 * lam / na  # half-pitch = k₁ λ / NA
        mask = huv.MaskConfig.line_space(pitch / 2, pitch)
        grid = mask.commensurate_grid(size, 2.0 * pitch / size)  # exactly two periods per tile
        if abs(grid.periods_in_field(pitch) - 2.0) > 1e-9:
            raise AssertionError(f"{key}: the field holds {grid.periods_in_field(pitch)} periods, not 2")
        eng = huv.SimulationEngine(src, optics, mask, grid=grid, max_kernels=64)
        img = eng.compute_aerial_image(0.0)
        tiles.append({
            "key": key, "label": label, "wavelength_nm": lam, "na": na, "index": optics.immersion_index,
            "obscuration": optics.central_obscuration, "pitch_nm": pitch, "half_pitch_nm": pitch / 2,
            "field_nm": grid.field_size_nm(), "pixel_nm": grid.pixel_nm, "along_x": _along_x(np.array(img.intensity, dtype=float)),
            "contrast": img.image_contrast(), "kernels": eng.num_kernels(), "source_points": len(eng.source_points()[0]),
        })
    contrasts = np.array([t["contrast"] for t in tiles])
    spread = float(contrasts.max() - contrasts.min())
    if spread > CONTRAST_SPREAD_MAX:
        raise AssertionError(f"five-generation contrasts spread {spread:.3f} > {CONTRAST_SPREAD_MAX} ({contrasts.round(3)})")
    ratio = tiles[0]["pitch_nm"] / tiles[-1]["pitch_nm"]
    if not 12.0 < ratio < 13.2:
        raise AssertionError(f"pitch ratio KrF/High-NA is {ratio:.2f}, expected ≈ 12.6")
    return {"tiles": tiles, "spread": spread, "ratio": ratio, "k1": K1, "sigma_c": DIPOLE_SIGMA_C}


def _fmt_nm(v: float) -> str:
    return f"{v:.0f}" if v >= 100 else f"{v:.1f}"


def _field(v: float) -> str:
    """The field ramp's colour for a relative intensity."""
    return "#%02x%02x%02x" % RAMP[round(min(1.0, v) * 255)]


def _image(s: K.Svg, id: str, x: float, y: float, w: float, h: float, along_x, vmax: float, step: int) -> None:
    """The aerial image as a gradient through every ``step``-th intensity, in the field ramp."""
    values = along_x[::step]
    s.rect(x, y, w, h, fill=s.gradient_h(id, [(i / (len(values) - 1), _field(v / vmax)) for i, v in enumerate(values)]))


def _pitch_bar(s: K.Svg, x0: float, x1: float, y: float) -> None:
    s.line(x0, y, x1, y, "ink", 1.2)
    for x in (x0, x1):
        s.line(x, y - 4, x, y + 4, "ink", 1.2)


def generations_draw(d, th: S.Theme):
    """Five tiles in a row. Under each one the bar of one pitch: the same length five times, beside a number that
    shrinks 12.6x. The scene (k₁, dipole, two periods per tile, contrast) is in the caption."""
    tiles, gap, h, top = d["tiles"], 14, 150, 56
    w = (WIDE - gap * (len(tiles) - 1)) / len(tiles)
    s = K.Svg(WIDE, top + h + 64, th.name, GENERATIONS_TITLE, GENERATIONS_ALT, generator=GENERATOR)
    vmax = max(float(t["along_x"].max()) for t in tiles)
    for k, t in enumerate(tiles):
        x = k * (w + gap)
        s.text(x, 15, t["label"], size=17, anchor="start", weight=600)
        s.text(x, 37, f"{_fmt_nm(t['wavelength_nm'])} nm · NA {t['na']:.2f}", anchor="start", color="ink2")
        s.rect(x, top - 8, w, 3, fill=tokens.wavelength_color(t["wavelength_nm"]))
        _image(s, f"i{k}", x, top, w, h, t["along_x"], vmax, len(t["along_x"]) // 32)
        _pitch_bar(s, x + w / 4, x + 3 * w / 4, top + h + 13)  # from the middle of a space to the middle of the next
        s.text(x + w / 2, top + h + 38, f"pitch {_fmt_nm(t['pitch_nm'])} nm", size=17, weight=600)
        s.text(x + w / 2, top + h + 60, f"{_fmt_nm(t['half_pitch_nm'])} nm lines", color="ink2")
    return s.render()


def generations_phone(d, th: S.Theme):
    """The same tiles one under the other, each with its numbers over it."""
    tiles, row, h = d["tiles"], 104, 48
    s = K.Svg(PHONE, row * len(tiles) - 12, th.name, GENERATIONS_TITLE, GENERATIONS_ALT, generator=GENERATOR)
    vmax = max(float(t["along_x"].max()) for t in tiles)
    for k, t in enumerate(tiles):
        y = k * row
        s.text(0, y + 13, t["label"], size=15, anchor="start", weight=600)
        s.text(0, y + 31, f"{_fmt_nm(t['wavelength_nm'])} nm · NA {t['na']:.2f}", size=13, anchor="start", color="ink2")
        s.text(PHONE, y + 13, f"pitch {_fmt_nm(t['pitch_nm'])} nm", size=15, anchor="end", weight=600)
        s.text(PHONE, y + 31, f"{_fmt_nm(t['half_pitch_nm'])} nm lines", size=13, anchor="end", color="ink2")
        s.rect(0, y + 38, PHONE, 2, fill=tokens.wavelength_color(t["wavelength_nm"]))
        _image(s, f"i{k}", 0, y + 42, PHONE, h - 8, t["along_x"], vmax, len(t["along_x"]) // 32)
        _pitch_bar(s, PHONE / 4, 3 * PHONE / 4, y + 88)
    return s.render()


GENERATIONS_TITLE = "Five generations, one pattern"
GENERATIONS_ALT = (
    "Five computed aerial images of equal lines and spaces that look alike: KrF 248 nm at NA 0.80 printing a 217 nm "
    "pitch, ArF 193 nm at NA 0.93 (146 nm), ArF immersion NA 1.35 (100 nm), EUV 13.5 nm at NA 0.33 (28.6 nm) and "
    "High-NA EUV at NA 0.55 (17.2 nm), all at k1 = 0.35 with contrast about 0.9."
)

register(FigureSpec(
    name="home-generations",
    group="home",
    compute=generations_compute,
    draw=generations_draw,
    alt=GENERATIONS_ALT,
    caption="<strong>Five generations, one pattern at k<sub>1</sub> = 0.35: the pitch shrinks 12.6×, the image "
            "barely changes.</strong> Each tile is a computed aerial image of equal lines and spaces (two periods, "
            "contrast 0.90) under an x-dipole (σ<sub>c</sub> ≈ 0.71, pole radius 0.15) at the half-pitch the published "
            "λ and NA allow; no tool is modelled. Thin mask, no flare, no resist. <em>Model: Hopkins imaging ✅ · "
            "illumination pupil fills ✅ · refractive and immersion optics ✅ (water n = 1.437) · EUV projection optics "
            "🔶 (isotropic pupil, assumed 0.2·NA obscuration at NA 0.55, no mask 3D).</em>",
    pages=("index.md", "README.md"),
    fmt="svg",
    narrow=True,
    requires=("illumination",),
    extra={
        "draw_narrow": generations_phone,
        "width": {"README.md": 820},
        "model_rows": {
            "Hopkins imaging": "Hopkins imaging (factorized TCC/SOCS)",
            "refractive and immersion optics": ["Refractive projection optics (dry)", "Immersion lithography (193i)"],
            "EUV projection optics": "EUV scanner projection optics (NA 0.33 / High-NA 0.55)",
        },
    },
))


# ---------------------------------------------------------------------------
# The first run: mask, image and cut on one x axis
# ---------------------------------------------------------------------------

RUN_TITLE = "The first run, drawn: mask, aerial image, intensity"
RUN_ALT = (
    "The code example's result drawn on one x axis: a mask with 65 nm lines on a 180 nm pitch, the aerial image it "
    "forms at the wafer, and the intensity along x, which falls below the 0.3 threshold over 41.2 nm; contrast 0.454, "
    "NILS 0.65."
)


def _run(d, th: S.Theme, width: float, head: float, note: float) -> str:
    s = K.Svg(width, 396, th.name, RUN_TITLE, RUN_ALT, generator=GENERATOR)
    p, cd, thr = d["pitch"], d["cd"], d["threshold"]
    left, right = d["edges"]
    x0 = 2.9 * note
    plot = K.Plot(s, x0, 206, width - x0, 162, (-p, p), (0.0, 1.0))
    x = plot.px

    def title(y: float, name: str, more: str) -> None:
        s.text(x0, y, name, size=head, anchor="start", weight=600)
        s.text(x0 + K.text_width(name, head, 600) + 8, y, more, size=note, anchor="start", color="ink2")

    # the mask: opaque lines, one pitch apart
    title(13, "Mask", f"{cd:.0f} nm lines, {p:.0f} nm pitch")
    s.rect(x0 + 0.5, 23.5, width - x0 - 1, 13, stroke="axis", sw=1)
    for centre in (-p, 0.0, p):
        a, b = max(-p, centre - cd / 2), min(p, centre + cd / 2)
        s.rect(x(a), 23, x(b) - x(a), 14, fill="ink2")

    # what reaches the wafer. The field holds one period: shown twice, with the line between two spaces
    title(65, "Aerial image", "light at the wafer")
    period = _along_x(np.asarray(d["intensity"], dtype=float))[:-1]
    n = len(period)
    two = period[(np.arange(2 * n + 1) + n // 2) % n]
    _image(s, "light", x0, 75, width - x0, 88, two, 1.0, n // 32)

    # the cut, with the field ramp standing at its intensity axis
    title(191, "Intensity along x", "1 = open mask")
    stops = "".join(f'<stop offset="{K.fmt(100 * v)}%" stop-color="{_field(v)}"/>' for v in np.linspace(0, 1, 13))
    s.defs.append(f'<linearGradient id="ramp" x1="0" y1="1" x2="0" y2="0">{stops}</linearGradient>')
    s.rect(x0 - 8, plot.y, 5, plot.h, fill="url(#ramp)")
    s.rect(x(left), plot.py(thr), x(right) - x(left), plot.py(0) - plot.py(thr), fill="grid")
    for v, label in ((0.0, "0"), (0.5, "0.5"), (1.0, "1")):
        if v:
            s.line(x0, plot.py(v), width, plot.py(v), "grid", 1.0)
        s.text(x0 - 14, plot.py(v) + 0.35 * note, label, size=note, anchor="end", color="ink2")
    s.line(x0, plot.py(0), width, plot.py(0), "axis", 1.0)
    s.line(x0, plot.py(thr), width, plot.py(thr), "ink2", 1.2, dash="5 4")
    plot.curve([(float(a), float(v)) for a, v in zip(np.linspace(-p, p, 2 * n + 1)[::4], two[::4])], "blue", 2.2)
    s.text(x(-p / 2), plot.py(thr) + 1.35 * note, f"threshold {thr}", size=note, color="ink2")
    y = plot.py(thr / 2)
    s.line(x(left), y, x(right), y, "ink", 1.3, arrow="both")
    s.text(x(right) + 8, y + 0.35 * head, f"{d['cd_nm']:.1f} nm printed", size=head, anchor="start", weight=600)
    s.text(width, plot.y + 1.45 * note, f"contrast {d['contrast']:.3f}", size=note, anchor="end", color="ink2")
    s.text(width, plot.y + 2.85 * note, f"NILS {d['nils']:.2f}", size=note, anchor="end", color="ink2")
    for v, anchor in ((-p, "start"), (-p / 2, "middle"), (0.0, "middle"), (p / 2, "middle"), (p, "end")):
        s.text(x(v), plot.y + plot.h + 8 + note, f"{v:.0f}{' nm' if v == p else ''}".replace("-", "−"), size=note, anchor=anchor, color="ink2")
    return s.render()


register(FigureSpec(
    name="home-first-run",
    group="home",
    compute=first_image_compute,
    draw=lambda d, th: _run(d, th, BESIDE, 14.5, 13.5),
    alt=RUN_ALT,
    caption="<strong>What that call returns, drawn.</strong> The mask, its image at the wafer and the intensity along "
            "one cut, on one x axis: the 65 nm line of the mask prints 41.2 nm wide, where the light stays under the "
            "0.3 threshold. F<sub>2</sub> laser at 157.63 nm, NA 0.75, σ 0.7. <em>Model: Hopkins imaging (factorized "
            "TCC/SOCS) ✅; thin mask, 2 % uniform flare, no resist.</em>",
    pages=("index.md", "README.md"),
    fmt="svg",
    narrow=True,
    extra={"draw_narrow": lambda d, th: _run(d, th, PHONE, 14, 13), "width": {"README.md": BESIDE}},
))
