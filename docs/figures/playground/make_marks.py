"""The twelve drawings on the playground's index page: one per explorer, a small line drawing of its own plot.

Each is computed with the formulas of the explorer's fallback figure (the ``make_*.py`` beside this file), so a drawing
cannot show a shape the explorer does not draw. They carry no words, numbers or scale. Three inks: ``ink`` for the
result, ``muted`` for what it is compared with, and the site's amber for the one thing to watch.

    python docs/figures/playground/make_marks.py            # write docs/assets/images/playground/mark-*-{light,dark}.svg
    python docs/figures/playground/make_marks.py --check    # run the drawings, write nothing

Standard library only; the bytes do not depend on the platform.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import explorer_panel as P  # noqa: E402
import registry  # noqa: E402
import svgkit as K  # noqa: E402

OUT = registry.IMAGES / "playground"
GENERATOR = "docs/figures/playground/make_marks.py"
PAGES = ("playground/index.md",)
W, H, BASE = 232, 100, 92  # the canvas, and the height of the axis on it


def _figure(name: str):
    """A figure script as a module. ``check_figures.py`` loads the scripts under a name of its own; registering them twice fails."""
    return sys.modules.get(f"huvfig_playground_make_{name}") or importlib.import_module(f"make_{name}")


CORE, WINDOW, PSM, TALBOT, FILM, MIRROR, TOOL, FAIL, BLUR, MULTI = map(_figure, (
    "playground_figures", "window_figure", "psm_figure", "talbot_figure", "thinfilm_figure", "multilayer_figure",
    "throughput_figure", "stochastics_figure", "resistblur_figure", "multipatterning_figure"))


def _steps(a: float, b: float, n: int) -> list[float]:
    return [a + (b - a) * i / n for i in range(n + 1)]


def _panel(s: K.Svg, xlim, ylim, *, x: float = 0, w: float = W, top: float = 8, axis: bool = True, **kw) -> P.Panel:
    if axis:
        s.line(x, BASE, x + w, BASE, "axis", 1.0)
    return P.Panel(s, x, top, w, BASE - top, xlim, ylim, **kw)


def rayleigh(s: K.Svg) -> None:
    p = _panel(s, (0.2, 0.75), (4, 420), ylog=True)
    at = {na: CORE.rayleigh(13.5, na, 0.3, 1.0) for na in _steps(0.2, 0.75, 110) + [0.33]}
    s.line(p.px(0.33), p.py(at[0.33]["dofExact"]), p.px(0.33), BASE, "accent", 1.2)
    for key, colour in (("dofExact", "muted"), ("halfPitch", "ink")):
        p.curve([(na, at[na][key]) for na in _steps(0.2, 0.75, 110)], colour, 1.7)
        p.dot(0.33, at[0.33][key], "accent", r=3.6)


def aerial(s: K.Svg) -> None:
    d = CORE.AERIAL_DEFAULT
    cx, cy, r, q = 45, 50, 25, CORE._ORDER_POS  # the pupil, and where the first orders fall in its units
    s.circle(cx, cy, r * d["sigma_out"], fill=s.tint("ink", 0.12), stroke="none")
    s.circle(cx, cy, r, stroke="ink", sw=1.5)
    s.circle(cx, cy, r * (1 + d["sigma_out"]), stroke="muted", sw=1.1, dash="3 3")
    for x in (-q, 0, q):
        s.circle(cx + x * r, cy, 3.4, fill="accent", stroke="none")
    p = _panel(s, (-d["pitch"], d["pitch"]), (0, 0.66), x=112, w=120)
    p.curve([(x, CORE._AERIAL_MODEL["at"](x)) for x in _steps(-d["pitch"], d["pitch"], 120)], "ink", 1.7)
    for centre in (-d["pitch"], 0, d["pitch"]):
        a, b = max(-d["pitch"], centre - d["cd"] / 2), min(d["pitch"], centre + d["cd"] / 2)
        s.rect(p.px(a), BASE - 4, p.px(b) - p.px(a), 4, fill="muted", stroke="none")


def psm(s: K.Svg) -> None:
    pitch = PSM.pitch_of(PSM.K1)
    p = _panel(s, (-pitch, pitch), (-0.24, 0.72), top=4, axis=False)
    xs = _steps(-pitch, pitch, 200)
    for mask, colour, dash in (("att", "muted", "4 3"), ("binary", "muted", None), ("alt", "ink", None)):
        p.curve([(x, PSM._IMG[mask].at(x)) for x in xs], colour, 1.7 if mask == "alt" else 1.2, dash=dash)
    # the alternating mask below: a raised opening has phase 0, a sunk one phase π, the level between is opaque
    q, y, h = PSM.DUTY * pitch / 2, 89.0, 6.5
    pts = [(-pitch, y)]
    for centre, up in ((-pitch / 2, -h), (pitch / 2, h)):
        a, b = centre - (pitch / 2 - q), centre + (pitch / 2 - q)
        pts += [(a, y), (a, y + up), (b, y + up), (b, y)]
    pts.append((pitch, y))
    s.polyline([(p.px(x), v) for x, v in pts], "accent", 1.5)


def window(s: K.Svg) -> None:
    t = WINDOW._T
    p = _panel(s, (-t.reach, t.reach), (0.87, 1.16), axis=False, top=4)
    lims = [(z, *t.limits(z)) for z in _steps(-t.reach, t.reach, 80)]
    p.between([v[0] for v in lims], [v[1] for v in lims], [v[2] for v in lims], s.tint("ink", 0.1))
    for k in (1, 2):
        p.curve([(v[0], v[k]) for v in lims], "ink", 1.7)
    z = WINDOW._DOF / 2
    lo, hi = t.limits(z)
    s.rect(p.px(-z), p.py(hi), p.px(z) - p.px(-z), p.py(lo) - p.py(hi), fill="none", stroke="accent", sw=1.6)


def talbot(s: K.Svg) -> None:
    g, (zt, _exact) = TALBOT.Grating(), TALBOT.talbot_lengths(TALBOT.LAM, TALBOT.PITCH)
    step, cols, rows = 5.8, 40, 16  # four periods across, one Talbot length up
    cells = [[g.intensity(TALBOT.PITCH * (i + 0.5) / 10, zt * j / (rows - 1)) for i in range(cols)] for j in range(rows)]
    top = max(map(max, cells))
    sizes: dict[int, list[str]] = {}
    for j, row in enumerate(cells):
        for i, v in enumerate(row):
            n = round(6 * (v / top) ** 0.5)
            if n:
                sizes.setdefault(n, []).append(f"M{K.fmt((i + 0.5) * step)} {K.fmt(94 - j * 5.8)}h.01")
    for n, dots in sorted(sizes.items()):
        s.path("".join(dots), fill="none", stroke="ink", sw=0.8 * n)
    for y in (94, 7):  # the grating, and the plane where its image returns
        s.line(0, y + (4 if y == 94 else -5), W, y + (4 if y == 94 else -5), "muted" if y == 94 else "accent", 1.5)


def shotnoise(s: K.Svg) -> None:
    lams = [lam for _slot, _name, lam in CORE.SN_FAMILIES]
    for x, key, lim in ((0, "count", (130, 9e6)), (124, "relSigma", (3.2e-4, 0.085))):
        p = _panel(s, (5, 100), lim, x=x, w=108, xlog=True, ylog=True)
        for lam in lams:
            v = {a: CORE.shot_noise(lam, CORE.SN_DOSE, a * a)[key] for a in (5, 20, 100)}
            p.curve([(5, v[5]), (100, v[100])], "ink" if lam == 13.5 else "muted", 1.7 if lam == 13.5 else 1.2)
            if lam == 13.5:
                p.dot(20, v[20], "accent", r=3.6)


def stochastics(s: K.Svg) -> None:
    o = FAIL.OPEN
    p = _panel(s, (0, 130), (-24, 0), top=4)
    p.href(o["target"], dash="1.5 3")
    for d, _slot in FAIL.SIZES:
        per_dose = FAIL.absorbed_photons(o["wavelength"], 1.0, FAIL.contact_area(d), o["f_abs"])
        p.curve([(x, FAIL.log10_fail(per_dose * x, o["margin"])) for x in _steps(0.5, 130, 130)],
                "ink" if d == o["diameter"] else "muted", 1.7 if d == o["diameter"] else 1.2)
    p.dot(o["dose"], FAIL._O["log10"], "accent", r=3.6)


def throughput(s: K.Svg) -> None:
    p = _panel(s, (3, 3e4), (5, 700), xlog=True, ylog=True, top=4)
    powers = [10 ** e for e in _steps(0.5, 4.45, 120)]
    p.curve([(w, 3600 / TOOL.euv(power_w=w)["t_scan"]) for w in powers], "muted", 1.2, dash="4 3")
    p.href(TOOL._CEIL, dash="4 3")
    p.curve([(w, TOOL.euv(power_w=w)["wph"]) for w in powers], "ink", 1.7)
    p.dot(250, TOOL._SN["wph"], "accent", r=3.6)


def multilayer(s: K.Svg) -> None:
    lams = MIRROR.LAMS[60:341]
    refl = MIRROR._R[60:341]
    p = _panel(s, (lams[0], lams[-1]), (0, 0.76), top=4)
    train = [r ** MIRROR.MIRRORS for r in refl]
    p.curve([(lam, 0.73 * v / max(train)) for lam, v in zip(lams, train)], "accent", 1.6)
    p.curve(list(zip(lams, refl)), "ink", 1.7)


def thinfilm(s: K.Svg) -> None:
    p = _panel(s, (20, 500), (0, 0.62), top=4)
    ds = _steps(20, 500, 320)
    p.curve([(d, FILM.refl(d)) for d in ds], "ink", 1.6)
    barc, _r = min(FILM.barc_minima(), key=lambda m: m[1])  # the thickness that reflects least into the resist
    p.curve([(d, FILM.refl(d, barc)) for d in ds], "accent", 1.6)


def resistblur(s: K.Svg) -> None:
    o, h = BLUR.OPEN, BLUR._O["h"]
    pitch, xs = o["pitch"], _steps(-o["pitch"], o["pitch"], 200)
    top = _panel(s, (-pitch, pitch), (0.1, 0.52), top=2, axis=False)
    top.h = 40
    top.curve([(x, BLUR.image(h, pitch, 0.0, x)) for x in xs], "muted", 1.2, dash="4 3")
    top.curve([(x, BLUR.image(h, pitch, o["blur"], x)) for x in xs], "ink", 1.7)
    p = _panel(s, (-pitch, pitch), (0, 1.0), top=56)
    left = [(x, BLUR.thickness(BLUR.image(h, pitch, o["blur"], x), o["threshold"], o["gamma"])) for x in xs]
    p.area(left, s.tint("ink", 0.12))
    p.curve(left, "ink", 1.5)
    half = BLUR._O["cd"] / 2
    s.line(p.px(-half), p.py(0.5), p.px(half), p.py(0.5), "accent", 1.6)
    for x in (-half, half):
        s.line(p.px(x), p.py(0.5) - 4, p.px(x), p.py(0.5) + 4, "accent", 1.6)


def multipatterning(s: K.Svg) -> None:
    pitch, target = MULTI._P, MULTI._T
    x = lambda v: v * W / (2 * pitch)  # noqa: E731
    rows = (([((pitch - 1.5 * target) / 2, (pitch + 1.5 * target) / 2)], 28, "muted"), (MULTI._SAQP["spacer1"], 60, "ink2"),
            (MULTI._SAQP["lines"], BASE, "accent"))
    for bars, base, colour in rows:
        for a, b in [(a + k * pitch, b + k * pitch) for k in (0, 1) for a, b in bars]:
            s.rect(x(a), base - 20, x(b) - x(a), 20, fill=s.tint(colour, 0.85), stroke="none")
        s.line(0, base, W, base, "axis", 1.0)


#: explorer -> (drawing, alt text)
MARKS = {
    "rayleigh": (rayleigh, "Two curves fall as the numerical aperture grows: the depth of focus above, the printed half-pitch below, "
                           "with one aperture marked on both."),
    "aerial": (aerial, "Left, a lens pupil with three diffraction orders, the outer two just outside its rim; right, the image of a "
                       "grating over two periods."),
    "psm": (psm, "Three images of one grating, the tallest from an alternating phase-shift mask, whose stepped profile is drawn below them."),
    "window": (window, "The region of focus and dose that prints in specification, widest at best focus, with the largest usable "
                       "rectangle drawn inside it."),
    "talbot": (talbot, "A woven pattern of light behind a grating, drawn in dots; at the upper line the grating's own image has returned."),
    "shotnoise": (shotnoise, "Left, photon counts rise with feature size in five parallel lines; right, their relative noise falls. "
                             "The EUV line is marked."),
    "stochastics": (stochastics, "Three lines fan out and fall: failure probability against dose for three contact sizes, crossing a "
                                 "dotted target."),
    "throughput": (throughput, "Wafers per hour rise with source power, then bend at a knee and run flat along a dashed ceiling."),
    "multilayer": (multilayer, "The broad reflectance peak of one mirror, and inside it the much narrower peak left after eleven, "
                               "each drawn to its own height."),
    "thinfilm": (thinfilm, "Reflectance swings up and down as the resist gets thicker; with an anti-reflective coating the same curve "
                           "is nearly flat."),
    "resistblur": (resistblur, "An image before blur, dashed, and flatter after it; below, the rounded resist lines it leaves, one "
                               "line's width marked."),
    "multipatterning": (multipatterning, "Three rows of bars: two wide printed mandrels, four spacers on their sides, and eight fine "
                                         "lines at a quarter of the pitch."),
}
CAPTION = ("<strong>{alt}</strong> Computed with the explorer's formulas; no scale. "
           "<em>Closed-form toy, same formulas as the explorer; not the engine.</em>")


def render(name: str, theme: str) -> str:
    draw, alt = MARKS[name]
    s = K.Svg(W, H, theme, f"The {name} explorer, drawn small", alt, generator=GENERATOR)
    draw(s)
    return s.render()


for _name, (_draw, _alt) in MARKS.items():
    registry.register(registry.AssetSpec(
        name=f"mark-{_name}", kind="schematic", group="playground", subdir="playground", fmt="svg", alt=_alt,
        caption=CAPTION.format(alt=_alt), pages=PAGES, platform_independent=True,
        generator=lambda n=_name: K.write_pair(f"mark-{n}", lambda theme: render(n, theme), OUT),
    ), module="make_marks.py")


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    for name in MARKS:
        if "--check" in argv:
            render(name, "dark")
            continue
        for p in K.write_pair(f"mark-{name}", lambda theme, n=name: render(n, theme), OUT):
            print(f"wrote {registry.rel_to_repo(p)} ({p.stat().st_size / 1024:.1f} KB)")
    print(f"marks: {len(MARKS)} drawings")
    return 0


if __name__ == "__main__":
    sys.exit(main())
