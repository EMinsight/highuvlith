"""Simulator figures for the narrative site sections (History, Process nodes, Future).

Wherever a page has a "Try it" example, the figure uses the same source, optics, mask
and grid, so the numbers printed by the example and the curves agree. Outputs go to
``docs/assets/images/sim/site/``.

Captions follow the grammar of ``docs/figures/README.md`` (a ``<strong>`` lead, ≤ 3
sentences, an ``<em>Model: …</em>`` trailer whose labels resolve to capability-matrix
rows through ``SITE_ROWS``).
"""

from __future__ import annotations

import math

import matplotlib.ticker
import numpy as np
from matplotlib import pyplot as plt

import style as S
from common import FINE, FigureSpec, between_samples, native, register, stated

HC = 1239.84193  # eV nm

#: Caption labels of this file → the exact capability-matrix rows they abbreviate.
SITE_ROWS = {
    "Hopkins imaging": "Hopkins imaging (factorized TCC/SOCS)",
    "immersion lithography": "Immersion lithography (193i)",
    "EUV projection optics": "EUV scanner projection optics (NA 0.33 / High-NA 0.55)",
    "Schwarzschild objective": "Schwarzschild reflective objective",
    "vector imaging": "Vector (polarized) high-NA imaging",
    "broadband imaging": "Broadband imaging (`compute_multiwavelength`)",
    "narrow-band approximation": "Narrow-band polychromatic (`compute_polychromatic`)",
    "refractive optics": "Refractive projection optics (dry)",
    "multiple patterning": "Multiple patterning (LELE, SADP, SAQP)",
    "LIGA depth dose": "LIGA / deep X-ray depth dose and exposure time",
    "multi-beam interference": "Multi-beam interference / two-photon",
    "Talbot / DTL": "Talbot / DTL / ATL proximity lithography",
    "multilayer mirrors": "EUV/BEUV multilayer mirrors",
    "laser-produced plasma": "Laser-produced plasma (Sn 13.5; Gd 6.7; Tb 6.5 nm)",
    "dose-limited throughput": "Dose-limited wafer throughput",
    "SSMB": "SSMB storage ring",
    "quantum lithography": "Quantum lithography (N-photon / N00N)",
    "LER/LWR": "LER/LWR Monte Carlo",
}


def _engine(huv, src, opt, mask, grid, **kw):
    return huv.SimulationEngine(src, opt, mask, grid=grid, **kw)


def _profile(img):
    a = np.asarray(img.intensity)
    return np.asarray(img.x_nm), a[a.shape[0] // 2]


def _ls(huv, src, opt, pitch, cd=None, size=64, per=32, focus=0.0, **kw):
    """Contrast of a pitch/2 (or cd) line/space grating on a two-period commensurate field, one point of a sweep."""
    mask = huv.MaskConfig.line_space(pitch / 2 if cd is None else cd, pitch)
    eng = _engine(huv, src, opt, mask, huv.GridConfig(size, pitch / per), **{**FINE, **kw})
    return eng.compute_aerial_image(focus).image_contrast()


def _site(name, compute, draw, alt, caption, pages, **kw):
    extra = dict(kw.pop("extra", None) or {})
    extra.setdefault("model_rows", SITE_ROWS)
    register(FigureSpec(name=name, group="site", subdir="site", compute=compute, draw=draw, alt=alt,
                        caption=caption, pages=pages, extra=extra, **kw))


# ===========================================================================
# History
# ===========================================================================

ERAS = (("g-line, NA 0.45 (1987)", "hg_g_line", 0.45), ("i-line, NA 0.63 (1994)", "hg_i_line", 0.63),
        ("KrF, NA 0.68 (1998)", "krf_laser", 0.68), ("ArF, NA 0.92 (2004)", "arf_laser", 0.92))


def eras_compute(fast):
    huv = native()
    mask = huv.MaskConfig.line_space(200.0, 400.0)
    grid = huv.GridConfig(128, 6.25)
    out = []
    for label, factory, na in ERAS:
        src = getattr(huv.SourceConfig, factory)(0.5)
        img = _engine(huv, src, huv.OpticsConfig(numerical_aperture=na), mask, grid).compute_aerial_image(0.0)
        x, p = _profile(img)
        out.append({"label": label, "x": x, "p": p, "c": img.image_contrast(), "k1": 200.0 * na / src.wavelength_nm})
    return out


def _lines(cd, pitch, lo, hi):
    """The absorber intervals of a line/space mask with a line centred at 0, cut to ``lo`` … ``hi``."""
    first, last = math.floor((lo + cd / 2) / pitch), math.ceil((hi - cd / 2) / pitch)
    spans = ((max(lo, k * pitch - cd / 2), min(hi, k * pitch + cd / 2)) for k in range(first, last + 1))
    return [(a, b) for a, b in spans if b > a]


def _printed(x, dark):
    """The intervals in which a sampled profile prints: runs of ``dark`` samples, each one pixel wide."""
    dx = x[1] - x[0]
    edge = np.flatnonzero(np.diff(np.concatenate([[False], dark, [False]]).astype(int)))
    return [(x[a] - dx / 2, x[b - 1] + dx / 2) for a, b in zip(edge[::2], edge[1::2])]


def _profiles(ax, rows, th, cd, pitch, lo, hi, label="absorber"):
    """Cross-sections of one grating under their mask; the curves end in the middle of a space, where they differ most."""
    S.style_axes(ax, th)
    for slot, r in enumerate(rows, start=1):
        ax.plot(*between_samples(r["x"], r["p"], lo, hi), color=th.s(slot), zorder=3)
    ax.set_xlim(lo, hi)
    S.mask_strip(ax, _lines(cd, pitch, lo, hi), th, label)


def eras_draw(rows, th):
    fig, ground = S.canvas(338)
    S.heading(ground, 34, 18, "200 nm lines on a 400 nm pitch, four eras", th)
    ax = S.place(fig, 34, 46, 584, 244)
    ax.set_ylim(0, 1.45)
    ax.set_yticks([0, 0.5, 1.0])
    _profiles(ax, rows, th, 200.0, 400.0, -200.0, 600.0)
    ax.set_xlabel("x (nm)")
    ax.set_ylabel("Relative intensity (clear field = 1)")
    S.end_labels(ax, [(600.0, between_samples(r["x"], r["p"], 600.0, 600.0, 1)[1][0],
                       f"{r['label']}\nk₁ {r['k1']:.2f}, contrast {r['c']:.2f}") for r in rows], th)
    return fig


_site("site-eras-400nm-pitch", eras_compute, eras_draw,
      alt="Aerial-image cross-sections of 200 nm lines on a 400 nm pitch for a g-line, an i-line, a KrF and an ArF "
          "tool: the modulation deepens with each generation as k1 grows from 0.21 to 0.95.",
      caption="<strong>One pitch through four eras.</strong> 200 nm lines and spaces imaged through a g-line "
              "(NA 0.45), i-line (NA 0.63), KrF (NA 0.68) and ArF (NA 0.92) tool with conventional σ 0.5 and "
              "the default 2 % flare, two periods of the simulated field: the example above as images. "
              "<em>Model: Hopkins imaging ✅ (thin mask, no resist).</em>",
      pages=("history/index.md",))


STEPPERS = (("GCA DSW 4800 (1978), g-line NA 0.28", "hg_g_line", 0.28),
            ("Nikon NSR-1505G4D (1987), g-line NA 0.45", "hg_g_line", 0.45),
            ("Nikon NSR-2205i11D (1994), i-line NA 0.63", "hg_i_line", 0.63))


def steppers_compute(fast):
    huv = native()
    mask = huv.MaskConfig.line_space(800.0, 1600.0)
    grid = huv.GridConfig(128, 25.0)
    out = []
    for label, factory, na in STEPPERS:
        src = getattr(huv.SourceConfig, factory)(0.5)
        img = _engine(huv, src, huv.OpticsConfig(numerical_aperture=na), mask, grid).compute_aerial_image(0.0)
        x, p = _profile(img)
        out.append({"label": label, "x": x, "p": p, "c": img.image_contrast()})
    return out


def steppers_draw(rows, th):
    fig, ground = S.canvas(338)
    S.heading(ground, 34, 18, "800 nm lines on a 1.6 µm pitch, three stepper generations", th)
    ax = S.place(fig, 34, 46, 558, 244)
    ax.set_ylim(0, 1.4)
    ax.set_yticks([0, 0.5, 1.0])
    _profiles(ax, rows, th, 800.0, 1600.0, -800.0, 2400.0)
    ax.set_xticks([-800, 0, 800, 1600, 2400], ["−0.8", "0", "0.8", "1.6", "2.4"])
    ax.set_xlabel("x (µm)")
    ax.set_ylabel("Relative intensity (clear field = 1)")
    ends = []
    for r in rows:
        tool, lens = r["label"].split(", ")
        ends.append((2400.0, between_samples(r["x"], r["p"], 2400.0, 2400.0, 1)[1][0],
                     f"{tool}\n{lens}, contrast {r['c']:.2f}"))
    S.end_labels(ax, ends, th)
    return fig


_site("site-steppers-1600nm-pitch", steppers_compute, steppers_draw,
      alt="Cross-sections of 800 nm lines on a 1.6 micrometre pitch through three stepper lenses; the edges sharpen "
          "from the 1978 g-line tool to the 1994 i-line tool.",
      caption="<strong>Three stepper generations on one 1.6 µm pitch.</strong> 800 nm lines through the GCA DSW"
              " 4800 (g-line, NA 0.28), Nikon NSR-1505G4D (g-line, NA 0.45) and NSR-2205i11D (i-line, NA 0.63),"
              " σ 0.5, default 2 % flare: the example above as images. <em>Model: Hopkins imaging ✅ "
              "(ideal lenses: the tools' real aberrations and illuminators are not modelled).</em>",
      pages=("history/projection-era.md",))


def krf_sigma_compute(fast):
    huv = native()
    mask = huv.MaskConfig.line_space(90.0, 180.0)
    opt = huv.OpticsConfig(numerical_aperture=0.80)
    grid = huv.GridConfig(128, 2.8125)
    sig = np.round(np.arange(0.30, 0.951, 0.05 if fast else 0.01), 3)
    c = [_engine(huv, huv.SourceConfig.krf_laser(float(s)), opt, mask, grid)
         .compute_aerial_image(0.0).image_contrast() for s in sig]
    ex = (0.3, 0.5, 0.7, 0.9)
    cex = [_engine(huv, huv.SourceConfig.krf_laser(s), opt, mask, grid).compute_aerial_image(0.0).image_contrast()
           for s in ex]
    lam = huv.SourceConfig.krf_laser(0.5).wavelength_nm
    return {"sigma": sig, "c": np.array(c), "ex": ex, "cex": cex, "onset": lam / (180.0 * 0.80) - 1}


def krf_sigma_draw(d, th):
    from matplotlib.patches import Circle

    fig, ground = S.canvas(446)
    ax = S.place(fig, 34, 46, S.COLUMN_PX - 44, 190)
    S.style_axes(ax, th)
    ax.plot(d["sigma"], d["c"], color=th.s(1), zorder=3)
    S.dot(ax, d["ex"], d["cex"], th.s(1), th, zorder=5)
    for s, c in zip(d["ex"], d["cex"]):
        S.note(ax, (s, c), f"{c:.2f}", th, 0 if c < 0.01 else -10, 10 if c < 0.01 else 4)
    S.limit_line(ax, d["onset"], th, f"σ = λ/(p·NA) − 1 = {d['onset']:.3f}", where=0.97, side="left")
    ax.set_xlim(0.28, 0.96)
    ax.set_ylim(0, 0.125)
    ax.set_yticks([0, 0.05, 0.10], ["0", "0.05", "0.10"])
    ax.set_xticks(np.arange(0.3, 0.91, 0.1))
    ax.set_xlabel("Outer σ of conventional illumination")
    ax.set_ylabel("Aerial-image contrast")
    ax.set_title("(a) 90 nm lines on a 180 nm pitch, KrF, NA 0.80 (k₁ ≈ 0.29)")
    S.heading(ground, 34, 306, "(b) The pupil at the four marked settings", th)
    pal = S.tokens.theme(th.name)["pupil"]
    S.key_row(ground, 34, 324, [S.swatch(pal["fill"], th, "o"), S.swatch(th.muted, th, "o", filled=False),
                                S.swatch(th.s(1), th, "o")],
              ["source", "first orders outside the pupil", "first orders inside it"], columnspacing=1.4)
    # the first orders are copies of the source, λ/(p·NA) = onset + 1 pupil radii off the axis
    shift, w = d["onset"] + 1.0, S.COLUMN_PX / len(d["ex"])
    half = shift + max(d["ex"]) + 0.03
    h = 1.04 * w / half
    for k, s in enumerate(d["ex"]):
        p = S.place(fig, k * w, 342, w, h)
        S.bare(p)
        p.set_xlim(-half, half)
        p.set_ylim(-1.04, 1.04)
        S.pupil_disk(p, th, sigma=s)
        rim = Circle((0, 0), 1.0, transform=p.transData)
        for side in (-shift, shift):
            p.add_patch(Circle((side, 0), s, facecolor="none", edgecolor=th.muted, linewidth=S.HAIR_PT, zorder=2))
            inside = Circle((side, 0), s, facecolor=th.s(1), linewidth=0, zorder=3)
            p.add_patch(inside)
            inside.set_clip_path(rim)
        ground.text((k + 0.5) * w, 342 + h + 18, f"σ {s:g}", ha="center", fontsize=S.SMALL_PT, color=th.ink)
    return fig


_site("site-krf-sigma-sweep", krf_sigma_compute, krf_sigma_draw,
      alt="Contrast of 90 nm lines on a 180 nm pitch at KrF NA 0.8 versus the illumination sigma: zero until sigma "
          "about 0.72, then rising. Below it the pupil at sigma 0.3, 0.5, 0.7 and 0.9: only at 0.9 do the first "
          "diffraction orders reach into the pupil.",
      caption="<strong>Why a larger σ helps a k<sub>1</sub> ≈ 0.29 grating.</strong> The example above, swept "
              "continuously; the dots are the values it prints. Below σ ≈ 0.72 no source point puts a first order, the "
              "source shifted by λ/(p·NA), through the pupil, and the image is flat. Above it, the off-axis part of the "
              "fill forms two-beam images. Conventional fill only, 2 % flare. <em>Model: Hopkins imaging ✅ · "
              "illumination pupil fills ✅.</em>",
      pages=("history/excimer-duv.md",))


def f2_bw_compute(fast):
    huv = native()
    opt = huv.OpticsConfig(numerical_aperture=0.85)
    mask = huv.MaskConfig.line_space(100.0, 200.0)
    grid = huv.GridConfig(128, 3.125)
    bws = np.round(np.arange(0.1, 5.01, 0.5 if fast else 0.1), 2)
    mono, poly, multi = [], [], []
    for bw in bws:
        src = huv.SourceConfig(wavelength_nm=157.63, sigma_outer=0.7, bandwidth_pm=float(bw), spectral_samples=7)
        eng = _engine(huv, src, opt, mask, grid)
        mono.append(eng.compute_aerial_image(0.0).image_contrast())
        poly.append(eng.compute_polychromatic(0.0).image_contrast())
        multi.append(eng.compute_multiwavelength(0.0).image_contrast())
    return {"bw": bws, "mono": np.array(mono), "poly": np.array(poly), "multi": np.array(multi)}


def f2_bw_draw(d, th):
    fig, ground = S.canvas(312)
    ax = S.place(fig, 34, 72, S.COLUMN_PX - 44, 192)
    S.style_axes(ax, th)
    ax.plot(d["bw"], d["mono"], color=th.muted, linewidth=S.HAIR_PT * 1.4, zorder=2)
    ax.plot(d["bw"], d["multi"], color=th.s(1), zorder=3)
    every = slice(4, None, 5)  # the narrow-band result at every half picometre
    S.dot(ax, d["bw"][every], d["poly"][every], th.s(2), th, filled=False, zorder=4)
    ax.set_xlim(0, 5.06)
    ax.set_ylim(0.70, 0.87)
    ax.set_yticks([0.70, 0.75, 0.80, 0.85], ["0.70", "0.75", "0.80", "0.85"])
    ax.set_xlabel("F₂ laser bandwidth, FWHM (pm)")
    ax.set_ylabel("Aerial-image contrast")
    ax.set_title("100 nm lines on a 200 nm pitch, 157.63 nm, NA 0.85, σ 0.7")
    S.key(ax, [S.swatch(th.s(1), th), S.swatch(th.s(2), th, "o", filled=False), S.swatch(th.muted, th)],
          ["exact: kernel rebuilt at each wavelength", "narrow-band: one kernel, focus shifted", "monochromatic"])
    return fig


_site("site-f2-bandwidth", f2_bw_compute, f2_bw_draw,
      alt="Contrast of 100 nm lines at 157 nm versus laser bandwidth from 0.1 to 5 picometres: it falls as the "
          "bandwidth grows because the single-material lens focuses each wavelength at a different depth; the "
          "exact per-wavelength and the narrow-band calculations lie on top of each other.",
      caption="<strong>Why a single lens material makes bandwidth matter.</strong> Each of the 7 spectral "
              "samples per line is focused at a different depth by the "
              "default chromatic coefficient of a CaF<sub>2</sub> lens at 157 nm, so contrast falls with FWHM; "
              "the exact path (<code>compute_multiwavelength</code>) and the narrow-band approximation "
              "(<code>compute_polychromatic</code>, circles) agree at Δλ/λ ~ 10<sup>−5</sup>. Default 2 % flare. "
              "<em>Model: broadband imaging ✅ · narrow-band approximation 🔶 · refractive optics ✅ (linear axial"
              " chromatic coefficient).</em>",
      pages=("history/157nm-detour.md", "sources/vuv-excimer.md"))


WHY_IMM = (("F₂ 157.63 nm, dry NA 0.85", "f2_laser", "dry", 0.85),
           ("ArF 193.37 nm, dry NA 0.93", "arf_laser", "dry", 0.93),
           ("ArF 193.37 nm, water NA 1.35", "arf_laser", "193i", 1.35))


def why_imm_compute(fast):
    huv = native()
    hp = np.arange(30.0, 100.01, 2.0 if fast else 0.5)
    out = {"hp": hp, "rows": []}
    for label, factory, kind, na in WHY_IMM:
        src = getattr(huv.SourceConfig, factory)(0.9)
        opt = huv.OpticsConfig.immersion_193i() if kind == "193i" else huv.OpticsConfig(numerical_aperture=na)
        c = np.array([_ls(huv, src, opt, 2 * h) for h in hp])
        out["rows"].append({"label": label, "c": c, "k1hp": 0.25 * src.wavelength_nm / na})
    dry157, dry193, water = (float(np.interp(45.0, hp, r["c"])) for r in out["rows"])
    assert max(dry157, dry193) < 1e-3 and water > 0.15, "the caption says that only immersion images 45 nm lines"
    return out


def why_imm_draw(d, th):
    fig, ground = S.canvas(334)
    S.heading(ground, 34, 18, "Why immersion beat 157 nm", th)
    ax = S.place(fig, 34, 46, 600, 240)
    S.style_axes(ax, th)
    for slot, r in enumerate(d["rows"], start=1):
        ax.plot(d["hp"], r["c"], color=th.s(slot), zorder=3)
    S.pointers(ax, [r["k1hp"] for r in d["rows"]], [th.s(s) for s in (1, 2, 3)], th)
    S.note(ax, (d["rows"][2]["k1hp"], 0), "k₁ = 0.25", th, 0, 15, ha="center")
    S.limit_line(ax, 45.0, th, "45 nm", where=0.98, side="left")
    ax.set_xlim(30, 100)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Half-pitch of 1:1 lines (nm)")
    ax.set_ylabel("Aerial-image contrast")
    ends = [(d["hp"][-1], r["c"][-1], lens) for r, lens in
            zip(d["rows"], ("157 nm, dry, NA 0.85", "193 nm, dry, NA 0.93", "193 nm, water, NA 1.35"))]
    S.end_labels(ax, ends, th)
    return fig


_site("site-why-immersion", why_imm_compute, why_imm_draw,
      alt="Contrast versus half-pitch for a dry 157 nm lens at NA 0.85, a dry 193 nm lens at NA 0.93 and 193 nm "
          "water immersion at NA 1.35: immersion keeps imaging down to about 38 nm half-pitch, the dry 157 nm lens "
          "only to about 49 nm and dry 193 nm to about 55 nm.",
      caption="<strong>At 45 nm half-pitch (dashed) only water immersion still forms an image.</strong> Contrast of "
              "1:1 lines against half-pitch for dry 157 nm at NA 0.85, dry 193 nm at NA 0.93 and 193 nm in water at NA "
              "1.35 (σ 0.9, 2 % flare, scalar). Triangles: each tool's k<sub>1</sub> = 0.25 half-pitch (the image "
              "vanishes just above it, at λ/(2NA·1.9)). <em>Model: Hopkins imaging ✅ · immersion "
              "lithography ✅ (water n = 1.437; no polarization in this chart).</em>",
      pages=("history/157nm-detour.md", "nodes/90-to-28nm.md"))


def pol193_compute(fast):
    huv = native()
    src = huv.SourceConfig.arf_laser(0.9)
    opt = huv.OpticsConfig.immersion_193i()
    pitch = np.arange(72.0, 160.1, 4.0 if fast else 1.0)
    out = {"pitch": pitch}
    out["scalar"] = np.array([_ls(huv, src, opt, p) for p in pitch])
    for key, pol in (("te", "y"), ("tm", "x"), ("un", "unpolarized")):
        vs = huv.VectorSettings(pol)
        out[key] = np.array([_ls(huv, src, opt, p, vector=vs) for p in pitch])
    return out


def pol193_draw(d, th):
    fig, ground = S.canvas(334)
    S.heading(ground, 34, 18, "Dense lines at 193 nm in water, NA 1.35", th)
    ax = S.place(fig, 34, 46, 562, 240)
    S.style_axes(ax, th)
    x = d["pitch"]
    ends = []
    for color, key, name in ((th.s(1), "te", "TE, field along the lines"), (th.s(2), "tm", "TM, field across the lines"),
                             (th.s(3), "un", "unpolarized"), (th.muted, "scalar", "scalar model")):
        ax.plot(x, d[key], color=color, zorder=2 if key == "scalar" else 3)
        ends.append((x[-1], d[key][-1], name))
    S.end_labels(ax, ends, th)
    ax.set_xlim(x[0], x[-1])
    ax.set_ylim(0, 1)
    ax.set_xlabel("Pitch of 1:1 lines (nm)")
    ax.set_ylabel("Aerial-image contrast")
    return fig


_site("site-193i-polarization", pol193_compute, pol193_draw,
      alt="Contrast versus pitch for 193 nm water immersion at NA 1.35 with TE, TM and unpolarized light: TE keeps "
          "the most contrast, TM the least, unpolarized lies between; the scalar model overestimates all but TE.",
      caption="<strong>Polarization decides the contrast at NA 1.35.</strong> Dense 1:1 lines in water imaged "
              "with the vector model for TE, TM and unpolarized illumination against the scalar model "
              "(conventional σ 0.9): near the resolution limit the two first orders meet at steep angles, so TM"
              " light (field in the plane of incidence) interferes poorly — production 193i tools use polarized"
              " illumination. Thin mask, ideal lens, image in water, no resist film. <em>Model: vector imaging "
              "✅ · immersion lithography ✅.</em>",
      pages=("history/immersion-multipatterning.md",))


def _dts_threshold(x, p, cd, centre, pitch):
    """Threshold at which the dark line centred at `centre` prints `cd` wide (periodic profile)."""
    period = x[-1] - x[0] + (x[1] - x[0])
    xx = (x - centre + period / 2) % period - period / 2
    keep = np.abs(xx) < pitch / 2  # this line's unit cell only
    xx, p = xx[keep], p[keep]
    order = np.argsort(xx)
    xs, ps = xx[order], p[order]
    lo, hi = float(ps.min()), float(ps.max())

    def width(t):
        dark = ps < t
        return dark.sum() * (xs[1] - xs[0])

    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if width(mid) < cd else (lo, mid)
    return (lo + hi) / 2


def lele_compute(fast):
    huv = native()
    src = huv.SourceConfig.arf_laser(0.8)
    opt = huv.OpticsConfig(numerical_aperture=0.93)
    grid = huv.GridConfig(256, 1.1875)
    out = {}
    img = _engine(huv, src, opt, huv.MaskConfig.line_space(38.0, 76.0), grid).compute_aerial_image(0.0)
    out["x"], out["target"] = _profile(img)
    out["c_target"] = img.image_contrast()
    for key, off in (("a", 0.0), ("b", 76.0)):
        im = _engine(huv, src, opt, huv.MaskConfig.line_space(38.0, 152.0, offset_nm=off), grid).compute_aerial_image(0.0)
        _, p = _profile(im)
        out[key] = p
        out["c_" + key] = im.image_contrast()
        out["t_" + key] = _dts_threshold(out["x"], p, 38.0, off, 152.0)
    out["printed"] = (out["a"] < out["t_a"]) | (out["b"] < out["t_b"])
    return out


def lele_draw(d, th):
    fig, ground = S.canvas(388)
    S.heading(ground, 34, 18, "38 nm lines on a 76 nm pitch, ArF dry, NA 0.93, σ 0.8", th)
    lo, hi = -152.0, 152.0
    w = 548
    ax = S.place(fig, 34, 46, w, 196)
    S.style_axes(ax, th)
    ends = []
    for color, key, name in ((th.muted, "target", f"one exposure, 76 nm pitch\ncontrast {d['c_target']:.2f}"),
                             (th.s(1), "a", f"exposure A, 152 nm pitch\ncontrast {d['c_a']:.2f}"),
                             (th.s(2), "b", "exposure B, shifted by 76 nm")):
        x, p = between_samples(d["x"], d[key], lo, hi)
        ax.plot(x, p, color=color, zorder=3)
        ends.append((hi, p[-1], name))
    S.end_labels(ax, ends, th)
    for level in (d["t_a"], d["t_b"]):
        S.limit_line(ax, level, th, axis="y")
    S.note(ax, (lo, d["t_a"]), "38 nm lines print below the dashed level", th, 6, -24)
    ax.set_xlim(lo, hi)
    ax.set_ylim(0, 0.76)
    ax.set_yticks([0, 0.2, 0.4, 0.6])
    ax.set_xticks(np.arange(-152, 153, 76), [])
    ax.set_ylabel("Relative intensity (clear field = 1)")
    strip = S.place(fig, 34, 254, w, 84)
    S.bare(strip)
    strip.set_xlim(lo, hi)
    strip.set_ylim(84, 0)
    for k, (color, dark, name) in enumerate(((th.s(1), d["a"] < d["t_a"], "printed by A"),
                                             (th.s(2), d["b"] < d["t_b"], "printed by B"),
                                             (th.ink2, d["printed"], "both, 76 nm pitch"))):
        y = 28 * k + 4
        strip.axhline(y + 20, color=th.grid, linewidth=S.HAIR_PT, zorder=1)
        for a, b in _printed(d["x"], dark):
            strip.add_patch(plt.Rectangle((a, y), b - a, 20, facecolor=color, linewidth=0, zorder=2))
        S.note(strip, (hi, y + 10), name, th, 8, 0)
    axis = S.place(fig, 34, 338, w, 0.01)
    S.style_axes(axis, th, grid=None)
    axis.set_xlim(lo, hi)
    axis.set_yticks([])
    axis.set_xticks(np.arange(-152, 153, 76))
    axis.set_xlabel("x (nm)")
    return fig


_site("site-lele-pitch-split", lele_compute, lele_draw,
      alt="A 76 nm pitch grating gives a flat image in one dry ArF exposure, while each of two LELE exposures at 152 "
          "nm pitch is well modulated; thresholding each and taking the union prints all lines at 76 nm pitch.",
      caption="<strong>Why pitch splitting works.</strong> One dry ArF exposure of a 76 nm pitch (k<sub>1</sub>"
              " = 0.18) has no modulation, but each LELE exposure carries every other line at 152 nm pitch; "
              "each is thresholded at the dose that prints 38 nm lines (dashed) and the two printed patterns "
              "are united (bottom). Default 2 % flare; perfect overlay. <em>Model: "
              "Hopkins imaging ✅ · multiple patterning 🔶 (constant-threshold resist, no etch).</em>",
      pages=("history/immersion-multipatterning.md", "research-modules.md"))


def nxe_hna_compute(fast):
    huv = native()
    src = huv.SourceConfig.lpp_sn_13nm5(0.9)
    pitch = np.arange(12.0, 40.01, 0.5 if fast else 0.2)
    out = {"pitch": pitch, "lam": src.wavelength_nm}
    for key, opt in (("nxe", huv.OpticsConfig.euv_nxe()), ("hna", huv.OpticsConfig.euv_high_na())):
        out[key] = np.array([_ls(huv, src, opt, float(p)) for p in pitch])
    return out


def nxe_hna_draw(d, th):
    fig, ground = S.canvas(334)
    S.heading(ground, 34, 18, "Tin plasma at 13.5 nm, conventional σ 0.9", th)
    ax = S.place(fig, 34, 46, 600, 240)
    S.style_axes(ax, th)
    x = d["pitch"]
    ax.plot(x, d["nxe"], color=th.s(1), zorder=3)
    ax.plot(x, d["hna"], color=th.s(2), zorder=3)
    S.pointers(ax, [0.5 * d["lam"] / na for na in (0.33, 0.55)], [th.s(1), th.s(2)], th)
    S.note(ax, (0.5 * d["lam"] / 0.33, 0), "k₁ = 0.25", th, 0, 15, ha="center")
    S.limit_line(ax, 16.0, th, "16 nm", where=0.98, side="right")
    ax.set_xlim(x[0], x[-1])
    ax.set_ylim(0, 1)
    ax.set_xticks([15, 20, 25, 30, 35, 40])
    ax.set_xlabel("Pitch of 1:1 lines (nm)")
    ax.set_ylabel("Aerial-image contrast")
    S.end_labels(ax, [(x[-1], d["nxe"][-1], "NA 0.33"),
                      (x[-1], d["hna"][-1], "NA 0.55, centre\nblocked (assumed)")], th)
    return fig


_site("site-euv-nxe-vs-high-na", nxe_hna_compute, nxe_hna_draw,
      alt="Contrast versus pitch from 12 to 40 nm for 0.33 and 0.55 NA EUV optics with a tin plasma source: the "
          "0.33 NA curve reaches zero near 22 nm pitch, the 0.55 NA curve near 13 nm.",
      caption="<strong>Resolution at NA 0.33 against NA 0.55.</strong> Contrast of 1:1 lines against pitch "
              "through the simulator's EUV presets (Sn LPP, conventional σ 0.9, two-period commensurate "
              "fields): isotropic pupil — the anamorphic 4×/8× magnification is not modelled — with a 0.2·NA "
              "central obscuration assumed for High-NA; thin mask (no mask-3D shadowing), no flare. Triangles: "
              "k<sub>1</sub> = 0.25; dashed: a 16 nm pitch. <em>Model: "
              "Hopkins imaging ✅ · EUV projection optics 🔶 (obscuration assumed).</em>",
      pages=("history/euv.md", "nodes/angstrom-era.md", "README.md"),
      extra={"width": {"README.md": S.COLUMN_PX}})


def schw_compute(fast):
    huv = native()
    src = huv.SourceConfig.lpp_sn_13nm5(0.5)
    mask = huv.MaskConfig.line_space(30.0, 60.0)
    grid = huv.GridConfig(128, 1.875)
    pitch = np.arange(30.0, 120.1, 3.0 if fast else 1.0)
    out = {"rows": [], "pitch": pitch}
    for obs in (0.0, 0.25, 0.4):
        opt = huv.OpticsConfig.schwarzschild(numerical_aperture=0.3, obscuration_ratio=obs)
        img = _engine(huv, src, opt, mask, grid).compute_aerial_image(0.0)
        x, p = _profile(img)
        cvp = np.array([_ls(huv, src, opt, float(pp)) for pp in pitch])
        out["rows"].append({"obs": obs, "x": x, "p": p, "c": img.image_contrast(), "cvp": cvp})
    return out


def schw_draw(d, th):
    fig, ground = S.canvas(346)
    S.key_row(ground, 34, 12, [S.swatch(th.s(i), th) for i in (1, 2, 3)] + [S.swatch(th.axis, th, "box")],
              ["no central obscuration", "0.25 of the pupil radius blocked", "0.40 blocked", "absorber on the mask"],
              columnspacing=1.4)
    ax = S.place(fig, 34, 74, 336, 224)
    ax.set_ylim(0, 1.35)
    ax.set_yticks([0, 0.5, 1.0])
    _profiles(ax, d["rows"], th, 30.0, 60.0, -30.0, 90.0, label=None)
    ax.set_xticks([-30, 0, 30, 60, 90])
    ax.set_xlabel("x (nm)")
    ax.set_ylabel("Relative intensity (clear field = 1)")
    ax.set_title("(a) 30 nm lines on a 60 nm pitch")
    ax2 = S.place(fig, 446, 74, 326, 224)
    S.style_axes(ax2, th)
    for slot, r in enumerate(d["rows"], start=1):
        ax2.plot(d["pitch"], r["cvp"], color=th.s(slot), zorder=3)
        S.dot(ax2, [60.0], [r["c"]], th.s(slot), th, zorder=4)
        S.note(ax2, (60.0, r["c"]), f"{r['c']:.2f}", th, 0, 8 if slot < 3 else -9)
    ax2.set_xlim(d["pitch"][0], d["pitch"][-1])
    ax2.set_ylim(0, 1.1)
    ax2.set_yticks([0, 0.5, 1.0])
    ax2.set_xticks([30, 60, 90, 120])
    ax2.set_xlabel("Pitch of 1:1 lines (nm)")
    ax2.set_ylabel("Aerial-image contrast")
    ax2.set_title("(b) Contrast against pitch")
    return fig


_site("site-schwarzschild-obscuration", schw_compute, schw_draw,
      alt="Image cross-sections of 30 nm lines through a 0.3 NA Schwarzschild objective with central obscuration "
          "0, 0.25 and 0.4, and contrast versus pitch for the three, showing the mid-pitch contrast lost to the "
          "obscuration.",
      caption="<strong>13.5 nm through a Schwarzschild objective.</strong> The example above (Sn LPP σ 0.5, NA"
              " 0.3, 30 nm lines on 60 nm) for three central obscurations: blocking the pupil centre removes "
              "some zero-order/first-order pairs and changes contrast pitch by pitch; images are normalized to "
              "the clear field of the same pupil. Default 3 % flare; scalar mirror reflectance. <em>Model: "
              "Schwarzschild objective ✅ (annular scalar pupil, no figure error).</em>",
      pages=("history/euv.md",))


LIGA_CASES = ((3.0, None, "E$_c$ 3 keV"), (6.23, None, "E$_c$ 6.23 keV"), (10.0, None, "E$_c$ 10 keV"),
              (6.23, [("Al", 20.0)], "E$_c$ 6.23 keV + 20 µm Al"))


def liga_ec_compute(fast):
    huv = native()
    import highuvlith.api as api

    out = []
    for ec, filt, label in LIGA_CASES:
        r = api.simulate_liga(critical_energy_kev=ec, resist_thickness_um=500.0, filters=filt,
                              grid_size=32 if fast else 128, pixel_nm=312.5 if fast else 78.125, nz=32, warn=False)
        z, dose = r.depth_dose
        out.append({"label": label, "z": np.asarray(z), "dose": np.asarray(dose), "ratio": r.dose_ratio,
                    "exceeds": r.exceeds_damage_ceiling})
    return out


def liga_ec_draw(rows, th):
    fig, ground = S.canvas(422)
    S.heading(ground, 34, 18, "Dose through 500 µm of PMMA", th)
    ax = S.place(fig, 34, 46, S.COLUMN_PX - 46, 200)
    S.style_axes(ax, th)
    ax.set_yscale("log")
    for slot, r in enumerate(rows, start=1):
        ax.plot(r["z"], r["dose"], color=th.s(slot), zorder=3)
    S.limit_line(ax, 20.0, th, "damage ceiling, 20 kJ/cm³", axis="y", where=0.995, side="left", va="bottom")
    S.limit_line(ax, 3.0, th, "clearing dose, 3 kJ/cm³", axis="y", where=0.005, side="right", va="bottom")
    ax.set_xlim(0, 500)
    ax.set_ylim(2, 200)
    ax.set_yticks([2, 5, 10, 20, 50, 100, 200], ["2", "5", "10", "20", "50", "100", "200"])
    ax.minorticks_off()
    ax.set_xlabel("Depth in PMMA (µm)")
    ax.set_ylabel("Absorbed dose (kJ/cm³)")
    S.table(ground, 298, [(0, "left", "Bending-magnet spectrum"), (400, "right", "Dose at the top (kJ/cm³)"),
                          (560, "right", "Top ÷ bottom"), (S.COLUMN_PX, "right", "Above the damage ceiling")],
            [({"color": th.s(slot)}, [r["label"], f"{r['dose'][0]:.1f}", f"{r['ratio']:.1f}",
                                      "at the top" if r["exceeds"] else "nowhere"]) for slot, r in enumerate(rows, start=1)], th)
    return fig


_site("site-liga-critical-energy", liga_ec_compute, liga_ec_draw,
      alt="Depth-dose curves through 500 micrometres of PMMA for bending-magnet spectra with critical energies 3, "
          "6.23 and 10 keV and for 6.23 keV behind 20 micrometres of aluminium; softer spectra put far more dose "
          "at the top for the same 3 kJ/cm3 at the bottom.",
      caption="<strong>Harder spectra expose 500 µm of PMMA more evenly.</strong> The LIGA example above as "
              "depth-dose curves: bending-magnet spectra of critical energy 3, 6.23 and 10 keV (and 6.23 keV "
              "through a 20 µm Al filter) on 500 µm PMMA behind the default 20 µm Au / 2 µm Ti mask, each "
              "scaled so the bottom receives the 3 kJ/cm³ clearing dose. <em>Model: LIGA depth dose ✅ (NIST μ /"
              " μ<sub>en</sub>, collimated beam, no beamline mirrors).</em>",
      pages=("history/parallel-paths.md",))


def interf_talbot_compute(fast):
    huv = native()
    import highuvlith.api as api

    v = api.simulate_interference("two_beam", wavelength_nm=193.0, n_medium=1.7, half_angle_deg=30.0, nx=128, ny=4,
                                  nz=48, x_span_nm=772.0, y_span_nm=100.0, z_span_nm=300.0)
    t = api.simulate_talbot(193.0, 1000.0, max_order=10, n_periods=2, nx=256, carpet_nz=200 if fast else 400)
    return {"pac": np.asarray(v.values)[:, 0, :], "x": np.asarray(v.x_nm), "z": np.asarray(v.z_nm),
            "gap": t.gap_nm,
            "carpet": np.asarray(t.carpet), "cx": np.asarray(t.carpet_x_nm), "cz": np.asarray(t.carpet_z_nm),
            "zt": t.talbot_length_nm, "xi": np.asarray(t.x_nm), "coh": np.asarray(t.coherent_image)[0],
            "dtl": np.asarray(t.stationary_image)[0]}


def _carpet(ax, values, x, z, cmap, vmin, vmax):
    """A Talbot carpet with the propagation distance to the right and x upwards; the samples are pixel centres."""
    dx, dz = (x[1] - x[0]) / 2, (z[1] - z[0]) / 2
    return ax.imshow(values.T, origin="lower", aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax, interpolation="bilinear",
                     extent=[z[0] - dz, z[-1] + dz, x[0] - dx, x[-1] + dx])


def interf_talbot_draw(d, th):
    fig, ground = S.canvas(526)
    cmap = S.field_cmap()
    ax = S.place(fig, 40, 46, 690, 150)
    im = ax.imshow(d["pac"], origin="upper", aspect="auto", cmap=cmap, vmin=float(d["pac"].min()),
                   vmax=float(d["pac"].max()), extent=[0, 772, 300, 0], interpolation="bilinear")
    S.image_axes(ax, th)
    ax.set_yticks([0, 100, 200, 300])
    ax.set_xticks([0, 193, 386, 579, 772])
    ax.set_xlabel("x (nm)")
    ax.set_ylabel("Depth in resist (nm)")
    ax.set_title("(a) Two beams at ±30°, 193 nm: a 193 nm fringe period")
    S.colorbar(fig, im, ax, th, "PAC left", ticks=[0.94, 0.96, 0.98, 1.0])
    ax2 = S.place(fig, 40, 304, 520, 172)
    _carpet(ax2, d["carpet"], d["cx"], d["cz"] / 1e3, cmap, 0, float(np.percentile(d["carpet"], 99.5)))
    S.image_axes(ax2, th)
    ax2.set_xlabel("Distance behind the grating (µm)")
    ax2.set_ylabel("x (µm)")
    ax2.set_yticks([0, 500, 1000, 1500, 2000], ["0", "0.5", "1.0", "1.5", "2.0"])
    ax2.set_xticks([0, 5, 10, 15, 20])
    ax2.set_title(f"(b) Talbot carpet of a 1 µm grating, one Talbot length ≈ {d['zt'] / 1e3:.1f} µm")
    # the images share the x axis of the carpet: one of its columns, and the average over the scanned gap
    ax3 = S.place(fig, 584, 304, 190, 172)
    S.style_axes(ax3, th, grid=None)
    ax3.plot(d["coh"], d["xi"], color=th.muted, linewidth=S.HAIR_PT * 1.4, zorder=2)
    ax3.plot(d["dtl"], d["xi"], color=th.s(1), zorder=3)
    ax3.set_ylim(0, 2000)
    ax3.set_xlim(0, 1.45)
    ax3.set_yticks([0, 500, 1000, 1500, 2000], [])
    ax3.set_xlabel("Intensity (clear field = 1)")
    ax3.set_title("(c) Images")
    # in the line of the carpet's unit, so that both titles stand on one line
    S.key_row(ground, 584, 291, [S.swatch(th.s(1), th), S.swatch(th.muted, th)], ["DTL", f"at {d['gap'] / 1e3:.1f} µm"])
    return fig


_site("site-interference-and-talbot", interf_talbot_compute, interf_talbot_draw,
      alt="Left: a two-beam interference pattern recorded as a photoactive-compound map with a 193 nm fringe "
          "period. Middle: the Talbot carpet behind a 1 micrometre grating lit at 193 nm. Right: the displacement-"
          "Talbot image, which has half the grating period.",
      caption="<strong>Lensless patterning at 193 nm.</strong> (a) The example's two beams leave a pattern of photoactive "
              "compound (PAC) in resist of index 1.7; it falls only to 0.92 at the default dose, so the scale is "
              "stretched. (b, c) A 1 µm binary grating images itself; averaged over a scanned gap, as in displacement "
              "Talbot lithography (DTL), the image has half the period. <em>Model: multi-beam interference ✅ (per-beam "
              "scalar absorption, no substrate reflection) · Talbot / DTL 🔶 (scalar thin mask, coherent normal "
              "illumination).</em>",
      pages=("history/parallel-paths.md",))


# ===========================================================================
# Process nodes
# ===========================================================================

OAI_TOOLS = (("193i, NA 1.35", "193i", np.arange(60.0, 120.01, 0.5)),
             ("EUV, NA 0.33", "nxe", np.arange(16.0, 40.01, 0.2)),
             ("High-NA EUV, NA 0.55", "hna", np.arange(10.0, 30.01, 0.1)))
OAI_DIPOLE = ("dipole", 0.75, 0.15, 0.0)  # poles on the x axis at sigma 0.75, radius 0.15 (outer 0.9)


def _tool(huv, key):
    if key == "193i":
        return huv.SourceConfig.arf_laser(0.9), huv.OpticsConfig.immersion_193i(), 1.35
    src = huv.SourceConfig.lpp_sn_13nm5(0.9)
    return (src, huv.OpticsConfig.euv_nxe(), 0.33) if key == "nxe" else (src, huv.OpticsConfig.euv_high_na(), 0.55)


def oai_compute(fast):
    huv = native()
    out = []
    for label, key, pitch in OAI_TOOLS:
        if fast:
            pitch = pitch[::4]
        src, opt, na = _tool(huv, key)
        dip = src.with_illumination(OAI_DIPOLE)
        out.append({"label": label, "pitch": pitch, "lam": src.wavelength_nm, "na": na,
                    "conv": np.array([_ls(huv, src, opt, float(p)) for p in pitch]),
                    "dip": np.array([_ls(huv, dip, opt, float(p)) for p in pitch])})
        # both sources reach sigma 0.9, so both lose the first orders at one pitch; near it the dipole images far better
        assert max(_ls(huv, s, opt, 0.999 * src.wavelength_nm / (1.9 * na)) for s in (src, dip)) < 1e-3
        disc, dipole = (_ls(huv, s, opt, 2 * 0.285 * src.wavelength_nm / na) for s in (src, dip))
        stated(dipole, "0.5"), stated(disc, "0.07")
    return out


def oai_draw(rows, th):
    fig, ground = S.canvas(336)
    S.key_row(ground, 34, 12, [S.swatch(th.s(1), th), S.swatch(th.s(2), th)],
              ["conventional disc, σ 0.9", "x-dipole, poles at σ 0.75 with radius 0.15"], columnspacing=1.4)
    w, gap = 233, 20
    ticks = ([70, 80, 90, 100, 110], [20, 25, 30, 35], [15, 20, 25])
    for k, r in enumerate(rows):
        ax = S.place(fig, 34 + k * (w + gap), 74, w, 214)
        S.style_axes(ax, th)
        ax.plot(r["pitch"], r["conv"], color=th.s(1), zorder=3)
        ax.plot(r["pitch"], r["dip"], color=th.s(2), zorder=3)
        S.limit_line(ax, 0.5 * r["lam"] / r["na"], th, "k₁ = 0.25", where=0.99, side="right")
        ax.set_xlim(r["pitch"][0], r["pitch"][-1])
        ax.set_ylim(0, 1.08)
        ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_xticks(ticks[k])
        ax.set_title(r["label"])
        ax.set_xlabel("Pitch (nm)")
        if k:
            ax.tick_params(labelleft=False)
        else:
            ax.set_ylabel("Aerial-image contrast")
    return fig


_site("site-k1-contrast-vs-pitch-oai", oai_compute, oai_draw,
      alt="Contrast versus pitch on 193 nm immersion, 0.33 NA EUV and 0.55 NA EUV for conventional and dipole "
          "illumination; on each tool both reach zero at the same pitch, just above k1 = 0.25, from which the "
          "dipole's contrast rises steeply and the conventional source's slowly.",
      caption="<strong>Both sources stop imaging at λ/(1.9·NA), k<sub>1</sub> ≈ 0.26; at k<sub>1</sub> = 0.285 the "
              "dipole still has contrast 0.5, the disc 0.07.</strong> 1:1 lines on 193i (water NA 1.35), EUV "
              "NA 0.33 and High-NA 0.55. On High-NA the dipole falls again above ≈ 22 nm pitch, "
              "where its first orders land in the assumed 0.2·NA obscuration; thin mask, isotropic pupils, no resist. "
              "<em>Model: Hopkins imaging ✅ · illumination pupil fills ✅ (two-pole dipole) · EUV projection optics 🔶 "
              "(obscuration assumed) · immersion lithography ✅.</em>",
      pages=("nodes/litho-math.md",), requires=("illumination",))


def dof_compute(fast):
    huv = native()
    sn = huv.SourceConfig.lpp_sn_13nm5(0.9)
    focus = np.arange(-120.0, 120.1, 10.0 if fast else 2.0)
    out = {"focus": focus, "a": [], "b": []}
    mask = huv.MaskConfig.line_space(16.0, 32.0)
    for label, opt in (("NA 0.33 (NXE preset)", huv.OpticsConfig.euv_nxe()),
                       ("NA 0.55 (High-NA preset)", huv.OpticsConfig.euv_high_na())):
        eng = _engine(huv, sn, opt, mask, huv.GridConfig(64, 2.0))
        out["a"].append({"label": label, "c": np.array([im.image_contrast() for im in eng.compute_through_focus(list(focus))])})
    for na, pitch in ((0.33, 32.0), (0.55, 19.2)):
        opt = huv.OpticsConfig.euv_projection(numerical_aperture=na)
        m = huv.MaskConfig.line_space(pitch / 2, pitch)
        eng = _engine(huv, sn, opt, m, huv.GridConfig(128, pitch / 16))
        out["b"].append({"label": f"NA {na:.2f}, {pitch:g} nm pitch",
                         "c": np.array([im.image_contrast() for im in eng.compute_through_focus(list(focus))])})
    return out


def dof_draw(d, th):
    fig, ground = S.canvas(336)
    S.key_row(ground, 34, 12, [S.swatch(th.s(1), th), S.swatch(th.s(2), th)], ["NA 0.33", "NA 0.55"], columnspacing=1.4)
    z = d["focus"]
    for k, (key, title) in enumerate((("a", "(a) 32 nm pitch on both presets"),
                                      ("b", "(b) Equal k₁ ≈ 0.39, unobscured pupils"))):
        ax = S.place(fig, 34 + k * 384, 74, 360, 214)
        S.style_axes(ax, th)
        for slot, r in enumerate(d[key], start=1):
            ax.plot(z, r["c"], color=th.s(slot), zorder=3)
        ax.set_xlim(z[0], z[-1])
        ax.set_ylim(0, 1)
        ax.set_xticks([-100, -50, 0, 50, 100])
        ax.set_xlabel("Focus (nm)")
        ax.set_title(title)
        if k:
            ax.tick_params(labelleft=False)
            wide, narrow = (r["label"].split(", ")[1] for r in d[key])
            S.note(ax, (-78, float(np.interp(-78, z, d[key][0]["c"]))), wide, th, -16, 9, ha="center")
            S.note(ax, (0, 0.1), narrow, th)
        else:
            ax.set_ylabel("Aerial-image contrast")
    return fig


_site("site-euv-depth-of-focus", dof_compute, dof_draw,
      alt="Contrast versus focus for 0.33 and 0.55 NA EUV: at the same 32 nm pitch the 0.55 NA image starts higher "
          "but fades faster with defocus; at equal k1 both start near 0.5 and the 0.55 NA image fades about three "
          "times faster.",
      caption="<strong>The depth-of-focus price of NA 0.55.</strong> Sn LPP, conventional σ 0.9: (a) a 32 nm pitch "
              "through the NXE and High-NA presets; (b) "
              "equal k<sub>1</sub> (32 nm at 0.33, 19.2 nm at 0.55) through ideal unobscured pupils. "
              "The engine applies the exact non-paraxial defocus phase per source point; image in air, no "
              "resist, no mask-3D best-focus shifts. <em>Model: defocus / through-focus imaging ✅ · EUV "
              "projection optics 🔶.</em>",
      pages=("nodes/angstrom-era.md", "future/high-na-and-hyper-na.md", "nodes/litho-math.md"))


def sadp_compute(fast):
    huv = native()
    import highuvlith.api as api

    w = np.arange(26.0, 38.01, 0.25)
    sadp = [api.sadp(128.0, float(x), 32.0) for x in w]
    dl = np.arange(-4.0, 4.01, 0.25)
    saqp = [api.saqp(128.0, 48.0 + float(x), 16.0, 16.0) for x in dl]
    cart = {f"SADP, W = {x:g} nm": api.sadp(128.0, x, 32.0).lines for x in (32.0, 36.0)}
    cart.update({f"SAQP, W = {48 + x:g} nm": api.saqp(128.0, 48.0 + x, 16.0, 16.0).lines for x in (0.0, 2.0)})
    return {"w": w, "walk": np.array([r.pitch_walk_nm for r in sadp]), "dl": dl,
            "spaces": np.array([sorted(r.spaces_nm) for r in saqp]), "saqp_walk": np.array([r.pitch_walk_nm for r in saqp]),
            "cart": {k: [tuple(map(float, l)) for l in v] for k, v in cart.items()}}


def sadp_draw(d, th):
    fig, ground = S.canvas(434)
    plots = ((34, "(a) SADP with 32 nm spacers", th.s(1), "SADP", d["w"], d["walk"][:, None], "Pitch walk (nm)", (0, 13), 6.0),
             (436, "(b) SAQP with two 16 nm spacers", th.s(2), "SAQP", 48 + d["dl"], d["spaces"], "Spaces between the lines (nm)",
              (11, 21), 2.0))
    for x0, title, color, family, w, curves, unit, ylim, step in plots:
        ax = S.place(fig, x0, 46, 336, 176)
        S.style_axes(ax, th)
        for k in range(curves.shape[1]):
            ax.plot(w, curves[:, k], color=color, zorder=3)
        ax.set_xlim(w[0], w[-1])
        ax.set_ylim(*ylim)
        ax.set_yticks(np.arange(math.ceil(ylim[0] / step) * step, ylim[1], step))
        ax.set_xlabel("Mandrel width W (nm)")
        ax.set_ylabel(unit)
        ax.set_title(title)
        cases = [(float(name.split("= ")[1].split()[0]), lines) for name, lines in d["cart"].items() if family in name]
        strip = S.place(fig, x0, 290, 336, 96)
        S.style_axes(strip, th, grid=None)
        strip.set_xlim(0, 128)
        strip.set_ylim(96, 0)
        strip.set_yticks([])
        strip.spines["left"].set_visible(False)
        strip.set_xticks(np.arange(0, 129, 32))
        strip.set_xlabel("x across one mandrel period (nm)")
        for row, (at, lines) in enumerate(cases):
            y = 48 * row
            walk = np.interp(at, w, d["walk"] if family == "SADP" else d["saqp_walk"])
            strip.text(0, y + 12, f"W = {at:g} nm: " + ("even" if walk < 1e-9 else f"pitch walk {walk:g} nm"),
                       fontsize=S.SMALL_PT, color=th.ink)
            for a, b in lines:
                strip.add_patch(plt.Rectangle((a, y + 19), b - a, 18, facecolor=color, linewidth=0))
            for k in range(curves.shape[1]):
                S.dot(ax, [at], [np.interp(at, w, curves[:, k])], color, th, zorder=5)
    return fig


_site("site-sadp-saqp-pitch-walk", sadp_compute, sadp_draw,
      alt="Self-aligned double and quadruple patterning geometry: SADP pitch walk grows linearly with mandrel-width "
          "error, SAQP spaces split into different values when the mandrel width departs from 48 nm, and cartoons "
          "of the resulting lines.",
      caption="<strong>A mandrel off its width makes the pitch walk.</strong> <code>api.sadp(128, W, 32)</code> gives walk = "
              "|2W + 2t − P| (zero at W = 32 nm) and <code>api.saqp(128, W, 16, 16)</code> the SAQP spaces, uniform 16 "
              "nm at W = 48 nm; below each chart, the lines over one mandrel period at the two marked widths. "
              "<em>Model: multiple patterning 🔶 (SADP/SAQP purely geometric: ideal conformal spacers, no deposition or "
              "etch physics).</em>",
      pages=("nodes/22-to-10nm.md", "research-modules.md"))


# ===========================================================================
# Future
# ===========================================================================

CONES = (("NXE 0.33, 4×", 0.33, 4), ("0.55 at 4×", 0.55, 4), ("EXE 0.55, 8× direction", 0.55, 8))


def cone_compute(fast):
    huv = native()
    ang = np.linspace(0.0, 20.0, 81 if fast else 401)
    out = {"ang": ang, "cones": [], "mirrors": {}}
    for label, na, mag in CONES:
        half = math.degrees(math.asin(na / mag))
        cra = max(6.0, half)
        key = f"{cra:.2f}"
        if key not in out["mirrors"]:
            d = huv.tune_multilayer_period("mo_si", 13.5, 40, angle_deg=cra)
            ml = huv.MultilayerMirror.mo_si(period_nm=d)
            out["mirrors"][key] = {"cra": cra, "d": d,
                                   "r": np.array([ml.reflectance(13.5, angle_deg=float(a)) for a in ang])}
            mirror = ml
        else:
            mirror = huv.MultilayerMirror.mo_si(period_nm=out["mirrors"][key]["d"])
        lo, hi = (mirror.reflectance(13.5, angle_deg=a) for a in (cra - half, cra + half))
        out["cones"].append({"label": label, "half": half, "cra": cra, "key": key, "lo": lo, "hi": hi})
    return out


def cone_draw(d, th):
    fig, ground = S.canvas(424)
    S.heading(ground, 34, 18, "An ideal Mo/Si mask blank and the cone of light each scanner sends to it", th)
    w = S.COLUMN_PX - 44
    ax = S.place(fig, 34, 46, w, 196)
    S.style_axes(ax, th)
    keys = list(d["mirrors"])
    for slot, (k, at, dx, dy) in enumerate(zip(keys, (12.6, 13.6), (-8, 8), (-6, 6)), start=1):
        m = d["mirrors"][k]
        ax.plot(d["ang"], m["r"], color=th.s(slot), zorder=3)
        S.note(ax, (at, float(np.interp(at, d["ang"], m["r"]))), f"period tuned at {m['cra']:.1f}°", th, dx, dy)
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 0.8)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
    ax.set_xticks(np.arange(0, 21, 5), [])
    ax.set_ylabel("Reflectance at 13.5 nm (unpolarized)")
    strip = S.place(fig, 34, 252, w, 124)
    S.style_axes(strip, th, grid="x")
    strip.set_xlim(0, 20)
    strip.set_ylim(124, 0)
    strip.set_yticks([])
    strip.spines["left"].set_visible(False)
    strip.set_xticks(np.arange(0, 21, 5))
    strip.set_xlabel("Angle of incidence on the mask (°)")
    names = ("NA 0.33 at 4×", "NA 0.55 at 4×", "NA 0.55, 8× direction")
    for row, (c, name) in enumerate(zip(d["cones"], names)):
        a0, a1, y = max(0.0, c["cra"] - c["half"]), c["cra"] + c["half"], 41 * row + 26
        color = th.s(keys.index(c["key"]) + 1)
        strip.plot([a0, a1], [y, y], color=color, linewidth=6 * S.PX, solid_capstyle="butt", zorder=3)
        S.note(strip, (a0, y), f"{name}: reflectance {c['lo']:.2f} at one edge, {c['hi']:.2f} at the other", th, 0, 7,
               ha="left", color=th.ink)
    return fig


_site("site-mask-cone-reflectance", cone_compute, cone_draw,
      alt="Reflectance of an ideal molybdenum-silicon mask blank versus angle of incidence, with bars marking the "
          "range of angles each scanner design sends to the mask; at 0.55 NA with 4x reduction the range runs into "
          "the steep fall-off, with 8x it stays on the plateau.",
      caption="<strong>Why the High-NA mask wants 8× in one direction.</strong> Reflectance of an ideal "
              "40-period Mo/Si blank at 13.5 nm, its period tuned for the chief ray (max(6°, cone half-angle)). The bars "
              "reach asin(NA/M) to either side of that ray; the example below prints the reflectance at their ends. Ideal "
              "multilayer (no absorber, capping or roughness) and the single worst ray, not a mask-3D calculation. <em>Model: "
              "multilayer mirrors ✅.</em>",
      pages=("future/high-na-and-hyper-na.md",))


def beuv_compute(fast):
    huv = native()
    opt = huv.OpticsConfig.euv_projection(numerical_aperture=0.33)
    pitch = np.arange(8.0, 40.01, 0.5 if fast else 0.2)
    out = {"pitch": pitch, "rows": []}
    for factory in ("lpp_sn_13nm5", "lpp_gd_6nm7"):
        src = getattr(huv.SourceConfig, factory)(0.9)
        mask = huv.MaskConfig.line_space(10.0, 20.0)
        img = _engine(huv, src, opt, mask, huv.GridConfig(128, 20.0 / 16)).compute_aerial_image(0.0)
        x, p = _profile(img)
        out["rows"].append({"lam": src.wavelength_nm, "x": x, "p": p, "c": img.image_contrast(),
                            "cvp": np.array([_ls(huv, src, opt, float(pp)) for pp in pitch])})
    return out


def beuv_draw(d, th):
    fig, ground = S.canvas(336)
    S.key_row(ground, 34, 12, [S.swatch(th.s(1), th), S.swatch(th.s(2), th), S.swatch(th.axis, th, "box"),
                              S.swatch(th.muted, th, "^")],
              [*(f"{r['lam']:.1f} nm" for r in d["rows"]), "absorber on the mask", "λ/(1.9·NA)"], columnspacing=1.4)
    ax = S.place(fig, 34, 74, 336, 214)
    ax.set_ylim(0, 0.66)
    ax.set_yticks([0, 0.2, 0.4, 0.6])
    _profiles(ax, d["rows"], th, 10.0, 20.0, -10.0, 30.0, label=None)
    ax.set_xticks([-10, 0, 10, 20, 30])
    ax.set_xlabel("x (nm)")
    ax.set_ylabel("Relative intensity (clear field = 1)")
    ax.set_title("(a) 10 nm lines on a 20 nm pitch")
    ax2 = S.place(fig, 436, 74, 336, 214)
    S.style_axes(ax2, th)
    for slot, r in enumerate(d["rows"], start=1):
        ax2.plot(d["pitch"], r["cvp"], color=th.s(slot), zorder=3)
        S.dot(ax2, [20.0], [r["c"]], th.s(slot), th, zorder=6)
        S.note(ax2, (20.0, r["c"]), f"{r['c']:.2f}", th, -7 if slot == 2 else 0, 7 if slot == 2 else 9)
    S.pointers(ax2, [r["lam"] / (0.33 * 1.9) for r in d["rows"]], [th.s(1), th.s(2)], th)
    ax2.set_xlim(d["pitch"][0], d["pitch"][-1])
    ax2.set_ylim(0, 1)
    ax2.set_xticks([10, 20, 30, 40])
    ax2.set_xlabel("Pitch of 1:1 lines (nm)")
    ax2.set_ylabel("Aerial-image contrast")
    ax2.set_title("(b) Contrast against pitch")
    return fig


_site("site-beuv-20nm-pitch", beuv_compute, beuv_draw,
      alt="A 20 nm pitch grating through the same ideal NA 0.33 optics at 13.5 nm and at 6.7 nm: flat at 13.5 nm, "
          "well modulated at 6.7 nm; contrast versus pitch shows the cut-off halving with the wavelength.",
      caption="<strong>The same optics at 13.5 nm and 6.7 nm.</strong> Sn and Gd plasma presets (conventional σ"
              " 0.9) through an ideal, unobscured NA 0.33 <code>euv_projection</code> pupil, as in the "
              "example above. No BEUV projection lens exists; mirror reflectance, flare and mask-3D are not "
              "included, and the Gd source power is a projection. <em>Model: Hopkins imaging ✅ · EUV projection"
              " optics 🔶 · laser-produced plasma ✅ (🧪 Gd in-band power, a projection).</em>",
      pages=("future/beyond-euv.md",))


POWER_PRESETS = (  # label, factory, args, provenance class (tokens.PROVENANCE), the plane the power is quoted in
    ("Sn LPP, NXE:3400B class", "lpp_sn_13nm5", (0.9,), "calibrated", "at IF"),
    ("Sn LPP, NXE:3800E class", "lpp_sn_13nm5_500w", (0.9,), "reported", "at IF"),
    ("Sn discharge plasma", "dpp_sn_13nm5", (), "reported", "at IF"),
    ("FLASH-like SASE FEL", "xfel_flash_13nm5", (), "reported", "radiated"),
    ("FERMI-like seeded FEL", "xfel_fermi_seeded", (), "reported", "radiated"),
    ("CW-SC linac FEL", "xfel_cw_sc_13nm5", (), "projection", "radiated"),
    ("ERL-FEL", "xfel_erl_13nm5", (), "projection", "radiated"),
    ("SSMB ring", "ssmb_euv_13nm5", (), "projection", "radiated, coherent"),
    ("compact undulator", "synchrotron_compact_euv", (), "reported", "central cone"),
    ("ICS design point", "ics_compact_euv_13nm5", (), "projection", "collected"),
    ("LPA-FEL target", "lpa_fel_bella_25nm", (0.7,), "projection", "radiated"),
    ("HHG, neon", "hhg_ne_13nm5", (), "reported", "harmonic output"),
    ("soft-X-ray laser, Ag", "sxrl_ag_13nm9", (), "reported", "laser output"),
    ("Smith–Purcell", "smith_purcell", (), "projection", "emitted"),
)


def power_compute(fast):
    huv = native()
    rows = []
    for label, factory, args, provenance, plane in POWER_PRESETS:
        src = getattr(huv.SourceConfig, factory)(*args)
        rows.append({"label": label, "p": float(src.average_power_w), "lam": src.wavelength_nm,
                     "provenance": provenance, "plane": plane})
    assert all(r["p"] > 0 for r in rows)
    return rows


def power_draw(rows, th):
    from common import fmt_si

    rows = sorted(rows, key=lambda r: -r["p"])
    pitch, top = 25, 62
    fig, ground = S.canvas(top + pitch * len(rows) + 46)
    S.key_row(ground, 0, 12, [S.swatch(th.s(1), th, "o"), S.swatch(th.s(1), th, "o", filled=False)],
              ["anchored to a shipping or demonstrated machine class", "projection or design point"], columnspacing=1.4)
    x_nm, x_plane, x0 = 206, 222, 372
    for x, ha, name in ((0, "left", "Preset"), (x_nm, "right", "λ (nm)"), (x_plane, "left", "Where the power is quoted")):
        ground.text(x, top - 8, name, ha=ha, fontsize=S.SMALL_PT, color=th.ink2)
    ax = S.place(fig, x0, top, S.COLUMN_PX - x0 - 46, pitch * len(rows))
    S.style_axes(ax, th, grid="x")
    ax.set_xscale("log")
    ax.set_xlim(1e-10, 2e4)
    ax.set_ylim(len(rows), 0)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.minorticks_off()
    ax.set_xticks([1e-9, 1e-6, 1e-3, 1, 1e3], ["1 nW", "1 µW", "1 mW", "1 W", "1 kW"])
    ax.set_xlabel("Average power")
    ax.axvspan(250.0, 1000.0, color=th.band, zorder=0, lw=0)
    S.note(ax, (500.0, 0), "250 W to 1 kW", th, 0, 8, color=th.ink)
    for i, r in enumerate(rows):
        y = top + pitch * i
        ground.plot([0, S.COLUMN_PX], [y, y], color=th.grid, linewidth=S.HAIR_PT, solid_capstyle="butt")
        base = y + pitch / 2 + 4.5
        ground.text(0, base, r["label"][0].upper() + r["label"][1:], fontsize=S.SMALL_PT, color=th.ink)
        ground.text(x_nm, base, f"{r['lam']:.1f}", ha="right", fontsize=S.SMALL_PT, color=th.ink2)
        ground.text(x_plane, base, r["plane"], fontsize=S.SMALL_PT, color=th.ink2)
        S.dot(ax, [r["p"]], [i + 0.5], th.s(1), th, filled=r["provenance"] != "projection")
        S.note(ax, (r["p"], i + 0.5), fmt_si(r["p"], "W"), th, 9, 0, color=th.ink)
    return fig


_site("site-preset-power-bars", power_compute, power_draw,
      alt="Dots on a logarithmic scale for the average power of each EUV-range source preset, from below a "
          "nanowatt to above ten kilowatts, with the 250 W to 1 kW band of high-volume manufacturing; only the tin "
          "plasma presets and the accelerator projections reach the band.",
      caption="<strong>Every EUV-range source preset against the 250 W – 1 kW band.</strong> Each preset's "
              "<code>average_power_w</code> on a log axis, at the plane its family quotes (IF for the plasma sources; "
              "radiated, collected or emitted power for the rest), so compare orders of magnitude. The NXE:3400B chain "
              "is calibrated to 250 W at IF; filled dots are anchored to a shipping or demonstrated machine class, "
              "open dots are projections or design points. <em>From the presets' "
              "<code>average_power_w</code>; each family page grades its model.</em>",
      pages=("future/accelerator-light-sources.md",))


def ssmb_compute(fast):
    huv = native()
    b = np.linspace(0.005, 0.2, 40 if fast else 196)
    p, sig = [], []
    for x in b:
        s = huv.SourceConfig.ssmb(bunching_factor=float(x))
        p.append(s.average_power_w)
        sig.append(s.derived_quantity("microbunch_rms_length"))
    pre = huv.SourceConfig.ssmb_euv_13nm5()
    return {"b": b, "p": np.array(p), "sigma": np.array(sig), "b_hvm": pre.derived_quantity("bunching_for_hvm"),
            "b_proj": pre.derived_quantity("bunching_for_projection"), "p_proj": pre.average_power_w}


def ssmb_draw(d, th):
    fig, ground = S.canvas(310)
    ax = S.place(fig, 44, 46, 330, 216)
    ax2 = S.place(fig, 438, 46, 330, 216)
    for a in (ax, ax2):
        S.style_axes(a, th)
        a.set_xlim(0, 0.2)
        a.set_xticks([0, 0.05, 0.10, 0.15, 0.20], ["0", "0.05", "0.10", "0.15", "0.20"])
        a.set_xlabel("Bunching factor b at 13.5 nm")
    ax.plot(d["b"], d["p"], color=th.s(1), zorder=3)
    for b, p, name in ((d["b_hvm"], 250.0, "250 W"), (d["b_proj"], d["p_proj"], "1 kW preset")):
        S.dot(ax, [b], [p], th.s(1), th, zorder=5)
        S.note(ax, (b, p), f"{name}\nb ≈ {b:.3f}", th, -9, 4)
        s = float(np.interp(b, d["b"], d["sigma"]))
        S.dot(ax2, [b], [s], th.s(1), th, zorder=5)
        S.note(ax2, (b, s), f"{s:.1f} nm", th, 7, 7)
    ax.set_ylim(0, 2000)
    ax.set_yticks([0, 500, 1000, 1500, 2000], ["0", "500", "1,000", "1,500", "2,000"])
    ax.set_ylabel("Coherent power (W)")
    ax.set_title("(a) Power grows as b²")
    ax2.plot(d["b"], d["sigma"], color=th.s(1), zorder=3)
    ax2.set_ylim(0, 8)
    ax2.set_yticks([0, 2, 4, 6, 8])
    ax2.set_ylabel("Microbunch rms length (nm)")
    ax2.set_title("(b) The bunch length b asks for")
    return fig


_site("site-ssmb-bunching", ssmb_compute, ssmb_draw,
      alt="Steady-state microbunching: coherent EUV power rising as the square of the bunching factor, reaching "
          "250 W near b = 0.073 and 1 kW near 0.146, and the microbunch length that bunching factor implies, a "
          "few nanometres.",
      caption="<strong>What SSMB's kilowatt assumes.</strong> Coherent power of the <code>ssmb()</code> model "
              "against the bunching factor b at 13.5 nm, P ∝ b² for the 1 A, 100-period, K = 1.6 radiator, and "
              "the rms microbunch length b implies for a Gaussian bunch, b = exp(−k²σ²/2). "
              "The 1 kW preset needs b ≈ 0.146, nanometre microbunches on every turn, which has"
              " not been demonstrated. <em>Model: SSMB 🧪.</em>",
      pages=("future/accelerator-light-sources.md",))


WPH_SOURCES = (("Sn LPP ~250 W", "lpp_sn_13nm5", (0.9,), 1), ("SSMB 1 kW (projection)", "ssmb_euv_13nm5", (), 1),
               ("ERL-FEL shared by 16 scanners", "xfel_erl_13nm5", (), 16))


def wph_compute(fast):
    huv = native()
    dose = np.arange(10.0, 100.1, 5.0 if fast else 1.0)
    out = {"dose": dose, "rows": []}
    for label, factory, args, share in WPH_SOURCES:
        src = getattr(huv.SourceConfig, factory)(*args)
        w = []
        for dd in dose:
            t = src.wafer_throughput(dose_mj_cm2=float(dd))
            w.append(3600 / (t["total_time_per_wafer_s"] + t["exposure_time_per_wafer_s"] * (share - 1)))
        out["rows"].append({"label": label, "wph": np.array(w)})
    return out


def wph_draw(d, th):
    fig, ground = S.canvas(312)
    S.heading(ground, 34, 18, "Dose-limited throughput of one scanner", th)
    ax = S.place(fig, 34, 46, 560, 218)
    S.style_axes(ax, th)
    names = ("Sn plasma, about 250 W", "SSMB, 1 kW (projection)", "ERL-FEL shared by\n16 scanners (projection)")
    for slot, r in enumerate(d["rows"], start=1):
        ax.plot(d["dose"], r["wph"], color=th.s(slot), zorder=3)
    S.end_labels(ax, [(d["dose"][-1], r["wph"][-1], name) for r, name in zip(d["rows"], names)], th)
    ax.set_xlim(d["dose"][0], d["dose"][-1])
    ax.set_ylim(0, 210)
    ax.set_yticks([0, 50, 100, 150, 200])
    ax.set_xticks([10, 20, 40, 60, 80, 100])
    ax.set_xlabel("Resist dose (mJ/cm²)")
    ax.set_ylabel("Wafers per hour")
    return fig


_site("site-wph-vs-dose", wph_compute, wph_draw,
      alt="Wafers per hour versus resist dose for a 250 W tin source, a 1 kW SSMB projection and an ERL free-"
          "electron laser shared by 16 scanners; the tin source falls from about 154 to 103 wafers per hour "
          "between 30 and 100 mJ/cm2 while the others stay near the overhead-limited ceiling.",
      caption="<strong>Power becomes throughput.</strong> <code>wafer_throughput()</code> with its defaults "
              "(ten mirrors at 0.70, mask 0.65, 84 fields, 0.1 s per field and 10 s per wafer) swept over dose. "
              "The ERL curve spreads one source over 16 scanners by "
              "multiplying each wafer's exposure time by 16, a back-of-envelope sharing, not a feature"
              " of the code. SSMB and ERL powers are projections. <em>Model: dose-limited throughput 🔶.</em>",
      pages=("future/accelerator-light-sources.md", "future/stochastic-frontier.md"))


def quantum_compute(fast):
    import highuvlith.api as api

    native()
    r = api.simulate_quantum_line_space(120.0, 240.0, n=2, fidelity=1.0, grid_size=128, pixel_nm=3.75)
    cl, qu = np.asarray(r.classical), np.asarray(r.quantum)
    row_c, row_q = cl[cl.shape[0] // 2], qu[qu.shape[0] // 2]
    x = (np.arange(row_c.size) - row_c.size / 2) * 3.75
    spec = {k: np.abs(np.fft.rfft(v - v.mean())) for k, v in (("c", row_c), ("q", row_q))}
    return {"x": x, "c": row_c, "q": row_q, "cc": r.classical_contrast, "qc": r.quantum_contrast, "spec": spec,
            "field": row_c.size * 3.75}


def quantum_draw(d, th):
    fig, ground = S.canvas(336)
    S.key_row(ground, 34, 12, [S.swatch(th.s(1), th), S.swatch(th.s(2), th), S.swatch(th.axis, th, "box")],
              [f"classical image, contrast {d['cc']:.3f}", f"I² model, contrast {d['qc']:.3f}", "absorber on the mask"],
              columnspacing=1.4)
    lo, hi = -120.0, 360.0
    ax = S.place(fig, 34, 74, 420, 214)
    S.style_axes(ax, th)
    for slot, key in ((1, "c"), (2, "q")):
        ax.plot(*between_samples(d["x"], d[key] / d[key].max(), lo, hi), color=th.s(slot), zorder=3)
    S.mask_strip(ax, _lines(120.0, 240.0, lo, hi), th, None)
    ax.set_xlim(lo, hi)
    ax.set_ylim(0, 1.12)
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_xticks(np.arange(-120, 361, 120))
    ax.set_xlabel("x (nm)")
    ax.set_ylabel("Exposure (each peak = 1)")
    ax.set_title("(a) 120 nm lines on a 240 nm pitch")
    ax2 = S.place(fig, 512, 74, 262, 214)
    S.style_axes(ax2, th)
    k = np.arange(1, 7)
    for off, key, slot in ((-0.2, "c", 1), (0.2, "q", 2)):
        sp = d["spec"][key]
        S.rounded_bars(ax2, k + off, sp[k] / sp[1:].max(), th.s(slot), th, thickness_px=12, horizontal=False, radius_px=2.5)
    ax2.set_xlim(0.4, 6.6)
    ax2.set_ylim(0, 1.12)
    ax2.set_yticks([0, 0.5, 1.0])
    ax2.set_xticks(k, [f"{d['field'] / kk:.0f}" for kk in k])
    ax2.set_xlabel("Period of the Fourier component (nm)")
    ax2.set_ylabel("Amplitude (strongest = 1)")
    ax2.set_title("(b) Both are strongest at 240 nm")
    return fig


_site("site-quantum-i2-period", quantum_compute, quantum_draw,
      alt="Classical and two-photon (I squared) exposure profiles of a 240 nm pitch grating: the I squared profile "
          "is sharper, but its Fourier spectrum still peaks at the 240 nm period; no finer period appears.",
      caption="<strong>Sharpening without a finer period.</strong> The classical aerial image (F<sub>2</sub> "
              "157.63 nm, NA 0.75, σ 0.7) and the N = 2 post-step I² at fidelity 1: "
              "contrast rises, but the dominant Fourier component of both images is the 240 nm mask "
              "period, so the I² model is a sharpening proxy, not λ/N resolution. <em>Model: quantum "
              "lithography 🧪 (classical N-photon absorption; the ideal NOON limit is a separate model).</em>",
      pages=("future/quantum-and-exotic.md", "research-modules.md"))


def talbot_par_compute(fast):
    import highuvlith.api as api

    native()
    out = {}
    for prop in ("exact", "paraxial"):
        r = api.simulate_talbot(13.5, 100.0, max_order=10, n_periods=2, nx=128, propagation=prop,
                                carpet_nz=128 if fast else 400, carpet_z_max_nm=2 * 2 * 100.0 ** 2 / 13.5)
        out[prop] = {"carpet": np.asarray(r.carpet), "x": np.asarray(r.carpet_x_nm), "z": np.asarray(r.carpet_z_nm),
                     "zt": r.talbot_length_nm, "zte": r.talbot_length_exact_nm,
                     "coh": np.asarray(r.coherent_image)[0], "dtl": np.asarray(r.stationary_image)[0],
                     "xi": np.asarray(r.x_nm)}
        assert r.gap_nm == r.talbot_length_nm, "(c) is the image at the dashed line"
    stated(out["exact"]["zt"], "1481")
    stated(out["exact"]["zte"], "1475")
    return out


def talbot_par_draw(d, th):
    fig, ground = S.canvas(650)
    e, p = d["exact"], d["paraxial"]
    z = e["z"] / e["zt"]
    diff = e["carpet"] - p["carpet"]
    lim = float(np.percentile(np.abs(diff), 99.5))
    ticks = [0, 0.5, 1, 1.5, 2]
    ax = S.place(fig, 34, 46, 696, 130)
    # 64 steps are enough for so busy a texture, and they take a fifth off the file
    im = _carpet(ax, e["carpet"], e["x"], z, S.field_cmap().resampled(64), 0, float(np.percentile(e["carpet"], 99.5)))
    S.colorbar(fig, im, ax, th, "Intensity", ticks=[0, 0.5, 1.0, 1.5])
    ax.set_xticks(ticks, [])
    ax.set_title("(a) Exact propagation behind a 100 nm grating at 13.5 nm")
    ax2 = S.place(fig, 34, 238, 696, 130)
    im2 = _carpet(ax2, diff, e["x"], z, S.diverging_cmap(th).resampled(64), -lim, lim)
    S.colorbar(fig, im2, ax2, th, "Difference", ticks=[-0.5, 0, 0.5])
    ax2.set_xticks(ticks, [f"{t:g}" for t in ticks])
    ax2.set_xlabel("Distance behind the grating, in units of 2p²/λ ≈ 1,481 nm")
    ax2.set_title("(b) Exact minus paraxial")
    for a, color in ((ax, "#ffffff"), (ax2, th.ink)):
        S.image_axes(a, th)
        a.set_yticks([0, 100, 200])
        a.set_ylabel("x (nm)")
        a.axvline(1.0, color=color, linewidth=S.HAIR_PT, linestyle=(0, (4, 3)))
    ax3 = S.place(fig, 34, 490, 696, 112)
    S.style_axes(ax3, th)
    ax3.plot(e["xi"], e["coh"], color=th.muted, linewidth=S.HAIR_PT * 1.4, zorder=2)
    ax3.plot(e["xi"], e["dtl"], color=th.s(1), zorder=3)
    ax3.set_xlim(0, 200)
    ax3.set_ylim(0, 1.75)
    ax3.set_yticks([0, 0.5, 1.0, 1.5])
    ax3.set_xticks([0, 50, 100, 150, 200])
    ax3.set_xlabel("x (nm)")
    ax3.set_ylabel("Intensity (clear field = 1)")
    ax3.set_title("(c) The image averaged over the gap has half the period")
    S.key(ax3, [S.swatch(th.s(1), th), S.swatch(th.muted, th)], ["DTL average", "at one gap, the dashed line"])
    return fig


_site("site-talbot-exact-vs-paraxial", talbot_par_compute, talbot_par_draw,
      alt="The Talbot carpet behind a 100 nm grating at 13.5 nm from exact propagation and its difference from "
          "the paraxial carpet, which is large in the fine structure carried by the "
          "higher orders; below them the DTL image with half the period and the coherent row.",
      caption="<strong>Exact propagation changes the carpet's fine structure, but the self-image moves only to ≈ 1475 "
              "nm.</strong> A 100 nm binary amplitude grating, 50 % open, at 13.5 nm, ±10 orders. The paraxial self-image "
              "lies at 2p²/λ ≈ 1481 nm (dashed); at p/λ ≈ 7 the higher orders dephase. (c) The image at the dashed gap, "
              "1481 nm, and the DTL average, at half the period. "
              "<em>Model: Talbot / DTL 🔶 (scalar thin mask, coherent normal illumination).</em>",
      pages=("future/alternative-patterning.md", "processes/talbot.md"))


# ===========================================================================
# The stochastics and node cross-section figures
# ===========================================================================

SHOT_DOSES = (30.0, 60.0)  # mJ/cm², the page example's doses
SHOT_DRAWS = 20_000  # per-contact Poisson draws, as the example
SHOT_SEED = 0


def shot_compute(fast):
    huv = native()
    src = huv.SourceConfig.lpp_sn_13nm5(0.9)
    mask = huv.MaskConfig.contact_hole(20.0, 40.0, 40.0)  # 20 nm holes on a 40 nm grid
    grid = huv.GridConfig(64, 1.25)  # the page's grid: an 80 nm field holding 2 × 2 holes
    img = np.asarray(_engine(huv, src, huv.OpticsConfig.euv_nxe(), mask, grid).compute_aerial_image(0.0).intensity)
    pixel = grid.pixel_nm
    n_holes = round(grid.periods_in_field(40.0)) ** 2
    per_nm2 = src.photon_density_per_mj_cm2
    closed = 1e-17 / (HC / src.wavelength_nm * 1.602176634e-19)  # 1 mJ/cm² = 1e-17 J/nm² over hc/λ
    assert abs(per_nm2 / closed - 1.0) < 1e-6, (per_nm2, closed)
    stated(per_nm2, "0.68")
    hole = img > 0.5 * img.max()  # the example's "inside the holes" rule
    tiled = np.tile(img, (2, 2))  # the field is one period of the lattice: 160 nm, 16 holes
    rng = np.random.default_rng(SHOT_SEED)
    out = {"image": tiled, "pixel": pixel, "field": 2 * grid.field_size_nm(), "per_nm2": per_nm2,
           "wavelength": src.wavelength_nm, "doses": {}}
    for dose in SHOT_DOSES:
        mean_map = dose * per_nm2 * tiled * pixel ** 2
        counts = rng.poisson(mean_map)
        mean_hole = dose * per_nm2 * img[hole].sum() * pixel ** 2 / n_holes
        draws = np.random.default_rng(SHOT_SEED).poisson(mean_hole, SHOT_DRAWS)
        out["doses"][dose] = {"map": counts, "mean_hole": mean_hole, "draws": draws,
                              "three_sigma_pct": 300.0 * draws.std() / draws.mean()}
    a, b = out["doses"][SHOT_DOSES[0]], out["doses"][SHOT_DOSES[1]]
    assert abs(b["mean_hole"] / a["mean_hole"] - SHOT_DOSES[1] / SHOT_DOSES[0]) < 1e-9
    for dd in out["doses"].values():  # the Poisson sample reproduces its mean
        assert abs(dd["draws"].mean() / dd["mean_hole"] - 1.0) < 0.02, dd["mean_hole"]
    ratio = b["three_sigma_pct"] / a["three_sigma_pct"]  # doubling the dose buys only √2 in relative noise
    assert abs(ratio - 1.0 / np.sqrt(SHOT_DOSES[1] / SHOT_DOSES[0])) < 0.1, ratio
    return out


def _shot_map(ax, counts, d, th, vmax, cmap):
    """One incident-photon map on the static figure's scale (shared with the frames of shot-noise-accumulation)."""
    half = d["field"] / 2
    im = ax.imshow(counts, origin="lower", extent=[-half, half, -half, half], cmap=cmap, vmin=0, vmax=vmax,
                   interpolation="nearest")
    S.image_axes(ax, th)
    return im


def shot_draw(d, th):
    fig, ground = S.canvas(560)
    cmap = S.field_cmap()
    w, gap = 214, 24
    vmax = float(max(dd["map"].max() for dd in d["doses"].values()))
    maps = [(d["image"] / float(d["image"].max()), 1.0, "(a) Aerial image")]
    maps += [(d["doses"][dose]["map"], vmax, f"({'bc'[k]}) Photons at {dose:.0f} mJ/cm²") for k, dose in enumerate(SHOT_DOSES)]
    for k, (values, top, title) in enumerate(maps):
        ax = S.place(fig, 34 + k * (w + gap) + (20 if k else 0), 46, w, w)
        im = _shot_map(ax, values, d, th, top, cmap)
        ax.set_title(title)
        ax.set_xticks([-50, 0, 50])
        ax.set_yticks([-50, 0, 50], None if k == 0 else [])
        ax.set_xlabel("x (nm)")
        if k == 0:
            ax.set_ylabel("y (nm)")
    S.colorbar(fig, im, ax, th, "per pixel", ticks=[0, 10, 20, 30])
    ax = S.place(fig, 44, 354, S.COLUMN_PX - 54, 158)
    S.style_axes(ax, th)
    lo = min(dd["draws"].min() for dd in d["doses"].values())
    hi = max(dd["draws"].max() for dd in d["doses"].values())
    bins = np.linspace(lo, hi, 70)
    for k, (dose, side) in enumerate(zip(SHOT_DOSES, (1, -1))):
        dd = d["doses"][dose]
        n, _edges, _patches = ax.hist(dd["draws"], bins=bins, color=th.s(1 + k), lw=0, zorder=3)
        S.note(ax, (dd["mean_hole"], n.max()),
               f"{dose:.0f} mJ/cm²: {dd['mean_hole']:,.0f} photons,\n3σ = {dd['three_sigma_pct']:.1f} %",
               th, 22 * side, -4, color=th.ink)
    ax.set_ylim(0, 1.06 * ax.dataLim.y1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
    ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
    ax.set_xlabel("Incident photons in one contact")
    ax.set_ylabel(f"Contacts (of {SHOT_DRAWS:,} drawn)")
    ax.set_title("(d) Twice the dose, 1/√2 of the relative spread")
    return fig


_site("site-contact-shot-noise", shot_compute, shot_draw,
      alt="Four panels for 20 nm contacts on a 40 nm grid at 13.5 nm, NA 0.33: the noiseless aerial image of 16"
          " contacts, grainy Poisson photon maps at 30 and 60 mJ/cm², and histograms of photons per contact for"
          " both doses, whose 3-sigma spread doubling the dose narrows only by root two."
      ,
      caption="<strong>Why EUV counts photons: doubling the dose narrows the spread by only √2.</strong> 20 nm "
              "contacts on a 40 nm grid at NA 0.33 (Sn LPP σ 0.9): Poisson incident-photon maps at 30 and 60 mJ/cm² in "
              "1.25 nm pixels from the source's <code>photon_density_per_mj_cm2</code> (0.68 photons/nm² per mJ/cm²), "
              "and the 3σ spread of photons per contact. Incident photons only (thin mask, no resist absorption, "
              "secondary electrons or acid diffusion): counts, not printed contacts. <em>Model: Hopkins imaging ✅ · "
              "EUV projection optics 🔶 · photon shot noise ✅ (Poisson) · LER/LWR 🔶 (not shown).</em>",
      pages=("nodes/7-and-5nm.md", "future/stochastic-frontier.md"))


# ---------------------------------------------------------------------------
# shot-noise-accumulation: the 60 mJ/cm² map of site-contact-shot-noise, built up photon by photon
# ---------------------------------------------------------------------------

ACC_DOSE = SHOT_DOSES[1]  # the realization being revealed: panel (c) of the static figure
ACC_F0, ACC_FRAMES = 0.06, 14  # dose fractions f = 0.06 … 1, geometric (equal steps in log N, i.e. in 1/√N)
ACC_SEED = 1  # the thinning draws; the realization itself is the static figure's (SHOT_SEED)


def _contacts(hole: np.ndarray) -> np.ndarray:
    """Label the contacts of a periodic hole mask (4-connected, wrapping at the field edges): -1 outside."""
    lab = np.full(hole.shape, -1, dtype=int)
    ny, nx = hole.shape
    n = 0
    for y0, x0 in zip(*np.nonzero(hole)):
        if lab[y0, x0] >= 0:
            continue
        stack = [(y0, x0)]
        lab[y0, x0] = n
        while stack:
            y, x = stack.pop()
            for yy, xx in ((y + 1) % ny, x), ((y - 1) % ny, x), (y, (x + 1) % nx), (y, (x - 1) % nx):
                if hole[yy, xx] and lab[yy, xx] < 0:
                    lab[yy, xx] = n
                    stack.append((yy, xx))
        n += 1
    return lab


def acc_compute(fast):
    d = shot_compute(fast)
    full = d["doses"][ACC_DOSE]["map"]
    fr = ACC_F0 ** (1.0 - np.arange(ACC_FRAMES) / (ACC_FRAMES - 1))
    fr[-1] = 1.0
    # nested binomial thinning, top down: each photon of the realization is kept with probability f_k / f_k+1,
    # so every frame is Poisson at f_k × the mean (thinning a Poisson field is Poisson) and the frames are
    # cumulative: frame k is a subset of frame k + 1, and the last frame IS the static figure's panel (c)
    rng = np.random.default_rng(ACC_SEED)
    maps = [full]
    for k in range(ACC_FRAMES - 2, -1, -1):
        maps.append(rng.binomial(maps[-1], fr[k] / fr[k + 1]))
    maps = maps[::-1]
    assert np.array_equal(maps[-1], full), "the f = 1 frame must be panel (c) of site-contact-shot-noise"
    assert all(np.all(a <= b) for a, b in zip(maps[:-1], maps[1:])), "frames must be cumulative"
    hole = d["image"] > 0.5 * d["image"].max()  # the example's "inside the holes" rule, as in shot_compute
    lab = _contacts(hole)
    n_c = int(lab.max()) + 1
    assert n_c == 16, f"{n_c} contacts in the 160 nm field; the static figure shows 16"
    per = np.array([[m[lab == c].sum() for c in range(n_c)] for m in maps], dtype=float)  # (frames, contacts)
    mean_full = d["doses"][ACC_DOSE]["mean_hole"]
    expect = fr * mean_full
    # the thinned frames reproduce f × the mean (pooled over 16 contacts: within 4 sigma of the pooled count)
    for k in range(ACC_FRAMES):
        pooled = per[k].sum()
        assert abs(pooled - n_c * expect[k]) < 4.0 * math.sqrt(n_c * expect[k]), (k, pooled, n_c * expect[k])
    return {"maps": maps, "f": fr, "per": per, "expect": expect, "mean_full": mean_full, "lab": lab,
            "field": d["field"], "pixel": d["pixel"], "per_nm2": d["per_nm2"], "wavelength": d["wavelength"],
            "vmax": float(max(dd["map"].max() for dd in d["doses"].values())), "dose": ACC_DOSE}


def _acc_frame(d, th, k):
    """The map and the 16 counts after the share ``f[k]`` of the photons."""
    fig, ground = S.canvas(338)
    n, half = d["expect"], d["field"] / 2
    S.heading(ground, 34, 18, f"{d['dose'] * d['f'][k]:.1f} of {d['dose']:.0f} mJ/cm²: {n[k]:,.0f} photons per contact", th)
    ax = S.place(fig, 34, 58, 236, 236)
    im = _shot_map(ax, d["maps"][k], d, th, d["vmax"], S.field_cmap())
    centres = (np.arange(d["lab"].shape[0]) + 0.5) * d["pixel"] - half
    ax.contour(centres, centres, (d["lab"] >= 0).astype(float), levels=[0.5], colors=["#ffffff"],
               linewidths=S.HAIR_PT, alpha=0.8, linestyles=[(0, (2, 2))])  # the ramp is the same in both schemes
    ax.set_xticks([-50, 0, 50])
    ax.set_yticks([-50, 0, 50])
    ax.set_xlabel("x (nm)")
    ground.text(34, 49, "Incident photons so far", fontsize=S.SMALL_PT, color=th.ink2)
    S.colorbar(fig, im, ax, th, "per pixel", ticks=[0, 10, 20, 30])
    # each contact's count over its expectation, against the mean number of photons per contact
    x0 = 384
    bx = S.place(fig, x0, 58, 338, 158)
    S.style_axes(bx, th)
    ground.text(x0, 49, "Count of each contact over its expectation", fontsize=S.SMALL_PT, color=th.ink2)
    bx.set_xscale("log")
    nn = np.geomspace(n[0] * 0.9, n[-1] * 1.1, 200)
    bx.fill_between(nn, 1 - 3 / np.sqrt(nn), 1 + 3 / np.sqrt(nn), color=th.band, linewidth=0, zorder=1)
    rel = d["per"] / n[:, None]
    bx.plot(n[: k + 1], rel[: k + 1], color=S.mix(th.s(1), th.surface, 0.4), linewidth=S.HAIR_PT * 1.2, zorder=3)
    bx.plot([n[k]] * rel.shape[1], rel[k], linestyle="none", marker="o", markersize=6.0 * S.PX, markeredgewidth=0,
            color=th.s(1), zorder=4)  # no rings: the 16 lie on top of each other
    S.end_labels(bx, [(nn[-1], 1 + 3 / math.sqrt(nn[-1]), "+3/√N"), (nn[-1], 1 - 3 / math.sqrt(nn[-1]), "−3/√N")], th)
    bx.set_xlim(nn[0], nn[-1])
    bx.set_ylim(0.7, 1.3)
    bx.set_yticks([0.8, 1.0, 1.2])
    ticks = [t for t in (250, 500, 1000, 2000, 4000) if nn[0] <= t <= nn[-1]]
    bx.set_xticks(ticks, [f"{t:,}" for t in ticks])
    bx.minorticks_off()
    bx.set_xlabel("Expected photons per contact, N")
    S.table(ground, 262, [(x0, "left", "Spread of the 16 counts, 3σ"), (S.COLUMN_PX, "right", "")],
            [(None, ["Counted", f"{300.0 * rel[k].std(ddof=1):.1f} %"]),
             (None, ["Closed form 3/√N", f"{300 / math.sqrt(n[k]):.1f} %"])], th)
    return S.finish(fig, th)


def acc_draw(d, th):
    return [_acc_frame(d, th, k) for k in range(len(d["f"]))]


register(FigureSpec(
    name="shot-noise-accumulation",
    group="site",
    compute=acc_compute,
    draw=acc_draw,
    alt="Animation of one 60 mJ/cm² photon map of 20 nm contacts building up from 6 % to all of its photons: the map "
        "goes from scattered dots to a grainy image while the 16 contacts' counts, relative to expectation, narrow "
        "into the closed-form plus or minus 3 over root N band.",
    caption="<strong>As photons accumulate, the 16 contacts' counts close in as 1/√N.</strong> The static figure's 60 "
            "mJ/cm² map revealed from 6 % to 100 % of its photons, each frame a binomial thinning of that one "
            "realization; dashed: the region counted for each contact, shaded: the closed-form ±3/√N. Incident photons "
            "only: no resist absorption, secondary electrons or printed contours. <em>Model: Hopkins imaging ✅ · EUV "
            "projection optics 🔶 · photon shot noise ✅ (Poisson; frames: binomial thinning of one realization) · "
            "LER/LWR 🔶 (not shown).</em>",
    pages=("future/stochastic-frontier.md",),
    subdir="anim",
    fmt="apng",
    still_frame=ACC_FRAMES - 1,
    extra={"model_rows": SITE_ROWS, "duration_ms": [350] * (ACC_FRAMES - 1) + [3000]},
))


XS193_CASES = (("single exposure, 80 nm pitch (1:1)", 40.0, 80.0),
               ("single exposure, 64 nm pitch (1:1)", 32.0, 64.0),
               ("one LELE mask, 128 nm pitch (1:3)", 32.0, 128.0))


def xs193_compute(fast):
    huv = native()
    src = huv.SourceConfig.arf_laser(0.9)
    opt = huv.OpticsConfig.immersion_193i()
    na, sigma = 1.35, 0.9
    rows = []
    for label, cd, pitch in XS193_CASES:
        img = _engine(huv, src, opt, huv.MaskConfig.line_space(cd, pitch),
                      huv.GridConfig(128, pitch / 16)).compute_aerial_image(0.0)
        x, p = _profile(img)
        rows.append({"label": label, "cd": cd, "pitch": pitch, "x": x, "p": p, "c": img.image_contrast()})
    cutoff = src.wavelength_nm / (na * (1 + sigma))  # the partially coherent pitch cut-off
    pitches = np.arange(60.0, 140.01, 4.0 if fast else 1.0)
    cvp = np.array([_ls(huv, src, opt, float(pp)) for pp in pitches])
    c80, c64, c_lele = (r["c"] for r in rows)
    assert c64 < 0.02, c64  # 64 nm pitch lies below λ/(NA(1+σ)): no modulation
    assert c_lele > c80 > c64, (c_lele, c80, c64)
    assert cvp[pitches < 0.98 * cutoff].max() < 0.02, "contrast below the cut-off pitch is not zero"
    return {"rows": rows, "pitches": pitches, "cvp": cvp, "cutoff": cutoff, "lam": src.wavelength_nm}


def xs193_draw(d, th):
    fig, ground = S.canvas(414)
    lo, hi = -64.0, 192.0
    ax = S.place(fig, 34, 46, 336, 214)
    S.style_axes(ax, th)
    for slot, r in enumerate(d["rows"], start=1):
        ax.plot(*between_samples(r["x"], r["p"], lo, hi), color=th.s(slot), zorder=3)
    ax.set_xlim(lo, hi)
    ax.set_ylim(0, 1)
    ax.set_xticks([-64, 0, 64, 128, 192])
    ax.set_xlabel("x (nm)")
    ax.set_ylabel("Relative intensity (clear field = 1)")
    ax.set_title("(a) Images at NA 1.35, σ 0.9")
    ax2 = S.place(fig, 436, 46, 336, 214)
    S.style_axes(ax2, th)
    ax2.plot(d["pitches"], d["cvp"], color=th.muted, zorder=2)
    S.limit_line(ax2, d["cutoff"], th, f"λ/(NA(1+σ)) = {d['cutoff']:.0f} nm", where=0.98, side="right")
    for slot, r in enumerate(d["rows"], start=1):
        S.dot(ax2, [r["pitch"]], [r["c"]], th.s(slot), th, filled=(r["cd"] * 2 == r["pitch"]), zorder=5)
    S.note(ax2, (120.0, float(np.interp(120.0, d["pitches"], d["cvp"]))), "lines as wide\nas the spaces", th, -10, 8)
    ax2.set_xlim(d["pitches"][0], d["pitches"][-1])
    ax2.set_ylim(0, 1)
    ax2.set_xlabel("Pitch (nm)")
    ax2.set_ylabel("Aerial-image contrast")
    ax2.set_title("(b) Contrast against pitch")
    S.table(ground, 312, [(0, "left", "Exposure"), (430, "right", "Line (nm)"), (560, "right", "Pitch (nm)"),
                          (S.COLUMN_PX, "right", "Contrast")],
            [({"color": th.s(slot)} if r["cd"] * 2 == r["pitch"] else
              {"markerfacecolor": th.surface, "markeredgecolor": th.s(slot), "markeredgewidth": 1.6 * S.PX},
              [r["label"].split(",")[0].capitalize().replace("lele", "LELE"), f"{r['cd']:g}", f"{r['pitch']:g}", f"{r['c']:.2f}"])
             for slot, r in enumerate(d["rows"], start=1)], th)
    return fig


_site("site-193i-cross-sections", xs193_compute, xs193_draw,
      alt="Aerial-image cross-sections of 32 nm lines on 193 nm immersion at NA 1.35: one exposure of a 64 nm pitch "
          "is flat, one LELE mask at 128 nm pitch is well modulated and a 1:1 80 nm pitch keeps little contrast; "
          "beside them contrast versus pitch for 1:1 lines falls to zero at the 75 nm cut-off.",
      caption="<strong>Where single-exposure 193i stops.</strong> (a) Cross-sections of 32 nm lines at 193i, NA 1.35, "
              "σ 0.9: a 64 nm pitch has no modulation, one LELE mask at 128 nm is well modulated, "
              "and 80 nm, just above the λ/(NA(1+σ)) cut-off, keeps little; (b) contrast against pitch with that "
              "cut-off. Thin mask, scalar, no resist, perfect overlay. <em>Model: Hopkins imaging ✅ · immersion "
              "lithography ✅ · multiple patterning 🔶 (one LELE mask; no overlay cost shown).</em>",
      pages=("nodes/22-to-10nm.md", "nodes/litho-math.md"))


XS24_CASES = (("EUV 0.33, single exposure, 24 nm", "nxe", 24.0),
              ("EUV 0.33, one LELE mask, 48 nm", "nxe", 48.0),
              ("High-NA 0.55, single exposure, 24 nm", "hna", 24.0))


def _runs(mask, period):
    """Number of contiguous True runs in a periodic boolean row."""
    m = np.asarray(mask, dtype=bool)
    starts = m & ~np.roll(m, 1)
    return int(starts.sum())


def xs24_compute(fast):
    huv = native()
    src = huv.SourceConfig.lpp_sn_13nm5(0.9)
    optics = {"nxe": huv.OpticsConfig.euv_nxe(), "hna": huv.OpticsConfig.euv_high_na()}
    rows = []
    for label, key, pitch in XS24_CASES:
        img = _engine(huv, src, optics[key], huv.MaskConfig.line_space(12.0, pitch),
                      huv.GridConfig(64, pitch / 16)).compute_aerial_image(0.0)
        x, p = _profile(img)
        rows.append({"label": label, "pitch": pitch, "x": x, "p": p, "c": img.image_contrast()})
    c_single, c_lele, c_hna = (r["c"] for r in rows)
    assert c_lele > c_single and c_hna > c_single, (c_single, c_lele, c_hna)
    # the LELE pair on the 48 nm grid: mask B is mask A shifted by half the final pitch
    grid = huv.GridConfig(64, 48.0 / 16)
    lele = {"x": None}
    for key, off in (("a", 0.0), ("b", 24.0)):
        im = _engine(huv, src, optics["nxe"], huv.MaskConfig.line_space(12.0, 48.0, offset_nm=off),
                     grid).compute_aerial_image(0.0)
        x, p = _profile(im)
        lele["x"] = x
        lele[key] = p
        lele["t_" + key] = _dts_threshold(x, p, 12.0, off, 48.0)
    lele["printed"] = (lele["a"] < lele["t_a"]) | (lele["b"] < lele["t_b"])
    n_a = _runs(lele["a"] < lele["t_a"], 48.0)
    n_union = _runs(lele["printed"], 48.0)
    assert n_union == 2 * n_a and n_a == round(grid.periods_in_field(48.0)), (n_a, n_union)
    return {"rows": rows, "lele": lele, "lam": src.wavelength_nm}


def xs24_draw(d, th):
    fig, ground = S.canvas(454)
    ax = S.place(fig, 34, 46, 336, 252)
    ax.set_ylim(0, 1.08)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    lo, hi = -24.0, 72.0
    S.style_axes(ax, th)
    for slot, r in enumerate(d["rows"], start=1):
        ax.plot(*between_samples(r["x"], r["p"], lo, hi), color=th.s(slot), zorder=3)
    ax.set_xlim(lo, hi)
    ax.set_xticks([-24, 0, 24, 48, 72])
    ax.set_xlabel("x (nm)")
    ax.set_ylabel("Relative intensity (clear field = 1)")
    ax.set_title("(a) 12 nm lines, tin plasma, σ 0.9")
    L = d["lele"]
    axb = S.place(fig, 436, 46, 336, 160)
    S.style_axes(axb, th)
    pair = ((th.s(2), "a", "mask A"), (th.s(4), "b", "mask B"))
    for color, key, name in pair:
        x, p = between_samples(L["x"], L[key], lo, hi)
        axb.plot(x, p, color=color, zorder=3)
        S.limit_line(axb, L["t_" + key], th, axis="y")
    axb.set_xlim(lo, hi)
    axb.set_ylim(0, 1.08)
    axb.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    axb.set_xticks([-24, 0, 24, 48, 72], [])
    axb.set_ylabel("Relative intensity, one EUV exposure per mask")
    axb.set_title("(b) Two 48 nm masks at NA 0.33")
    strip = S.place(fig, 436, 214, 336, 84)
    S.style_axes(strip, th, grid=None)
    strip.set_xlim(lo, hi)
    strip.set_ylim(84, 0)
    strip.set_yticks([])
    strip.spines["left"].set_visible(False)
    strip.set_xticks([-24, 0, 24, 48, 72])
    strip.set_xlabel("x (nm)")
    period = (L["x"][1] - L["x"][0]) * L["x"].size
    for k, (color, dark, name) in enumerate(((th.s(2), L["a"] < L["t_a"], "A"), (th.s(4), L["b"] < L["t_b"], "B"),
                                             (th.ink2, L["printed"], "both"))):
        for a, b in _printed(L["x"], dark):
            for shift in (0.0, period):
                strip.add_patch(plt.Rectangle((a + shift, 28 * k + 5), b - a, 18, facecolor=color, linewidth=0))
        strip.text(0, 28 * k + 14, name, transform=S._offset(strip, -8, 0, strip.get_yaxis_transform()), ha="right",
                   va="center_baseline", fontsize=S.SMALL_PT, color=th.ink2)
    S.table(ground, 350, [(0, "left", "Exposure"), (430, "right", "NA"), (560, "right", "Pitch (nm)"),
                          (S.COLUMN_PX, "right", "Contrast")],
            [({"color": th.s(slot)}, [name, na, f"{r['pitch']:g}", f"{r['c']:.2f}"]) for slot, (r, name, na) in
             enumerate(zip(d["rows"], ("EUV, single exposure", "EUV, one of two LELE masks", "High-NA EUV, single exposure"),
                           ("0.33", "0.33", "0.55")), start=1)], th)
    return fig


_site("site-euv-24nm-cross-sections", xs24_compute, xs24_draw,
      alt="Cross-sections of 12 nm lines at 13.5 nm: one NA 0.33 exposure of a 24 nm pitch is weak, one EUV "
          "LELE mask at 48 nm pitch is well modulated and one NA 0.55 exposure resolves 24 nm; beside them the "
          "two LELE masks thresholded at dose-to-size and their printed union at 24 nm pitch."
      ,
      caption="<strong>24 nm pitch: EUV single exposure, EUV LELE, or High-NA.</strong> (a) The 12 nm lines of the "
              "example above: NA 0.33 alone is weak at 24 nm, one LELE mask at 48 nm is "
              "well modulated, NA 0.55 resolves 24 nm; (b) the two LELE masks thresholded at dose-to-size (dashed) and "
              "their printed union. Thin mask, no resist, isotropic pupils (0.2·NA obscuration assumed), perfect "
              "overlay. <em>Model: Hopkins imaging ✅ · EUV projection optics 🔶 (obscuration assumed) · multiple "
              "patterning 🔶 (constant-threshold resist; no overlay cost).</em>",
      pages=("nodes/3nm-and-2nm.md",))
