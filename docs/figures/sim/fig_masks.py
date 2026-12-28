"""Mask and process figures: Bossung curves + ED window, MEEF, the v1 -> v2 L/S geometry fix,
the mask primitives with their exact spectra and commensurate vs incommensurate grids.

Captions follow the grammar of ``docs/figures/README.md`` (a ``<strong>`` lead, ≤ 3 sentences, an
``<em>Model: …</em>`` trailer whose labels resolve to capability-matrix rows through ``MASK_ROWS``).
"""

from __future__ import annotations

import warnings

import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, Rectangle

import style as S
from common import FigureSpec, native, register

#: Caption labels of this file → the exact capability-matrix rows they abbreviate.
MASK_ROWS = {
    "Hopkins imaging": "Hopkins imaging (factorized TCC/SOCS)",
    "exact thin-mask spectra": "Exact thin-mask spectrum",
    "commensurate grids": "Commensurate periodic grids",
    "mask model": "Mask model and types",
    "CD metrics": "CD / ILS / NILS / MEEF metrics",
    "MEEF metrics": "CD / ILS / NILS / MEEF metrics",
}
_EXTRA = {"model_rows": MASK_ROWS}

# ---------------------------------------------------------------------------
# 1. Bossung curves and the exposure-defocus window
# ---------------------------------------------------------------------------

PW_CD, PW_PITCH, PW_TOL = 65.0, 180.0, 10.0
PW_DOSE_OFFSETS = (-4.0, -2.0, 0.0, 2.0, 4.0)  # mJ/cm^2 around the computed dose-to-size


def pw_compute(fast: bool):
    huv = native()
    src = huv.SourceConfig.f2_laser(0.7)
    optics = huv.OpticsConfig(numerical_aperture=0.75)  # default 2 % flare
    mask = huv.MaskConfig.line_space(PW_CD, PW_PITCH)
    grid = mask.commensurate_grid(128, 1.0)
    sim = huv.BatchSimulator(src, optics, mask, grid=grid, max_kernels=30)
    doses = list(np.linspace(18.0, 36.0, 10 if fast else 37))
    focuses = list(np.arange(-300.0, 300.1, 25.0 if fast else 10.0))
    pw = sim.process_window(doses, focuses, cd_threshold=0.3, cd_target_nm=PW_CD, cd_tolerance_pct=PW_TOL)
    summary = pw.summary()
    dts = summary["dose_to_size_mj_cm2"]
    fine = np.arange(-300.0, 300.1, 2.5)
    bossung = {}
    for off in PW_DOSE_OFFSETS:
        dose = dts + off
        bossung[dose] = np.array([np.nan if (c := pw.cd_at(dose, float(z))) is None else c for z in fine])
    dof, el = pw.el_vs_dof(101)
    return {
        "focus": np.array(focuses),
        "fine_focus": fine,
        "bossung": bossung,
        "dose_limits": [None if lim is None else tuple(lim) for lim in pw.dose_limits],
        "summary": summary,
        "max_area": pw.max_area_rectangle(),
        "el_dof": (np.asarray(dof), np.asarray(el)),
    }


def pw_draw(d, th: S.Theme):
    fig, _ground = S.canvas(334)
    s = d["summary"]
    boxes = ((s["dof_at_5pct_el"], th.s(2)), (d["max_area"], th.s(3)))
    # (a) Bossung curves: ordered doses -> the ordinal one-hue ramp, each named at its vertex
    ax = S.place(fig, 34, 46, 236, 240)
    S.style_axes(ax, th)
    ax.axhspan(PW_CD * (1 - PW_TOL / 100), PW_CD * (1 + PW_TOL / 100), color=th.band, zorder=0, lw=0)
    for col, (dose, y) in zip(S.ordinal(th, len(d["bossung"])), sorted(d["bossung"].items())):
        ax.plot(d["fine_focus"], y, color=col, zorder=3)
        S.note(ax, (0, float(np.interp(0.0, d["fine_focus"], y))), f"{dose:.1f}", th, 0, 3)
    S.note(ax, (219, PW_CD), f"±{PW_TOL:.0f} %", th, path_effects=[])
    ax.set_xlim(-300, 300)
    ax.set_ylim(30, 100)
    ax.set_xticks([-300, -150, 0, 150, 300])
    ax.set_yticks([40, 60, 80, 100])
    ax.set_xlabel("Focus (nm)")
    ax.set_ylabel("Printed line (nm), by dose in mJ/cm²")
    ax.set_title("(a) Bossung curves")
    # (b) process window in focus-dose space
    ax2 = S.place(fig, 316, 46, 236, 240)
    S.style_axes(ax2, th)
    z = d["focus"]
    lo, hi = (np.array([np.nan if lim is None else lim[k] for lim in d["dose_limits"]]) for k in (0, 1))
    ax2.fill_between(z, lo, hi, color=th.s(1), alpha=0.18, lw=0, zorder=1)
    for edge in (lo, hi):
        ax2.plot(z, edge, color=th.s(1), zorder=2)
    for box, color in boxes:
        ax2.add_patch(Rectangle((box["focus_min_nm"], box["dose_min_mj_cm2"]), box["dof_nm"],
                                box["dose_max_mj_cm2"] - box["dose_min_mj_cm2"], fill=False,
                                edgecolor=color, linewidth=S.LINE_PT, zorder=4))
        size = f"{box['dof_nm']:.0f} nm × {box['exposure_latitude_pct']:.2g} %"
        S.note(ax2, (box["focus_max_nm"], box["dose_max_mj_cm2"]), size, th, 6, 1, va="center")
    ax2.set_xlim(-300, 300)
    ax2.set_ylim(17, 24)
    ax2.set_xticks([-300, -150, 0, 150, 300])
    ax2.set_yticks([18, 20, 22, 24])
    ax2.set_xlabel("Focus (nm)")
    ax2.set_ylabel("Dose (mJ/cm²)")
    ax2.set_title("(b) Process window")
    # (c) EL vs DOF
    ax3 = S.place(fig, 598, 46, 176, 240)
    S.style_axes(ax3, th)
    dof, el = d["el_dof"]
    reach = el > 1e-9
    reach[np.argmin(reach)] = True  # up to and including the depth at which no latitude is left
    ax3.plot(dof[reach], el[reach], color=th.s(1), zorder=3)
    for box, color in boxes:
        S.dot(ax3, [box["dof_nm"]], [box["exposure_latitude_pct"]], color, th, zorder=5)
    ax3.set_xlim(0, 320)
    ax3.set_ylim(0, 12)
    ax3.set_xticks([0, 100, 200, 300])
    ax3.set_yticks([0, 5, 10])
    ax3.set_xlabel("Depth of focus (nm)")
    ax3.set_ylabel("Exposure latitude (%)")
    ax3.set_title("(c) The trade-off")
    return fig


register(FigureSpec(
    name="masks-process-window",
    group="masks",
    compute=pw_compute,
    draw=pw_draw,
    alt="Three panels for 65 nm lines on a 180 nm pitch: Bossung curves of printed CD versus focus for five "
        "doses; the focus-dose window where the CD stays within ten percent, with the 5 percent "
        "exposure-latitude and maximum-area rectangles; and exposure latitude versus depth of focus.",
    caption="<strong>65 nm lines on a 180 nm pitch: Bossung curves, the process window they bound, and EL against "
            "DOF.</strong> F<sub>2</sub> 157.63 nm, NA 0.75, σ 0.7, 2 % flare, from "
            "<code>BatchSimulator.process_window</code>: printed CD per (dose, focus) with a constant-threshold resist "
            "(shaded: ±10 %); the window shows the continuous dose limits, the deepest box at 5 % exposure latitude "
            "and the box of largest area, both marked again in (c). <em>Model: process window / ED analysis 🔶 "
            "(constant threshold; no resist blur, diffusion or development; CD on the y = 0 cut).</em>",
    pages=("metrics-and-process-window.md", "python-api.md"),
    hero_on=("metrics-and-process-window.md",),
    extra=_EXTRA,
))


# ---------------------------------------------------------------------------
# 2. MEEF: wafer CD vs mask CD at three pitches
# ---------------------------------------------------------------------------

MEEF_PITCHES = (180.0, 240.0, 360.0)


def _cd(huv, src, optics, cd_mask, pitch, threshold):
    mask = huv.MaskConfig.line_space(cd_mask, pitch)
    grid = mask.commensurate_grid(128, 1.0)
    img = huv.SimulationEngine(src, optics, mask, grid=grid, max_kernels=30).compute_aerial_image(0.0)
    return img.cd(threshold, "dark")


def meef_compute(fast: bool):
    huv = native()
    src = huv.SourceConfig.f2_laser(0.7)
    optics = huv.OpticsConfig(numerical_aperture=0.75)
    out = {}
    for pitch in MEEF_PITCHES:
        nominal = pitch / 2
        lo, hi = 0.05, 0.95  # bisection on the threshold that sizes the nominal line (dose-to-size)
        for _ in range(50):
            t = 0.5 * (lo + hi)
            cd = _cd(huv, src, optics, nominal, pitch, t)
            if cd is None or cd > nominal:
                hi = t
            else:
                lo = t
        t = 0.5 * (lo + hi)
        mask_cds = np.arange(nominal - 25.0, nominal + 25.01, 5.0 if fast else 1.0)
        wafer = np.array([np.nan if (c := _cd(huv, src, optics, m, pitch, t)) is None else c for m in mask_cds])
        out[pitch] = {"threshold": t, "mask": mask_cds, "wafer": wafer}
    return out


def meef_draw(d, th: S.Theme):
    fig, ground = S.canvas(452)
    ax1, ax2 = S.place(fig, 34, 46, 290, 240), S.place(fig, 424, 46, 290, 240)
    ends, rows = ([], []), []
    for slot, pitch in enumerate(MEEF_PITCHES, start=1):
        e = d[pitch]
        bias = e["mask"] - pitch / 2
        meef = np.gradient(e["wafer"], e["mask"])
        for ax, y, end in zip((ax1, ax2), (e["wafer"] - pitch / 2, meef), ends):
            ax.plot(bias, y, color=th.s(slot), zorder=3)
            last = np.flatnonzero(np.isfinite(y))[-1]  # at 180 nm the space closes before +25 nm
            end.append((float(bias[last]), float(y[last]), f"{pitch:.0f} nm"))
        m0 = float(np.interp(0.0, bias, meef))
        S.dot(ax2, [0.0], [m0], th.s(slot), th, zorder=5)
        rows.append((dict(color=th.s(slot)), [f"{pitch:.0f} nm", f"{pitch / 2 * 0.75 / 157.63:.2f}", f"{m0:.2f}"]))
    ax1.plot([-25, 25], [-25, 25], color=th.ink2, linewidth=S.HAIR_PT * 1.3, linestyle=(0, (4, 3)), zorder=2)
    ax2.axhline(1.0, color=th.ink2, linewidth=S.HAIR_PT * 1.3, linestyle=(0, (4, 3)), zorder=2)
    for ax in (ax1, ax2):
        S.style_axes(ax, th)
        ax.set_xlim(-25, 25)
        ax.set_xticks([-20, -10, 0, 10, 20])
        ax.set_xlabel("Bias of the mask line, wafer scale (nm)")
    ax1.set_ylim(-50, 90)
    ax1.set_yticks([-40, 0, 40, 80])
    ax1.set_ylabel("Change of the printed line (nm)")
    ax1.set_title("(a) Printed width")
    ax2.set_ylim(0, 4)
    ax2.set_yticks([0, 1, 2, 3, 4])
    ax2.set_ylabel("Printed change per mask change")
    ax2.set_title("(b) Its slope, the MEEF")
    # the 180 nm curve leaves (b) through the top: its name stands there
    e = d[180.0]
    out = float(np.interp(4.0, np.gradient(e["wafer"], e["mask"])[25:], e["mask"][25:] - 90.0))
    S.end_labels(ax1, ends[0], th)
    S.end_labels(ax2, ends[1][1:], th)
    S.note(ax2, (out, 4.0), "180 nm", th, 8, -8)
    columns = [(34, "left", "Pitch of 1:1 lines"), (300, "right", "k₁"), (560, "right", "MEEF at the nominal width")]
    S.table(ground, 350, columns, rows, th)
    return fig


register(FigureSpec(
    name="masks-meef",
    group="masks",
    compute=meef_compute,
    draw=meef_draw,
    alt="Two charts for 1:1 lines at pitches 180, 240 and 360 nm: printed CD change versus mask bias against "
        "the MEEF = 1 diagonal, and the mask error enhancement factor, which is about 1 at the larger pitches "
        "and well above 1 at 180 nm.",
    caption="<strong>Mask error enhancement grows as k<sub>1</sub> falls.</strong> At each pitch the threshold is set "
            "so the nominal line prints on size, then only the mask line is biased. At a MEEF "
            "(dCD<sub>wafer</sub>/dCD<sub>mask</sub>) of 1, dashed, the wafer follows the mask; at 180 nm pitch it "
            "rises well above. F<sub>2</sub> 157.63 nm, NA 0.75, σ 0.7, 2 % flare. <em>Model: exact thin-mask spectra ✅ "
            "· Hopkins imaging ✅ · MEEF metrics ✅ · process window / ED analysis 🔶 (constant-threshold resist).</em>",
    pages=("metrics-and-process-window.md",),
    extra=_EXTRA,
))


# ---------------------------------------------------------------------------
# 3. What was fixed: the v1 L/S geometry vs the v2 periodic unit cell
# ---------------------------------------------------------------------------

GEO_CD, GEO_PITCH, GEO_FIELD = 65.0, 180.0, 256.0  # v1 simulate_line_space default: 256 px x 1 nm


def _v1_line_space_profile(cd: float, pitch: float, field: float, n: int) -> np.ndarray:
    """Re-implementation of v1 ``Mask::line_space`` + ``rasterize`` on one row.

    v1 painted nine ABSORBER rectangles of width ``pitch - cd`` centred on x = k*pitch
    (k = -4..4) on a clear background, sampled at pixel centres (no antialiasing), on
    whatever field the grid had; the FFT then repeats that field periodically.
    """
    pixel = field / n
    x = -field / 2 + (np.arange(n) + 0.5) * pixel
    t = np.ones(n)
    width = pitch - cd
    for k in range(-4, 5):
        t[(x >= k * pitch - width / 2) & (x <= k * pitch + width / 2)] = 0.0
    return t


def geometry_compute(fast: bool):
    huv = native()
    n_v1 = 256
    v1 = _v1_line_space_profile(GEO_CD, GEO_PITCH, GEO_FIELD, n_v1)
    mask = huv.MaskConfig.line_space(GEO_CD, GEO_PITCH)
    grid = mask.commensurate_grid(1024, 0.2)  # fine pixels: antialiased edge pixels stay invisible at this scale
    v2 = np.real(mask.rasterize(grid))[0]
    return {"v1": v1, "v1_pixel": GEO_FIELD / n_v1, "v2": v2, "v2_pixel": grid.pixel_nm,
            "v2_field": grid.size * grid.pixel_nm}


def _periodic_steps(profile, pixel, field, x_lo, x_hi):
    """Pixel-step outline of a periodically repeated 1-D raster over [x_lo, x_hi]."""
    n = len(profile)
    k0 = int(np.floor((x_lo + field / 2) / field)) - 1
    k1 = int(np.ceil((x_hi + field / 2) / field)) + 1
    xs, ys = [], []
    for k in range(k0, k1 + 1):
        x0 = -field / 2 + k * field
        xs.append(x0 + np.arange(n) * pixel)
        ys.append(profile)
    xs = np.concatenate(xs)
    ys = np.concatenate(ys)
    return np.append(xs, xs[-1] + pixel), np.append(ys, ys[-1])


def geometry_draw(d, th: S.Theme):
    x_lo, x_hi = -400.0, 400.0
    fig, ground = S.canvas(316)
    rows = (("Intended", None, ()), ("v1: the 256 nm field repeats", "v1", ((0.0, "115 nm"), (128.0, "12 nm"))),
            ("v2: the 180 nm cell repeats", "v2", ((0.0, "65 nm"),)))
    S.key_row(ground, 502, 14, [S.swatch(th.muted, th, "box"), S.swatch(th.ink, th, "dash")],
              ["absorber", "edge of the simulated field"], columnspacing=1.4)
    for k, (title, key, widths) in enumerate(rows):
        y0 = 30 + 88 * k
        S.heading(ground, 34, y0 - 12, title, th)
        ax = S.place(fig, 34, y0, 734, 44)
        S.bare(ax)
        ax.set_xlim(x_lo, x_hi)
        ax.set_ylim(0, 1)
        ax.axhspan(0, 1, color=th.band, lw=0, zorder=0)
        if key is None:
            for line in range(-3, 4):
                ax.add_patch(Rectangle((line * GEO_PITCH - GEO_CD / 2, 0), GEO_CD, 1, facecolor=th.muted, linewidth=0))
            widths = ((0.0, "65 nm"),)
        else:
            field = GEO_FIELD if key == "v1" else d["v2_field"]
            xs, ys = _periodic_steps(d[key], d[f"{key}_pixel"], field, x_lo, x_hi)
            ax.fill_between(xs, 0, 1 - ys, step="post", color=th.muted, lw=0)
            for cell in range(-3, 4):  # field (FFT period) boundaries
                xb = -field / 2 + cell * field
                if x_lo < xb < x_hi:
                    ax.axvline(xb, color=th.ink, linewidth=S.HAIR_PT * 1.3, linestyle=(0, (4, 3)))
        for x, width in widths:
            narrow = width == "12 nm"
            S.note(ax, (x, 0.5), width, th, 12 if narrow else 0, color=th.ink if narrow else th.surface, fontweight="semibold",
                   path_effects=[])
    ax.spines["bottom"].set_visible(True)
    ax.spines["bottom"].set_color(th.axis)
    ax.set_xticks([-400, -200, 0, 200, 400])
    ax.set_xlabel("x (nm)")
    return fig


register(FigureSpec(
    name="masks-ls-geometry-fix",
    group="masks",
    compute=geometry_compute,
    draw=geometry_draw,
    alt="Three mask transmission strips for 65 nm lines on a 180 nm pitch: the intended pattern; the v1 raster "
        "with 115 nm absorbers repeating every 256 nm and a thin sliver at the field seam; and the v2 raster "
        "that repeats the 180 nm unit cell exactly.",
    caption="<strong>v1 repeated the field, not the pitch; v2 repeats the 180 nm unit cell.</strong> Top, the "
            "intended 65 nm lines on a 180 nm pitch; middle, v1's <code>line_space(65, 180)</code> on the old 256 nm "
            "default field, re-drawn from the v1 source and not simulated: a 115 nm absorber (the space width) and a "
            "12 nm sliver at the seam; bottom, v2's one-cell commensurate raster (antialiased; imaging uses the exact "
            "analytic spectrum). <em>Model: exact thin-mask spectra ✅ · mask model 🔶 (Kirchhoff thin mask).</em>",
    pages=("masks.md",),
    extra=_EXTRA,
))


# ---------------------------------------------------------------------------
# 4. Mask primitives and their exact spectra (the canonical F2 / NA 0.75 / σ 0.7 scene)
# ---------------------------------------------------------------------------

PRIM_LAMBDA, PRIM_NA, PRIM_SIGMA = 157.63, 0.75, 0.7
PRIM_N, PRIM_TARGET = 256, 1.5  # 256 px, pixel ≥ 1.5 nm -> two 180 nm periods (1.40625 nm, 360 nm field)
SERIF_N = 1024  # the non-periodic serif line sits on a 1440 nm field so its spectrum has 0.69 cycles/µm bins
SERIF_VIEW = 180.0  # the raster panels show ±180 nm of it
SERIF_LINE = (0.0, 0.0, 65.0, 260.0)  # centre x, y, width, height (nm)
SERIF_HEADS = [[(-52.0, 100.0), (52.0, 100.0), (52.0, 134.0), (-52.0, 134.0)],
               [(-52.0, -134.0), (52.0, -134.0), (52.0, -100.0), (-52.0, -100.0)]]


def _spectrum_1d(spec, n):
    """|S(m)| / N² along f_x at f_y = 0 for bins m = -n … n (fft2 layout: row 0 is f_y = 0)."""
    size = spec.shape[1]
    row = np.abs(spec[0]) / float(size) ** 2
    m = np.arange(-n, n + 1)
    return m, row[np.mod(m, size)]


def primitives_compute(fast: bool):
    huv = native()
    out = {"lambda": PRIM_LAMBDA, "na": PRIM_NA, "sigma": PRIM_SIGMA, "panels": {}}
    # (a) the canonical grating on a two-period commensurate field
    ls = huv.MaskConfig.line_space(65.0, 180.0)
    grid = ls.commensurate_grid(PRIM_N, PRIM_TARGET)
    assert grid.is_commensurate_with(180.0) and round(grid.periods_in_field(180.0)) == 2, grid
    field = grid.field_size_nm()
    pixel = grid.pixel_nm
    out["field"] = field
    out["pixel"] = pixel
    t_ls = np.abs(ls.rasterize(grid))
    s_ls = ls.spectrum(grid)
    out["panels"]["ls"] = {"t": t_ls, "method": ls.spectrum_method(grid), "title": "line_space(65, 180)"}
    # physical asserts: the two-period field holds the grating orders at even bins only, and the DC term
    # is the clear-field fraction; the analytic spectrum makes the off-harmonic bins exactly zero.
    n2 = float(grid.size) ** 2
    dc = abs(s_ls[0, 0]) / n2
    assert abs(dc - (1.0 - 65.0 / 180.0)) < 1e-9, dc
    odd = np.abs(s_ls[0, 1::2])
    assert odd.max() == 0.0, f"off-harmonic orders are not exactly zero: max {odd.max():.3e}"
    assert np.abs(s_ls[0, 2]) > 0.1 * n2, "first grating order missing at bin 2"
    out["ls_spectrum"] = _spectrum_1d(s_ls, 12)
    # (b) a contact-hole array (dark field) on the same field
    ch = huv.MaskConfig.contact_hole(90.0, 180.0)
    gch = ch.commensurate_grid(PRIM_N, PRIM_TARGET)
    assert abs(gch.pixel_nm - pixel) < 1e-12
    out["panels"]["contacts"] = {"t": np.abs(ch.rasterize(gch)), "method": ch.spectrum_method(gch),
                                 "title": "contact_hole(90, 180)"}
    # (c) a line with hammerhead serifs: a Rect and two overlapping Polygons, painted in order
    gfree = huv.GridConfig(SERIF_N, pixel)  # a wide non-periodic field: fine bins in the 2-D spectrum
    out["serif_field"] = gfree.field_size_nm()
    features = [{"type": "rect", "x": SERIF_LINE[0], "y": SERIF_LINE[1], "w": SERIF_LINE[2], "h": SERIF_LINE[3]}]
    features += [{"type": "polygon", "vertices": v} for v in SERIF_HEADS]
    serif = huv.MaskConfig.from_features(features)
    t_serif = serif.rasterize(gfree)
    s_serif = serif.spectrum(gfree)
    out["panels"]["serif"] = {"t": np.abs(t_serif), "method": serif.spectrum_method(gfree),
                              "title": "Rect + Polygon serifs"}
    # (d, e) the same geometry as an attenuated PSM: amplitude √T and the 180° phase of the absorber
    att = huv.MaskConfig.from_features(features, mask_type="att_psm", transmission=0.06, phase_deg=180.0)
    t_att = att.rasterize(gfree)
    amp, phase = np.abs(t_att), np.degrees(np.angle(t_att))
    inside = amp < 0.5
    assert np.allclose(amp[inside], np.sqrt(0.06), atol=1e-12), "AttPSM absorber amplitude is not sqrt(T)"
    assert np.allclose(np.abs(phase[inside]), 180.0, atol=1e-9), "AttPSM absorber phase is not 180°"
    out["panels"]["att_amp"] = {"t": amp, "method": att.spectrum_method(gfree), "title": "AttPSM |t| (T = 6 %)"}
    out["panels"]["att_phase"] = {"t": phase, "method": att.spectrum_method(gfree), "title": "AttPSM arg t (°)"}
    # (g) the serif pattern's 2-D spectrum with the pupil circles
    f = np.fft.fftshift(np.fft.fftfreq(gfree.size, d=pixel)) * 1000.0  # cycles per µm
    out["serif_spectrum"] = {"f": f, "s": np.fft.fftshift(np.abs(s_serif)) / float(gfree.size) ** 2}
    out["f_na"] = PRIM_NA / PRIM_LAMBDA * 1000.0
    out["f_support"] = (1 + PRIM_SIGMA) * PRIM_NA / PRIM_LAMBDA * 1000.0
    return out


def primitives_draw(d, th: S.Theme):
    fig, ground = S.canvas(560)
    cmap = S.field_cmap()
    size, step = 126, 154
    # (a)-(e): five rasters on one scale of ±180 nm
    heads = {"ls": ("(a) Grating", "line_space(65, 180)"), "contacts": ("(b) Contact holes", "contact_hole(90, 180)"),
             "serif": ("(c) Serifs", "rectangle and polygons"), "att_amp": ("(d) AttPSM, |t|", "the same shape, T = 6 %"),
             "att_phase": ("(e) Its phase", "the same shape")}
    for k, (key, (title, source)) in enumerate(heads.items()):
        p = d["panels"][key]
        x0 = 34 + step * k
        ax = S.place(fig, x0, 46, size, size)
        half = (d["field"] if key in ("ls", "contacts") else d["serif_field"]) / 2
        phase = key == "att_phase"
        ax.imshow(p["t"], origin="lower", extent=[-half, half, -half, half], cmap=S.diverging_cmap(th) if phase else cmap,
                  vmin=-180 if phase else 0, vmax=180 if phase else 1, interpolation="nearest")
        ax.set_xlim(-SERIF_VIEW, SERIF_VIEW)
        ax.set_ylim(-SERIF_VIEW, SERIF_VIEW)
        S.image_axes(ax, th)
        ax.set_xticks([-100, 0, 100])
        ax.set_yticks([-100, 0, 100])
        S.heading(ground, x0, 18, title, th)
        ground.text(x0, 37, source, fontsize=S.SMALL_PT, color=th.ink2)
        ground.text(x0, 222, f"{p['method']} spectrum", fontsize=S.SMALL_PT, color=th.ink2)
        ax.set_xlabel("x (nm)", labelpad=2)
        ax.tick_params(labelleft=False)
        if key == "att_amp":
            ax.text(62, 0, "0.24", ha="left", va="center", fontsize=S.SMALL_PT, color="#0b0b0b")
        elif phase:
            ax.text(62, 0, "180°", ha="left", va="center", fontsize=S.SMALL_PT, color=th.ink)
    # (f) the grating's exact spectrum on the two-period field
    axf = S.place(fig, 34, 308, 460, 204)
    S.style_axes(axf, th)
    m, s = d["ls_spectrum"]
    nonzero = s > 0
    floor = 1e-4
    axf.set_yscale("log")
    axf.set_ylim(floor, 4)
    axf.set_yticks([1e-4, 1e-3, 1e-2, 1e-1, 1], ["$10^{-4}$", "$10^{-3}$", "$10^{-2}$", "$10^{-1}$", "1"])
    axf.minorticks_off()
    axf.vlines(m[nonzero], floor, s[nonzero], color=th.s(1), linewidth=S.LINE_PT, zorder=3)
    S.dot(axf, m[nonzero], s[nonzero], th.s(1), th, 7.0, zorder=4)
    S.dot(axf, m[~nonzero], np.full((~nonzero).sum(), floor), th.s(2), th, 7.0, zorder=4, filled=False)
    bins_per_um = d["field"] / 1000.0  # bin m ↔ m / field cycles per nm
    for f_, name, side in ((d["f_na"], "NA/λ", "left"), (d["f_support"], "(1 + σ) NA/λ", "right")):
        S.limit_line(axf, f_ * bins_per_um, th, name, where=0.99, side=side)
        S.limit_line(axf, -f_ * bins_per_um, th)
    S.key_row(ground, 390, 293, [S.swatch(th.s(2), th, "o", filled=False, size_px=7.0)], ["exactly 0"])
    axf.set_xlim(-12.6, 12.6)
    axf.set_xticks(range(-12, 13, 4))
    axf.set_xlabel(f"Frequency in steps of 1/{d['field']:.0f} nm")
    axf.set_ylabel("|S| (clear field = 1)")
    axf.set_title("(f) Spectrum of the grating")
    # (g) the serif pattern's 2-D spectrum and the pupil circles
    axg = S.place(fig, 548, 308, 178, 204)
    sp = d["serif_spectrum"]
    f = sp["f"]
    lim = 1.7 * d["f_support"]
    im = axg.imshow(np.log10(np.maximum(sp["s"], 1e-7)), origin="lower", extent=[f[0], f[-1], f[0], f[-1]], cmap=cmap,
                    vmin=-6, vmax=0, interpolation="nearest", aspect="auto")
    for r, name in ((d["f_na"], "NA/λ"), (d["f_support"], "(1 + σ) NA/λ")):
        axg.add_patch(Circle((0, 0), r, fill=False, edgecolor="#ffffff", linewidth=S.HAIR_PT * 1.3,
                             linestyle=(0, (4, 3))))
        S.note(axg, (0, r), name, th, 0, 4, color="#ffffff", path_effects=[])
    axg.set_xlim(-lim, lim)
    axg.set_ylim(-lim * 204 / 178, lim * 204 / 178)
    axg.set_xticks([-10, 0, 10])
    axg.set_yticks([-10, 0, 10])
    S.image_axes(axg, th)
    axg.set_xlabel("f$_x$ (cycles/µm)")
    axg.set_ylabel("f$_y$")
    axg.set_title("(g) Serif spectrum")
    bar = S.colorbar(fig, im, axg, th, "|S|", ticks=[-6, -4, -2, 0])
    bar.set_ticklabels(["$10^{-6}$", "$10^{-4}$", "$10^{-2}$", "1"])
    return fig


register(FigureSpec(
    name="masks-primitives-spectra",
    group="masks",
    compute=primitives_compute,
    draw=primitives_draw,
    alt="Top: rasterized transmittance of a 65/180 nm grating, a 90 nm contact array, a serif line, and the "
        "same line as an attenuated PSM (amplitude 0.24, phase 180 degrees). Bottom: the grating's spectrum "
        "with exactly zero off-harmonic orders, and the serif pattern's 2D spectrum inside the pupil circles.",
    caption="<strong>Gratings and contact arrays have exact spectra; the grating's off-harmonic orders are exactly "
            "zero.</strong> Top, masks from <code>MaskConfig.rasterize</code>; (d, e) show the serifed line as an "
            "attenuated PSM. Its polygons overlap the rectangle, so (c–e) use the raster spectrum. Below, the grating's "
            "first orders lie outside NA/λ, inside the (1+σ)NA/λ support at 157.63 nm, NA 0.75, σ 0.7: only "
            "off-axis source points image them. <em>Model: "
            "exact thin-mask spectra ✅ · antialiased rasterization ✅ · mask model 🔶 (Kirchhoff thin mask; "
            "alternating-PSM phase regions not modelled).</em>",
    pages=("masks.md", "python-api.md"),
    extra=_EXTRA,
))


# ---------------------------------------------------------------------------
# 5. Commensurate versus incommensurate grids on the canonical run
# ---------------------------------------------------------------------------


def _run_grid(huv, src, opt, mask, grid):
    """Raster row, spectrum row, aerial cut and metrics of ``mask`` on ``grid``; the engine's warnings are kept."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        eng = huv.SimulationEngine(src, opt, mask, grid=grid)
        img = eng.compute_aerial_image(0.0)
    x, prof = np.asarray(img.x_nm), np.asarray(img.intensity)[img.shape[0] // 2]
    t = np.abs(mask.rasterize(grid))[0]
    s = np.abs(mask.spectrum(grid))[0] / float(grid.size) ** 2
    return {
        "pixel": grid.pixel_nm, "field": grid.field_size_nm(), "periods": grid.periods_in_field(180.0),
        "commensurate": grid.is_commensurate_with(180.0),
        "t": t, "s": s, "f": np.fft.fftfreq(grid.size, d=grid.pixel_nm) * 1000.0,
        "x": x, "i": prof, "contrast": img.image_contrast(), "cd": img.cd(0.3), "nils": img.nils_periodic(0.3),
        "warnings": [str(w.message) for w in caught if issubclass(w.category, UserWarning)],
    }


def commensurate_compute(fast: bool):
    huv = native()
    src = huv.SourceConfig.f2_laser(0.7)
    opt = huv.OpticsConfig(numerical_aperture=0.75)
    mask = huv.MaskConfig.line_space(65.0, 180.0)
    inc = _run_grid(huv, src, opt, mask, huv.GridConfig(256, 1.0))
    com = _run_grid(huv, src, opt, mask, mask.commensurate_grid(256, 1.0))
    # behavioural asserts: the engine warns on the incommensurate field and is silent on the commensurate one;
    # the commensurate field holds a whole number of periods, the default field does not.
    assert any("incommensurate" in w for w in inc["warnings"]), inc["warnings"]
    assert not com["warnings"], com["warnings"]
    assert not inc["commensurate"] and abs(inc["periods"] - round(inc["periods"])) > 0.1
    assert com["commensurate"] and round(com["periods"]) == 1
    # the truncated grating leaks into every FFT bin; the commensurate one has orders at multiples of 1/180 nm only
    inc_bins = int((inc["s"] > 1e-6).sum())
    assert inc_bins > 0.9 * inc["s"].size, inc_bins
    assert com["cd"] is not None and inc["cd"] is not None
    return {"inc": inc, "com": com, "f_na": PRIM_NA / PRIM_LAMBDA * 1000.0,
            "f_support": (1 + PRIM_SIGMA) * PRIM_NA / PRIM_LAMBDA * 1000.0}


def _tile_periodic(x, y, field, reps=(-1, 0, 1)):
    xs = np.concatenate([x + k * field for k in reps])
    ys = np.concatenate([y for _ in reps])
    return xs, ys


def commensurate_draw(d, th: S.Theme):
    fig, ground = S.canvas(542)
    x_lo, x_hi = -312.0, 312.0  # both windows end in clear regions of every tiled field
    cols = (("inc", f"(a) A 256 nm field, {d['inc']['periods']:.2f} periods"), ("com", "(b) A 180 nm field, one period"))
    for j, (key, title) in enumerate(cols):
        r = d[key]
        field, x0 = r["field"], 34 + 402 * j
        S.heading(ground, x0, 18, title, th)
        ground.text(x0, 37, f"contrast {r['contrast']:.3f}, NILS {r['nils']:.2f}, printed line {r['cd']:.1f} nm",
                    fontsize=S.SMALL_PT, color=th.ink2)
        # the raster, repeated as the FFT sees it, over the image it makes
        ax = S.place(fig, x0, 50, 338, 14)
        S.bare(ax)
        ax.imshow(np.tile(r["t"], (1, 5)), extent=[-2.5 * field, 2.5 * field, 0, 1], aspect="auto", vmin=0, vmax=1,
                  cmap=LinearSegmentedColormap.from_list("huv_mask", [th.muted, th.band]), interpolation="nearest")
        ax.set_xlim(x_lo, x_hi)
        ax.set_ylim(0, 1)
        ax2 = S.place(fig, x0, 86, 338, 176)
        S.style_axes(ax2, th)
        xs, ys = _tile_periodic(r["x"], r["i"], field, reps=(-2, -1, 0, 1, 2))
        o = np.argsort(xs)
        ax2.plot(xs[o], ys[o], color=th.s(1), zorder=3)
        S.limit_line(ax2, 0.3, th, axis="y")
        for k in range(-3, 4):
            xb = -field / 2 + k * field
            if x_lo < xb < x_hi:
                for a in (ax, ax2):
                    a.axvline(xb, color=th.s(2), linewidth=S.HAIR_PT * 1.3, zorder=2)
        ax2.set_xlim(x_lo, x_hi)
        ax2.set_ylim(0, 1.1)
        ax2.set_yticks([0, 0.5, 1.0])
        ax2.set_xticks([-300, -150, 0, 150, 300])
        ax2.set_xlabel("x (nm)")
        S.note(ax2, (field / 2, 0), "field edge", th, 6, 6)
        ground.text(x0, 79, "Relative intensity (clear field = 1)", fontsize=S.SMALL_PT, color=th.ink2)
        # its spectrum, with triangles where the orders of the endless grating belong
        ax3 = S.place(fig, x0, 354, 338, 140)
        S.style_axes(ax3, th)
        ax3.set_yscale("log")
        floor = 1e-5
        f, s = r["f"], r["s"]
        sel = s > floor
        ax3.vlines(f[sel], floor, s[sel], color=th.s(1), linewidth=S.LINE_PT * 0.8, zorder=3)
        S.dot(ax3, f[sel & (np.abs(f) <= 14)], s[sel & (np.abs(f) <= 14)], th.s(1), th, 5.0, zorder=4)
        for f_, name, side in ((d["f_na"], "NA/λ", "left"), (d["f_support"], "(1 + σ) NA/λ", "right")):
            S.limit_line(ax3, f_, th, name, where=0.99, side=side)
            S.limit_line(ax3, -f_, th)
        S.pointers(ax3, [q * 1000 / 180.0 for q in (-2, -1, 1, 2)], [th.ink] * 4, th)
        ax3.set_xlim(-14, 14)
        ax3.set_ylim(floor, 8)
        ax3.set_yticks([1e-4, 1e-2, 1], ["$10^{-4}$", "$10^{-2}$", "1"])
        ax3.minorticks_off()
        ax3.set_xlabel("Spatial frequency (cycles/µm)")
        ax3.set_ylabel("|S| (clear field = 1)")
        ax3.set_title(f"Spectrum: the orders fall {'between' if key == 'inc' else 'on'} the bins")
    return fig


register(FigureSpec(
    name="masks-commensurate",
    group="masks",
    compute=commensurate_compute,
    draw=commensurate_draw,
    alt="Two columns for 65 nm lines on a 180 nm pitch: on a 256 nm field at 1 nm the FFT cuts the grating at "
        "1.42 periods, the spectrum leaks into every bin and the image has the wrong period and contrast; on "
        "the commensurate 0.703 nm pixel only the harmonics remain and the contrast is 0.454.",
    caption="<strong>Whole periods give clean harmonics; a truncated field leaks into every bin.</strong> The canonical "
            "grating, 65 nm lines on a 180 nm pitch: cut at 1.42 periods, it images with the wrong period and contrast; "
            "<code>commensurate_grid(256, 1.0)</code> picks a field of one period. Triangles mark the grating's own "
            "orders. The engine warns about the left-hand case; the <code>simulate_*</code> functions and the CLI avoid it by "
            "default. <em>Model: "
            "commensurate grids ✅ · exact thin-mask spectra ✅ · Hopkins imaging ✅.</em>",
    pages=("masks.md",),
    extra=_EXTRA,
))
