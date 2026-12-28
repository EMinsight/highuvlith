"""Imaging-physics figures: resolution, defocus model, polarization, immersion, comb imaging.

All numbers come from ``highuvlith._native`` (scalar/vector Hopkins-SOCS engine,
exact per-source-point defocus, per-wavelength TCC).
"""

from __future__ import annotations

import numpy as np

import style as S
from common import FINE, FigureSpec, between_samples, native, register

F2_NM = 157.63
ARF_NM = 193.368


def _ls_contrast(huv, source, optics, pitch, *, cd=None, focus=0.0, pixel=1.0, size=128, **engine_kw):
    """Contrast of a line/space grating (dark lines of width cd, default pitch/2), one point of a sweep."""
    mask = huv.MaskConfig.line_space(pitch / 2 if cd is None else cd, pitch)
    grid = mask.commensurate_grid(size, pixel)
    eng = huv.SimulationEngine(source, optics, mask, grid=grid, **{**FINE, **engine_kw})
    return eng.compute_aerial_image(focus).image_contrast()


# ---------------------------------------------------------------------------
# 1. Resolution vs pitch (partial coherence extends the cutoff)
# ---------------------------------------------------------------------------

RES_NA = 0.75
RES_SIGMAS = (None, 0.4, 0.8)  # None = one coherent source point


def res_compute(fast: bool):
    huv = native()
    optics = huv.OpticsConfig(numerical_aperture=RES_NA, flare_fraction=0.0)
    pitches = np.arange(100.0, 330.1, 6.0 if fast else 2.0)
    curves = {}
    for sigma in RES_SIGMAS:
        src = huv.SourceConfig.f2_laser(0.7 if sigma is None else sigma)
        kw = {"source_points_per_axis": 1} if sigma is None else {}
        curves[sigma] = np.array([_ls_contrast(huv, src, optics, p, pixel=2.0, **kw) for p in pitches])
    return {"pitch": pitches, "curves": curves}


def res_draw(d, th: S.Theme):
    fig, ground = S.canvas(352)
    S.heading(ground, 74, 18, "Contrast of 1:1 lines against their pitch", th)
    ax = S.place(fig, 74, 46, 694, 240)
    S.style_axes(ax, th)
    x = d["pitch"]
    for slot, sigma in enumerate(RES_SIGMAS, start=1):
        ax.plot(x, d["curves"][sigma], color=th.s(slot), zorder=3)
        limit = F2_NM / (RES_NA * (1 + (sigma or 0.0)))
        S.pointers(ax, [limit], [th.s(slot)], th)
        S.note(ax, (limit, 0), f"{limit:.0f} nm", th, -9, 9)
    ax.set_xlim(x[0], x[-1])
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Aerial-image contrast")
    for sigma, at, dx, dy in ((0.8, 158.0, -9, 9), (0.4, 178.0, 9, -9)):
        S.note(ax, (at, float(np.interp(at, x, d["curves"][sigma]))), f"σ {sigma}", th, dx, dy)
    S.note(ax, (211.0, 0.4), "coherent, one source point", th, 9)
    S.scales(ax, th, ("Pitch (nm)", [(p, f"{p}") for p in range(120, 321, 40)]),
             ("k₁", [(2 * k * F2_NM / RES_NA, f"{k:g}") for k in (0.3, 0.4, 0.5, 0.6, 0.7)]))
    return fig


register(FigureSpec(
    name="imaging-resolution-vs-pitch",
    group="imaging",
    compute=res_compute,
    draw=res_draw,
    alt="Aerial-image contrast versus pitch for coherent, sigma 0.4 and sigma 0.8 illumination at 157.63 nm and "
        "NA 0.75; each curve drops to zero at its cutoff pitch lambda/(NA(1+sigma)).",
    caption="<strong>Partial coherence moves the resolution limit from λ/NA to λ/(NA(1+σ)).</strong> Simulated "
            "contrast of 1:1 line/space gratings versus pitch (F<sub>2</sub> 157.63 nm, NA 0.75, conventional "
            "illumination, no flare): a coherent point source stops imaging at λ/NA = 210 nm, a partially coherent "
            "fill of radius σ keeps imaging down to λ/(NA(1+σ)) (triangles). <em>Model: Hopkins imaging (factorized "
            "TCC/SOCS) ✅; thin mask, no flare.</em>",
    pages=("pipeline.md", "nodes/litho-math.md", "README.md"),
    extra={"width": {"README.md": S.COLUMN_PX}},
))


# ---------------------------------------------------------------------------
# 2. Exact per-source-point defocus vs the legacy kernel-phase approximation
# ---------------------------------------------------------------------------

DEF_PITCH, DEF_CD, DEF_SIGMA = 180.0, 90.0, 0.7


def defocus_compute(fast: bool):
    huv = native()
    src = huv.SourceConfig.f2_laser(DEF_SIGMA)
    optics = huv.OpticsConfig(numerical_aperture=0.75, flare_fraction=0.0)
    mask = huv.MaskConfig.line_space(DEF_CD, DEF_PITCH)
    grid = mask.commensurate_grid(128, 1.5)
    focus = np.arange(-400.0, 400.1, 20.0 if fast else 5.0)
    out = {"focus": focus}
    for model in ("exact", "kernel_phase"):
        eng = huv.SimulationEngine(src, optics, mask, grid=grid, max_kernels=64, defocus_model=model)
        imgs = eng.compute_through_focus(list(focus))
        out[model] = {
            "contrast": np.array([im.image_contrast() for im in imgs]),
            "xz": np.array([im.intensity[im.intensity.shape[0] // 2] for im in imgs]),
        }
        out["x"] = np.asarray(imgs[0].x_nm)
    return out


def _twice(rows):
    """Two periods, [−p, p), of images whose field is one period centred on x = 0 (x is the last axis)."""
    return np.tile(np.roll(rows, rows.shape[-1] // 2, axis=-1), 2)


def defocus_draw(d, th: S.Theme):
    fig, _ground = S.canvas(332)
    ax = S.place(fig, 34, 46, 292, 238)
    S.style_axes(ax, th)
    z = d["focus"]
    models = (("exact", "exact", "(b) Exact"), ("kernel_phase", "legacy", "(c) Legacy"))
    for slot, (model, _name, _title) in enumerate(models, start=1):
        ax.plot(z, d[model]["contrast"], color=th.s(slot), zorder=3)
    ax.set_xlim(z[0], z[-1])
    ax.set_ylim(0, 0.65)
    ax.set_xticks([-400, -200, 0, 200, 400])
    ax.set_xlabel("Focus (nm)")
    ax.set_ylabel("Aerial-image contrast")
    ax.set_title("(a) Contrast through focus")
    S.end_labels(ax, [(z[-1], float(d[model]["contrast"][-1]), name) for model, name, _title in models], th)
    x = d["x"]
    period = float(len(x) * (x[1] - x[0]))
    vmax = max(d[model]["xz"].max() for model, _name, _title in models)
    for k, (model, _name, title) in enumerate(models):
        axm = S.place(fig, 412 + 164 * k, 46, 150, 238)
        im = axm.imshow(_twice(d[model]["xz"]), origin="lower", aspect="auto", extent=[-period, period, z[0], z[-1]],
                        cmap=S.field_cmap(), vmin=0, vmax=vmax, interpolation="bilinear")
        S.image_axes(axm, th)
        axm.set_title(title)
        axm.set_xlabel("x (nm)")
        axm.set_xticks([-90, 0, 90])
        axm.set_yticks([-400, -200, 0, 200, 400])
        if k == 0:
            axm.set_ylabel("Focus (nm)")
        else:
            axm.tick_params(labelleft=False)
    S.colorbar(fig, im, axm, th, "Relative intensity", ticks=[0, 0.1, 0.2, 0.3, 0.4])
    return fig


register(FigureSpec(
    name="imaging-defocus-model",
    group="imaging",
    compute=defocus_compute,
    draw=defocus_draw,
    alt="Contrast versus focus for 90 nm lines at 180 nm pitch: the exact defocus model decays smoothly, the legacy "
        "kernel-phase model shows false contrast revivals; two intensity maps versus focus show the same difference.",
    caption="<strong>Through ±400 nm of focus the exact model's contrast decays smoothly; the legacy model's revivals "
            "are false.</strong> Simulated 90 nm lines on a 180 nm pitch (F<sub>2</sub> 157.63 nm, NA 0.75, σ 0.7, no "
            "flare): the exact model applies the defocus phase inside the pupil for every source point; the legacy "
            "<code>kernel_phase</code> option multiplies each mask frequency by one on-axis phase and predicts "
            "Talbot-like revivals that partially coherent illumination washes out. <em>Model: defocus / through-focus "
            "imaging ✅ (exact, the default; 🔶 legacy KernelPhase, kept for comparison only).</em>",
    pages=("pipeline.md",),
))


# ---------------------------------------------------------------------------
# 3. TE / TM / unpolarized: two-beam pupil physics and full L/S imaging
# ---------------------------------------------------------------------------

VEC_POLS = (("y", "TE (field along the lines)"), ("x", "TM (field across the lines)"), ("unpolarized", "unpolarized"))


def _two_beam_contrast(huv, na, pol, film_n=None):
    """Fringe contrast of the (+1, 0) and (-1, 0) orders at the pupil edge (vector pupil module)."""
    vs = huv.VectorSettings(pol, film_n=film_n)
    e1 = huv.vector_pupil_field(vs, na, 1.0, 0.0)
    e2 = huv.vector_pupil_field(vs, na, -1.0, 0.0)
    cross = np.sum(e1 * np.conj(e2))
    power = np.sum(np.abs(e1) ** 2 + np.abs(e2) ** 2)
    return float(2 * abs(cross) / power)


def vector_compute(fast: bool):
    huv = native()
    na_a = np.linspace(0.05, 0.98, 25 if fast else 94)
    two_beam = {pol: np.array([_two_beam_contrast(huv, na, pol) for na in na_a]) for pol, _ in VEC_POLS}
    two_beam["x_film"] = np.array([_two_beam_contrast(huv, na, "x", film_n=1.7) for na in na_a])
    na_b = np.linspace(0.40, 0.95, 6 if fast else 23)
    src = huv.SourceConfig(wavelength_nm=ARF_NM, sigma_outer=0.3, bandwidth_pm=0.0, spectral_samples=1)
    engine = {pol: [] for pol in ("scalar",) + tuple(p for p, _ in VEC_POLS)}
    for na in na_b:
        optics = huv.OpticsConfig(numerical_aperture=float(na), flare_fraction=0.0)
        pitch = round(1.1 * ARF_NM / na, 2)
        engine["scalar"].append(_ls_contrast(huv, src, optics, pitch))
        for pol, _ in VEC_POLS:
            engine[pol].append(_ls_contrast(huv, src, optics, pitch, vector=huv.VectorSettings(pol)))
    return {"na_a": na_a, "two_beam": two_beam, "na_b": na_b, "engine": {k: np.array(v) for k, v in engine.items()}}


def vector_draw(d, th: S.Theme):
    fig, _ground = S.canvas(334)
    names = {"y": "TE", "x": "TM", "unpolarized": "unpolarized"}
    ax1, ax2 = S.place(fig, 34, 46, 270, 240), S.place(fig, 436, 46, 256, 240)
    for ax in (ax1, ax2):
        S.style_axes(ax, th)
        ax.set_ylim(0, 1.0)
        ax.set_xlabel("Numerical aperture")
    na = d["na_a"]
    curves = [(d["two_beam"][pol], names[pol]) for pol, _label in VEC_POLS]
    curves.append((d["two_beam"]["x_film"], "TM in resist,\nn = 1.7"))
    for slot, (c, _name) in enumerate(curves, start=1):
        ax1.plot(na, c, color=th.s(slot), zorder=3, clip_on=False)
    S.end_labels(ax1, [(na[-1], c[-1], name) for c, name in curves], th)
    S.note(ax1, (1 / np.sqrt(2), 0.0), "TM vanishes\nat NA = 1/√2", th, -16, 5)
    ax1.set_xlim(0, na[-1])
    ax1.set_xticks([0, 0.2, 0.4, 0.6, 0.8], ["0", "0.2", "0.4", "0.6", "0.8"])
    ax1.set_ylabel("Fringe contrast")
    ax1.set_title("(a) Two orders at the pupil edge")
    nb = d["na_b"]
    ax2.plot(nb, d["engine"]["scalar"], color=th.muted, linewidth=S.HAIR_PT * 1.4, zorder=2)
    for slot, (pol, _label) in enumerate(VEC_POLS, start=1):
        ax2.plot(nb, d["engine"][pol], color=th.s(slot), zorder=3)
    S.end_labels(ax2, [(nb[-1], d["engine"][key][-1], name) for key, name in [("scalar", "scalar"), *names.items()]], th)
    ax2.set_xlim(nb[0], nb[-1])
    ax2.set_xticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    ax2.set_ylabel("Aerial-image contrast")
    ax2.set_title("(b) Dense lines, pitch 1.1 λ/NA")
    return fig


register(FigureSpec(
    name="imaging-vector-te-tm",
    group="imaging",
    compute=vector_compute,
    draw=vector_draw,
    alt="Two charts versus numerical aperture: TE contrast stays at one while TM contrast falls to zero at NA 0.71 "
        "and reverses; unpolarized sits in between; the same ordering appears in simulated dense line images.",
    caption="<strong>TE keeps its contrast at high NA; TM loses it.</strong> (a) Fringe contrast of two orders at the "
            "pupil edge (vector pupil model): TE stays at 1, TM follows |cos 2θ| and vanishes at NA = 1/√2, "
            "unpolarized gives cos²θ; in a resist film (n = 1.7) the refracted angle is smaller and TM recovers. (b) "
            "Vector imaging of dense 1:1 lines (193.368 nm, pitch 1.1 λ/NA, conventional σ 0.3) shows the same "
            "ordering. <em>Model: vector (polarized) high-NA imaging ✅; thin mask, no mask-3D or lens polarization "
            "aberrations.</em>",
    pages=("vector-imaging.md", "future/high-na-and-hyper-na.md", "README.md"),
    extra={"width": {"README.md": S.COLUMN_PX}},
))


def pupil_compute(fast: bool):
    huv = native()
    n = 41 if fast else 121
    out = {"n": n, "na": 0.9}
    for pol in ("x", "unpolarized"):
        out[pol] = huv.vector_pupil_map(huv.VectorSettings(pol), 0.9, n=n)
    return out


def _unit_disc(ax, th: S.Theme, *, ticks: bool = True, stroke: str | None = None) -> None:
    """Axes of a pupil map: the unit circle, no frame, −1 … 1 in units of the aperture."""
    from matplotlib.patches import Circle  # noqa: PLC0415

    ax.add_patch(Circle((0, 0), 1.0, fill=False, edgecolor=stroke or th.axis, linewidth=S.HAIR_PT, zorder=4))
    ax.set_aspect("equal")
    ax.set_xlim(-1.02, 1.02)
    ax.set_ylim(-1.02, 1.02)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.set_xticks([-1, 0, 1] if ticks else [])
    ax.set_yticks([-1, 0, 1] if ticks else [])


def pupil_draw(d, th: S.Theme):
    from matplotlib import patheffects  # noqa: PLC0415
    from matplotlib.patches import Circle  # noqa: PLC0415

    n = d["n"]
    p = np.linspace(-1, 1, n)
    px, py = np.meshgrid(p, p)
    inside = px ** 2 + py ** 2 <= 1.0
    field_x = d["x"][0]  # (3, n, n): the single x-polarized state
    tot = np.sum(np.abs(field_x) ** 2, axis=0)
    safe = np.where(tot > 0, tot, 1.0)
    long_frac = np.where(inside & (tot > 0), np.abs(field_x[2]) ** 2 / safe, np.nan)
    un = d["unpolarized"]  # (2 states, 3, n, n)
    tot_u = np.sum(np.abs(un) ** 2, axis=(0, 1))
    rel_u = np.where(inside, tot_u / np.nanmax(np.where(inside, tot_u, np.nan)), np.nan)
    # extend each map past the rim with its rim value so the circular clip path, not
    # the pixel grid, draws the pupil edge
    r = np.hypot(px, py)
    j = np.clip(np.round((px / np.maximum(r, 1e-12) * np.minimum(r, 0.985) + 1) / 2 * (n - 1)).astype(int), 0, n - 1)
    i = np.clip(np.round((py / np.maximum(r, 1e-12) * np.minimum(r, 0.985) + 1) / 2 * (n - 1)).astype(int), 0, n - 1)

    def extend(a):
        return np.where(inside, a, a[i, j])

    fig, _ground = S.canvas(368)
    panels = ((extend(long_frac), r"$|E_z|^2/|E|^2$", "(a) x-polarized: the share of E$_z$", [0, 0.2, 0.4, 0.6, 0.8]),
              (extend(rel_u), r"$|E|^2$ / its maximum", "(b) Unpolarized: the intensity", [0, 0.2, 0.4, 0.6, 0.8, 1.0]))
    axes = []
    for k, (data, unit, title, ticks) in enumerate(panels):
        ax = S.place(fig, 34 + 402 * k, 46, 270, 270)
        im = ax.imshow(data, origin="lower", extent=[-1, 1, -1, 1], cmap=S.field_cmap(), vmin=0, vmax=float(np.nanmax(data)),
                       interpolation="bilinear")
        im.set_clip_path(Circle((0, 0), 1.0, transform=ax.transData))
        _unit_disc(ax, th)
        S.colorbar(fig, im, ax, th, unit, ticks=[t for t in ticks if t <= im.get_clim()[1]])
        ax.set_title(title)
        ax.set_xlabel("Pupil x (units of NA)")
        ax.set_ylabel("Pupil y (units of NA)")
        axes.append(ax)
    # the transverse field on a coarse sub-grid of the x-polarized map
    step = max(1, n // 10)
    sl = (slice(step // 2, None, step), slice(step // 2, None, step))
    ex, ey = np.real(field_x[0]), np.real(field_x[1])
    keep = inside[sl] & ((px[sl] ** 2 + py[sl] ** 2) <= 0.92)
    scale = np.nanmax(np.hypot(ex, ey)[inside])
    q = axes[0].quiver(px[sl][keep], py[sl][keep], ex[sl][keep] / scale, ey[sl][keep] / scale, color="#ffffff",
                       angles="xy", scale_units="xy", scale=7.4, width=0.0052, headwidth=4.2, headlength=4.4,
                       headaxislength=4.0, pivot="middle", zorder=3)
    q.set_path_effects([patheffects.withStroke(linewidth=1.4, foreground="#0b0b0b")])
    return fig


register(FigureSpec(
    name="imaging-vector-pupil",
    group="imaging",
    compute=pupil_compute,
    draw=pupil_draw,
    alt="Two pupil maps at NA 0.9: arrows of the transverse field for x-polarized light over a map of the "
        "longitudinal field share, which grows towards the pupil edge along x; and the total field intensity for "
        "unpolarized light, which rises towards the edge.",
    caption="<strong>At NA 0.9 the field tilts out of the pupil plane towards the edge.</strong> (a) For x-polarized "
            "illumination (image in air) the field of each order tilts with its propagation direction (arrows: its "
            "transverse part): near the pupil edge along x most of the energy is in E<sub>z</sub>, which cannot "
            "interfere with the opposite order. (b) The radiometric (obliquity) factor brightens the pupil edge. "
            "<em>Model: vector (polarized) high-NA imaging ✅ (the vector pupil model, "
            "<code>vector_pupil_map</code>).</em>",
    pages=("vector-imaging.md",),
))


# ---------------------------------------------------------------------------
# 4. Water immersion: 193i NA 1.35 vs dry NA 0.93
# ---------------------------------------------------------------------------

IMM_SIGMA = 0.9


def immersion_compute(fast: bool):
    huv = native()
    src = huv.SourceConfig.arf_laser(IMM_SIGMA)
    dry = huv.OpticsConfig(numerical_aperture=0.93, flare_fraction=0.0)
    wet = huv.OpticsConfig.immersion(numerical_aperture=1.35, immersion_index=1.437, flare_fraction=0.0)
    pitches = np.arange(60.0, 170.1, 5.0 if fast else 1.0)
    series = {
        "dry": [_ls_contrast(huv, src, dry, p) for p in pitches],
        "wet_scalar": [_ls_contrast(huv, src, wet, p) for p in pitches],
        "wet_y": [_ls_contrast(huv, src, wet, p, vector=huv.VectorSettings("y")) for p in pitches],
        "wet_unpol": [_ls_contrast(huv, src, wet, p, vector=huv.VectorSettings()) for p in pitches],
    }
    return {"pitch": pitches, **{k: np.array(v) for k, v in series.items()}}


def immersion_draw(d, th: S.Theme):
    fig, ground = S.canvas(334)
    S.heading(ground, 34, 18, "Contrast of 1:1 lines against their pitch, 193 nm", th)
    ax = S.place(fig, 34, 46, 590, 240)
    S.style_axes(ax, th)
    x = d["pitch"]
    spec = (("dry", "dry, NA 0.93"), ("wet_scalar", "water, NA 1.35, scalar"), ("wet_y", "water, TE-polarized"),
            ("wet_unpol", "water, unpolarized"))
    for slot, (key, _name) in enumerate(spec, start=1):
        ax.plot(x, d[key], color=th.s(slot), zorder=3)
    for na, slot in ((0.93, 1), (1.35, 2)):
        limit = ARF_NM / (na * (1 + IMM_SIGMA))
        S.pointers(ax, [limit], [th.s(slot)], th)
        S.note(ax, (limit, 0), f"{limit:.0f} nm", th, -9, 9)
    ax.set_xlim(x[0], x[-1])
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("Pitch of 1:1 lines (nm)")
    ax.set_ylabel("Aerial-image contrast")
    S.end_labels(ax, [(x[-1], d[key][-1], name) for key, name in spec], th)
    return fig


register(FigureSpec(
    name="imaging-immersion-193i",
    group="imaging",
    compute=immersion_compute,
    draw=immersion_draw,
    alt="Contrast versus pitch at 193 nm: dry NA 0.93 stops imaging near 109 nm pitch, water immersion at NA 1.35 "
        "keeps imaging down to about 75 nm; vector imaging shows unpolarized light losing contrast and TE "
        "polarization keeping it.",
    caption="<strong>Water immersion: NA 1.35 prints pitches that dry NA 0.93 cannot.</strong> Contrast of 1:1 lines "
            "versus pitch for ArF (193.368 nm, conventional σ 0.9, no flare), dry against water at n = 1.437 "
            "(<code>OpticsConfig.immersion</code>). The scalar curves show the NA gain; the vector curves show why "
            "193i needs polarization control: unpolarized light loses much of it, TE (y-) polarized light keeps it. "
            "Triangles: the cutoffs λ/(NA(1+σ)). "
            "<em>Model: immersion lithography (193i) ✅ · Hopkins imaging (factorized TCC/SOCS) ✅ · vector (polarized) "
            "high-NA imaging ✅; thin mask, no water absorption or in-resist focus.</em>",
    pages=("optics.md", "README.md"),
    extra={"width": {"README.md": S.COLUMN_PX}},
))


# ---------------------------------------------------------------------------
# 5. HHG harmonic comb: exact per-wavelength imaging vs the centre-wavelength TCC
# ---------------------------------------------------------------------------

HHG_BAND = (12.8, 14.4)
HHG_Q = (57, 59, 61)  # odd harmonics of 800 nm inside the passband


def hhg_compute(fast: bool):
    huv = native()
    comb = huv.SourceConfig.hhg(full_comb=True, comb_passband_nm=HHG_BAND)
    optics = huv.OpticsConfig.euv_projection(numerical_aperture=0.33, central_obscuration=0.0, flare=0.0)
    pitches = np.arange(34.0, 48.01, 0.5 if fast else 0.1)
    singles = {q: huv.SourceConfig.hhg(harmonic=q) for q in HHG_Q}
    out = {"pitch": pitches, "mono": [], "poly": [], "multi": [], "sigma": comb.sigma_outer,
           "single": {q: [] for q in HHG_Q}, "lam": {q: singles[q].wavelength_nm for q in HHG_Q}}
    for p in pitches:
        mask = huv.MaskConfig.line_space(p / 2, p)
        grid = mask.commensurate_grid(128, 0.5)
        eng = huv.SimulationEngine(comb, optics, mask, grid=grid, **FINE)
        out["mono"].append(eng.compute_aerial_image(0.0).image_contrast())
        out["poly"].append(eng.compute_polychromatic(0.0).image_contrast())
        out["multi"].append(eng.compute_multiwavelength(0.0).image_contrast())
        for q, src in singles.items():
            e1 = huv.SimulationEngine(src, optics, mask, grid=grid, **FINE)
            out["single"][q].append(e1.compute_aerial_image(0.0).image_contrast())
    for k in ("mono", "poly", "multi"):
        out[k] = np.array(out[k])
    out["single"] = {q: np.array(v) for q, v in out["single"].items()}
    return out


def hhg_draw(d, th: S.Theme):
    fig, ground = S.canvas(360)
    S.heading(ground, 34, 18, "Three harmonics through NA 0.33 projection optics", th)
    S.key_row(ground, 34, 40, [S.swatch(th.s(1), th), S.swatch(th.s(2), th)],
              ["comb, exact: every harmonic imaged", "comb, narrow-band: the image of harmonic 59 alone"], columnspacing=1.4)
    ax = S.place(fig, 34, 74, 740, 238)
    S.style_axes(ax, th)
    x = d["pitch"]
    if not np.allclose(d["mono"], d["poly"]):
        raise AssertionError("narrow-band path should equal the monochromatic image for reflective optics")
    for q in HHG_Q:
        ax.plot(x, d["single"][q], color=th.muted, linewidth=S.HAIR_PT * 1.2, zorder=2)
    ax.plot(x, d["poly"], color=th.s(2), zorder=3)
    ax.plot(x, d["multi"], color=th.s(1), zorder=4)
    for q, at, dx in ((61, 0.6, -12), (57, 0.4, 22)):
        c = d["single"][q]
        S.note(ax, (float(np.interp(at, c, x)), at), f"harmonic {q} alone,\n{d['lam'][q]:.2f} nm", th, dx)
    ax.set_xlim(x[0], x[-1])
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("Pitch of 1:1 lines (nm)")
    ax.set_ylabel("Aerial-image contrast")
    return fig


register(FigureSpec(
    name="imaging-hhg-comb",
    group="imaging",
    compute=hhg_compute,
    draw=hhg_draw,
    alt="Contrast versus pitch near the resolution limit for a three-harmonic HHG comb: the exact per-wavelength "
        "curve lies between the single-harmonic curves, while the narrow-band approximation is identical to the "
        "centre harmonic alone.",
    caption="<strong>The exact path images every harmonic; the narrow-band path only the centre one.</strong> Neon "
            "HHG (800 nm driver) filtered to 12.8–14.4 nm keeps harmonics 57, 59 and 61 (grey: each alone). Through "
            "reflective EUV optics (NA 0.33, unobscured, σ ≈ 0.05, no flare) the narrow-band path equals q 59 alone; "
            "the exact comb lies between the single-harmonic curves. <em>Model: broadband imaging "
            "(<code>compute_multiwavelength</code>) ✅ · narrow-band polychromatic "
            "(<code>compute_polychromatic</code>) 🔶 (valid for Δλ/λ ≪ 1) · high-harmonic generation ✅ (🔶 power: comb "
            "and cutoff exact, driver power assumed).</em>",
    pages=("sources/hhg.md", "pipeline.md"),
    extra={"model_rows": {
        "broadband imaging": "Broadband imaging (`compute_multiwavelength`)",
        "narrow-band polychromatic": "Narrow-band polychromatic (`compute_polychromatic`)",
    }},
))


# ---------------------------------------------------------------------------
# 6. Off-axis illumination: conventional vs annular vs dipole below lambda/NA
# ---------------------------------------------------------------------------

OAI_NA, OAI_PITCH = 0.75, 130.0
OAI_SHAPES = (
    ("conventional", ("conventional", 0.8), ("Conventional", "σ 0.8")),
    ("annular", ("annular", 0.5, 0.8), ("Annular", "σ 0.5 to 0.8")),
    ("dipole", ("dipole", 0.65, 0.15, 0.0), ("x-dipole", "σ 0.65, radius 0.15")),
)


def oai_compute(fast: bool):
    huv = native()
    optics = huv.OpticsConfig(numerical_aperture=OAI_NA, flare_fraction=0.0)
    mask = huv.MaskConfig.line_space(OAI_PITCH / 2, OAI_PITCH)
    grid = mask.commensurate_grid(128, 1.0)
    pitches = np.arange(110.0, 230.1, 4.0 if fast else 1.0)
    n_fill = 61 if fast else 481
    out = {"pitch": pitches, "shapes": {}}
    for key, spec, _ in OAI_SHAPES:
        src = huv.SourceConfig.f2_laser(0.8).with_illumination(spec)
        eng = huv.SimulationEngine(src, optics, mask, grid=grid, max_kernels=64)
        img = eng.compute_aerial_image(0.0)
        out["x"] = np.asarray(img.x_nm)
        out["shapes"][key] = {
            "fill": np.asarray(src.pupil_fill(n_fill, 1.0)),
            "profile": np.asarray(img.intensity)[np.asarray(img.intensity).shape[0] // 2],
            "contrast": img.image_contrast(),
            "vs_pitch": np.array([_ls_contrast(huv, src, optics, p, pixel=2.0) for p in pitches]),
        }
    return out


def _source_fill(ax, fill, th: S.Theme) -> None:
    """The engine's ``pupil_fill`` in the site's pupil drawing (``style.pupil_disk``)."""
    S.bare(ax)
    S.pupil_disk(ax, th, fill=fill, extent=1.0, threshold=0.5 * max(float(fill.max()), 1e-12))
    ax.set_xlim(-1.03, 1.03)
    ax.set_ylim(-1.03, 1.03)


def oai_draw(d, th: S.Theme):
    fig, ground = S.canvas(452)
    # the three fills name the curves below them
    for k, (key, _spec, label) in enumerate(OAI_SHAPES):
        x0 = 34 + 252 * k
        _source_fill(S.place(fig, x0, 4, 96, 96), d["shapes"][key]["fill"], th)
        name, detail = label
        ground.plot([x0 + 110, x0 + 130], [30, 30], color=th.s(k + 1), linewidth=S.LINE_PT)
        ground.text(x0 + 138, 34, name, fontsize=S.SMALL_PT, color=th.ink, fontweight="semibold")
        ground.text(x0 + 110, 54, detail, fontsize=S.SMALL_PT, color=th.ink2)
        ground.text(x0 + 110, 72, f"contrast {d['shapes'][key]['contrast']:.2f}", fontsize=S.SMALL_PT, color=th.ink2)
    x = d["x"]
    period = float(len(x) * (x[1] - x[0]))
    ax = S.place(fig, 34, 166, 336, 238)
    S.style_axes(ax, th)
    ax2 = S.place(fig, 436, 166, 338, 238)
    S.style_axes(ax2, th)
    for slot, (key, _spec, _label) in enumerate(OAI_SHAPES, start=1):
        ax.plot(*between_samples(x, d["shapes"][key]["profile"], -period / 2, 1.5 * period), color=th.s(slot), zorder=3)
        ax2.plot(d["pitch"], d["shapes"][key]["vs_pitch"], color=th.s(slot), zorder=3)
    ax.set_xlim(-period / 2, 1.5 * period)
    ax.set_ylim(0, 0.6)
    ax.set_xticks([-65, 0, 65, 130, 195])
    S.mask_strip(ax, [(-OAI_PITCH / 4, OAI_PITCH / 4), (OAI_PITCH * 0.75, OAI_PITCH * 1.25)], th, None)
    S.note(ax, (0, 0.6), "absorber", th, 0, -10)
    ax.set_xlabel("x (nm)")
    ax.set_ylabel("Relative intensity (clear field = 1)")
    ax.set_title(f"(a) {OAI_PITCH / 2:.0f} nm lines on a {OAI_PITCH:.0f} nm pitch, k₁ = {OAI_PITCH / 2 * OAI_NA / F2_NM:.2f}")
    S.limit_line(ax2, F2_NM / OAI_NA, th, "λ/NA", where=0.06, side="right", va="bottom")
    S.limit_line(ax2, OAI_PITCH, th, f"{OAI_PITCH:.0f} nm", where=0.99, side="right")
    ax2.set_xlim(d["pitch"][0], d["pitch"][-1])
    ax2.set_ylim(0, 1.0)
    ax2.set_xlabel("Pitch of 1:1 lines (nm)")
    ax2.set_ylabel("Aerial-image contrast")
    ax2.set_title("(b) Contrast against pitch")
    return fig


register(FigureSpec(
    name="imaging-illumination-shapes",
    group="imaging",
    compute=oai_compute,
    draw=oai_draw,
    alt="Three pupil fills (a filled disc, a ring and two poles on the x axis), the aerial-image cross-sections "
        "they give for 65 nm lines on a 130 nm pitch, below the coherent limit lambda/NA of 210 nm, with the "
        "dipole giving the deepest modulation, and contrast versus pitch for the three fills.",
    caption="<strong>Light at the pupil edge restores contrast below λ/NA.</strong> All three fills reach out to σ = "
            "0.8 and share the cutoff λ/(NA·1.8) ≈ 117 nm, but the ring and, most of all, the x-dipole put more light "
            "into two-beam (0, ±1) imaging. The dipole wins only for lines of this orientation, not for lines rotated "
            "by 90°. F<sub>2</sub> 157.63 nm, NA 0.75. <em>Model: Hopkins imaging (factorized TCC/SOCS) ✅ · "
            "illumination pupil fills ✅; no flare, thin mask, no resist.</em>",
    pages=("pipeline.md", "playground/aerial-image.md"),
    requires=("illumination", "pupil_fill"),
))


# ===========================================================================
# The Physics-Strip engine figures
# ===========================================================================

#: The canonical run's scene (examples/sim.toml, getting-started example 1): 65 nm lines on a 180 nm pitch,
#: F₂ 157.63 nm, NA 0.75, σ 0.7. The anatomy and focus figures use it without flare (stated in their captions).
CANON_CD, CANON_PITCH, CANON_NA, CANON_SIGMA = 65.0, 180.0, 0.75, 0.7
#: x-dipole for the canonical pitch: pole centre at σ_c = λ/(2 p NA) so the 0 and −1 orders sit symmetrically.
CANON_DIPOLE_SIGMA_C = round(F2_NM / (2 * CANON_PITCH * CANON_NA), 3)
CANON_DIPOLE_RADIUS = 0.15


def _crop_centre(a: np.ndarray, half: int) -> np.ndarray:
    """fftshift ``a`` and keep ``half`` samples either side of the zero frequency."""
    c = a.shape[0] // 2
    s = np.fft.fftshift(a)
    return s[c - half: c + half + 1, c - half: c + half + 1]


def _socs_engines(huv, *, fast: bool, dipole: bool = False, model: str = "exact"):
    """The canonical scene on a multi-period field (a dense frequency grid, so the kernels are smooth maps)."""
    periods, size, max_kernels = (8, 256, 24) if fast else (16, 512, 64)
    src = huv.SourceConfig.f2_laser(CANON_SIGMA)
    if dipole:
        src = src.with_illumination("dipole", CANON_DIPOLE_SIGMA_C, CANON_DIPOLE_RADIUS, 0.0)
    optics = huv.OpticsConfig(numerical_aperture=CANON_NA, flare_fraction=0.0)
    mask = huv.MaskConfig.line_space(CANON_CD, CANON_PITCH)
    grid = mask.commensurate_grid(size, periods * CANON_PITCH / size)
    if abs(grid.periods_in_field(CANON_PITCH) - periods) > 1e-9:
        raise AssertionError(f"field holds {grid.periods_in_field(CANON_PITCH)} periods, expected {periods}")
    eng = huv.SimulationEngine(src, optics, mask, grid=grid, max_kernels=max_kernels, defocus_model=model)
    return src, optics, mask, grid, eng


def _partial_sums(lam, ker, M, cf, levels):
    """Cross-sections (row y = 0) of Σ_{k≤K} λ_k |F⁻¹[u_k M]|² / clear field for each K in ``levels``."""
    out = {}
    acc = np.zeros(M.shape)
    for k in range(len(lam)):
        acc += lam[k] * np.abs(np.fft.ifft2(ker[k] * M)) ** 2
        if (k + 1) in levels:
            out[k + 1] = acc[acc.shape[0] // 2] / cf
    return out, acc / cf


# ---------------------------------------------------------------------------
# 7. SOCS anatomy: source points, mask orders, kernels, partial sums
# ---------------------------------------------------------------------------


def socs_compute(fast: bool):
    huv = native()
    src, optics, mask, grid, eng = _socs_engines(huv, fast=fast)
    src_d, _o, _m, _g, eng_d = _socs_engines(huv, fast=fast, dipole=True)
    n = grid.size
    unit = F2_NM / CANON_NA  # one pupil unit in nm⁻¹ terms: f (cycles/nm) × λ/NA
    step = unit / grid.field_size_nm()  # frequency-grid step in pupil units
    # (a) the engine's own source sampling
    points = {}
    for key, e in (("conventional", eng), ("dipole", eng_d)):
        sx, sy, w = e.source_points()
        if abs(float(np.sum(w)) - 1.0) > 1e-9:
            raise AssertionError(f"{key}: source weights sum to {np.sum(w)}, not 1")
        points[key] = {"sx": np.asarray(sx), "sy": np.asarray(sy), "w": np.asarray(w)}
    # (b) the exact mask spectrum: harmonics at m/p, every other sample exactly zero
    M = mask.spectrum(grid)
    row = np.abs(M[0])  # fy = 0
    harm = int(round(grid.periods_in_field(CANON_PITCH)))  # the m-th order sits at sample m·harm
    orders = {}
    for m in range(-6, 7):
        orders[m] = float(row[(m * harm) % n])
    off = np.ones(n, dtype=bool)
    off[::harm] = False
    if np.abs(row[off]).max() != 0.0 or np.abs(M[1:]).max() != 0.0:
        raise AssertionError("off-harmonic samples of the exact line/space spectrum are not exactly zero")
    # (c) kernels and the captured-energy staircase
    lam, ker = eng.kernels(0.0)
    diag = eng.imaging_diagnostics(0.0)
    cf = eng.clear_field_intensity(0.0)
    for k in range(min(4, len(lam))):
        norm = float(np.sum(np.abs(ker[k]) ** 2))
        if abs(norm - 1.0) > 1e-9:
            raise AssertionError(f"kernel {k + 1} is not unit-norm in the frequency domain ({norm})")
    total = float(np.sum(lam)) / diag["captured_energy_fraction"]
    staircase = np.cumsum(lam) / total
    half = int(np.ceil(2.2 / step))
    tiles = [np.abs(_crop_centre(ker[k], half)).astype(np.float32) for k in range(min(4, len(lam)))]
    # (d) partial sums; the full sum must reproduce the engine's image
    levels = (1, 2, 4, len(lam))
    cuts, full = _partial_sums(lam, ker, M, cf, levels)
    img = eng.compute_aerial_image(0.0)
    err = float(np.abs(full - np.asarray(img.intensity)).max())
    if err > 1e-9:
        raise AssertionError(f"all-kernel partial sum differs from compute_aerial_image by {err:.2e} (> 1e-9)")
    x = np.asarray(img.x_nm)
    keep = np.abs(x) <= CANON_PITCH
    return {
        "k1": CANON_CD * CANON_NA / F2_NM, "sigma": CANON_SIGMA, "sigma_c": CANON_DIPOLE_SIGMA_C, "step": step,
        "points": points, "orders": orders, "order_unit": unit / CANON_PITCH, "support": 1 + CANON_SIGMA,
        "eig": np.asarray(lam), "staircase": staircase, "captured": diag["captured_energy_fraction"],
        "num_kernels": int(diag["num_kernels"]), "num_frequencies": int(diag["num_frequencies"]), "method": diag["method"],
        "tiles": tiles, "tile_extent": half * step,
        "x": x[keep], "cuts": {K: v[keep] for K, v in cuts.items()}, "levels": levels, "contrast": img.image_contrast(),
        "recon_err": err, "field_nm": grid.field_size_nm(), "pixel_nm": grid.pixel_nm, "size": n,
    }


def socs_draw(d, th: S.Theme):
    from matplotlib.patches import Circle  # noqa: PLC0415

    fig, ground = S.canvas(732)
    stroke = S.tokens.theme(th.name)["pupil_stroke"]["fill"]
    # (a) the engine's own source lattice inside an empty pupil; the area of a dot is its weight
    S.heading(ground, 0, 18, "(a) Source points", th)
    titles = {"conventional": f"conventional, σ {d['sigma']}", "dipole": f"x-dipole, σ {d['sigma_c']}"}
    for k, (key, title) in enumerate(titles.items()):
        x0 = 160 * k
        ax = S.place(fig, x0, 48, 140, 140)
        S.bare(ax)
        S.pupil_disk(ax, th)
        ax.set_xlim(-1.03, 1.03)
        ax.set_ylim(-1.03, 1.03)
        pts = d["points"][key]
        w = pts["w"] / pts["w"].max()
        ax.scatter(pts["sx"], pts["sy"], s=0.5 + 4.0 * w, c=stroke, edgecolors="none", zorder=3)
        ground.text(x0 + 70, 208, title, ha="center", fontsize=S.SMALL_PT, color=th.ink)
        ground.text(x0 + 70, 224, f"{len(w):,} points", ha="center", fontsize=S.SMALL_PT, color=th.ink2)
    # (b) the mask orders on the same scale of pupil radii, with the pupil and the support they are filtered by
    S.heading(ground, 356, 18, "(b) Mask orders against the pupil", th)
    r_px, x0, w_px, h_px = 58.0, 356.0, 426.0, 204.0
    ax = S.place(fig, x0, 32, w_px, h_px)
    S.bare(ax)
    S.pupil_disk(ax, th, sigma=d["sigma"], support=d["support"], zorder=1.1)
    ax.set_xlim(-w_px / 2 / r_px, w_px / 2 / r_px)
    ax.set_ylim(-h_px / 2 / r_px, h_px / 2 / r_px)
    ax.plot([-w_px / 2 / r_px, w_px / 2 / r_px], [0, 0], color=th.axis, linewidth=S.HAIR_PT, zorder=2)
    o = d["orders"]
    for m, amp in sorted(o.items()):
        x, tall = m * d["order_unit"], 1.35 * amp / o[0]
        if abs(x) > w_px / 2 / r_px:
            continue
        inside = abs(x) <= d["support"]
        colour = th.ink if inside else th.muted
        ax.plot([x, x], [0, tall], color=colour, linewidth=S.LINE_PT, solid_capstyle="butt", zorder=3)
        S.dot(ax, [x], [tall], colour, th, 7.0, zorder=4)
        S.note(ax, (x, 0), f"{m:+d}".replace("-", "−") if m else "0", th, 0, -6, color=th.ink if inside else th.ink2)
    reach = d["support"] / np.sqrt(2)
    S.note(ax, (reach, reach), "support, (1 + σ) NA/λ", th, 8, 6)
    S.note(ax, (-reach, reach), "pupil, NA/λ", th, -8, 6)
    # (c) the kernels, and the share of the energy the first K of them keep
    S.heading(ground, 0, 279, "(c) Kernels, strongest first", th)
    ext = d["tile_extent"]
    for k, tile in enumerate(d["tiles"]):
        ax = S.place(fig, 112 * k, 288, 100, 100)
        ax.imshow(tile / tile.max(), origin="lower", extent=[-ext, ext, -ext, ext], cmap=S.field_cmap(), vmin=0, vmax=1,
                  interpolation="bilinear")
        ax.add_patch(Circle((0, 0), 1.0, fill=False, edgecolor="#ffffff", linewidth=S.HAIR_PT, alpha=0.55))
        ax.set_xticks([])
        ax.set_yticks([])
        S.image_axes(ax, th)
        share = d["eig"][k] / np.sum(d["eig"]) * d["captured"]
        ground.text(112 * k + 50, 406, f"K = {k + 1}: {100 * share:.1f} %", ha="center", fontsize=S.SMALL_PT, color=th.ink2)
    ax = S.place(fig, 500, 288, 274, 100)
    S.style_axes(ax, th)
    kk = np.arange(1, len(d["staircase"]) + 1)
    ax.step(kk, d["staircase"], where="post", color=th.s(1), zorder=3)
    shown = [d["levels"][0], d["levels"][2], len(kk)]
    S.dot(ax, shown, [d["staircase"][K - 1] for K in shown], th.s(1), th, 7.0, zorder=4)
    for K in shown:
        last = K == len(kk)
        S.note(ax, (K, d["staircase"][K - 1]), f"{100 * d['staircase'][K - 1]:.1f} %", th, 0 if last else 6, -8,
               ha="right" if last else "left")
    ax.set_xscale("log")
    ax.set_xticks([1, 2, 4, 8, 16, 32, 64], ["1", "2", "4", "8", "16", "32", "64"])
    ax.minorticks_off()
    ax.set_xlim(0.92, len(kk) * 1.04)
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0, 0.5, 1.0], ["0 %", "50 %", "100 %"])
    ax.set_xlabel("Kernels kept, K")
    ax.set_title("The energy they keep")
    # (d) the image as a partial sum
    ax = S.place(fig, 34, 506, 734, 178)
    S.style_axes(ax, th)
    lo, hi = -CANON_PITCH / 2, 1.5 * CANON_PITCH
    x = d["x"]
    one = (x >= -CANON_PITCH / 2 - 1e-9) & (x < CANON_PITCH / 2 - 1e-9)  # the cut holds two periods
    shades = [*S.ordinal(th, 3), th.ink]
    for K, shade in zip(d["levels"], shades):
        ax.plot(*between_samples(x[one], d["cuts"][K][one], lo, hi), color=shade, zorder=4 if shade == th.ink else 3)
    ax.set_xlim(lo, hi)
    ax.set_ylim(0.2, 0.8)
    ax.set_yticks([0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
    ax.set_xticks([-90, 0, 90, 180, 270])
    S.mask_strip(ax, [(at - CANON_CD / 2, at + CANON_CD / 2) for at in (0.0, CANON_PITCH)], th, None)
    S.note(ax, (0, 0.8), "absorber", th, 0, -10)
    ax.set_xlabel("x (nm)")
    ax.set_ylabel("Relative intensity (clear field = 1)")
    ax.set_title("(d) The image, summed over the first K kernels")
    S.key(ax, [S.swatch(shade, th) for shade in shades], [f"K = {K}" for K in d["levels"][:-1]] + [f"all {d['levels'][-1]}"])
    return fig


register(FigureSpec(
    name="imaging-socs-anatomy",
    group="imaging",
    compute=socs_compute,
    draw=socs_draw,
    alt="Four panels: the engine's source-point lattices for a conventional and a dipole fill, the exact mask orders "
        "of a 65 nm / 180 nm grating against the pupil, the first four SOCS kernels with the energy they keep, and the "
        "aerial cross-section converging as kernels are added.",
    caption="<strong>How one image is built: source points, mask orders, SOCS kernels, partial sums.</strong> 65 nm "
            "lines on a 180 nm pitch, F<sub>2</sub> 157.63 nm, NA 0.75, σ 0.7 — the canonical run's scene without "
            "flare, with an x-dipole for comparison. (c) and (d) belong to the conventional fill; the circle on a "
            "kernel is the pupil, and all 64 kernels together reproduce <code>compute_aerial_image</code> to 1e-9. "
            "<em>Model: Hopkins imaging (factorized TCC/SOCS) ✅ · exact thin-mask spectrum ✅ · illumination pupil "
            "fills ✅; thin mask, no flare, no resist.</em>",
    pages=("pipeline.md", "architecture.md"),
    requires=("illumination",),
))


# ---------------------------------------------------------------------------
# 8. Focus changes the kernels: exact model vs the legacy KernelPhase, animated
# ---------------------------------------------------------------------------

FOCUS_PLANES = 19  # −400 … +400 nm in 44 nm steps, one frame per plane
#: Frame holds (ms): the sweep plays −400 → +400 nm once per loop (a yoyo would repeat 17 of its frames, ~45 % of the
#: bytes); the end planes and best focus are held instead, so the eye still gets the turn-around and the in-focus state.
FOCUS_FRAME_MS, FOCUS_END_MS, FOCUS_BEST_MS = 160, 1100, 700


def _focus_durations(n: int) -> list[int]:
    """One hold per frame of an n-plane sweep: long at both ends, medium at best focus (the middle plane)."""
    out = [FOCUS_FRAME_MS] * n
    out[0] = out[-1] = FOCUS_END_MS
    if n >= 3:
        out[n // 2] = FOCUS_BEST_MS
    return out


FOCUS_RANGE_NM = 400.0


def socs_focus_frames_compute(fast: bool):
    huv = native()
    import common  # noqa: PLC0415

    planes = FOCUS_PLANES
    if fast:
        planes = 7
    if common.FRAME_LIMIT:
        planes = min(planes, max(2, (common.FRAME_LIMIT + 2) // 2))
    z = np.linspace(-FOCUS_RANGE_NM, FOCUS_RANGE_NM, planes)
    z_curve = np.linspace(-FOCUS_RANGE_NM, FOCUS_RANGE_NM, 161 if not fast else 11)
    out = {"z": z, "z_curve": z_curve, "models": {}, "sigma_c": CANON_DIPOLE_SIGMA_C, "k1": CANON_CD * CANON_NA / F2_NM}
    ref = {}
    for model in ("exact", "kernel_phase"):
        _s, _o, mask, grid, eng = _socs_engines(huv, fast=True, dipole=True, model=model)  # the dense-but-small grid
        _s, _o, _m, _g, eng_c = _socs_engines(huv, fast=True, dipole=False, model=model)
        unit = F2_NM / CANON_NA
        step = unit / grid.field_size_nm()
        half = int(np.ceil(2.0 / step))
        x = np.asarray(eng.compute_aerial_image(0.0).x_nm)
        win = np.abs(x) <= CANON_PITCH
        frames = []
        k0 = None
        for zi in z:
            lam, ker = eng.kernels(float(zi))
            tiles = [np.abs(_crop_centre(ker[k], half)).astype(np.float32) for k in range(min(4, len(lam)))]
            if model == "kernel_phase":
                if k0 is None:
                    k0 = tiles
                elif max(float(np.abs(a - b).max()) for a, b in zip(tiles, k0)) > 1e-6:
                    raise AssertionError("KernelPhase changed a kernel magnitude with focus; it should only add a phase")
            img = eng.compute_aerial_image(float(zi))
            inten = np.asarray(img.intensity)
            frames.append({
                "z": float(zi), "tiles": tiles, "eig": np.asarray(lam[:4]) / float(np.sum(lam)),
                "num_kernels": len(lam), "image": inten[np.ix_(win, win)].astype(np.float32), "contrast": img.image_contrast(),
            })
        ims = eng.compute_through_focus([float(v) for v in z_curve])
        ims_c = eng_c.compute_through_focus([float(v) for v in z_curve])
        out["models"][model] = {
            "frames": frames, "tile_extent": half * step, "window_nm": CANON_PITCH,
            "curve_dipole": np.array([i.image_contrast() for i in ims]),
            "curve_conventional": np.array([i.image_contrast() for i in ims_c]),
        }
        ref[model] = np.asarray(eng.compute_aerial_image(0.0).intensity)
    diff0 = float(np.abs(ref["exact"] - ref["kernel_phase"]).max())
    if diff0 > 1e-9:
        raise AssertionError(f"the two defocus models differ at z = 0 by {diff0:.2e}; they must agree in focus")
    out["diff_at_focus"] = diff0
    return out


def _focus_frame(d, th: S.Theme, i: int):
    fig, ground = S.canvas(334)
    zc, size, step = d["z"][i], 88, 96
    chart_x, chart_w = 536, 172
    # one line for the focus through both charts, with its value between them
    at = chart_x + chart_w * (zc + FOCUS_RANGE_NM) / (2 * FOCUS_RANGE_NM)
    ground.plot([at, at], [32, 280], color=th.ink2, linewidth=S.HAIR_PT, zorder=1)
    ground.text(at, 160, f"{zc:+.0f} nm".replace("-", "−") if zc else "in focus", ha="center", fontsize=S.SMALL_PT,
                color=th.ink, path_effects=S.halo(th), zorder=2)
    ground.text(chart_x, 18, "Aerial-image contrast", fontsize=S.SMALL_PT, color=th.ink2)
    rows = (("exact", "(a) Exact: new kernels at every focus"), ("kernel_phase", "(b) Legacy: the same kernels, times a phase"))
    ramp = S.field_cmap().resampled(64)  # the tiles are small: fewer steps than the eye can tell, and half the bytes
    for r, (model, title) in enumerate(rows):
        y0 = 32 + 160 * r
        m = d["models"][model]
        fr = m["frames"][i]
        ext = m["tile_extent"]
        S.heading(ground, 0, y0 - 14, title, th)
        for k in range(4):
            ax = S.place(fig, step * k, y0, size, size)
            if k < len(fr["tiles"]):
                tile = fr["tiles"][k]
                ax.imshow(tile / max(float(tile.max()), 1e-12), origin="lower", extent=[-ext, ext, -ext, ext],
                          cmap=ramp, vmin=0, vmax=1, interpolation="bilinear")
                ground.text(step * k + size / 2, y0 + size + 16, f"K = {k + 1}: {100 * fr['eig'][k]:.0f} %", ha="center",
                            fontsize=S.SMALL_PT, color=th.ink2)
            S.image_axes(ax, th)
            ax.set_xticks([])
            ax.set_yticks([])
        ax = S.place(fig, 404, y0, size, size)
        w = m["window_nm"]
        ax.imshow(fr["image"], origin="lower", extent=[-w, w, -w, w], cmap=ramp, vmin=0, vmax=1.0,
                  interpolation="bilinear")
        S.image_axes(ax, th)
        ax.set_xticks([])
        ax.set_yticks([])
        ground.text(404 + size / 2, y0 + size + 16, f"contrast {fr['contrast']:.2f}", ha="center", fontsize=S.SMALL_PT,
                    color=th.ink)
        ax = S.place(fig, chart_x, y0, chart_w, size)
        S.style_axes(ax, th)
        ends = []
        for curve, colour, width, name in (("curve_conventional", th.muted, S.HAIR_PT * 1.4, f"disc σ {CANON_SIGMA}"),
                                           ("curve_dipole", th.s(1), S.LINE_PT, "x-dipole")):
            ax.plot(d["z_curve"], m[curve], color=colour, linewidth=width, zorder=3)
            S.dot(ax, [zc], [float(np.interp(zc, d["z_curve"], m[curve]))], colour, th, 7.0, zorder=4)
            ends.append((FOCUS_RANGE_NM, float(m[curve][-1]), name))
        ax.set_xlim(-FOCUS_RANGE_NM, FOCUS_RANGE_NM)
        ax.set_ylim(0, 1.0)
        ax.set_yticks([0, 0.5, 1.0])
        ax.set_xticks([-FOCUS_RANGE_NM, 0, FOCUS_RANGE_NM])
        if r == 0:
            ax.tick_params(labelbottom=False)
        else:
            ax.set_xlabel("Focus (nm)")
        S.end_labels(ax, ends, th)
    return S.finish(fig, th)


def socs_focus_draw(d, th: S.Theme):
    return [_focus_frame(d, th, i) for i in range(len(d["z"]))]  # −400 → +400 nm; the holds are FOCUS_*_MS


register(FigureSpec(
    name="socs-focus-anim",
    group="imaging",
    subdir="anim",
    fmt="apng",
    still_frame=FOCUS_PLANES // 2,
    compute=socs_focus_frames_compute,
    draw=socs_focus_draw,
    alt="Animation through focus from -400 to +400 nm: the exact model's SOCS kernels change shape at every plane and "
        "the dipole image keeps its contrast, while the legacy kernel-phase model keeps its in-focus kernels and its "
        "contrast collapses and revives; a marker tracks contrast versus focus for both.",
    caption="<strong>Focus changes the kernels, not just the image.</strong> 65 nm lines on a 180 nm pitch, "
            "F<sub>2</sub> 157.63 nm, NA 0.75, x-dipole (σ<sub>c</sub> ≈ 0.58), −400 to +400 nm: the exact model "
            "rebuilds the kernels at every plane and the dipole keeps most of its contrast; the legacy KernelPhase "
            "model applies one on-axis phase per mask frequency and its contrast collapses and revives (thin grey: "
            "conventional σ 0.7). <em>Model: defocus / through-focus imaging ✅ (exact phase in the pupil per source "
            "point; 🔶 legacy KernelPhase, kept for comparison).</em>",
    pages=("pipeline.md",),
    requires=("illumination",),
    extra={"duration_ms": _focus_durations(FOCUS_PLANES)},
))


# ---------------------------------------------------------------------------
# 9. Four pupils at one Rayleigh unit of defocus (+ an opt-in multilayer pupil)
# ---------------------------------------------------------------------------

PUPIL_N = 385
Z9_WAVES = 0.05
#: Illustrative incidence-angle maps for the six mirrors of an NXE-class projection optic (centre, tilt, azimuth,
#: radial — degrees). User assumptions, not a ray trace of any design: the matrix grades the multilayer pupil 🔶.
MULTILAYER_MIRRORS = ((4.0, 1.5, 0.0, 0.8), (6.0, 2.0, 90.0, 1.0), (8.0, 1.5, 0.0, 0.8), (5.0, 1.5, 90.0, 0.8),
                      (7.0, 2.0, 0.0, 1.0), (6.0, 1.5, 90.0, 0.8))
PHASE_TICKS = ([-np.pi, 0, np.pi], ["−π", "0", "π"])


def _defocus_phase_exact(na: float, index: float, wavelength_nm: float, z_nm: float, rho: np.ndarray) -> np.ndarray:
    s = np.clip(na * rho / index, -1.0, 1.0)
    return 2 * np.pi * index / wavelength_nm * z_nm * (1 - np.sqrt(1 - s * s))


def _pupil_entry(key, title, optics, wavelength_nm, n, *, note=""):
    na = optics.numerical_aperture
    z = wavelength_nm / na ** 2
    P = np.asarray(optics.pupil_map(wavelength_nm, n=n, focus_nm=z))
    rho = np.linspace(-1, 1, n)
    RX, RY = np.meshgrid(rho, rho)
    R = np.hypot(RX, RY)
    inside = np.abs(P) > 0
    # a piston (the phase at the pupil centre, or at the innermost sample of an obscured pupil) changes no image
    ref = P[inside][np.argmin(R[inside])]
    rel = np.where(inside, np.angle(P * np.conj(ref) / abs(ref)), np.nan)
    return {"key": key, "title": title, "na": na, "index": optics.immersion_index, "obscuration": optics.central_obscuration,
            "wavelength_nm": wavelength_nm, "z_nm": z, "amp": np.abs(P), "phase": np.where(inside, np.angle(P), np.nan),
            "phase_rel": rel, "piston": float(np.angle(ref)), "inside": inside, "R": R, "note": note, "kind": optics.kind}


def four_pupils_compute(fast: bool):
    huv = native()
    n = 65 if fast else PUPIL_N
    rho = np.linspace(-1, 1, n)
    RX, RY = np.meshgrid(rho, rho)
    R = np.hypot(RX, RY)
    # (1) refractive NA 0.75 with 0.05 waves of Fringe Z9 (primary spherical); verify the convention against the plain pupil
    plain = huv.OpticsConfig(numerical_aperture=0.75, flare_fraction=0.0)
    ab = huv.OpticsConfig(numerical_aperture=0.75, flare_fraction=0.0)
    ab.add_aberration(9, Z9_WAVES)
    P0 = np.asarray(plain.pupil_map(F2_NM, n=n, focus_nm=0.0))
    P9 = np.asarray(ab.pupil_map(F2_NM, n=n, focus_nm=0.0))
    inside = np.abs(P0) > 0
    extra = np.angle(P9[inside] / P0[inside])
    z9 = (6 * R ** 4 - 6 * R ** 2 + 1)[inside]  # Fringe Z9, University of Arizona normalisation
    coeff = float(np.sum(extra * z9) / np.sum(z9 * z9))
    resid = float(np.abs(extra - coeff * z9).max())
    if abs(coeff - 2 * np.pi * Z9_WAVES) > 1e-9 or resid > 1e-9:
        raise AssertionError(f"add_aberration(9, {Z9_WAVES}) is not 2π·{Z9_WAVES}·(6ρ⁴−6ρ²+1): coeff {coeff:.6f}, residual {resid:.1e}")
    entries = [
        _pupil_entry("refractive", f"refractive, NA 0.75\n+ Z9 spherical\n{Z9_WAVES} λ", ab, F2_NM, n),
        _pupil_entry("high_na", "High-NA EUV\nNA 0.55\n0.2·NA obscuration\n(assumed)", huv.OpticsConfig.euv_high_na(), 13.5, n),
        _pupil_entry("schwarzschild", "Schwarzschild\nNA 0.33, R 0.67\n0.25 obscuration", huv.OpticsConfig.schwarzschild(numerical_aperture=0.33, obscuration_ratio=0.25), 13.5, n),
        _pupil_entry("zone_plate", "zone plate\nNA 0.34, Δr = 20 nm\nfirst order", huv.OpticsConfig.zone_plate(20.0, 13.5), 13.5, n),
    ]
    # the refractive pupil's phase must be Z9 + the exact defocus law; the others carry the exact defocus law alone
    for e in entries:
        law = _defocus_phase_exact(e["na"], e["index"], e["wavelength_nm"], e["z_nm"], e["R"])
        if e["key"] == "refractive":
            law = law + 2 * np.pi * Z9_WAVES * (6 * e["R"] ** 4 - 6 * e["R"] ** 2 + 1)
        d = np.angle(np.exp(1j * (e["phase"][e["inside"]] - law[e["inside"]])))
        if np.abs(d).max() > 1e-6:
            raise AssertionError(f"{e['key']}: pupil phase differs from the exact defocus law by {np.abs(d).max():.1e} rad")
        amps = np.unique(np.round(e["amp"][e["inside"]], 6))
        if len(amps) != 1:
            raise AssertionError(f"{e['key']}: expected one amplitude level inside the pupil, found {amps[:4]}")
        e["amp_level"] = float(amps[0])
        if e["obscuration"] > 0:
            hole = e["R"] < e["obscuration"] - 2.0 / n
            if np.any(e["amp"][hole] > 0):
                raise AssertionError(f"{e['key']}: amplitude inside the {e['obscuration']}·NA obscuration is not zero")
    # (5) opt-in multilayer pupil under an illustrative (assumed) angle map
    try:
        ml = huv.OpticsConfig.euv_nxe().with_multilayer_pupil([tuple(m) for m in MULTILAYER_MIRRORS])
        e = _pupil_entry("multilayer", "EUV NA 0.33 +\nmultilayer pupil,\nsix Mo/Si mirrors\n(assumed)", ml, 13.5, n,
                         note="assumed")
        if not np.all(np.isfinite(e["amp"])) or e["amp"].max() <= 0:
            raise ValueError("multilayer pupil amplitude is not finite")
        e["amp_level"] = float(e["amp"].max())
        entries.append(e)
    except Exception as exc:  # noqa: BLE001 - the fifth column is optional
        print(f"  note  optics-four-pupils: multilayer column skipped ({exc})")
    return {"entries": entries, "n": n, "z9_waves": Z9_WAVES, "z9_coeff": coeff, "z9_resid": resid}


def _pupil_maps(entry, axes, th: S.Theme):
    """Amplitude and phase of one pupil on two axes; returns the images (``None`` for a uniform amplitude)."""
    from matplotlib.colors import LinearSegmentedColormap  # noqa: PLC0415
    from matplotlib.patches import Circle  # noqa: PLC0415

    stroke = S.tokens.theme(th.name)["pupil_stroke"]["fill"]
    graded = entry["key"] == "multilayer"
    amp_ax, phase_ax = axes
    hole = dict(edgecolor=stroke, linewidth=S.HAIR_PT, linestyle=(0, (3, 2)))
    im_a = None
    if graded:
        # the ramp stops short of white so that the disc still has an edge on the light page
        cmap = LinearSegmentedColormap.from_list("huv_field_amp", S.field_cmap()(np.linspace(0.0, 0.8, 256)))
        im_a = amp_ax.imshow(np.where(entry["inside"], entry["amp"] / entry["amp_level"], np.nan), origin="lower",
                             extent=[-1, 1, -1, 1], cmap=cmap, vmin=0, vmax=1, interpolation="bilinear")
    else:  # one amplitude level inside, asserted in compute: a flat pupil in the site's pupil tint
        S.pupil_disk(amp_ax, th, sigma=1.0, rim=False)
        if entry["obscuration"] > 0:
            amp_ax.add_patch(Circle((0, 0), entry["obscuration"], facecolor=th.surface, zorder=3, **hole))
    im_p = phase_ax.imshow(entry["phase_rel"], origin="lower", extent=[-1, 1, -1, 1], cmap=S.diverging_cmap(th), vmin=-np.pi,
                           vmax=np.pi, interpolation="nearest")
    if entry["obscuration"] > 0:
        hole["edgecolor"] = th.axis
        phase_ax.add_patch(Circle((0, 0), entry["obscuration"], facecolor=th.surface, zorder=3, **hole))
    for im, ax in ((im_a, amp_ax), (im_p, phase_ax)):
        if im is not None:
            im.set_clip_path(Circle((0, 0), 1.0, transform=ax.transData))
    return im_a, im_p


def four_pupils_draw(d, th: S.Theme):
    fig, ground = S.canvas(452)
    size, step = 124, 145
    heads = {"refractive": ("Refractive", "NA 0.75", f"with {d['z9_waves']} λ of Z9"),
             "high_na": ("High-NA EUV", "NA 0.55", "0.2 obscured (assumed)"),
             "schwarzschild": ("Schwarzschild", "NA 0.33", "0.25 obscured"),
             "zone_plate": ("Zone plate", "NA 0.34", "Δr = 20 nm, first order"),
             "multilayer": ("EUV, six mirrors", "NA 0.33", "angles assumed")}
    S.heading(ground, 0, 18, "(a) Amplitude |P|", th)
    S.heading(ground, 0, 276, "(b) Phase at one Rayleigh unit of defocus, z = λ/NA²", th)
    stroke = S.tokens.theme(th.name)["pupil_stroke"]["fill"]
    for c, e in enumerate(d["entries"]):
        x0 = step * c
        axes = [S.place(fig, x0, y, size, size) for y in (88, 292)]
        im_a, im_p = _pupil_maps(e, axes, th)
        _unit_disc(axes[0], th, ticks=False, stroke=stroke if im_a is None else None)
        _unit_disc(axes[1], th, ticks=False)
        name, *details = heads[e["key"]]
        ground.text(x0 + size / 2, 42, name, ha="center", fontsize=S.SMALL_PT, color=th.ink, fontweight="semibold")
        for y, line in zip((58, 74), details):
            ground.text(x0 + size / 2, y, line, ha="center", fontsize=S.SMALL_PT, color=th.ink2)
        ground.text(x0 + size / 2, 232, f"{e['amp_level']:.2f}" if im_a is None else "relative to its maximum", ha="center",
                    fontsize=S.SMALL_PT, color=th.ink2)
        ground.text(x0 + size / 2, 436, f"z = {e['z_nm']:.0f} nm", ha="center", fontsize=S.SMALL_PT, color=th.ink2)
        if im_a is not None:
            S.colorbar(fig, im_a, axes[0], th, "", ticks=[0, 0.5, 1.0])
    bar = S.colorbar(fig, im_p, axes[1], th, "", ticks=PHASE_TICKS[0])
    bar.set_ticklabels(PHASE_TICKS[1])
    return fig


register(FigureSpec(
    name="optics-four-pupils",
    group="imaging",
    compute=four_pupils_compute,
    draw=four_pupils_draw,
    alt="Amplitude and phase maps of five pupils at one Rayleigh unit of defocus: a refractive NA 0.75 lens with Z9 "
        "spherical, the High-NA EUV ring with its assumed 0.2 NA obscuration, a Schwarzschild annulus, a uniform "
        "zone-plate pupil and an EUV pupil shaded by an assumed multilayer angle map.",
    caption="<strong>Five pupils at one Rayleigh unit of defocus: obscurations in amplitude, defocus in "
            "phase.</strong> At z = λ/NA², with the phase relative to the pupil centre: refractive NA 0.75 with 0.05 λ "
            "of Fringe Z9 spherical, High-NA EUV (assumed 0.2·NA obscuration), Schwarzschild, a first-order zone plate "
            "and the opt-in Mo/Si multilayer pupil (assumed six-mirror angle map). <em>Model: refractive projection "
            "optics (dry) ✅ · Zernike aberrations ✅ · EUV scanner projection optics (NA 0.33 / High-NA 0.55) 🔶 "
            "(obscuration assumed) · Schwarzschild reflective objective ✅ · Fresnel zone plate ✅ · EUV/BEUV multilayer "
            "pupil (opt-in) 🔶 (user-assumed angle map).</em>",
    pages=("optics.md",),
))


def four_pupils_hna_draw(d, th: S.Theme):
    """The High-NA column of ``optics-four-pupils`` on its own, amplitude beside phase, at a size that reads on a page."""
    e = next(x for x in d["entries"] if x["key"] == "high_na")
    fig, _ground = S.canvas(368)
    axes = [S.place(fig, 34 + 402 * k, 46, 270, 270) for k in (0, 1)]
    _im_a, im_p = _pupil_maps(e, axes, th)
    titles = (f"(a) Amplitude, |P| = {e['amp_level']:.2f}", f"(b) Phase at z = λ/NA² = {e['z_nm']:.0f} nm")
    for ax, title, stroke in zip(axes, titles, (S.tokens.theme(th.name)["pupil_stroke"]["fill"], None)):
        _unit_disc(ax, th, stroke=stroke)
        ax.set_title(title)
        ax.set_xlabel("Pupil x (units of NA)")
        ax.set_ylabel("Pupil y (units of NA)")
    bar = S.colorbar(fig, im_p, axes[1], th, "Phase (rad)", ticks=PHASE_TICKS[0])
    bar.set_ticklabels(PHASE_TICKS[1])
    return fig


register(FigureSpec(
    name="optics-four-pupils-high-na",
    group="imaging",
    compute=four_pupils_compute,
    draw=four_pupils_hna_draw,
    alt="Amplitude and phase of the High-NA EUV pupil at NA 0.55 at one Rayleigh unit of defocus: a ring with the "
        "assumed 0.2 NA central obscuration on the left, the exact defocus phase wrapping towards the rim on the right.",
    caption="<strong>The High-NA pupil the engine images through: a ring, and a phase that wraps towards the "
            "rim.</strong> Isotropic wafer-side pupil at NA 0.55 with the assumed 0.2·NA central obscuration (not a "
            "published figure); amplitude left, the exact defocus phase at z = λ/NA² ≈ 45 nm right, wrapped to (−π, "
            "π]. <em>Model: EUV scanner projection optics (NA 0.33 / High-NA 0.55) 🔶 (obscuration assumed; no "
            "anamorphic magnification, no mask 3D).</em>",
    pages=("future/high-na-and-hyper-na.md",),
))


# ---------------------------------------------------------------------------
# 10. The exact defocus phase and its paraxial limit
# ---------------------------------------------------------------------------

DEFOCUS_Z_NM = 100.0


def defocus_phase_compute(fast: bool):
    huv = native()
    n = 65 if fast else 257
    rho = np.linspace(0, 1, n)
    cases = (("na010", "NA 0.10, air", 0.10, 1.0, huv.OpticsConfig(numerical_aperture=0.10, flare_fraction=0.0)),
             ("na080", "NA 0.80, air", 0.80, 1.0, huv.OpticsConfig(numerical_aperture=0.80, flare_fraction=0.0)),
             ("na135", "NA 1.35, water n = 1.437", 1.35, 1.437, huv.OpticsConfig.immersion(numerical_aperture=1.35, immersion_index=1.437, flare_fraction=0.0)))
    curves = []
    m = 2 * n - 1  # pupil_map grid: odd, so ρ = 0 … 1 is exactly the right half of the centre row
    for key, label, na, index, optics in cases:
        P = np.asarray(optics.pupil_map(ARF_NM, n=m, focus_nm=DEFOCUS_Z_NM))
        row = P[m // 2, m // 2:]
        exact = _defocus_phase_exact(na, index, ARF_NM, DEFOCUS_Z_NM, rho)
        par = np.pi * DEFOCUS_Z_NM * na ** 2 * rho ** 2 / (index * ARF_NM)
        inside = np.abs(row) > 0
        d = np.angle(np.exp(1j * (np.angle(row)[inside] - exact[inside])))
        if np.abs(d).max() > 1e-6:
            raise AssertionError(f"{key}: pupil_map phase differs from the exact law by {np.abs(d).max():.1e} rad")
        curves.append({"key": key, "label": label, "na": na, "index": index, "rho": rho, "exact": exact, "paraxial": par,
                       "rim_error": float(1 - par[-1] / exact[-1]), "rim_exact": float(exact[-1]), "engine_max_diff": float(np.abs(d).max())})
    # relative rim error (1 − cosθ)/2 ≈ sin²θ/4 against NA, in air and in water
    na_air = np.linspace(0.05, 0.95, 91)
    na_water = np.linspace(0.05, 1.35, 131)
    err_air = (1 - np.sqrt(1 - na_air ** 2)) / 2
    err_water = (1 - np.sqrt(1 - (na_water / 1.437) ** 2)) / 2
    marks = {c["key"]: (c["na"], c["rim_error"]) for c in curves}
    if not (0.002 < marks["na010"][1] < 0.003 and 0.19 < marks["na080"][1] < 0.21):
        raise AssertionError(f"rim errors {marks} are not 0.25 % at NA 0.1 and 20 % at NA 0.8")
    s_dry, s_wet = 0.9, 0.9 / 1.437
    phi_dry = 2 * np.pi / ARF_NM * DEFOCUS_Z_NM * (1 - np.sqrt(1 - s_dry ** 2))
    phi_wet = 2 * np.pi * 1.437 / ARF_NM * DEFOCUS_Z_NM * (1 - np.sqrt(1 - s_wet ** 2))
    # the page quotes these two numbers (1.83 → 1.03 rad at NA·ρ = 0.9); pin them so the text cannot drift from the figure
    assert (round(float(phi_dry), 2), round(float(phi_wet), 2)) == (1.83, 1.03), (phi_dry, phi_wet)
    return {"curves": curves, "z_nm": DEFOCUS_Z_NM, "wavelength_nm": ARF_NM, "na_air": na_air, "err_air": err_air,
            "na_water": na_water, "err_water": err_water, "marks": marks, "phi_09": (phi_dry, phi_wet)}


def defocus_phase_draw(d, th: S.Theme):
    fig, ground = S.canvas(336)
    dash = (0, (4, 3))
    S.key_row(ground, 34, 12, [S.swatch(th.ink2, th), S.swatch(th.ink2, th, "dash")],
              ["exact phase", "its paraxial limit, π z NA²ρ²/(n λ)"], columnspacing=1.4)
    slots = {"na135": 1, "na080": 2, "na010": 3}
    ax1, ax2 = S.place(fig, 34, 74, 388, 214), S.place(fig, 488, 74, 284, 214)
    for ax in (ax1, ax2):
        S.style_axes(ax, th)
    names = {"na135": "NA 1.35 in water,\n{:.2f} rad at the rim", "na080": "NA 0.80 in air, {:.2f} rad",
             "na010": "NA 0.10 in air,\n{:.3f} rad"}
    for c in d["curves"]:
        x, colour = c["na"] * c["rho"], th.s(slots[c["key"]])  # NA·ρ = n sin θ, one axis for all three optics
        ax1.plot(x, c["exact"], color=colour, zorder=3)
        ax1.plot(x, c["paraxial"], color=colour, linestyle=dash, linewidth=S.HAIR_PT * 1.6, zorder=2)
        at = dict(na135=(-10, 0), na080=(-10, 4), na010=(4, 44))[c["key"]]
        S.note(ax1, (c["na"], c["rim_exact"]), names[c["key"]].format(c["rim_exact"]), th, *at, leader=c["key"] == "na010")
    # the same pupil position in air and in water
    ax1.plot([0.9, 0.9], d["phi_09"], color=th.muted, linewidth=S.HAIR_PT, zorder=2)
    S.dot(ax1, [0.9, 0.9], d["phi_09"], th.ink, th, 7.0, zorder=5)
    for y, name, dx, dy in zip(d["phi_09"], ("air", "water"), (-9, 9), (0, -7)):
        S.note(ax1, (0.9, y), f"{y:.2f} rad in {name}", th, dx, dy)
    ax1.set_xlim(0, 1.42)
    ax1.set_ylim(0, 3.2)
    ax1.set_yticks([0, 1, 2, 3])
    ax1.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4], ["0", "0.2", "0.4", "0.6", "0.8", "1.0", "1.2", "1.4"])
    ax1.set_xlabel("Pupil position NA·ρ = n sin θ")
    ax1.set_ylabel(f"Defocus phase at z = {d['z_nm']:.0f} nm (rad)")
    ax1.set_title("(a) Phase across the pupil")
    ax2.plot(d["na_air"], 100 * d["err_air"], color=th.s(2), zorder=3)
    ax2.plot(d["na_water"], 100 * d["err_water"], color=th.s(1), zorder=3)
    for key, dx, dy in (("na010", 2, 15), ("na080", -9, 4), ("na135", -9, 4)):
        na, err = d["marks"][key]
        S.dot(ax2, [na], [100 * err], th.s(slots[key]), th, zorder=5)
        S.note(ax2, (na, 100 * err), f"{100 * err:.2g} %", th, dx, dy)
    S.note(ax2, (d["na_air"][-1], 100 * d["err_air"][-1]), "air", th, -8)
    S.note(ax2, (1.12, float(np.interp(1.12, d["na_water"], 100 * d["err_water"]))), "water", th, 10, -3)
    ax2.set_xlim(0, 1.42)
    ax2.set_ylim(0, 40)
    ax2.set_yticks([0, 10, 20, 30, 40], ["0 %", "10 %", "20 %", "30 %", "40 %"])
    ax2.set_xticks([0, 0.5, 1.0], ["0", "0.5", "1.0"])
    ax2.set_xlabel("Numerical aperture")
    ax2.set_ylabel("Paraxial phase too low by")
    ax2.set_title("(b) Error at the rim")
    return fig


register(FigureSpec(
    name="optics-defocus-phase",
    group="imaging",
    compute=defocus_phase_compute,
    draw=defocus_phase_draw,
    alt="Defocus phase across the pupil at 100 nm defocus and 193.368 nm for NA 0.1 and 0.8 in air and NA 1.35 in "
        "water, exact against paraxial, 1.83 rad in air falling to 1.03 rad in water at pupil position 0.9; a second "
        "panel shows the paraxial rim error rising from 0.25 % at NA 0.1 to 20 % at NA 0.8.",
    caption="<strong>The paraxial defocus phase falls short at high NA.</strong> For 100 nm of defocus at 193.368 nm, "
            "the paraxial form is 0.25 % low at the pupil rim at NA 0.1 and 20 % low at NA 0.8. Water lowers the phase "
            "at the same NA·ρ, so immersion buys depth of focus. The curves match <code>OpticsConfig.pupil_map</code> "
            "to 1e-6 rad. <em>Model: defocus / through-focus imaging ✅ · immersion lithography (193i) ✅.</em>",
    pages=("optics.md",),
))


# ---------------------------------------------------------------------------
# 11. Your first image: the canonical run, drawn
# ---------------------------------------------------------------------------

FIRST_THRESHOLD = 0.3


def first_image_compute(fast: bool):
    import highuvlith as H  # noqa: PLC0415 - the public one-liner, exactly as getting-started example 1 calls it

    r = H.simulate_line_space(CANON_CD, CANON_PITCH, na=CANON_NA)
    aerial = r.aerial
    x = np.asarray(aerial.x_nm)
    inten = np.asarray(aerial.intensity, dtype=float)
    cut_x, cut = aerial.cross_section(0.0)
    cut_x, cut = np.asarray(cut_x), np.asarray(cut)
    feats = aerial.features(FIRST_THRESHOLD, "dark")
    if not feats:
        raise AssertionError("no dark line prints at the 0.3 threshold")
    left, right, width, centre = min(feats, key=lambda f: abs(f[3]))
    if r.cd_nm is None or abs(width - r.cd_nm) > 1e-9:
        raise AssertionError(f"printed CD {r.cd_nm} does not match the feature width {width}")
    c_direct = (inten.max() - inten.min()) / (inten.max() + inten.min())
    if abs(c_direct - r.contrast) > 1e-12:
        raise AssertionError(f"contrast {r.contrast} is not (Imax−Imin)/(Imax+Imin) = {c_direct}")
    return {
        "x": x, "y": np.asarray(aerial.y_nm), "intensity": inten, "cut_x": cut_x, "cut": cut,
        "contrast": float(r.contrast), "nils": float(r.nils), "cd_nm": float(r.cd_nm), "edges": (float(left), float(right)),
        "threshold": FIRST_THRESHOLD, "config": {k: r.config[k] for k in ("wavelength_nm", "na", "sigma", "pixel_nm", "grid_size", "field_nm")},
        "flare": 0.02, "pitch": CANON_PITCH, "cd": CANON_CD,
    }


def first_image_draw(d, th: S.Theme):
    from matplotlib.patches import Rectangle  # noqa: PLC0415

    fig, ground = S.canvas(396)
    p, cd = d["pitch"], d["cd"]
    left, width = 34, 520
    # three pictures on one x axis: the mask, the image it makes, and the intensity along x
    ax = S.place(fig, left, 28, width, 12)
    S.bare(ax)
    ax.set_xlim(-p, p)
    ax.set_ylim(0, 1)
    ax.add_patch(Rectangle((-p, 0), 2 * p, 1, facecolor=th.band, linewidth=0))
    for a, b in ((-p, -p + cd / 2), (-cd / 2, cd / 2), (p - cd / 2, p)):
        ax.add_patch(Rectangle((a, 0), b - a, 1, facecolor=th.ink2, linewidth=0))
    S.heading(ground, left, 18, "Mask", th)
    ground.text(left + width, 18, f"{cd:.0f} nm lines, {p:.0f} nm pitch", ha="right", fontsize=S.SMALL_PT, color=th.ink2)
    ax = S.place(fig, left, 74, width, 84)
    image = _twice(d["intensity"])
    im = ax.imshow(image, origin="lower", aspect="auto", extent=[-p, p, -p / 2, p / 2], cmap=S.field_cmap(), vmin=0, vmax=1.0,
                   interpolation="bilinear")
    S.image_axes(ax, th)
    ax.set_xticks([])
    ax.set_yticks([])
    S.heading(ground, left, 64, "Aerial image", th)
    S.colorbar(fig, im, ax, th, "", ticks=[0, 0.5, 1.0])
    ax = S.place(fig, left, 208, width, 140)
    S.style_axes(ax, th)
    xs, ys = between_samples(d["cut_x"], d["cut"], -p, p)
    ax.plot(xs, ys, color=th.s(1), zorder=3)
    a, b = d["edges"]
    ax.add_patch(Rectangle((a, 0), b - a, d["threshold"], facecolor=th.band, linewidth=0, zorder=1))
    ax.annotate("", xy=(a, 0.13), xytext=(b, 0.13), arrowprops=dict(arrowstyle="<->", color=th.ink, lw=S.HAIR_PT * 1.3,
                                                                    shrinkA=0, shrinkB=0, mutation_scale=7))
    S.note(ax, (b, 0.13), f"{d['cd_nm']:.1f} nm printed", th, 8, color=th.ink)
    S.limit_line(ax, d["threshold"], th, f"threshold {d['threshold']}", axis="y", where=0.26, side="left", va="top")
    ax.set_xlim(-p, p)
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_xticks([-180, -90, 0, 90, 180])
    ax.set_xlabel("x (nm)")
    ax.set_ylabel("Relative intensity (clear field = 1)")
    ax.set_title("Intensity along x")
    # what the call returns, beside the picture it is read from
    results = ((f"{d['contrast']:.3f}", "image contrast"), (f"{d['nils']:.2f}", "NILS at the line's edge"),
               (f"{d['cd_nm']:.1f} nm", "printed line width"))
    for y, (value, name) in zip((100, 190, 280), results):
        ground.text(642, y, value, fontsize=17, fontweight="semibold", color=th.ink)
        ground.text(642, y + 20, name, fontsize=S.SMALL_PT, color=th.ink2)
    return fig


register(FigureSpec(
    name="start-first-image",
    group="imaging",
    compute=first_image_compute,
    draw=first_image_draw,
    alt="The first run drawn on one x axis: a mask with 65 nm lines on a 180 nm pitch, its aerial image at 157.63 nm "
        "and NA 0.75, and the intensity along x, which falls below the 0.3 threshold over 41.2 nm; contrast 0.454, "
        "NILS 0.65.",
    caption="<strong>Your first image: the numbers the examples below print, drawn.</strong> 65 nm lines at 180 nm "
            "pitch, F<sub>2</sub> 157.63 nm, NA 0.75, σ 0.7 — the same run as <code>examples/sim.toml</code>; "
            "contrast, NILS and the printed CD at the 0.3 threshold are computed at figure time by the same call. "
            "<em>Model: Hopkins imaging (factorized TCC/SOCS) ✅; thin mask, 2 % uniform flare, no resist.</em>",
    pages=("getting-started.md", "python-api.md", "simulator/index.md"),
))
