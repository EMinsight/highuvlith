"""Raster animations of the imaging engine: through focus and TE against TM.

Both are ports of ``examples/generate_demo.py`` sequences 1 and 2 into the figure registry:
``compute(fast)`` runs the engine once and keeps plain arrays (the physical asserts live
here, so ``make_all.py --verify --group anim`` exercises them without drawing); ``draw``
returns a list of page canvases, which ``style.write_frames`` turns into the APNG
(``-anim-<theme>.png``) and the designed still (``-still-<theme>.png``).

* ``through-focus`` — 90 nm lines on a 180 nm pitch, F₂ 157.63 nm, NA 0.75 (k₁ ≈ 0.43),
  conventional σ 0.7 against an x-dipole at σ_c = λ/(2pNA) ≈ 0.58, 48 planes from
  0 → +500 → −500 → 0 nm. The engine construction is the one ``getting-started.md``'s
  "Through focus" example uses (:func:`through_focus_engines`), so the contrasts the frames
  print at −500, 0 and +500 nm are the numbers that example records.
* ``through-focus-rest`` — the resting frame (best focus) as a static 2× figure for the
  pages that show the still rather than the animation (``pipeline.md``).
* ``te-tm-anim`` — dense 1:1 lines under an ArF x-dipole (σ 0.8) at pitch λ/(1.6·NA), so the
  two orders meet at sin θ = 0.8·NA; the NA sweeps 0.5 → 0.95; TE (y), TM (x) and
  unpolarized cross-sections from ``SimulationEngine(…, vector=VectorSettings(polarization))``
  with the two-beam closed forms overlaid.
"""

from __future__ import annotations

import numpy as np

import style as S
from common import FigureSpec, native, register

F2_NM = 157.63
ARF_NM = 193.368

# ---------------------------------------------------------------------------
# through-focus
# ---------------------------------------------------------------------------

TF_CD, TF_PITCH, TF_NA, TF_SIGMA = 90.0, 180.0, 0.75, 0.7
TF_SIGMA_C = F2_NM / (2 * TF_PITCH * TF_NA)  # the x-dipole pole centre, λ/(2pNA) ≈ 0.584
TF_RECORDED = (-500.0, 0.0, 500.0)  # the planes the getting-started example prints
TF_FRAMES = 48
TF_CURVE_PLANES = 101


def through_focus_engines(huv):
    """The two engines of the getting-started "Through focus" example — byte for byte the same construction.

    ::

        optics = huv.OpticsConfig(numerical_aperture=0.75, flare_fraction=0.0)
        mask = huv.MaskConfig.line_space(90.0, 180.0)
        grid = huv.GridConfig(size=128, pixel_nm=360.0 / 128)          # two periods, commensurate
        sigma_c = 157.63 / (2 * 180.0 * 0.75)                            # λ / (2 · pitch · NA) ≈ 0.58
        conventional = huv.SourceConfig.f2_laser(0.7)
        dipole = huv.SourceConfig.f2_laser().with_illumination("dipole", sigma_c, 0.1, 0.0)
        engine = huv.SimulationEngine(source, optics, mask, grid=grid)
    """
    optics = huv.OpticsConfig(numerical_aperture=TF_NA, flare_fraction=0.0)
    mask = huv.MaskConfig.line_space(TF_CD, TF_PITCH)
    grid = huv.GridConfig(size=128, pixel_nm=2 * TF_PITCH / 128)
    conventional = huv.SourceConfig.f2_laser(TF_SIGMA)
    dipole = huv.SourceConfig.f2_laser().with_illumination("dipole", TF_SIGMA_C, 0.1, 0.0)
    return [
        ("conventional σ 0.7", huv.SimulationEngine(conventional, optics, mask, grid=grid)),
        (f"x-dipole σ_c {TF_SIGMA_C:.2f}", huv.SimulationEngine(dipole, optics, mask, grid=grid)),
    ]


def _tf_sweep(n: int) -> np.ndarray:
    """0 → +500 → −500 → 0 nm without repeated end points (frame 0 = best focus, the designed still)."""
    a, b = n // 4, n // 2
    return np.concatenate([np.linspace(0, 500, a, endpoint=False), np.linspace(500, -500, b, endpoint=False),
                           np.linspace(-500, 0, n - a - b, endpoint=False)])


_TF_CACHE: dict = {}


def through_focus_compute(fast: bool):
    key = bool(fast)
    if key in _TF_CACHE:
        return _TF_CACHE[key]
    huv = native()
    sweep = _tf_sweep(12 if fast else TF_FRAMES)
    curve_z = np.linspace(-500.0, 500.0, 11 if fast else TF_CURVE_PLANES)
    out = {"focus": sweep, "curve_z": curve_z, "panels": {}, "recorded": {}, "sigma_c": TF_SIGMA_C}
    vmax = 0.0
    for name, eng in through_focus_engines(huv):
        planes = eng.compute_through_focus([float(z) for z in sweep])
        curve = np.array([p.image_contrast() for p in eng.compute_through_focus([float(z) for z in curve_z])])
        recorded = [p.image_contrast() for p in eng.compute_through_focus(list(TF_RECORDED))]
        images = [np.asarray(p.intensity, dtype=float).copy() for p in planes]
        cuts = [np.asarray(p.cross_section(0.0)[1], dtype=float).copy() for p in planes]
        out["panels"][name] = {
            "images": images, "cuts": cuts, "x": np.asarray(planes[0].x_nm, dtype=float).copy(),
            "contrast": np.array([p.image_contrast() for p in planes]), "curve": curve,
        }
        out["recorded"][name] = recorded
        vmax = max(vmax, max(float(im.max()) for im in images))
    out["vmax"] = vmax
    # physical asserts: best focus is the maximum; symmetric in z; the dipole keeps its contrast
    conv, dip = list(out["recorded"].values())
    assert abs(conv[0] - conv[2]) < 0.01 and abs(dip[0] - dip[2]) < 0.01, "exact defocus is symmetric in z for a symmetric source"
    assert conv[1] > 0.5 and conv[0] < 0.05, f"conventional σ 0.7: best focus {conv[1]:.3f}, ±500 nm {conv[0]:.3f}"
    assert dip[1] > 0.85 and dip[0] > 0.5, f"dipole: best focus {dip[1]:.3f}, ±500 nm {dip[0]:.3f}"
    for name, p in out["panels"].items():
        assert abs(float(p["curve"].max()) - out["recorded"][name][1]) < 0.02, f"{name}: best focus is not the curve maximum"
    _TF_CACHE[key] = out
    return out


#: The panel names, and the top of the intensity axes and of the colour ramp (clear field = 1).
TF_NAMES = ("Conventional σ 0.7", f"x-dipole σ$_c$ {TF_SIGMA_C:.2f}")
TF_TOP = 0.7


def _signed(value: float) -> str:
    """``+125``, ``−500`` or ``0``, with a true minus sign."""
    return "0" if abs(value) < 0.5 else f"{value:+.0f}".replace("-", "−")


def through_focus_frame(d, th: S.Theme, i: int):
    """One plane: the image and its cut for each source, and the contrast of both against focus."""
    fig, ground = S.canvas(344)
    focus = float(d["focus"][i])
    S.heading(ground, 34, 18, f"Defocus {_signed(focus)} nm", th)
    cx = S.place(fig, 530, 58, 164, 238)
    S.style_axes(cx, th)
    cx.axvline(focus, color=th.ink2, linewidth=S.HAIR_PT * 1.3, zorder=2)
    ends = []
    for slot, (name, p) in enumerate(d["panels"].items(), start=1):
        x0, color, x = (34, 266)[slot - 1], th.s(slot), p["x"]
        half = (x[-1] - x[0] + x[1] - x[0]) / 2
        ground.text(x0, 49, f"{TF_NAMES[slot - 1]}: contrast {p['contrast'][i]:.2f}", fontsize=S.SMALL_PT, color=th.ink2)
        # the lines do not change along y: a strip of the image is enough
        ax = S.place(fig, x0, 58, 208, 64)
        ax.imshow(p["images"][i], cmap=S.field_cmap(), vmin=0, vmax=TF_TOP, origin="lower", extent=[-half, half] * 2,
                  aspect="auto")
        ax.set_ylim(-half * 64 / 208, half * 64 / 208)
        S.image_axes(ax, th)
        ax.set_xticks([])
        ax.set_yticks([])
        bx = S.place(fig, x0, 150, 208, 146)
        S.style_axes(bx, th)
        ground.text(x0, 142, "Intensity along x (clear field = 1)", fontsize=S.SMALL_PT, color=th.ink2)
        bx.plot(x, p["cuts"][i], color=color, zorder=3)
        bx.set_xlim(-half, half)
        bx.set_ylim(0, TF_TOP)
        bx.set_xticks([-90, 0, 90])
        bx.set_yticks([0, 0.2, 0.4, 0.6])
        bx.tick_params(labelleft=slot == 1)
        bx.set_xlabel("x (nm)")
        cx.plot(d["curve_z"], p["curve"], color=color, zorder=3)
        for z, c in zip(TF_RECORDED, d["recorded"][name]):
            S.dot(cx, [z], [c], color, th, size_px=7.0, zorder=4, filled=False)
            under = z != 0 and slot == 2  # the dipole's curve comes down to its outer planes: room only below them
            S.note(cx, (z, c), f"{c:.2f}", th, 0, -9 if under else 9, va="top" if under else "bottom",
                   ha=("left", "center", "right")[1 + int(np.sign(z))])
        S.dot(cx, [focus], [p["contrast"][i]], color, th, zorder=5)
        ends.append((d["curve_z"][-1], p["curve"][-1], ("conventional", "x-dipole")[slot - 1]))
    # the colour scale of the images stands on the intensity axis
    ramp = S.place(fig, 482, 150, 7, 146)
    ramp.imshow(np.linspace(0, 1, 146)[:, None], cmap=S.field_cmap(), origin="lower", aspect="auto")
    S.bare(ramp)
    ground.text(530, 49, "Image contrast", fontsize=S.SMALL_PT, color=th.ink2)
    S.end_labels(cx, ends, th)
    cx.set_xlim(-500, 500)
    cx.set_ylim(0, 1.0)
    cx.set_xticks([-500, 0, 500])
    cx.set_yticks([0, 0.5, 1.0])
    cx.set_xlabel("Defocus (nm)")
    return S.finish(fig, th)


def through_focus_draw(d, th: S.Theme):
    return [through_focus_frame(d, th, i) for i in range(len(d["focus"]))]


def through_focus_rest_draw(d, th: S.Theme):
    return through_focus_frame(d, th, 0)


TF_CAPTION = ("<strong>Defocus erases the conventional image's contrast; the dipole keeps most of it.</strong> 90 nm "
              "lines on a 180 nm pitch at 157.63 nm, NA 0.75 (k<sub>1</sub> ≈ 0.43), from −500 to +500 nm of defocus: "
              "a strip of each image over its cut, on one intensity scale, and the contrast of both against focus. "
              "Hollow dots: the three planes that the example above prints. <em>Model: defocus / through-focus "
              "imaging ✅ (exact non-paraxial phase in the pupil per source point) · scalar, thin mask, no flare, no "
              "resist.</em>")

register(FigureSpec(
    name="through-focus",
    group="anim",
    compute=through_focus_compute,
    draw=through_focus_draw,
    alt="Animated focus sweep of 90 nm lines at 180 nm pitch, F2 157.63 nm, NA 0.75: the aerial image and its cut under "
        "conventional sigma 0.7 lose nearly all contrast by 500 nm of defocus while an x-dipole keeps most of it; a third "
        "panel traces contrast against focus for both with a moving marker.",
    caption=TF_CAPTION,
    pages=("getting-started.md",),
    subdir="anim",
    fmt="apng",
    still_frame=0,
    extra={"duration_ms": 100},
))

register(FigureSpec(
    name="through-focus-rest",
    group="anim",
    compute=through_focus_compute,
    draw=through_focus_rest_draw,
    alt="Best focus of 90 nm lines at 180 nm pitch, F2 157.63 nm, NA 0.75: the aerial image and its cut under conventional "
        "sigma 0.7 (contrast 0.59) and under an x-dipole (0.90), with the contrast-against-focus curves of both beside them.",
    caption=("<strong>At best focus the dipole already images with more contrast than conventional σ 0.7.</strong> 90 "
             "nm lines on a 180 nm pitch at 157.63 nm, NA 0.75: conventional σ 0.7 on the left, an x-dipole at "
             "σ<sub>c</sub> ≈ 0.58 in the middle; the curves at right show how each loses contrast with defocus "
             "(the animation plays on the getting-started page). <em>Model: defocus / through-focus imaging ✅ · scalar, "
             "thin mask, no flare, no resist.</em>"),
    pages=("pipeline.md",),
    subdir="anim",
    fmt="png",
))


# ---------------------------------------------------------------------------
# te-tm-anim
# ---------------------------------------------------------------------------

TT_SIGMA_C, TT_POLE = 0.8, 0.08
TT_NA_LO, TT_NA_HI = 0.5, 0.95
TT_NA_ZERO = 1.0 / (TT_SIGMA_C * np.sqrt(2.0))  # sin θ = 0.8·NA = 1/√2: TM fringe contrast zero
#: polarization, its name in the key, its label at the curve, and the x (px) of its place in the key row
TT_POLS = (("y", "TE, along the lines", "TE", 34), ("x", "TM, across the lines", "TM", 262),
           ("unpolarized", "unpolarized", "unpolarized", 500))


def _tt_nas(fast: bool) -> np.ndarray:
    base = np.linspace(TT_NA_LO, TT_NA_HI, 6 if fast else 23)
    return np.array(sorted(set(np.round(base, 4)) | {round(float(TT_NA_ZERO), 4)}))


def _tt_two_beam_visibility() -> float:
    """Point-dipole two-beam contrast of a 1:1 grating: orders 0 and +1 with amplitudes c₀ = 1/2, |c₁| = 1/π."""
    c0, c1 = 0.5, 1.0 / np.pi
    return float(2 * c0 * c1 / (c0 * c0 + c1 * c1))


def te_tm_compute(fast: bool):
    huv = native()
    nas = _tt_nas(fast)
    src = huv.SourceConfig.arf_laser().with_illumination("dipole", TT_SIGMA_C, TT_POLE, 0.0)
    out = {"na": nas, "pol": {pol: {"contrast": [], "x": [], "cut": []} for pol, *_ in TT_POLS}, "pitch": []}
    for na in nas:
        pitch = ARF_NM / (2 * TT_SIGMA_C * float(na))  # the ±1 orders of the pole meet at sin θ = 0.8·NA
        out["pitch"].append(pitch)
        optics = huv.OpticsConfig(numerical_aperture=float(na), flare_fraction=0.0)
        mask = huv.MaskConfig.line_space(pitch / 2, pitch)
        grid = huv.GridConfig(size=128, pixel_nm=2 * pitch / 128)
        for pol, *_ in TT_POLS:
            eng = huv.SimulationEngine(src, optics, mask, grid=grid, max_kernels=40, source_points_per_axis=41,
                                       vector=huv.VectorSettings(polarization=pol))
            img = eng.compute_aerial_image()
            x, cut = img.cross_section(0.0)
            out["pol"][pol]["contrast"].append(img.image_contrast())
            out["pol"][pol]["x"].append(np.asarray(x, dtype=float) / pitch)
            out["pol"][pol]["cut"].append(np.asarray(cut, dtype=float).copy())
    for pol, *_ in TT_POLS:
        out["pol"][pol]["contrast"] = np.array(out["pol"][pol]["contrast"])
    # the two-beam closed forms on a fine NA grid (point dipole: sin θ = 0.8·NA)
    fine = np.linspace(TT_NA_LO, TT_NA_HI, 91)
    v_te = _tt_two_beam_visibility()
    cos2t = 1 - 2 * (TT_SIGMA_C * fine) ** 2
    out["closed"] = {"na": fine, "y": np.full_like(fine, v_te), "x": v_te * np.abs(cos2t),
                     "unpolarized": v_te * np.abs(1 + cos2t) / 2}
    out["na_zero"] = float(TT_NA_ZERO)
    # physical asserts
    te, tm, un = (out["pol"][p]["contrast"] for p in ("y", "x", "unpolarized"))
    assert te.min() > 0.8, f"TE contrast should stay high: min {te.min():.3f}"
    iz = int(np.argmin(np.abs(nas - TT_NA_ZERO)))
    assert tm[iz] < 0.08, f"TM contrast at NA {nas[iz]:.3f} should vanish: {tm[iz]:.3f}"
    assert abs(float(nas[int(np.argmin(tm))]) - TT_NA_ZERO) < 0.03, "the TM zero should sit at sin θ = 1/√2"
    below = nas < TT_NA_ZERO - 0.02
    assert np.all(un[below] < te[below]) and np.all(un[below] > tm[below]), "unpolarized light sits between TE and TM"
    assert abs(te.mean() - v_te) < 0.06, f"engine TE {te.mean():.3f} vs the two-beam closed form {v_te:.3f}"
    return out


def te_tm_frame(d, th: S.Theme, i: int):
    """One NA: the three images over two periods, and their contrast up to this NA against the closed forms."""
    fig, ground = S.canvas(338)
    na = float(d["na"][i])
    S.heading(ground, 34, 18, f"NA {na:.2f}: the two beams cross at {2 * np.degrees(np.arcsin(TT_SIGMA_C * na)):.0f}°", th)
    ax = S.place(fig, 34, 82, 336, 208)
    bx = S.place(fig, 436, 82, 262, 208)
    for a, x, unit in ((ax, 34, "Intensity over two periods (clear field = 1)"), (bx, 436, "Image contrast")):
        S.style_axes(a, th)
        ground.text(x, 73, unit, fontsize=S.SMALL_PT, color=th.ink2)
    ends = []
    for slot, (pol, label, short, x) in enumerate(TT_POLS, start=1):
        p, color = d["pol"][pol], th.s(slot)
        S.key_row(ground, x, 42, [S.swatch(color, th)], [f"{label}: contrast {p['contrast'][i]:.2f}"])
        ax.plot(p["x"][i], p["cut"][i], color=color, zorder=3)
        bx.plot(d["closed"]["na"], d["closed"][pol], color=th.ink2, linewidth=S.HAIR_PT * 1.3, linestyle=(0, (1.5, 2.5)),
                zorder=2)
        bx.plot(d["na"][: i + 1], p["contrast"][: i + 1], color=color, zorder=3)
        S.dot(bx, [na], [p["contrast"][i]], color, th, zorder=5)
        ends.append((TT_NA_HI, d["closed"][pol][-1], short))
    S.pointers(bx, [d["na_zero"]], [th.s(2)], th)
    S.end_labels(bx, ends, th)
    ax.set_xlim(-1, 1)
    ax.set_ylim(0, 0.8)
    ax.set_xticks([-1, -0.5, 0, 0.5, 1])
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
    ax.set_xlabel("x / pitch")
    bx.set_xlim(TT_NA_LO, TT_NA_HI)
    bx.set_ylim(0, 1.0)
    bx.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9])
    bx.set_yticks([0, 0.5, 1.0])
    bx.set_xlabel("Numerical aperture, image in air")
    return S.finish(fig, th)


def te_tm_draw(d, th: S.Theme):
    return [te_tm_frame(d, th, i) for i in range(len(d["na"]))]


register(FigureSpec(
    name="te-tm-anim",
    group="anim",
    compute=te_tm_compute,
    draw=te_tm_draw,
    alt="Animated NA sweep from 0.5 to 0.95 for dense 1:1 lines under an ArF x-dipole: the TE cut keeps contrast 0.90, "
        "the TM cut falls to zero near NA 0.88 and recovers reversed, unpolarized sits between; a second panel traces "
        "contrast against NA with the two-beam closed forms dotted.",
    caption=("<strong>As the NA grows, TE keeps its contrast and TM collapses.</strong> Dense 1:1 lines at 193.368 nm "
             "under an x-dipole at σ 0.8; the pitch shrinks as λ/(1.6 NA), so that the two beams always meet at "
             "sin θ = 0.8 NA. TM follows |cos 2θ| and vanishes where they cross at 90° (triangle, NA 0.88); "
             "unpolarized light sits between. Dotted: the two-beam closed forms. <em>Model: vector (polarized) high-NA "
             "imaging ✅ — thin mask, image in air, no film, source on a 41 × 41 grid.</em>"),
    pages=("vector-imaging.md",),
    subdir="anim",
    fmt="apng",
    still_frame=23,
    extra={"duration_ms": 150},
))
