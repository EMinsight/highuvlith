"""Optimization figures: ILT mask evolution, SRAF depth-of-focus gain, fragment-OPC convergence."""

from __future__ import annotations

import numpy as np
from matplotlib import patheffects
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon, Rectangle

import style as S
from common import FigureSpec, native, register, stated

# ---------------------------------------------------------------------------
# 1. ILT for a 2 x 2 contact array on a 193 nm immersion lens
# ---------------------------------------------------------------------------

ILT_GRID = (64, 5.0)
ILT_CD, ILT_PITCH, ILT_THRESHOLD = 60.0, 120.0, 0.25


def ilt_compute(fast: bool):
    huv = native()
    src, optics, grid = huv.SourceConfig.arf_laser(0.7), huv.OpticsConfig.immersion_193i(), huv.GridConfig(*ILT_GRID)
    target = np.asarray(huv.ilt_contact_target(ILT_CD, ILT_PITCH, ILT_PITCH, 2, 2, grid))
    # the engine takes its mask from the transmittance; the one given here only completes it
    engine = huv.SimulationEngine(src, optics, huv.mask_from_features(rects=[(0.0, 0.0, ILT_CD, ILT_CD)]), grid=grid, max_kernels=8)
    drawn = np.asarray(engine.compute_from_transmittance(target.astype(complex)).intensity)
    assert drawn.max() < ILT_THRESHOLD, "the caption says that openings of the target's size do not print"
    solve = dict(cost="resist", threshold=ILT_THRESHOLD, steepness=50.0, max_kernels=8)
    r = huv.optimize_ilt(src, optics, grid, target, max_iterations=40, binarization_weight=0.1, binarization_after=20,
                         snapshot_every=10, **solve)
    binary = np.asarray(r.binary_mask)
    stated(ILT_GRID[1] * np.sqrt(binary.sum() / np.pi), "83")  # the diameter of a circle as large as one of the four openings
    hist = {}
    for grad in ("adjoint", "proxy"):
        rr = huv.optimize_ilt(src, optics, grid, target, max_iterations=25, gradient=grad, **solve)
        hist[grad] = {"cost": np.asarray(rr.cost_history), "termination": rr.termination,
                      "misprinted": rr.pattern_error}
    assert hist["proxy"]["termination"] == "line_search_failed", "the note says that the line search fails"
    stated(hist["adjoint"]["cost"][0] / hist["adjoint"]["cost"][-1], "15")
    return {
        "target": target, "snapshots": [(it, np.asarray(m)) for it, m in r.snapshots],
        "binary_image": np.asarray(r.binary_aerial_image), "hist": hist,
    }


def ilt_draw(d, th: S.Theme):
    n, px = ILT_GRID
    half = n * px / 2
    ext = [-half, half, -half, half]
    xs = np.linspace(-half + px / 2, half - px / 2, n)
    outline = dict(levels=[0.5], linewidths=S.HAIR_PT * 1.3, linestyles=[(0, (3, 2))])
    snaps = d["snapshots"]
    fig, _ground = S.canvas(506)
    tiles = [("(a) Target", d["target"])]
    tiles += [(f"({letter}) Iteration {it}", mask) for letter, (it, mask) in zip("bcde", (*snaps[:3], snaps[-1]))]
    for k, (title, img) in enumerate(tiles):
        ax = S.place(fig, 42 + 140 * k, 46, 126, 126)
        im = ax.imshow(img, origin="lower", extent=ext, cmap=S.field_cmap(), vmin=0, vmax=1, interpolation="nearest")
        S.image_axes(ax, th)
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
    ax.contour(xs, xs, d["target"], colors=["#000000"], **outline)  # on the final mask: how far the openings outgrow it
    S.colorbar(fig, im, ax, th, "Transmission", ticks=[0, 0.5, 1])

    ax = S.place(fig, 42, 242, 220, 220)
    img = d["binary_image"]
    im = ax.imshow(img, origin="lower", extent=ext, cmap=S.field_cmap(), vmin=0, vmax=0.4, interpolation="bilinear")
    ax.contour(xs, xs, img, levels=[ILT_THRESHOLD], colors=[th.s(2)], linewidths=S.LINE_PT)
    ax.contour(xs, xs, d["target"], colors=["#ffffff"], **outline)
    S.note(ax, (0, -128), "printed contour, target dashed", th, color="#ffffff", path_effects=[])
    S.image_axes(ax, th)
    ax.set_xticks([-100, 0, 100])
    ax.set_yticks([-100, 0, 100])
    ax.set_xlabel("x (nm)")
    ax.set_ylabel("y (nm)")
    ax.set_title("(f) Printed, binary mask")
    S.colorbar(fig, im, ax, th, "Intensity", ticks=[0, 0.2, 0.4])

    ax = S.place(fig, 384, 242, 384, 220)
    S.style_axes(ax, th)
    adjoint, proxy = d["hist"]["adjoint"], d["hist"]["proxy"]
    for run, slot in ((adjoint, 1), (proxy, 2)):
        ax.plot(np.arange(len(run["cost"])), run["cost"], color=th.s(slot), zorder=3)
        S.dot(ax, [len(run["cost"]) - 1], [run["cost"][-1]], th.s(slot), th)
    S.note(ax, (len(proxy["cost"]) - 1, proxy["cost"][-1]), f"legacy proxy: the line search fails,\n{proxy['misprinted']} pixels misprinted",
           th, 10, -12)
    S.note(ax, (len(adjoint["cost"]) - 1, adjoint["cost"][-1]), f"exact adjoint, {adjoint['misprinted']} pixels misprinted", th, 0, 13, ha="right")
    ax.set_yscale("log")
    ax.set_ylim(0.005, 0.12)
    ax.set_yticks([0.005, 0.01, 0.02, 0.05, 0.1], ["0.005", "0.01", "0.02", "0.05", "0.1"])
    ax.minorticks_off()
    ax.set_xlim(0, 25)
    ax.set_xticks([0, 5, 10, 15, 20, 25])
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Cost (sigmoid-resist mismatch)")
    ax.set_title("(g) Two gradients")
    return fig


register(FigureSpec(
    name="optim-ilt-contacts",
    group="optim",
    compute=ilt_compute,
    draw=ilt_draw,
    alt="Inverse lithography for two-by-two contacts: the target, the mask after 0, 10 and 20 iterations with a faint "
        "halo growing round each contact, the final binary contacts, larger than the target, the printed contour on "
        "the target, and cost histories: the adjoint keeps descending, the proxy stalls.",
    caption="<strong>ILT enlarges the contacts until they print.</strong> Openings of 60 nm at 120 nm pitch (193 nm, water "
            "NA 1.35, σ 0.7; 8 kernels, 64 × 5 nm grid) do not print; ILT grows them to 83 nm, and after iteration 20 a "
            "penalty makes the mask binary. (g) The exact adjoint cuts the cost to 1/15; the legacy proxy, which ignores "
            "neighbouring pixels, stalls. <em>Model: ILT mask optimization ✅ "
            "(constant-threshold sigmoid resist; pixel mask, no MRC or polygon extraction) · immersion lithography ✅ "
            "(scalar).</em>",
    pages=("research-modules.md", "history/immersion-multipatterning.md", "python-api.md"),
    extra={"model_rows": {"immersion lithography": "Immersion lithography (193i)"}},
))


# ---------------------------------------------------------------------------
# 2. SRAF: isolated-line depth of focus with and without assists
# ---------------------------------------------------------------------------

SRAF_CD, SRAF_ILLUM = 80.0, ("annular", 0.5, 0.8)


def sraf_compute(fast: bool):
    huv = native()
    src = huv.SourceConfig.f2_laser(0.5)
    optics = huv.OpticsConfig(numerical_aperture=0.75)
    grid = huv.GridConfig(64, 12.0)
    field = 64 * 12.0
    bare = huv.mask_from_features(rects=[(0.0, 0.0, SRAF_CD, field)])
    thr = huv.dose_to_size_threshold(src, optics, bare, grid, SRAF_CD, max_kernels=16, illumination=SRAF_ILLUM)
    sraf = huv.insert_srafs(src, optics, bare, grid, SRAF_CD, 0.65, thr, defocus_nm=150.0, dose_excursion=0.08,
                            max_kernels=16, illumination=SRAF_ILLUM)
    dof = huv.compare_sraf_dof(src, optics, bare, sraf.mask, grid, SRAF_CD, focus_range_nm=300.0,
                               focus_steps=13 if fast else 25, max_kernels=16, illumination=SRAF_ILLUM)
    if not fast:
        assert {round(w) for (_x, _y, w, _h) in sraf.assists} == {29}, "the drawing names one width for all assists"
        stated(sraf.worst_margin, "0.28")
    return {"field": field, "assists": list(sraf.assists), "focus": np.asarray(dof.focus_nm),
            "cd0": np.asarray(dof.cd_without_nm), "cd1": np.asarray(dof.cd_with_nm), "dof0": dof.dof_without_nm,
            "dof1": dof.dof_with_nm, "gain": dof.gain, "windows": dof.windows_nm}


def sraf_draw(d, th: S.Theme):
    fig, _ground = S.canvas(392)
    half = d["field"] / 2

    ax = S.place(fig, 34, 30, 734, 28)
    ax.add_patch(Rectangle((-half, 0), 2 * half, 1, facecolor=th.band, edgecolor="none"))
    ax.add_patch(Rectangle((-SRAF_CD / 2, 0), SRAF_CD, 1, facecolor=th.ink2, edgecolor="none"))
    for (x, _y, w, _h) in d["assists"]:
        for shown in {x, x - d["field"], x + d["field"]}:  # the field is periodic: an assist on its edge shows on both sides
            if abs(shown) < half + w / 2:
                ax.add_patch(Rectangle((shown - w / 2, 0), w, 1, facecolor=th.s(2), edgecolor="none"))
            if abs(shown) < half - w:
                S.note(ax, (shown + w / 2, 0.5), "29 nm assist", th, 6, 0, path_effects=[])
    S.note(ax, (SRAF_CD / 2, 0.5), f"{SRAF_CD:.0f} nm line", th, 6, 0, path_effects=[])
    S.bare(ax)
    ax.set_xlim(-half, half)
    ax.set_ylim(0, 1)
    ax.set_xticks([-300, -200, -100, 0, 100, 200, 300])
    ax.set_xlabel("x (nm)")
    ax.set_title("(a) Mask, one period")

    ax = S.place(fig, 34, 156, 734, 190)
    S.style_axes(ax, th)
    low, high = SRAF_CD * 0.9, SRAF_CD * 1.1
    ax.axhspan(low, high, color=th.band, lw=0, zorder=0)
    S.note(ax, (d["focus"][0], high), "CD within ±10 %", th, 6, -5, path_effects=[])
    names = ((d["cd0"], 1, "without assists", -8), (d["cd1"], 2, "with assists", 8))
    for (cd, slot, name, dx), (lo, hi), y in zip(names, d["windows"], (65.0, 58.0)):
        ax.plot(d["focus"], cd, color=th.s(slot), zorder=3)
        S.dot(ax, d["focus"], np.where(cd < 40, np.nan, cd), th.s(slot), th, size_px=6.6)  # the narrowest lines are under the axis
        for edge in (lo, hi):
            ax.plot([edge, edge], [y, low], color=th.muted, linewidth=S.HAIR_PT, zorder=1)
        ax.annotate("", (lo, y), (hi, y), arrowprops=dict(arrowstyle="<->", color=th.s(slot), lw=S.HAIR_PT * 1.4, shrinkA=0, shrinkB=0,
                                                          mutation_scale=8))
        falling = (d["focus"] >= 0) & np.isfinite(cd)
        S.note(ax, (float(np.interp(-46.0, -cd[falling], d["focus"][falling])), 46.0), name, th, dx, 0)
    S.note(ax, (0, 65.0), f"depth of focus {d['dof0']:.0f} nm", th, 0, 3)
    S.note(ax, (0, 58.0), f"{d['dof1']:.0f} nm, {d['gain']:.2f} times as much", th, 0, -4)
    ax.set_xlim(d["focus"][0], d["focus"][-1])
    ax.set_ylim(40, 90)
    ax.set_yticks([40, 60, 80])
    ax.set_xlabel("Focus (nm)")
    ax.set_ylabel("Printed line width, CD (nm)")
    ax.set_title("(b) Line width through focus")
    return fig


register(FigureSpec(
    name="optim-sraf-dof",
    group="optim",
    compute=sraf_compute,
    draw=sraf_draw,
    alt="Top: an 80 nm isolated line with sub-resolution assist bars on each side. Bottom: printed line width "
        "versus focus without and with the assists; with assists the width stays within ten percent over a wider "
        "focus range.",
    caption="<strong>Assist features widen the focus window of an isolated line.</strong> The 80 nm line is imaged at "
            "157.63 nm (NA 0.75, annular σ 0.5–0.8). Rule-placed bars are shrunk or removed until none prints at "
            "±150 nm focus and ±8 % dose, with at least 28 % of the threshold to spare. Each mask is printed at its "
            "own dose-to-size. <em>Model: SRAF insertion 🔶 (heuristic rule deck + model print check; "
            "constant-threshold resist).</em>",
    pages=("research-modules.md",),
))


# ---------------------------------------------------------------------------
# 3. Fragment-based model OPC: a line end pulled back and corrected
# ---------------------------------------------------------------------------


def opc_compute(fast: bool):
    huv = native()
    src = huv.SourceConfig.f2_laser(0.6)
    optics = huv.OpticsConfig(numerical_aperture=0.75)
    grid = huv.GridConfig(64, 12.0)
    line = huv.mask_from_features(rects=[(0.0, 0.0, 90.0, 500.0)])
    thr = huv.dose_to_size_threshold(src, optics, line, grid, 90.0, max_kernels=12)
    o = huv.fragment_opc(src, optics, line, grid, thr, tolerance_nm=0.5, max_epe_tolerance_nm=1.0, max_kernels=12)
    o0 = huv.fragment_opc(src, optics, line, grid, thr, max_iterations=0, max_kernels=12)
    return {"thr": thr, "rms": np.asarray(o.epe_rms_history), "max": np.asarray(o.epe_max_history),
            "polygons": [list(p) for p in o.polygons], "image": np.asarray(o.final_image),
            "image0": np.asarray(o0.final_image), "converged": o.converged, "n": 64, "px": 12.0}


def opc_draw(d, th: S.Theme):
    n, px = d["n"], d["px"]
    half = n * px / 2
    along = np.linspace(-half + px / 2, half - px / 2, n)
    fig, ground = S.canvas(316)
    # the line lies on its side: its length runs to the right, both directions at one scale
    ax = S.place(fig, 42, 74, 396, 192)
    im = ax.imshow(d["image"].T, origin="lower", extent=[-half, half, -half, half], cmap=S.field_cmap(), vmin=0, vmax=1.1,
                   aspect="auto", interpolation="bilinear")
    # bright lines on the dark field in both schemes; their dark casing carries them on a light card, in the key
    dark, cased = ([patheffects.withStroke(linewidth=w, foreground="#0b0b0b")] for w in (S.HAIR_PT * 3.2, S.LINE_PT + S.HAIR_PT * 1.6))
    drawn = dict(linewidth=S.HAIR_PT * 1.3, linestyle=(0, (3, 2)), path_effects=dark)
    bright = S.ON_FIELD.s
    ax.add_patch(Rectangle((-250, -45), 500, 90, fill=False, edgecolor="#ffffff", **drawn))
    for polygon in d["polygons"]:
        ax.add_patch(Polygon([(y, x) for x, y in polygon], closed=True, fill=False, edgecolor=bright(4), linewidth=S.LINE_PT))
    for image, slot in ((d["image0"], 2), (d["image"], 3)):
        ax.contour(along, along, image.T, levels=[d["thr"]], colors=[bright(slot)], linewidths=S.LINE_PT)
    S.image_axes(ax, th)
    ax.set_xlim(-330, 330)
    ax.set_xticks([-250, 0, 250])
    ax.set_ylim(-160, 160)
    ax.set_yticks([-100, 0, 100])
    ax.set_xlabel("Along the line (nm)")
    ax.set_ylabel("Across the line (nm)")
    ax.set_title("(a) A 90 × 500 nm line")
    S.colorbar(fig, im, ax, th, "Intensity after OPC", ticks=[0, 0.5, 1])
    key = [S.swatch(bright(slot), th) for slot in (4, 2, 3)]
    for swatch in key:
        swatch.set_path_effects(cased)
    S.key_row(ground, 42, 12, [Line2D([], [], color="#ffffff", **drawn), *key],
              ["drawn line", "corrected mask", "printed before OPC", "printed after OPC"])

    ax = S.place(fig, 544, 74, 164, 192)
    S.style_axes(ax, th)
    steps = np.arange(len(d["rms"]))
    for color, errors in zip(S.ordinal(th, 2), (d["rms"], d["max"])):
        ax.plot(steps, errors, color=color, zorder=3)
        S.dot(ax, steps, errors, color, th, size_px=7)
        S.note(ax, (0, errors[0]), f"{errors[0]:.1f}", th, 9, 5)
    S.end_labels(ax, [(steps[-1], d["max"][-1], f"max {d['max'][-1]:.2f}"), (steps[-1], d["rms"][-1], f"rms {d['rms'][-1]:.2f}")], th)
    ax.set_yscale("log")
    ax.set_ylim(0.2, 40)
    ax.set_yticks([0.3, 1, 3, 10, 30], ["0.3", "1", "3", "10", "30"])
    ax.minorticks_off()
    ax.set_xlim(-0.2, steps[-1])
    ax.set_xticks([0, 2, 4, 6])
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Edge placement error (nm)")
    ax.set_title("(b) Convergence")
    return fig


register(FigureSpec(
    name="optim-opc-epe",
    group="optim",
    compute=opc_compute,
    draw=opc_draw,
    alt="A short line, lying on its side, after optical proximity correction: the drawn line, the corrected polygon "
        "extended at both ends and the printed contours before and after correction (left); maximum and rms edge-placement "
        "error falling from about 27 and 9 nm to below 1 nm in six iterations (right).",
    caption="<strong>Model-based OPC pulls the line ends back out.</strong> The 90 × 500 nm line is imaged at "
            "157.63 nm (NA 0.75, σ 0.6) and printed at the dose-to-size of its centre. Each edge fragment moves by "
            "damped feedback on its edge-placement error, measured on the aerial image. Uncorrected, the line ends "
            "pull back by tens of nanometres. <em>Model: OPC (rule, uniform model, fragment model) ✅ (aerial-image "
            "threshold; corners slaved, no MRC beyond bias clamp, jog cleanup and grid snap).</em>",
    pages=("research-modules.md",),
))
