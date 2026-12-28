"""Heralded ghost lithography figures (group ``ghost``): the entanglement witness, the Poisson and the counted
exposure, the dose noise against the address blur, and the current ladder of the two assumed writers.

Every number drawn here comes from ``highuvlith`` (``PairSource``, ``HeraldedWriter``, ``epr_witness``,
``noise_variance_ratio``, ``shot_noise_edge_sigma_nm``, ``simulate_counted_exposure``,
``simulate_ghost_lithography``) and is asserted in ``compute()`` against the numbers the pages print, so
``make_all.py --verify --group ghost`` checks the figures without drawing them. The few published values
that the API does not store (the error bars of the journal widths, the preprint widths, the multi-beam
writer's current) are named constants below with their source.

Honesty rules of the capability (🧪): no heralded electron writer exists and nothing has been written with
heralded electrons; the experiment (Preimesberger et al., Nature Physics 2026) demonstrated entanglement and
ghost IMAGING. Every writer shown is an assumed design point, and every sampled panel is one seeded run.
"""

from __future__ import annotations

import math

import numpy as np
from matplotlib.patches import Rectangle

import style as S
from common import FigureSpec, native, register

GROUP = "ghost"
MODEL = "Heralded ghost lithography (electron–photon pairs) 🧪"
ELECTRON_CHARGE_C = 1.602176634e-19
#: 300 mm wafer area in cm² (π·15²), as ghost.rs' WAFER_300MM_AREA_CM2.
WAFER_CM2 = math.pi * 15.0 ** 2
SECONDS_PER_YEAR = 3.15576e7

#: Preimesberger et al., Nat. Phys. (2026), doi:10.1038/s41567-026-03506-x: the journal widths' 1σ errors
#: (the widths themselves come from PairSource.tu_wien_2026()).
JOURNAL_ERR_NM, JOURNAL_ERR_PER_UM = 44.0, 0.009
#: The same article's preprint, arXiv:2504.13163 (April 2025): widths whose product is 0.502 ± 0.047.
PREPRINT_NM, PREPRINT_PER_UM = 1448.0, 0.489
#: The preprint's reported variance product (its widths are rounded; their product, 0.5014, is within rounding of it).
PREPRINT_REPORTED = 0.502
#: The alternatives page's [17]: a multi-beam mask writer delivers a total of up to 1 µA (published, not modelled).
MULTI_BEAM_A = 1e-6


def _huv():
    native()  # the helpful error when the extension is missing
    import highuvlith  # noqa: PLC0415 — simulate_ghost_lithography is the api.py wrapper the page documents

    return highuvlith


def _dq(writer, **kw) -> dict[str, float]:
    return {name: value for name, value, *_ in writer.derived_quantities(**kw)}


def _model(qualifier: str) -> str:
    return f"<em>Model: {MODEL} ({qualifier}).</em>"


# ---------------------------------------------------------------------------
# 1. The entanglement witness plane
# ---------------------------------------------------------------------------


def _rejected(huv, src, dx: float, dk: float) -> bool:
    """Whether PairSource refuses these widths for ``src``'s optics (it enforces the two uncertainty floors)."""
    try:
        huv.PairSource(src.electron_energy_kev, src.beam_current_pa, src.photon_wavelength_nm, src.pair_probability,
                       position_correlation_nm=dx, momentum_correlation_per_um=dk,
                       illuminated_radius_um=src.illuminated_radius_um, collection_na=src.collection_na)
    except ValueError:
        return True
    return False


def _edge(reject) -> float:
    """The smallest accepted value of a monotone validation (bisection in log space)."""
    lo, hi = 1e-6, 1e6           # rejected, accepted
    assert reject(lo) and not reject(hi), "PairSource validation does not bracket a floor"
    for _ in range(80):
        mid = math.sqrt(lo * hi)
        lo, hi = (mid, hi) if reject(mid) else (lo, mid)
    return hi


def _position_bound_nm(src, dk_per_um) -> np.ndarray:
    """The rigorous floor Δx₋ ≥ 1/(2k_max + Δk₊), k_max = 2π·NA/λ (ghost.rs position_correlation_bound_nm, which has
    no Python binding; witness_compute asserts it against PairSource's validation)."""
    return 1.0 / (4.0 * math.pi * src.collection_na / src.photon_wavelength_nm + np.asarray(dk_per_um) * 1e-3)


def witness_compute(fast: bool):
    huv = native()
    exp = huv.PairSource.tu_wien_2026()
    journal = exp.witness()
    preprint = huv.epr_witness(PREPRINT_NM, PREPRINT_PER_UM)
    airy = huv.PairSource.membrane(
        electron_energy_kev=exp.electron_energy_kev, beam_current_pa=exp.beam_current_pa,
        photon_wavelength_nm=exp.photon_wavelength_nm, collection_na=exp.collection_na,
        divergence_urad=exp.divergence_urad(), illuminated_radius_um=exp.illuminated_radius_um,
        pair_probability=exp.pair_probability)
    design = huv.PairSource.membrane_design_point()
    dk_axis = np.geomspace(0.03, 4.0, 120)
    dx_curve = _position_bound_nm(exp, dk_axis)
    dk_floor = _edge(lambda v: _rejected(huv, exp, 1e5, v))
    dx_at_exp = float(_position_bound_nm(exp, exp.momentum_correlation_per_um))
    dx_zero = float(_position_bound_nm(exp, 0.0))           # the Δk₊ → 0 value λ/(4π·NA)
    design_dx = float(_position_bound_nm(design, design.momentum_correlation_per_um))
    # --- physical asserts ---
    assert abs(journal["variance_product"] - 0.3213) < 1e-3 and journal["entangled"], journal
    assert not journal["steering"], "1164 nm × 0.487 /µm is above Reid's ½"
    assert abs(preprint["variance_product"] - 0.5014) < 1e-3 and preprint["entangled"], preprint
    # The rounded widths (±0.5 nm, ±0.0005 µm⁻¹) reproduce the reported product to within their rounding.
    assert abs(preprint["variance_product"] - PREPRINT_REPORTED) < 2e-3, preprint
    aw = airy.witness()
    assert abs(aw["position_correlation_nm"] - 707.0) < 1.0 and abs(aw["momentum_correlation_per_um"] - 0.487) < 1e-9, aw
    pw = design.witness()
    assert abs(pw["position_correlation_nm"] - 207.0) < 0.5 and abs(pw["momentum_correlation_per_um"] - 0.501) < 1e-3, pw
    # the closed-form floor is the one PairSource enforces, at several Δk₊ for the experiment and at the design point
    for src, dk in ((exp, 0.1), (exp, exp.momentum_correlation_per_um), (exp, 2.0),
                    (design, design.momentum_correlation_per_um)):
        got = _edge(lambda v: _rejected(huv, src, v, dk))
        assert abs(got / float(_position_bound_nm(src, dk)) - 1) < 1e-6, (src, dk, got)
    assert abs(dk_floor * exp.illuminated_radius_um - 1) < 1e-6, dk_floor
    assert abs(dx_at_exp - 228.8) < 0.1 and abs(dx_zero - 257.4) < 0.1, (dx_at_exp, dx_zero)
    return {"journal": journal, "preprint": preprint, "airy": aw, "design": pw,
            "dk_axis": dk_axis, "dx_curve": dx_curve, "dx_at_exp": dx_at_exp, "dx_zero": dx_zero,
            "dk_floor": dk_floor, "design_dx": design_dx,
            "na": exp.collection_na, "wavelength": exp.photon_wavelength_nm, "radius": exp.illuminated_radius_um,
            "design_na": design.collection_na}


DX, DK = "Δx₋", "Δk₊"


def witness_draw(d, th: S.Theme):
    fig, ground = S.canvas(536)
    S.heading(ground, 34, 18, "Position and momentum correlation of the pairs", th)
    ax = S.place(fig, 34, 46, 590, 312)
    S.style_axes(ax, th)
    ax.set_xscale("log")
    ax.set_yscale("log")
    x0, x1, y0, y1 = 50.0, 4000.0, 0.05, 3.0
    xs = np.geomspace(x0, x1, 200)
    # what the experiment's optics cannot reach: a position floor on the left, a momentum floor below
    band = dict(facecolor=th.band, edgecolor="none", linewidth=0, zorder=0.8)
    ax.fill_betweenx(d["dk_axis"], x0, d["dx_curve"], **band)
    ax.add_patch(Rectangle((x0, y0), x1 - x0, d["dk_floor"] - y0, **band))
    ax.plot(xs, 1e3 / xs, color=th.ink, zorder=2)      # Δx₋·Δk₊ = 1 (Δx in nm, Δk in rad/µm)
    ax.plot(xs, 0.5e3 / xs, color=th.ink2, linewidth=S.HAIR_PT * 1.3, linestyle=(0, (4, 3)), zorder=2)
    S.note(ax, (x0, d["dk_floor"]), f"below the position floor,\n{d['dx_at_exp']:.0f} nm at the measured {DK}", th, 10, 12,
           path_effects=[])
    S.note(ax, (x1, y0), f"below the momentum floor, 1/R = {d['dk_floor']:.3f} rad/µm", th, -10, 12, path_effects=[])
    S.end_labels(ax, [(x1, 1e3 / x1, f"separable above:\n{DX} · {DK} = 1"),
                      (x1, 0.5e3 / x1, f"Reid's criterion:\n{DX} · {DK} = ½")], th)
    # the four pairs, named beside their marks; their numbers, with the errors the marks cover, are in the table
    pairs = (("journal", "measured", 0, 10, dict(color=th.s(1))),
             ("preprint", "preprint", 6, -9, dict(color=th.s(1), filled=False)),
             ("airy", "scalar Airy", 0, -10, dict(color=th.s(2), marker="D", size_px=7.6)),
             ("design", "design point", 0, 10, dict(color=th.s(3), marker="s", size_px=7.6)))
    for key, name, dx, dy, mark in pairs:
        x, y = d[key]["position_correlation_nm"], d[key]["momentum_correlation_per_um"]
        S.dot(ax, [x], [y], mark["color"], th, zorder=4, **{k: v for k, v in mark.items() if k != "color"})
        S.note(ax, (x, y), name, th, dx, dy, ha="left" if dx else "center")
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_xticks([50, 100, 200, 500, 1000, 2000], ["50", "100", "200", "500", "1000", "2000"])
    ax.set_yticks([0.05, 0.1, 0.2, 0.5, 1, 2], ["0.05", "0.1", "0.2", "0.5", "1", "2"])
    ax.minorticks_off()
    ax.set_xlabel(f"Position correlation {DX} at the emitter (nm)")
    ground.text(34, 38, f"Momentum correlation {DK} (rad/µm)", fontsize=S.SMALL_PT, color=th.ink2)

    def cells(key, name, product):
        p = d[key]
        nm, per_um = f"{p['position_correlation_nm']:.0f}", f"{p['momentum_correlation_per_um']:.3f}"
        if key == "journal":
            nm, per_um = f"{nm} ± {JOURNAL_ERR_NM:.0f}", f"{per_um} ± {JOURNAL_ERR_PER_UM}"
        return [name, f"{nm} nm", f"{per_um} rad/µm", product]
    hollow = dict(color=th.s(1), markerfacecolor=th.surface, markeredgewidth=1.6 * S.PX, markersize=S.MARKER_PT * 0.93)
    S.table(ground, 408, [(34, "left", "Pairs"), (490, "right", DX), (650, "right", DK),
                          (S.COLUMN_PX, "right", f"{DX}² · {DK}²")],
            [(dict(color=th.s(1)), cells("journal", "Measured, journal article (2026)",
                                         f"{d['journal']['variance_product']:.3f}")),
             (hollow, cells("preprint", "Measured, preprint (2025), superseded", f"{PREPRINT_REPORTED:.3f} as reported")),
             (dict(color=th.s(2), marker="D", markersize=S.MARKER_PT * 0.86),
              cells("airy", "Computed: scalar-Airy reference of the same optics", f"{d['airy']['variance_product']:.3f}")),
             (dict(color=th.s(3), marker="s", markersize=S.MARKER_PT * 0.86),
              cells("design", f"Assumed: design point, NA {d['design_na']:.2f}, floor {d['design_dx']:.0f} nm",
                    f"{d['design']['variance_product']:.4f}"))], th)
    return fig


register(FigureSpec(
    name="ghost-epr-witness",
    group=GROUP,
    compute=witness_compute,
    draw=witness_draw,
    alt="Log-log plane of position against momentum correlation: the measured electron-photon pair (1164 nm, "
        "0.487 rad/µm, product 0.321) lies below the separable boundary, as do the superseded preprint value, a "
        "scalar-Airy reference of the same optics and an assumed design point; shaded: the floors.",
    caption="<strong>The measured pairs sit below the separable boundary: they are entangled.</strong> "
            "Separable states lie on or above Δx₋·Δk₊ = 1; the journal widths of Preimesberger et al. (2026) give "
            "Δx₋²·Δk₊² = 0.321 (hollow: the superseded preprint), while the scalar-Airy reference (707 nm) and the "
            "assumed design point (207 nm) are computed, not measured. Shaded: the experiment's uncertainty floors; "
            "dashed: Reid's steering criterion, which the measured widths alone do not meet. "
            + _model("published widths as reported; the witness and the floors are closed forms"),
    pages=("processes/ghost-lithography.md",),
))


# ---------------------------------------------------------------------------
# 2. Poisson against counted: one seeded exposure of 16 nm lines
# ---------------------------------------------------------------------------

EXPOSE_DOSE = 20.0          # µC/cm²: low enough that the roughness difference is visible
EXPOSE_BLUR = 3.0           # nm resist blur (≥ the 1 nm address pixel, as the sampler requires)
EXPOSE_GRID = 128
EXPOSE_REALIZATIONS = 16
EXPOSE_SEED = 2026
#: Squared coefficient of variation of the energy one primary deposits, for the diluted (non-best-case) ratio.
DEPOSIT_CV2 = 5.0


def _edge_trace(dose: np.ndarray, expected: np.ndarray, x: np.ndarray, threshold: float, x_ref: float):
    """Threshold crossing nearest ``x_ref`` in every row of ``dose``, minus the noise-free crossing of that row."""
    def crossing(row: np.ndarray, near: float) -> float:
        s = row - threshold
        idx = np.nonzero(np.signbit(s[:-1]) != np.signbit(s[1:]))[0]
        if idx.size == 0:
            return float("nan")
        xc = x[idx] + (x[idx + 1] - x[idx]) * s[idx] / (s[idx] - s[idx + 1])
        return float(xc[np.argmin(np.abs(xc - near))])

    ref = np.array([crossing(r, x_ref) for r in expected])
    out = np.array([crossing(r, e) for r, e in zip(dose, ref)])
    return out - ref, float(np.nanmean(ref))


def exposure_compute(fast: bool):
    h = _huv()
    r = h.simulate_ghost_lithography(16.0, 32.0, preset="membrane", architecture="addressed",
                                     dose_uc_cm2=EXPOSE_DOSE, resist_blur_nm=EXPOSE_BLUR,
                                     grid_size=64 if fast else EXPOSE_GRID, pixel_nm=1.0,
                                     realizations=4 if fast else EXPOSE_REALIZATIONS, seed=EXPOSE_SEED)
    e = r.exposure
    expected = np.array(e.expected_dose, dtype=float)
    poisson = np.array(e.poisson_dose, dtype=float)
    counted = np.array(e.writer_dose, dtype=float)
    ny, nx = expected.shape
    xmin, xmax, ymin, ymax = e.extent_nm
    x = xmin + (np.arange(nx) + 0.5) * e.pixel_nm
    y = ymin + (np.arange(ny) + 0.5) * e.pixel_nm
    # the rising edge nearest the field centre: the left edge of the central space
    mid = expected[ny // 2]
    up = np.nonzero((mid[:-1] < e.threshold) & (mid[1:] >= e.threshold))[0]
    x_ref = float(x[up[np.argmin(np.abs(x[up]))]])
    dp, edge_x = _edge_trace(poisson, expected, x, e.threshold, x_ref)
    dc, _ = _edge_trace(counted, expected, x, e.threshold, x_ref)
    ratio_pred = float(e.predicted_noise_ratio)
    ratio_meas = float(e.measured_noise_ratio)
    # a best case: the count fixes the primaries, not the energy each deposits (CV² of the deposit per primary)
    ratio_cv2 = float(h._native.energy_deposition_noise_ratio(ratio_pred, DEPOSIT_CV2))
    ler_p_cf, ler_c_cf = float(r.derived["ler_poisson_3sigma"]), float(r.derived["ler_writer_3sigma"])
    out = {
        "expected": expected, "poisson_noise": poisson - expected, "counted_noise": counted - expected,
        "poisson": poisson, "counted": counted, "extent": (xmin, xmax, ymin, ymax), "y": y,
        "dp": dp, "dc": dc, "edge_x": edge_x, "threshold": float(e.threshold),
        "ratio_pred": ratio_pred, "ratio_meas": ratio_meas, "ratio_cv2": ratio_cv2,
        "ler_p_cf": ler_p_cf, "ler_c_cf": ler_c_cf,
        "ler_p_mc": float(e.poisson["ler_3sigma_nm"]), "ler_c_mc": float(e.writer["ler_3sigma_nm"]),
        "rows": int(e.writer["rows_measured"]), "fano": float(r.fano_factor),
        "address_blur": float(r.image.address_blur_nm), "dose": EXPOSE_DOSE, "blur": EXPOSE_BLUR,
        "realizations": int(r.config["realizations"]), "seed": EXPOSE_SEED,
        "contrast": float(r.image.contrast), "control": e.dose_control,
    }
    # --- physical asserts ---
    assert e.dose_control == "counted", e.dose_control
    assert abs(out["address_blur"] - 1.44) < 0.01, out["address_blur"]
    assert abs(out["fano"] - 0.658) < 2e-3, out["fano"]
    assert abs(ratio_pred - 0.7226) < 2e-4, ratio_pred                       # open fraction 0.5 included
    assert abs(ratio_pred - float(r.derived["noise_variance_ratio"])) < 1e-12
    assert abs(ratio_cv2 - (DEPOSIT_CV2 + ratio_pred) / (DEPOSIT_CV2 + 1)) < 1e-12 and abs(ratio_cv2 - 0.954) < 1e-3
    assert abs(ratio_meas / ratio_pred - 1.0) < 0.25, f"sampled noise ratio {ratio_meas:.3f} vs closed form {ratio_pred:.3f}"
    # closed-form roughness at this dose: the 100 µC/cm² values scaled by sqrt(100 / dose)
    scale = math.sqrt(100.0 / EXPOSE_DOSE)
    assert abs(ler_p_cf - 0.666 * scale) < 0.01 and abs(ler_c_cf - 0.567 * scale) < 0.01, (ler_p_cf, ler_c_cf)
    if not fast:
        assert abs(out["ler_p_mc"] / ler_p_cf - 1.0) < 0.25, (out["ler_p_mc"], ler_p_cf)
        assert abs(out["ler_c_mc"] / ler_c_cf - 1.0) < 0.25, (out["ler_c_mc"], ler_c_cf)
        assert out["ler_c_mc"] < out["ler_p_mc"], "counting did not reduce the sampled roughness"
    return out


def exposure_draw(d, th: S.Theme):
    fig, ground = S.canvas(536)
    ext, side = d["extent"], 204
    lim = float(np.percentile(np.abs(np.concatenate([d["poisson_noise"].ravel(), d["counted_noise"].ravel()])), 99.5))
    lim = math.ceil(lim * 20) / 20
    axa, axb, axc = (S.place(fig, x0, 46, side, side) for x0 in (34, 309, 528))
    im = axa.imshow(d["expected"], origin="lower", extent=ext, cmap=S.field_cmap(), vmin=0, vmax=1.0)
    axa.contour(d["expected"], levels=[d["threshold"]], extent=ext, origin="lower", colors=[S.ON_FIELD.s(4)],
                linewidths=S.HAIR_PT * 1.2)
    axa.set_title("(a) Expected dose")
    axa.set_ylabel("y (nm)")
    S.colorbar(fig, im, axa, th, "of clear field", ticks=[0, 0.5, 1.0])
    for ax, key, dose, title in ((axb, "poisson_noise", "poisson", "(b) Poisson noise"),
                                 (axc, "counted_noise", "counted", "(c) Counted noise")):
        m = ax.imshow(d[key], origin="lower", extent=ext, cmap=S.diverging_cmap(th), vmin=-lim, vmax=lim)
        ax.contour(d[dose], levels=[d["threshold"]], extent=ext, origin="lower", colors=[th.ink],
                   linewidths=S.HAIR_PT * 1.2)
        ax.set_title(title)
    axb.set_ylabel("Dose minus the expected dose")
    S.colorbar(fig, m, axc, th, "of clear field", ticks=[-lim, 0, lim]).set_ticklabels([f"−{lim:g}", "0", f"+{lim:g}"])
    for ax in (axa, axb, axc):
        S.image_axes(ax, th)
        ax.set_xlabel("x (nm)")
        ax.set_xticks([-50, 0, 50])
        ax.set_yticks([-50, 0, 50])
        ax.plot([d["edge_x"]], [0.0], transform=S._offset(ax, 0, -4.5, ax.get_xaxis_transform()), marker="^", color=th.ink,
                markersize=8.0 * S.PX, markeredgewidth=0, clip_on=False, linestyle="none", zorder=5)
    axc.tick_params(labelleft=False)
    axb.tick_params(labelleft=False)
    # (d) the edge above the triangle, along the line
    ax = S.place(fig, 34, 354, 350, 132)
    S.style_axes(ax, th)
    ax.plot(d["y"], d["dp"], color=th.s(1), zorder=3)
    ax.plot(d["y"], d["dc"], color=th.s(2), zorder=3)
    ax.set_xlim(ext[2], ext[3])
    ax.set_ylim(-1.6, 1.6)
    ax.set_yticks([-1, 0, 1])
    ax.set_xticks([-50, 0, 50])
    ax.set_xlabel("y, along the marked edge (nm)")
    ax.set_ylabel("Displacement (nm)")
    ax.set_title("(d) One edge of the last field")
    x0, x1, x2 = 424, 690, S.COLUMN_PX
    S.table(ground, 312, [(x0, "left", "3σ edge roughness"), (x1, "right", "closed form"), (x2, "right", "sampled")],
            [(dict(color=th.s(1)), ["Poisson", f"{d['ler_p_cf']:.2f} nm", f"{d['ler_p_mc']:.2f} nm"]),
             (dict(color=th.s(2)),
              [f"Counted, Fano factor {d['fano']:.2f}", f"{d['ler_c_cf']:.2f} nm", f"{d['ler_c_mc']:.2f} nm"])], th)
    S.table(ground, 402, [(x0, "left", "Noise variance, counted over Poisson"), (x1, "right", ""), (x2, "right", "")],
            [(None, ["Best case", f"{d['ratio_pred']:.3f}", f"{d['ratio_meas']:.3f}"]),
             (None, [f"With a deposit CV² of {DEPOSIT_CV2:.0f}", f"{d['ratio_cv2']:.3f}", "–"])], th)
    return fig


register(FigureSpec(
    name="ghost-exposure-poisson-vs-counted",
    group=GROUP,
    compute=exposure_compute,
    draw=exposure_draw,
    alt="Four panels for 16 nm lines on a 32 nm pitch at 20 µC/cm²: the expected dose; the dose noise of a "
        "Poisson and of a counted exposure on one colour scale, the counted one slightly calmer; one edge traced "
        "along the line for both, 3-sigma roughness 1.49 and 1.27 nm in closed form, at best.",
    caption="<strong>At best, counting the electrons cuts the dose-noise variance by about a quarter.</strong> 16 nm "
            "lines and spaces at 20 µC/cm² from the assumed addressed membrane writer, after 3 nm of resist blur. Each "
            "map is one seeded realization; the table's sampled values come from 16. This is a best case: the count "
            "fixes the number of primary electrons, not the energy each deposits. "
            + _model("assumed design point; electrons as counted quanta in a Gaussian blur, no scattering or "
                     "resist chemistry"),
    pages=("processes/ghost-lithography.md",),
))


# ---------------------------------------------------------------------------
# 2b. The ghost image: the experiment's grating, its image and its background
# ---------------------------------------------------------------------------

#: The published experiment's grating referred to the sample: 38.5 µm demagnified 9.5 times (PairSource.tu_wien_2026 /
#: GhostOptics.photon_magnification) is a 4.05 µm period there; half open, as on the page.
IMAGE_MASK_PERIOD_UM = 38.5
IMAGE_GRID = 128
IMAGE_PERIODS = 4


def image_compute(fast: bool):
    huv = native()
    w = huv.HeraldedWriter.tu_wien_2026()
    mag = float(w.optics.photon_magnification)
    pitch = IMAGE_MASK_PERIOD_UM * 1e3 / mag                         # nm at the sample
    mask = huv.MaskConfig.line_space(cd_nm=pitch / 2, pitch_nm=pitch)
    n = 64 if fast else IMAGE_GRID
    grid = mask.commensurate_grid(size=n, target_pixel_nm=IMAGE_PERIODS * pitch / n)
    design = np.clip(np.asarray(mask.rasterize_intensity(grid), dtype=float), 0.0, 1.0)
    sigma = float(w.address_blur_nm())
    beta = float(w.image(mask, grid).background_ratio)
    ideal = np.asarray(huv.ghost_image(design, grid.pixel_nm, sigma, 0.0), dtype=float)
    image = np.asarray(huv.ghost_image(design, grid.pixel_nm, sigma, beta), dtype=float)
    # the engine's own image of the same mask is this closed form with this background
    gi = w.image(mask, grid)
    eng = np.asarray(gi.image.intensity, dtype=float).reshape(image.shape)
    eng_ideal = np.asarray(gi.ideal.intensity, dtype=float).reshape(image.shape)
    ny, nx = design.shape
    x = (np.arange(nx) + 0.5) * grid.pixel_nm / 1e3 - nx * grid.pixel_nm / 2e3        # µm, centred
    k = int(round(nx * grid.pixel_nm / pitch))                                       # the fundamental's FFT index

    def first_harmonic(row):
        f = np.fft.rfft(row)
        return 2 * abs(f[k]) / abs(f[0])

    vis_ideal, vis_image = first_harmonic(ideal[ny // 2]), first_harmonic(image[ny // 2])
    closed = 4 / math.pi * math.exp(-2 * math.pi ** 2 * sigma ** 2 / pitch ** 2)
    # --- physical asserts (the page's arithmetic check, and the background's effect) ---
    assert abs(mag - 9.5) < 1e-9 and abs(sigma - 1164.0) < 1e-6, (mag, sigma)
    assert abs(pitch - 4052.6) < 0.1, pitch
    assert set(np.unique(design)) <= {0.0, 1.0} and abs(design.mean() - 0.5) < 1e-12, "the grating is not half open"
    # the sampled image of the binary design matches the continuum closed form to 0.2 % on the 128-pixel grid (32 px
    # per period); the --fast grid has 16 px per period, whose pixel sampling of the edges moves it by about 0.6 %
    tol = 1.5e-2 if fast else 5e-3
    assert abs(closed - 0.25) < 5e-3 and abs(vis_ideal / closed - 1.0) < tol, (vis_ideal, closed, tol)
    # a uniform background adds β to every point and to the mean a = 0.5: the visibility falls by a/(a + β)
    assert abs(vis_image * (0.5 + beta) / 0.5 / vis_ideal - 1.0) < 1e-9, "the background must scale the visibility by a/(a + β)"
    assert round(vis_ideal, 2) == 0.25 and round(vis_image, 2) == 0.19 and round(beta, 2) == 0.16, (vis_ideal, vis_image, beta)
    assert np.allclose(eng, image, atol=1e-12) and np.allclose(eng_ideal, ideal, atol=1e-12), "writer.image ≠ ghost_image"
    assert abs(beta - 0.161) < 2e-3, beta
    return {"design": design, "ideal": ideal, "image": image, "x": x, "pitch": pitch, "sigma": sigma, "beta": beta,
            "vis_ideal": vis_ideal, "vis_image": vis_image, "closed": closed, "mag": mag,
            "extent": (x[0] - grid.pixel_nm / 2e3, x[-1] + grid.pixel_nm / 2e3,
                       -ny * grid.pixel_nm / 2e3, ny * grid.pixel_nm / 2e3)}


def image_draw(d, th: S.Theme):
    fig, ground = S.canvas(494)
    ext, w, h = d["extent"], 222, 140
    half = 0.5 * (ext[1] - ext[0]) * h / w       # the lines run on in y: a strip of the square field shows them
    panels = (("design", "(a) Mask at the sample"), ("ideal", "(b) Ghost image"), ("image", "(c) With its background"))
    axes = []
    for i, (key, title) in enumerate(panels):
        ax = S.place(fig, 34 + i * (w + 18), 46, w, h)
        m = ax.imshow(d[key], origin="lower", extent=ext, cmap=S.field_cmap(), vmin=0.0, vmax=1.0)
        S.image_axes(ax, th)
        ax.set_ylim(-half, half)
        ax.set_title(title)
        ax.set_xticks([-4, 0, 4])
        ax.set_yticks([-4, 0, 4])
        ax.set_xlabel("x (µm)")
        axes.append(ax)
        if i:
            ax.tick_params(labelleft=False)
    axes[0].set_ylabel("y (µm)")
    S.colorbar(fig, m, axes[-1], th, "Dose", ticks=[0, 0.5, 1])
    ax = S.place(fig, 34, 288, 610, 156)
    S.style_axes(ax, th)
    mid, x = d["design"].shape[0] // 2, d["x"]
    ax.step(x, d["design"][mid], where="mid", color=th.muted, linewidth=S.HAIR_PT * 1.3, zorder=2)
    ax.plot(x, d["ideal"][mid], color=th.s(1), zorder=3)
    ax.plot(x, d["image"][mid], color=th.s(2), zorder=3)
    ax.set_xlim(x[0], x[-1])
    ax.set_ylim(0, 1.1)
    ax.set_yticks([0, 0.5, 1])
    ax.set_xlabel("x (µm)")
    ax.set_ylabel("Dose (clear field = 1)")
    ax.set_title("(d) Across the lines")
    S.end_labels(ax, [(x[-1], 1.0, "mask"),
                      (x[-1], d["image"][mid][-1], f"with β = {d['beta']:.2f}:\nvisibility {d['vis_image']:.2f}"),
                      (x[-1], d["ideal"][mid][-1], f"ghost image:\nvisibility {d['vis_ideal']:.2f}")], th, min_gap_px=18)
    return fig


register(FigureSpec(
    name="ghost-image",
    group=GROUP,
    compute=image_compute,
    draw=image_draw,
    alt="Three panels and a profile: the published experiment's half-open grating at the sample, 4.05 micrometre "
        "period; its ghost image blurred by the 1.164 micrometre address blur, visibility 0.25; the same image "
        "lifted by a uniform background of 0.16, visibility 0.19.",
    caption="<strong>The ghost image is the mask blurred by the address blur, then lifted by the background."
            "</strong> The published experiment's grating, 38.5 µm demagnified 9.5 times onto the sample (4.05 µm), "
            "blurred by its 1.164 µm position correlation, keeps a first-harmonic visibility of 0.25, the closed "
            "form (4/π)·exp(−2π²σ²/p²); the unheralded electrons add a uniform background β = 0.16 of the clear-field "
            "signal, which lowers it to 0.19. "
            + _model("the experiment's geometry read as a ghost imager; an incoherent image, nothing was written"),
    pages=("processes/ghost-lithography.md",),
))


# ---------------------------------------------------------------------------
# 2c. The counted dose building up: a multi-pass exposure through the public API
# ---------------------------------------------------------------------------

#: k counted passes of exactly one gate per clear address pixel each (an integer per-pass quota, so the error-
#: diffused quotas of simulate_counted_exposure are exact and add: k passes have the quota of one exposure at k
#: times the dose). With the membrane writer's gate statistics one gate is 5.56 µC/cm², so 18 passes are 100 µC/cm².
BUILD_PASSES = 18
BUILD_GATES_PER_PASS = 1
BUILD_SEED = 2026
#: Independent pass sets pooled for the statistics check in compute() (the first is the one drawn).
BUILD_CHECK_SETS = 16
BUILD_FRAME_MS = 350
BUILD_HOLD_MS = 3000


def _edge_displacements(dose: np.ndarray, expected: np.ndarray, x: np.ndarray, threshold: float) -> np.ndarray:
    """Every threshold crossing of every row near each noise-free crossing, minus that crossing (rows × edges)."""
    def crossings(row):
        s = row - threshold
        idx = np.nonzero(np.signbit(s[:-1]) != np.signbit(s[1:]))[0]
        return x[idx] + (x[idx + 1] - x[idx]) * s[idx] / (s[idx] - s[idx + 1])

    ref = crossings(expected[expected.shape[0] // 2])
    out = np.full((dose.shape[0], ref.size), np.nan)
    for i, row in enumerate(dose):
        xc = crossings(row)
        if xc.size:
            j = np.abs(xc[None, :] - ref[:, None]).argmin(axis=1)
            dx = xc[j] - ref
            out[i] = np.where(np.abs(dx) < 4.0, dx, np.nan)     # a crossing more than 4 nm off is a lost edge
    return out


def _ler3(disp: np.ndarray) -> float:
    """3σ edge roughness: rms displacement of every edge about its own mean, pooled."""
    centred = disp - np.nanmean(disp, axis=0, keepdims=True)
    return 3.0 * float(np.sqrt(np.nanmean(centred ** 2)))


def buildup_compute(fast: bool):
    huv = native()
    w = huv.HeraldedWriter.membrane_writer("addressed")
    mask = huv.MaskConfig.line_space(cd_nm=16.0, pitch_nm=32.0)
    n = 64 if fast else EXPOSE_GRID
    grid = mask.commensurate_grid(size=n, target_pixel_nm=1.0)
    design = np.clip(np.asarray(mask.rasterize_intensity(grid), dtype=float), 0.0, 1.0)
    a = float(design.mean())
    b = w.budget(a)
    gates = {"delivery_probability": b["delivery_probability"], "accidentals_per_gate": b["accidentals_per_gate"],
             "leakage_per_gate": b["leakage_per_gate"]}
    blur = float(w.address_blur_nm())
    common = dict(control="counted", resist_blur_nm=EXPOSE_BLUR, realizations=1)
    # the engine's electrons per nm² per µC/cm², read back from a probe rather than retyped
    per_uc = float(huv.simulate_counted_exposure(design, grid.pixel_nm, blur, dose_uc_cm2=1.0, seed=0,
                                                 **{**common, "control": "poisson"}).electrons_per_nm2)
    per_gate = b["delivery_probability"] + a * (b["accidentals_per_gate"] + b["leakage_per_gate"])
    d_pass = BUILD_GATES_PER_PASS * per_gate / (per_uc * grid.pixel_nm ** 2)
    k = 6 if fast else BUILD_PASSES
    # (0) the direct call is the writer's exposure, bit for bit, at the static figure's settings
    ref = w.expose(mask, grid, dose_uc_cm2=EXPOSE_DOSE, resist_blur_nm=EXPOSE_BLUR, realizations=1, seed=EXPOSE_SEED)
    direct = huv.simulate_counted_exposure(design, grid.pixel_nm, blur, dose_uc_cm2=EXPOSE_DOSE, seed=EXPOSE_SEED,
                                           **gates, **common)
    for key in ("expected_dose", "poisson_dose", "writer_dose"):
        assert np.array_equal(np.asarray(getattr(ref, key)), np.asarray(getattr(direct, key))), key
    # (1) k passes with independent seeds; the running sums
    sum_p = np.zeros_like(design)
    sum_c = np.zeros_like(design)
    expected = None
    frames = []
    for i in range(k):
        r = huv.simulate_counted_exposure(design, grid.pixel_nm, blur, dose_uc_cm2=d_pass, seed=BUILD_SEED + i,
                                          **gates, **common)
        gates_clear = r.electrons_per_pixel / per_gate
        assert abs(gates_clear - BUILD_GATES_PER_PASS) < 1e-9, gates_clear          # an integer quota: exact
        assert gates_clear * design[design > 1e-9].min() >= 0.5 and blur >= grid.pixel_nm  # the sampler's guards
        e = np.asarray(r.expected_dose, dtype=float)
        expected = e if expected is None else expected
        assert np.array_equal(e, expected)
        sum_p += np.asarray(r.poisson_dose, dtype=float)
        sum_c += np.asarray(r.writer_dose, dtype=float)
        frames.append((sum_p / (i + 1), sum_c / (i + 1)))
    ny, nx = design.shape
    xmin, xmax, ymin, ymax = r.extent_nm
    x = xmin + (np.arange(nx) + 0.5) * grid.pixel_nm
    threshold = float(r.threshold)
    doses = d_pass * np.arange(1, k + 1)
    ler_p = np.array([_ler3(_edge_displacements(p, expected, x, threshold)) for p, _ in frames])
    ler_c = np.array([_ler3(_edge_displacements(c, expected, x, threshold)) for _, c in frames])
    # closed forms at every accumulated dose
    cf_d = np.geomspace(d_pass * 0.8, d_pass * k * 1.15, 60)
    cf = np.array([[_dq(w, open_fraction=a, address_pixel_nm=grid.pixel_nm, dose_uc_cm2=float(v),
                        resist_blur_nm=EXPOSE_BLUR)[key] for key in ("ler_poisson_3sigma", "ler_writer_3sigma")]
                   for v in cf_d])
    cf_end = _dq(w, open_fraction=a, address_pixel_nm=grid.pixel_nm, dose_uc_cm2=float(doses[-1]),
                 resist_blur_nm=EXPOSE_BLUR)
    plateau = expected >= 0.98 * expected.max()
    fp, fc = frames[-1]
    ratio_pred = float(r.predicted_noise_ratio)
    # the sums have the statistics of one exposure at the accumulated dose: the plateau noise ratio of the summed
    # fields, pooled over the shown set and BUILD_CHECK_SETS - 1 more independent sets (one field's ratio scatters
    # by about ±0.09, the dose noise being correlated over the blur), against the closed form
    var_p = float(np.sum((fp - expected)[plateau] ** 2))
    var_c = float(np.sum((fc - expected)[plateau] ** 2))
    for s in range(1, 2 if fast else BUILD_CHECK_SETS):
        sp, sc = np.zeros_like(design), np.zeros_like(design)
        for i in range(k):
            rr = huv.simulate_counted_exposure(design, grid.pixel_nm, blur, dose_uc_cm2=d_pass,
                                               seed=BUILD_SEED + 1000 * s + i, **gates, **common)
            sp += np.asarray(rr.poisson_dose, dtype=float)
            sc += np.asarray(rr.writer_dose, dtype=float)
        var_p += float(np.sum((sp / k - expected)[plateau] ** 2))
        var_c += float(np.sum((sc / k - expected)[plateau] ** 2))
    # (2) the quota mechanism: lossless passes of one gate deliver exactly one electron per open pixel each
    lossless = 0.0
    d1 = 1.0 / (per_uc * grid.pixel_nm ** 2)
    for i in range(3):
        q = huv.simulate_counted_exposure(design, grid.pixel_nm, blur, dose_uc_cm2=d1, seed=BUILD_SEED + 100 + i,
                                          delivery_probability=1.0, **common)
        lossless += float(np.asarray(q.writer_dose).sum()) * q.electrons_per_pixel
    # --- physical asserts ---
    assert abs(lossless - 3 * design.sum()) < 1e-6 * design.sum(), (lossless, design.sum())   # no pixel over quota
    assert abs(ratio_pred - 0.7226) < 2e-4, ratio_pred
    assert abs(d_pass - 5.560) < 0.005, d_pass
    if not fast:
        assert abs(doses[-1] - 100.0) < 0.2, doses[-1]
        mean_clear = expected[plateau].mean()
        for f in (fp, fc):   # the summed dose matches the accumulated dose within sampling
            assert abs(f[plateau].mean() / mean_clear - 1.0) < 0.01, f[plateau].mean() / mean_clear
        # against one exposure at the accumulated dose, sampled by the same engine (its own pooled ratio lies a few
        # per cent above the continuum closed form at an address blur of 1.44 pixels), and against the closed form
        single = huv.simulate_counted_exposure(design, grid.pixel_nm, blur, dose_uc_cm2=float(doses[-1]),
                                               seed=BUILD_SEED + 99, **gates,
                                               **{**common, "realizations": BUILD_CHECK_SETS})
        ratio_single = float(single.measured_noise_ratio)
        assert abs((var_c / var_p) / ratio_single - 1.0) < 0.15, (var_c / var_p, ratio_single)
        assert abs((var_c / var_p) / ratio_pred - 1.0) < 0.25, (var_c / var_p, ratio_pred)
        assert abs(ler_p[-1] / cf_end["ler_poisson_3sigma"] - 1.0) < 0.25, (ler_p[-1], cf_end)
        assert abs(ler_c[-1] / cf_end["ler_writer_3sigma"] - 1.0) < 0.25, (ler_c[-1], cf_end)
        assert ler_c[-1] < ler_p[-1], "counting did not reduce the sampled roughness"
    return {"frames": frames, "expected": expected, "extent": (xmin, xmax, ymin, ymax), "doses": doses,
            "d_pass": d_pass, "k": k, "ler_p": ler_p, "ler_c": ler_c, "cf_d": cf_d, "cf": cf,
            "threshold": threshold, "ratio_pred": ratio_pred, "ratio_meas": var_c / var_p, "blur": blur,
            "fano": float(w.budget(a)["fano_factor"]), "gates_total": BUILD_GATES_PER_PASS * k}


def buildup_draw(d, th: S.Theme):
    ext, k, side = d["extent"], d["k"], 192  # 1.5 px per cell of the map: 3 whole pixels in the file
    ramp = S.field_cmap().resampled(44)  # noise compresses badly: fewer steps, too fine to see, keep the file small
    figs = []
    for n in range(1, k + 1):
        fig, ground = S.canvas(300)
        S.heading(ground, 34, 18, f"Pass {n} of {k}: {d['doses'][n - 1]:.0f} µC/cm²", th)
        for j, (field, title, ler) in enumerate(zip(d["frames"][n - 1], ("Poisson", "Counted"),
                                                    (d["ler_p"][n - 1], d["ler_c"][n - 1]))):
            ax = S.place(fig, 34 + 214 * j, 58, side, side)
            m = ax.imshow(field, origin="lower", extent=ext, cmap=ramp, vmin=0.0, vmax=1.4)
            ax.contour(field, levels=[d["threshold"]], extent=ext, origin="lower", colors=[S.ON_FIELD.s(4)],
                       linewidths=S.HAIR_PT * 1.3)
            S.image_axes(ax, th)
            ax.set_xticks([-50, 0, 50])
            ax.set_yticks([-50, 0, 50])
            ax.set_xlabel("x (nm)")
            ground.text(34 + 214 * j, 49, f"{title}: 3σ edge {ler:.2f} nm", fontsize=S.SMALL_PT, color=th.ink2)
        ax.tick_params(labelleft=False)
        S.colorbar(fig, m, ax, th, "of clear field", ticks=[0, 0.5, 1.0])
        # the running roughness against the accumulated dose, its closed forms behind
        bx = S.place(fig, 530, 58, 190, side)
        S.style_axes(bx, th)
        for slot, key in enumerate(("ler_p", "ler_c"), start=1):
            bx.plot(d["cf_d"], d["cf"][:, slot - 1], color=S.mix(th.s(slot), th.surface, 0.5), zorder=2)
            bx.plot(d["doses"][:n], d[key][:n], color=th.s(slot), zorder=3)
            S.dot(bx, d["doses"][n - 1:n], d[key][n - 1:n], th.s(slot), th, zorder=4)
        bx.set_xlim(0, 104)
        bx.set_ylim(0, 3.4)
        bx.set_xticks([0, 50, 100])
        bx.set_yticks([0, 1, 2, 3])
        bx.set_xlabel("Dose so far (µC/cm²)")
        ground.text(530, 49, "3σ edge roughness (nm)", fontsize=S.SMALL_PT, color=th.ink2)
        end = d["cf_d"].searchsorted(104) - 1
        S.end_labels(bx, [(104, d["cf"][end, 0], "Poisson"), (104, d["cf"][end, 1], "counted")], th, dx_px=6)
        figs.append(S.finish(fig, th))
    return figs


register(FigureSpec(
    name="ghost-counted-buildup",
    group=GROUP,
    compute=buildup_compute,
    draw=buildup_draw,
    alt="Animation: the dose of 16 nm lines builds up over 18 passes to 100 microcoulombs per square centimetre, "
        "Poisson left, counted right, the printed edges settling as the noise falls; beside them the 3-sigma edge "
        "roughness falls with dose, the counted curve below the Poisson one.",
    caption="<strong>Watch the noise settle: in closed form, the counted roughness is below the Poisson one at every "
            "dose.</strong> 16 nm lines from the assumed addressed membrane writer (no such writer exists), in 18 "
            "independently seeded passes. The closed forms, the smooth curves, are a best case: the count fixes the "
            "number of primary electrons, not the energy each deposits. "
            + _model("assumed design point; one seeded realization per pass"),
    pages=("processes/ghost-lithography.md",),
    subdir="anim",
    fmt="apng",
    still_frame=BUILD_PASSES - 1,
    extra={"duration_ms": [BUILD_FRAME_MS] * (BUILD_PASSES - 1) + [BUILD_HOLD_MS]},
))


# ---------------------------------------------------------------------------
# 3. Dose noise against address blur; edge roughness against dose
# ---------------------------------------------------------------------------

NOISE_BLUR = 3.0            # σ_b (nm)
NOISE_PIXEL = 1.0           # address pixel (nm)
#: σ_w / σ_b of the Monte Carlo markers. The sampler bins electrons per address pixel and refuses a counted run
#: whose address blur is below the pixel (binning would erase where an electron lands inside its pixel), so with
#: 1 nm pixels and a 3 nm resist blur the Monte Carlo is valid from σ_w/σ_b = 1/3 up; below that only the closed
#: form is drawn (compute() asserts the refusal). At 100 µC/cm² a clear pixel gets about 6 gates (≥ 0.5 required).
MC_RATIOS = (NOISE_PIXEL / NOISE_BLUR, 1.0, 3.0)
MC_GRID = 256
MC_REALIZATIONS = 16
MC_SEED = 2026
MC_DOSE = 100.0
LER_MC_DOSES = (20.0, 100.0)


def _gates(b) -> dict:
    return {"delivery_probability": b["delivery_probability"], "accidentals_per_gate": b["accidentals_per_gate"],
            "leakage_per_gate": b["leakage_per_gate"]}


def noise_compute(fast: bool):
    huv = native()
    mem = huv.HeraldedWriter.membrane_writer("addressed")
    chip = huv.HeraldedWriter.chip_probe()
    a = 0.5                                     # the half-open pattern of the pages
    bm, bc = mem.budget(a), chip.budget(a)
    dm, dc = _dq(mem, open_fraction=a), _dq(chip, open_fraction=a)
    # each writer's own dose control: a broad beam orders only the partners and shares its strays with the pattern
    # (control "counted", open fraction a); a probe puts every electron of a gate on the address ("counted_probe")
    writers = {"lossless": ("counted", {"delivery_probability": 1.0}, 1.0),
               "chip": ("counted_probe", _gates(bc), a),
               "membrane": ("counted", _gates(bm), a)}
    ratio = np.geomspace(0.1, 10.0, 121)

    def closed(key, r):
        ctl, g, of = writers[key]
        return huv.predicted_noise_ratio(ctl, address_pixel_nm=NOISE_PIXEL, address_blur_nm=float(r) * NOISE_BLUR,
                                         resist_blur_nm=NOISE_BLUR, open_fraction=of, **g)

    curves = {k: np.array([closed(k, r) for r in ratio]) for k in writers}
    fanos = {"lossless": 0.0, "chip": dc["pixel_fano_factor"], "membrane": dm["pixel_fano_factor"]}
    diluted = np.array([huv.energy_deposition_noise_ratio(float(v), DEPOSIT_CV2) for v in curves["membrane"]])
    # Monte Carlo on a clear field, inside the sampler's valid range
    n = 64 if fast else MC_GRID
    reals = 4 if fast else MC_REALIZATIONS
    design = np.ones((n, n))
    mc = {"lossless": [], "chip": []}
    for key in mc:
        ctl, g, _ = writers[key]
        for r in MC_RATIOS:
            res = huv.simulate_counted_exposure(design, NOISE_PIXEL, r * NOISE_BLUR, control=ctl, dose_uc_cm2=MC_DOSE,
                                                resist_blur_nm=NOISE_BLUR, realizations=reals, seed=MC_SEED, **g)
            mc[key].append((r, float(res.measured_noise_ratio), float(res.predicted_noise_ratio)))
    refused = False
    try:
        huv.simulate_counted_exposure(design, NOISE_PIXEL, 0.5 * NOISE_PIXEL, control="counted",
                                      dose_uc_cm2=MC_DOSE, resist_blur_nm=NOISE_BLUR, realizations=1, seed=MC_SEED)
    except ValueError:
        refused = True
    # edge roughness against dose (closed forms through derived_quantities, cross-checked by the bare formulas)
    doses = np.geomspace(10.0, 1000.0, 41)
    ler = {}
    for key, w in (("membrane", mem), ("chip", chip)):
        pois, cnt = [], []
        for dose in doses:
            q = _dq(w, open_fraction=a, address_pixel_nm=NOISE_PIXEL, dose_uc_cm2=float(dose), resist_blur_nm=NOISE_BLUR)
            pois.append(q["ler_poisson_3sigma"])
            cnt.append(q["ler_writer_3sigma"])
        ler[key] = (np.array(pois), np.array(cnt))
    blur = {"membrane": mem.address_blur_nm(), "chip": chip.address_blur_nm()}
    nr = {"membrane": dm["noise_variance_ratio"], "chip": dc["noise_variance_ratio"]}
    nr_cv2 = {k: huv.energy_deposition_noise_ratio(v, DEPOSIT_CV2) for k, v in nr.items()}
    # sampled roughness of the membrane writer: 16 nm lines, the exposure figure's settings
    h = _huv()
    ler_mc = []
    for dose in LER_MC_DOSES:
        r = h.simulate_ghost_lithography(16.0, 32.0, preset="membrane", architecture="addressed", dose_uc_cm2=dose,
                                         resist_blur_nm=NOISE_BLUR, grid_size=64 if fast else EXPOSE_GRID,
                                         pixel_nm=NOISE_PIXEL, realizations=reals, seed=MC_SEED)
        ler_mc.append((dose, float(r.ler_poisson_3sigma_nm), float(r.ler_writer_3sigma_nm)))
    # --- physical asserts ---
    assert refused, "the sampler accepted a counted run with an address blur below the pixel"
    assert abs(fanos["membrane"] - 0.656) < 2e-3 and abs(fanos["chip"] - 0.448) < 2e-3, fanos
    assert abs(nr["membrane"] - 0.7226) < 2e-4 and abs(nr["chip"] - 0.6201) < 2e-4, nr
    assert abs(nr_cv2["membrane"] - 0.954) < 1e-3, nr_cv2
    # the page's equivalent doses (dose / ratio): 1.4, 1.6 and, diluted, 1.05
    assert round(1 / nr["membrane"], 1) == 1.4 and round(1 / nr["chip"], 1) == 1.6, nr
    assert round(1 / nr_cv2["membrane"], 2) == 1.05, nr_cv2
    for key in writers:   # each control's curve is the generic closed form at that writer's pixel Fano factor
        generic = np.array([huv.noise_variance_ratio(fanos[key], NOISE_PIXEL, float(r) * NOISE_BLUR, NOISE_BLUR)
                            for r in ratio])
        assert np.allclose(curves[key], generic, rtol=0, atol=1e-9), key
        assert abs(curves[key][-1] - 1.0) < 0.02, (key, curves[key][-1])
        assert np.all(np.diff(curves[key]) >= -1e-12), f"{key}: ratio not monotone in the address blur"
        small = 1.0 - (1.0 - fanos[key]) / (1.0 + ratio ** 2)      # the a → 0 limit
        assert np.all(curves[key] >= small - 1e-12), f"{key}: pixel averaging cannot beat the a → 0 limit"
    for key in ("membrane", "chip"):
        bx = blur[key] / NOISE_BLUR
        assert abs(closed(key, bx) - nr[key]) < 1e-12, (key, closed(key, bx), nr[key])
    for key, pts in mc.items():
        for r, meas, pred in pts:
            assert abs(pred - closed(key, r)) < 1e-9, (key, r, pred)
            if not fast:
                assert abs(meas / pred - 1.0) < 0.25, f"{key} σ_w/σ_b = {r:.2f}: sampled {meas:.4f} vs {pred:.4f}"
    i100 = int(np.argmin(np.abs(doses - 100.0)))
    assert abs(ler["membrane"][0][i100] - 0.666) < 2e-3 and abs(ler["membrane"][1][i100] - 0.566) < 2e-3
    assert abs(ler["chip"][0][i100] - 0.722) < 2e-3 and abs(ler["chip"][1][i100] - 0.568) < 2e-3
    for key in ("membrane", "chip"):
        n_bar = 100.0 * 0.0624150907  # electrons per nm² at 100 µC/cm²
        sigma = huv.shot_noise_edge_sigma_nm(n_bar, blur[key], NOISE_BLUR)
        assert abs(3 * sigma - ler[key][0][i100]) < 1e-9 and abs(3 * sigma * math.sqrt(nr[key]) - ler[key][1][i100]) < 1e-9
    if not fast:
        for dose, lp, lc in ler_mc:
            s = math.sqrt(100.0 / dose)
            assert abs(lp / (ler["membrane"][0][i100] * s) - 1.0) < 0.25, (dose, lp)
            assert abs(lc / (ler["membrane"][1][i100] * s) - 1.0) < 0.25, (dose, lc)
    return {"ratio": ratio, "curves": curves, "diluted": diluted, "fanos": fanos, "mc": mc, "doses": doses,
            "ler": ler, "blur": blur, "nr": nr, "nr_cv2": nr_cv2, "ler_mc": ler_mc, "reals": reals,
            "mc_min": MC_RATIOS[0]}


def noise_draw(d, th: S.Theme):
    fig, ground = S.canvas(462)
    S.key_row(ground, 34, 12, [S.swatch(th.ink2, th, "o"), S.swatch(th.ink2, th, "o", filled=False)],
              ["the writer's own address blur", "sampled (Monte Carlo, seeded)"], columnspacing=1.6)
    ax, bx = S.place(fig, 34, 74, 336, 250), S.place(fig, 436, 74, 254, 250)
    colours = {"lossless": th.s(3), "chip": th.s(2), "membrane": th.s(1)}
    pale = {key: S.mix(col, th.surface, 0.5) for key, col in colours.items()}
    S.style_axes(ax, th)
    ax.set_xscale("log")
    for key in ("lossless", "chip", "membrane"):
        ax.plot(d["ratio"], d["curves"][key], color=colours[key], zorder=3)
    ax.plot(d["ratio"], d["diluted"], color=colours["membrane"], linestyle=(0, (1.2, 1.4)), zorder=3)
    for key in ("lossless", "chip"):
        S.dot(ax, *zip(*[p[:2] for p in d["mc"][key]]), colours[key], th, filled=False, zorder=4)
    for key in ("membrane", "chip"):   # the two writers' operating points
        S.dot(ax, [d["blur"][key] / NOISE_BLUR], [d["nr"][key]], colours[key], th, zorder=5)
    ax.set_xlim(0.1, 10)
    ax.set_ylim(0, 1.1)
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_xticks([0.1, 1, 10], ["0.1", "1", "10"])
    ax.minorticks_off()
    ax.set_xlabel("Address blur over resist blur")
    ax.set_ylabel("Counted over Poisson")
    ax.set_title("(a) Variance of the dose noise")
    S.note(ax, (0.1, d["diluted"][0]), f"with a deposit CV² of {DEPOSIT_CV2:.0f}", th, 6, -5)
    S.note(ax, (0.1, d["curves"]["membrane"][0]), "membrane writer", th, 6, -5)
    S.note(ax, (0.1, d["curves"]["chip"][0]), "chip-fed probe", th, 6, -5)
    S.note(ax, (1.0, 0.5), "lossless channel", th, 12, -8)
    # (b) roughness against dose
    S.style_axes(bx, th)
    bx.set_xscale("log")
    bx.set_yscale("log")
    doses = d["doses"]
    for key in ("chip", "membrane"):
        pois, cnt = d["ler"][key]
        bx.plot(doses, pois, color=pale[key], zorder=2)
        bx.plot(doses, cnt, color=colours[key], zorder=3, linestyle="-" if key == "membrane" else (0, (1.2, 2.4)),
                **({} if key == "membrane" else {"path_effects": S.halo(th, 4.0)}))
    for dose, lp, lc in d["ler_mc"]:
        S.dot(bx, [dose], [lp], pale["membrane"], th, filled=False, zorder=4)
        S.dot(bx, [dose], [lc], colours["membrane"], th, filled=False, zorder=4)
    bx.set_xlim(10, 1000)
    bx.set_ylim(0.15, 3.0)
    bx.set_xticks([10, 100, 1000], ["10", "100", "1000"])
    bx.set_yticks([0.2, 0.5, 1, 2], ["0.2", "0.5", "1", "2"])
    bx.minorticks_off()
    bx.set_xlabel("Dose (µC/cm²)")
    bx.set_ylabel("3σ (nm)")
    bx.set_title("(b) Edge roughness")
    S.end_labels(bx, [(1000.0, d["ler"]["chip"][0][-1], "Poisson, probe"),
                      (1000.0, d["ler"]["membrane"][0][-1], "Poisson, writer"),
                      (1000.0, d["ler"]["membrane"][1][-1], "counted, both")], th)
    rows = []
    for key, name in (("membrane", "Membrane writer"), ("chip", "Chip-fed probe")):
        pois, cnt = (ler[int(np.argmin(np.abs(doses - 100.0)))] for ler in d["ler"][key])
        rows.append((dict(color=colours[key]),
                     [name, f"{d['fanos'][key]:.2f}", f"{d['blur'][key]:.2f} nm", f"{d['nr'][key]:.2f}",
                      f"{d['nr_cv2'][key]:.2f}", f"{pois:.2f} nm", f"{cnt:.2f} nm"]))
    S.table(ground, 378, [(34, "left", "Assumed design point"), (262, "right", "Fano factor"), (358, "right", "address blur"),
                          (438, "right", "variance"), (548, "right", f"with CV² = {DEPOSIT_CV2:.0f}"),
                          (676, "right", "3σ, Poisson"), (S.COLUMN_PX, "right", "3σ, counted")], rows, th)
    return fig


register(FigureSpec(
    name="ghost-noise-vs-address-blur",
    group=GROUP,
    compute=noise_compute,
    draw=noise_draw,
    alt="Left: dose-noise variance over Poisson against address blur over resist blur for Fano factors 0, 0.45 "
        "and 0.66, rising to 1 once the address blur exceeds the resist blur, Monte Carlo markers on the lines, a "
        "dotted diluted curve near 1. Right: 3-sigma edge roughness against dose, Poisson and counted.",
    caption="<strong>A count is worth something only on scales longer than the address blur, and only at best.</strong> "
            "The lines are closed forms for two assumed design points and a lossless channel (3 nm resist blur, 1 nm "
            "address pixels); markers stand where the sampler is valid. Counting fixes primaries, not deposited energy: "
            "a deposit CV² of 5 takes most of the gain away. "
            + _model("closed forms with seeded Monte Carlo markers; primary-counting noise only"),
    pages=("processes/ghost-lithography.md",),
))


# ---------------------------------------------------------------------------
# 4. The current ladder
# ---------------------------------------------------------------------------

LADDER_DOSE = 100.0   # µC/cm²


def ladder_compute(fast: bool):
    huv = native()
    writers = (("membrane", huv.HeraldedWriter.membrane_writer("addressed")), ("chip", huv.HeraldedWriter.chip_probe()))
    out: dict = {"writers": {}}
    for key, w in writers:
        b = w.budget(0.5)
        full = w.budget(1.0)
        dq = _dq(w, open_fraction=0.5, address_pixel_nm=1.0, dose_uc_cm2=LADDER_DOSE, resist_blur_nm=3.0)
        # the addressed writer waits for its slowest pixel: 2.51 for this half-open field (time per µm²), and the
        # factor of a fully open field for the wafer time (charge of a fully exposed wafer)
        fill = dq.get("quota_fill_time_factor", 1.0)
        fill_full = _dq(w, open_fraction=1.0, address_pixel_nm=1.0, dose_uc_cm2=LADDER_DOSE,
                        resist_blur_nm=3.0).get("quota_fill_time_factor", 1.0)
        stages = [("beam at the emitter", b["electron_rate_hz"]),
                  ("pairs into the collection optics", b["pair_rate_hz"]),
                  ("heralds accepted (photons)", b["herald_rate_hz"]),
                  ("electrons delivered to the resist", b["delivered_rate_hz"])]
        out["writers"][key] = {
            "stages": [(name, rate, rate * ELECTRON_CHARGE_C) for name, rate in stages],
            "delivered_pa": b["delivered_current_pa"], "full_pa": full["delivered_current_pa"],
            "wafer_years": dq["wafer_time_years"], "fill": fill, "fill_full": fill_full,
            "time_per_um2": dq["time_per_um2"],
            "beam_pa": w.source.beam_current_pa,
        }
        # charge over the full-acceptance current, times the quota-fill wait, re-evaluated here
        t = fill_full * LADDER_DOSE * 1e-6 * WAFER_CM2 / (full["delivered_current_pa"] * 1e-12) / SECONDS_PER_YEAR
        assert abs(t / dq["wafer_time_years"] - 1.0) < 1e-6, (key, t, dq["wafer_time_years"])
        current = b["delivered_current_pa"]
        assert abs(b["delivered_rate_hz"] * ELECTRON_CHARGE_C * 1e12 - current) < 1e-6 * current + 1e-12
        rates = [r for _, r in stages]
        assert all(a >= c for a, c in zip(rates, rates[1:])), f"{key}: the ladder must descend"
    refs = {"probe": 1e-9, "multibeam": MULTI_BEAM_A}
    out["refs"] = {k: (i, LADDER_DOSE * 1e-6 * WAFER_CM2 / i) for k, i in refs.items()}   # (A, seconds)
    m, c = out["writers"]["membrane"], out["writers"]["chip"]
    # --- physical asserts (the numbers on the quantum page) ---
    assert abs(m["beam_pa"] - 1000.0) < 1e-9 and abs(c["beam_pa"] - 1000.0) < 1e-9
    assert abs(m["delivered_pa"] - 0.0111) < 2e-4 and abs(m["full_pa"] - 0.0223) < 5e-4, (m["delivered_pa"], m["full_pa"])
    assert abs(m["fill"] - 2.51) < 0.01 and abs(m["time_per_um2"] - 226.0) < 1.0, (m["fill"], m["time_per_um2"])
    assert abs(m["wafer_years"] / 2.6e5 - 1.0) < 0.02, m["wafer_years"]
    assert c["fill"] == 1.0 and c["fill_full"] == 1.0, "only the addressed writer reports a quota-fill wait"
    assert 2.5 < m["fill_full"] < 2.7, m["fill_full"]
    assert abs(c["delivered_pa"] - 6.46) < 0.01 and abs(c["wafer_years"] - 347.0) < 1.0, (c["delivered_pa"], c["wafer_years"])
    assert abs(out["refs"]["probe"][1] / SECONDS_PER_YEAR - 2.24) < 0.01, out["refs"]["probe"]
    assert abs(out["refs"]["multibeam"][1] / 3600 - 19.6) < 0.1, out["refs"]["multibeam"]
    out["dose"] = LADDER_DOSE
    return out


def _amp(a: float) -> str:
    for scale, unit in ((1e-6, "µA"), (1e-9, "nA"), (1e-12, "pA"), (1e-15, "fA")):
        if a >= scale * 0.999:
            v = a / scale
            return f"{v:.3g} {unit}"
    return f"{a / 1e-18:.3g} aA"


def _years(seconds: float) -> str:
    y = seconds / SECONDS_PER_YEAR
    if y < 1:
        return f"{seconds / 3600:.0f} hours"
    if y < 1e3:
        return f"{y:.3g} years"
    return f"{S.sci(y, 2)} years"


def ladder_draw(d, th: S.Theme):
    fig, ground = S.canvas(424)
    S.heading(ground, 0, 18, f"What is left of a {_amp(1e-9)} beam, as a current", th)
    S.key_row(ground, 0, 40, [S.swatch(th.s(1), th, "o"), S.swatch(th.s(2), th, "o"), S.swatch(th.ink2, th, "o", filled=False)],
              ["membrane writer (assumed)", "chip-fed probe (assumed)", "reference, not model output"], columnspacing=1.6)
    names = [name for name, _rate, _amps in d["writers"]["membrane"]["stages"]]
    refs = (("ungated probe", "probe", ""), ("multi-beam mask writer, published", "multibeam", "up to "))
    row = 30.0
    ax = S.place(fig, 216, 58, 560, row * (len(names) + len(refs)))
    S.style_axes(ax, th, grid="x")
    ax.set_xscale("log")
    ax.set_xlim(3e-15, 4e-6)
    ax.set_ylim(len(names) + len(refs), 0)
    ax.spines["left"].set_visible(False)
    for k in range(1, len(names) + len(refs)):
        ax.axhline(k, color=th.axis if k == len(names) else th.grid, linewidth=S.HAIR_PT, zorder=0.5)
    for slot, key in enumerate(("membrane", "chip"), start=1):
        stages = d["writers"][key]["stages"]
        # down through a row, then along the line between two rows to what the next step leaves
        path = [(stages[0][2], 0.5)] + [(a, k + 1) for k in range(len(stages) - 1) for a in (stages[k][2], stages[k + 1][2])]
        ax.plot(*zip(*path, (stages[-1][2], len(stages) - 0.5)), color=S.mix(th.s(slot), th.surface, 0.55),
                transform=S._offset(ax, 0, 1 if slot == 1 else -1), zorder=2, solid_joinstyle="miter")
        for k, (_name, rate, a) in enumerate(stages):
            S.dot(ax, [a], [k + 0.5], th.s(slot) if k else th.ink, th, zorder=4)
            if k or slot == 1:
                S.note(ax, (a, k + 0.5), f"{_amp(a)}, {S.sci(rate, 2)} /s", th, 10, 0)
    for k, (_name, key, prefix) in enumerate(refs):
        a = d["refs"][key][0]
        S.dot(ax, [a], [len(names) + k + 0.5], th.ink2, th, filled=False, zorder=4)
        S.note(ax, (a, len(names) + k + 0.5), prefix + _amp(a), th, -10 if key == "multibeam" else 10, 0)
    ax.set_xticks([1e-14, 1e-12, 1e-10, 1e-8, 1e-6], ["10 fA", "1 pA", "100 pA", "10 nA", "1 µA"])
    ax.set_yticks(np.arange(len(names) + len(refs)) + 0.5, names + [r[0] for r in refs])
    ax.minorticks_off()
    ax.tick_params(axis="y", length=0)
    m, c = d["writers"]["membrane"], d["writers"]["chip"]
    hollow = dict(color=th.ink2, markerfacecolor=th.surface, markeredgewidth=1.6 * S.PX, markersize=S.MARKER_PT * 0.93)
    rows = [(dict(color=th.s(1)), ["Membrane writer, addressed", f"{_amp(m['full_pa'] * 1e-12)}, every herald accepted",
                                   f"× {m['fill_full']:.2f}", _years(m["wafer_years"] * SECONDS_PER_YEAR)]),
            (dict(color=th.s(2)), ["Chip-fed probe, scanned", _amp(c["full_pa"] * 1e-12), "–",
                                   _years(c["wafer_years"] * SECONDS_PER_YEAR)])]
    rows += [(hollow, [name.split(",")[0].capitalize(), prefix + _amp(d["refs"][key][0]), "–",
                       _years(d["refs"][key][1])]) for name, key, prefix in refs]
    columns = [(0, "left", "Time for a 300 mm wafer"), (450, "right", "delivered current"),
               (600, "right", "wait, slowest pixel"), (S.COLUMN_PX, "right", f"at {d['dose']:.0f} µC/cm²")]
    S.table(ground, 292, columns, rows, th)
    return fig


register(FigureSpec(
    name="ghost-current-ladder",
    group=GROUP,
    compute=ladder_compute,
    draw=ladder_draw,
    alt="Steps on a log axis from a 1 nA beam down to the electrons delivered: 11 fA for the assumed membrane writer, "
        "6.5 pA for the assumed chip-fed probe, with hollow references at 1 nA and 1 µA; below, the time a 300 mm "
        "wafer's charge takes at 100 µC/cm²: 260,000 years, 347 years, 2.2 years, 20 hours.",
    caption="<strong>Heralding spends the beam current: 1 nA becomes femtoamperes or picoamperes.</strong> The dots are "
            "the rates of the counting budget for two assumed design points; no such writer exists. The wafer times are "
            "charge over current, D·A/I, and the addressed writer also waits for its slowest pixel. The two references, "
            "an ungated probe and a mask writer's published total, are not model output. "
            + _model("assumed design points; charge over current, no other overheads"),
    pages=("processes/ghost-lithography.md",),
))
