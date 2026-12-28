"""Deep-lithography figures: LIGA, multilayer mirrors, the volumetric chain, CAR bake, Talbot, interference, grayscale.

Every spec here is engine output at the parameters its caption states. Physical asserts live in
``compute()`` (``make_all.py --verify --group deep`` runs them without drawing). The canonical
process scene, shared by ``process-pipeline-strip``, ``levelset-development``, ``volumetric-latent-xz``
and ``config-volumetric-dose-window``, is the CAR figure's: F₂ 157.63 nm, NA 0.75, σ 0.7,
150 nm lines on a 300 nm pitch, 150 nm of the default (illustrative, low-contrast) resist on Si.
"""

from __future__ import annotations

import base64
import struct
import zlib

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

import style as S
from common import FigureSpec, between_samples, native, register, stated

WAVELENGTH_NM = 157.63


def _scene(huv):
    """The canonical process scene: F₂ σ 0.7, NA 0.75, 150/300 nm lines."""
    return (huv.SourceConfig.f2_laser(0.7), huv.OpticsConfig(numerical_aperture=0.75),
            huv.MaskConfig.line_space(150.0, 300.0))


def _rms(a, b) -> float:
    """Relative rms difference of two profiles."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(np.sqrt(np.mean((a - b) ** 2)) / np.sqrt(np.mean(b ** 2)))


def _contrast(p) -> float:
    p = np.asarray(p, dtype=float)
    return float((p.max() - p.min()) / (p.max() + p.min()))


# ---------------------------------------------------------------------------
# 1. LIGA depth dose: beam filters trade top dose against exposure time
# ---------------------------------------------------------------------------

LIGA_FILTERS = ((None, "no filter"), ([("Be", 100.0)], "100 µm Be"), ([("kapton", 125.0)], "125 µm Kapton"),
                ([("Al", 20.0)], "20 µm Al"))


def liga_dose_compute(fast: bool):
    huv = native()
    bm = huv.SourceConfig.synchrotron_liga_bending_magnet()
    out = []
    for filt, label in LIGA_FILTERS:
        r = huv.simulate_liga(source=bm, source_distance_m=15.0, vertical_scan_mm=50.0, filters=filt, grid_size=32,
                              pixel_nm=200.0, nz=16, diffraction="gaussian")
        z, dose = r.depth_dose
        out.append({"label": label, "z": np.asarray(z), "dose": np.asarray(dose), "time": r.exposure_time_s,
                    "ratio": r.dose_ratio, "e_top": r.mean_energy_top_kev, "e_bot": r.mean_energy_bottom_kev,
                    "charge": r.exposure_charge_ma_h})
    # every curve is scaled to the 3 kJ/cm³ bottom target; a filtered beam always lowers the top dose
    assert all(abs(r["dose"][-1] - 3.0) < 0.05 for r in out), "bottom dose is not the 3 kJ/cm³ target"
    assert out[0]["dose"][0] > max(r["dose"][0] for r in out[1:]), "an unfiltered beam must give the highest top dose"
    # the caption: of the three filters, beryllium alone leaves the top above the damage ceiling
    assert [r["label"] for r in out if r["dose"][0] > 20.0] == ["no filter", "100 µm Be"]
    return out


def _through_pmma(title: str, colors, rows, th: S.Theme, height: float):
    """The depth-dose chart of the LIGA figures: every beam delivers the clearing dose at the bottom."""
    fig, ground = S.canvas(height)
    S.heading(ground, 34, 18, title, th)
    ax = S.place(fig, 34, 46, S.COLUMN_PX - 50, 200)
    S.style_axes(ax, th)
    ax.set_yscale("log")
    for color, r in zip(colors, rows):
        ax.plot(r["z"], r["dose"], color=color, zorder=3)
    S.limit_line(ax, 20.0, th, "damage ceiling, 20 kJ/cm³", axis="y", where=0.995, side="left", va="bottom")
    S.limit_line(ax, 3.0, th, "clearing dose, 3 kJ/cm³", axis="y", where=0.005, side="right", va="top")
    ax.set_xlim(0, 500)
    ax.set_ylim(2, 100)
    ax.set_yticks([2, 5, 10, 20, 50, 100], ["2", "5", "10", "20", "50", "100"])
    ax.minorticks_off()
    ax.set_xlabel("Depth in PMMA (µm)")
    ax.set_ylabel("Absorbed dose (kJ/cm³)")
    return fig, ground


def liga_dose_draw(rows, th: S.Theme):
    colors = [th.s(slot) for slot in range(1, len(rows) + 1)]
    fig, ground = _through_pmma("Dose through 500 µm of PMMA behind four beam filters", colors, rows, th, 422)
    S.table(ground, 298, [(0, "left", "Beam filter"), (300, "right", "Dose at the top (kJ/cm³)"), (430, "right", "Top ÷ bottom"),
                          (580, "right", "Exposure time (s)"), (S.COLUMN_PX, "right", "Beam charge (mA·h)")],
            [({"color": color}, [r["label"], f"{r['dose'][0]:.1f}", f"{r['ratio']:.1f}", f"{r['time']:.0f}", f"{r['charge']:.1f}"])
             for color, r in zip(colors, rows)], th)
    return fig


register(FigureSpec(
    name="liga-depth-dose",
    group="deep",
    compute=liga_dose_compute,
    draw=liga_dose_draw,
    alt="Log-scale depth-dose curves through 500 micrometres of PMMA for no filter and Be, Kapton and Al "
        "filters, over a table of their numbers; unfiltered the top dose is about 62 kJ/cm3, far above the "
        "20 kJ/cm3 damage ceiling, while the aluminium filter keeps it near 9 kJ/cm3 for a longer exposure.",
    caption="<strong>A harder beam flattens the depth dose.</strong> Only Kapton and aluminium keep the top below the "
            "damage ceiling, and each filter costs exposure time. The mask is 20 µm Au on 2 µm Ti, and every curve is "
            "scaled to 3 kJ/cm³ at the bottom. The times are absolute (2.5 GeV / 1.5 T bending magnet at 200 mA, 15 m, "
            "50 mm scan). <em>Model: LIGA / deep X-ray depth dose and exposure time ✅ (NIST μ and μ<sub>en</sub>, "
            "bending-magnet photons per ln E; scan-averaged collimated beam, no beamline mirrors).</em>",
    pages=("processes/liga-deep-xray.md", "python-api-modules.md"),
))


# ---------------------------------------------------------------------------
# 2. LIGA edge: Fresnel diffraction vs the legacy Gaussian blur; sidewall with depth
# ---------------------------------------------------------------------------

EDGE_E_KEV, EDGE_GAP_UM = 8.0, 100.0


def liga_edge_compute(fast: bool):
    huv = native()
    mono = [(EDGE_E_KEV, 1.0)]
    common_kw = dict(spectrum_table=mono, absorber_thickness_um=200.0, membrane_thickness_um=0.0,
                     proximity_gap_um=EDGE_GAP_UM)
    fres = huv.liga_edge_profile(depths_um=[0.0], dx_nm=1.0, x_min_nm=-400.0, x_max_nm=400.0, **common_kw)
    # the legacy model, from the simulator's own Gaussian path: a periodic line whose left edge we cut out
    pitch, cd, n = 4000.0, 2000.0, 1024
    gauss = huv.simulate_liga(diffraction="gaussian", cd_nm=cd, pitch_nm=pitch, grid_size=n, pixel_nm=pitch / n,
                              nz=4, energy_bins=1, **common_kw)
    vol = np.asarray(gauss.volume.values)
    xg = np.asarray(gauss.volume.x_nm)
    row = vol[0, vol.shape[1] // 2]
    open_level = float(np.median(row[np.abs(xg) > 1500]))
    # absorber spans [-1000, 1000]; around its left edge the open side is x < -1000: flip so absorber is x < 0
    sel = np.abs(xg + cd / 2) <= 400
    xg_rel = -(xg[sel] + cd / 2)
    order = np.argsort(xg_rel)
    bm = huv.SourceConfig.synchrotron_liga_bending_magnet()
    depths = [0.0, 125.0, 250.0, 375.0, 500.0]
    poly = huv.liga_edge_profile(source=bm, depths_um=depths, dx_nm=2.0, x_min_nm=-600.0, x_max_nm=600.0)
    thr = 2.5
    fresnel = np.asarray(fres.dose_kj_cm3)[0] / float(np.asarray(fres.open_dose_kj_cm3)[0])
    x = np.asarray(fres.x_nm)
    # the textbook knife edge: 0.25 of the open field at the geometric edge, a 1.37 first maximum
    at_edge = float(np.interp(0.0, x, fresnel))
    assert abs(at_edge - 0.25) < 0.03, f"Fresnel edge value {at_edge:.3f} is not the knife-edge 0.25"
    assert abs(fresnel.max() - 1.37) < 0.03, f"Fresnel first maximum {fresnel.max():.3f} is not 1.37"
    edges, sidewall = poly.edge_positions_nm(thr), poly.sidewall_angle_deg(thr)
    assert abs(sidewall - np.degrees(np.arctan(np.polyfit(np.array(depths) * 1e3, edges, 1)[0]))) < 1e-6  # a fitted line
    if not fast:  # the numbers in the caption, here and below: a coarse run comes close, but not to every digit
        stated(edges[-1] - edges[0], "310")
        stated(sidewall, "0.033")
    return {
        "x": x, "fresnel": fresnel,
        "xg": xg_rel[order], "gauss": row[sel][order] / open_level,
        "poly_x": np.asarray(poly.x_nm), "poly": np.asarray(poly.dose_kj_cm3), "depths": depths, "thr": thr,
        "edges": edges,
        "lam_nm": 1.23984193 / EDGE_E_KEV,
    }


def liga_edge_draw(d, th: S.Theme):
    fig, _ground = S.canvas(326)
    ax1 = S.place(fig, 34, 46, 320, 232)
    ax2 = S.place(fig, 424, 46, 300, 232)
    for ax in (ax1, ax2):
        S.style_axes(ax, th)
        ax.axvspan(-400, 0, color=th.band, zorder=0, lw=0)
        ax.text(0.02, 0.975, "behind the absorber", transform=ax.transAxes, color=th.ink2, fontsize=S.SMALL_PT, va="top")
        ax.set_xlim(-400, 400)
        ax.set_xticks([-400, -200, 0, 200, 400])
        ax.set_xlabel("x from the absorber edge (nm)")

    at_edge, first = float(np.interp(0.0, d["x"], d["fresnel"])), int(np.argmax(d["fresnel"]))
    ax1.plot(d["xg"], d["gauss"], color=th.s(2), zorder=3)
    ax1.plot(d["x"], d["fresnel"], color=th.s(1), zorder=4)
    S.dot(ax1, [0.0, d["x"][first]], [at_edge, d["fresnel"][first]], th.s(1), th, zorder=5)
    S.note(ax1, (0.0, at_edge), f"{at_edge:.2f} at the edge", th, 9, -7)
    S.note(ax1, (d["x"][first], d["fresnel"][first]), f"Fresnel, up to {d['fresnel'][first]:.2f}", th, 9, 2, va="center")
    S.note(ax1, (-25.0, float(np.interp(-25.0, d["xg"], d["gauss"]))), "Gaussian, σ = ½√(λg)", th, -9, 0,
           path_effects=[])
    ax1.set_ylim(0, 1.5)
    ax1.set_yticks([0, 0.5, 1.0, 1.5])
    ax1.set_ylabel("Dose at the resist top (open field = 1)")
    ax1.set_title(f"(a) {EDGE_E_KEV:.0f} keV, {EDGE_GAP_UM:.0f} µm gap: √(λg) = {np.sqrt(d['lam_nm'] * EDGE_GAP_UM * 1e3):.0f} nm")

    ax2.set_yscale("log")
    cols = S.ordinal(th, len(d["depths"]))
    for col, prof in zip(cols, d["poly"]):
        ax2.plot(d["poly_x"], prof, color=col, zorder=3)
    S.limit_line(ax2, d["thr"], th, "threshold", axis="y", where=0.99, side="left", va="top")
    for col, e in zip(cols, d["edges"]):
        S.dot(ax2, [e], [d["thr"]], col, th, size_px=7, zorder=5)
    S.end_labels(ax2, [(400.0, float(np.interp(400.0, d["poly_x"], prof)), "top" if z == 0 else f"{z:.0f} µm")
                       for z, prof in zip(d["depths"], d["poly"])], th)
    ax2.set_ylim(0.03, 200)
    ax2.set_yticks([0.1, 1, 10, 100], ["0.1", "1", "10", "100"])
    ax2.minorticks_off()
    ax2.set_ylabel("Absorbed dose (kJ/cm³)")
    ax2.set_title("(b) Bending-magnet beam, five depths")
    return fig


register(FigureSpec(
    name="liga-fresnel-edge",
    group="deep",
    compute=liga_edge_compute,
    draw=liga_edge_draw,
    alt="Left: dose across an absorber edge at 8 keV, where Fresnel diffraction gives the knife-edge 0.25 at the "
        "edge and ringing up to 1.37, unlike the smooth legacy Gaussian blur; right: dose across the edge at five "
        "depths of the polychromatic beam, the developed edge moving about 300 nm over 500 µm.",
    caption="<strong>At a LIGA absorber edge the dose rings: Fresnel diffraction, not a Gaussian blur.</strong> (a) In "
            "monochromatic X-rays the default Fresnel model gives the knife-edge pattern, the "
            "legacy <code>gaussian</code> option a smoothed step. (b) In an unfiltered bending-magnet beam the "
            "developed edge (dots, 2.5 kJ/cm³ threshold) moves 310 nm over 500 µm; a straight line fitted through the "
            "five depths stands 0.033° from vertical. <em>Model: LIGA proximity diffraction ✅ (🔶 thin-screen absorber; no photo- or "
            "secondary-electron transport).</em>",
    pages=("processes/liga-deep-xray.md", "README.md", "history/parallel-paths.md"),
    extra={"width": {"README.md": S.COLUMN_PX}},
))


# ---------------------------------------------------------------------------
# 3. Multilayer mirrors: Mo/Si at 13.5 nm, La/B4C and La/B at 6.6-6.7 nm
# ---------------------------------------------------------------------------


def multilayer_compute(fast: bool):
    huv = native()
    mosi = huv.MultilayerMirror.mo_si(40, 6.9, 0.4)
    lam1 = np.linspace(12.8, 14.2, 141 if fast else 561)
    lab4c = huv.MultilayerMirror.la_b4c(200, huv.tune_multilayer_period("la_b4c", 6.7, 200), 0.4)
    lab = huv.MultilayerMirror.la_b(200, huv.tune_multilayer_period("la_b", 6.65, 200), 0.4)
    lam2 = np.linspace(6.45, 6.95, 201 if fast else 801)
    ang = np.linspace(0, 25, 101 if fast else 251)
    out = {
        "lam1": lam1, "mosi": np.asarray(mosi.reflectance_curve(lam1)), "mosi_peak": mosi.peak(12.8, 14.2),
        "mosi_fwhm": mosi.bandwidth_fwhm_nm(12.8, 14.2),
        "lam2": lam2, "lab4c": np.asarray(lab4c.reflectance_curve(lam2)), "lab": np.asarray(lab.reflectance_curve(lam2)),
        "lab4c_peak": lab4c.peak(6.45, 6.95), "lab_peak": lab.peak(6.45, 6.95),
        "lab4c_d": lab4c.period_nm, "lab_d": lab.period_nm,
        "ang": ang,
        "s": np.asarray(mosi.reflectance_vs_angle(13.5, ang, "te")),
        "p": np.asarray(mosi.reflectance_vs_angle(13.5, ang, "tm")),
    }
    # the matrix row's own numbers: ideal Mo/Si 73.0 % at 13.48 nm
    lp, rp = out["mosi_peak"]
    assert abs(rp - 0.730) < 0.005 and abs(lp - 13.48) < 0.02, f"Mo/Si peak {rp:.3f} at {lp:.2f} nm drifted"
    # at normal incidence s and p coincide; by 20° the Bragg peak has walked off (the page's 4.2 % s)
    assert abs(out["s"][0] - out["p"][0]) < 1e-9, "s and p must coincide at normal incidence"
    assert out["s"][-1] < 0.1 and out["p"][-1] < 0.1, "Mo/Si reflectance at 25° should be far below the Bragg peak"
    if not fast:  # as the table of materials.md gives them
        stated(_width_at_half(out["lam2"], out["lab4c"]), "0.061")
        stated(_width_at_half(out["lam2"], out["lab"]), "0.067")
    return out


def _width_at_half(x, y) -> float:
    """Full width of a single peak at half its height, interpolated between the samples."""
    half, k = y.max() / 2, np.flatnonzero(y >= y.max() / 2)
    lo = np.interp(half, y[k[0] - 1:k[0] + 1], x[k[0] - 1:k[0] + 1])
    hi = np.interp(-half, -y[k[-1]:k[-1] + 2], x[k[-1]:k[-1] + 2])
    return float(hi - lo)


def multilayer_draw(d, th: S.Theme):
    fig, ground = S.canvas(406)
    axes = [S.place(fig, x, 46, 214, 206) for x in (30, 298, 566)]
    for ax in axes:
        S.style_axes(ax, th)
        ax.set_ylim(0, 90)
        ax.set_yticks([0, 20, 40, 60, 80])
        ax.set_ylabel("Reflectance (%)" if ax is axes[2] else "Reflectance, normal incidence (%)")

    ax = axes[0]
    ax.plot(d["lam1"], 100 * d["mosi"], color=th.s(1), zorder=3)
    S.limit_line(ax, 70.15, th, "record", axis="y", where=1.0, side="left", va="bottom")
    ax.set_xlim(12.8, 14.2)
    ax.set_xticks([13.0, 13.5, 14.0])
    ax.set_xlabel("Wavelength (nm)")
    ax.set_title("(a) Mo/Si")

    ax = axes[1]
    ax.plot(d["lam2"], 100 * d["lab4c"], color=th.s(2), zorder=3)
    ax.plot(d["lam2"], 100 * d["lab"], color=th.s(3), zorder=3)
    S.limit_line(ax, 64.1, th, "La/B record", axis="y", where=1.0, side="left", va="bottom")
    S.note(ax, (d["lab_peak"][0], 100 * d["lab_peak"][1]), "La/B", th, -12, 0)
    S.note(ax, (d["lab4c_peak"][0], 100 * d["lab4c_peak"][1]), "La/B$_4$C", th, 12, -14)
    ax.set_xlim(6.45, 6.95)
    ax.set_xticks([6.5, 6.7, 6.9])
    ax.set_xlabel("Wavelength (nm)")
    ax.set_title("(b) La/B$_4$C and La/B")

    ax = axes[2]
    for curve, color in ((d["s"], th.s(1)), (d["p"], th.s(4))):
        ax.plot(d["ang"], 100 * curve, color=color, zorder=3)
    k = int(np.argmin(np.abs(d["s"] - 0.45)))
    S.note(ax, (d["ang"][k], 45), "s", th, 8, 0)
    k = int(np.argmin(np.abs(d["p"] - 0.45)))
    S.note(ax, (d["ang"][k], 45), "p", th, -8, 0)
    ax.set_xlim(0, 25)
    ax.set_xticks([0, 10, 20])
    ax.set_xlabel("Angle of incidence (°)")
    ax.set_title("(c) Mo/Si at 13.5 nm")

    def peak(p):
        return f"{100 * p[1]:.1f} % at {p[0]:.2f} nm"

    widths = _width_at_half(d["lam2"], d["lab4c"]), _width_at_half(d["lam2"], d["lab"])
    S.table(ground, 304, [(0, "left", "Mirror"), (270, "right", "Period"), (450, "right", "Computed peak"),
                          (610, "right", "Width at half height"), (S.COLUMN_PX, "right", "Measured record")],
            [({"color": th.s(1)}, ["Mo/Si, 40 periods", "6.9 nm", peak(d["mosi_peak"]), f"{d['mosi_fwhm']:.2f} nm", "≈ 70.15 % (2007)"]),
             ({"color": th.s(2)}, ["La/B$_4$C, 200 periods", f"{d['lab4c_d']:.3f} nm", peak(d["lab4c_peak"]), f"{widths[0]:.3f} nm", "–"]),
             ({"color": th.s(3)}, ["La/B, 200 periods", f"{d['lab_d']:.3f} nm", peak(d["lab_peak"]), f"{widths[1]:.3f} nm", "64.1 % (2015)"])], th)
    return fig


register(FigureSpec(
    name="materials-multilayer",
    group="deep",
    compute=multilayer_compute,
    draw=multilayer_draw,
    alt="Three reflectance charts: a Mo/Si multilayer peaking near 73 percent at 13.5 nm with a 0.6 nm "
        "bandwidth; La/B4C and La/B multilayers near 6.7 nm with much narrower peaks; and Mo/Si reflectance "
        "falling with angle of incidence, faster for p polarization.",
    caption="<strong>Computed peaks sit above the measured records, because every interface here is ideal.</strong> "
            "The Parratt recursion uses CXRO/Henke constants and leaves out interdiffusion and roughness. The records "
            "are the best reported measured reflectances, for La/B from Opt. Lett. 40, 3778 (2015). <em>Model: "
            "EUV/BEUV multilayer mirrors ✅ (matches the CXRO calculator within 3·10⁻³; no interdiffusion layers by "
            "default).</em>",
    pages=("materials.md", "future/beyond-euv.md", "history/euv.md", "sources/lpp.md"),
))


# ---------------------------------------------------------------------------
# 4. Level-set vs fast-marching development, with and without surface inhibition
# ---------------------------------------------------------------------------

DEV_T = 3.0


def dev_compute(fast: bool):
    huv = native()
    dx, dz = (2.0, 4.0) if fast else (1.0, 2.0)
    nx, nz, ny = int(128 / dx), int(100 / dz), 2
    x = (np.arange(nx) + 0.5) * dx - nx * dx / 2
    m = 1 - 0.9 * np.exp(-x ** 2 / (2 * 20.0 ** 2))  # exposed Gaussian trench in the PAC field, uniform in depth
    vol = np.ascontiguousarray(np.broadcast_to(m[None, None, :], (nz, ny, nx)))
    V = huv.VolumetricResult.from_array(vol, (-nx * dx / 2, nx * dx / 2), (0.0, ny * dx), (0.0, nz * dz))
    res = huv.ResistConfig()
    out = {"x": x, "z": (np.arange(nz) + 0.5) * dz, "m": m, "cases": {}}
    for key, rs, depth in (("plain", 1.0, 0.0), ("inhibited", 0.1, 10.0)):
        ls = huv.develop_level_set(V, res, DEV_T, surface_rate_ratio=rs, inhibition_depth_nm=depth)
        fm = huv.develop_fast_marching(V, res, dx, dz, surface_rate_ratio=rs, inhibition_depth_nm=depth,
                                       lateral="periodic")
        out["cases"][key] = {
            "ls": np.asarray(ls.arrival_times.values)[:, 0, :],
            "fm": np.asarray(fm.values)[:, 0, :],
            "steps": ls.steps,
        }
    # the two solvers agree: the developed fractions at DEV_T differ by less than a few per cent
    for key, c in out["cases"].items():
        f_ls = np.mean(np.where(np.isfinite(c["ls"]), c["ls"], 1e9) <= DEV_T)
        f_fm = np.mean(np.where(np.isfinite(c["fm"]), c["fm"], 1e9) <= DEV_T)
        assert abs(f_ls - f_fm) < 0.05, f"{key}: level set and FMM developed fractions differ ({f_ls:.3f} vs {f_fm:.3f})"
    return out


def past_the_end(arrival, t_end: float):
    """Arrival times with the cells next to the front filled in: a level set stops at ``t_end`` and knows no later ones.

    Each of them gets the time at which the front would be there at its last speed. A contour against "never" would snap
    to the cell centres instead and draw a smooth front as a staircase.
    """
    reached = np.isfinite(arrival) & (arrival < 1e8)
    known = np.pad(np.where(reached, arrival, np.nan), 2, constant_values=np.nan)
    later = np.full(arrival.shape, np.inf)
    for axis in (0, 1):
        for step in (1, -1):
            near, far = (np.roll(known, k * step, axis)[2:-2, 2:-2] for k in (1, 2))
            later = np.fmin(later, np.where(near > far, 2 * near - far, np.inf))
    return np.where(reached, arrival, np.minimum(np.maximum(later, 1.0001 * t_end), 1e9))


def dev_draw(d, th: S.Theme):
    fig, ground = S.canvas(292)
    x, z = d["x"], d["z"]
    dx, dz = x[1] - x[0], z[1] - z[0]
    thick, thin = S.LINE_PT * 1.9, S.LINE_PT * 0.7
    field = np.broadcast_to(1 - d["m"][None, :], (len(z), len(x)))
    axes = [S.place(fig, left, 74, 340, 170) for left in (34, 392)]
    for ax, key, title in zip(axes, ("plain", "inhibited"), ("(a) No surface inhibition", "(b) Surface inhibition, r = 0.1, δ = 10 nm")):
        im = ax.imshow(field, origin="upper", extent=[x[0] - dx / 2, x[-1] + dx / 2, z[-1] + dz / 2, z[0] - dz / 2],
                       aspect="auto", cmap=S.field_cmap(), vmin=0, vmax=1, interpolation="bilinear")
        for solver, color, width in (("fm", th.s(2), thick), ("ls", th.ink, thin)):
            ax.contour(x, z, past_the_end(d["cases"][key][solver], DEV_T), levels=[DEV_T], colors=[color], linewidths=width)
        S.image_axes(ax, th)
        ax.set_title(title)
        ax.set_xlabel("x (nm)")
        ax.set_xlim(-60, 60)
        ax.set_xticks([-40, -20, 0, 20, 40])
        ax.set_ylim(60, 0)
        ax.set_yticks([0, 20, 40, 60])
    axes[0].set_ylabel("Depth below the original surface (nm)")
    axes[1].tick_params(labelleft=False)
    S.colorbar(fig, im, axes[1], th, "Exposed fraction, 1 − m", ticks=[0, 0.5, 1])
    S.key_row(ground, 34, 12, [Line2D([], [], color=th.s(2), linewidth=thick), Line2D([], [], color=th.ink, linewidth=thin)],
              [f"fast marching, arrival time {DEV_T:.0f} s", f"level set, front at {DEV_T:.0f} s"])
    return fig


register(FigureSpec(
    name="volumetric-levelset-vs-fmm",
    group="deep",
    compute=dev_compute,
    draw=dev_draw,
    alt="Two cross-sections of a developing resist trench over an exposure map: the level-set and fast-marching "
        "development fronts after 3 seconds coincide; with surface inhibition both show a narrowed neck a few "
        "nanometres below the top surface (T-top).",
    caption="<strong>Two solvers, one front: the thin and the thick line coincide.</strong> The moving-boundary level "
            "set and the static-rate fast-marching arrival time agree within a grid cell. The trench is exposed "
            "uniformly in depth (PAC m = 1 − 0.9·exp(−x²/2·20²), default Mack resist). Surface inhibition necks the "
            "opening just below the surface, the T-top. <em>Model: 3D development (fast marching) ✅ · 3D development "
            "(level set) ✅ (🔶 first order; phenomenological inhibition constants).</em>",
    pages=("processes/volumetric-exposure.md", "python-api-modules.md"),
))


# ---------------------------------------------------------------------------
# 5. Chemically amplified resist: quencher sweep and the x-z deprotection map
# ---------------------------------------------------------------------------

CAR_QUENCH = (0.0, 0.1, 0.2, 0.3)


def car_compute(fast: bool):
    huv = native()
    # (a) the 1-D acid profile used in the CAR tests: smooth periodic latent image, period 128 nm
    period = 128.0
    xs = (np.arange(64) + 0.5) * 2.0
    h0 = 0.6 * 0.5 * (1 + np.tanh(3 * np.cos(2 * np.pi * (xs / period - 0.5))))
    vol1 = np.ascontiguousarray(np.repeat((1 - h0)[None, None, :], 2, axis=1))
    V1 = huv.VolumetricResult.from_array(vol1, (0.0, period), (0.0, 4.0), (0.0, 2.0))
    sweep = {q: 1 - np.asarray(huv.peb_car(V1, quencher=q).protected.values)[0, 0] for q in CAR_QUENCH}
    # (b, c) a real volumetric latent image (F2, 150/300 nm L/S, 150 nm resist on Si) before and after the bake
    src, optics, mask = _scene(huv)
    grid = mask.commensurate_grid(64 if fast else 128, 4.6875)
    lat = huv.expose_volumetric(src, optics, mask, huv.FilmStackConfig(), huv.ResistConfig(), grid,
                                dose_mj_cm2=40.0, nz=32 if fast else 64, n_defocus_planes=4, dose_steps=5)
    car = huv.peb_car(lat)
    acid0 = 1 - np.asarray(lat.values)
    dep = 1 - np.asarray(car.protected.values)
    mid = acid0.shape[1] // 2
    # more quencher deprotects less, everywhere
    peaks = [float(sweep[q].max()) for q in CAR_QUENCH]
    assert all(a > b for a, b in zip(peaks, peaks[1:])), f"deprotection peaks not monotone in quencher: {peaks}"
    return {"xs": xs, "h0": h0, "sweep": sweep, "x": np.asarray(lat.x_nm), "z": np.asarray(lat.z_nm),
            "acid": acid0[:, mid, :], "dep": dep[:, mid, :]}


def car_draw(d, th: S.Theme):
    fig, ground = S.canvas(300)
    cols = S.ordinal(th, len(CAR_QUENCH))
    S.heading(ground, 34, 18, "(a) Deprotected fraction", th)
    S.key_row(ground, 34, 34, [S.swatch(c, th) for c in cols],
              [f"quencher {q:g}" if k == 0 else f"{q:g}" for k, q in enumerate(CAR_QUENCH)])
    ax = S.place(fig, 34, 52, 290, 200)
    S.style_axes(ax, th)
    ax.plot(d["xs"], d["h0"], color=th.ink2, linewidth=S.HAIR_PT * 1.3, linestyle=(0, (4, 3)), zorder=2)
    S.note(ax, (64, 0.6), "acid before\nthe bake", th, 0, -6)
    for col, q in zip(cols, CAR_QUENCH):
        ax.plot(d["xs"], d["sweep"][q], color=col, zorder=3)
    ax.set_xlim(0, 128)
    ax.set_xticks([0, 32, 64, 96, 128])
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_xlabel("x (nm)")

    x, z = d["x"], d["z"]
    dx, dz = x[1] - x[0], z[1] - z[0]
    maps = [S.place(fig, 384, top, 348, 87) for top in (46, 165)]
    for axm, key, title in zip(maps, ("acid", "dep"), ("(b) Acid after the exposure", "(c) Deprotected after the bake")):
        im = axm.imshow(d[key], origin="upper", extent=[x[0] - dx / 2, x[-1] + dx / 2, z[-1] + dz / 2, z[0] - dz / 2],
                        aspect="auto", cmap=S.field_cmap(), vmin=0, vmax=1, interpolation="bilinear")
        S.image_axes(axm, th)
        axm.set_xticks([-300, -150, 0, 150, 300])
        axm.set_yticks([0, 75, 150])
        axm.set_title(title)
    maps[0].tick_params(labelbottom=False)
    maps[0].set_ylabel("Depth in the resist (nm)")
    maps[1].set_xlabel("x (nm)")
    S.colorbar(fig, im, maps[::-1], th, "Fraction", ticks=[0, 0.5, 1])  # the upper map carries the bar and its name
    return fig


register(FigureSpec(
    name="resist-car-deprotection",
    group="deep",
    compute=car_compute,
    draw=car_draw,
    alt="Left: deprotection profiles across a 128 nm period for quencher loadings 0 to 0.3, sharper and narrower "
        "with more quencher. Right: cross-sections through a 150 nm resist showing standing-wave bands in the "
        "photo-acid after exposure and their smoothing into a deprotected trench after the bake.",
    caption="<strong>More quencher, less deprotection and a steeper edge.</strong> The acid/quencher "
            "reaction–diffusion runs at the default rates (60 s, k<sub>amp</sub> 0.1 s⁻¹, D<sub>acid</sub> 2 nm²/s). "
            "(a) starts from one fixed acid profile, (b, c) from a volumetric latent image of 150 nm lines at 300 nm "
            "pitch (157.63 nm, NA 0.75) in 150 nm of resist on silicon, so standing waves band the acid. <em>Model: "
            "volumetric exposure 🔶 · chemically amplified bake 🔶 (standard Mack/PROLITH-class equations; illustrative "
            "constants, no acid loss).</em>",
    pages=("processes/resist-models.md",),
    extra={"model_rows": {"volumetric exposure": "Volumetric (z-resolved) exposure",
                          "chemically amplified bake": "Chemically amplified bake (acid/quencher reaction–diffusion)"}},
))


# ---------------------------------------------------------------------------
# 6. Talbot carpet and the DTL image
# ---------------------------------------------------------------------------

#: Open fraction of the binary amplitude grating the Talbot carpet and the fly-through draw. A 50 % grating has
#: no period-halved image at z_T/4: its paraxial field there is t(x) − i·t(x + p/2), so I = (t(x)² + t(x + p/2)²)/2
#: = 1/2 everywhere and only the ±10-order truncation ripple remains. The textbook fractional-Talbot image the
#: pages describe needs duty ≠ 0.5; ``_talbot_quarter`` checks both statements against the engine.
TALBOT_DUTY = 0.25


#: z samples per shown carpet column: the carpets are computed this much finer and area-averaged down (anti-aliasing).
CARPET_OVERSAMPLE = 8
#: Columns drawn of the talbot-carpet figure, and how they are resampled to the PNG's pixels.
#: (800 columns of 3.7 nm resolve the ~15 nm herringbone of the high orders, which is physics, not an artefact; 128
#: rows and nearest-neighbour drawing keep the PNG under its 320 KB warning line.)
CARPET_COLUMNS = 800
CARPET_INTERP = "nearest"
CARPET_NX = 128


def _area_average_z(a: np.ndarray, m: int) -> np.ndarray:
    """Mean over consecutive groups of ``m`` rows (axis 0): a box filter and decimation along z."""
    n = a.shape[0] // m
    return a[: n * m].reshape(n, m, *a.shape[1:]).mean(axis=1)


def _talbot_quarter(huv, duty: float, propagation: str = "paraxial"):
    """The row of the ±10 orders at z_T/4 behind a 100 nm amplitude grating at 13.5 nm with open fraction ``duty``:
    (Michelson contrast, index of the dominant Fourier component on the two-period field, |p/2 component| / mean).
    The field holds two periods, so index 2 is the grating period p and index 4 is p/2."""
    zt = 2 * 100.0 ** 2 / 13.5
    r = huv.simulate_talbot(13.5, 100.0, grating="amplitude", duty_cycle=duty, max_order=10,
                            propagation=propagation, gap_nm=zt / 4, nx=128, carpet_nz=4)
    row = np.asarray(r.coherent_image)[0]
    f = np.abs(np.fft.rfft(row))
    dominant = int(np.argmax(f[1:])) + 1
    return (row.max() - row.min()) / (row.max() + row.min()), dominant, f[4] / f[0]


def _assert_quarter_talbot(huv) -> None:
    c, k, _ = _talbot_quarter(huv, TALBOT_DUTY)
    assert c > 0.9 and k == 4, f"no period-halved image at z_T/4 for a {TALBOT_DUTY:.0%} grating: contrast {c:.3f}, index {k}"
    _, k50, a50 = _talbot_quarter(huv, 0.5)
    assert k50 != 4 and a50 < 0.05, f"a 50 % grating should have no p/2 image at z_T/4 (index {k50}, p/2 amplitude {a50:.3f})"
    c50, _, _ = _talbot_quarter(huv, 0.5, "exact")
    assert c50 > 0.5, f"talbot.md gives its exact image a contrast above 0.5 there, not {c50:.3f}"


def talbot_compute(fast: bool):
    huv = native()
    _assert_quarter_talbot(huv)
    # The ±10th order beats with its neighbours on a z period near z_T/100 (15 nm): 512 point samples over 2 z_T
    # (5.8 nm), aliased it into a coarse false zig-zag. Sample 8× finer than the 800 drawn columns
    # (0.46 nm), and area-average down to them (what a display pixel of that width integrates).
    nz_show = 256 if fast else CARPET_COLUMNS
    r = huv.simulate_talbot(13.5, 100.0, grating="amplitude", duty_cycle=TALBOT_DUTY, max_order=10,
                            carpet_nz=nz_show * CARPET_OVERSAMPLE, nx=128 if fast else CARPET_NX)
    dtl = np.asarray(r.stationary_image)
    mid = dtl.shape[0] // 2
    # the stationary DTL image has half the grating period: shifting it by p/2 reproduces it
    half = dtl.shape[1] // 4  # the field holds two periods
    assert _rms(np.roll(dtl[mid], half), dtl[mid]) < 1e-6, "the DTL image is not p/2-periodic"
    assert abs(r.talbot_length_nm - 2 * 100.0 ** 2 / 13.5) < 1e-6, "paraxial Talbot length drifted from 2p²/λ"
    carpet = _area_average_z(np.asarray(r.carpet), CARPET_OVERSAMPLE)
    z = _area_average_z(np.asarray(r.carpet_z_nm), CARPET_OVERSAMPLE)
    assert carpet.shape[0] == nz_show and abs(z[1] - z[0] - 2 * r.talbot_length_exact_nm / nz_show) < 0.05 * (z[1] - z[0])
    return {"carpet": carpet, "x": np.asarray(r.carpet_x_nm), "z": z,
            "zt_exact": r.talbot_length_exact_nm, "coh": np.asarray(r.coherent_image),
            "dtl": dtl, "xi": np.asarray(r.x_nm)}


def talbot_draw(d, th: S.Theme):
    fig, _ground = S.canvas(314)
    ax = S.place(fig, 34, 46, 520, 214)
    car, zt = d["carpet"], d["zt_exact"]
    dz = float(d["z"][1] - d["z"][0])
    im = ax.imshow(car.T, origin="lower", aspect="auto", cmap=S.field_cmap(), vmin=0, vmax=float(np.percentile(car, 99.5)),
                   extent=[(d["z"][0] - dz / 2) / zt, (d["z"][-1] + dz / 2) / zt, 0, 200], interpolation=CARPET_INTERP)
    S.image_axes(ax, th)
    for k, name in ((0.5, "shifted by p/2"), (1.0, "self-image"), (1.5, "shifted by p/2")):
        ax.axvline(k, color=th.axis, linewidth=S.HAIR_PT, linestyle=(0, (3, 3)))
        S.note(ax, (k, 200), name, th, 0, 9, va="baseline")
    S.scales(ax, th, ("z$_T$", [(k / 2, name) for k, name in enumerate(("0", "½", "1", "1½", "2"))]),
             ("nm", [(k / 2, f"{k / 2 * zt:,.0f}") for k in range(5)]))
    ax.set_yticks([0, 50, 100, 150, 200])
    ax.set_ylabel("x (nm)")
    ax.set_title(f"(a) Behind a 100 nm grating, {TALBOT_DUTY * 100:.0f} % open, at 13.5 nm")
    S.colorbar(fig, im, ax, th, "Intensity", ticks=[0, 0.5, 1.0])

    ax2 = S.place(fig, 636, 46, 140, 214)
    S.style_axes(ax2, th, grid="x")
    x, dtl = between_samples(d["xi"], d["dtl"][d["dtl"].shape[0] // 2], 0.0, 200.0)
    ax2.plot(dtl, x, color=th.s(1), zorder=3)
    ax2.set_xlim(0, 0.5)
    ax2.set_xticks([0, 0.2, 0.4])
    ax2.set_ylim(0, 200)
    ax2.set_yticks([0, 50, 100, 150, 200], [""] * 5)
    ax2.annotate("", (0.47, 50), (0.47, 100), arrowprops=dict(arrowstyle="<->", color=th.ink2, lw=S.HAIR_PT, shrinkA=0, shrinkB=0,
                                                              mutation_scale=7))
    S.note(ax2, (0.47, 75), "50 nm", th, -4, 0)
    ax2.set_xlabel("Intensity (clear field = 1)")
    ax2.set_title("(b) Gap average")
    return fig


register(FigureSpec(
    name="talbot-carpet",
    group="deep",
    compute=talbot_compute,
    draw=talbot_draw,
    alt="A Talbot carpet: the intensity behind a 100 nm grating, 25 percent open, lit at 13.5 nm repeats itself at "
        "the Talbot length and shows shifted and frequency-doubled images in between; beside it, the displacement "
        "Talbot image averaged over the gap has half the grating period.",
    caption="<strong>The grating re-images itself at the Talbot length, and averaging over the gap halves the "
            "period.</strong> (a) The ±10 orders of a binary amplitude grating are propagated exactly. The ±1 orders "
            "rephase after 1475 nm (2p²/λ, the paraxial length, is 1481 nm); the fine herringbone is the high orders "
            "beating. (b) Displacement Talbot lithography (DTL) prints this image by scanning the gap. <em>Model: "
            "Talbot / DTL / ATL 🔶 (scalar thin mask, coherent normal illumination, wavelength-independent grating "
            "coefficients).</em>",
    pages=("processes/talbot.md", "README.md", "python-api-modules.md"),
    extra={"model_rows": {"Talbot / DTL / ATL": "Talbot / DTL / ATL proximity lithography"},
           "width": {"README.md": S.COLUMN_PX}},
))


# ---------------------------------------------------------------------------
# 7. Multi-beam interference lattices
# ---------------------------------------------------------------------------

UMBRELLA_DEG = 60.0


def interference_compute(fast: bool):
    huv = native()
    n_xy = 96 if fast else 160
    out = {}
    for preset in ("two_beam", "three_beam_hex"):
        v = huv.simulate_interference(preset, 200.0, 1.6, 30.0, n_xy, n_xy, 8, 1000.0, 1000.0, 200.0,
                                      dose_scale=20.0)
        vals = np.asarray(v.values)
        out[preset] = {"img": 1 - vals[0], "x": np.asarray(v.x_nm)}
    v = huv.simulate_interference("four_beam_umbrella", 200.0, 1.6, UMBRELLA_DEG, n_xy, 4, n_xy, 1000.0, 40.0,
                                  2000.0, dose_scale=20.0)
    vals = np.asarray(v.values)
    out["four_beam_umbrella"] = {"img": 1 - vals[:, 2, :], "x": np.asarray(v.x_nm), "z": np.asarray(v.z_nm)}
    # two beams at ±30° in air write lines of period λ/(2 sin θ) = 200 nm, independent of the resist index
    row = out["two_beam"]["img"][0]
    spec = np.abs(np.fft.rfft(row - row.mean()))
    k = int(np.argmax(spec[1:]) + 1)
    period = 1000.0 / k
    assert abs(period - 200.0) < 1000.0 / len(row), f"two-beam period {period:.1f} nm is not λ/(2 sin 30°) = 200 nm"
    return out


def interference_draw(d, th: S.Theme):
    fig, _ground = S.canvas(322)
    axes = [S.place(fig, left, 46, width, 228) for left, width in ((40, 228), (320, 228), (612, 114))]
    vmax = max(float(e["img"].max()) for e in d.values())
    for ax, preset, title in zip(axes, ("two_beam", "three_beam_hex", "four_beam_umbrella"),
                                 ("(a) Two beams: lines", "(b) Three beams: hexagonal", "(c) Four beams")):
        e = d[preset]
        depth = "z" in e
        im = ax.imshow(e["img"], origin="upper" if depth else "lower", extent=[0, 1000, 2000, 0] if depth else [0, 1000, 0, 1000],
                       cmap=S.field_cmap(), vmin=0, vmax=vmax, interpolation="nearest", aspect="auto")
        S.image_axes(ax, th)
        ax.set_xticks([0, 500, 1000])
        ax.set_yticks([0, 500, 1000, 1500, 2000] if depth else [0, 500, 1000])
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_formatter("{x:,.0f}")
        ax.set_xlabel("x (nm)")
        ax.set_ylabel("Depth (nm)" if depth else "y (nm)")
        ax.set_title(title)
    S.colorbar(fig, im, axes[2], th, "1 − m", ticks=[0, 0.25, 0.5, 0.75])
    return fig


register(FigureSpec(
    name="interference-lattice",
    group="deep",
    compute=interference_compute,
    draw=interference_draw,
    alt="Three exposure maps from multi-beam interference: parallel lines from two beams, a hexagonal dot lattice "
        "from three beams, and a vertical slice through the three-dimensional lattice written by four beams.",
    caption="<strong>Two beams write lines, three a hexagonal lattice, four a 3D lattice.</strong> "
            "Coherent 200 nm beams recorded in a resist of index 1.6 as a Dill latent image (exposed "
            "fraction 1 − m): lines and the hexagonal lattice at a 30° air-side half-angle (top slice), and "
            "the four-beam umbrella (60°) cut in x–z. <em>Model: multi-beam interference ✅ (🔶 per-beam "
            "scalar absorption; single-exposure Dill kinetics).</em>",
    pages=("processes/interference-volumetric.md",),
    extra={"model_rows": {"multi-beam interference": "Multi-beam interference / two-photon"}},
))


# ---------------------------------------------------------------------------
# 8. Grayscale lithography: microlens target vs printed relief
# ---------------------------------------------------------------------------


def grayscale_compute(fast: bool):
    huv = native()
    n = 64 if fast else 128
    pixel = 8.0 * 128 / n
    thickness, d_th, d_clear, dose = 500.0, 20.0, 80.0, 100.0
    target = np.asarray(huv.microlens_array(n, n // 2, 300.0, thickness))
    trans = np.asarray(huv.grayscale_transmittance_for_target(target, thickness, d_th, d_clear, dose))
    src = huv.SourceConfig(wavelength_nm=WAVELENGTH_NM, sigma_outer=0.7)
    hm = huv.grayscale_height_map(src, huv.OpticsConfig(numerical_aperture=0.75), huv.GridConfig(n, pixel), trans,
                                  dose, d_th, d_clear, thickness, 20)
    printed = np.asarray(hm.values)
    # the printed relief follows the target: the band-limited image rounds the cusps but keeps the sag
    assert 0.0 <= printed.min() and printed.max() <= thickness + 1e-6, "printed height outside the resist"
    assert abs(float(printed.max() - printed.min()) - 300.0) < 60.0, "printed sag is not the 300 nm target"
    return {"target": target, "trans": trans, "printed": printed, "x": np.asarray(hm.x_nm),
            "thickness": thickness}


def grayscale_draw(d, th: S.Theme):
    fig, _ground = S.canvas(270)
    x, field = d["x"], d["thickness"]
    edge = x[-1] + (x[1] - x[0]) / 2
    maps = [S.place(fig, left, 46, 176, 176) for left in (42, 292)]
    for ax, img, top, name, ticks, title in zip(maps, (d["trans"], d["printed"]), (1.0, field), ("Transmission", "Height (nm)"),
                                                ([0, 0.5, 1.0], [0, 250, 500]), ("(a) Designed mask", "(b) Printed resist")):
        im = ax.imshow(img, origin="lower", extent=[-edge, edge, -edge, edge], cmap=S.field_cmap(), vmin=0, vmax=top,
                       interpolation="bilinear", aspect="auto")
        S.image_axes(ax, th)
        ax.set_xticks([-400, 0, 400])
        ax.set_yticks([-400, 0, 400])
        ax.set_xlabel("x (nm)")
        ax.set_title(title)
        S.colorbar(fig, im, ax, th, name, ticks=ticks)
    maps[0].set_ylabel("y (nm)")
    maps[1].tick_params(labelleft=False)

    ax = S.place(fig, 570, 46, 206, 176)
    S.style_axes(ax, th)
    mid = d["printed"].shape[0] // 4  # through the lens centres of the first row
    target, printed = d["target"][mid], d["printed"][mid]
    ax.plot(x, target, color=th.ink2, linewidth=S.HAIR_PT * 1.3, linestyle=(0, (4, 3)), zorder=2)
    ax.plot(x, printed, color=th.s(1), zorder=3)
    centre = len(x) // 2
    S.note(ax, (0, target[centre]), "target", th, 0, -5)
    S.note(ax, (0, printed[centre]), "printed", th, 0, 74, leader=True)
    ax.set_xlim(-edge, edge)
    ax.set_xticks([-400, 0, 400])
    ax.set_ylim(0, field)
    ax.set_yticks([0, 250, 500])
    ax.set_xlabel("x (nm)")
    ax.set_ylabel("Height (nm)")
    ax.set_title("(c) Cut through a lens row")
    return fig


register(FigureSpec(
    name="grayscale-relief",
    group="deep",
    compute=grayscale_compute,
    draw=grayscale_draw,
    alt="Grayscale lithography of a microlens array: the designed continuous-tone mask, the printed resist "
        "height map with domed lenses, and a cut comparing the printed profile with the target, which it follows "
        "except for the rounding of sharp transitions by the optics.",
    caption="<strong>The optics round the relief: the cusps between the microlenses soften.</strong> A 2 "
            "× 2 microlens array (300 nm sag in 500 nm resist) designed through the log-linear contrast "
            "curve (threshold 20, clearing 80, exposure 100 mJ/cm²), imaged with F<sub>2</sub> 157.63 "
            "nm, NA 0.75, σ 0.7 and mapped back to remaining height: the optics band-limit the relief. "
            "<em>Model: grayscale lithography 🔶 (thin-film contrast-curve resist; no standing waves, "
            "bake or development dynamics).</em>",
    pages=("processes/grayscale.md",),
))


# ---------------------------------------------------------------------------
# 9. process-pipeline-strip: one exposure, five stages (the Processes signature)
# ---------------------------------------------------------------------------

STRIP_DOSE, STRIP_PEB_XY, STRIP_PEB_Z, STRIP_T_DEV = 24.0, 20.0, 10.0, 30.0
STRIP_RATE_RATIO, STRIP_INHIBITION_NM = 0.3, 15.0


def _process_scene(huv, fast: bool, nz: int):
    """Expose, bake and return (grid, latent, baked) of the canonical scene."""
    src, optics, mask = _scene(huv)
    n = 64 if fast else 128
    grid = mask.commensurate_grid(n, 600.0 / n)
    res = huv.ResistConfig()
    lat = huv.expose_volumetric(src, optics, mask, huv.FilmStackConfig(), res, grid, dose_mj_cm2=STRIP_DOSE,
                                nz=nz, n_defocus_planes=4, dose_steps=5)
    baked = huv.peb_gaussian(lat, STRIP_PEB_XY, vertical_nm=STRIP_PEB_Z)
    return src, optics, mask, grid, res, lat, baked


def strip_compute(fast: bool):
    huv = native()
    nz = 24 if fast else 48
    src, optics, mask, grid, res, lat, baked = _process_scene(huv, fast, nz)
    # (a) the aerial image, clear-field normalised
    eng = huv.SimulationEngine(src, optics, mask, grid=grid, max_kernels=20)
    img = eng.compute_aerial_image(0.0)
    I = np.asarray(img.intensity)
    aerial = I[I.shape[0] // 2] / eng.clear_field_intensity()
    xi = np.asarray(img.x_nm)
    # (b) the exposing intensity S(z) = (n_r/n_0)|E(z)|² of the default 150 nm resist on Si
    fs = huv.FilmStackConfig()
    n_r, n_0 = fs.layers[0][2], fs.superstrate.real
    zs = np.linspace(0.0, res.thickness_nm, 601)
    S_z = (n_r / n_0) * np.asarray(fs.intensity_profile(WAVELENGTH_NM, list(zs)))
    period = WAVELENGTH_NM / (2 * n_r)
    maxima = zs[1:-1][(S_z[1:-1] > S_z[:-2]) & (S_z[1:-1] >= S_z[2:])]
    spacing = float(np.mean(np.diff(maxima)))
    assert abs(spacing - period) < 0.03 * period, f"standing-wave period {spacing:.1f} nm ≠ λ/2n = {period:.1f} nm"
    # (e) development: FMM arrival times (static rate) and the level-set front at 30 s
    x, z = np.asarray(baked.x_nm), np.asarray(baked.z_nm)
    dx, dz = float(x[1] - x[0]), float(z[1] - z[0])
    fm = huv.develop_fast_marching(baked, res, dx, dz, surface_rate_ratio=STRIP_RATE_RATIO,
                                   inhibition_depth_nm=STRIP_INHIBITION_NM, lateral="periodic")
    ls = huv.develop_level_set(baked, res, STRIP_T_DEV, surface_rate_ratio=STRIP_RATE_RATIO,
                               inhibition_depth_nm=STRIP_INHIBITION_NM)
    mid = baked.values.shape[1] // 2
    fmt = np.asarray(fm.values)[:, mid, :]
    lst = np.asarray(ls.arrival_times.values)[:, mid, :]
    fmt = np.where(np.isfinite(fmt), fmt, 1e9)
    lst = np.where(np.isfinite(lst), lst, 1e9)
    f_fm, f_ls = float(np.mean(fmt <= STRIP_T_DEV)), float(np.mean(lst <= STRIP_T_DEV))
    assert abs(f_fm - f_ls) < 0.05, f"FMM and level-set developed fractions at 30 s differ: {f_fm:.3f} vs {f_ls:.3f}"
    if not fast:  # the range that volumetric-exposure.md gives
        stated(S_z.min(), "0.12")
        stated(S_z.max(), "2.60")
    return {"xi": xi, "aerial": aerial, "contrast": img.image_contrast(),
            "zs": zs, "S": S_z, "period": period, "maxima": maxima,
            "x": x, "z": z, "latent": 1 - np.asarray(lat.values)[:, mid, :],
            "baked": 1 - np.asarray(baked.values)[:, mid, :], "fm": fmt, "ls": lst}


def _cross_section(ax, d, img, th: S.Theme):
    """An x–z field of the canonical scene on ``ax``, in the exposed fraction 1 − m, depth downwards; returns the image."""
    x, z = d["x"], d["z"]
    dx, dz = x[1] - x[0], z[1] - z[0]
    im = ax.imshow(img, origin="upper", extent=[x[0] - dx / 2, x[-1] + dx / 2, z[-1] + dz / 2, z[0] - dz / 2], aspect="auto",
                   cmap=S.field_cmap(), vmin=0, vmax=1, interpolation="bilinear")
    S.image_axes(ax, th)
    ax.set_xticks([-300, -150, 0, 150, 300])
    ax.set_yticks([0, 50, 100, 150])
    ax.set_xlabel("x (nm)")
    return im


def to_the_edges(d, arrival):
    """``(x, z, arrival)`` of a cross-section, extended from the outer cell centres to the edges of the field."""
    x, z = d["x"], d["z"]
    dx, dz = x[1] - x[0], z[1] - z[0]
    return np.r_[x[0] - dx / 2, x, x[-1] + dx / 2], np.r_[z[0] - dz / 2, z, z[-1] + dz / 2], np.pad(arrival, 1, mode="edge")


def _develop(ax, im, front, t: float) -> None:
    """Takes the resist that is gone by the time ``t`` out of the image ``im``.

    The openings are holes and not painted over: the page behind them has another colour on the site than on GitHub.
    """
    left = ax.contourf(*front, levels=[t, 2 * max(t, float(front[2].max()))])
    im.set_clip_path(left.get_paths()[0], ax.transData)
    left.remove()


def strip_draw(d, th: S.Theme):
    fig, ground = S.canvas(526)
    ax = S.place(fig, 34, 46, 424, 150)
    S.style_axes(ax, th)
    fine, aerial = between_samples(d["xi"], d["aerial"], -300.0, 300.0)
    ax.fill_between(fine, 0, aerial, color=th.s(1), alpha=0.12, lw=0)
    ax.plot(fine, aerial, color=th.s(1), zorder=3)
    ax.set_xlim(-300, 300)
    ax.set_xticks([-300, -150, 0, 150, 300])
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_xlabel("x (nm)")
    ax.set_ylabel("Intensity (clear field = 1)")
    ax.set_title(f"(a) Aerial image, contrast {d['contrast']:.2f}")

    ax = S.place(fig, 512, 46, 219, 150)
    S.style_axes(ax, th, grid="x")
    ax.plot(d["S"], d["zs"], color=th.s(2), zorder=3)
    ax.set_xlim(0, 4)
    ax.set_xticks([0, 1, 2, 3])
    ax.set_ylim(150, 0)
    ax.set_yticks([0, 50, 100, 150])
    first, second = d["maxima"][:2]
    ax.annotate("", (2.85, first), (2.85, second), arrowprops=dict(arrowstyle="<->", color=th.ink2, lw=S.HAIR_PT, shrinkA=0,
                                                                   shrinkB=0, mutation_scale=7))
    S.note(ax, (2.85, (first + second) / 2), f"λ/2n =\n{d['period']:.1f} nm", th, 6, 0)
    ax.set_xlabel("Intensity S(z)")
    ax.set_ylabel("Depth (nm)")
    ax.set_title("(b) Standing wave")

    maps = [S.place(fig, left, 296, 219, 150) for left in (34, 273, 512)]
    for ax, key, title in zip(maps, ("latent", "baked", "baked"), ("(c) Latent image", "(d) After the bake",
                                                                   f"(e) Developed for {STRIP_T_DEV:.0f} s")):
        im = _cross_section(ax, d, d[key], th)
        ax.set_xticks([-200, 0, 200])
        ax.set_title(title)
        ax.tick_params(labelleft=ax is maps[0])
    maps[0].set_ylabel("Depth (nm)")
    S.colorbar(fig, im, maps[2], th, "Exposed fraction, 1 − m", ticks=[0, 0.5, 1])
    marched, front = to_the_edges(d, d["fm"]), to_the_edges(d, past_the_end(d["ls"], STRIP_T_DEV))
    _develop(maps[2], im, front, STRIP_T_DEV)
    times, handles = (10.0, 20.0, 30.0), []
    for t, share in zip(times, (0.5, 0.75, 1.0)):
        style = dict(color=S.mix(th.surface, th.s(2), share), linewidth=S.LINE_PT * (1.9 if t == STRIP_T_DEV else 0.8))
        maps[2].contour(*marched, levels=[t], colors=[style["color"]], linewidths=style["linewidth"], zorder=3)
        handles.append(Line2D([], [], **style))
    maps[2].contour(*front, levels=[STRIP_T_DEV], colors=[th.ink], linewidths=S.LINE_PT * 0.7, zorder=4)
    handles.append(Line2D([], [], color=th.ink, linewidth=S.LINE_PT * 0.7))
    S.key_row(ground, 34, 512, handles, [f"(e) fast marching, {times[0]:.0f} s", *(f"{t:.0f} s" for t in times[1:]),
                                         f"level set, {STRIP_T_DEV:.0f} s"])
    return fig


register(FigureSpec(
    name="process-pipeline-strip",
    group="deep",
    compute=strip_compute,
    draw=strip_draw,
    alt="Five panels along the process pipeline for one exposure: the aerial image of 150 nm lines, the standing-"
        "wave exposing intensity through the resist, the banded latent image, the same image smoothed by the bake, "
        "and the developed profile at 30 s with fast-marching isochrones and the level-set front.",
    caption="<strong>One exposure, five stages: standing waves band the latent image, the bake smooths it, development "
            "opens the spaces.</strong> 150 nm lines at 300 nm pitch are exposed at 157.63 nm (NA 0.75, σ 0.7, "
            "24 mJ/cm²) in 150 nm of the default resist (illustrative, low contrast) on silicon. The bake is a "
            "20/10 nm Gaussian; development includes surface inhibition (rate ratio 0.3 over 15 nm). <em>Model: "
            "Hopkins imaging ✅ · thin-film transfer matrix ✅ · volumetric exposure 🔶 · post-exposure bake ✅ · 3D "
            "development (fast marching) ✅ · 3D development (level set) ✅ (🔶 first-order front).</em>",
    pages=("processes/index.md", "pipeline.md"),
    hero_on=("processes/index.md",),
    extra={"model_rows": {"Hopkins imaging": "Hopkins imaging (factorized TCC/SOCS)",
                          "volumetric exposure": "Volumetric (z-resolved) exposure",
                          "post-exposure bake": "Post-exposure bake (anisotropic Gaussian)"}},
))


# ---------------------------------------------------------------------------
# 10. levelset-development: the moving front, t = 0 … 30 s (APNG + still)
# ---------------------------------------------------------------------------

LS_FRAMES, LS_HOLD = 30, 6


def levelset_compute(fast: bool):
    huv = native()
    nz = 24 if fast else 48
    src, optics, mask, grid, res, lat, baked = _process_scene(huv, fast, nz)
    ls = huv.develop_level_set(baked, res, STRIP_T_DEV, surface_rate_ratio=STRIP_RATE_RATIO,
                               inhibition_depth_nm=STRIP_INHIBITION_NM)
    times = list(np.linspace(0.0, STRIP_T_DEV, LS_FRAMES)) + [STRIP_T_DEV] * LS_HOLD
    # the developed region can only grow: developed(t) is monotone in t
    areas = [float(np.asarray(ls.developed(float(t)).values).sum()) for t in times[:LS_FRAMES]]
    assert all(a <= b + 1e-9 for a, b in zip(areas, areas[1:])), "developed(t) is not monotone in t"
    assert areas[0] == 0.0 and areas[-1] > 0.0, "nothing developed, or something developed at t = 0"
    mid = baked.values.shape[1] // 2
    plane_t = np.asarray(ls.arrival_times.values)[:, mid, :]
    plane_t = np.where(np.isfinite(plane_t), plane_t, 1e9)
    x, z = np.asarray(baked.x_nm), np.asarray(baked.z_nm)
    return {"x": x, "z": z, "field": 1 - np.asarray(baked.values)[:, mid, :], "t": plane_t, "times": times,
            "areas": areas, "thickness": res.thickness_nm, "steps": ls.steps}


def levelset_draw(d, th: S.Theme):
    x, arrival = d["x"], d["t"]
    dz = float(d["z"][1] - d["z"][0])
    front = to_the_edges(d, past_the_end(arrival, STRIP_T_DEV))
    frames = []
    plt.rcParams["figure.max_open_warning"] = 0  # the frame writer closes the 36 figures after saving
    for t in d["times"]:
        fig, ground = S.canvas(330)
        ax = S.place(fig, 34, 46, 424, 200)
        im = _cross_section(ax, d, d["field"], th)
        if arrival.min() < t:
            _develop(ax, im, front, t)
            ax.contour(*front, levels=[t], colors=[th.ink], linewidths=S.LINE_PT, zorder=3)
        ax.text(0, 75, "resist", ha="center", va="center", fontsize=S.SMALL_PT, color="#ffffff", zorder=4)
        ax.set_ylabel("Depth (nm)")
        ax.set_title("(a) The front in the baked latent image")

        ax = S.place(fig, 512, 46, 256, 200)
        S.style_axes(ax, th)
        left = (arrival > t).sum(axis=0) * dz
        ax.fill_between(x, 0, left, color=th.s(1), alpha=0.25, step="mid", lw=0)
        ax.step(x, left, where="mid", color=th.s(1))
        ax.set_xlim(-300, 300)
        ax.set_xticks([-300, -150, 0, 150, 300])
        ax.set_ylim(0, d["thickness"])
        ax.set_yticks([0, 50, 100, 150])
        ax.set_xlabel("x (nm)")
        ax.set_ylabel("Height (nm)")
        ax.set_title("(b) Resist left in each column")

        at = 70 + (706 - 70) * t / STRIP_T_DEV
        ground.plot([70, 706], [316, 316], color=th.grid, linewidth=S.LINE_PT, solid_capstyle="round")
        ground.plot([70, at], [316, 316], color=th.s(1), linewidth=S.LINE_PT, solid_capstyle="round")
        S.dot(ground, [at], [316], th.s(1), th)
        for px, text, ha in ((60, "0 s", "right"), (716, f"{STRIP_T_DEV:.0f} s", "left")):
            ground.text(px, 320, text, ha=ha, fontsize=S.SMALL_PT, color=th.ink2)
        ground.text(at, 306, f"{t:.1f} s", ha="center", fontsize=S.SMALL_PT, color=th.ink)
        frames.append(S.finish(fig, th))
    return frames


register(FigureSpec(
    name="levelset-development",
    group="deep",
    compute=levelset_compute,
    draw=levelset_draw,
    alt="Animation: a level-set development front advancing through the baked latent image of 150 nm lines in "
        "150 nm of resist over 30 seconds, the developed region opening from the top and the remaining resist "
        "height per column shrinking beside it.",
    caption="<strong>Development is a moving front: watch it open the spaces from the top.</strong> 150 nm lines at "
            "300 nm pitch are exposed at 157.63 nm (NA 0.75, σ 0.7, 24 mJ/cm²) in 150 nm of the default resist "
            "(illustrative, low contrast) on silicon. The bake is a 20/10 nm Gaussian; development includes surface "
            "inhibition (rate ratio 0.3 over 15 nm). <em>Model: volumetric exposure 🔶 (separable I<sub>aer</sub>·S(z)) "
            "· anisotropic Gaussian bake ✅ · level-set development ✅ (🔶 first-order front, rate re-evaluated at the "
            "front).</em>",
    pages=("processes/volumetric-exposure.md", "processes/index.md"),
    subdir="anim",
    fmt="apng",
    still_frame=LS_FRAMES + LS_HOLD - 1,
    extra={"duration_ms": 180,
           "model_rows": {"volumetric exposure": "Volumetric (z-resolved) exposure",
                          "anisotropic Gaussian bake": "Post-exposure bake (anisotropic Gaussian)",
                          "level-set development": "3D development (level set)"}},
))


# ---------------------------------------------------------------------------
# 11. volumetric-latent-xz: the separable model made visible
# ---------------------------------------------------------------------------

LATENT_THRESHOLD = 0.7
ARC_NM, ARC_N, ARC_K = 60.0, 1.8, 0.3


def sw_amplitude(col, z, period):
    """Amplitude of the standing-wave harmonic (period ``period``) in a depth profile, interior only."""
    sel = (z > 15.0) & (z < z[-1] - 15.0)
    zz = z[sel]
    c = col[sel] - np.polyval(np.polyfit(zz, col[sel], 2), zz)
    w = 2 * np.pi / period
    return 2 * float(np.hypot(np.mean(c * np.cos(w * zz)), np.mean(c * np.sin(w * zz))))


def latent_compute(fast: bool):
    huv = native()
    src, optics, mask = _scene(huv)
    n = 64 if fast else 128
    grid = mask.commensurate_grid(n, 600.0 / n)
    res = huv.ResistConfig()
    nz = 32 if fast else 64
    bare = huv.FilmStackConfig()
    arc = huv.FilmStackConfig()
    arc.add_layer("ARC", ARC_NM, ARC_N, ARC_K)
    n_r = bare.layers[0][2]
    period = WAVELENGTH_NM / (2 * n_r)
    kw = dict(dose_mj_cm2=STRIP_DOSE, nz=nz, n_defocus_planes=4, dose_steps=5)
    lat_bare = huv.expose_volumetric(src, optics, mask, bare, res, grid, **kw)
    lat_arc = huv.expose_volumetric(src, optics, mask, arc, res, grid, **kw)
    b5 = huv.peb_gaussian(lat_bare, STRIP_PEB_XY, vertical_nm=5.0)
    b20 = huv.peb_gaussian(lat_bare, STRIP_PEB_XY, vertical_nm=20.0)
    z = np.asarray(lat_bare.z_nm)
    mid = lat_bare.values.shape[1] // 2
    m_bare, m_arc = np.asarray(lat_bare.values)[:, mid, :], np.asarray(lat_arc.values)[:, mid, :]
    m5, m20 = np.asarray(b5.values)[:, mid, :], np.asarray(b20.values)[:, mid, :]
    a0 = sw_amplitude(m_bare.mean(axis=1), z, period)
    damp = {5.0: sw_amplitude(m5.mean(axis=1), z, period) / a0, 20.0: sw_amplitude(m20.mean(axis=1), z, period) / a0}
    closed = {s: float(np.exp(-2 * np.pi ** 2 * s ** 2 / period ** 2)) for s in (5.0, 20.0)}
    arc_ratio = sw_amplitude(m_arc.mean(axis=1), z, period) / a0
    # the exact spectral Gaussian damps the standing wave by exp(-2π²σ_z²/P²); the ARC suppresses it at the source
    assert abs(damp[5.0] - closed[5.0]) < 0.05, f"5 nm bake damping {damp[5.0]:.3f} ≠ closed form {closed[5.0]:.3f}"
    assert damp[20.0] < 0.1, f"20 nm bake leaves {damp[20.0]:.3f} of the standing wave"
    assert arc_ratio < 0.2, f"the ARC leaves {arc_ratio:.3f} of the bare-Si standing wave"
    cds = {}
    for key, vol in (("bare", lat_bare), ("5 nm", b5), ("20 nm", b20)):
        cds[key] = [None if c is None else float(c) for c in vol.cd_at_z(LATENT_THRESHOLD)]
    assert all(c is not None for c in cds["20 nm"]), "the 20 nm-baked latent CD is undefined in some slice"
    if not fast:
        assert [row.count(None) for row in cds.values()] == [21, 21, 0], "the gaps in panel (e) have changed"
    R = {"bare": bare.reflectance(WAVELENGTH_NM), "arc": arc.reflectance(WAVELENGTH_NM)}
    return {"x": np.asarray(lat_bare.x_nm), "z": z, "period": period,
            "bare": 1 - m_bare, "arc": 1 - m_arc, "b5": 1 - m5, "b20": 1 - m20,
            "damp": damp, "cds": cds, "R": R}


def latent_draw(d, th: S.Theme):
    fig, ground = S.canvas(462)
    maps = [S.place(fig, 34 + 178 * k, 46, 166, 120) for k in range(4)]
    for ax, key, title, value in zip(maps, ("bare", "arc", "b5", "b20"),
                                     ("(a) Bare silicon", f"(b) {ARC_NM:.0f} nm ARC", "(c) 5 nm bake", "(d) 20 nm bake"),
                                     (f"reflectance {d['R']['bare']:.2f}", f"reflectance {d['R']['arc']:.3f}",
                                      f"{100 * d['damp'][5.0]:.0f} % of the wave left", f"{100 * d['damp'][20.0]:.0f} % of the wave left")):
        im = _cross_section(ax, d, d[key], th)
        ax.set_xticks([-200, 0, 200])
        ax.set_title(title)
        ax.tick_params(labelleft=ax is maps[0])
        ground.text(ax.get_position().x0 * S.COLUMN_PX, 220, value, fontsize=S.SMALL_PT, color=th.ink)
    maps[0].set_ylabel("Depth (nm)")
    S.colorbar(fig, im, maps[3], th, "Exposed fraction", ticks=[0, 0.5, 1])

    ax = S.place(fig, 34, 288, 654, 126)
    S.style_axes(ax, th)
    z = d["z"]
    # NaN where a slice has no edge at the threshold: the lines break there
    cd = {key: np.array([np.nan if c is None else c for c in row]) for key, row in d["cds"].items()}
    ax.plot(z, cd["5 nm"], color=th.s(2), zorder=3)
    ax.plot(z, cd["20 nm"], color=th.s(1), zorder=3)
    S.dot(ax, z, cd["bare"], th.ink2, th, size_px=5.0, zorder=4)
    S.end_labels(ax, [(z[-1], cd[key][-1], text) for key, text in (("bare", "no bake"), ("5 nm", "5 nm bake"), ("20 nm", "20 nm bake"))], th)
    ax.set_xlim(0, 150)
    ax.set_xticks([0, 50, 100, 150])
    ax.set_ylim(125, 275)
    ax.set_yticks([150, 200, 250])
    ax.set_xlabel("Depth (nm)")
    ax.set_ylabel(f"Width of the latent line at m = {LATENT_THRESHOLD} (nm)")
    ax.set_title("(e) The latent linewidth against depth")
    return fig


register(FigureSpec(
    name="volumetric-latent-xz",
    group="deep",
    compute=latent_compute,
    draw=latent_draw,
    alt="Four x–z latent images of 150 nm lines in 150 nm resist: bare silicon with strong standing-wave bands, a "
        "60 nm anti-reflection layer that suppresses them, and bare silicon after 5 and 20 nm vertical bakes. "
        "Below, linewidth against depth, with gaps at the nodes that only the 20 nm bake closes.",
    caption="<strong>Standing waves band the latent image; an ARC weakens the bands, a 20 nm vertical bake all but "
            "removes them.</strong> 150 nm lines at 300 nm pitch are exposed at 157.63 nm (NA 0.75, σ 0.7, 24 mJ/cm²) "
            "in 150 nm of the default, illustrative resist. The ARC (1.8 + 0.3i) is a test fixture, not a product. (e) "
            "has gaps where no linewidth exists. <em>Model: volumetric exposure 🔶 (separable I<sub>aer</sub>·S(z)) · "
            "post-exposure bake ✅ · thin-film transfer matrix ✅.</em>",
    pages=("processes/volumetric-exposure.md",),
    extra={"model_rows": {"volumetric exposure": "Volumetric (z-resolved) exposure",
                          "post-exposure bake": "Post-exposure bake (anisotropic Gaussian)"}},
))


# ---------------------------------------------------------------------------
# 12. talbot-flythrough-anim: flying through the Talbot carpet (two-layer SVG)
# ---------------------------------------------------------------------------

FLY_LAMBDA, FLY_PERIOD, FLY_ORDERS = 13.5, 100.0, 10
FLY_ROWS = 24  # live profiles per 2 z_T (one every z_T/12)
DTL_STEPS = 12  # the DTL phase: the scanned gap grows over one z_T in this many steps


def palette_png(index_rows: np.ndarray, palette) -> bytes:
    """An 8-bit indexed PNG (one byte per pixel) — a third of the RGB form svgkit writes."""
    h, w = index_rows.shape

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    raw = b"".join(b"\x00" + index_rows[i].astype(np.uint8).tobytes() for i in range(h))
    plte = b"".join(bytes(c) for c in palette)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 3, 0, 0, 0))
            + chunk(b"PLTE", plte) + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


def talbot_fly_compute(fast: bool):
    huv = native()
    _assert_quarter_talbot(huv)
    kw = dict(grating="amplitude", duty_cycle=TALBOT_DUTY, max_order=FLY_ORDERS, nx=128)

    def coherent(gap, prop="exact", orders=FLY_ORDERS):
        r = huv.simulate_talbot(FLY_LAMBDA, FLY_PERIOD, grating="amplitude", duty_cycle=TALBOT_DUTY, max_order=orders,
                                propagation=prop, gap_nm=float(gap), nx=128, carpet_nz=4)
        return np.asarray(r.coherent_image)[0], r

    _, r0 = coherent(0.0)
    zt, zte = r0.talbot_length_nm, r0.talbot_length_exact_nm
    assert abs(zt - 2 * FLY_PERIOD ** 2 / FLY_LAMBDA) < 1e-6, "paraxial Talbot length drifted from 2p²/λ"
    nz = 120 if fast else 240
    # computed CARPET_OVERSAMPLE times finer in z than it is drawn (the fine orders alias at 240 samples), the
    # running gap averages taken on the fine samples, the drawn carpet area-averaged down
    r = huv.simulate_talbot(FLY_LAMBDA, FLY_PERIOD, carpet_nz=nz * CARPET_OVERSAMPLE, carpet_z_max_nm=2 * zte, **kw)
    carpet, cz = np.asarray(r.carpet), np.asarray(r.carpet_z_nm)
    shown = _area_average_z(carpet, CARPET_OVERSAMPLE)
    rows = [coherent(k * zte / (FLY_ROWS / 2))[0] for k in range(FLY_ROWS + 1)]
    # the self-image: exact for the paraxial carpet and for the ±1 orders at the exact Talbot length;
    # at λ/p = 0.135 the higher orders are non-paraxial, so the exact ±10-order revival is only approximate
    par0, _ = coherent(0.0, "paraxial")
    par_t, _ = coherent(zt, "paraxial")
    assert _rms(par_t, par0) < 0.02, f"paraxial self-image at z_T off by {_rms(par_t, par0):.3f} rms"
    par_h, _ = coherent(zt / 2, "paraxial")
    assert _rms(par_h, np.roll(par0, len(par0) // 4)) < 0.02, "paraxial image at z_T/2 is not the p/2-shifted grating"
    one0, _ = coherent(0.0, "exact", 1)
    one_t, _ = coherent(zte, "exact", 1)
    assert _rms(one_t, one0) < 0.02, f"±1-order exact self-image at z_T off by {_rms(one_t, one0):.3f} rms"
    # the z_T/4 pause: the exact row the cursor stops on is the period-halved image (p/2 = index 4 on two periods)
    q = rows[FLY_ROWS // 8]  # rows are one per z_T/12, so z_T/4 is row 3
    fq = np.abs(np.fft.rfft(q))
    assert (q.max() - q.min()) / (q.max() + q.min()) > 0.9 and int(np.argmax(fq[1:])) + 1 == 4, \
        "the z_T/4 row the animation pauses on is not the period-halved image"
    # the running gap average over [z_T, 2 z_T] is the engine's DTL image (half the period)
    rd = huv.simulate_talbot(FLY_LAMBDA, FLY_PERIOD, gap_nm=zte, scan_length_nm=zte, carpet_nz=4, **kw)
    dtl = np.asarray(rd.dtl_image)[0]
    stationary = np.asarray(rd.stationary_image)[0]
    # the DTL phase: the gap scanned over [z_T, z_T + Δz], Δz = m·z_T/DTL_STEPS, averaged on the fine samples
    averages = {}
    for m in range(1, DTL_STEPS + 1):
        sel = (cz >= zte) & (cz <= zte + m * zte / DTL_STEPS)
        averages[m] = carpet[sel].mean(axis=0)
    assert _rms(averages[DTL_STEPS], dtl) < 0.02, f"running average over one z_T ≠ dtl_image ({_rms(averages[DTL_STEPS], dtl):.3f})"
    # it converges: the last third of the scan is closer to the DTL image than the first step
    assert _rms(averages[DTL_STEPS * 2 // 3], dtl) < _rms(averages[1], dtl), "the running gap average does not converge"
    # the engine's stationary (infinite-scan) image is exactly p/2-periodic; the one-z_T scan average is within 2 %
    assert _rms(np.roll(stationary, len(stationary) // 4), stationary) < 1e-6, "the stationary image is not p/2-periodic"
    assert _rms(dtl, stationary) < 0.02, f"dtl_image deviates {_rms(dtl, stationary):.3f} rms from the stationary image"
    return {"carpet": shown, "x": np.asarray(r.x_nm), "zte": zte, "rows": np.array(rows), "averages": averages, "dtl": dtl,
            "vmax": float(np.percentile(shown, 99.5))}


def talbot_fly_draw(d, theme: S.Theme):
    import svgkit as K

    cx0, cy0, cw, ch = 40, 58, 520, 236  # the carpet: z to the right, x upwards
    px0, pw, i_max = 612, 160, 1.5       # the profile beside it, on the same x axis
    low, field = cy0 + ch, 2 * FLY_PERIOD
    s = K.Svg(S.COLUMN_PX, 346, theme.name, "Flying through a Talbot carpet", FLY_ALT, generator="docs/figures/sim/fig_deep.py (talbot-flythrough-anim)")
    assert float(d["rows"].max()) < i_max * 0.97, "a live profile would touch its panel edge"

    def X(f: float) -> float:
        """The x of a distance behind the grating, in Talbot lengths."""
        return cx0 + cw * f / 2

    # the carpet as an indexed PNG through the field ramp: rows are x from the top, columns z
    ramp = K.field_ramp(256)
    idx = (np.clip(d["carpet"] / d["vmax"], 0, 1).T[::-1] * 255).round().astype(np.uint8)
    uri = "data:image/png;base64," + base64.b64encode(palette_png(idx, ramp)).decode("ascii")
    s.rich(cx0, 17, f"(a) **Behind a {FLY_PERIOD:.0f} nm grating, {TALBOT_DUTY * 100:.0f} % open, at {FLY_LAMBDA} nm**", size=K.HEAD, color="ink")
    s.add(f'<image x="{cx0}" y="{cy0}" width="{cw}" height="{ch}" preserveAspectRatio="none" href="{uri}"/>')
    s.rich(cx0, cy0 - 10, "x (nm)")
    for v in range(0, 201, 50):
        y = low - ch * v / field
        s.line(cx0 - 4, y, cx0, y, "axis", 1.0)
        s.rich(cx0 - 8, y + 4.5, f"{v}", anchor="end")
    # the same two scales as the still figure: Talbot lengths, and nanometres under them
    for unit, y in (("z_T", low + 21), ("nm", low + 39)):
        s.rich(cx0 - 8, y, unit, anchor="end")
    for f, name in ((0, "0"), (0.25, "¼"), (0.5, "½"), (1, "1"), (1.5, "1½"), (2, "2")):
        s.line(X(f), low, X(f), low + 4, "axis", 1.0)
        s.rich(X(f), low + 21, name, anchor="middle")
        s.rich(X(f), low + 39, f"{f * d['zte']:,.0f}", anchor="middle")
    stations = ((0.25, "period halved"), (0.5, "shifted by p/2"), (1.0, "self-image"))
    for f, _name in stations:
        s.line(X(f), cy0, X(f), low, "axis", 1.0, dash="3 3")
    for v, name in ((0.0, "0"), (0.5, "0.5"), (1.0, "1.0")):
        x = px0 + pw * v / i_max
        s.line(x, cy0, x, low, "grid" if v else "axis", 1.0)
        s.rich(x, low + 21, name, anchor="middle")
    s.rich(px0, low + 39, "Intensity (clear field = 1)")

    def profile(row, color: str, sw: float = 2.0, dash: str | None = None) -> None:
        """An intensity profile in the right panel, in tenths of a pixel (short coordinates keep the file small)."""
        pts = " ".join(f"{10 * pw * v / i_max:.0f},{10 * ch * (1 - x / field):.0f}" for x, v in zip(d["x"], row))
        s.add(f'<polyline transform="translate({px0} {cy0}) scale(.1)" points="{pts}" fill="none" stroke="{s.c(color)}" '
              f'stroke-width="{10 * sw:g}" stroke-linejoin="round"{f""" stroke-dasharray="{dash}" """.rstrip() if dash else ""}/>')

    def scan(m: int) -> None:
        """Step ``m`` of the gap scan: the carpet outside the scanned gap veiled, the running average beside it."""
        end = X(1 + m / DTL_STEPS)
        if end < cx0 + cw:
            s.rect(end, cy0, cx0 + cw - end, ch, fill="surface", opacity=0.66)
        s.line(end, cy0, end, low, "#ffffff", 1.6)
        s.rich(X(1) + 5, cy0 - 10, "gap scanned over " + ("one z_T" if m == DTL_STEPS else f"{m}/{DTL_STEPS} z_T"), color="ink")
        profile(d["averages"][m], "blue", 2.4)

    def scan_frame() -> None:
        """What every step of the scan shares: the veil before z_T and the key of the profile."""
        s.rect(cx0, cy0, X(1) - cx0, ch, fill="surface", opacity=0.66)
        s.rich(px0, 17, "(b) **Gap average**", size=K.HEAD, color="ink")
        s.line(px0, cy0 - 14, px0 + 16, cy0 - 14, "blue", 2.4)
        s.rich(px0 + 22, cy0 - 10, "so far")
        s.line(px0 + 72, cy0 - 14, px0 + 88, cy0 - 14, "ink", 1.3, dash="4 3")
        s.rich(px0 + 94, cy0 - 10, "DTL image")

    def target() -> None:
        """The engine's DTL image, over the average: at the end of the scan the two coincide."""
        profile(d["dtl"], "ink", 1.3, "50 40")

    # timeline: a sweep over the carpet in 10 s with a pause at each station, then the scanned gap growing over one
    # Talbot length in DTL_STEPS steps, then a hold
    SWEEP, PAUSE, BEAT, STEP, HOLD, FADE = 10.0, 1.0, 0.6, 0.5, 2.5, 0.12

    def t_of(f: float) -> float:
        """When the cursor leaves ``f`` Talbot lengths."""
        return SWEEP * f / 2 + PAUSE * sum(1 for at, _name in stations if f > at + 1e-9)

    t_sweep = t_of(2.0)
    t_scan = t_sweep + BEAT
    T = t_scan + DTL_STEPS * STEP + HOLD
    anim = K.Anim(s, loops=S.ANIM_PLAYS)

    def shown(name: str, t0: float, t1: float):
        """A group visible from ``t0`` to ``t1`` of every play."""
        k = anim.keyframes(name, T).at(0, "opacity:0" if t0 > 0 else "opacity:1")
        if t0 > 0:
            k.at(max(t0 - FADE, 0), "opacity:0").at(t0, "opacity:1")
        k.at(t1, "opacity:1")
        if t1 < T:
            k.at(min(t1 + FADE, T), "opacity:0").at(T, "opacity:0")
        anim.animate(f".{name}", name, T)
        return s.group(name)

    with anim.layer("anim"):
        with shown("fly", 0.0, t_sweep):
            s.rich(px0, 17, "(b) **Row at the cursor**", size=K.HEAD, color="ink")
        half = 1 / FLY_ROWS  # a computed row stands for the cursor within half a row spacing of it
        for k in range(FLY_ROWS + 1):
            f = 2 * k / FLY_ROWS
            with shown(f"p{k}", t_of(f - half) if k else 0.0, t_of(f + half) if k < FLY_ROWS else t_sweep):
                profile(d["rows"][k], "orange")
        for k, (f, name) in enumerate(stations):
            with shown(f"st{k}", t_of(f), t_of(f) + PAUSE):
                s.rich(X(f) + 5, cy0 - 10, name, color="ink")
        cursor = anim.keyframes("cursor", T).at(0, "transform:translateX(0px);opacity:1")
        for f, _name in stations:
            for t in (t_of(f), t_of(f) + PAUSE):
                cursor.at(t, f"transform:translateX({K.fmt(cw * f / 2)}px);opacity:1")
        end = f"transform:translateX({K.fmt(cw)}px);opacity:"
        cursor.at(t_sweep, end + "1").at(t_sweep + 0.3, end + "0").at(T, end + "0")
        anim.animate(".cursor", "cursor", T)
        with s.group("cursor"):
            s.line(cx0, cy0 - 4, cx0, low, "orange", 2.2)
            s.path(f"M{cx0 - 5},{cy0 - 10} h10 l-5,7 z", fill="orange", stroke="none", sw=0)
        with shown("scan", t_scan, T):
            scan_frame()
        for m in range(1, DTL_STEPS + 1):
            t0 = t_scan + (m - 1) * STEP
            with shown(f"w{m}", t0, T if m == DTL_STEPS else t0 + STEP):
                scan(m)
        with shown("dtl", t_scan, T):
            target()
    # the still is the last frame: the scan over one Talbot length, its average on the engine's DTL image
    with anim.layer("still"):
        scan_frame()
        scan(DTL_STEPS)
        target()
    s.rect(cx0, cy0, cw, ch, fill="none", stroke="axis", sw=1.0)
    anim.install()
    return s.render()


FLY_ALT = ("Animation: a cursor sweeps the Talbot carpet of a 100 nm grating, 25 percent open, at 13.5 nm, its profile "
           "drawn at right, pausing where the period halves, shifts by half and re-images; then a gap scanned from the "
           "Talbot length grows and its running average becomes the half-period DTL image.")

register(FigureSpec(
    name="talbot-flythrough-anim",
    group="deep",
    compute=talbot_fly_compute,
    draw=talbot_fly_draw,
    alt=FLY_ALT,
    caption="<strong>Fly through the carpet, then scan the gap: the running average converges to the half-period image "
            "of displacement Talbot lithography (DTL).</strong> The ±10 orders of a binary amplitude grating are "
            "propagated exactly. The cursor pauses where the paraxial carpet halves its period, shifts by p/2 and "
            "re-images; the exact one does so only approximately, because its high orders are non-paraxial. <em>Model: "
            "Talbot / DTL / ATL 🔶 (scalar thin mask, coherent normal illumination, wavelength-independent grating "
            "coefficients); computed, not measured.</em>",
    pages=("processes/talbot.md", "future/alternative-patterning.md"),
    subdir="anim",
    fmt="svg",
    extra={"model_rows": {"Talbot / DTL / ATL": "Talbot / DTL / ATL proximity lithography"}},
))


# ---------------------------------------------------------------------------
# 13. talbot-atl-euvil: achromatic Talbot convergence and two-grating EUV-IL fringes
# ---------------------------------------------------------------------------

ATL_BAND_NM = 0.3


def talbot_atl_compute(fast: bool):
    huv = native()
    # the same 25 % open grating as the carpet and the fly-through (the engine's default duty cycle is 0.5)
    kw = dict(grating="amplitude", duty_cycle=TALBOT_DUTY, max_order=FLY_ORDERS, nx=128, carpet_nz=4)
    probe = huv.simulate_talbot(FLY_LAMBDA, FLY_PERIOD, gap_nm=1.0, bandwidth_nm=ATL_BAND_NM, spectrum="gaussian", **kw)
    z_a = probe.achromatic_distance_nm
    assert z_a is not None and abs(z_a - 2 * FLY_PERIOD ** 2 / ATL_BAND_NM) < 1e-6, "z_A drifted from 2p²/Δλ"
    gaps = np.linspace(0.0, 3.0 * z_a, 46 if fast else 121)
    atl_c, coh_c, dev = [], [], []
    rd = huv.simulate_talbot(FLY_LAMBDA, FLY_PERIOD, gap_nm=probe.talbot_length_exact_nm,
                             scan_length_nm=probe.talbot_length_exact_nm, **kw)
    stationary = np.asarray(rd.stationary_image)[0]
    for g in gaps:
        r = huv.simulate_talbot(FLY_LAMBDA, FLY_PERIOD, gap_nm=float(g), bandwidth_nm=ATL_BAND_NM, spectrum="gaussian",
                                spectral_bins=128 if fast else 256, **kw)
        a, c = np.asarray(r.atl_image)[0], np.asarray(r.coherent_image)[0]
        atl_c.append(_contrast(a))
        coh_c.append(_contrast(c))
        dev.append(_rms(a, stationary))
    atl_c, coh_c, dev = np.array(atl_c), np.array(coh_c), np.array(dev)
    stat_c = _contrast(stationary)
    # beyond a few achromatic distances the spectral average is the stationary (DTL) image
    assert dev[gaps >= 2.5 * z_a].max() < 0.02, f"ATL image at ≥ 2.5 z_A still deviates {dev[gaps >= 2.5 * z_a].max():.3f} rms from the stationary image"
    assert abs(atl_c[-1] - stat_c) < 0.01, "ATL contrast at 3 z_A ≠ stationary contrast"
    # two-grating EUV-IL: fringe period p/(2m), wavelength-independent. A 50 % open grating has no second order, so its
    # ±2 "fringes" would be rounding noise: use the grating of (a), and check the peaks against 4|c_m|²
    il = {}
    for lam, m in ((13.5, 1), (13.5, 2), (6.7, 1)):
        e = huv.simulate_euv_il(FLY_PERIOD, lam, order=m, nx=256, duty_cycle=TALBOT_DUTY)
        assert abs(e.fringe_period_nm - FLY_PERIOD / (2 * m)) < 1e-9, f"EUV-IL period at order {m} ≠ p/2m"
        fringes, peak = np.asarray(e.intensity.values)[0, 0, :], 4 * (np.sin(np.pi * m * TALBOT_DUTY) / (np.pi * m)) ** 2
        assert abs(fringes.max() / peak - 1) < 0.01, f"EUV-IL peak at order {m}: {fringes.max():.3g} instead of {peak:.3g}"
        il[(lam, m)] = {"x": np.asarray(e.intensity.x_nm), "I": fringes, "period": e.fringe_period_nm}
    assert il[(13.5, 1)]["period"] == il[(6.7, 1)]["period"], "the EUV-IL period depends on wavelength"
    assert abs(stat_c - 0.404) < 2e-3, stat_c      # the 25 % grating's stationary contrast (0.479 at 50 % open)
    return {"gaps": gaps, "z_a": z_a, "atl": atl_c, "coh": coh_c, "dev": dev, "stat_c": stat_c,
            "zte": probe.talbot_length_exact_nm, "il": il}


def talbot_atl_draw(d, th: S.Theme):
    fig, _ground = S.canvas(332)
    ax = S.place(fig, 34, 70, 372, 212)
    S.style_axes(ax, th)
    # one marker per computed gap: the step is longer than the Talbot length, a line through them would be a false curve
    um = d["gaps"] / 1e3
    S.dot(ax, um, d["coh"], th.muted, th, size_px=3.6, zorder=2)
    S.dot(ax, um, d["atl"], th.s(1), th, size_px=4.6, zorder=4)
    S.limit_line(ax, d["stat_c"], th, f"scanned gap (DTL), {d['stat_c']:.2f}", axis="y", where=1.0, side="left", va="top")
    S.limit_line(ax, d["z_a"] / 1e3, th, f"z$_A$ = 2p²/Δλ\n= {d['z_a'] / 1e3:.1f} µm", where=0.36, side="right", va="top")
    ax.set_xlim(0, um[-1])
    ax.set_xticks([0, 50, 100, 150, 200])
    ax.set_ylim(0.3, 1.0)
    ax.set_yticks([0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("Gap behind the grating (µm)")
    ax.set_ylabel("Image contrast")
    S.key(ax, [S.swatch(th.s(1), th, "o", size_px=6), S.swatch(th.muted, th, "o", size_px=5)],
          [f"{ATL_BAND_NM} nm band (ATL)", "one wavelength"])
    ax.set_title("(a) A band settles, one wavelength does not")

    ax = S.place(fig, 452, 70, 312, 212)
    S.style_axes(ax, th)
    first, second, short = (d["il"][k] for k in ((13.5, 1), (13.5, 2), (6.7, 1)))
    ax.plot(first["x"], first["I"], color=th.s(1), zorder=3)
    ax.plot(second["x"], second["I"], color=th.s(2), zorder=3)
    some = np.flatnonzero(short["x"] <= 100.0)[3::8]
    S.dot(ax, short["x"][some], short["I"][some], th.s(3), th, size_px=4.6, zorder=4)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_ylim(0, 0.22)
    ax.set_yticks([0, 0.1, 0.2])
    ax.set_xlabel("x (nm)")
    ax.set_ylabel("Intensity (beam on the gratings = 1)")
    S.key(ax, [S.swatch(th.s(1), th), S.swatch(th.s(2), th), S.swatch(th.s(3), th, "o", size_px=6)],
          ["13.5 nm, ±1", "13.5 nm, ±2", "6.7 nm, ±1"])
    ax.set_title("(b) Fringes behind two gratings")
    return fig


register(FigureSpec(
    name="talbot-atl-euvil",
    group="deep",
    compute=talbot_atl_compute,
    draw=talbot_atl_draw,
    alt="Left: image contrast against the mask–wafer gap for a 0.3 nm band, settling on the DTL value beyond the "
        "achromatic distance. Right: two-grating EUV fringes at 13.5 nm, 50 nm apart from the first orders and, half "
        "as bright, 25 nm from the second; the 6.7 nm first-order fringes lie on the 50 nm ones.",
    caption="<strong>A bandwidth washes out the revivals; two gratings give fringes that ignore the "
            "wavelength.</strong> (a) Each dot is one gap behind a 100 nm grating, 25 % open. With a Gaussian band of "
            "0.3 nm FWHM the contrast settles beyond z<sub>A</sub> on the value that a scanned gap (DTL) averages to. "
            "(b) The ±1 orders give p/2 at both wavelengths, the ±2 orders p/4. <em>Model: Talbot / DTL / ATL 🔶 · "
            "two-grating EUV-IL 🔶 (ideal gratings, no zero-order background); computed, not measured.</em>",
    pages=("processes/talbot.md",),
    extra={"model_rows": {"Talbot / DTL / ATL": "Talbot / DTL / ATL proximity lithography",
                          "two-grating EUV-IL": "Two-grating EUV interference lithography"}},
))


# ---------------------------------------------------------------------------
# 14. liga-hardening: harder beam, flatter dose, longer exposure
# ---------------------------------------------------------------------------

HARDENING_AL_UM = (0.0, 20.0, 50.0)


def liga_hardening_compute(fast: bool):
    huv = native()
    bm = huv.SourceConfig.synchrotron_liga_bending_magnet()
    rows = []
    for t in HARDENING_AL_UM:
        r = huv.simulate_liga(resist_thickness_um=500.0, filters=([("Al", t)] if t else None), absorber="Au",
                              absorber_thickness_um=20.0, membrane="Ti", membrane_thickness_um=2.0,
                              target_bottom_dose_kj_cm3=3.0, source=bm, source_distance_m=15.0, vertical_scan_mm=50.0,
                              grid_size=32, pixel_nm=200.0, nz=16, diffraction="gaussian")
        z, dose = r.depth_dose
        rows.append({"al": t, "z": np.asarray(z), "dose": np.asarray(dose), "top": r.top_dose_kj_cm3,
                     "ratio": r.dose_ratio, "time": r.exposure_time_s, "e_top": r.mean_energy_top_kev,
                     "e_bot": r.mean_energy_bottom_kev, "ceiling": r.exceeds_damage_ceiling})
    # the soft photons go first: mean photon energy rises with depth and with filter thickness; so does the time
    for r in rows:
        assert r["e_bot"] > r["e_top"], "mean photon energy must rise with depth"
        assert abs(r["dose"][-1] - 3.0) < 0.05, "bottom dose is not the 3 kJ/cm³ target"
    tops = [r["e_top"] for r in rows]
    bots = [r["e_bot"] for r in rows]
    times = [r["time"] for r in rows]
    assert tops == sorted(tops) and bots == sorted(bots), "mean energies are not monotone with filter thickness"
    assert times == sorted(times), "exposure time must grow with filter thickness"
    assert rows[0]["ceiling"] and not rows[-1]["ceiling"], "the unfiltered beam exceeds the ceiling; 50 µm Al must not"
    return rows


def liga_hardening_draw(rows, th: S.Theme):
    colors = S.ordinal(th, len(rows))
    fig, ground = _through_pmma("Dose through 500 µm of PMMA behind aluminium", colors, rows, th, 398)
    S.table(ground, 298, [(0, "left", "Aluminium filter"), (270, "right", "Dose at the top (kJ/cm³)"), (385, "right", "Top ÷ bottom"),
                          (520, "right", "Exposure time (s)"), (S.COLUMN_PX, "right", "Mean photon energy, top → bottom")],
            [({"color": color}, ["none" if r["al"] == 0 else f"{r['al']:.0f} µm", f"{r['top']:.1f}", f"{r['ratio']:.1f}",
                                 f"{r['time']:,.0f}", f"{r['e_top']:.1f} → {r['e_bot']:.1f} keV"]) for color, r in zip(colors, rows)], th)
    return fig


register(FigureSpec(
    name="liga-hardening",
    group="deep",
    compute=liga_hardening_compute,
    draw=liga_hardening_draw,
    alt="Depth-dose curves through 500 micrometres of PMMA for 0, 20 and 50 micrometres of aluminium filter, "
        "each scaled to 3 kJ/cm3 at the bottom, over a table: thicker filters flatten the curve below the "
        "20 kJ/cm3 ceiling while the exposure time and the mean photon energy rise.",
    caption="<strong>Harder beam, flatter dose, longer exposure.</strong> The soft photons are absorbed first, so the "
            "mean photon energy rises with depth and with filtering. Every curve is scaled to 3 kJ/cm³ at the bottom, "
            "behind 20 µm Au on 2 µm Ti; the times are absolute (bending magnet at 200 mA, 15 m, 50 mm scan). "
            "<em>Model: LIGA depth dose and exposure time ✅ (NIST μ/μ<sub>en</sub>, scan-averaged collimated beam, no "
            "beamline mirrors).</em>",
    pages=("processes/liga-deep-xray.md",),
    extra={"model_rows": {"LIGA depth dose and exposure time": "LIGA / deep X-ray depth dose and exposure time"}},
))


# ---------------------------------------------------------------------------
# 15. config-volumetric-dose-window: the documented default stack against dose (+ the dose table)
# ---------------------------------------------------------------------------

DOSE_TABLE_ROWS = (6.0, 10.0, 12.0, 15.0, 30.0)
DOSE_DEV_T, DOSE_NZ, DOSE_GRID = 60.0, 16, (64, 9.375)


def _dose_run(api, huv, src, optics, mask, grid, res, dose: float, dev_t: float = DOSE_DEV_T):
    p = api.simulate_volumetric(src, optics, mask, huv.FilmStackConfig(), res, grid, dose_mj_cm2=float(dose),
                                nz=DOSE_NZ, peb="gaussian", develop="fmm", dev_time_s=dev_t)
    cd = p.developed_cd_nm
    h = np.asarray(p.height_map.values)
    return {"dose": float(dose), "mid": cd[len(cd) // 2], "bottom": cd[-1], "mean_h": float(h.mean()),
            "min_h": float(h.min()), "max_h": float(h.max())}


def dose_window_compute(fast: bool):
    huv = native()
    import highuvlith.api as api  # noqa: PLC0415

    src, optics, mask = _scene(huv)
    res = huv.ResistConfig()
    grid = huv.GridConfig(size=DOSE_GRID[0], pixel_nm=DOSE_GRID[1])
    doses = sorted(set(np.round(np.arange(4.0, 40.01, 1.0 if fast else 0.5), 3).tolist()) | set(DOSE_TABLE_ROWS))
    sweep = [_dose_run(api, huv, src, optics, mask, grid, res, d) for d in doses]
    # the open-frame dose-to-clear: bisect the dose at which an unpatterned field clears to the substrate
    open_mask = huv.MaskConfig.from_features([], dark_field=False)
    small = huv.GridConfig(size=16, pixel_nm=DOSE_GRID[1])

    def clears(dose: float, dev_t: float) -> bool:
        p = api.simulate_volumetric(src, optics, open_mask, huv.FilmStackConfig(), res, small, dose_mj_cm2=dose,
                                    nz=DOSE_NZ, peb="gaussian", develop="fmm", dev_time_s=dev_t)
        return float(np.asarray(p.height_map.values).max()) <= 1e-9

    def dose_to_clear(dev_t: float) -> float:
        lo, hi = 1.0, 40.0
        for _ in range(24):
            mid = 0.5 * (lo + hi)
            lo, hi = (lo, mid) if clears(mid, dev_t) else (mid, hi)
        return hi

    d2c = {60.0: dose_to_clear(60.0), 30.0: dose_to_clear(30.0)}
    assert d2c[30.0] > d2c[60.0], "a shorter development must need a higher dose to clear"
    # the window: below the dose-to-clear nothing clears; above it the CD shrinks and the height falls monotonically
    heights = [r["mean_h"] for r in sweep]
    assert all(a >= b - 1e-6 for a, b in zip(heights, heights[1:])), "mean remaining height is not monotone in dose"
    cleared = [r for r in sweep if r["mid"] is not None]
    assert cleared and all(r["dose"] > d2c[60.0] for r in cleared), "a space cleared below the open-frame dose-to-clear"
    mids = [r["mid"] for r in cleared]
    assert all(a >= b - 1e-6 for a, b in zip(mids, mids[1:])), "developed mid-height CD is not monotone in dose"
    if not fast:
        stated(d2c[DOSE_DEV_T], "6.6")
        stated(next(r["mean_h"] for r in sweep if r["dose"] == 30.0), "9")  # what the fallback dose leaves
    return {"sweep": sweep, "d2c": d2c, "table_doses": DOSE_TABLE_ROWS, "fallback": 30.0, "thickness": res.thickness_nm}


def _fmt_cd(v) -> str:
    return "n/a" if v is None else f"{v:.0f}"


def dose_window_table(d) -> str:
    """The column-0 GFM table configuration.md carries between the ``dose-table`` markers."""
    by_dose = {r["dose"]: r for r in d["sweep"]}
    lines = ["| Dose (mJ/cm²) | Developed CD mid / bottom (nm) | Mean remaining height (nm) |", "|---|---|---|"]
    for dose in d["table_doses"]:
        r = by_dose[dose]
        label = f"{dose:.0f} (fallback)" if dose == d["fallback"] else f"{dose:.0f}"
        cd = f"{_fmt_cd(r['mid'])} / {_fmt_cd(r['bottom'])}" + (" (spaces do not clear)" if r["mid"] is None else "")
        lines.append(f"| {label} | {cd} | {r['mean_h']:.0f} |")
    return "\n".join(lines)


def dose_window_draw(d, th: S.Theme):
    fig, _ground = S.canvas(302)
    sweep, d2c = d["sweep"], d["d2c"][DOSE_DEV_T]
    doses = np.array([r["dose"] for r in sweep])

    def series(name: str):
        return np.array([np.nan if r[name] is None else r[name] for r in sweep])

    # cd_at_z measures the feature straddling the field centre, which for the 150/300 nm line/space mask is the
    # resist line (metrics.rs measure_cd: "whichever tone that feature has"): the resist that is left, not the space
    axes = [S.place(fig, left, 46, 326, 208) for left in (34, 440)]
    for ax, names, unit, top, title in ((axes[0], (("mid", 1), ("bottom", 2)), "Developed CD (nm)", 300, "(a) Width of the resist line"),
                                        (axes[1], (("mean_h", 1),), "Height (nm)", 180, "(b) Resist left over the field")):
        S.style_axes(ax, th)
        for name, slot in names:
            ax.plot(doses, series(name), color=th.s(slot), zorder=3)
            rows = [r for r in sweep if r["dose"] in d["table_doses"] and r[name] is not None]
            S.dot(ax, [r["dose"] for r in rows], [r[name] for r in rows], th.s(slot), th, size_px=7, zorder=4)
        S.limit_line(ax, d2c, th, "dose to clear", where=0.99, side="right")
        S.limit_line(ax, d["fallback"], th, "fallback", where=0.99, side="right")
        ax.set_xlim(doses[0], doses[-1])
        ax.set_xticks([10, 20, 30, 40])
        ax.set_ylim(0, top)
        ax.set_yticks([0, 50, 100, 150] if top == 180 else [0, 100, 200, 300])
        ax.set_xlabel("Dose (mJ/cm²)")
        ax.set_ylabel(unit)
        ax.set_title(title)
    by_dose = {r["dose"]: r for r in sweep}
    S.note(axes[0], (20.0, by_dose[20.0]["mid"]), "at mid-height", th, 4, 5)
    S.note(axes[0], (24.0, next(r["bottom"] for r in sweep if r["dose"] >= 24.5)), "at the substrate", th, -6, 0)
    axes[1].fill_between(doses, series("min_h"), series("max_h"), color=th.s(1), alpha=0.12, lw=0, zorder=1)
    S.note(axes[1], (21.0, 112), "thinnest to thickest column", th, path_effects=[])
    S.note(axes[1], (14.0, by_dose[14.0]["mean_h"]), "mean", th, 8, 8)
    return fig


register(FigureSpec(
    name="config-volumetric-dose-window",
    group="deep",
    compute=dose_window_compute,
    draw=dose_window_draw,
    alt="Developed resist-line width at mid-height and at the substrate, and the mean remaining resist height, "
        "against dose for the default volumetric stack; the spaces clear just above the open-frame dose-to-clear, "
        "the line then narrows with dose and the 30 mJ/cm2 fallback leaves under 10 nm of resist.",
    caption="<strong>No single volumetric dose fits: the spaces clear late, then the line thins fast.</strong> The "
            "stack is the documented default: F<sub>2</sub>, NA 0.75, 150/300 nm lines, 150 nm resist on silicon, "
            "30 nm bake, 60 s development. The spaces clear only above the open-frame dose-to-clear, 6.6 mJ/cm²; the "
            "fallback leaves 9 nm of resist on average. The steps are the 9.4 nm grid. <em>Model: volumetric exposure "
            "🔶 · post-exposure bake ✅ · 3D development (fast marching) ✅; illustrative low-contrast resist; computed, "
            "not transcribed.</em>",
    pages=("configuration.md", "processes/volumetric-exposure.md"),
    extra={"model_rows": {"volumetric exposure": "Volumetric (z-resolved) exposure",
                          "post-exposure bake": "Post-exposure bake (anisotropic Gaussian)"},
           "table": {"page": "configuration.md", "marker": "dose-table", "render": dose_window_table}},
))
