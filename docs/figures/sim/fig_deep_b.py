"""Thin-film, resist, grayscale and two-photon engine figures (group ``deep_b``).

Every number drawn on these figures is computed by ``highuvlith._native`` in ``compute()``;
the closed forms (the Mack rate law, the contrast curve, the Gaussian focus) are plotted
beside the engine's own evaluation of the same quantity and asserted equal there, so
``make_all.py --verify`` proves the figure and the module agree without drawing anything.
"""

from __future__ import annotations

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import style as S
from common import FigureSpec, native, register, stated

F2_NM = 157.63

# ---------------------------------------------------------------------------
# Thin film: standing wave, swing curve, Brewster zero, X-ray total external reflection
# ---------------------------------------------------------------------------

ARC = ("arc", 60.0, 1.8, 0.3)          # the interface-continuity test fixture's ARC, not a product BARC
SI_157 = (0.88, 2.10)                  # Si at 157 nm as FilmStack::default() carries it
RESIST_157 = (1.65, 0.015)
GLASS_N = 1.5                          # the lossless substrate of test_bare_substrate_reflectance / test_brewster_angle
AU_KEV = 8.0
#: Values recorded in the docs (processes/thin-film.md example; matrix audit log): the figure annotates the live ones.
R_DEFAULT_DOC, R_ARC_DOC = 0.2747, 0.0423
TER_DOC = {4.0: 0.9116, 9.77: 0.4156, 20.0: 0.0047}   # thinfilm.rs::test_xray_total_external_reflection


def _local_minima(z, p):
    idx = [i for i in range(1, len(p) - 1) if p[i] < p[i - 1] and p[i] <= p[i + 1]]
    return np.asarray([z[i] for i in idx])


def _maxima(x, y):
    """Where the samples ``y`` have a local maximum."""
    return x[1:-1][(y[1:-1] > y[:-2]) & (y[1:-1] >= y[2:])]


def thinfilm_compute(fast: bool):
    huv = native()
    z = np.linspace(0.0, 150.0, 301 if fast else 1501)
    bare = huv.FilmStackConfig()
    arc = huv.FilmStackConfig()
    arc.add_layer(*ARC)
    arc.set_substrate(*SI_157)
    e_bare = np.asarray(bare.intensity_profile(F2_NM, list(z)))
    e_arc = np.asarray(arc.intensity_profile(F2_NM, list(z)))
    r_default = float(bare.reflectance(F2_NM))
    r_arc = float(arc.reflectance(F2_NM))
    minima = _local_minima(z, e_bare)
    period_model = F2_NM / (2 * RESIST_157[0])
    period = float(np.mean(np.diff(minima))) if len(minima) > 1 else float("nan")
    # (b) swing curve: a single resist layer of varying thickness on Si
    d = np.arange(50.0, 400.0 + 1e-9, 2.0 if fast else 0.5)
    swing = np.asarray([huv.FilmStackConfig(layers=[("resist", float(t), *RESIST_157)], substrate_n=SI_157[0],
                                            substrate_k=SI_157[1]).reflectance(F2_NM) for t in d])
    # (c) Brewster: TE / TM reflectance of a lossless n = 1.5 substrate against incidence
    glass = huv.FilmStackConfig(layers=[], substrate_n=GLASS_N, substrate_k=0.0)
    ang = np.linspace(0.0, 89.5, 180 if fast else 360)
    r_te = np.asarray([glass.reflectance(F2_NM, float(a), "te") for a in ang])
    r_tm = np.asarray([glass.reflectance(F2_NM, float(a), "tm") for a in ang])
    brewster = float(np.degrees(np.arctan(GLASS_N)))
    # (d) Au at 8 keV: total external reflection below the critical grazing angle sqrt(2 delta) (Henke constants)
    lam_au = 1.23984193 / AU_KEV
    delta, beta = huv.xray_optical_constants("Au", [lam_au])
    delta, beta = float(np.asarray(delta)[0]), float(np.asarray(beta)[0])
    au = huv.FilmStackConfig(layers=[], substrate_n=1.0 - delta, substrate_k=beta)
    mrad = np.linspace(0.5, 30.0, 120 if fast else 300)
    ter = np.asarray([au.reflectance(lam_au, 90.0 - np.degrees(g * 1e-3), "te") for g in mrad])
    ter_marks = {g: float(au.reflectance(lam_au, 90.0 - np.degrees(g * 1e-3), "te")) for g in TER_DOC}
    crit_mrad = float(np.sqrt(2 * delta) * 1e3)
    # --- physical asserts (run by make_all.py --verify) ---
    assert abs(r_default - R_DEFAULT_DOC) < 5e-4, f"default stack R {r_default:.4f} != documented {R_DEFAULT_DOC}"
    assert abs(r_arc - R_ARC_DOC) < 5e-4, f"ARC stack R {r_arc:.4f} != documented {R_ARC_DOC}"
    assert abs(period - period_model) / period_model < 0.01, f"standing-wave period {period:.2f} vs λ/2n {period_model:.2f}"
    assert abs(float(ang[int(np.argmin(r_tm))]) - brewster) < 1.0, "TM minimum is not at Brewster's angle"
    for g, want in TER_DOC.items():
        assert abs(ter_marks[g] - want) < 2e-3, f"TER at {g} mrad: {ter_marks[g]:.4f} vs {want}"
    if not fast:  # the numbers in the caption or on its page, here and below: a coarse run misses their last digit
        assert np.allclose(np.diff(_maxima(d, swing)), period_model, atol=1.0), "the swing period is not λ/2n"
        for profile, low, high in ((e_bare, "0.07", "1.57"), (e_arc, "0.44", "0.65")):
            stated(profile.min(), low)
            stated(profile.max(), high)
        stated(delta, "4.77e-5")
        stated(beta, "4.96e-6")
    return {
        "z": z, "e_bare": e_bare, "e_arc": e_arc, "minima": minima, "period": period,
        "r_default": r_default, "r_arc": r_arc, "d": d, "swing": swing,
        "ang": ang, "r_te": r_te, "r_tm": r_tm, "brewster": brewster,
        "mrad": mrad, "ter": ter, "ter_marks": ter_marks, "crit_mrad": crit_mrad,
    }


def _span(ax, start: tuple[float, float], end: tuple[float, float], th: S.Theme) -> None:
    """A dimension arrow between two points of the plot."""
    ax.annotate("", start, end, arrowprops=dict(arrowstyle="<->", color=th.ink2, lw=S.HAIR_PT, shrinkA=0, shrinkB=0,
                                                mutation_scale=7))


def thinfilm_draw(d, th: S.Theme):
    fig, ground = S.canvas(592)
    ax_a, ax_b, ax_c, ax_d = axes = [S.place(fig, left, top, 336, 190) for top in (74, 358) for left in (34, 432)]
    for ax in axes:
        S.style_axes(ax, th)
    S.key_row(ground, 34, 12, [S.swatch(th.s(1), th), S.swatch(th.s(2), th)], ["resist on silicon", "resist on a 60 nm ARC"])

    ax = ax_a
    ax.plot(d["z"], d["e_bare"], color=th.s(1), zorder=3)
    ax.plot(d["z"], d["e_arc"], color=th.s(2), zorder=3)
    first, second = d["minima"][:2]
    for z in (first, second):
        ax.plot([z, z], [np.interp(z, d["z"], d["e_bare"]), 1.8], color=th.muted, linewidth=S.HAIR_PT, zorder=1)
    _span(ax, (first, 1.8), (second, 1.8), th)
    S.note(ax, (second, 1.8), f"λ/2n = {d['period']:.1f} nm", th, 7, 0)
    ax.set_xlim(0, 150)
    ax.set_xticks([0, 50, 100, 150])
    ax.set_ylim(0, 2)
    ax.set_yticks([0, 0.5, 1.0, 1.5, 2.0])
    ax.set_xlabel("Depth in the resist (nm)")
    ax.set_ylabel("|E|² (incident field = 1)")
    ax.set_title("(a) Standing wave")

    ax = ax_b
    thick, swing = d["d"], d["swing"]
    ax.plot(thick, swing, color=th.s(1), zorder=3)
    S.dot(ax, [150.0], [d["r_default"]], th.s(1), th)
    S.dot(ax, [150.0], [d["r_arc"]], th.s(2), th)
    S.note(ax, (150.0, d["r_default"]), f"{d['r_default']:.4f} at 150 nm", th, 26, 80, leader=True)
    S.note(ax, (150.0, d["r_arc"]), f"{d['r_arc']:.4f} with the ARC", th, 9, 0)
    peaks = _maxima(thick, swing)
    _span(ax, (peaks[-2], 0.45), (peaks[-1], 0.45), th)
    S.note(ax, (peaks[-2:].mean(), 0.45), "λ/2n", th, 0, 5)
    ax.set_xlim(50, 400)
    ax.set_xticks([50, 100, 200, 300, 400])
    ax.set_ylim(0, 0.6)
    ax.set_yticks([0, 0.2, 0.4, 0.6])
    ax.set_xlabel("Resist thickness (nm)")
    ax.set_ylabel("Reflectance at normal incidence")
    ax.set_title("(b) Swing curve")

    ax = ax_c
    ax.plot(d["ang"], d["r_te"], color=th.s(3), zorder=3)
    ax.plot(d["ang"], d["r_tm"], color=th.s(4), zorder=3)
    for name, curve, at, dx in (("TE", d["r_te"], 72.0, -7), ("TM", d["r_tm"], 80.0, 7)):
        S.note(ax, (at, np.interp(at, d["ang"], curve)), name, th, dx, 0)
    S.limit_line(ax, d["brewster"], th, f"Brewster's angle\narctan {GLASS_N} = {d['brewster']:.1f}°")
    ax.set_xlim(0, 90)
    ax.set_xticks([0, 30, 60, 90])
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_xlabel("Angle of incidence (°)")
    ax.set_ylabel("Reflectance")
    ax.set_title(f"(c) Lossless substrate, n = {GLASS_N}")

    ax = ax_d
    ax.plot(d["mrad"], d["ter"], color=th.s(3), zorder=3)
    S.limit_line(ax, d["crit_mrad"], th, f"critical angle\n√(2δ) = {d['crit_mrad']:.2f} mrad", side="right")
    for (grazing, r), (dx, dy) in zip(sorted(d["ter_marks"].items()), ((7, 7), (9, 0), (0, 9))):
        S.dot(ax, [grazing], [r], th.s(3), th)
        S.note(ax, (grazing, r), f"{r:.4f}", th, dx, dy)
    ax.set_xlim(0, 30)
    ax.set_xticks([0, 10, 20, 30])
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_xlabel("Grazing angle (mrad)")
    ax.set_ylabel("Reflectance, TE")
    ax.set_title(f"(d) Gold at {AU_KEV:.0f} keV")
    return fig


register(FigureSpec(
    name="thinfilm-standing-wave-swing",
    group="deep_b",
    compute=thinfilm_compute,
    draw=thinfilm_draw,
    alt="Four thin-film panels: the standing wave through 150 nm of resist on silicon, bare and under an "
        "antireflective layer; the swing curve of reflectance against resist thickness; TE and TM reflectance "
        "against angle with the TM zero at Brewster's angle; gold reflecting 8 keV X-rays below 10 mrad.",
    caption="<strong>One transfer-matrix stack gives the standing wave, the swing curve and the Brewster "
            "zero.</strong> (a) and (b) are at 157.63 nm; the ARC has the constants of a test fixture (1.8 + 0.3i), "
            "not of a product. The gold of (d) has Henke constants, δ = 4.77·10⁻⁵ and β = 4.96·10⁻⁶. For oblique TM, "
            "not drawn here, the in-film intensity is the documented |U|² approximation. <em>Model: thin-film transfer "
            "matrix ✅.</em>",
    pages=("processes/thin-film.md",),
))


# ---------------------------------------------------------------------------
# The depth-averaged 2-D resist chain: Dill exposure → Gaussian PEB → Mack rate → vertical development
# ---------------------------------------------------------------------------

CHAIN_DOSES = (10.0, 30.0, 50.0)
CHAIN_TIMES = (20.0, 40.0, 60.0)
MACK_N = (1.0, 3.0, 10.0)
MACK_DEFAULT = dict(r_max=100.0, r_min=0.1, m_th=0.5, n=3.0)   # ResistParams::vuv_fluoropolymer (resist-models.md)
THRESHOLD = dict(fast=1000.0, slow=0.01, m_th=0.5)              # DevelopmentModel::Threshold


def mack_rate(m, n: float, r_max=MACK_DEFAULT["r_max"], r_min=MACK_DEFAULT["r_min"], m_th=MACK_DEFAULT["m_th"]):
    """The Mack kinetic rate law R(m) in nm/s (resist.rs; n = 1 is the linear limit the code falls back to)."""
    m = np.clip(np.asarray(m, dtype=float), 0.0, 1.0)
    if abs(n - 1.0) < 1e-12:
        return r_max * (1 - m) + r_min
    a = (n + 1) / (n - 1) * (1 - m_th) ** n
    return r_max * (a + 1) * (1 - m) ** n / (a + (1 - m) ** n) + r_min


def resist_chain_compute(fast: bool):
    huv = native()
    n = 128 if fast else 256
    src = huv.SourceConfig.f2_laser(0.7)
    optics = huv.OpticsConfig(numerical_aperture=0.75)
    mask = huv.MaskConfig.line_space(150.0, 300.0)
    grid = mask.commensurate_grid(n, 600.0 / n)
    resist = huv.ResistConfig()
    engine = huv.SimulationEngine(src, optics, mask, resist=resist, grid=grid)
    aerial = engine.compute_aerial_image(0.0)
    I = np.asarray(aerial.intensity)
    x = np.asarray(aerial.x_nm)
    mid = I.shape[0] // 2
    thickness = resist.thickness_nm
    alpha = (resist.dill_a + resist.dill_b) * 1e-3            # 1/nm at m = 1 (bleaching does not evolve on the 2-D path)
    coupling = 1.0 if alpha * thickness < 0.01 else (1 - np.exp(-alpha * thickness)) / (alpha * thickness)

    def slab(arr):
        return huv.VolumetricResult.from_array(np.ascontiguousarray(arr[None, :, :]), (float(x[0]), float(x[-1])),
                                               (float(x[0]), float(x[-1])), (0.0, 1.0))

    latent, baked, rate = {}, {}, {}
    for dose in CHAIN_DOSES:
        m = np.exp(-resist.dill_c * dose * I * coupling)          # Dill m = exp(-C D I_eff), I_eff = I·coupling
        vol = huv.peb_gaussian(slab(m), resist.peb_diffusion_nm)   # the exact Gaussian bake of the latent image
        r = np.asarray(huv.development_rate(vol, resist).values)[0]
        latent[dose], baked[dose], rate[dose] = m[mid], np.asarray(vol.values)[0][mid], r
    profiles = {}
    for t in CHAIN_TIMES:
        p = engine.compute_resist_profile(dose_mj_cm2=30.0, focus_nm=0.0, dev_time_s=t)
        profiles[t] = (np.asarray(p.x_nm), np.asarray(p.height_nm))
    # the plotted rate law against the engine's own development_rate on a ramp of m
    mr = np.linspace(0.0, 1.0, 201)
    ramp = huv.VolumetricResult.from_array(np.ascontiguousarray(np.broadcast_to(mr[None, None, :], (1, 2, mr.size)).copy()),
                                           (0.0, 100.0), (0.0, 2.0), (0.0, 1.0))
    engine_rate = np.asarray(huv.development_rate(ramp, resist).values)[0, 0]
    # --- physical asserts (make_all.py --verify) ---
    assert np.abs(mack_rate(mr, MACK_DEFAULT["n"]) - engine_rate).max() < 1e-6, "Mack rate law differs from development_rate"
    for t in CHAIN_TIMES:
        mine = np.maximum(thickness - rate[30.0][mid] * t, 0.0)
        err = float(np.abs(mine - profiles[t][1]).max())
        # the 2-D path's peb_diffuse truncates its kernel at 3σ (replicate edges); the volumetric peb_gaussian is spectral
        assert err < 2.0, f"chain (Dill → Gaussian PEB → Mack → vertical etch) differs from compute_resist_profile by {err:.2f} nm at {t} s"
    for a, b in zip(CHAIN_DOSES, CHAIN_DOSES[1:]):
        assert np.all(latent[b] <= latent[a] + 1e-12), "more dose must consume more PAC"
    stated(coupling, "0.953")
    assert resist.dill_c == 0.02 and resist.peb_diffusion_nm == 30.0, "resist-models.md states C = 0.02 cm²/mJ and a 30 nm bake"
    law = MACK_DEFAULT
    assert (law["r_max"], law["r_min"], law["m_th"]) == (100.0, 0.1, 0.5) and THRESHOLD == dict(fast=1000.0, slow=0.01, m_th=0.5), \
        "resist-models.md states the constants of both rate laws"
    return {"x": x, "aerial": I[mid], "latent": latent, "baked": baked, "profiles": profiles, "thickness": thickness,
            "mr": mr, "engine_rate": engine_rate, "peb_nm": resist.peb_diffusion_nm}


def resist_chain_draw(d, th: S.Theme):
    fig, ground = S.canvas(620)
    ax_a, ax_b, ax_c, ax_d = axes = [S.place(fig, left, top, 330, 190) for top in (74, 386) for left in (40, 438)]
    for ax in axes:
        S.style_axes(ax, th)
    x, shades = d["x"], S.ordinal(th, 3)
    thin = S.HAIR_PT * 1.2
    S.key_row(ground, 40, 12, [*(S.swatch(c, th) for c in shades), Patch(facecolor=th.band, edgecolor=th.muted, linewidth=S.HAIR_PT),
                               Line2D([], [], color=shades[1], linewidth=thin)],
              [f"{dose:.0f} mJ/cm²" for dose in CHAIN_DOSES] + ["aerial image", "before the bake"])

    ax_a.fill_between(x, 0, d["aerial"], color=th.band, lw=0, zorder=0.5)
    ax_a.plot(x, d["aerial"], color=th.muted, linewidth=S.HAIR_PT, zorder=1)
    for color, dose in zip(shades, CHAIN_DOSES):
        ax_a.plot(x, d["latent"][dose], color=color, zorder=3)
        ax_b.plot(x, d["latent"][dose], color=color, linewidth=thin, zorder=2)
        ax_b.plot(x, d["baked"][dose], color=color, zorder=3)
    ax_a.set_ylabel("PAC left, m; aerial image (clear field = 1)")
    ax_a.set_title("(a) Exposed")
    ax_b.set_ylabel("PAC left, m")
    ax_b.set_title(f"(b) After a {d['peb_nm']:.0f} nm bake")
    for ax in (ax_a, ax_b):
        ax.set_ylim(0, 1)
        ax.set_yticks([0, 0.5, 1.0])

    ax = ax_c
    for color, n, at, (dx, dy) in zip(shades, MACK_N, (0.72, 0.86, 0.7), ((0, 6), (7, 3), (-7, -3))):
        ax.plot(d["mr"], mack_rate(d["mr"], n), color=color, zorder=3)
        S.note(ax, (at, float(mack_rate(at, n))), f"n = {n:g}", th, dx, dy)
    m_th = THRESHOLD["m_th"]
    ax.plot([0, m_th, m_th, 1], [THRESHOLD["fast"]] * 2 + [THRESHOLD["slow"]] * 2, color=th.ink2, linewidth=S.HAIR_PT * 1.3,
            linestyle=(0, (4, 3)), zorder=2)
    S.dot(ax, d["mr"][::20], d["engine_rate"][::20], shades[1], th, size_px=6.6, zorder=4)
    S.key(ax, [S.swatch(th.ink2, th, "dash"), S.swatch(shades[1], th, "o", size_px=6.6)], ["threshold model", "the engine's rate, n = 3"])
    ax.set_yscale("log")
    ax.set_ylim(4e-3, 2.5e3)
    ax.set_yticks([0.01, 0.1, 1, 10, 100, 1000], ["0.01", "0.1", "1", "10", "100", "1,000"])
    ax.minorticks_off()
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "0.25", "0.5", "0.75", "1"])
    ax.set_xlabel("PAC left, m")
    ax.set_ylabel("Dissolution rate (nm/s)")
    ax.set_title("(c) Mack rate law")

    ax = ax_d
    for color, t in zip(shades, CHAIN_TIMES):
        ax.plot(*d["profiles"][t], color=color, zorder=3)
    S.key(ax, [S.swatch(c, th) for c in shades], [f"{t:.0f} s" for t in CHAIN_TIMES])
    ax.set_ylim(0, d["thickness"])
    ax.set_yticks([0, 50, 100, 150])
    ax.set_ylabel("Resist left (nm)")
    ax.set_title("(d) Developed after 30 mJ/cm²")
    for ax in (ax_a, ax_b, ax_d):
        ax.set_xlim(x[0], x[-1])
        ax.set_xticks([-150, 0, 150])
        ax.set_xlabel("x (nm)")
    return fig


register(FigureSpec(
    name="resist-2d-chain",
    group="deep_b",
    compute=resist_chain_compute,
    draw=resist_chain_draw,
    alt="The depth-averaged resist chain for 150 nm lines on a 300 nm pitch: the aerial image and the Dill "
        "latent image at three doses, the same after a 30 nm Gaussian bake, the Mack rate law for three "
        "exponents with the threshold step, and the developed profile at 20, 40 and 60 s.",
    caption="<strong>Depth collapses to one number: the 2D chain exposes and bakes a depth-averaged image and "
            "develops only the centre row.</strong> 150 nm lines at 300 nm pitch are exposed at 157.63 nm (NA 0.75, σ "
            "0.7) in the default VUV resist, 150 nm thick. The constants of both rate laws in (c) are illustrative, "
            "not a calibration. <em>Model: 2D exposure 🔶 (depth-averaged) · 2D development 🔶 (centre row) · Gaussian "
            "PEB ✅.</em>",
    pages=("processes/resist-models.md",),
    extra={"model_rows": {
        "2D exposure": "2D resist exposure (Dill ABC)",
        "2D development": "2D development (Mack / threshold)",
        "Gaussian PEB": "Post-exposure bake (anisotropic Gaussian)",
    }},
))


# ---------------------------------------------------------------------------
# Grayscale: the contrast curve, the synthesized mask, the printed relief
# ---------------------------------------------------------------------------

GRAY = dict(thickness=500.0, depth=400.0, d_th=20.0, d_clear=80.0, dose=100.0, wavelength=365.0, sigma=0.7, pixel=100.0)
GRAY_NAS = (0.4, 0.75)
GAMMAS = (1.0, 2.0, 3.0)


def contrast_curve(dose, d_th: float, d_clear: float):
    """Removed-depth fraction f(D) of the log-linear contrast curve (grayscale.rs::ContrastCurve), clamped to [0, 1]."""
    gamma = 1.0 / np.log10(d_clear / d_th)
    return np.clip(gamma * np.log10(np.asarray(dose, dtype=float) / d_th), 0.0, 1.0), gamma


def grayscale_compute(fast: bool):
    huv = native()
    n = 64 if fast else 128
    period_px = 16 if fast else 32
    g = GRAY
    target = np.asarray(huv.blazed_grating(n, period_px, g["depth"], g["thickness"]))
    trans = np.asarray(huv.grayscale_transmittance_for_target(target, g["thickness"], g["d_th"], g["d_clear"], g["dose"]))
    # the exact inverse of the contrast curve, as grayscale.rs states it: D(f) = D_th·10^(f/γ), T = D_req / D_exp
    f_req = (g["thickness"] - target) / g["thickness"]
    gamma = 1.0 / np.log10(g["d_clear"] / g["d_th"])
    t_closed = g["d_th"] * 10 ** (f_req / gamma) / g["dose"]
    assert np.abs(trans - t_closed).max() < 1e-9, "grayscale_transmittance_for_target differs from the closed-form inverse"
    import highuvlith as api  # noqa: PLC0415 — simulate_grayscale is the api.py wrapper the page documents

    printed = {}
    for na in GRAY_NAS:
        r = api.simulate_grayscale(target, g["thickness"], d_th=g["d_th"], d_clear=g["d_clear"], exposure_dose_mj_cm2=g["dose"],
                                   wavelength_nm=g["wavelength"], na=na, sigma=g["sigma"], pixel_nm=g["pixel"])
        printed[na] = (np.asarray(r.height_map.x_nm), np.asarray(r.height_map.values))
    row = n // 2
    x = printed[GRAY_NAS[0]][0]
    dose_axis = np.logspace(0.0, 3.0, 400)
    curves = {}
    for gam in GAMMAS:
        d_clear = g["d_th"] * 10 ** (1.0 / gam)
        f, _ = contrast_curve(dose_axis, g["d_th"], d_clear)
        curves[gam] = (d_clear, 1.0 - f)
    f_fig, gamma_fig = contrast_curve(dose_axis, g["d_th"], g["d_clear"])
    for na in GRAY_NAS:  # the printed relief stays inside the film and follows the target's range
        h = printed[na][1][row]
        assert 0.0 <= h.min() and h.max() <= g["thickness"] + 1e-9, "printed height outside the film"
    return {"x": x, "target": target[row], "trans": trans[row], "printed": {na: printed[na][1][row] for na in GRAY_NAS},
            "dose_axis": dose_axis, "curves": curves, "fig_curve": (gamma_fig, 1.0 - f_fig)}


def _printed_relief(d, na: float, finer: int = 8):
    """``(x, height)`` of a printed relief between its pixels.

    The height is the contrast curve of the dose, and the dose has no harmonics above the cut-off of the lens: its
    Fourier series gives it exactly between the samples, as long as the curve is not clamped.
    """
    g, gamma = GRAY, d["fig_curve"][0]
    dose = g["d_th"] * 10 ** ((1 - d["printed"][na] / g["thickness"]) / gamma)
    spectrum = np.fft.rfft(dose)
    cutoff = int(2 * na / g["wavelength"] * dose.size * g["pixel"])
    assert np.abs(spectrum[cutoff + 1:]).max() < 1e-5 * spectrum[0].real, "the dose has harmonics above the cut-off"
    fine = np.fft.irfft(spectrum, finer * dose.size) * finer
    assert g["d_th"] < fine.min() and fine.max() < g["d_clear"], "the contrast curve is clamped somewhere in the relief"
    return d["x"][0] + np.arange(fine.size) * g["pixel"] / finer, g["thickness"] * (1 - gamma * np.log10(fine / g["d_th"]))


def grayscale_draw(d, th: S.Theme):
    g = GRAY
    fig, _ground = S.canvas(620)
    ax_a, ax_b, ax_c = S.place(fig, 34, 74, 310, 190), S.place(fig, 406, 74, 362, 190), S.place(fig, 34, 386, 734, 190)
    for ax in (ax_a, ax_b, ax_c):
        S.style_axes(ax, th)
    target = S.swatch(th.ink2, th, "dash")
    dashed = dict(color=th.ink2, linewidth=S.HAIR_PT * 1.3, linestyle=(0, (4, 3)), zorder=2)

    ax = ax_a
    gamma, used = d["fig_curve"]
    ax.axvspan(1.0, g["d_th"], color=th.band, lw=0, zorder=0)
    S.note(ax, (np.sqrt(10.0 * g["d_th"]), 0.5), "below the\nthreshold,\nno loss", th, path_effects=[])
    for color, value in zip(S.ordinal(th, len(GAMMAS)), GAMMAS):
        ax.plot(d["dose_axis"], d["curves"][value][1], color=color, zorder=3)
    ax.plot(d["dose_axis"], used, **dashed)
    clearing = sorted([(d["curves"][value][0], f"{value:g}") for value in GAMMAS] + [(g["d_clear"], f"{gamma:.2f}")])
    for k, (dose, name) in enumerate(clearing):  # each curve is named above the dose at which it reaches the ground
        ax.plot([dose, dose], [0, 0.88], color=th.muted, linewidth=S.HAIR_PT, zorder=1)
        S.note(ax, (dose, 0.88), name if k else f"γ = {name}", th, 0, 4)
    S.key(ax, [target], [f"γ = {gamma:.2f}, used in (b) and (c)"])
    ax.set_xscale("log")
    ax.set_xlim(10, 300)
    ax.set_xticks([10, g["d_th"]] + [dose for dose, _name in clearing], [f"{v:.0f}" for v in [10, g["d_th"]] + [dose for dose, _name in clearing]])
    ax.minorticks_off()
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_xlabel("Dose, with the clearing doses marked (mJ/cm²)")
    ax.set_ylabel("Height (film = 1)")
    ax.set_title("(a) Contrast curves")

    x_um = d["x"] / 1000.0
    ax = ax_b
    ax.plot(x_um, d["target"] / g["thickness"], **dashed)
    ax.plot(x_um, d["trans"], color=th.s(3), zorder=3)
    S.key(ax, [target, S.swatch(th.s(3), th)], ["target height", "mask transmittance"])
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_ylabel("Height (film = 1); transmittance")
    ax.set_title("(b) Blazed grating and its mask")

    ax = ax_c
    ax.plot(x_um, d["target"], **dashed)
    for slot, na in zip((1, 2), GRAY_NAS):
        x, height = _printed_relief(d, na)
        ax.plot(x / 1000.0, height, color=th.s(slot), zorder=3)
    S.key(ax, [target, S.swatch(th.s(1), th), S.swatch(th.s(2), th)], ["target"] + [f"printed at NA {na}" for na in GRAY_NAS])
    ax.set_ylim(0, g["thickness"])
    ax.set_yticks([0, 250, 500])
    ax.set_ylabel("Height (nm)")
    ax.set_title("(c) Printed through i-line optics")
    for ax in (ax_b, ax_c):
        ax.set_xlim(x_um[0], x_um[-1])
        ax.set_xticks([-6, -4, -2, 0, 2, 4, 6])
        ax.set_xlabel("x (µm)")
    return fig


register(FigureSpec(
    name="grayscale-contrast-curve",
    group="deep_b",
    compute=grayscale_compute,
    draw=grayscale_draw,
    alt="Three grayscale panels: remaining height against log dose for contrast exponents 1, 2 and 3 with the "
        "threshold and clearing doses; a sawtooth target with the continuous mask transmittance that prints it; "
        "and the relief printed through i-line optics at NA 0.4 and 0.75, rounded at the sawtooth edges.",
    caption="<strong>The contrast curve is the whole resist model.</strong> The curves are clamped and log-linear, "
            "without development dynamics. The blazed grating of (b) has a 3.2 µm period in a 500 nm film, and its "
            "mask prints it in one 100 mJ/cm² exposure. (c) is imaged by 365 nm optics (σ 0.7, 100 nm pixels), whose "
            "band limit rounds the edges. <em>Model: grayscale lithography 🔶 (log-linear contrast curve, 2.5-D height "
            "map, no standing waves or bake).</em>",
    pages=("processes/grayscale.md",),
))


# ---------------------------------------------------------------------------
# Interference fill fraction against dose, and the two-photon voxel of a Gaussian focus (closed form)
# ---------------------------------------------------------------------------

FILL_DOSES = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)
FILL_THRESHOLD = 0.5
UMBRELLA = dict(wavelength_nm=355.0, n_medium=1.67, half_angle_deg=40.0, dill_c=0.5)   # the page's Campbell-style example
FOCUS = dict(wavelength_nm=800.0, n=1.5, waists=(200.0, 800.0))                             # GaussianFocus is Rust-only


def gaussian_focus(r, z, w0: float, wavelength_nm: float, n: float):
    """Scalar paraxial Gaussian beam: z_R, w(z) and the normalised intensity I(r, z) (interference.rs::GaussianFocus)."""
    z_r = np.pi * w0 ** 2 * n / wavelength_nm
    w = w0 * np.sqrt(1 + (z / z_r) ** 2)
    return z_r, w, (w0 / w) ** 2 * np.exp(-2 * r ** 2 / w ** 2)


def interference_compute(fast: bool):
    huv = native()
    nxy, nz = (32, 16) if fast else (48, 24)

    def latent(scale: float, two_photon: bool):
        return np.asarray(huv.simulate_interference(
            "four_beam_umbrella", wavelength_nm=UMBRELLA["wavelength_nm"], n_medium=UMBRELLA["n_medium"],
            half_angle_deg=UMBRELLA["half_angle_deg"], nx=nxy, ny=nxy, nz=nz, x_span_nm=2000.0, y_span_nm=2000.0,
            z_span_nm=2000.0, dose_scale=float(scale), dill_c=UMBRELLA["dill_c"], two_photon=two_photon).values)

    fill = {}
    consumed = {}
    for two_photon in (False, True):
        fs, cs = [], []
        for scale in FILL_DOSES:
            m = latent(scale, two_photon)
            fs.append(float((m < FILL_THRESHOLD).mean()))
            cs.append(float((1 - m).mean()))
        fill[two_photon], consumed[two_photon] = np.asarray(fs), np.asarray(cs)
        assert np.all(np.diff(fill[two_photon]) >= -1e-12), "fill fraction must not fall with dose"
    # why the two-photon fill starts higher: below the dose at which the threshold lies at I = 1, only places with I > 1
    # are written, and there I² exceeds I
    crossing = -np.log(FILL_THRESHOLD) / UMBRELLA["dill_c"]
    stated(crossing, "1.4")
    below = np.asarray(FILL_DOSES) < crossing
    assert np.all((fill[True] > fill[False]) == below), "the curves cross where the threshold lies at I = 1"
    stated(100 * float((latent(crossing, False) < FILL_THRESHOLD).mean()), "94")  # the share with I > 1
    # the closed-form focus and the Rust test's pins: w(z_R) = w0·√2, I(0, z_R) = 1/2, I² falls 4× at z_R
    out_focus = {}
    for w0, text in zip(FOCUS["waists"], ("0.24", "3.77")):  # interference-volumetric.md gives z_R in µm
        z_r, _w, _i = gaussian_focus(0.0, 0.0, w0, FOCUS["wavelength_nm"], FOCUS["n"])
        z_r, w_r, i_r = gaussian_focus(0.0, z_r, w0, FOCUS["wavelength_nm"], FOCUS["n"])
        assert abs(w_r - w0 * np.sqrt(2)) < 1e-9 and abs(i_r - 0.5) < 1e-12 and abs(i_r ** 2 - 0.25) < 1e-12
        stated(z_r / 1000.0, text)
        out_focus[w0] = z_r
    # the r–z map for the 200 nm waist
    w0 = FOCUS["waists"][0]
    z_r0 = out_focus[w0]
    rr = np.linspace(-600.0, 600.0, 121 if fast else 241)
    zz = np.linspace(-1000.0, 1000.0, 161 if fast else 321)
    R, Z = np.meshgrid(rr, zz)
    _z_r, _w, i_map = gaussian_focus(R, Z, w0, FOCUS["wavelength_nm"], FOCUS["n"])
    fwhm_i = 2.0                                   # in z_R: I = 1/2 at z = z_R
    fwhm_i2 = 2.0 * np.sqrt(np.sqrt(2.0) - 1.0)    # I² = 1/2 at z = z_R·√(√2 − 1)
    return {"doses": np.asarray(FILL_DOSES), "fill": fill, "consumed": consumed,
            "z_r": out_focus, "rr": rr, "zz": zz, "i2_map": i_map ** 2, "w_env": w0 * np.sqrt(1 + (zz / z_r0) ** 2),
            "fwhm": (fwhm_i, fwhm_i2)}


def interference_draw(d, th: S.Theme):
    fig, ground = S.canvas(348)
    top, height = 74, 230
    S.key_row(ground, 34, 12, [S.swatch(th.s(1), th), S.swatch(th.s(2), th)], ["one-photon, I", "two-photon, I²"])
    w0 = FOCUS["waists"][0]
    z_r = d["z_r"][w0] / 1000.0

    ax = S.place(fig, 34, top, 304, height)
    S.style_axes(ax, th)
    for slot, two_photon in zip((1, 2), (False, True)):
        ax.plot(d["doses"], d["fill"][two_photon], color=th.s(slot), zorder=3)
        S.dot(ax, d["doses"], d["fill"][two_photon], th.s(slot), th, size_px=7)
    ax.set_xscale("log", base=2)
    ax.set_xlim(0.21, 19)
    ax.set_xticks(d["doses"], [f"{v:g}" for v in d["doses"]])
    ax.minorticks_off()
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_xlabel("Dose (preset = 1)")
    ax.set_ylabel(f"Share of the volume with m < {FILL_THRESHOLD}")
    ax.set_title("(a) Four-beam lattice")

    # the map at one scale in both directions, so that the voxel has its true shape
    r, z = d["rr"] / 1000.0, d["zz"] / 1000.0
    ax_map = S.place(fig, 400, top, height * (r[-1] - r[0]) / (z[-1] - z[0]), height)
    im = ax_map.imshow(d["i2_map"], origin="lower", extent=[r[0], r[-1], z[0], z[-1]], aspect="auto", cmap=S.field_cmap(),
                       vmin=0, vmax=1, interpolation="bilinear")
    pale = dict(color="#ffffff", linewidth=S.HAIR_PT * 1.3)  # the field ramp starts dark in both schemes
    for side in (-1, 1):
        ax_map.plot(side * d["w_env"] / 1000.0, z, linestyle=(0, (4, 3)), **pale)
    S.note(ax_map, (np.interp(0.55, z, d["w_env"]) / 1000.0, 0.55), "w(z)", th, -6, 6, color="#ffffff", path_effects=[])
    S.image_axes(ax_map, th)
    ax_map.set_xlim(r[0], r[-1])
    ax_map.set_xticks([-0.5, 0, 0.5])
    ax_map.set_yticks([-1, -0.5, 0, 0.5, 1])
    ax_map.set_xlabel("r (µm)")
    ax_map.set_ylabel("z (µm)")
    ax_map.set_title("(b) Focus")
    S.colorbar(fig, im, ax_map, th, "I² (peak = 1)", ticks=[0, 0.5, 1])

    ax = S.place(fig, 636, top, 130, height)
    S.style_axes(ax, th, grid="x")
    squared = d["i2_map"][:, len(r) // 2]
    for slot, profile, width in zip((1, 2), (np.sqrt(squared), squared), d["fwhm"]):
        ax.plot(profile, z, color=th.s(slot), zorder=3)
        half = width * z_r / 2
        assert abs(np.interp(half, z, profile) - 0.5) < 2e-3, "the marked width is not the width at half maximum"
        S.dot(ax, [0.5, 0.5], [-half, half], th.s(slot), th, size_px=7)
    widths = [width * z_r for width in d["fwhm"]]
    S.note(ax, (0.38, -0.66), f"width at half\nmaximum:\nI  {widths[0]:.2f} µm\nI²  {widths[1]:.2f} µm", th, 1, 0)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.5, 1.0])
    ax.set_ylim(z[0], z[-1])
    ax.set_yticks([-1, -0.5, 0, 0.5, 1])
    ax.set_xlabel("I and I² (peak = 1)")
    ax.set_ylabel("z (µm)")
    ax.set_title("(c) On the axis")
    return fig


register(FigureSpec(
    name="interference-fill-voxel",
    group="deep_b",
    compute=interference_compute,
    draw=interference_draw,
    alt="Three panels: the fill fraction of a four-beam interference lattice rising with dose for one- and "
        "two-photon kinetics; the squared intensity of a 200 nm Gaussian focus in the r-z plane with its beam "
        "envelope; on-axis intensity and intensity squared against z, the latter narrower.",
    caption="<strong>Dose sets the fill; I² kinetics shrink the voxel.</strong> (a) In the engine's umbrella lattice "
            "(C = 0.5) two photons fill more below dose 1.4: I² exceeds I over 94 % of it. (b, c) The scalar Gaussian "
            "focus, w₀ = 200 nm at 800 nm in n = 1.5, is drawn from closed-form formulas, not by the engine, whose voxel "
            "writer is Rust-only. <em>Model: multi-beam interference ✅ (🔶 two-photon kinetics, per-beam scalar "
            "absorption).</em>",
    pages=("processes/interference-volumetric.md",),
    extra={"model_rows": {"multi-beam interference": "Multi-beam interference / two-photon"}},
))
