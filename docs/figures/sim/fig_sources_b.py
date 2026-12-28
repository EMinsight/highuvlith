"""Source figures B: the engine slot of the family pages that ``fig_sources.py`` does not draw — HHG, SSMB, inverse Compton, the entangled NOON source,
plasma soft-X-ray lasers, Smith–Purcell, the X-ray tube, the betatron and the excimer
line shapes.

Every number drawn here is reported by the engine (``SourceConfig.<factory>()``,
``derived_quantities()``, ``spectrum()``, ``spectral_flux_density()``,
``SimulationEngine.compute_noon_ideal_image()``, ``simulate_liga()``,
``MultilayerMirror.mo_si()``) or is a closed form the page states and this module
re-evaluates and asserts against the engine inside ``compute()`` (so ``make_all.py
--verify --group sources_b`` runs every assert without drawing). The few cited
measurements (the HHG power records, the age of the Universe) live in named tuples
with their citation, exactly as the source pages cite them.

Every spec name here starts with one of the nine ``sources-<family>-`` prefixes of
``OWNED_PREFIXES``; ``register()`` rejects any name already claimed by ``fig_sources.py``.
"""

from __future__ import annotations

import math

import numpy as np
from matplotlib.lines import Line2D

import style as S
from common import FigureSpec, fmt_si, native, register, stated

HC_EV_NM = 1239.84193  # h c in eV·nm (CODATA 2018)

#: Asset-name prefixes this module may write; checked at registration.
OWNED_PREFIXES = ("sources-hhg-", "sources-ssmb-", "sources-ics-", "sources-noon-", "sources-sxrl-",
                  "sources-smith-purcell-", "sources-xray-tube-", "sources-betatron-", "sources-line-shapes-")

GROUP = "sources_b"


def _register(spec: FigureSpec) -> FigureSpec:
    if not spec.name.startswith(OWNED_PREFIXES):
        raise ValueError(f"{spec.name}: figure names in fig_sources_b.py start with one of {OWNED_PREFIXES}")
    return register(spec)


def _dq(src) -> dict[str, float]:
    return {name: value for name, value, *_ in src.derived_quantities()}


# ---------------------------------------------------------------------------
# HHG — the comb and the record curve
# ---------------------------------------------------------------------------

#: The HHG presets as the page defines them: (key, gas, driver intensity, selected harmonic, driver average
#: power W, the engine factory, the page's power-vs-record ratio, label). The driver power is what makes a
#: generic ``hhg(...)`` call the preset — without it the engine assumes its 5 W default — so every preset source
#: below passes it and ``compute()`` asserts the result against the factory and the page's ratio.
HHG_PRESETS = (
    ("ar", "argon", 2e14, 27, 3.0, "hhg_ar_30nm", 0.54, "Ar preset (3 W driver)"),
    ("ne", "neon", 4e14, 59, 20.0, "hhg_ne_13nm5", 0.86, "Ne preset (20 W driver)"),
)
HHG_DRIVER_NM = 800.0
HHG_PASSBAND_NM = (25.0, 35.0)  # the page's example passband (keeps Ar q 23–31)


def _comb_lines(src):
    """(harmonic orders, photon energies eV, relative power per line) of a full-comb HHG source."""
    sp = np.array(src.spectrum())
    e_driver = HC_EV_NM / HHG_DRIVER_NM
    energies = HC_EV_NM / sp[:, 0]
    # the sampler emits `spectral_samples` points per comb line, the centre sample on the exact harmonic
    n_lines = int(round(_dq(src)["comb_line_count"]))
    per = len(sp) // n_lines
    assert per * n_lines == len(sp) and per % 2 == 1, (len(sp), n_lines)
    centre = energies[per // 2::per] / e_driver
    orders = np.rint(centre).astype(int)
    assert np.allclose(centre, orders, atol=1e-6), "centre sample on an integer harmonic"
    power = sp[:, 1].reshape(n_lines, per).sum(axis=1)
    return orders, orders * e_driver, power


def _assert_is_preset(SC, src, factory: str, label: str) -> None:
    """``src`` carries the named factory preset's wavelength and derived power (not the engine's 5 W default)."""
    preset = getattr(SC, factory)()
    assert abs(src.wavelength_nm - preset.wavelength_nm) < 1e-9 * preset.wavelength_nm, (label, src.wavelength_nm)
    assert abs(src.average_power_w - preset.average_power_w) < 1e-9 * preset.average_power_w, \
        f"{label}: {src.average_power_w} W is not the {factory}() preset's {preset.average_power_w} W"


def hhg_comb_compute(fast: bool):
    huv = native()
    SC = huv.SourceConfig
    panels = []
    for key, gas, inten, q_pre, p_drv, factory, _ratio, label in HHG_PRESETS:
        comb = SC.hhg(driver_wavelength_nm=HHG_DRIVER_NM, gas=gas, driver_intensity_w_cm2=inten, harmonic=q_pre,
                      driver_average_power_w=p_drv, full_comb=True)
        mono = SC.hhg(driver_wavelength_nm=HHG_DRIVER_NM, gas=gas, driver_intensity_w_cm2=inten, harmonic=q_pre,
                      driver_average_power_w=p_drv)
        _assert_is_preset(SC, mono, factory, label)
        orders, e_q, power = _comb_lines(comb)
        dq = _dq(comb)
        u_p, e_max = dq["ponderomotive_energy"], dq["cutoff_energy"]
        i_p = e_max - 3.17 * u_p  # the gas's ionization potential, from the cutoff law the engine reports
        # --- physical asserts (the comb the engine samples is the textbook odd-harmonic comb)
        assert len(orders) == int(round(dq["comb_line_count"])), (len(orders), dq["comb_line_count"])
        assert np.all(orders % 2 == 1) and np.all(np.diff(orders) == 2), "odd harmonics spaced by 2ħω"
        assert e_q.min() > i_p and e_q.max() < e_max, "every comb line between I_p and the cutoff"
        plateau = power[e_q <= 0.9 * e_max]
        rel = power / plateau.max()
        envelope = np.where(e_q > 0.9 * e_max, np.exp(-(e_q - 0.9 * e_max) / (0.05 * e_max)), 1.0)
        assert np.allclose(rel, envelope, rtol=0.02), "relative line powers follow the plateau + roll-off envelope"
        e_grid = np.linspace(0.0, 110.0, 1101)
        env_grid = np.where(e_grid > 0.9 * e_max, np.exp(-(e_grid - 0.9 * e_max) / (0.05 * e_max)), 1.0)
        env_grid[e_grid < i_p] = np.nan
        env_grid[e_grid > e_max] = np.nan
        panel = dict(key=key, gas=gas, label=label, orders=orders, e=e_q, power=rel, i_p=i_p, e_max=e_max,
                     u_p=u_p, keldysh=dq["keldysh_parameter"], e_grid=e_grid, env=env_grid,
                     q_pre=q_pre, e_pre=_dq(mono)["photon_energy"], p_pre=mono.average_power_w,
                     lam_pre=mono.wavelength_nm)
        if key == "ar":
            band = SC.hhg(driver_wavelength_nm=HHG_DRIVER_NM, gas=gas, driver_intensity_w_cm2=inten, harmonic=q_pre,
                          driver_average_power_w=p_drv, full_comb=True, comb_passband_nm=HHG_PASSBAND_NM)
            b_orders, b_e, _ = _comb_lines(band)
            assert list(b_orders) == [23, 25, 27, 29, 31], list(b_orders)  # the page: "keeps the Ar harmonics 23–31"
            panel["passband_orders"] = b_orders
        panels.append(panel)
    assert panels[0]["orders"].min() == 11 and panels[0]["orders"].max() == 33  # Ar q 11–33 (page)
    return {"panels": panels, "e_driver": HC_EV_NM / HHG_DRIVER_NM}


def hhg_comb_draw(d, th: S.Theme):
    """Argon over neon on one photon-energy scale, with the wavelength under it."""
    fig, _ground = S.canvas(456)
    for k, p in enumerate(d["panels"]):
        ax = S.place(fig, 34, 46 + 218 * k, S.COLUMN_PX - 44, 138)
        S.style_axes(ax, th)
        colour = th.s(1 + k)
        quiet = S.mix(th.surface, colour, 0.6)
        i = int(np.where(p["orders"] == p["q_pre"])[0][0])
        rest = np.arange(len(p["e"])) != i
        ax.plot(p["e_grid"], p["env"], color=th.ink2, linewidth=S.HAIR_PT * 1.3, zorder=2)
        ax.vlines(p["e"][rest], 0, p["power"][rest], color=quiet, linewidth=S.LINE_PT, zorder=3)
        S.dot(ax, p["e"][rest], p["power"][rest], quiet, th, size_px=6, zorder=4)
        ax.vlines(p["e"][i], 0, p["power"][i], color=colour, linewidth=S.LINE_PT, zorder=3)
        S.dot(ax, p["e"][i], p["power"][i], colour, th, zorder=5)
        chosen = f"q = {p['q_pre']}, {p['lam_pre']:.2f} nm: {fmt_si(p['p_pre'], 'W')}"
        if p["power"][i] < 1.0:  # on the roll-off, close to the cutoff: the name goes above, ending at that line
            ax.plot([p["e"][i]] * 2, [p["power"][i], 1.06], color=th.muted, linewidth=S.HAIR_PT, zorder=2)
            S.note(ax, (p["e_max"], 1.0), chosen, th, dx_px=-6, dy_px=9, color=th.ink)
        else:
            S.note(ax, (p["e"][i], 1.0), chosen, th, dy_px=9, color=th.ink)
        S.limit_line(ax, p["i_p"], th, f"$I_p$\n{p['i_p']:.1f} eV")
        S.limit_line(ax, p["e_max"], th, f"cutoff {p['e_max']:.1f} eV", side="right" if k == 0 else "left")
        if "passband_orders" in p:
            lo, hi = HC_EV_NM / HHG_PASSBAND_NM[1], HC_EV_NM / HHG_PASSBAND_NM[0]
            ax.axvspan(lo, hi, color=th.band, zorder=0, lw=0)
            ax.text((lo + hi) / 2, 0.98, f"{HHG_PASSBAND_NM[0]:.0f}–{HHG_PASSBAND_NM[1]:.0f} nm passband",
                    transform=ax.get_xaxis_transform(), color=th.ink2, fontsize=S.SMALL_PT, ha="center", va="top")
        ax.set_xlim(8.0, 102.0)
        ax.set_ylim(0, 1.58)
        ax.set_yticks([0, 0.5, 1.0])
        ax.set_ylabel("Relative line power")
        ax.set_title(f"({'ab'[k]}) {p['gas'].capitalize()} at {'2' if p['key'] == 'ar' else '4'}×10¹⁴ W/cm²: harmonics "
                     f"{p['orders'][0]} to {p['orders'][-1]}, $γ_K$ = {p['keldysh']:.2f}")
        rows = [("eV", [(e, f"{e}") for e in (20, 40, 60, 80, 100)])]
        if k:
            rows.append(("nm", [(HC_EV_NM / lam, f"{lam:g}") for lam in (100, 60, 40, 30, 20, 15, 13.5)]))
        S.scales(ax, th, *rows)
    return fig


_register(FigureSpec(
    name="sources-hhg-comb-spectrum",
    group=GROUP,
    compute=hhg_comb_compute,
    draw=hhg_comb_draw,
    alt="Two odd-harmonic combs on a photon-energy axis: argon from an 800 nm driver spans harmonics 11 to 33 "
        "(cutoff 53.6 eV) and neon spans 15 to 61 (cutoff 97.3 eV); each comb sits on a flat plateau that rolls off "
        "below the cutoff, with the 25 to 35 nm passband and the selected harmonics 27 and 59 marked.",
    caption="<strong>The comb the engine samples: odd harmonics flat on the plateau, rolling off near the "
            "cutoff.</strong> Both presets are drawn in full-comb mode with their 800 nm driver; the thin line is the "
            "envelope that sets the heights. The passband in (a) keeps harmonics 23 to 31. The two bright lines are "
            "the single harmonics that the presets select with a monochromator. "
            "<em>Model: High-harmonic generation ✅ (🔶 harmonic intensities: line positions and the cutoff are exact, "
            "the relative intensities are an empirical envelope).</em>",
    pages=("sources/hhg.md",),
))


#: Measured single-harmonic HHG average powers the page cites (photon energy eV, W, author, year); the first
#: three are the anchors of the engine's record curve (see the ``measured_power_record`` note), the others are
#: the page's additional 13.5 nm reports.
HHG_RECORDS = (
    (26.5, 12.9e-3, "Klas et al. 2021", "engine anchor"),
    (30.0, 0.144e-3, "Hädrich et al. 2014", "engine anchor"),
    (92.0, 1.0e-6, "Hyogo / RIKEN 2012", "engine anchor"),
    (21.7, 0.83e-3, "Klas et al. 2016", "page"),
    (92.0, 0.43e-6, "KMLabs / JILA 2017", "page"),
    (92.0, 60e-9, "Drs et al. 2024", "page"),
)
HHG_RECORD_END_EV = 92.0


def _record_at(SC, energy_ev: float):
    """The engine's ``measured_power_record`` at one photon energy (helium at 1.5e15 W/cm² keeps every
    harmonic below the cutoff; the record curve depends on the photon energy only)."""
    best = None
    for q in range(5, 301, 2):
        lam = q * HC_EV_NM / energy_ev
        if 450.0 <= lam <= 1600.0 and (best is None or abs(lam - 800.0) < abs(best[1] - 800.0)):
            best = (q, lam)
    q, lam = best
    src = SC.hhg(driver_wavelength_nm=lam, gas="helium", driver_intensity_w_cm2=1.5e15, harmonic=q)
    e = _dq(src)["photon_energy"]
    assert abs(e - energy_ev) < 1e-6 * energy_ev
    return src.derived_quantity("measured_power_record")


def hhg_record_compute(fast: bool):
    huv = native()
    SC = huv.SourceConfig
    energies = np.round(np.arange(12.0, 110.0 + 1e-9, 1.0 if fast else 0.5), 3)
    curve = np.array([(_record_at(SC, e) or np.nan) for e in energies], dtype=float)
    above = energies > HHG_RECORD_END_EV + 0.25
    assert np.all(np.isnan(curve[above])), "no record above 92 eV: the curve is blank there"
    assert np.all(np.isfinite(curve[~above]))
    inter = (energies >= 30.0) & (energies <= HHG_RECORD_END_EV)
    assert np.all(np.diff(curve[inter]) <= 1e-12), "the 30–92 eV interpolation is monotone"
    for e_ev, p_w, _, kind in HHG_RECORDS:
        if kind == "engine anchor":
            r = _record_at(SC, e_ev - 1e-6)  # just below the step
            assert abs(r - p_w) / p_w < 0.02, (e_ev, r, p_w)
    presets = []
    for key, gas, inten, q_pre, p_drv, factory, ratio_page, label in HHG_PRESETS:
        src = SC.hhg(driver_wavelength_nm=HHG_DRIVER_NM, gas=gas, driver_intensity_w_cm2=inten, harmonic=q_pre,
                     driver_average_power_w=p_drv)
        _assert_is_preset(SC, src, factory, label)
        dq = _dq(src)
        assert dq["power_vs_measured_record"] < 1.0, "the presets sit inside the measured records"
        # the page's derived-quantities table and this figure's labels: 0.54 (Ar) and 0.86 (Ne) of the record
        assert abs(dq["power_vs_measured_record"] - ratio_page) < 0.01 * ratio_page, \
            (label, dq["power_vs_measured_record"], ratio_page)
        presets.append(dict(label=label, e=dq["photon_energy"], p=src.average_power_w, ratio=dq["power_vs_measured_record"],
                            record=dq["measured_power_record"], projection=False))
    big = SC.hhg(driver_wavelength_nm=HHG_DRIVER_NM, gas="argon", driver_intensity_w_cm2=2e14, harmonic=27,
                 driver_average_power_w=50.0)
    dq = _dq(big)
    assert dq["power_vs_measured_record"] > 1.0
    presets.append(dict(label="Ar q 27 with a 50 W driver", e=dq["photon_energy"], p=big.average_power_w,
                        ratio=dq["power_vs_measured_record"], record=dq["measured_power_record"], projection=True))
    return {"e": energies, "curve": curve, "presets": presets,
            "records": [dict(e=e, p=p, who=w, kind=k) for e, p, w, k in HHG_RECORDS]}


def hhg_record_draw(d, th: S.Theme):
    fig, ground = S.canvas(394)
    ax = S.place(fig, 54, 56, S.COLUMN_PX - 64, 288)
    S.style_axes(ax, th)
    ax.set_yscale("log")
    e, c = d["e"], d["curve"]
    blue, orange = th.s(1), th.s(2)
    solid = e <= 30.0
    inter = (e >= 30.0) & (e <= HHG_RECORD_END_EV)
    ax.axvspan(HHG_RECORD_END_EV, 116, color=th.band, zorder=0, lw=0)
    ax.step(e[solid], c[solid], where="post", color=blue, linewidth=S.LINE_PT, zorder=3)
    ax.plot(e[inter], c[inter], color=blue, linewidth=S.LINE_PT, linestyle=(0, (3, 2)), dash_capstyle="butt", zorder=3)
    S.note(ax, (62.0, float(np.interp(62.0, e[inter], c[inter]))), "interpolated: no measurement\nbetween 30 and 92 eV", th,
           dx_px=8, dy_px=5)
    ax.text((HHG_RECORD_END_EV + 116) / 2, 3e-2, "no record above\n92 eV: unanchored", color=th.ink2, fontsize=S.SMALL_PT, ha="center", va="top",
            linespacing=1.25)
    beyond = []
    for r in d["records"]:
        S.dot(ax, [r["e"]], [r["p"]], blue, th, zorder=5)
        text = f"{r['who'].replace(' / ', '/')}, {fmt_si(r['p'], 'W')}"
        if r["e"] > 90:
            beyond.append((r["e"], r["p"], text))
        elif r["e"] < 25:
            S.note(ax, (r["e"], r["p"]), text.replace(", ", ",\n"), th, dx_px=-9)
        else:
            S.note(ax, (r["e"], r["p"]), text, th, dx_px=9, dy_px=3 if r["e"] > 28 else 0, va="center")
    S.end_labels(ax, beyond, th, dx_px=9)
    for p in d["presets"]:
        S.dot(ax, [p["e"]], [p["p"]], orange, th, marker="D", filled=not p["projection"], size_px=7.4, zorder=6)
        name = p["label"].split(" (")[0].replace("Ar q 27", "Ar")
        if p["e"] > 90:
            S.note(ax, (p["e"], p["p"]), f"{name}, {fmt_si(p['p'], 'W')}:\n{p['ratio']:.2f} of the record", th, dx_px=-9, dy_px=-1)
        elif p["ratio"] < 1:  # under the interpolated line, which runs on to the right
            S.note(ax, (p["e"], p["p"]), f"{name}, {fmt_si(p['p'], 'W')}:\n{p['ratio']:.2f} of the record", th, dx_px=-9)
        else:
            S.note(ax, (p["e"], p["p"]), f"{name}, {fmt_si(p['p'], 'W')}: {p['ratio']:.2f} × the record", th, dx_px=9)
    ax.set_xlim(10, 116)
    ax.set_ylim(1e-8, 5e-2)
    ax.set_yticks([1e-8, 1e-6, 1e-4, 1e-2], ["10 nW", "1 µW", "100 µW", "10 mW"])
    ax.minorticks_off()
    ax.set_ylabel("Average power in one harmonic")
    S.scales(ax, th, ("eV", [(x, f"{x}") for x in (20, 40, 60, 80, 100)]),
             ("nm", [(HC_EV_NM / lam, f"{lam:g}") for lam in (100, 60, 40, 30, 20, 13.5)]))
    S.key_row(ground, 54, 12, [S.swatch(blue, th), S.swatch(blue, th, "o"), S.swatch(orange, th, "D", size_px=7.4),
                              S.swatch(orange, th, "D", size_px=7.4, filled=False)],
              ["the engine's record curve", "cited measurement", "preset: driver × efficiency", "projection above the record"])
    return fig


_register(FigureSpec(
    name="sources-hhg-record-curve",
    group=GROUP,
    compute=hhg_record_compute,
    draw=hhg_record_draw,
    alt="Log-scale HHG average power versus photon energy: the engine's record curve steps from 12.9 mW below 26.5 eV "
        "to 0.14 mW at 30 eV and is interpolated down to 1 microwatt at 92 eV, with six cited measurements, the two "
        "presets below the curve and a 50 W-driver projection nine times above it.",
    caption="<strong>Both presets sit below what HHG has delivered.</strong> The engine's record curve rests on three "
            "of these measurements. Between 30 and 92 eV it is an interpolation and above 92 eV it ends, so a power "
            "derived there has no anchor. The presets multiply an assumed driver, 3 W for argon and 20 W for neon, by "
            "an efficiency known to an order of magnitude. "
            "<em>Model: High-harmonic generation ✅ (🔶 harmonic intensities: the conversion efficiency is an "
            "order-of-magnitude estimate).</em>",
    pages=("sources/hhg.md",),
))


# ---------------------------------------------------------------------------
# SSMB — coherent power against the bunching factor
# ---------------------------------------------------------------------------

SSMB_TABLE_B = (0.01, 0.05, 0.073, 0.1, 0.146)  # the page's five rows
SSMB_HVM_W, SSMB_TARGET_W = 250.0, 1000.0


def ssmb_compute(fast: bool):
    huv = native()
    SC = huv.SourceConfig
    design = SC.ssmb_euv_13nm5()
    dq = _dq(design)
    p_full, p_inc, lam = dq["power_at_full_bunching"], dq["incoherent_power"], design.wavelength_nm
    b = np.logspace(-3, 0, 60 if fast else 181)
    power = np.array([SC.ssmb(bunching_factor=float(x)).average_power_w for x in b])
    sigma = np.array([SC.ssmb(bunching_factor=float(x)).derived_quantity("microbunch_rms_length") for x in b])
    assert np.allclose(power / b ** 2, p_full, rtol=1e-9), "P = P(b=1)·b² exactly"
    k = 2 * math.pi / lam
    assert np.allclose(sigma[:-1], np.sqrt(2 * np.log(1 / b[:-1])) / k, rtol=1e-9), "σ_z = √(2 ln(1/b)) / k"
    assert abs(power[-1] - p_full) < 1e-6 * p_full and sigma[-1] == 0.0
    table = []
    for x in SSMB_TABLE_B[:-1] + (dq["bunching_factor"],):  # the fifth row is the design point's own b (0.1458 → 1 kW)
        s = SC.ssmb(bunching_factor=x)
        table.append(dict(b=x, p=s.average_power_w, sigma=s.derived_quantity("microbunch_rms_length")))
    assert abs(table[-1]["b"] - 0.146) < 5e-4 and abs(table[-1]["p"] - 1000.0) < 1e-6, "the design b reproduces the 1 kW projection"
    assert abs(SC.ssmb(bunching_factor=0.146).average_power_w - 1000.0) / 1000.0 < 0.01, "b = 0.146 rounds to it"
    assert abs(dq["bunching_for_hvm"] - math.sqrt(SSMB_HVM_W / p_full)) < 1e-9
    return {"b": b, "power": power, "sigma": sigma, "p_full": p_full, "p_inc": p_inc, "lam": lam, "k": k,
            "b_hvm": dq["bunching_for_hvm"], "b_design": dq["bunching_factor"], "table": table,
            "enhancement": dq["coherent_enhancement"]}


def ssmb_draw(d, th: S.Theme):
    """The b² line with the page's five rows on it, and those rows as a table beside it."""
    fig, ground = S.canvas(382)
    ax = S.place(fig, 54, 46, 420, 286)
    S.style_axes(ax, th)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.plot(d["b"], d["power"], color=th.s(1), zorder=3)
    S.limit_line(ax, SSMB_TARGET_W, th, "1 kW, the design projection", axis="y", where=0.01, side="right", va="bottom", gap_px=4)
    S.limit_line(ax, SSMB_HVM_W, th, "250 W, a production source", axis="y", where=0.01, side="right", va="bottom", gap_px=4)
    ax.axhline(d["p_inc"], color=th.s(2), zorder=2)
    S.note(ax, (1.0, d["p_inc"]), f"{d['p_inc']:.2f} W without bunching", th, dy_px=5, dx_px=-2, va="bottom")
    S.note(ax, (0.5, d["p_full"] * 0.25), f"{d['p_full'] / 1e3:.1f} kW × $b^2$", th, dx_px=-10, dy_px=4)
    rows = []
    for row in d["table"]:
        S.dot(ax, [row["b"]], [row["p"]], th.s(1), th, filled=False, zorder=5)
        watts = f"{row['p']:,.0f} W" if row["p"] >= 100 else f"{row['p']:.3g} W"
        rows.append((None, [f"{row['b']:.3g}", watts, f"{row['sigma']:.2f} nm"]))
    ax.set_xlim(1e-3, 1.0)
    ax.set_ylim(1e-2, 1e5)
    ax.set_yticks([1e-2, 1, 1e2, 1e4], ["10 mW", "1 W", "100 W", "10 kW"])
    ax.minorticks_off()
    ax.set_ylabel("Coherent average power into the radiator's central cone")
    ax.set_title("(a) Power grows as the bunching squared")
    S.scales(ax, th, ("$|b|$", [(1e-2, "0.01"), (0.1, "0.1"), (1.0, "1")]),
             ("$σ_z$", [(math.exp(-(d["k"] * s) ** 2 / 2), f"{s} nm" if s == 7 else f"{s}") for s in (7, 6, 5, 4, 2)]))
    S.heading(ground, 522, 18, "(b) What each power takes", th)
    S.table(ground, 34, [(522, "left", "Bunching b"), (668, "right", "Power"), (S.COLUMN_PX, "right", "Microbunch, rms")], rows, th)
    return fig


_register(FigureSpec(
    name="sources-ssmb-bunching",
    group=GROUP,
    compute=ssmb_compute,
    draw=ssmb_draw,
    alt="Log-log coherent power versus bunching factor for the SSMB design point: a b-squared line from 47 kW at "
        "full bunching, crossing 250 W at b 0.073 and 1 kW at b 0.146 (4.2 nm rms microbunches), above a 1.67 W "
        "spontaneous floor, with five points of the line in a table.",
    caption="<strong>Every watt of the SSMB projection is a bunching factor nobody has sustained.</strong> The second "
            "axis turns b into σ<sub>z</sub>, the rms length of the microbunches. The line is the 400 MeV, 1 A design "
            "point with a 100-period radiator chosen by the model. No SSMB experiment has shown bunching at an EUV "
            "harmonic; one-turn microbunching was shown at 1064 nm. "
            "<em>Model: SSMB storage ring 🧪.</em>",
    pages=("sources/ssmb.md",),
))


# ---------------------------------------------------------------------------
# Inverse Compton — collection fraction and red-shift
# ---------------------------------------------------------------------------

ICS_BAND = 0.02  # the Mo/Si 2 % band the page uses


def ics_compute(fast: bool):
    huv = native()
    SC = huv.SourceConfig
    design = SC.ics_compact_euv_13nm5()
    dq = _dq(design)
    gamma = dq["electron_gamma"]
    theta_band, f_band = dq["in_band_half_angle"], dq["in_band_fraction_max"]
    beta = math.sqrt(1 - 1 / gamma ** 2)
    a0 = 0.1  # the design point's laser a0 (the factory default the preset is built from)
    theta = np.logspace(-0.6, 3.2, 60 if fast else 200)  # mrad
    f = np.empty_like(theta)
    bw = np.empty_like(theta)
    for i, t in enumerate(theta):
        s = SC.ics(collection_half_angle_mrad=float(t))
        q = _dq(s)
        f[i], bw[i] = q["collected_fraction"], q["relative_bandwidth"]
        if i == 0:
            assert abs(q["electron_gamma"] - gamma) < 1e-12, "same kinematics as the design point"
    assert np.all(np.diff(f) > 0), "the collected fraction grows monotonically with the half-angle"
    # exact collection fraction of the boosted dipole pattern (the page's closed form)
    u = (np.cos(theta * 1e-3) - beta) / (1 - beta * np.cos(theta * 1e-3))
    f_closed = 3 / 8 * ((1 - u) + (1 - u ** 3) / 3)
    assert np.allclose(f, f_closed, rtol=1e-6), "engine collected_fraction = the exact boosted-dipole fraction"
    one_over_gamma = 1e3 / gamma  # mrad
    f_1g = _dq(SC.ics(collection_half_angle_mrad=one_over_gamma))["collected_fraction"]
    assert abs(f_1g - 0.5) < 0.01, f"half the photons inside 1/γ (γ = {gamma:.2f}): {f_1g}"
    f_design = _dq(SC.ics(collection_half_angle_mrad=theta_band))["collected_fraction"]
    assert abs(f_design - f_band) < 1e-9
    shift = gamma ** 2 * (theta * 1e-3) ** 2 / (1 + a0 ** 2 / 2)
    e_spread = math.sqrt(max(bw[0] ** 2 - shift[0] ** 2, 0.0))  # the 2ΔE/E term the engine adds in quadrature
    assert np.allclose(bw, np.sqrt(shift ** 2 + e_spread ** 2), rtol=1e-6), "quadrature bandwidth model"
    assert abs(shift[np.argmin(abs(theta - theta_band))] - ICS_BAND) < 0.05 * ICS_BAND
    f_legacy = _dq(SC.ics(collection_half_angle_mrad=1.0))["collected_fraction"]
    return {"theta": theta, "f": f, "bw": bw, "shift": shift, "gamma": gamma, "theta_band": theta_band,
            "f_band": f_band, "one_over_gamma": one_over_gamma, "f_1g": f_1g, "f_legacy": f_legacy,
            "e_spread": e_spread, "power_w": design.average_power_w, "gap": dq["hvm_power_gap"]}


def ics_draw(d, th: S.Theme):
    """(a) how much light a cone collects, (b) how far its edge has shifted out of the mirror's band."""
    fig, _ground = S.canvas(314)
    ax, bx = S.place(fig, 54, 46, 316, 218), S.place(fig, 456, 46, 316, 218)
    for a in (ax, bx):
        S.style_axes(a, th)
        a.set_xscale("log")
        a.set_yscale("log")
        a.set_xlim(0.3, 1500)
        a.set_xticks([1, 10, 100, 1000], ["1", "10", "100", "1,000"])
        a.set_yticks([1e-4, 1e-2, 1], ["0.01 %", "1 %", "100 %"])
        a.minorticks_off()
        a.set_xlabel("Collection half-angle $θ_c$ (mrad)")
    ax.plot(d["theta"], d["f"], color=th.s(1), zorder=3)
    for t, f, text in ((1.0, d["f_legacy"], f"1 mrad, the legacy preset: {d['f_legacy'] * 100:.2g} %"),
                       (d["theta_band"], d["f_band"], f"{d['theta_band']:.1f} mrad, the edge\nof the band: {d['f_band'] * 100:.2f} %"),
                       (d["one_over_gamma"], d["f_1g"], f"1/γ = {d['one_over_gamma']:.0f} mrad:\nhalf the photons")):
        S.dot(ax, [t], [f], th.s(1), th, zorder=5)
        S.note(ax, (t, f), text, th, dx_px=11, dy_px=-3 if t < 2 else -1, va="center" if t < 2 else "top")
    ax.set_ylim(1e-5, 1.5)
    ax.set_ylabel("Collected fraction f($θ_c$)")
    ax.set_title(f"(a) Light in the cone, γ = {d['gamma']:.3f}")
    bx.axhspan(1e-5, ICS_BAND, color=th.band, zorder=0, lw=0)
    S.note(bx, (1500, 1e-5), "inside the 2 %\nMo/Si band", th, dx_px=-8, dy_px=8)
    bx.plot(d["theta"], d["bw"], color=th.ink2, linewidth=S.LINE_PT, linestyle=(0, (1.6, 1.6)), dash_capstyle="butt", zorder=3)
    bx.plot(d["theta"], d["shift"], color=th.s(2), zorder=4)
    S.note(bx, (0.3, d["e_spread"]), f"with 2ΔE/E = {d['e_spread'] * 100:.1f} %\nin quadrature", th, dx_px=6, dy_px=-6)
    S.note(bx, (1.6, float(np.interp(1.6, d["theta"], d["shift"]))), "red-shift alone", th, dx_px=9, dy_px=-1)
    S.limit_line(bx, d["theta_band"], th, f"{d['theta_band']:.1f} mrad")
    bx.set_ylim(1e-5, 30)
    bx.set_ylabel("Relative red-shift $γ^2 θ^2$ / (1 + $a_0^2$/2)")
    bx.set_title("(b) Off-axis photons are redder")
    return fig


_register(FigureSpec(
    name="sources-ics-collection",
    group=GROUP,
    compute=ics_compute,
    draw=ics_draw,
    alt="Two log-log panels for the 13.5 nm inverse-Compton design point at gamma 4.378: the collected photon "
        "fraction rises from 0.003 percent at 1 mrad to 2.8 percent at the 32.4 mrad band edge and half at 1 over "
        "gamma; the off-axis red-shift crosses the 2 percent Mo/Si band at the same 32.4 mrad.",
    caption="<strong>Only 2.8 % of the scattered photons are usable.</strong> A wider cone collects more light (a), "
            "but photons farther from the axis are redder, and past 32.4 mrad they leave the 2 % band of the mirrors "
            "(b). The dotted line adds the electrons' energy spread in quadrature, an approximation. The curves hold "
            "for 1.73 MeV electrons meeting a 1030 nm laser head-on. "
            "<em>Model: Inverse Compton scattering 🧪 (✅ exact kinematics; 🔶 quadrature bandwidth).</em>",
    pages=("sources/inverse-compton.md",),
))


# ---------------------------------------------------------------------------
# NOON — the exposure-time ladder and the honesty split
# ---------------------------------------------------------------------------

NOON_RATES = (1e6, 1e9)  # pairs/s: the SPDC-class default and a 1000× brighter hypothetical
#: (derived-quantity key, σ_E label, bound?) in the order the page lists them
NOON_SCENARIOS = (
    ("exposure_time_claims_optimistic", "largest disputed claim, σ_E = 10⁻¹⁷ cm²", False),
    ("exposure_time_claims_pessimistic", "smallest early claim, σ_E = 10⁻²¹ cm²", False),
    ("exposure_time_bound", "loosest independent upper bound, σ_E = 10⁻²³ cm² (default)", True),
    ("exposure_time_bound_tight", "tightest independent upper bound, σ_E = 10⁻²⁵ cm²", True),
)
#: Age of the Universe in seconds as the quantum page cites it (reference [35] there).
AGE_OF_UNIVERSE_S = 4.4e17
YEAR_S = 365.25 * 86400.0


def noon_ladder_compute(fast: bool):
    huv = native()
    SC = huv.SourceConfig
    rows = []
    for rate in NOON_RATES:
        src = SC.entangled_noon(pair_rate_hz=rate)
        dq = _dq(src)
        rows.append({"rate": rate, "times": [dq[key] for key, _, _ in NOON_SCENARIOS],
                     "photon_power": dq["photon_power"]})
    t6, t9 = np.array(rows[0]["times"]), np.array(rows[1]["times"])
    assert np.allclose(t9 * (NOON_RATES[1] / NOON_RATES[0]), t6, rtol=1e-9), "times scale inversely with the pair rate"
    assert np.all(np.diff(t6) > 0), "scenarios ordered from the optimistic claim to the tightest bound"
    dq = _dq(SC.entangled_noon())
    t_classical = dq["classical_photons_30mj"] / dq["hvm_wafer_photon_rate"]  # 1 cm² at HVM wafer power
    assert 0.01 < t_classical < 0.1
    assert t6[2] >= 1e16 and t6[3] >= AGE_OF_UNIVERSE_S, "the default bounds exceed 10¹⁶ s and the age of the Universe"
    assert YEAR_S / 12 < t9[0] < YEAR_S, "the caption's best case: months"
    return {"rows": rows, "t_classical": t_classical, "hvm_rate": dq["hvm_wafer_photon_rate"],
            "classical_photons": dq["classical_photons_30mj"], "ceiling": dq["entangled_flux_ceiling"]}


def noon_ladder_draw(d, th: S.Theme):
    """One row per cross-section on a time axis from a millisecond to beyond the age of the Universe."""
    row, top, names_w, values_w = 50, 78, 196, 178
    h = row * len(NOON_SCENARIOS)
    fig, ground = S.canvas(top + h + 26)
    ax = S.place(fig, names_w, top, S.COLUMN_PX - names_w - values_w, h)
    S.style_axes(ax, th, grid="x")
    ax.spines["left"].set_visible(False)
    ax.set_xscale("log")
    ax.set_xlim(8e-3, 3e19)
    ax.set_ylim(h, 0)
    ax.set_yticks([])
    ax.set_xticks([1, 3600.0, YEAR_S, 1e3 * YEAR_S, 1e6 * YEAR_S, 1e9 * YEAR_S], ["1 s", "1 h", "1 yr", "10³ yr", "10⁶ yr", "10⁹ yr"])
    ax.minorticks_off()
    S.limit_line(ax, d["t_classical"], th)
    S.limit_line(ax, AGE_OF_UNIVERSE_S, th)
    ground.text(names_w, top - 28, f"classical exposure:\n{d['t_classical'] * 1e3:.0f} ms per cm²", fontsize=S.SMALL_PT, color=th.ink2, va="center",
                linespacing=1.25)
    S.note(ax, (AGE_OF_UNIVERSE_S, 0), "age of the\nUniverse", th, dy_px=12)
    columns = (S.COLUMN_PX - 88, S.COLUMN_PX)
    for x, rate in zip(columns, ("10⁶ pairs/s", "10⁹ pairs/s")):
        ground.text(x, top - 10, rate, fontsize=S.SMALL_PT, color=th.ink2, ha="right")

    def years(t: float) -> str:
        y = t / YEAR_S
        return S.sci(y, 2) if y >= 1e4 else f"{y:,.0f}" if y >= 1 else f"{y:.2f}"

    for i, (_key, label, is_bound) in enumerate(NOON_SCENARIOS):
        y = i * row
        name, sigma = label.split(", ")
        ground.plot([0, S.COLUMN_PX], [top + y] * 2, color=th.grid, linewidth=S.HAIR_PT, solid_capstyle="butt")
        ground.text(0, top + y + 20, name.replace("independent upper bound", "independent bound"), fontsize=S.SMALL_PT, color=th.ink)
        ground.text(0, top + y + 37, sigma.replace("σ_E", "$σ_E$ ≤" if is_bound else "$σ_E$ =").replace(" = ", " ", 1) if is_bound
                    else sigma.replace("σ_E", "$σ_E$"), fontsize=S.SMALL_PT, color=th.ink2)
        for j, r in enumerate(d["rows"]):
            t, colour, yy = r["times"][i], th.s(1 + j), y + 16 + 18 * j
            if is_bound:  # an upper bound on the cross-section is a lower bound on the time
                ax.annotate("", (t, yy), xytext=(24 * S.PX, 0), textcoords="offset points",
                            arrowprops=dict(arrowstyle="<|-", color=colour, lw=S.LINE_PT, shrinkA=0, shrinkB=0, mutation_scale=8))
            S.dot(ax, [t], [yy], colour, th, filled=is_bound, zorder=4)
            ground.text(columns[j], top + y + row / 2 + 4.5, f"{'≥ ' if is_bound else ''}{years(t)} yr", fontsize=S.SMALL_PT, color=th.ink, ha="right")
    S.key_row(ground, 0, 12, [S.swatch(th.s(1), th, "o"), S.swatch(th.s(2), th, "o"), S.swatch(th.ink2, th, "o", filled=False)],
              ["10⁶ pairs/s (SPDC class, the default)", "10⁹ pairs/s (hypothetical)", "open: rests on a disputed claim"])
    return fig


_register(FigureSpec(
    name="sources-noon-exposure-ladder",
    group=GROUP,
    compute=noon_ladder_compute,
    draw=noon_ladder_draw,
    alt="Marks on a log time axis for clearing 1 cm² with entangled pairs under four cross-section scenarios at 10⁶ and 10⁹ pairs/s: 320 years for the largest disputed claim, at least 10¹⁶ s for the independent bound and beyond the age of the Universe for the tightest, against 45 ms classically.",
    caption="<strong>Exposure time from the pair rate: months at best, longer than the age of the Universe at "
            "worst.</strong> The best case needs a hypothetical pair rate and a disputed cross-section. Upper bounds "
            "on the cross-section are lower bounds on the time (arrows). The times are for 1 cm², with an assumed 10 "
            "% of molecules reacting; the classical exposure is 30 mJ/cm² at 0.67 W. "
            "<em>Model: Entangled-photon (NOON) source 🧪.</em>",
    pages=("sources/entangled-photon.md", "future/quantum-and-exotic.md"),
))


NOON_PITCH_NM, NOON_NA, NOON_SIGMA, NOON_LAM = 100.0, 0.75, 0.5, 157.63


def noon_split_compute(fast: bool):
    huv = native()
    SC = huv.SourceConfig
    src = SC.f2_laser(NOON_SIGMA)
    assert abs(src.wavelength_nm - NOON_LAM) < 1e-9
    optics = huv.OpticsConfig(numerical_aperture=NOON_NA)
    mask = huv.MaskConfig.line_space(NOON_PITCH_NM / 2, NOON_PITCH_NM)
    grid = mask.commensurate_grid(128, 1.5)
    eng = huv.SimulationEngine(src, optics, mask, grid=grid, max_kernels=64)
    classical = eng.compute_aerial_image()
    cl = np.asarray(classical.intensity)
    sq = huv.n_photon_absorption_image(cl, 2)
    res = eng.compute_noon_ideal_image(2, 1.0)
    noon = np.asarray(res.noon_limit.intensity)
    assert np.allclose(np.asarray(res.classical.intensity), cl, atol=1e-9), "the NOON call images the same classical case"
    assert np.allclose(np.asarray(res.n_photon_absorption.intensity), sq, atol=1e-9), "I² = n_photon_absorption_image"
    cutoff_pitch = NOON_LAM / (NOON_NA * (1 + NOON_SIGMA))
    assert cutoff_pitch > NOON_PITCH_NM, "the classical optics does not pass the ±1 orders of this pitch"
    assert classical.image_contrast() < 1e-9 and S.__name__ and np.ptp(sq) < 1e-9, "classical and I² images are flat"
    c_noon = res.noon_limit.image_contrast()
    assert c_noon > 0.5, c_noon
    x = np.asarray(classical.x_nm)
    row_n = noon[noon.shape[0] // 2]
    # the NOON-limit image's dominant period is the mask period (not λ/2 fringes of some other pitch)
    spec = np.abs(np.fft.rfft(row_n - row_n.mean()))
    freqs = np.fft.rfftfreq(row_n.size, d=float(x[1] - x[0]))
    assert abs(1 / freqs[spec.argmax()] - NOON_PITCH_NM) < 1e-6, 1 / freqs[spec.argmax()]
    return {"x": x, "cl": cl[cl.shape[0] // 2], "sq": sq[sq.shape[0] // 2], "noon": row_n,
            "img_cl": cl[::4], "img_sq": sq[::4], "img_noon": noon[::4],
            "c_cl": classical.image_contrast(), "c_sq": float(np.ptp(sq) / (sq.max() + sq.min()) if sq.max() + sq.min() > 0 else 0.0),
            "c_noon": c_noon, "cutoff_pitch": cutoff_pitch, "lam_eff": res.effective_wavelength_nm,
            "r_cl": res.classical_resolution_nm, "r_noon": res.noon_limit_resolution_nm, "status": res.status,
            "pixel": float(x[1] - x[0])}


def noon_split_draw(d, th: S.Theme):
    """The three images over one chart of their centre rows."""
    fig, ground = S.canvas(354)
    x = d["x"]
    panels = (("(a) Classical image I", d["img_cl"], d["cl"], d["c_cl"], "I"),
              ("(b) Its square, I²", d["img_sq"], d["sq"], d["c_sq"], "I²"),
              (f"(c) NOON limit, λ/2 = {d['lam_eff']:.1f} nm", d["img_noon"], d["noon"], d["c_noon"], "NOON limit"))
    vmax = max(float(np.max(p[1])) for p in panels)
    w = (S.COLUMN_PX - 2 * 24) / 3
    cx = S.place(fig, 34, 184, S.COLUMN_PX - 34 - 78, 126)
    S.style_axes(cx, th)
    ends = []
    for k, (title, img, row, contrast, name) in enumerate(panels):
        ax = S.place(fig, k * (w + 24), 26, w, 88)
        ax.imshow(img, extent=[x[0], x[-1], 0, img.shape[0]], aspect="auto", cmap=S.field_cmap(), vmin=0, vmax=vmax,
                  interpolation="bilinear")
        S.image_axes(ax, th)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(title)
        ground.text(k * (w + 24), 132, f"contrast {contrast:.2f}", fontsize=S.SMALL_PT, color=th.ink2)
        cx.plot(x, row, color=th.s(1 + k), zorder=3)
        ends.append((x[-1], row[-1], name))
    S.end_labels(cx, ends, th)
    cx.set_xlim(x[0], x[-1])
    cx.set_ylim(0, 0.62)
    cx.set_yticks([0, 0.2, 0.4, 0.6])
    cx.set_xlabel("x (nm)")
    cx.set_ylabel("Exposure along the centre row (clear field = 1)")
    return fig


_register(FigureSpec(
    name="sources-noon-honesty-split",
    group=GROUP,
    compute=noon_split_compute,
    draw=noon_split_draw,
    alt="Three image panels of a 100 nm pitch grating at 157.63 nm, NA 0.75, sigma 0.5: the classical image and its "
        "square are flat at zero contrast because the pitch lies below the 140 nm cutoff, while the ideal NOON limit "
        "imaged at 78.8 nm resolves the grating.",
    caption="<strong>Three exposures the engine keeps apart.</strong> A 100 nm pitch lies below the 140 nm cutoff "
            "here (F₂, NA 0.75, σ 0.5): the classical image is flat, and squaring it, as classical two-photon "
            "absorption does, sharpens nothing. Only the idealized NOON limit, the same system at λ/2, prints the "
            "pitch, and it presumes a state preparation and a resist that do not exist. "
            "<em>Model: Entangled-photon (NOON) source 🧪 · Quantum lithography (N-photon / N00N) 🧪.</em>",
    pages=("sources/entangled-photon.md",),
))


# ---------------------------------------------------------------------------
# Plasma soft-X-ray lasers — lines and coherence length
# ---------------------------------------------------------------------------

SXRL_SCHEMES = (("ar_46nm9", "Ne-like Ar"), ("mo_18nm9", "Ni-like Mo"), ("ag_13nm9", "Ni-like Ag"), ("cd_13nm2", "Ni-like Cd"))
SXRL_REL_LINEWIDTH_ASSUMED = 1e-4


def sxrl_compute(fast: bool):
    huv = native()
    SC = huv.SourceConfig
    lines = []
    rel_grid = np.logspace(-6, -2, 17 if fast else 41)
    for scheme, label in SXRL_SCHEMES:
        src = SC.sxrl(scheme)
        dq = _dq(src)
        lam = src.wavelength_nm
        assert abs(dq["interference_min_half_pitch_nm"] - lam / 4) < 1e-9, "λ/4 two-beam limit"
        assert abs(src.bandwidth_pm - SXRL_REL_LINEWIDTH_ASSUMED * lam * 1e3) < 1e-9
        lc = np.array([SC.sxrl(scheme, rel_linewidth=float(r)).derived_quantity("coherence_length_um") for r in rel_grid])
        assert np.allclose(lc * rel_grid, lam * 1e-3, rtol=1e-9), "l_c = λ / (Δλ/λ)"
        sp = np.array(src.spectrum())
        assert abs(sp[sp[:, 1].argmax(), 0] - lam) < 1e-9
        lines.append(dict(scheme=scheme, label=label, lam=lam, power=src.average_power_w, e_ev=dq["photon_energy_ev"],
                          lc_preset=dq["coherence_length_um"], quarter=lam / 4, lc=lc, mode_count=dq["coherent_mode_count"]))
    # the Mo/Si multilayer band, computed from the materials module (not typed)
    mirror = huv.MultilayerMirror.mo_si(40, 6.9, 0.4)
    lam_grid = np.linspace(12.0, 15.5, 141 if fast else 701)
    refl = np.asarray(mirror.reflectance_curve(lam_grid.tolist()))
    peak_lam, peak_r = mirror.peak(12.5, 14.5)
    fwhm = mirror.bandwidth_fwhm_nm(12.5, 14.5)
    half = refl >= peak_r / 2
    band = (float(lam_grid[half].min()), float(lam_grid[half].max()))
    assert abs((band[1] - band[0]) - fwhm) < 2 * (lam_grid[1] - lam_grid[0]), (band, fwhm)
    lam_by = {l["scheme"]: l["lam"] for l in lines}
    assert band[0] < lam_by["cd_13nm2"] < band[1], "Cd 13.2 nm lies inside the Mo/Si reflectance FWHM"
    assert lam_by["ag_13nm9"] > band[1], "Ag 13.9 nm lies just outside it"
    # HHG neon comb lines as faint ticks (the other table-top route)
    comb = SC.hhg(driver_wavelength_nm=HHG_DRIVER_NM, gas="neon", driver_intensity_w_cm2=4e14, harmonic=59, full_comb=True)
    _, e_q, _ = _comb_lines(comb)
    return {"lines": lines, "rel": rel_grid, "band": band, "peak": (peak_lam, peak_r), "fwhm": fwhm,
            "mirror_lam": lam_grid, "mirror_r": refl, "hhg_lam": HC_EV_NM / e_q}


def sxrl_draw(d, th: S.Theme):
    """(a) the four lines and the mirror's band, (b) coherence length against linewidth, and the lines' numbers."""
    fig, ground = S.canvas(446)
    ax, bx = S.place(fig, 48, 46, 396, 210), S.place(fig, 530, 46, S.COLUMN_PX - 530 - 32, 210)
    S.style_axes(ax, th)
    ax.set_yscale("log")
    ax.axvspan(*d["band"], color=S.mix(th.surface, th.ink2, 0.25), zorder=0, lw=0)
    S.note(ax, (d["band"][1], 2.4e-3), f"Mo/Si mirror: {d['peak'][1] * 100:.0f} % at {d['peak'][0]:.2f} nm,\n{d['fwhm']:.2f} nm wide", th, dx_px=7, va="top")
    ticks = [lam for lam in d["hhg_lam"] if 10 <= lam <= 50]
    ax.vlines(ticks, 3e-7, 4.4e-7, color=th.muted, linewidth=S.HAIR_PT, zorder=1)
    S.note(ax, (31.5, 4.4e-7), "neon harmonics", th, dy_px=4)
    S.style_axes(bx, th)
    bx.set_xscale("log")
    bx.set_yscale("log")
    rows, near, ends = [], [], []
    for k, line in enumerate(d["lines"]):
        colour, short = th.s(1 + k), line["label"].split()[-1]
        ax.vlines(line["lam"], 3e-7, line["power"], color=colour, linewidth=S.LINE_PT, zorder=3)
        S.dot(ax, [line["lam"]], [line["power"]], colour, th, zorder=4)
        near.append((line["lam"], line["power"], short))
        bx.plot(d["rel"], line["lc"], color=colour, zorder=3)
        S.dot(bx, [SXRL_REL_LINEWIDTH_ASSUMED], [line["lc_preset"]], colour, th, filled=False, zorder=5)
        bx.plot([d["rel"][0], d["rel"][-1]], [line["quarter"] * 1e-3] * 2, color=colour, linewidth=S.HAIR_PT * 1.3, zorder=2)
        ends.append((d["rel"][-1], line["lc"][-1], short))
        rows.append(({"color": colour}, [f"{line['label']}", f"{line['lam']:.1f} nm", fmt_si(line["power"], "W"),
                                         f"{line['lc_preset']:.0f} µm", f"{line['quarter']:.1f} nm"]))
    S.end_labels(ax, near, th)
    ax.set_xlim(10, 50)
    ax.set_ylim(3e-7, 3e-3)
    ax.set_yticks([1e-6, 1e-5, 1e-4, 1e-3], ["1 µW", "10 µW", "100 µW", "1 mW"])
    ax.minorticks_off()
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Average power, as reported")
    ax.set_title("(a) Four fixed lines and one mirror")
    S.end_labels(bx, ends, th)
    S.note(bx, (d["rel"][0], d["lines"][0]["quarter"] * 1e-3), "half-pitch limit λ/4", th, dx_px=2, dy_px=5)
    S.note(bx, (SXRL_REL_LINEWIDTH_ASSUMED, d["lines"][0]["lc_preset"]), "assumed\nlinewidth", th, dx_px=8, dy_px=6)
    bx.set_xlim(d["rel"][0], d["rel"][-1])
    bx.set_ylim(1e-3, 1e5)
    bx.set_xticks([1e-6, 1e-4, 1e-2], ["10⁻⁶", "10⁻⁴", "10⁻²"])
    bx.set_yticks([1e-3, 1, 1e3], ["1 nm", "1 µm", "1 mm"])
    bx.minorticks_off()
    bx.set_xlabel("Relative linewidth Δλ/λ")
    bx.set_ylabel("Coherence length λ²/Δλ")
    bx.set_title("(b) Coherence length")
    S.table(ground, 316, [(0, "left", "Laser"), (270, "right", "Wavelength"), (420, "right", "Power"),
                          (600, "right", "Coherence length"), (S.COLUMN_PX, "right", "Half-pitch limit λ/4")], rows, th)
    return fig


_register(FigureSpec(
    name="sources-sxrl-lines",
    group=GROUP,
    compute=sxrl_compute,
    draw=sxrl_draw,
    alt="Left, the four soft-X-ray laser presets as stems at 46.9, 18.9, 13.9 and 13.2 nm with reported powers from 1 µW to 0.16 mW and the computed Mo/Si reflectance band near 13.48 nm; right, coherence length against relative linewidth with the assumed 10⁻⁴ marked and the λ/4 limit.",
    caption="<strong>Fixed lines, assumed widths.</strong> (a) The lasing wavelengths are atomic transitions "
            "(<code>sxrl(scheme).wavelength_nm</code>), the stems the reported average powers, the band a 40-bilayer "
            "Mo/Si mirror's computed reflectance FWHM: Cd 13.2 nm falls inside, Ag 13.9 nm just outside. The ticks are "
            "neon harmonics, the other table-top route. (b) "
            "<code>coherence_length_um</code> = λ²/Δλ, with the presets' assumed 10⁻⁴ linewidth open and the λ/4 "
            "two-beam limit exact. <em>Model: Plasma soft-X-ray laser ✅ (🔶 assumed splits, no gain: powers reproduce "
            "reports, linewidth and durations assumed) · EUV/BEUV multilayer mirrors ✅.</em>",
    pages=("sources/soft-xray-laser.md",),
    extra={"model_rows": {"Plasma soft-X-ray laser": "Plasma soft-X-ray laser (Ne-like Ar 46.9, Ni-like Ag 13.9 / Cd 13.2 / Mo 18.9 nm)"}},
))


# ---------------------------------------------------------------------------
# Smith–Purcell — angular tuning and the evanescent reach
# ---------------------------------------------------------------------------

SP_ENERGIES_KEV = (30.0, 100.0)
SP_VDW_PERIOD_NM = 0.335  # graphite interlayer spacing, the page's second row


def sp_compute(fast: bool):
    huv = native()
    SC = huv.SourceConfig
    preset = SC.smith_purcell()
    dq = _dq(preset)
    period = (dq["tuning_max_wavelength_nm"] - dq["tuning_min_wavelength_nm"]) / 2  # (a/m)(1/β+1) − (a/m)(1/β−1) = 2a/m
    assert abs(period * (1 / dq["electron_beta"]) - (dq["tuning_max_wavelength_nm"] + dq["tuning_min_wavelength_nm"]) / 2) < 1e-9
    assert abs(preset.wavelength_nm - 13.5) < 1e-9
    theta = np.linspace(0.5, 179.5, 61 if fast else 359)  # the engine's open interval (0, 180)°
    curves = []
    for t_kev in SP_ENERGIES_KEV:
        lam = np.array([SC.smith_purcell(electron_energy_kev=t_kev, observation_angle_deg=float(a), grating_period_nm=period).wavelength_nm
                        for a in theta])
        s90 = SC.smith_purcell(electron_energy_kev=t_kev, observation_angle_deg=90.0, grating_period_nm=period)
        q = _dq(s90)
        beta = q["electron_beta"]
        assert np.allclose(lam, period * (1 / beta - np.cos(np.radians(theta))), rtol=1e-9), "λ = (a/m)(1/β − cos θ)"
        assert abs(period * (1 / beta - 1) - q["tuning_min_wavelength_nm"]) < 1e-9, "tuning range = (a/m)(1/β ∓ 1)"
        assert abs(period * (1 / beta + 1) - q["tuning_max_wavelength_nm"]) < 1e-9
        assert lam.min() > q["tuning_min_wavelength_nm"] and lam.max() < q["tuning_max_wavelength_nm"]
        curves.append(dict(t_kev=t_kev, beta=beta, lam=lam, lam90=s90.wavelength_nm, h_int=q["interaction_height_nm"],
                           slope=q["tuning_slope_nm_per_deg"]))
    assert abs(curves[0]["lam90"] - 13.5) < 1e-6
    h = np.linspace(0.0, 5.0, 51 if fast else 251)
    reach = []
    for label, kw in (("13.5 nm from 30 keV (a = 4.43 nm)", {}), (f"1.02 nm from 30 keV (a = {SP_VDW_PERIOD_NM} nm, vdW crystal)", {"grating_period_nm": SP_VDW_PERIOD_NM})):
        base = SC.smith_purcell(**kw)
        h_int = _dq(base)["interaction_height_nm"]
        fac = np.array([_dq(SC.smith_purcell(impact_height_nm=float(x), **kw))["evanescent_coupling_factor"] for x in h])
        assert np.allclose(fac, np.exp(-h / h_int), rtol=1e-9), "exp(−h/h_int)"
        reach.append(dict(label=label, lam=base.wavelength_nm, h_int=h_int, fac=fac, at5=float(np.exp(-5.0 / h_int))))
    assert 1e-6 < reach[0]["at5"] < 2e-6, reach[0]["at5"]
    return {"theta": theta, "curves": curves, "period": period, "h": h, "reach": reach,
            "power_w": preset.average_power_w, "gap": dq["hvm_power_gap"]}


def sp_draw(d, th: S.Theme):
    """(a) wavelength against angle, (b) what is left of the coupling above the grating."""
    fig, _ground = S.canvas(306)
    ax, bx = S.place(fig, 34, 46, 336, 212), S.place(fig, 456, 46, 316, 212)
    S.style_axes(ax, th)
    for k, c in enumerate(d["curves"]):
        ax.plot(d["theta"], c["lam"], color=th.s(1 + k), zorder=3)
        S.dot(ax, [90.0], [c["lam90"]], th.s(1 + k), th, zorder=5)
        S.note(ax, (176.0, float(c["lam"][-1])), f"{c['t_kev']:.0f} keV, β = {c['beta']:.3f}", th, dy_px=6, ha="right")
    S.limit_line(ax, 90.0, th, "design angle")
    c0 = d["curves"][0]
    S.note(ax, (90.0, c0["lam90"]), f"{c0['lam90']:.1f} nm,\n{c0['slope']:.3f} nm per degree", th, dx_px=-9, dy_px=5)
    ax.set_xlim(0, 180)
    ax.set_xticks([0, 45, 90, 135, 180], ["0°", "45°", "90°", "135°", "180°"])
    ax.set_ylim(0, 22)
    ax.set_yticks([0, 5, 10, 15, 20])
    ax.set_xlabel("Observation angle θ from the beam")
    ax.set_ylabel("Emitted wavelength (nm)")
    ax.set_title(f"(a) Tuning by angle, period {d['period']:.3f} nm")
    S.style_axes(bx, th)
    bx.set_yscale("log")
    for k, r in enumerate(d["reach"]):
        bx.plot(d["h"], r["fac"], color=th.s(1 + k), zorder=3)
    r0, r1 = d["reach"]
    S.dot(bx, [5.0], [r0["at5"]], th.s(1), th, zorder=5)
    S.note(bx, (5.0, r0["at5"]), f"{r0['lam']:.1f} nm light, $h_{{int}}$ = {r0['h_int']:.3f} nm:\n{_times(r0['at5'])} at 5 nm", th, dx_px=-4, dy_px=-10)
    S.note(bx, (2.6, float(np.interp(2.6, d["h"], r1["fac"]))), f"{r1['lam']:.2f} nm light from a\ncrystal, $h_{{int}}$ = {r1['h_int']:.3f} nm", th, dx_px=-10, dy_px=-6)
    bx.set_xlim(0, 5)
    bx.set_ylim(1e-80, 1e3)
    bx.set_yticks([1, 1e-20, 1e-40, 1e-60, 1e-80])
    bx.set_xlabel("Height h of the beam above the structure (nm)")
    bx.set_ylabel("Coupling exp(−h / $h_{int}$)")
    bx.set_title("(b) The field reaches under a nanometre")
    return fig


_register(FigureSpec(
    name="sources-smith-purcell-tuning",
    group=GROUP,
    compute=sp_compute,
    draw=sp_draw,
    alt="Left, Smith–Purcell wavelength against observation angle for a 4.43 nm period at 30 and 100 keV, 13.5 nm at the 90° design point; right, the evanescent coupling exp(−h/h_int) falling to about 10⁻⁶ at 5 nm for the preset's 0.37 nm reach and far faster for a 0.028 nm reach.",
    caption="<strong>The kinematics are exact; the reach is the problem.</strong> (a) One grating, its period derived "
            "for 13.5 nm at 90° from 30 keV electrons, is tuned by angle and electron energy: 100 keV gives 8.1 nm. "
            "(b) The field that couples to it fades within a fraction of a nanometre, so a beam 5 nm above the "
            "grating loses a factor of about a million. "
            "<em>Model: Smith–Purcell free-electron grating 🧪 (✅ kinematics; the sub-nW power estimate with its "
            "assumed coupling is not drawn).</em>",
    pages=("sources/smith-purcell.md",),
))


# ---------------------------------------------------------------------------
# X-ray tube and betatron, and tube LIGA
# ---------------------------------------------------------------------------

TUBE_ANODES = ("W", "Mo", "Cu", "Rh")
TUBE_DISTANCE_MM = 100.0
BE_WINDOWS_UM = (100.0, 250.0, 500.0)


def _line_groups(e, flux):
    """Index groups of bins that stand above the continuum (characteristic lines)."""
    logf = np.log(np.maximum(flux, 1e-300))
    base = np.array([np.median(logf[max(0, i - 6): i + 7]) for i in range(len(logf))])
    peaks = np.where(logf - base > math.log(2.5))[0]
    groups, cur = [], []
    for i in peaks:
        if cur and i - cur[-1] > 2:
            groups.append(cur)
            cur = []
        cur.append(int(i))
    if cur:
        groups.append(cur)
    return groups


def tube_compute(fast: bool):
    huv = native()
    SC = huv.SourceConfig
    n_bins = 200 if fast else 600
    tubes = []
    for anode in TUBE_ANODES:
        src = SC.xray_tube(anode)
        dq = _dq(src)
        fd = np.array(src.spectral_flux_density(TUBE_DISTANCE_MM, n_bins))
        e, flux = fd[:, 0], fd[:, 1]
        e0 = HC_EV_NM / dq["duane_hunt_min_wavelength_nm"] / 1e3  # kVp in keV
        assert np.all(e <= e0 + 1e-9), "no photon above the Duane–Hunt limit"
        assert flux[e > 0.98 * e0].max() < 0.01 * flux.max(), "the continuum vanishes at the Duane–Hunt limit"
        groups = _line_groups(e, flux)
        u_k = dq["k_shell_overvoltage"]
        e_k = e0 / u_k
        if u_k > 1:
            assert any(e[g[0]] > 0.7 * e_k for g in groups), f"{anode}: K lines excited (U = {u_k:.2f})"
            series = "K lines"
        else:
            assert not any(e[g[0]] > 0.7 * e_k for g in groups), f"{anode}: no K lines below the K edge (U = {u_k:.2f})"
            series = "L lines"
        tubes.append(dict(anode=anode, e=e, flux=flux, e0=e0, kvp=e0, line_groups=groups, series=series, u_k=u_k,
                          e_k=e_k, power=src.average_power_w, mean_kev=dq["mean_photon_energy_kev"],
                          line_fraction=dq["characteristic_photon_fraction"], label=repr(src)))
    # Be-window transmission from the engine: the filtered spectrum over the unfiltered one, same bins
    w_src = SC.xray_tube("W")
    bare = np.array(SC.xray_tube("W", be_window_um=0.0).spectral_flux_density(TUBE_DISTANCE_MM, n_bins))
    windows = []
    for t_um in BE_WINDOWS_UM:
        fd = np.array(SC.xray_tube("W", be_window_um=t_um).spectral_flux_density(TUBE_DISTANCE_MM, n_bins))
        assert np.allclose(fd[:, 0], bare[:, 0])
        t = fd[:, 1] / np.maximum(bare[:, 1], 1e-300)
        cont = np.array([i for i in range(len(t)) if not any(i in g for g in _line_groups(bare[:, 0], bare[:, 1]))])
        tc = t[cont]
        assert np.all(np.diff(tc) >= -1e-9) and tc.max() <= 1 + 1e-9, "Be transmission rises monotonically with energy"
        windows.append(dict(t_um=t_um, e=fd[:, 0], t=t, cont=cont))
    t250 = windows[[w["t_um"] for w in windows].index(250.0)]
    e_half = float(np.interp(0.5, t250["t"][t250["cont"]], t250["e"][t250["cont"]]))
    return {"tubes": tubes, "windows": windows, "e_half_250": e_half, "distance_mm": TUBE_DISTANCE_MM,
            "preset_repr": repr(w_src)}


def _times(value: float) -> str:
    """A small factor in words for a chart: 1.5e-6 → "× 1.5×10⁻⁶"."""
    exp = math.floor(math.log10(value))
    return f"× {value / 10 ** exp:.1f}×10{str(exp).translate(str.maketrans('-0123456789', '⁻⁰¹²³⁴⁵⁶⁷⁸⁹'))}"


def tube_draw(d, th: S.Theme):
    """(a) the four spectra, their numbers in a table, and (b) the window that shapes their soft end."""
    fig, ground = S.canvas(528)
    ax = S.place(fig, 34, 46, S.COLUMN_PX - 44, 250)
    S.style_axes(ax, th)
    ax.set_yscale("log")
    rows = []
    for k, t in enumerate(d["tubes"]):
        colour = th.s(1 + k)
        ax.plot(t["e"], t["flux"], color=colour, linewidth=S.LINE_PT * 0.85, zorder=3)
        rows.append(({"color": colour}, [f"{t['anode']}, {t['kvp']:.0f} kV", t["series"], f"{t['mean_kev']:.1f} keV", fmt_si(t["power"], "W")]))
        if t["line_groups"]:
            g = max(t["line_groups"], key=lambda g: t["flux"][g].max())
            i = g[int(np.argmax(t["flux"][g]))]
            # Cu K (8 keV) sits beside W L and Rh K beside Mo K: those two labels go to the side of their line
            dx, dy, va = {"Cu": (-6, -2, "center"), "W": (7, -4, "center"), "Rh": (7, -2, "center")}.get(t["anode"], (0, 5, "bottom"))
            S.note(ax, (t["e"][i], t["flux"][i]), f"{t['anode']} {t['series'][0]}", th, dx_px=dx, dy_px=dy, va=va, color=th.ink)
    for kvp in sorted({t["kvp"] for t in d["tubes"]}):  # the end of each spectrum is its tube voltage
        S.note(ax, (kvp, 1e5), f"{kvp:.0f} keV", th, dx_px=7, dy_px=8)
    ax.set_xlim(0, 64)
    ax.set_ylim(1e5, 2e11)
    ax.set_yticks([1e5, 1e7, 1e9, 1e11])
    ax.set_xlabel("Photon energy (keV)")
    ax.set_ylabel(f"Flux density at {d['distance_mm']:.0f} mm (photons s⁻¹ mm⁻² keV⁻¹)")
    ax.set_title("(a) Bremsstrahlung and characteristic lines behind 250 µm of beryllium")
    S.table(ground, 372, [(0, "left", "Anode and voltage"), (218, "right", "Lines"), (318, "right", "Mean energy"), (418, "right", "Into 4π")],
            rows, th, right=418)
    bx = S.place(fig, 500, 386, S.COLUMN_PX - 500 - 10, 102)
    S.style_axes(bx, th)
    for w in d["windows"]:
        main = w["t_um"] == 250.0
        bx.plot(w["e"][w["cont"]], w["t"][w["cont"]], color=th.s(1) if main else th.muted, linewidth=S.LINE_PT if main else S.LINE_PT * 0.75,
                zorder=3 if main else 2)
    thin, _preset, thick = d["windows"]
    for w, level, dx in ((thin, 0.62, -7), (thick, 0.7, 9)):
        S.note(bx, (float(np.interp(level, w["t"][w["cont"]], w["e"][w["cont"]])), level), f"{w['t_um']:.0f} µm", th, dx_px=dx)
    S.dot(bx, [d["e_half_250"]], [0.5], th.s(1), th, zorder=5)
    S.note(bx, (d["e_half_250"], 0.5), f"250 µm: half at\n{d['e_half_250']:.1f} keV", th, dx_px=64, dy_px=-22, leader=True, va="center")
    bx.set_xlim(0, 12)
    bx.set_xticks([0, 3, 6, 9, 12])
    bx.set_ylim(0, 1.02)
    bx.set_yticks([0, 0.5, 1.0])
    bx.set_xlabel("Photon energy (keV)")
    bx.set_ylabel("Transmission")
    bx.set_title("(b) The beryllium window")
    return fig


_register(FigureSpec(
    name="sources-xray-tube-spectra",
    group=GROUP,
    compute=tube_compute,
    draw=tube_draw,
    alt="Log-scale tube spectra for W 60 kV, Mo 50 kV, Cu 40 kV and Rh 50 kV anodes: bremsstrahlung continua ending at each tube voltage, K lines for Mo, Cu and Rh and L lines for W; below, the Be window transmission for 100, 250 and 500 µm, reaching one half near 3.4 keV for 250 µm.",
    caption="<strong>What a laboratory tube offers LIGA.</strong> (a) <code>spectral_flux_density(100 mm)</code> of "
            "the four anodes: Kramers bremsstrahlung to each Duane–Hunt limit, K lines above the K edge (Mo, Cu, Rh), "
            "only L lines for tungsten at 60 kV (K edge 69.5 keV). (b) The 250 µm Be window's transmission, the "
            "engine's filtered over unfiltered spectrum. <em>Model: Hard X-ray tube (W / Mo / Cu / Rh, 5–300 kV) 🔶 (✅ "
            "line energies, edges, Duane–Hunt limit and Be filtration; the Kramers continuum, line yields and "
            "absolute flux are simplified: no anode self-absorption, heel effect or backscatter).</em>",
    pages=("sources/xray-tube.md", "processes/liga-deep-xray.md"),
))


K53_HEAD_A = 0.5 * math.gamma(5 / 3) * 2 ** (5 / 3)  # K_{5/3}(x) → A x^{−5/3} as x → 0
K53_X0 = 1e-6


def _k53_tail(y: np.ndarray) -> np.ndarray:
    """∫_y^∞ K_{5/3}(x) dx in plain numpy: the integral representation of K_ν on [K53_X0, 80] plus the
    analytic small-x head (3/2)·A·y^{−2/3} below K53_X0."""
    t = np.linspace(0.0, 20.0, 8001)
    x = np.logspace(math.log10(K53_X0), math.log10(80.0), 1600)
    k53 = np.trapezoid(np.exp(-x[:, None] * np.cosh(t)[None, :]) * np.cosh(5 / 3 * t)[None, :], t, axis=1)
    tail = np.concatenate([np.cumsum((0.5 * (k53[1:] + k53[:-1]) * np.diff(x))[::-1])[::-1], [0.0]])  # ∫_x^∞ K
    y = np.asarray(y, dtype=float)
    out = np.interp(y, x, tail)
    low = y < K53_X0
    out[low] = tail[0] + 1.5 * K53_HEAD_A * (y[low] ** (-2 / 3) - K53_X0 ** (-2 / 3))
    return out


def bm_universal_shape(y: np.ndarray) -> np.ndarray:
    """S(y) = y ∫_y^∞ K_{5/3}(x) dx (the universal bending-magnet shape; the engine's ``bm_universal_flux``).

    Evaluated here in numpy; the betatron figure checks it against the engine's photon bins and the
    synchrotron figure against the engine's flux and power per mrad of the LIGA bending magnet.
    """
    return y * _k53_tail(y)


def _k53_head_integral(y0: float) -> float:
    """∫_0^{y0} S(y)/y dy = ∫_0^{y0} (3/2)·A·y^{−2/3} dy = (9/2)·A·y0^{1/3} for y0 ≪ 1 (the y^{−2/3} head)."""
    return 4.5 * K53_HEAD_A * y0 ** (1 / 3)


def betatron_spectrum_compute(fast: bool):
    huv = native()
    src = huv.SourceConfig.betatron()
    dq = _dq(src)
    ec = dq["critical_energy_kev"]
    sp = np.array(src.xray_spectrum(120 if fast else 400))
    y_bins, w = sp[:, 0] / ec, sp[:, 1]
    assert abs(w.sum() - 1) < 1e-9
    ratio = y_bins[1:] / y_bins[:-1]
    assert np.allclose(ratio, ratio[0], rtol=1e-9), "log-spaced bins"
    assert 0.09 < y_bins[0] < 0.11 and 7.5 < y_bins[-1] < 8.2, "the [0.1, 8] E_c LIGA window"
    s_bins = bm_universal_shape(y_bins)
    assert np.allclose(w / w.sum(), s_bins / s_bins.sum(), rtol=3e-3), "engine photons per log bin ∝ S(y)"
    y = np.logspace(-6, math.log10(30.0), 900)
    s = bm_universal_shape(y)
    head = _k53_head_integral(y[0])
    total = head + np.trapezoid(s / y, y)
    assert abs(total - 5 * math.pi / 3) < 0.01, total  # ∫_0^∞ S/y dy = 5π/3
    window = (y >= 0.1) & (y <= 8.0)
    frac_window = np.trapezoid((s / y)[window], y[window]) / (5 * math.pi / 3)
    frac_below = (head + np.trapezoid((s / y)[y <= 0.1], y[y <= 0.1])) / (5 * math.pi / 3)
    assert abs(frac_window - 0.46) < 0.01 and abs(frac_below - 0.53) < 0.01, (frac_window, frac_below)
    mean_ratio = np.trapezoid(s, y) / total
    assert abs(mean_ratio - 8 / (15 * math.sqrt(3))) < 2e-3 and abs(dq["mean_photon_energy_kev"] / ec - mean_ratio) < 2e-3
    for value, text in ((ec, "8.07"), (dq["betatron_strength_k"], "8.3"), (dq["photons_per_shot"], "8.7e8"),
                        (src.average_power_w, "3.48e-6")):  # what this preset's two figures and its page say
        stated(value, text)
    fd = np.array(src.spectral_flux_density(1000.0, 120 if fast else 400))
    e, flux = fd[:, 0], fd[:, 1]
    # scale the closed form to the engine's absolute on-axis flux density (same photon count in the window)
    de = np.diff(e).mean()
    n_win = (flux * de).sum()
    s_curve = s / y / ec  # per keV
    scale = n_win / np.trapezoid(s_curve[window], y[window] * ec)
    return {"ec": ec, "y": y, "closed": s_curve * scale, "e": e, "flux": flux, "frac_window": frac_window,
            "frac_below": frac_below, "mean_kev": dq["mean_photon_energy_kev"], "mean_ratio": dq["mean_photon_energy_kev"] / ec,
            "photons_shot": dq["photons_per_shot"], "power_w": src.average_power_w, "divergence": dq["divergence_half_angle_mrad"],
            "k": dq["betatron_strength_k"]}


def betatron_spectrum_draw(d, th: S.Theme):
    fig, ground = S.canvas(352)
    ax = S.place(fig, 34, 56, S.COLUMN_PX - 44, 250)
    S.style_axes(ax, th)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ec, y, closed = d["ec"], d["y"], d["closed"]
    ax.axvspan(0.1, 8.0, color=th.band, zorder=0, lw=0)
    inside = (y >= 0.1) & (y <= 8.0)
    for part in ((y <= 0.1), (y >= 8.0)):
        ax.plot(y[part], closed[part], color=th.ink2, linewidth=S.LINE_PT, linestyle=(0, (1.6, 1.6)), dash_capstyle="butt", zorder=2)
    ax.plot(d["e"] / ec, d["flux"], color=th.s(1), zorder=3)
    S.limit_line(ax, 1.0, th, f"$E_c$ = {ec:.2f} keV", side="right")
    S.limit_line(ax, d["mean_ratio"], th, f"mean photon energy\n{d['mean_ratio']:.3f} $E_c$ = {d['mean_kev']:.2f} keV")
    floor = closed[inside].min() * 0.1
    S.note(ax, (0.1, floor), f"{d['frac_window'] * 100:.0f} % of the\nphotons are in\nthis window", th, dx_px=8, dy_px=8)
    S.note(ax, (0.1, floor), f"{d['frac_below'] * 100:.0f} % are\nbelow it", th, dx_px=-8, dy_px=8)
    ax.set_xlim(1e-2, 30)
    ax.set_ylim(floor, closed[y >= 1e-2].max() * 40)
    ax.set_xticks([0.01, 0.1, 1, 10], ["0.01", "0.1", "1", "10"])
    ax.set_yticks([1e2, 1e4, 1e6, 1e8])
    ax.minorticks_off()
    ax.set_xlabel("Photon energy E / $E_c$")
    ax.set_ylabel("On-axis flux density at 1 m (photons s⁻¹ mm⁻² keV⁻¹)")
    S.key_row(ground, 34, 12, [S.swatch(th.s(1), th), Line2D([], [], color=th.ink2, lw=S.LINE_PT, linestyle=(0, (1.6, 1.6)), dash_capstyle="butt"),
                              S.swatch(th.band, th, "box")],
              ["the engine's spectrum", "the same shape in closed form", "0.1 to 8 $E_c$, the window of the LIGA model"])
    return fig


_register(FigureSpec(
    name="sources-betatron-spectrum",
    group=GROUP,
    compute=betatron_spectrum_compute,
    draw=betatron_spectrum_draw,
    alt="Log-log betatron flux density against E/E_c for E_c = 8.07 keV: the engine's spectrum inside the 0.1–8 E_c window the LIGA module samples, holding 46 % of the photons, the universal synchrotron shape dashed outside it and the mean photon energy at 0.308 E_c.",
    caption="<strong>A synchrotron spectrum from a plasma wiggler.</strong> The engine computes the flux of the "
            "illustrative preset inside the window that the LIGA module samples; the dashed line continues the "
            "universal synchrotron shape. The model takes one electron energy and one oscillation amplitude, and "
            "spreads the light evenly over a cone of half-angle K/γ, which is an assumption. "
            "<em>Model: Laser-wakefield betatron X-rays 🧪.</em>",
    pages=("sources/betatron.md",),
))


BETATRON_DENSITIES = (1e18, 1e19)
BETATRON_PRESET = (200.0, 1e19)


def betatron_scaling_compute(fast: bool):
    huv = native()
    SC = huv.SourceConfig
    energies = np.logspace(1.0, 3.0, 41 if fast else 121)  # MeV
    m_e_mev = 0.51099895
    curves = []
    for n_e in BETATRON_DENSITIES:
        ec = np.full(energies.shape, np.nan)
        kk = np.full(energies.shape, np.nan)
        for i, e in enumerate(energies):
            try:
                q = _dq(SC.betatron(electron_energy_mev=float(e), plasma_density_cm3=n_e))
            except Exception:  # noqa: BLE001 — the model rejects K < 1 (undulator regime)
                continue
            ec[i], kk[i] = q["critical_energy_kev"], q["betatron_strength_k"]
        ok = np.isfinite(ec)
        gamma = 1 + energies / m_e_mev
        # the page's practical forms, checked against the engine where it accepts the point
        k_form = 1.33e-10 * np.sqrt(gamma * n_e) * 1.0
        ec_form = 5.24e-24 * gamma ** 2 * n_e * 1.0
        assert np.allclose(kk[ok], k_form[ok], rtol=5e-3), "K = 1.33e-10 √(γ n_e) r_β"
        assert np.allclose(ec[ok], ec_form[ok], rtol=5e-3), "E_c = 5.24e-24 γ² n_e r_β keV"
        assert np.all(kk[ok] >= 1.0) and np.all(k_form[~ok] < 1.0 + 1e-3), "rejected points are exactly the K < 1 ones"
        e_k1 = float(np.interp(1.0, k_form, energies))  # electron energy where K = 1
        curves.append(dict(n_e=n_e, e=energies, ec=ec, k=kk, ec_form=ec_form, k_form=k_form, e_k1=e_k1, ok=ok))
    e200 = _dq(SC.betatron(electron_energy_mev=200.0, plasma_density_cm3=1e19))["critical_energy_kev"]
    e400 = _dq(SC.betatron(electron_energy_mev=400.0, plasma_density_cm3=1e19))["critical_energy_kev"]
    g200, g400 = 1 + 200 / m_e_mev, 1 + 400 / m_e_mev
    assert abs(e400 / e200 - (g400 / g200) ** 2) < 1e-6, "E_c ∝ γ² at fixed density"
    preset = _dq(SC.betatron())
    return {"curves": curves, "preset": (BETATRON_PRESET[0], preset["critical_energy_kev"], preset["betatron_strength_k"]),
            "ratio_400_200": e400 / e200}


def betatron_scaling_draw(d, th: S.Theme):
    fig, _ground = S.canvas(330)
    ax = S.place(fig, 46, 30, S.COLUMN_PX - 46 - 104, 254)
    S.style_axes(ax, th)
    ax.set_xscale("log")
    ax.set_yscale("log")
    items = []
    for k, c in enumerate(d["curves"]):
        colour = th.s(1 + k)
        ax.plot(c["e"][c["ok"]], c["ec"][c["ok"]], color=colour, zorder=3)
        ax.plot(c["e"][~c["ok"]], c["ec_form"][~c["ok"]], color=colour, linestyle=(0, (1.6, 1.6)), dash_capstyle="butt", zorder=2)
        items.append((c["e"][-1], c["ec"][-1], f"$n_e$ = $10^{{{int(round(math.log10(c['n_e'])))}}}$ cm⁻³"))
        if (~c["ok"]).any():  # the K = 1 boundary lies inside the drawn range
            ec_k1 = float(np.interp(c["e_k1"], c["e"], c["ec_form"]))
            S.dot(ax, [c["e_k1"]], [ec_k1], colour, th, filled=False, zorder=4)
            S.note(ax, (c["e_k1"], ec_k1), f"K = 1 at {c['e_k1']:.0f} MeV; the model\nrejects lower energies", th, dx_px=10, dy_px=-4)
    S.end_labels(ax, items, th)
    e_p, ec_p, k_p = d["preset"]
    S.dot(ax, [e_p], [ec_p], th.s(2), th, marker="D", size_px=7.4, zorder=5)
    S.note(ax, (e_p, ec_p), f"the preset: {e_p:.0f} MeV, $E_c$ = {ec_p:.2f} keV, K = {k_p:.1f}", th, dx_px=-10, dy_px=6, color=th.ink)
    ax.set_xlim(10, 1000)
    ax.set_ylim(1e-3, 1e3)
    ax.set_xticks([10, 100, 1000], ["10", "100", "1,000"])
    ax.set_yticks([1e-3, 0.1, 10, 1000], ["0.001", "0.1", "10", "1,000"])
    ax.minorticks_off()
    ax.set_xlabel("Electron energy (MeV)")
    ax.set_ylabel("Critical energy $E_c$ (keV) at $r_β$ = 1 µm")
    return fig


_register(FigureSpec(
    name="sources-betatron-scaling",
    group=GROUP,
    compute=betatron_scaling_compute,
    draw=betatron_scaling_draw,
    alt="Log-log critical energy against electron energy from 10 to 1000 MeV at plasma densities of 10¹⁸ and 10¹⁹ cm⁻³ and 1 µm amplitude: two γ² lines, the preset at 200 MeV and 8.07 keV, and dotted low-energy ends where the strength parameter K drops below one.",
    caption="<strong>Doubling the electron energy quadruples the critical energy.</strong> "
            "<code>betatron(electron_energy_mev=…, plasma_density_cm3=…)</code> at the preset's 1 µm amplitude: "
            "E<sub>c</sub> = (3/2) K γ² ħω<sub>β</sub> ∝ γ² n<sub>e</sub> r<sub>β</sub>, so the two densities are "
            "parallel lines a decade apart; the model accepts a point only in the wiggler regime K ≥ 1 and the dotted "
            "ends are the closed form where it refuses. <em>Model: Laser-wakefield betatron X-rays 🧪.</em>",
    pages=("sources/betatron.md",),
))


TUBE_LIGA_THICKNESS_UM = 200.0
TUBE_LIGA_DISTANCES_MM = (25.0, 35.0, 50.0, 70.0, 100.0, 140.0, 200.0, 280.0, 400.0)


def tube_liga_compute(fast: bool):
    huv = native()
    import highuvlith.api as api  # noqa: PLC0415

    src = huv.SourceConfig.xray_tube("W")
    n_bins = 100 if fast else 200
    kw = dict(resist_thickness_um=TUBE_LIGA_THICKNESS_UM, absorber="Au", absorber_thickness_um=20.0, membrane="Ti",
              membrane_thickness_um=2.0, target_bottom_dose_kj_cm3=3.0, grid_size=32, nz=128 if not fast else 48, warn=False)
    ref = api.simulate_liga(flux_density=src.spectral_flux_density(100.0, n_bins), **kw)
    z, dose = ref.depth_dose
    z, dose = np.asarray(z, dtype=float), np.asarray(dose, dtype=float)
    assert abs(dose[-1] - 3.0) < 1e-6 and abs(dose[0] - ref.top_dose_kj_cm3) < 1e-9
    assert ref.mean_energy_bottom_kev > ref.mean_energy_top_kev, "spectral hardening with depth"
    assert not ref.exceeds_damage_ceiling
    assert 50.0 < ref.exposure_time_s / 3600 < 55.0, ref.exposure_time_s / 3600  # the page's ≈ 52 h at 100 mm
    times = []
    for dist in TUBE_LIGA_DISTANCES_MM:
        r = api.simulate_liga(flux_density=src.spectral_flux_density(dist, n_bins), **kw)
        times.append(r.exposure_time_s)
    times = np.array(times)
    dist = np.array(TUBE_LIGA_DISTANCES_MM)
    assert np.allclose(times / dist ** 2, times[0] / dist[0] ** 2, rtol=1e-6), "inverse square from an isotropic point focus"
    return {"z": z, "dose": dose, "top": ref.top_dose_kj_cm3, "ratio": ref.dose_ratio, "e_top": ref.mean_energy_top_kev,
            "e_bottom": ref.mean_energy_bottom_kev, "t100": ref.exposure_time_s, "dist": dist, "times": times,
            "ceiling": 20.0, "spectrum": ref.spectrum, "power_density": _dq(src)["power_density_at_100mm"]}


def tube_liga_draw(d, th: S.Theme):
    """(a) the dose down through the resist, (b) the hours it takes against the distance of the tube."""
    fig, _ground = S.canvas(306)
    ax, bx = S.place(fig, 34, 46, 336, 212), S.place(fig, 456, 46, 316, 212)
    S.style_axes(ax, th)
    ax.set_yscale("log")
    ax.plot(d["z"], d["dose"], color=th.s(1), zorder=3)
    S.limit_line(ax, d["ceiling"], th, f"damage ceiling, {d['ceiling']:.0f} kJ/cm³", axis="y", va="bottom")
    S.limit_line(ax, 3.0, th, "clears from 3 kJ/cm³", axis="y", va="top", where=0.01, side="right")
    S.dot(ax, [d["z"][0], d["z"][-1]], [d["dose"][0], d["dose"][-1]], th.s(1), th, zorder=5)
    S.note(ax, (d["z"][0], d["dose"][0]), f"top: {d['top']:.2f} kJ/cm³,\nmean energy {d['e_top']:.2f} keV", th, dx_px=12, dy_px=6)
    S.note(ax, (d["z"][-1], d["dose"][-1]), f"bottom: 3 kJ/cm³,\nmean energy {d['e_bottom']:.2f} keV", th, dx_px=-4, dy_px=16)
    ax.set_xlim(0, TUBE_LIGA_THICKNESS_UM)
    ax.set_ylim(1.7, 32.0)
    ax.set_yticks([2, 5, 10, 20], ["2", "5", "10", "20"])
    ax.minorticks_off()
    ax.set_xlabel("Depth in PMMA (µm)")
    ax.set_ylabel("Absorbed dose (kJ/cm³)")
    ax.set_title("(a) Dose through the resist at 100 mm")
    S.style_axes(bx, th)
    bx.set_xscale("log")
    bx.set_yscale("log")
    hours = d["times"] / 3600.0
    bx.plot(d["dist"], hours, color=th.s(2), zorder=3)
    S.dot(bx, d["dist"], hours, th.s(2), th, size_px=7, zorder=4)
    i100 = int(np.argmin(abs(d["dist"] - 100.0)))
    S.note(bx, (100.0, hours[i100]), f"{hours[i100]:.0f} h at 100 mm", th, dx_px=11, dy_px=-6, color=th.ink)
    bx.set_xlim(22, 450)
    bx.set_ylim(1.0, 1500)
    bx.set_yticks([1, 24, 168, 720], ["1 h", "1 day", "1 week", "30 days"])
    bx.set_xticks([25, 50, 100, 200, 400], ["25", "50", "100", "200", "400"])
    bx.minorticks_off()
    bx.set_xlabel("Focal spot to mask (mm)")
    bx.set_ylabel("Time to the clearing dose")
    bx.set_title("(b) Time grows as the distance squared")
    return fig


_register(FigureSpec(
    name="sources-xray-tube-liga",
    group=GROUP,
    compute=tube_liga_compute,
    draw=tube_liga_draw,
    alt="Left, log dose against depth through 200 µm PMMA from the W 60 kV tube at 100 mm, falling from 6.65 to 3 kJ/cm³ while the mean photon energy rises from 5.8 to 8.1 keV; right, exposure time against source distance on log axes: 52 h at 100 mm, rising as the distance squared.",
    caption="<strong>Days, not hours: the tube's flux sets the LIGA exposure time.</strong> The tungsten preset, 60 "
            "kV at 30 mA, exposes 200 µm of PMMA through a mask of 20 µm gold on 2 µm titanium until the bottom "
            "reaches the clearing dose. Soft photons stop near the top, so the beam hardens on its way down. The flux "
            "is simplified and the time likely optimistic. "
            "<em>Model: LIGA / deep X-ray depth dose and exposure time ✅ · Hard X-ray tube (W / Mo / Cu / Rh, 5–300 "
            "kV) 🔶 (✅ lines, edges, Duane–Hunt limit, Be window).</em>",
    pages=("sources/xray-tube.md",),
))


# ---------------------------------------------------------------------------
# Excimer line shapes and the E95 convention
# ---------------------------------------------------------------------------

E95_RATIOS = {"Gaussian": 1.6646, "Lorentzian": 12.706, "sinc²": 4.680}  # the page's table (duv-heritage.md)


def _shape(kind: str, x: np.ndarray) -> np.ndarray:
    """Unit-FWHM line shapes at offset x (in FWHM units), peak 1."""
    if kind == "Gaussian":
        return np.exp(-4 * math.log(2) * x ** 2)
    if kind == "Lorentzian":
        return 1 / (1 + (2 * x) ** 2)
    u0 = 1.3915573  # sinc²(u0) = 1/2
    u = 2 * u0 * x
    return np.where(abs(u) < 1e-12, 1.0, (np.sin(u) / np.maximum(abs(u), 1e-300)) ** 2)


def _e95_half_width(kind: str) -> float:
    """Half-width of the interval holding 95 % of the line energy, in FWHM units (numerical)."""
    x = np.linspace(0.0, 4000.0, 4_000_001)
    y = _shape(kind, x)
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (y[1:] + y[:-1]) * np.diff(x))])
    total = {"Gaussian": 0.5 * math.sqrt(math.pi / (4 * math.log(2))), "Lorentzian": math.pi / 4,
             "sinc²": math.pi / (2 * 2 * 1.3915573)}[kind]  # analytic ∫_0^∞ of each unit-FWHM shape
    assert abs(cum[-1] - total) / total < 2e-3, (kind, cum[-1], total)
    return float(np.interp(0.95 * total, cum, x))


def line_shapes_compute(fast: bool):
    huv = native()
    SC = huv.SourceConfig
    e95 = {k: 2 * _e95_half_width(k) for k in E95_RATIOS}
    for k, v in E95_RATIOS.items():
        assert abs(e95[k] - v) / v < 5e-3, (k, e95[k], v)
    arf, f2 = SC.arf_laser(), SC.f2_laser()
    assert abs(_dq(arf)["e95_bandwidth"] / arf.bandwidth_pm - e95["Gaussian"]) < 1e-3, "ArF: Gaussian E95 convention"
    assert abs(_dq(f2)["e95_bandwidth"] / f2.bandwidth_pm - e95["Lorentzian"]) < 1e-2, "F₂: Lorentzian E95 convention"
    samples = []
    for src, kind, label in ((arf, "Gaussian", "ArF preset"), (f2, "Lorentzian", "F₂ preset")):
        sp = np.array(src.spectrum())
        off = (sp[:, 0] - src.wavelength_nm) * 1e3  # pm
        w = sp[:, 1]
        assert abs(w.sum() - 1) < 1e-9
        fwhm = src.bandwidth_pm
        assert np.allclose(off, np.linspace(-2.5, 2.5, len(off)) * fwhm, atol=1e-6), "samples span ±2.5 FWHM"
        # Both samplers sample the line at its stated FWHM (before 2026-10-10 the Gaussian sampler used
        # σ = FWHM/(2√ln 2) and sampled every Gaussian line √2 wider than stated; the pin below guards that).
        assert np.allclose(w / w.max(), _shape(kind, off / fwhm), rtol=1e-6), f"{kind} samples at the stated FWHM"
        if kind == "Gaussian":
            assert not np.allclose(w / w.max(), _shape(kind, off / (fwhm * math.sqrt(2))), rtol=0.2)
        samples.append(dict(label=label, kind=kind, lam=src.wavelength_nm, fwhm_pm=fwhm,
                            off=off, w=w, e95_pm=_dq(src)["e95_bandwidth"]))
    x = np.linspace(-8.0, 8.0, 1601)
    return {"x": x, "shapes": {k: _shape(k, x) for k in E95_RATIOS}, "e95": e95, "samples": samples}


def line_shapes_draw(d, th: S.Theme):
    """(a) three lines of one FWHM over the widths that hold 95 % of their energy, (b, c) the presets' samples."""
    fig, ground = S.canvas(566)
    left, w = 34, S.COLUMN_PX - 44
    ax = S.place(fig, left, 46, w, 176)
    S.style_axes(ax, th)
    kinds = sorted(d["shapes"], key=lambda k: d["e95"][k])
    for kind in kinds:
        ax.plot(d["x"], d["shapes"][kind], color=th.s(1 + list(d["shapes"]).index(kind)), zorder=3)
    ax.annotate("", (-0.5, 0.5), (0.5, 0.5), arrowprops=dict(arrowstyle="<->", color=th.ink2, lw=S.HAIR_PT, shrinkA=0, shrinkB=0, mutation_scale=7))
    S.note(ax, (0.5, 0.5), "one FWHM", th, dx_px=12, dy_px=4)
    ax.set_xlim(-8, 8)
    ax.set_xticks(range(-8, 9, 2), [""] * 9)
    ax.set_ylim(0, 1.05)
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_ylabel("Spectral density (peak 1)")
    ax.set_title("(a) One FWHM, three widths that hold 95 % of the energy")
    sx = S.place(fig, left, 228, w, 66)
    S.style_axes(sx, th, grid="x")
    sx.spines["left"].set_visible(False)
    sx.set_xlim(-8, 8)
    sx.set_ylim(3, 0)
    sx.set_yticks([])
    sx.set_xticks(range(-8, 9, 2))
    sx.set_xlabel("Offset from the line centre (FWHM)")
    for k, kind in enumerate(kinds):
        half = d["e95"][kind] / 2
        sx.plot([-half, half], [k + 0.5] * 2, color=th.s(1 + list(d["shapes"]).index(kind)), linewidth=6 * S.PX, solid_capstyle="butt", zorder=3)
        if half < 5:
            S.note(sx, (half, k + 0.5), f"{kind}: {d['e95'][kind]:.2f} FWHM", th, dx_px=9)
        else:  # no room beside the longest bar: its name ends at the edge, above it
            S.note(sx, (8, k + 0.5), f"{kind}: {d['e95'][kind]:.2f} FWHM", th, dy_px=5, ha="right")
    for k, s in enumerate(d["samples"]):
        bx = S.place(fig, left + 402 * k, 386, 336, 136)
        S.style_axes(bx, th)
        colour = th.s(1 if s["kind"] == "Gaussian" else 2)
        xx = np.linspace(-2.8, 2.8, 561) * s["fwhm_pm"]
        bx.plot(xx, _shape(s["kind"], xx / s["fwhm_pm"]) * s["w"].max(), color=S.mix(th.surface, colour, 0.6), linewidth=S.LINE_PT, zorder=2)
        bx.vlines(s["off"], 0, s["w"], color=colour, linewidth=S.LINE_PT, zorder=3)
        S.dot(bx, s["off"], s["w"], colour, th, zorder=4)
        unit = f"{s['e95_pm']:.2f}" if s["e95_pm"] < 1 else f"{s['e95_pm']:.1f}"
        S.note(bx, (xx[-1], 0.84), f"{s['kind']}, FWHM {s['fwhm_pm']:.1f} pm,\n95 % in {unit} pm", th, ha="right")
        bx.set_xlim(xx[0], xx[-1])
        bx.set_ylim(0, 1.05)
        bx.set_yticks([0, 0.5, 1.0])
        bx.set_xlabel("λ − $λ_0$ (pm)")
        bx.set_ylabel("Weight of the sample (sum 1)")
        bx.set_title(f"({'bc'[k]}) {s['label']}, {s['lam']:.2f} nm")
    return fig


_register(FigureSpec(
    name="sources-line-shapes-e95",
    group=GROUP,
    compute=line_shapes_compute,
    draw=line_shapes_draw,
    alt="Gaussian, Lorentzian and sinc-squared lines at equal full width at half maximum over bars for their 95 "
        "percent-energy intervals of 1.66, 12.7 and 4.68 widths; below, the five sampled spectral weights of the ArF "
        "preset over a Gaussian and of the F2 preset over a Lorentzian, in picometre offsets.",
    caption="<strong>Why a vendor E95 is not the model's FWHM.</strong> (a) At equal FWHM the 95 %-energy interval is "
            "1.66 FWHM for a Gaussian, 4.68 for the undulator sinc² and 12.7 for a Lorentzian, as "
            "<code>e95_bandwidth</code> reports. (b, c) <code>spectrum()</code> samples five points over ±2.5 FWHM of "
            "the ArF preset's 0.2 pm Gaussian and the F₂ preset's 1.1 pm Lorentzian, as parameterized, not measured. "
            "<em>Model: excimer sources ✅.</em>",
    pages=("sources/duv-heritage.md", "sources/vuv-excimer.md"),
    extra={"model_rows": {"excimer sources": ["DUV/UV heritage (ArF 193.368, KrF 248.3, Hg g/h/i)",
                                              "VUV excimer (F₂ 157.63 nm; Ar₂ 126 nm)"]}},
))
