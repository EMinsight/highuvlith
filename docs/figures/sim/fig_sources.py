"""Source figures: power chains, coherence → pupil, per-family physics, the power
landscape, dose-limited throughput, the X-ray spectra and the spectra + pupil gallery.

Simulator numbers come from the presets' ``derived_quantities()`` / ``average_power_w`` /
``wafer_throughput`` / ``spectrum`` / ``pupil_fill`` / ``spectral_flux_density``; published numbers
come from ``data/source_power_vs_wavelength.csv`` (one citation + URL per row). Every value of a power
chain is a number the code reports (or a product of two it reports, named as such in the column heading);
the table under each chain names its ``tokens.PROVENANCE`` class, and a mark is filled where the value is
measured, calibrated or of a reported order of magnitude and open where it is assumed or projected. "Reported"
is a class of the literature, and it covers numbers the engine computes for a published machine; the power a
preset returns is "the power the code reports", never just "reported".

Physical asserts live in ``compute()`` (``make_all.py --verify --group sources`` runs them without
drawing): every ``derived_quantity`` name a chain uses exists for its preset, the coherence → σ bridge
reproduces each preset's pupil, the 1 kW waterfall arithmetic equals the engine's, the LPA-FEL sweep
reproduces the preset's saturation length, the SASE rms equals 1/√M, and the bending-magnet
curve of the synchrotron figure integrates to the engine's power per mrad.
"""

from __future__ import annotations

import csv
import math
import sys

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle

import style as S
from common import FINE, HERE, FigureSpec, fmt_si, native, register, stated

_REF = HERE.parent / "reference"
if str(_REF) not in sys.path:
    sys.path.insert(0, str(_REF))
import matrix_parse  # noqa: E402

CSV_PATH = HERE / "data" / "source_power_vs_wavelength.csv"
DODGE = 1.04  # landscape: published points at lambda / 1.04, presets at lambda * 1.04 (visibility only)
EV_J = 1.602176634e-19
HC_EV_NM = 1239.84193
TP_DOSE = 30.0

HVM_BAND_W = (250.0, 1000.0)  # production 13.5 nm need at IF: NXE:3400B → the stated 1 kW target

# Capability-matrix rows the captions name (resolved through extra["model_rows"]; the chips on the
# power-chain panels are read from the matrix through matrix_parse so a grade change reflows them).
ROW_LPP = "Laser-produced plasma (Sn 13.5; Gd 6.7; Tb 6.5 nm)"
ROW_DPP = "Discharge-produced plasma (DPP/LDP, Xe/Sn 13.5 nm)"
ROW_SYNC = "Synchrotron (bending magnet / undulator)"
ROW_HHG = "High-harmonic generation"
ROW_XFEL = "XFEL (SASE / seeded)"
ROW_SXRL = "Plasma soft-X-ray laser (Ne-like Ar 46.9, Ni-like Ag 13.9 / Cd 13.2 / Mo 18.9 nm)"
ROW_TUBE = "Hard X-ray tube (W / Mo / Cu / Rh, 5–300 kV)"
ROW_ICS = "Inverse Compton scattering"
ROW_BETATRON = "Laser-wakefield betatron X-rays"
ROW_SSMB = "SSMB storage ring"
ROW_SP = "Smith–Purcell free-electron grating"
ROW_NOON = "Entangled-photon (NOON) source"
ROW_LPA = "LPA-FEL"
ROW_VUV = "VUV excimer (F₂ 157.63 nm; Ar₂ 126 nm)"
ROW_DUV = "DUV/UV heritage (ArF 193.368, KrF 248.3, Hg g/h/i)"
ROW_TP = "Dose-limited wafer throughput"
ROW_FILLS = "Illumination pupil fills"
ROW_PHYSICS = "Machine-parameter physics layer"

# (key, factory, short label, family for the 13.5 nm panel, status of the preset's power)
#   status: "measured" = anchored to a demonstrated machine class; "projection" = design point / what-if
PRESETS = (
    ("krf", lambda S_: S_.krf_laser(), "KrF laser", None, "measured"),
    ("arf", lambda S_: S_.arf_laser(), "ArF laser", None, "measured"),
    ("f2", lambda S_: S_.f2_laser(), "F₂ laser", None, "measured"),
    ("ar2", lambda S_: S_.ar2_laser(), "Ar₂ (hypothetical)", None, "projection"),
    ("lpa_fel", lambda S_: S_.lpa_fel_bella_25nm(), "LPA-FEL 25 nm", None, "projection"),
    ("lpp_sn", lambda S_: S_.lpp_sn_13nm5(), "Sn LPP, CO₂ drive", "Sn LPP", "measured"),
    # NXE:3800E class: 500 W at IF is the sourced shipping figure (only the 43 kW drive is assumed)
    ("lpp_sn_500", lambda S_: S_.lpp_sn_13nm5_500w(), "Sn LPP, NXE:3800E class", "Sn LPP", "measured"),
    ("lpp_sn_1um", lambda S_: S_.lpp_sn_13nm5(drive_laser="solid_state_1um"), "Sn LPP, 1 µm drive", "Sn LPP",
     "projection"),
    ("lpp_sn_2um", lambda S_: S_.lpp_sn_13nm5(drive_laser="thulium_2um"), "Sn LPP, 2 µm drive", "Sn LPP",
     "projection"),
    ("lpp_gd", lambda S_: S_.lpp_gd_6nm7(), "Gd LPP 6.7 nm", None, "projection"),
    ("lpp_tb", lambda S_: S_.lpp_tb_6nm5(), "Tb LPP 6.5 nm", None, "projection"),
    ("dpp_sn", lambda S_: S_.dpp_sn_13nm5(), "Sn LDP", "Discharge plasma", "measured"),
    ("dpp_xe", lambda S_: S_.dpp_xe_13nm5(), "Xe DPP", "Discharge plasma", "measured"),
    ("sync_euv", lambda S_: S_.synchrotron_compact_euv(), "Compact undulator", "Storage-ring undulator", "measured"),
    ("flash", lambda S_: S_.xfel_flash_13nm5(), "FLASH-class", "Linac FEL", "measured"),
    ("fermi", lambda S_: S_.xfel_fermi_seeded(), "FERMI-class", "Linac FEL", "measured"),
    ("cw_sc", lambda S_: S_.xfel_cw_sc_13nm5(), "CW-SC linac FEL", "Linac FEL", "projection"),
    ("erl", lambda S_: S_.xfel_erl_13nm5(), "ERL-FEL", "ERL FEL", "projection"),
    ("ssmb", lambda S_: S_.ssmb_euv_13nm5(), "SSMB", "SSMB", "projection"),
    ("ics", lambda S_: S_.ics_compact_euv_13nm5(), "ICS design", "Inverse Compton", "projection"),
    ("hhg_ne", lambda S_: S_.hhg_ne_13nm5(), "HHG Ne 13.56 nm", "HHG", "measured"),
    ("hhg_ar", lambda S_: S_.hhg_ar_30nm(), "HHG Ar 29.6 nm", None, "measured"),
    ("sxrl_ag", lambda S_: S_.sxrl_ag_13nm9(), "SXRL Ag 13.9 nm", "Soft-X-ray laser", "measured"),
    ("sxrl_cd", lambda S_: S_.sxrl("cd_13nm2"), "SXRL Cd 13.2 nm", "Soft-X-ray laser", "measured"),
    ("sxrl_mo", lambda S_: S_.sxrl("mo_18nm9"), "SXRL Mo 18.9 nm", None, "measured"),
    ("sxrl_ar", lambda S_: S_.sxrl_ar_46nm9(), "SXRL Ar 46.9 nm", None, "measured"),
    ("smith_purcell", lambda S_: S_.smith_purcell(), "Smith–Purcell", "Smith–Purcell", "projection"),
    ("tube_w", lambda S_: S_.xray_tube("W"), "X-ray tube W 60 kV (4π)", None, "measured"),
    ("tube_mo", lambda S_: S_.xray_tube("Mo"), "X-ray tube Mo", None, "measured"),
    ("tube_cu", lambda S_: S_.xray_tube("Cu"), "X-ray tube Cu", None, "measured"),
    ("betatron", lambda S_: S_.betatron(), "betatron", None, "projection"),
    ("noon", lambda S_: S_.entangled_noon(), "entangled NOON (photon power)", None, "projection"),
)

# categorical columns of the 13.5 nm panel, left to right
FAMILIES_13 = ("Sn LPP", "Discharge plasma", "Linac FEL", "ERL FEL", "SSMB", "Storage-ring undulator",
               "Inverse Compton", "HHG", "Soft-X-ray laser", "Smith–Purcell")


# ---------------------------------------------------------------------------
# Small helpers shared by the source figures
# ---------------------------------------------------------------------------


def _dq(src) -> dict[str, float]:
    """``derived_quantities()`` as {name: value}."""
    return {name: val for name, val, _u, _n in src.derived_quantities()}


def _need(dq: dict[str, float], who: str, *names: str) -> list[float]:
    """The named derived quantities, asserting every one exists (the chains depend on them)."""
    missing = [n for n in names if n not in dq]
    if missing:
        raise AssertionError(f"{who}: derived_quantities() lacks {missing}; the power chain needs them")
    return [float(dq[n]) for n in names]


def _fmt_w(value: float, unit: str = "W") -> str:
    """``fmt_si`` extended from femto to tera for the chain rows (NOON picowatts, megawatt beams)."""
    if value == 0 or not math.isfinite(value):
        return f"{value:g} {unit}"
    prefixes = [(1e12, "T"), (1e9, "G"), (1e6, "M"), (1e3, "k"), (1.0, ""), (1e-3, "m"), (1e-6, "µ"), (1e-9, "n"), (1e-12, "p"), (1e-15, "f")]
    v = float(f"{value:.3g}")
    for scale, pre in prefixes:
        if abs(v) >= scale:
            return f"{float(f'{v / scale:.3g}'):g} {pre}{unit}"
    return f"{v:.2g} {unit}"


def _grade(row: str) -> str:
    """Grade slug of a matrix row (read from capability-matrix.md; a grade change reflows the chip)."""
    r = matrix_parse.find(row)
    if r is None:
        raise AssertionError(f"capability-matrix row not found: {row!r}")
    return r.slug


def _sci(x: float, digits: int = 2) -> str:
    """5.32×10⁻³ with Unicode superscripts (plain text, no mathtext)."""
    if x == 0 or not math.isfinite(x):
        return f"{x:g}"
    exp = int(math.floor(math.log10(abs(x))))
    mant = x / 10 ** exp
    if round(mant, digits) >= 10:
        mant /= 10
        exp += 1
    sup = str(exp).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
    return f"{mant:.{digits}f}×10{sup}"


def _pct(x: float) -> str:
    """Compact percentage for factor labels: 6 %, 0.49 %, 4.5e-8."""
    if x >= 1e-3:
        s = f"{x * 100:.3g}"
        return f"{s} %"
    return _sci(x, 1)


# ===========================================================================
# Power chains: one draw helper, one FigureSpec per family panel, the composite, the waterfall
# ===========================================================================

_CHAINS_CACHE: dict | None = None


def _wafer(src, preset: str) -> tuple[float, float, dict]:
    """(power at the wafer, IF→wafer transmission, the throughput dict) through the named optics preset."""
    r = src.wafer_throughput(TP_DOSE, preset=preset)
    assert r is not None, f"wafer_throughput returned None for a source with average power ({preset})"
    return float(r["power_at_wafer_w"]), float(r["optics_transmission"]) * float(r["mask_efficiency"]), r


def _chain(label: str, slot: int, values: list, prov: list, short: str | None = None) -> dict:
    assert len(values) == len(prov)
    return {"label": label, "short": short or label, "slot": slot, "values": values, "prov": prov}


def _panel(key: str, title: str, row: str, rows: list, chains: list, *, hvm: bool, reported: int | tuple[int, ...],
           links: list | None = None, factors: dict | None = None, names: str | tuple[str, ...] = "end",
           anchors: list | None = None, anchor_key: str = "", sheet_title: str = "",
           sheet_planes: tuple[int, ...] | None = None) -> dict:
    """One family. ``reported`` is the plane of ``average_power_w`` (one index, or one per chain); ``links`` the
    pairs of planes a chain joins (default: consecutive ones, each the product of the last and a factor);
    ``factors`` = {plane: text} replaces the printed ratio after that plane; ``names`` puts a chain's name at the
    ``start`` or the ``end`` of its line; ``anchors`` = (plane, slot, watts, text) are measured values from elsewhere;
    ``sheet_planes`` limits what the composite sheet draws of the family."""
    assert all(len(c["values"]) == len(rows) for c in chains), key
    per_chain = lambda v: v if isinstance(v, tuple) else (v,) * len(chains)  # noqa: E731
    return {"key": key, "title": title, "sheet_title": sheet_title or title, "row": row, "rows": rows, "chains": chains,
            "hvm": hvm, "reported": {c["short"]: i for c, i in zip(chains, per_chain(reported))},
            "links": links or [(i, i + 1) for i in range(len(rows) - 1)], "factors": factors or {},
            "names": per_chain(names), "anchors": anchors or [], "anchor_key": anchor_key,
            "sheet_planes": sheet_planes or tuple(range(len(rows)))}


def _reports(src, watts: float) -> float:
    """``watts``, asserted to be the average power the preset reports (the plane the sheet emphasises)."""
    assert abs(watts - src.average_power_w) <= 1e-6 * watts, (watts, src.average_power_w)
    return watts


def _all_chains() -> dict:
    """Every family's power chain from the engine (computed once per process; cheap, no imaging)."""
    global _CHAINS_CACHE
    if _CHAINS_CACHE is not None:
        return _CHAINS_CACHE
    huv = native()
    S_ = huv.SourceConfig
    panels: dict[str, dict] = {}

    # ---- LPP: drive → in-band into 2π → at IF → on the wafer ------------------------------------
    rows = [("drive laser", "laser output"), ("in-band emission", "into 2π sr, at the source"),
            ("in-band power", "at intermediate focus"), ("power on the wafer", "model optics train")]
    lpp = (
        ("Sn, CO₂ 10.6 µm (NXE:3400B chain)", "Sn CO₂", S_.lpp_sn_13nm5(), "euv", "reported", "reported", "calibrated"),
        ("Sn, NXE:3800E class", "Sn 500 W", S_.lpp_sn_13nm5_500w(), "euv", "assumed", "assumed", "measured"),
        ("Sn, 1 µm solid-state drive", "Sn 1 µm", S_.lpp_sn_13nm5(drive_laser="solid_state_1um"), "euv", "assumed",
         "reported", "projection"),
        ("Sn, 2 µm thulium drive", "Sn 2 µm", S_.lpp_sn_13nm5(drive_laser="thulium_2um"), "euv", "assumed",
         "projection", "projection"),
        ("Gd 6.7 nm", "Gd", S_.lpp_gd_6nm7(), "beuv", None, "assumed", "projection"),
        ("Tb 6.5 nm", "Tb", S_.lpp_tb_6nm5(), "beuv", None, "assumed", "projection"),
    )
    chains, ce, eta, tw = [], {}, None, {}
    for j, (label, short, src, preset, p_drive, p_2pi, p_if) in enumerate(lpp, start=1):
        dq = _dq(src)
        p2pi, pif, fet = _need(dq, label, "in_band_emission_2pi", "in_band_power_at_if", "etendue_limited_fraction")
        drive = None
        if "conversion_efficiency_default" in dq:
            ce[short] = dq["conversion_efficiency_default"]
            drive = p2pi / ce[short]
        if short == "Sn CO₂":
            eta = pif / (p2pi * fet)
        pw, t, _r = _wafer(src, preset)
        tw[preset] = t
        chains.append(_chain(label, j, [drive, p2pi, _reports(src, pif), pw], [p_drive, p_2pi, p_if, "assumed"], short))
    assert eta is not None and abs(eta - 250.0 / 1290.0) < 1e-6, f"Sn chain η₂π→IF = {eta} (expected 250/1290)"
    for value, text in ((ce["Sn CO₂"], "0.06"), (ce["Sn 1 µm"], "0.03"), (ce["Sn 2 µm"], "0.045"), (eta, "0.194"), (fet, "1"),
                        (tw["euv"], "0.0184"), (0.70 ** 10 * 0.65, "0.0184"), (tw["beuv"], "0.00751"), (0.641 ** 11, "0.0075")):
        stated(value, text)
    panels["lpp"] = _panel("lpp", "Laser-produced plasma", ROW_LPP, rows, chains, hvm=True, reported=2)

    # ---- DPP: electrical → into 2π → collected → at IF → on the wafer ---------------------------
    rows = [("electrical input", "capacitor bank"), ("in-band emission", "into 2π sr, at the source"),
            ("collected", "collector and debris trap"), ("in-band power", "at intermediate focus"),
            ("power on the wafer", "model optics train")]
    chains, facts = [], {}
    for j, (label, short, src, p2) in enumerate((("Sn LDP (TRINITI anchor)", "Sn LDP", S_.dpp_sn_13nm5(), "reported"),
                                                 ("Xe DPP (Energetiq EQ-10 class)", "Xe DPP", S_.dpp_xe_13nm5(), "reported")),
                                                start=1):
        dq = _dq(src)
        p2pi, heat, coll, fg, pif = _need(dq, label, "in_band_power_2pi_w", "electrode_heat_load_w", "collected_power_w",
                                          "etendue_usable_fraction", "power_at_if_w")
        pelec = p2pi + heat  # the code reports P_2π and the electrical input not radiated in band
        pw, t, _r = _wafer(src, "euv")
        facts[short] = dict(ce=p2pi / pelec, coll=coll / p2pi, fg=fg, t=t)
        chains.append(_chain(label, j, [pelec, p2pi, coll, _reports(src, pif), pw],
                             ["assumed", p2, "assumed", "assumed", "assumed"], short))
    for value, text in ((facts["Sn LDP"]["ce"], "0.02"), (facts["Xe DPP"]["ce"], "0.005"), (facts["Sn LDP"]["coll"], "0.095"),
                        (facts["Sn LDP"]["fg"], "1.00"), (facts["Xe DPP"]["fg"], "0.73")):
        stated(value, text)
    panels["dpp"] = _panel("dpp", "Discharge-produced plasma", ROW_DPP, rows, chains, hvm=True, reported=3)

    # ---- HHG: driver → harmonic (vs the measured record) → driver a 250 W source would need -----
    rows = [("driver average power", "laser output, assumed"), ("single-harmonic power", "driver × conversion efficiency")]
    chains, anchors, eff = [], [], {}
    for j, (label, short, src) in enumerate((("Ne, harmonic 59 → 13.56 nm", "Ne 13.5 nm", S_.hhg_ne_13nm5()),
                                             ("Ar, harmonic 27 → 29.6 nm", "Ar 29.6 nm", S_.hhg_ar_30nm())), start=1):
        dq = _dq(src)
        p, ceff, rec = _need(dq, label, "derived_harmonic_power", "conversion_efficiency", "measured_power_record")
        driver = p / ceff
        eff[short] = ceff
        assert p <= rec, f"{label}: the derived power exceeds the measured record; the caption says it stays below"
        chains.append(_chain(label, j, [driver, _reports(src, p)], ["assumed", "assumed"], short))
        anchors.append((1, j, rec, f"record {_fmt_w(rec)}"))
    stated(math.log10(HVM_BAND_W[0] / chains[0]["values"][1]), "8.4")  # "more than eight decades"
    panels["hhg"] = _panel("hhg", "High-harmonic generation", ROW_HHG, rows, chains, hvm=True, reported=1, names="start",
                           anchors=anchors, anchor_key="record curve")

    # ---- ICS: beam and laser inputs → collected in-band power --------------------------------------
    src = S_.ics_compact_euv_13nm5()
    dq = _dq(src)
    pbeam, plaser, pav, nph, fcol, ncol, eph = _need(dq, "ICS", "electron_beam_power", "laser_average_power", "average_power",
                                                       "photons_per_collision", "collected_fraction",
                                                       "collected_photons_per_collision", "photon_energy")
    for value, text in ((nph, "1.7e6"), (fcol, "0.028"), (nph * fcol, "4.8e4"), (ncol, "4.8e4"), (eph, "91.8"), (src.rep_rate_hz, "1e8")):
        stated(value, text)
    rows = [("electron-beam power", "accelerator, 10 mA at 1.73 MeV"), ("circulating laser power", "enhancement cavity"),
            ("in-band power", "2 % band, collected")]
    panels["ics"] = _panel(
        "ics", "Inverse Compton scattering", ROW_ICS, rows,
        [_chain("compact EUV design point", 1, [pbeam, plaser, _reports(src, pav)], ["assumed", "assumed", "projection"], "design point")],
        hvm=True, reported=2, links=[(0, 2), (1, 2)], factors={1: ""})

    # ---- SSMB: full-bunching coherent power → × b² → stored projection; incoherent floor ---------
    src = S_.ssmb_euv_13nm5()
    dq = _dq(src)
    pfull, b, pcoh, pinc = _need(dq, "SSMB", "power_at_full_bunching", "bunching_factor", "coherent_power", "incoherent_power")
    assert abs(pfull * b * b - pcoh) < 1e-6 * pcoh, "SSMB coherent power ≠ P(b=1)·b²"
    rows = [("coherent power at b = 1", "radiator, full bunching"), (f"coherent power at b = {b:.3f}", "stored design projection"),
            ("incoherent power", "same radiator and current")]
    for value, text in ((b, "0.146"), (b * b, "0.021"), (pcoh / pinc, "597")):
        stated(value, text)
    panels["ssmb"] = _panel(
        "ssmb", "SSMB storage ring", ROW_SSMB, rows,
        [_chain("Tsinghua-class design point (400 MeV, 1 A)", 1, [pfull, _reports(src, pcoh), pinc],
                ["projection", "projection", "projection"], "design point")],
        hvm=True, reported=1, factors={1: f"÷ {pcoh / pinc:.3g}"})

    # ---- Smith–Purcell: ideal coupling → × ε (assumed) → estimate; vdW-crystal anchor ------------
    euv = S_.smith_purcell()
    vdw = S_.smith_purcell(target_wavelength_nm=1.02, grating_period_nm=0.335)
    d_e, d_v = _dq(euv), _dq(vdw)
    e_ideal, e_est, e_rate = _need(d_e, "SP EUV", "ideal_coupling_power_w", "emitted_power_w", "photon_rate_per_na")
    v_ideal, v_est, v_lam, v_ev = _need(d_v, "SP vdW", "ideal_coupling_power_w", "emitted_power_w", "emitted_wavelength_nm", "photon_energy_ev")
    assert abs(v_lam - 1.02) < 0.02, f"vdW-period case emits {v_lam} nm (expected ≈ 1.02 nm)"
    eps = e_est / e_ideal
    vdw_anchor = 80.0 * 10.0 * v_ev * EV_J  # Huang et al. 2023: ~80 photons/s per nA, at 10 nA and this photon energy
    ratio = v_est / vdw_anchor
    assert 3e4 < ratio < 8e4, f"vdW ratio {ratio:.3g} — the caption says ~5×10⁴"
    rows = [("ideal coupling, ε = 1, h = 0", "heuristic scale, not a limit"), (f"estimate at ε = {_sci(eps, 0).replace('1×', '')}", "assumed coupling"),
            ("measured vdW-crystal yield", "Huang 2023, ~80 photons/s per nA")]
    panels["smith-purcell"] = _panel(
        "smith-purcell", "Smith–Purcell grating", ROW_SP, rows,
        [_chain("13.5 nm preset (4.43 nm grating, 30 keV, 10 nA)", 1, [e_ideal, _reports(euv, e_est), None],
                ["projection", "assumed", "assumed"], "13.5 nm"),
         _chain("0.335 nm crystal period (1.02 nm, 1.2 keV)", 2, [v_ideal, v_est, vdw_anchor],
                ["projection", "assumed", "measured"], "crystal")],
        hvm=True, reported=1, links=[(0, 1)], names="start")

    # ---- X-ray tube: beam power → bremsstrahlung → after the Be window → through 1 cm² at 100 mm --
    rows = [("electron-beam power", "V × I on the anode"), ("bremsstrahlung generated", "4π, before the window"),
            ("X-rays after the Be window", "4π-equivalent, E\u00a0≥\u00a01\u00a0keV, + lines"), ("through 1 cm² at 100 mm", "isotropic point source")]
    chains = []
    for j, (anode, label) in enumerate((("W", "W, 60 kV × 30 mA"), ("Mo", "Mo, 50 kV × 40 mA"), ("Cu", "Cu, 40 kV × 40 mA"),
                                        ("Rh", "Rh, 50 kV × 40 mA")), start=1):
        src = S_.xray_tube(anode)
        dq = _dq(src)
        pb, eta_b, pbr, px, pd = _need(dq, f"tube {anode}", "beam_power_w", "bremsstrahlung_efficiency", "bremsstrahlung_power_w",
                                       "xray_power_w", "power_density_at_100mm")
        assert abs(pbr / pb - eta_b) < 1e-9, f"tube {anode}: bremsstrahlung ≠ beam power × η"
        chains.append(_chain(label, j, [pb, pbr, _reports(src, px), pd * 1e-3], ["reported", "reported", "assumed", "assumed"], anode))
    assert all(abs(math.log(mo / rh)) < 0.075 for mo, rh in zip(chains[1]["values"], chains[3]["values"])), "the caption: Mo ≈ Rh"
    panels["xray-tube"] = _panel("xray-tube", "Hard X-ray tube", ROW_TUBE, rows, chains, hvm=False, reported=2)

    # ---- Betatron: X-ray average power → coherent part -------------------------------------------
    src = S_.betatron()
    dq = _dq(src)
    pav, zeta, nsh, emean = _need(dq, "betatron", "average_power_w", "coherent_fraction", "photons_per_shot", "mean_photon_energy_kev")
    rows = [("X-ray average power", "all angles and energies, 10 Hz"), ("coherent part", "× ζ, Kim's form, both planes")]
    for value, text in ((nsh, "8.7e8"), (emean, "2.48"), (zeta, "3.5e-6")):
        stated(value, text)
    panels["betatron"] = _panel(
        "betatron", "Laser-wakefield betatron", ROW_BETATRON, rows,
        [_chain("100 TW-class LWFA preset (200 MeV, 10¹⁹ cm⁻³)", 1, [_reports(src, pav), pav * zeta], ["projection", "projection"], "preset")],
        hvm=False, reported=0, sheet_title="Wakefield betatron")

    # ---- SXRL: peak power → average power (reported anchors) ---------------------------------------
    rows = [("peak power", "pulse energy ÷ pulse duration"), ("average power", "pulse energy × repetition rate")]
    chains = []
    for j, (label, short, src, prov) in enumerate((("Ni-like Ag 13.9 nm (10 µJ × 10 Hz)", "Ag 13.9 nm", S_.sxrl_ag_13nm9(), "reported"),
                                                   ("Ni-like Cd 13.2 nm (0.1 µJ × 10 Hz)", "Cd 13.2 nm", S_.sxrl("cd_13nm2"), "reported"),
                                                   ("Ni-like Mo 18.9 nm (1 µJ × 100 Hz)", "Mo 18.9 nm", S_.sxrl("mo_18nm9"), "reported"),
                                                   ("Ne-like Ar 46.9 nm (13 µJ × 12 Hz)", "Ar 46.9 nm", S_.sxrl_ar_46nm9(), "reported")),
                                                  start=1):
        dq = _dq(src)
        ppk, pav = _need(dq, label, "peak_power_w", "average_power_w")
        chains.append(_chain(label, j, [ppk, _reports(src, pav)], ["assumed", prov], short))
    panels["sxrl"] = _panel("sxrl", "Plasma soft-X-ray laser", ROW_SXRL, rows, chains, hvm=True, reported=1,
                            sheet_title="Soft-X-ray laser")

    # ---- NOON: entangled beam vs the classical laser; the pair rate a 1 s exposure would need ------
    src = S_.entangled_noon()
    dq = _dq(src)
    pph, need = _need(dq, "NOON", "photon_power", "pair_rate_for_1s_bound")
    pair_rate = 1e6  # the factory's default pair_rate_hz (the preset's own input)
    f2 = S_.f2_laser()
    rows = [("entangled beam, photon power", "10⁶ pairs/s × 2 × 7.87 eV"), ("pairs to clear 1 cm² in 1 s", "10²² pairs/s at the loosest cross-section bound"),
            ("classical F₂ laser, for scale", "laser output")]
    stated(need, "1e22")
    panels["noon"] = _panel(
        "noon", "Entangled-photon NOON source", ROW_NOON, rows,
        [_chain("NOON, N = 2, at 157.63 nm", 1, [pph, pph * need / pair_rate, None], ["assumed", "projection", "assumed"], "NOON pairs"),
         _chain("F₂ excimer laser", 2, [None, None, float(f2.average_power_w)], ["assumed", "assumed", "reported"], "F₂ laser")],
        hvm=False, reported=0, links=[(0, 1)], sheet_title="Entangled photons", sheet_planes=(0,))

    # ---- Synchrotron: undulator total → central cone → coherent; LIGA bending magnet per mrad -----
    und, bm = S_.synchrotron_compact_euv(), S_.synchrotron_liga_bending_magnet()
    du, db = _dq(und), _dq(bm)
    ptot, pline, lfrac, zeta, pcoh = _need(du, "undulator", "total_undulator_power", "central_cone_power", "line_power_fraction",
                                           "coherent_fraction", "coherent_power")
    pmrad, pmono = _need(db, "bending magnet", "power_per_mrad", "mono_power_per_mrad")
    rows = [("total undulator power", "all harmonics, all angles"), ("central-cone line power", "first harmonic, the source power"),
            ("coherent power", "× ζ, matched-beta upper bound"), ("white beam, per mrad", "KARA-class bend, 2.5 GeV, 1.5 T"),
            ("monochromatic, per mrad", "0.2 nm, 0.1 % band")]
    for value, text in ((pline, "0.23"), (ptot, "21"), (lfrac, "0.011"), (zeta, "0.089")):
        stated(value, text)
    # the power in the line does not depend on the number of periods, the total is proportional to it
    half = _dq(S_.synchrotron_undulator(num_periods=50))
    assert math.isclose(half["central_cone_power"], pline, rel_tol=1e-9)
    assert math.isclose(half["total_undulator_power"], ptot / 2, rel_tol=1e-9)
    panels["synchrotron"] = _panel(
        "synchrotron", "Synchrotron", ROW_SYNC, rows,
        [_chain("compact EUV undulator (538 MeV, K = 1, N = 100, 200 mA)", 1, [ptot, _reports(und, pline), pcoh, None, None],
                ["assumed", "assumed", "assumed", "assumed", "assumed"], "undulator"),
         _chain("LIGA bending magnet", 2, [None, None, None, pmrad, pmono],
                ["reported", "reported", "reported", "reported", "reported"], "bending magnet")],
        hvm=True, reported=(1, 3), links=[(0, 1), (1, 2), (3, 4)], names=("end", "start"),
        anchors=[(1, 1, 11e-3, "XIL-II, ≈ 11 mW")], anchor_key="measured at the\nsample, PSI XIL-II")

    # ---- XFEL: beam power → FEL power (× efficiency) → on the wafer ----------------------------------
    rows = [("average electron-beam power", "to the dump or recovered"), ("FEL average power", "pulse energy × repetition rate"),
            ("power on the wafer", "model optics train")]
    chains = []
    for j, (label, short, src, prov) in enumerate((("FLASH-class SASE (100 µJ × 1 kHz)", "FLASH", S_.xfel_flash_13nm5(), "reported"),
                                                   ("FERMI-class seeded (20 µJ × 50 Hz)", "FERMI", S_.xfel_fermi_seeded(), "reported"),
                                                   ("CW-SC linac (1 MHz) — projection", "CW-SC", S_.xfel_cw_sc_13nm5(), "projection"),
                                                   ("ERL at 162.5 MHz — projection", "ERL", S_.xfel_erl_13nm5(), "projection")),
                                                  start=1):
        dq = _dq(src)
        pb, pav, eff = _need(dq, label, "beam_power_average", "average_power", "fel_efficiency")
        pw, t, _r = _wafer(src, "euv")
        assert abs(pav / pb - eff) < 1e-6 * eff, f"{label}: FEL power ≠ beam power × efficiency"
        chains.append(_chain(label, j, [pb, _reports(src, pav), pw], ["assumed", prov, "assumed"], short))
    panels["xfel"] = _panel("xfel", "X-ray free-electron laser", ROW_XFEL, rows, chains, hvm=True, reported=1)

    # ---- LPA-FEL: peak beam power → Ming-Xie saturation → × duty → average; the stored pulse energy --
    und_kw = dict(undulator_period_mm=20.0, num_periods=200, peak_current_a=1000.0, norm_emittance_um=0.5, beta_m=1.0)
    p25 = S_.lpa_fel_bella_25nm()
    p420 = S_.lpa_fel(420.0, electron_energy_mev=100.0, undulator_k=1.118, energy_spread_rel=1e-2, rep_rate_hz=1.0,
                      pulse_energy_uj=1.0, **und_kw)
    chains, lam = [], {}
    rows = [("average electron-beam power", "peak beam power × τ × f$_{rep}$"),
            ("saturated FEL average power", "Ming-Xie saturation × τ × f$_{rep}$"),
            ("stored average power", "pulse energy × rate, as modelled")]
    for j, (label, short, src, prov_last) in enumerate((("25 nm / 500 MeV / 1 kHz preset (projection)", "25 nm", p25, "projection"),
                                                        ("420 nm / 100 MeV / 1 Hz (BELLA class; 1 µJ assumed)", "420 nm", p420, "assumed")), start=1):
        dq = _dq(src)
        pb, psat, esat, pav, mx, ratio = _need(dq, label, "beam_power_peak", "saturation_power_3d", "saturation_pulse_energy_3d",
                                               "average_power", "ming_xie_lambda", "energy_spread_over_rho")
        duty = float(src.pulse_duration_fs) * 1e-15 * float(src.rep_rate_hz)
        assert abs(psat * float(src.pulse_duration_fs) * 1e-15 - esat) < 1e-6 * esat, f"{label}: saturation energy ≠ power × τ"
        lam[short] = (mx, ratio)
        chains.append(_chain(label, j, [pb * duty, esat * src.rep_rate_hz, _reports(src, pav)], ["assumed", "projection", prov_last], short))
    for value, text in ((lam["25 nm"][0], "49"), (lam["25 nm"][1], "1.9"), (lam["420 nm"][0], "6")):
        stated(value, text)
    panels["lpa-fel"] = _panel("lpa-fel", "Laser-plasma-accelerator FEL", ROW_LPA, rows, chains, hvm=True, reported=2,
                               links=[(0, 1)], names="start", sheet_title="LPA-FEL")

    # ---- Excimer lasers: output → on the wafer (refractive column) ----------------------------------
    for key, title, row, members in (("duv", "DUV/UV heritage lasers", ROW_DUV, (("ArF 193.368 nm (15 mJ × 6 kHz)", "ArF", S_.arf_laser(), "reported"),
                                                                                  ("KrF 248.3 nm (10 mJ × 4 kHz)", "KrF", S_.krf_laser(), "reported"))),
                                     ("vuv", "VUV excimer lasers", ROW_VUV, (("F₂ 157.63 nm (10 mJ × 4 kHz)", "F₂", S_.f2_laser(), "reported"),
                                                                             ("Ar₂ 126 nm — hypothetical", "Ar₂", S_.ar2_laser(), "projection")))):
        rows = [("laser output", "pulse energy × repetition rate"), ("power on the wafer", "refractive column: optics 0.3, mask 0.9")]
        chains = []
        for j, (label, short, src, prov) in enumerate(members, start=1):
            dq = _dq(src)
            (pav,) = _need(dq, label, "average_power")
            pw, t, _r = _wafer(src, "refractive")
            stated(t, "0.27")
            chains.append(_chain(label, j, [_reports(src, pav), pw], [prov, "assumed"], short))
        panels[key] = _panel(key, title, row, rows, chains, hvm=False, reported=0,
                             sheet_title={"duv": "DUV excimer lasers", "vuv": "VUV excimer lasers"}[key])

    _CHAINS_CACHE = panels
    return panels


# ---- the draw helper ------------------------------------------------------------------------------

#: Left column of a family panel (tick labels and the key above, chain names below), in px.
_NAMES_W = 192
#: One chain in the table under the chart: its value and, below it, the provenance in words.
_CHAIN_ROW_H = 42
#: Provenance classes drawn as filled marks; the others (assumed, projection) are open.
_FILLED = ("measured", "calibrated", "reported")


def _si_decades(lo: float, hi: float, height_px: float) -> list[float]:
    """Decade ticks that read in SI units: every decade where they stand 24 px apart, else every third."""
    a, b = math.log10(lo), math.log10(hi)
    step = 1 if height_px / (b - a) >= 24 else 3
    return [10.0 ** e for e in range(step * math.ceil(a / step), math.floor(b) + 1, step)]


def _factor(ratio: float, plain: bool) -> str:
    """The printed step from one plane to the next: a percentage, or a plain number where it passes 1."""
    if ratio >= 1e3 or ratio < 1e-4:
        return "× " + _sci(ratio, 1).replace("1.0×", "")
    if plain:
        return f"× {ratio:.2f}"
    return f"× {ratio * 100:.{3 if ratio >= 1e-3 else 2}g} %"


def _split_label(label: str) -> tuple[str, str]:
    """``name (detail) — status`` as (name, "detail, status")."""
    name, _sep, status = label.partition(" — ")
    name, _sep, detail = name.partition(" (")
    return name, ", ".join(t for t in (detail.rstrip(")"), status) if t)


def _headings(ground, planes, centre, slot: float, y: float, th: S.Theme) -> float:
    """The plane names over their columns; returns the depth of the deepest one."""
    depth = 0.0
    for x, (name, sub) in zip(centre, planes):
        t = ground.text(x, y, _cap(name), ha="center", va="top", fontsize=S.BASE_PT, fontweight="semibold", color=th.ink,
                        linespacing=1.15)
        h = S.wrap(t, slot - 12) + 5
        t.set_x(min(x, S.COLUMN_PX - 1 - S.text_width(t) / 2))  # one long word may be wider than its column
        t = ground.text(x, y + h, sub, ha="center", va="top", fontsize=S.SMALL_PT, color=th.ink2, linespacing=1.2)
        depth = max(depth, h + S.wrap(t, slot - 10))
    return depth


def _planes(panel: dict) -> tuple[float, list[float]]:
    """(column width, column centres) of a chain's planes, in px."""
    n = len(panel["rows"])
    slot = (S.COLUMN_PX - _NAMES_W) / n
    return slot, [_NAMES_W + (i + 0.5) * slot for i in range(n)]


def _chain_heights(panel: dict, th: S.Theme) -> tuple[float, float, float]:
    """Heights in px of a chain's headings, chart and table."""
    slot, centre = _planes(panel)
    fig, ground = S.canvas(1000)
    depth = _headings(ground, panel["rows"], centre, slot, 0, th)
    plt.close(fig)
    n = len(panel["chains"])
    return depth, 168 + 14 * n * (n > 1), _CHAIN_ROW_H * n


def chain_draw(panel: dict, th: S.Theme):
    """One family's power chain under its name and grade."""
    top = 40
    fig, ground = S.canvas(top + sum(_chain_heights(panel, th)) + 28)
    ground.text(0, 14, panel["title"], fontsize=S.TITLE_PT, fontweight="semibold", color=th.ink)
    S.chip(ground, _grade(panel["row"]), (S.COLUMN_PX - 5, 9.5), th, ha="right")
    _put_chain(fig, ground, panel, top, th)
    return fig


def _put_chain(fig, ground, panel: dict, top: float, th: S.Theme) -> None:
    """Planes from left to right, power falling on a log axis, and under it a table that gives every value
    with its provenance in words and the factor that leads to the next plane."""
    planes, chains = panel["rows"], panel["chains"]
    n = len(planes)
    slot, centre = _planes(panel)
    depth, chart_h, _table_h = _chain_heights(panel, th)
    chart_y = top + depth + 14
    table_y = chart_y + chart_h + 14
    _headings(ground, planes, centre, slot, top, th)
    for x in centre:
        ground.plot([x, x], [chart_y - 4, table_y - 6], color=th.grid, lw=S.HAIR_PT, zorder=0)

    # ---- the chart
    ax = S.place(fig, _NAMES_W, chart_y, S.COLUMN_PX - _NAMES_W, chart_h)
    S.style_axes(ax, th, grid="y")
    ax.spines["bottom"].set_visible(False)
    ax.set_yscale("log")
    vals = [v for c in chains for v in c["values"] if v] + [a[2] for a in panel["anchors"]]
    lo, hi = min(vals), max(vals)
    if panel["hvm"]:
        hi = max(hi, HVM_BAND_W[1])
        ax.axhspan(*HVM_BAND_W, color=_band(th), zorder=0, lw=0)
    pad = 0.06 * math.log10(hi / lo) + 0.12
    ax.set_ylim(lo * 10 ** -pad, hi * 10 ** pad)
    ax.set_xlim(0, n)
    ax.set_xticks([])
    ticks = _si_decades(*ax.get_ylim(), chart_h)
    ax.set_yticks(ticks, [_fmt_w(t) for t in ticks])
    ax.minorticks_off()
    bottom, ceiling = ax.get_ylim()
    same = (ceiling / bottom) ** (1.5 / chart_h)  # values closer than this factor stand within 1.5 px of each other

    def on_top(ch, other, plane: int) -> bool:
        a, b = ch["values"][plane], other["values"][plane]
        return bool(a and b) and max(a, b) < same * min(a, b)

    for j, ch in enumerate(chains):
        colour = th.s(ch["slot"])
        for a, b in panel["links"]:
            if ch["values"][a] and ch["values"][b]:
                # a line that runs on top of an earlier one is dashed, so that both colours show
                covers = any(on_top(ch, other, a) and on_top(ch, other, b) for other in chains[:j])
                ax.plot([a + 0.5, b + 0.5], [ch["values"][a], ch["values"][b]], color=colour, lw=S.LINE_PT, zorder=3,
                        linestyle=(0, (4, 4)) if covers else "-", dash_capstyle="butt")
        for i, v in enumerate(ch["values"]):
            if v:
                S.dot(ax, [i + 0.5], [v], colour, th, zorder=4, filled=ch["prov"][i] in _FILLED, size_px=9.0)
    for side, dx in (("start", -11), ("end", 11)):
        names = []
        for ch, at in zip(chains, panel["names"]):
            if at == side:
                i = (min if side == "start" else max)(i for i, v in enumerate(ch["values"]) if v)
                names.append((i + 0.5, ch["values"][i], ch["short"]))
        if names:
            S.end_labels(ax, names, th, dx_px=dx, ha="right" if dx < 0 else "left", color=th.ink)
    for plane, slot_no, value, text in panel["anchors"]:
        side = 1 if plane == n - 1 else -1  # into the free half of the column
        x = plane + 0.5 + side * 18 / slot
        S.dot(ax, [x], [value], th.s(slot_no), th, marker="D", size_px=8.0, zorder=5)
        S.note(ax, (x, value), text, th, dx_px=9 * side)

    # ---- the key, in the free corner beside the axis
    entries = [("o", True, "measured, calibrated\nor of a reported\norder of magnitude"), ("o", False, "assumed\nor projected")]
    if panel["anchors"]:
        entries.append(("D", True, panel["anchor_key"]))
    if panel["hvm"]:
        entries.append((None, True, "production need at\nintermediate focus,\n250 W to 1 kW"))
    y = chart_y + 8
    for marker, filled, text in entries:
        if marker:
            S.dot(ground, [6], [y], th.ink2, th, marker=marker, filled=filled, size_px=9.0 if marker == "o" else 8.0)
        else:
            ground.add_patch(Rectangle((0, y - 5), 12, 10, facecolor=_band(th), edgecolor="none"))
        ground.text(20, y - 7, text, va="top", fontsize=S.SMALL_PT, color=th.ink2, linespacing=1.2)
        y += 22 + 14.2 * text.count("\n")

    # ---- the table
    plain = {a: any(ch["values"][a] and ch["values"][b] and ch["values"][b] > 0.95 * ch["values"][a] for ch in chains)
             for a, b in panel["links"]}
    for j, ch in enumerate(chains):
        y = table_y + j * _CHAIN_ROW_H
        ground.plot([0, S.COLUMN_PX], [y, y], color=th.grid, lw=S.HAIR_PT)
        S.dot(ground, [6], [y + 13.5], th.s(ch["slot"]), th, size_px=9.0)
        name, detail = _split_label(ch["label"])
        ground.text(20, y + 18, name, fontsize=S.BASE_PT, color=th.ink)
        ground.text(20, y + 34, detail, fontsize=S.SMALL_PT, color=th.ink2)
        for i, v in enumerate(ch["values"]):
            if v:
                ground.text(centre[i], y + 18, _fmt_w(v), ha="center", fontsize=S.BASE_PT, color=th.ink)
                ground.text(centre[i], y + 34, ch["prov"][i], ha="center", fontsize=S.SMALL_PT, color=th.ink2)
        for a, b in panel["links"]:
            va, vb = ch["values"][a], ch["values"][b]
            if va and vb and b == a + 1:
                ground.text((centre[a] + centre[b]) / 2, y + 18, panel["factors"].get(a, _factor(vb / va, plain[a])),
                            ha="center", fontsize=S.SMALL_PT, color=th.ink2)


def _band(th: S.Theme) -> str:
    """Fill of the 250 W to 1 kW band: visible on the surface, behind every mark."""
    return S.mix(th.surface, th.ink2, 0.2 if th.name == "dark" else 0.13)


def _cap(text: str) -> str:
    """Sentence case for a heading; a symbol or an abbreviation keeps its form."""
    return text if text[:2].isupper() or not text[0].isalpha() else text[0].upper() + text[1:]


def _panel_compute(key: str):
    def compute(fast: bool):  # noqa: ARG001 - the chains need no sampling
        return _all_chains()[key]

    compute.__name__ = f"chain_{key.replace('-', '_')}_compute"
    return compute


# Family panels: page, alt, caption. The table in the figure gives every value and its provenance; the caption gives
# what the table cannot (the assumption the result rests on, what the model leaves out) and ends in the family's
# matrix grade, resolved through model_rows.
_PANEL_PAGES = {
    "lpp": ("sources/lpp.md",
            "Six laser-produced-plasma chains on a log power axis, from drive laser through in-band emission into 2π and "
            "intermediate focus to the wafer, with a table of every value: the tin CO₂ chain reaches 250 W at intermediate focus, "
            "the NXE:3800E class 500 W, the Gd and Tb 6.x nm projections about 12 W.",
            "<strong>Of six LPP chains, only CO₂-driven tin reaches the production band.</strong> The three factors are the "
            "conversion efficiency, the transport to the intermediate focus and the optics to the wafer. The transport, 19.4 %, "
            "is calibrated on the NXE:3400B's published 250 W and reused for every chain, which is optimistic for Gd and Tb. An "
            "étendue fraction of 1 and the optics trains are assumed. "
            "<em>Model: Laser-produced plasma ✅ (🔶 CE defaults, étendue; 🧪 Gd/Tb power) · Dose-limited wafer throughput 🔶.</em>"),
    "dpp": ("sources/dpp.md",
            "The Sn LDP and Xe DPP chains on a log power axis, from electrical input through in-band emission into 2π, collected "
            "power and power at intermediate focus to the wafer, with a table of every value: 360 W into 2π becomes 34 W at "
            "intermediate focus for tin, 10 W becomes 0.7 W for xenon.",
            "<strong>Of 360 W at a tin discharge, 34 W reach the intermediate focus.</strong> Only the emission into 2π sr is a "
            "reported value; the grey band applies at the intermediate focus, not to that column. Efficiencies known to an "
            "order of magnitude imply the electrical input. Pinch size, collector, illuminator étendue and the optics to the "
            "wafer are assumptions. "
            "<em>Model: Discharge-produced plasma 🔶 · Dose-limited wafer throughput 🔶.</em>"),
    "hhg": ("sources/hhg.md",
            "The neon 13.56 nm and argon 29.6 nm HHG presets on a log power axis: an assumed driver power times an "
            "order-of-magnitude conversion efficiency gives 0.90 µW and 30 µW, each below the record curve at its photon "
            "energy and far below the 250 W to 1 kW band.",
            "<strong>An assumed driver, an order-of-magnitude efficiency, a record curve beside it.</strong> The harmonic power is "
            "driver power × conversion efficiency (±1 decade); the diamond is the engine's record curve at that photon energy, "
            "interpolated between measured records at 30 and 92 eV; both presets stay below it. The band marks what a production source delivers at intermediate focus, more than "
            "eight decades above the neon preset. "
            "<em>Model: High-harmonic generation ✅ (🔶 harmonic intensities).</em>"),
    "ics": ("sources/inverse-compton.md",
            "The inverse-Compton design point on a log power axis: 17 kW of electron-beam power and 1 MW of circulating laser power "
            "produce 71 µW in the 2 % band, 3.5 million times short of the 250 W to 1 kW band drawn behind it.",
            "<strong>Two large inputs, one small output.</strong> The output follows from the Thomson cross-section for two "
            "beams that collide head-on at 10 µm spots, and counts only the light inside the 2 % Mo/Si band. The beam and "
            "cavity numbers are the design point's own assumptions; no operating Compton source has produced EUV. "
            "<em>Model: Inverse Compton scattering 🧪.</em>"),
    "ssmb": ("sources/ssmb.md",
             "The SSMB design point on a log power axis: 47 kW of coherent power at full bunching, times an assumed bunching factor "
             "squared, gives the stored 1 kW projection, with the 1.7 W incoherent floor of the same radiator below it.",
             "<strong>1 kW rests on b² = 0.021.</strong> The projection needs a bunching factor b of 0.146 on every turn, which "
             "no SSMB experiment has shown at any EUV harmonic: the two tests lasted one turn each, at 1064 nm. Without "
             "bunching, the same radiator would give 1.7 W. The powers are at the radiator, the production need at the "
             "intermediate focus. "
             "<em>Model: SSMB storage ring 🧪.</em>"),
    "smith-purcell": ("sources/smith-purcell.md",
                      "The Smith–Purcell preset and a crystal-period case on a log power axis: the ideal-coupling scale, the estimate at "
                      "an assumed coupling of 0.001, and the measured van-der-Waals-crystal yield, which the crystal-period estimate "
                      "exceeds by about fifty thousand times.",
                      "<strong>Sub-nanowatts, and the measured anchor is fifty thousand times lower still.</strong> The power estimate is "
                      "photons per electron α·ε·N·exp(−h/h_int) × beam current × photon energy with ε = 10⁻³ assumed; the measured "
                      "van-der-Waals-crystal X-ray yield (~80 photons/s per nA) sits about 5 × 10⁴ below the estimate at the crystal period. "
                      "Smith–Purcell emission has been demonstrated only to ~230 nm. "
                      "<em>Model: Smith–Purcell free-electron grating 🧪.</em>"),
    "xray-tube": ("sources/xray-tube.md",
                  "The W, Mo, Cu and Rh tube presets on a log power axis, from electron-beam power through bremsstrahlung and "
                  "the X-rays after the beryllium window to the power through 1 cm² at 100 mm, with a table of every value: 1.8 kW of "
                  "beam power becomes 8.9 W of X-rays and 7 mW per cm² at the mask plane.",
                  "<strong>Ninety-nine percent of the beam heats the anode.</strong> Behind the window the power can rise: the "
                  "characteristic lines are added there, and the beryllium takes only soft photons. Mo and Rh, both at 2 kW, stay "
                  "within about 7 % of each other, so their lines coincide. Both yields are empirical, "
                  "the continuum's good to about 20 %, the lines' to a factor of two or three. Backscatter, the heel effect and "
                  "anode self-absorption, which removes much of the soft continuum, are neglected. "
                  "<em>Model: Hard X-ray tube 🔶 (✅ lines, edges, Duane–Hunt, Be window).</em>"),
    "betatron": ("sources/betatron.md",
                 "The laser-wakefield betatron preset on a log power axis: 3.5 µW of average X-ray power at 10 Hz and its coherent part "
                 "near twelve picowatts.",
                 "<strong>Microwatts of keV X-rays, incoherent.</strong> 8.7 × 10⁸ photons per shot at a mean energy of 2.48 keV, "
                 "ten times a second, give 3.5 µW; the K = 8.3 wiggler regime leaves a coherent fraction of 3.5 × 10⁻⁶. The preset "
                 "is illustrative within published ranges, not a specific machine; it feeds LIGA as a synchrotron-like spectrum, not "
                 "projection imaging. "
                 "<em>Model: Laser-wakefield betatron X-rays 🧪.</em>"),
    "sxrl": ("sources/soft-xray-laser.md",
             "Four plasma soft-X-ray-laser presets on a log power axis, from peak power to average power, with a table of every value: "
             "pulses of 11 kW to 2 MW become averages of 1 µW to 0.16 mW at 10 to 100 Hz.",
             "<strong>Peak power is not average power.</strong> Pulse energy ÷ duration gives the kW–MW peaks; pulse energy × repetition "
             "rate the averages, which reproduce the reported orders of magnitude (the Ar and Mo pulse–rate splits are published; the Ag "
             "and Cd splits and all durations are assumptions). "
             "<em>Model: Plasma soft-X-ray laser ✅ (🔶 assumed splits, no gain).</em>"),
    "noon": ("sources/entangled-photon.md",
             "The entangled NOON source on a log power axis: 2.5 picowatts of photon power at a million pairs per second, the "
             "25 kW-equivalent pair rate a one-second exposure would need at the cross-section bound, and a 40 W F₂ laser for scale.",
             "<strong>Picowatts against a 40 W laser.</strong> A million pairs per second of N = 2 photons at 157.63 nm is 2.5 pW; "
             "clearing 1 cm² in one second at the loosest independent ETPA cross-section bound (10⁻²³ cm²) would need 10²² pairs per "
             "second, 10¹⁶ times as many, and no such source exists. The classical dose is 2.4 × 10¹⁶ photons/cm² at 30 mJ/cm². "
             "<em>Model: Entangled-photon (NOON) source 🧪.</em>"),
    "synchrotron": ("sources/synchrotron.md",
                    "Two storage-ring sources on a log power axis: the compact EUV undulator from 21 W of total radiated power to 0.23 W "
                    "in the central-cone line and 21 mW of coherent power, and the LIGA bending magnet's 20 W per mrad of white beam and "
                    "8 mW per mrad after the monochromator.",
                    "<strong>A storage ring spends its watts across harmonics, angles and modes.</strong> The undulator's first "
                    "harmonic holds 0.23 W in its natural line for any number of periods, 1.1 % of the total with this preset's "
                    "100. At most 9 % of the line is coherent: the bound assumes matched beta functions, which real lattices "
                    "miss. The bending magnet is another machine, counted per horizontal mrad. "
                    "<em>Model: Synchrotron (bending magnet / undulator) ✅ (🔶 coherence bound).</em>"),
    "xfel": ("sources/xfel.md",
             "Four FEL presets on a log power axis, from average electron-beam power through FEL output to the wafer, with a table of "
             "every value: FLASH-class 0.1 W and FERMI-class 1 mW are reported-class values, the CW-SC 135 W and ERL 10.5 kW are design "
             "projections.",
             "<strong>The beam power that a kilowatt FEL would need.</strong> FEL efficiency ≈ ρ at saturation turns 51 W of average "
             "beam power into FLASH's 0.1 W and would turn 7.8 MW into the ERL design's 10.5 kW; the CW-SC and ERL presets are "
             "projections, their machine parameters illustrative of each class, not specifications. The step to the wafer assumes the "
             "ten-mirror Mo/Si train. "
             "<em>Model: XFEL (SASE / seeded) ✅ (🧪 CW-SC and ERL presets) · Dose-limited wafer throughput 🔶.</em>"),
    "lpa-fel": ("sources/lpa-fel.md",
                "The 25 nm projection and the 420 nm BELLA-class LPA-FEL on a log power axis: average electron-beam power, the "
                "Ming-Xie saturated FEL average power and the stored average power; the 25 nm beam's 1 % energy spread would "
                "saturate at 17 µW average while the stored 5 mW is an assumption.",
                "<strong>The gain physics and the stored number disagree at 25 nm.</strong> The energy spread is 1.9 times the "
                "Pierce parameter, so the Ming-Xie fit leaves no practical gain: saturation would average 17 µW, while the "
                "preset stores an assumed 5 mW. The 420 nm beam is marginal but can lase, consistent with BELLA's "
                "demonstration; its 1 µJ is assumed. Both beams are illustrative, not BELLA's. "
                "<em>Model: LPA-FEL 🔶.</em>"),
    "duv": ("sources/duv-heritage.md",
            "The ArF and KrF excimer presets on a log power axis: 90 W and 40 W of laser output become 24 W and 11 W on the wafer "
            "through the refractive column's transmission.",
            "<strong>Representative excimer outputs, one transmission factor.</strong> Pulse energy × repetition rate gives the laser "
            "output; the refractive column (optics 0.3 × mask 0.9, an assumption) the power on the wafer. The Hg g/h/i lamps carry no "
            "power model and are not drawn. "
            "<em>Model: DUV/UV heritage ✅ (🔶 parameters) · Dose-limited wafer throughput 🔶.</em>"),
    "vuv": ("sources/vuv-excimer.md",
            "The F₂ preset and the hypothetical Ar₂ preset on a log power axis: 40 W and 5 W of laser output become 11 W and 1.4 W on "
            "the wafer through the refractive column's transmission.",
            "<strong>The F₂ chain, and a laser that does not exist.</strong> Pulse energy × repetition rate gives the output; the "
            "refractive column (optics 0.3 × mask 0.9, an assumption) the power on the wafer. The Ar₂ preset is a projection: a "
            "line-narrowed Ar₂ laser has never been built. "
            "<em>Model: VUV excimer ✅ (🧪 Ar₂) · Dose-limited wafer throughput 🔶.</em>"),
}

_PANEL_ROWS = {
    "lpp": {"Laser-produced plasma": ROW_LPP, "Dose-limited wafer throughput": ROW_TP},
    "dpp": {"Discharge-produced plasma": ROW_DPP},
    "hhg": {}, "ics": {}, "ssmb": {}, "smith-purcell": {}, "betatron": {}, "noon": {},
    "xray-tube": {"Hard X-ray tube": ROW_TUBE},
    "sxrl": {"Plasma soft-X-ray laser": ROW_SXRL},
    "synchrotron": {},
    "xfel": {},
    "lpa-fel": {},
    "duv": {"DUV/UV heritage": ROW_DUV},
    "vuv": {"VUV excimer": ROW_VUV},
}

for _key, (_page, _alt, _caption) in _PANEL_PAGES.items():
    register(FigureSpec(
        name=f"sources-power-chain-{_key}",
        group="sources",
        compute=_panel_compute(_key),
        draw=chain_draw,
        alt=_alt,
        caption=_caption,
        pages=(_page,),
        extra={"model_rows": _PANEL_ROWS[_key]},
    ))


# ---- the composite (sources/index.md) -------------------------------------------------------------

#: The page's order: lasers, plasmas, accelerators, then the design points and the table-top sources.
_COMPOSITE_ORDER = ("duv", "vuv", "lpp", "dpp", "synchrotron", "xfel", "lpa-fel", "ssmb", "ics", "smith-purcell",
                    "hhg", "sxrl", "xray-tube", "betatron", "noon")
_COMPOSITE_ROW_H = 19
_COMPOSITE_GAP = 9


def composite_compute(fast: bool):  # noqa: ARG001
    panels = _all_chains()
    assert set(panels) == set(_COMPOSITE_ORDER), "composite order ≠ panel set"
    return panels


def composite_draw(panels: dict, th: S.Theme):
    """Every chain of every family on one power axis: a row per chain, a mark per plane, the power the code
    reports emphasised and printed."""
    names_x, plot_x, plot_w = 196, 306, 392
    top = 26
    nrows = {k: sum(1 for c in panels[k]["chains"] if c["values"][panels[k]["reported"][c["short"]]]) for k in _COMPOSITE_ORDER}
    plot_h = sum(nrows.values()) * _COMPOSITE_ROW_H + (len(nrows) - 1) * _COMPOSITE_GAP + 6
    fig, ground = S.canvas(top + plot_h + 98)
    ax = S.place(fig, plot_x, top, plot_w, plot_h)
    S.style_axes(ax, th, grid="x")
    ax.spines["left"].set_visible(False)
    ax.set_xscale("log")
    ax.set_xlim(3e-14, 3e7)
    ax.set_ylim(plot_h, 0)
    ticks = [10.0 ** e for e in range(-12, 7, 3)]
    ax.set_xticks(ticks, [""] * len(ticks))
    ax.minorticks_off()
    ax.set_yticks([])
    fig.canvas.draw()
    for y in (top - 11, top + plot_h + 17):
        for t in ticks:
            x = ax.transData.transform((t, 0))[0] * S.LOGICAL_DPI / fig.dpi
            ground.text(x, y, _fmt_w(t), fontsize=S.SMALL_PT, color=th.ink2, ha="center")
    ground.text(0, top - 11, "Source family", fontsize=S.SMALL_PT, color=th.ink2)
    ground.text(names_x, top - 11, "Chain", fontsize=S.SMALL_PT, color=th.ink2)
    ground.text(S.COLUMN_PX, top - 11, "In the code", fontsize=S.SMALL_PT, color=th.ink2, ha="right")
    y = 3.0
    colour, faint = th.s(1), S.mix(th.surface, th.s(1), 0.55)
    for k in _COMPOSITE_ORDER:
        panel = panels[k]
        block = nrows[k] * _COMPOSITE_ROW_H
        if panel["hvm"]:
            ax.add_patch(Rectangle((HVM_BAND_W[0], y - _COMPOSITE_GAP / 2), HVM_BAND_W[1] - HVM_BAND_W[0],
                                   block + _COMPOSITE_GAP, facecolor=_band(th), edgecolor="none", zorder=0.5))
        ground.plot([0, S.COLUMN_PX], [top + y - _COMPOSITE_GAP / 2] * 2, color=th.grid, lw=S.HAIR_PT)
        S.chip(ground, _grade(panel["row"]), (4, top + y + _COMPOSITE_ROW_H / 2), th, word=False)
        ground.text(25, top + y + _COMPOSITE_ROW_H / 2 + 4.5, panel["sheet_title"], fontsize=S.SMALL_PT,
                    fontweight="semibold", color=th.ink)
        for ch in panel["chains"]:
            i_rep = panel["reported"][ch["short"]]
            if not ch["values"][i_rep]:
                continue
            yc = y + _COMPOSITE_ROW_H / 2
            pts = [(i, v, p) for i, (v, p) in enumerate(zip(ch["values"], ch["prov"])) if v and i in panel["sheet_planes"]]
            ax.plot([min(v for _i, v, _p in pts), max(v for _i, v, _p in pts)], [yc, yc], color=faint, lw=S.LINE_PT * 0.75, zorder=2)
            for i, v, p in pts:
                if i == i_rep:
                    S.dot(ax, [v], [yc], colour, th, filled=p in _FILLED, zorder=5, size_px=9.5)
                else:
                    S.dot(ax, [v], [yc], faint, th, filled=p in _FILLED, zorder=3, size_px=6.5, markeredgecolor=faint)
            ground.text(names_x, top + yc + 4.5, ch["short"], fontsize=S.SMALL_PT, color=th.ink2)
            ground.text(S.COLUMN_PX, top + yc + 4.5, _fmt_w(ch["values"][i_rep]) + ("/mrad" if ch["short"] == "bending magnet" else ""),
                        fontsize=S.SMALL_PT, color=th.ink, ha="right")
            y += _COMPOSITE_ROW_H
        y += _COMPOSITE_GAP
    # ---- the key under the axis: the planes, what a filled mark means, the grades
    y1, y2, y3 = (top + plot_h + dy for dy in (38, 62, 86))
    for y, marks in ((y1, ((9.5, colour, True, "power the code reports"), (6.0, faint, True, "the other planes of the chain"))),
                     (y2, ((9.5, th.ink2, True, "measured, calibrated or of a reported order of magnitude"),
                           (9.5, th.ink2, False, "assumed or projected")))):
        x = 10.0  # under the grades of the first column
        for size, c, filled, text in marks:
            S.dot(ground, [x], [y - 4], c, th, filled=filled, size_px=size)
            t = ground.text(x + 11, y, text, fontsize=S.SMALL_PT, color=th.ink2)
            x += 11 + S.text_width(t) + 24
        if y == y1:
            ground.add_patch(Rectangle((x - 6, y - 9), 12, 10, facecolor=_band(th), edgecolor="none"))
            ground.text(x + 11, y, "production need at intermediate focus, 250 W to 1 kW", fontsize=S.SMALL_PT, color=th.ink2)
    x = 5.0
    for slug in ("implemented", "simplified", "theoretical"):
        chip = S.chip(ground, slug, (x, y3 - 4), th)
        x += S.text_width(chip) + 8
    return fig


register(FigureSpec(
    name="sources-power-chain",
    group="sources",
    kind="sheet",
    compute=composite_compute,
    draw=composite_draw,
    alt="Dot rows on one log power axis, 0.1 pW to 10 MW, for the power chains of the fifteen source pages, the power "
        "the code reports at each row's end and the 250 W to 1 kW band behind the 13.5 nm families: only tin LPP reaches "
        "it on demonstrated machines; table-top sources sit at microwatts to picowatts.",
    caption="<strong>Every source family's watts, from the machine to the plane the code reports.</strong> Each row "
            "is one chain, each mark one plane of it. The planes differ from family to family (laser output, into 2π "
            "sr, intermediate focus, wafer), so compare orders of magnitude, not percent. The bending magnet's mark "
            "is its white beam per mrad of horizontal angle. "
            "<em>Grades copied from the matrix.</em>",
    pages=("sources/index.md",),
))


# ---- site-watts-waterfall: the IF → wafer → wafers-per-hour stage -------------------------------------


def watts_compute(fast: bool):  # noqa: ARG001
    huv = native()
    S_ = huv.SourceConfig
    src = S_.lpp_sn_13nm5()
    r = src.wafer_throughput(TP_DOSE)
    assert r is not None
    p_if = float(r["source_power_w"])
    t_opt, t_mask = float(r["optics_transmission"]), float(r["mask_efficiency"])
    p_w = float(r["power_at_wafer_w"])
    assert abs(p_if * t_opt * t_mask - p_w) < 1e-9 * p_w, "power at wafer ≠ IF × optics × mask"
    assert abs(t_opt - 0.70 ** 10) < 1e-9, "the EUV preset is ten mirrors at 0.70"
    area = float(r["exposed_area_cm2"])
    energy_j = TP_DOSE * 1e-3 * area
    t_exp, t_tot = float(r["exposure_time_per_wafer_s"]), float(r["total_time_per_wafer_s"])
    overhead = t_tot - t_exp
    fields = int(r["fields_per_wafer"])
    wph = float(r["wafers_per_hour"])
    assert abs(3600.0 / t_tot - wph) < 1e-6 * wph
    # the same chain for the stated 1 kW target: the model's factors applied to 1000 W, checked against the engine
    p1k = HVM_BAND_W[1]
    chain1k = dict(p_if=p1k, p_w=p1k * t_opt * t_mask, t_exp=t_exp * p_if / p1k)
    chain1k["t_tot"] = chain1k["t_exp"] + overhead
    chain1k["wph"] = 3600.0 / chain1k["t_tot"]
    probe = S_.ssmb(average_power_w=p1k).wafer_throughput(TP_DOSE)
    assert probe is not None and abs(probe["wafers_per_hour"] - chain1k["wph"]) < 1e-6 * chain1k["wph"], \
        "the 1 kW arithmetic differs from the engine's wafer_throughput at 1 kW"
    assert abs(probe["power_at_wafer_w"] - chain1k["p_w"]) < 1e-9 * chain1k["p_w"]
    for value, text in ((t_exp, "5.0"), (chain1k["t_exp"], "1.25"), (wph, "154"), (chain1k["wph"], "183"),
                        (3600.0 / overhead, "196")):  # the caption, the alt text and the playground's throughput page
        stated(value, text)
    for value, text in ((t_exp / t_tot, "0.2"), (chain1k["wph"] / wph, "1.2")):  # the caption's two fifths
        stated(value, text)
    return {
        "p_if": p_if, "p_mirrors": p_if * t_opt, "p_w": p_w, "t_opt": t_opt, "t_mask": t_mask, "area": area,
        "energy_j": energy_j, "t_exp": t_exp, "t_field": 0.1 * fields, "t_wafer": overhead - 0.1 * fields, "t_tot": t_tot,
        "wph": wph, "fields": fields, "dose": TP_DOSE, "scan_mm_s": float(r["dose_limited_scan_speed_mm_s"]),
        "k": chain1k,
    }


def watts_draw(d, th: S.Theme):
    """(a) the chain from intermediate focus to the wafer, (b) the time budget per wafer it leaves."""
    k = d["k"]
    panel = _panel(
        "watts", "", ROW_TP,
        [("in-band power at IF", "what every datasheet quotes"), ("after ten mirrors", "0.70 each"), ("on the wafer", "0.65 reflective mask")],
        [_chain("Sn LPP (NXE:3400B)", 1, [d["p_if"], d["p_mirrors"], d["p_w"]], ["measured", "assumed", "assumed"], "250 W"),
         _chain("stated target (1 kW)", 2, [k["p_if"], k["p_if"] * d["t_opt"], k["p_w"]], ["projection"] * 3, "1 kW")],
        hvm=False, reported=0)
    top_b = 40 + sum(_chain_heights(panel, th)) + 28 + 26
    fig, ground = S.canvas(top_b + 154)
    S.heading(ground, 0, 14, "(a) From intermediate focus to the wafer", th)
    S.heading(ground, 0, top_b + 14, f"(b) Time per wafer at {d['dose']:.0f} mJ/cm²", th)
    _put_chain(fig, ground, panel, 40, th)

    x0, y0, w, h = _NAMES_W, top_b + 54, S.COLUMN_PX - _NAMES_W - 170, 72
    ax = S.place(fig, x0, y0, w, h)
    S.style_axes(ax, th, grid="x")
    t_max = math.ceil(d["t_tot"] / 5) * 5
    ax.set_xlim(0, t_max)
    ax.set_ylim(h, 0)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xticks(range(0, t_max + 1, 5), [f"{t} s" if t else "0" for t in range(0, t_max + 1, 5)])
    greys = (S.mix(th.surface, th.ink2, 0.5), S.mix(th.surface, th.ink2, 0.28))
    for j, (watts, slot_no, t_exp, t_tot, wph) in enumerate((("250 W", 1, d["t_exp"], d["t_tot"], d["wph"]),
                                                            ("1 kW", 2, k["t_exp"], k["t_tot"], k["wph"]))):
        y = 18 + 36 * j
        at = 0.0
        for v, colour in ((t_exp, th.s(slot_no)), (d["t_field"], greys[0]), (d["t_wafer"], greys[1])):
            ax.add_patch(Rectangle((at, y - 10), v, 20, facecolor=colour, edgecolor=th.surface, linewidth=S.RING_PT, zorder=3))
            at += v
        ground.text(0, y0 + y + 4.5, f"{watts} at intermediate focus", fontsize=S.SMALL_PT, color=th.ink)
        ground.text(S.COLUMN_PX, y0 + y + 4.5, f"{t_tot:.1f} s, {wph:.0f} wafers per hour", fontsize=S.SMALL_PT, color=th.ink, ha="right")
    # the parts are named once, over the first bar
    px = w / t_max
    for at, ha, text in ((0.0, "left", f"exposure {d['t_exp']:.1f} s"),
                         (d["t_exp"] + d["t_field"] / 2, "center", f"{d['fields']} fields × 0.1 s"),
                         (d["t_exp"] + d["t_field"] + d["t_wafer"] / 2, "center", f"wafer overhead {d['t_wafer']:.0f} s")):
        ground.text(x0 + at * px, y0 - 2, text, fontsize=S.SMALL_PT, color=th.ink2, ha=ha)
    return fig


register(FigureSpec(
    name="site-watts-waterfall",
    group="sources",
    compute=watts_compute,
    draw=watts_draw,
    alt="Power from 250 W at intermediate focus through ten mirrors at 0.70 and a 0.65 mask to 4.6 W on the "
        "wafer, with the 1 kW target beside it, and the time budget per wafer at 30 mJ/cm²: 5.0 s of exposure plus "
        "18.4 s of overheads give 154 wafers per hour, 183 at 1 kW.",
    caption="<strong>Overheads, not watts, cap the model near 196 wafers per hour.</strong> With 250 W at "
            "intermediate focus, exposure takes about a fifth of the time per wafer; stepping between fields and "
            "changing wafers take the rest. The stated 1 kW target, four times the light, therefore gives only a "
            "fifth more wafers. The mirror, mask and overhead values are model assumptions, not a vendor's. "
            "<em>Model: Dose-limited wafer throughput 🔶.</em>",
    pages=("future/accelerator-light-sources.md", "future/stochastic-frontier.md"),
))


# ===========================================================================
# Coherence → pupil fill
# ===========================================================================

SIGMA_CORE = 0.05
COH_NA = 0.33
COH_LAM = 13.5


def _bridge(zeta: np.ndarray) -> np.ndarray:
    """``sigma_from_coherence``: clamp(σ_core / √ζ, σ_core, 1); ζ ≤ 0 → 1."""
    z = np.asarray(zeta, dtype=float)
    out = np.where(z > 0, np.clip(SIGMA_CORE / np.sqrt(np.where(z > 0, z, 1.0)), SIGMA_CORE, 1.0), 1.0)
    return out


def coherence_compute(fast: bool):
    huv = native()
    S_ = huv.SourceConfig
    # (a) the bridge and the presets that use it
    coherent = (("Undulator", S_.synchrotron_compact_euv()), ("HHG Ne", S_.hhg_ne_13nm5()), ("XFEL FLASH", S_.xfel_flash_13nm5()),
                ("ICS", S_.ics_compact_euv_13nm5()), ("SSMB", S_.ssmb_euv_13nm5()), ("SXRL Ag", S_.sxrl_ag_13nm9()))
    points = []
    for label, src in coherent:
        zeta = src.transverse_coherence_fraction
        shape, sigma = src.illumination[0], float(src.illumination[1])
        assert shape == "coherent_gaussian", f"{label}: expected a coherent_gaussian pupil, got {shape}"
        assert abs(float(_bridge(np.array([zeta]))[0]) - sigma) < 1e-9, f"{label}: bridge σ ≠ the preset's pupil σ"
        points.append({"label": label, "zeta": float(zeta), "sigma": sigma})
    tophat = []
    for label, src in (("F₂ excimer", S_.f2_laser()), ("Sn LPP", S_.lpp_sn_13nm5())):
        shape, sigma = src.illumination[0], float(src.illumination[1])
        assert shape == "conventional", f"{label}: expected a conventional pupil"
        tophat.append({"label": label, "sigma": sigma})
    # (b) the fills the engine receives
    n = 61 if fast else 101
    ext = 1.0
    fills = []
    for label, src in (("F₂ excimer", S_.f2_laser()), ("Sn LPP", S_.lpp_sn_13nm5()), ("Undulator", S_.synchrotron_compact_euv()),
                       ("HHG Ne", S_.hhg_ne_13nm5()), ("XFEL FLASH", S_.xfel_flash_13nm5())):
        fills.append({"label": label, "fill": np.asarray(src.pupil_fill(n, ext)), "sigma": float(src.illumination[1])})
    # (c) contrast vs pitch at 13.5 nm, NA 0.33, for a σ 0.05 Gaussian fill and conventional σ 0.7 / 0.9
    optics = huv.OpticsConfig(numerical_aperture=COH_NA, flare_fraction=0.0)
    pitches = np.arange(20.0, 64.1, 3.0 if fast else 1.0)
    sources = {
        "Gaussian σ 0.05": S_.lpp_sn_13nm5().with_illumination("coherent_gaussian", SIGMA_CORE),
        "conventional σ 0.7": S_.lpp_sn_13nm5(0.7),
        "conventional σ 0.9": S_.lpp_sn_13nm5(0.9),
    }
    curves = {}
    for label, src in sources.items():
        vals = []
        for p in pitches:
            mask = huv.MaskConfig.line_space(p / 2, p)
            grid = mask.commensurate_grid(128, 0.5)
            eng = huv.SimulationEngine(src, optics, mask, grid=grid, **FINE)
            vals.append(eng.compute_aerial_image(0.0).image_contrast())
        curves[label] = np.array(vals)
    coh_cut = COH_LAM / COH_NA
    # physics: the σ 0.9 fill images past the σ 0.7 cutoff, and nothing images below λ/(NA(1+σ))
    c07, c09 = curves["conventional σ 0.7"], curves["conventional σ 0.9"]
    cut07, cut09 = COH_LAM / (COH_NA * 1.7), COH_LAM / (COH_NA * 1.9)
    assert c09[(pitches > cut09 + 1.0) & (pitches < cut07 - 0.5)].max() > 0.05, "σ 0.9 should still image between its cutoff and σ 0.7's"
    assert c07[pitches < cut07 - 1.0].max() < 0.05, "no contrast below λ/(NA(1+σ)) for σ 0.7"
    return {"points": points, "tophat": tophat, "fills": fills, "ext": ext, "pitches": pitches, "curves": curves,
            "coh_cut": coh_cut, "cut07": cut07, "cut09": cut09}


def coherence_draw(d, th: S.Theme):
    """(a) the bridge with every coherent preset on it, (b) the fills it leads to, (c) what they image."""
    fig, ground = S.canvas(760)
    left, right = 40, 10
    # (a) the bridge: straight on two log axes, flat where it is clamped
    ax = S.place(fig, left, 46, S.COLUMN_PX - left - 212, 190)
    S.style_axes(ax, th)
    ax.set_xscale("log")
    ax.set_yscale("log")
    z = np.logspace(-3, 0, 300)
    ax.plot(z, _bridge(z), color=th.s(1), zorder=3)
    for p in d["points"]:
        S.dot(ax, [p["zeta"]], [p["sigma"]], th.s(2), th, zorder=4)
    S.end_labels(ax, [(p["zeta"], p["sigma"], f"{p['label']}: ζ {p['zeta']:.2g}, σ {p['sigma']:.3f}") for p in d["points"]], th,
                 column=1.0, dx_px=22)
    for t in d["tophat"]:
        ax.axhline(t["sigma"], color=th.s(3), linewidth=S.LINE_PT, zorder=2)
        ax.annotate(f"{t['label']}, σ {t['sigma']:.1f}", (1.0, t["sigma"]), xycoords=ax.get_yaxis_transform(), xytext=(22 * S.PX, 0),
                    textcoords="offset points", va="center", fontsize=S.SMALL_PT, color=th.ink2)
    S.limit_line(ax, SIGMA_CORE, th, f"σ$_{{core}}$ = {SIGMA_CORE}", axis="y", where=0.01, side="right", va="bottom")
    ax.set_xlim(1e-3, 1.0)
    ax.set_ylim(0.042, 1.15)
    ax.set_xticks([1e-3, 1e-2, 0.1, 1.0], ["0.001", "0.01", "0.1", "1"])
    ax.set_yticks([0.05, 0.1, 0.2, 0.5, 1.0], ["0.05", "0.1", "0.2", "0.5", "1"])
    ax.minorticks_off()
    ax.set_xlabel("Transverse coherence fraction ζ")
    ax.set_ylabel("Pupil σ handed to the engine")
    ax.set_title("(a) From coherence to pupil: σ = σ$_{core}$/√ζ, clamped to σ$_{core}$ … 1")
    # (b) the fills, cut at the pupil rim
    top_b, size = 316, 118
    S.heading(ground, left, top_b, "(b) The fills the engine receives; the rim is NA", th)
    cmap = S.field_cmap()
    x = left
    for f in d["fills"]:
        bx = S.place(fig, x, top_b + 14, size, size)
        S.bare(bx)
        e = d["ext"]
        im = bx.imshow(f["fill"], origin="lower", extent=[-e, e, -e, e], cmap=cmap, vmin=0,
                       vmax=max(float(np.max(f["fill"])), 1e-12), interpolation="bilinear")
        rim = plt.Circle((0, 0), 1.0, facecolor="none", edgecolor=th.axis, linewidth=S.HAIR_PT * 1.3)
        bx.add_patch(rim)
        im.set_clip_path(rim)
        bx.set_xlim(-1.03, 1.03)
        bx.set_ylim(-1.03, 1.03)
        ground.text(x + size / 2, top_b + size + 30, f["label"], fontsize=S.SMALL_PT, color=th.ink, ha="center")
        ground.text(x + size / 2, top_b + size + 46, f"σ = {f['sigma']:.3f}", fontsize=S.SMALL_PT, color=th.ink2, ha="center")
        x += size + (S.COLUMN_PX - left - right - 5 * size) / 4
    # (c) contrast against pitch
    cx = S.place(fig, left, 570, S.COLUMN_PX - left - right, 146)
    S.style_axes(cx, th)
    for slot, (label, curve) in enumerate(d["curves"].items(), start=1):
        cx.plot(d["pitches"], curve, color=th.s(slot), zorder=3, label=label)
    S.limit_line(cx, d["coh_cut"], th, f"λ/NA = {d['coh_cut']:.1f} nm", where=0.45, side="right")
    S.limit_line(cx, d["cut07"], th, f"λ/(NA·1.7) = {d['cut07']:.1f} nm", side="right")
    S.limit_line(cx, d["cut09"], th, f"λ/(NA·1.9) = {d['cut09']:.1f} nm")
    cx.set_xlim(d["pitches"][0] - 9, d["pitches"][-1])
    cx.set_ylim(0, 1.0)
    cx.set_yticks([0, 0.5, 1.0])
    cx.set_xlabel("Pitch of 1:1 lines (nm)")
    cx.set_ylabel("Aerial-image contrast")
    cx.set_title("(c) What they image at 13.5 nm, NA 0.33")
    S.key(cx)
    return fig


register(FigureSpec(
    name="sources-coherence-to-pupil",
    group="sources",
    compute=coherence_compute,
    draw=coherence_draw,
    alt="The coherence-to-sigma bridge curve with six coherent presets on it, five pupil-fill maps from a wide excimer disc to "
        "the near-coherent FEL core, and contrast versus pitch at 13.5 nm and NA 0.33, where the sigma 0.05 core stops at "
        "lambda over NA and the sigma 0.9 disc images down to 21.5 nm.",
    caption="<strong>Coherent sources get small pupil fills, and their contrast cuts off at λ/NA.</strong> (a) The "
            "Gaussian–Schell heuristic σ = σ_core/√ζ, a bookkeeping bridge rather than a mode decomposition, at every "
            "preset's ζ; (b) the fills the engine receives; (c) their imaging at 13.5 nm, NA 0.33, where the discs "
            "cut off at λ/(NA(1+σ)). <em>Model: Illumination pupil fills ✅ · Synchrotron (bending magnet / undulator) "
            "✅ (🔶 coherence bound) · High-harmonic generation ✅ (🔶 harmonic intensities) · XFEL (SASE / seeded) ✅ (🧪 CW-SC and "
            "ERL presets) · Inverse Compton scattering 🧪 · SSMB storage ring 🧪 · Hopkins imaging (factorized "
            "TCC/SOCS) ✅.</em>",
    pages=("sources/index.md",),
    requires=("spectrum", "pupil_fill"),
))


# ===========================================================================
# Synchrotron physics
# ===========================================================================


def synchrotron_compute(fast: bool):
    huv = native()
    S_ = huv.SourceConfig
    und = S_.synchrotron_compact_euv()
    dq = _dq(und)
    lam0 = float(und.wavelength_nm)
    fwhm_pm = float(und.bandwidth_pm)
    n_periods = 100
    assert abs(fwhm_pm - 0.8859 * lam0 * 1e3 / n_periods) < 1e-3 * fwhm_pm, "sinc² FWHM = 0.8859 λ/(nN)"
    samples = np.array(und.spectrum())
    # (b) F_n(K), Q_n(K) from the engine for n = 1, 3, 5
    ks = np.linspace(0.1, 3.0, 15 if fast else 59)
    harmonics = {}
    for n in (1, 3, 5):
        fn, qn = [], []
        for k in ks:
            d_ = _dq(S_.synchrotron_undulator(k=float(k), harmonic=n))
            fn.append(d_["harmonic_factor_fn"])
            qn.append(d_["harmonic_factor_qn"])
        harmonics[n] = (np.array(fn), np.array(qn))
    assert abs(harmonics[1][0][np.argmin(abs(ks - 1.0))] - dq["harmonic_factor_fn"]) < 1e-6 or fast
    # (c) ζ per plane vs emittance, and the compact-ring point
    eps = np.logspace(-2, 2, 12 if fast else 41)
    zeta_plane = np.array([_dq(S_.synchrotron_undulator(emittance_x_nm_rad=float(e), emittance_y_nm_rad=float(e)))["coherent_fraction_x"]
                           for e in eps])
    ring = {"ex": 10.0, "ey": 0.1, "zx": dq["coherent_fraction_x"], "zy": dq["coherent_fraction_y"], "z": dq["coherent_fraction"]}
    assert abs(ring["zx"] * ring["zy"] - ring["z"]) < 1e-9
    photon_emit = lam0 / (4 * math.pi)
    z_unit = _dq(S_.synchrotron_undulator(emittance_x_nm_rad=1.0, emittance_y_nm_rad=1.0))["coherent_fraction_x"]
    assert abs(z_unit - photon_emit / (1.0 + photon_emit)) < 1e-6, "ζ(ε) = (λ/4π)/(ε + λ/4π)"  # at ε = 1 exactly, in every mode
    # (d) the LIGA white beam: the universal bending-magnet shape S(E/E_c) at the preset's critical energy, scaled to the
    # engine's absolute flux at the 0.2 nm selection; integrated over all energies it must give back the engine's power
    # per mrad, which the engine derives independently (e γ⁴ I / 6π ε₀ ρ)
    from fig_sources_b import bm_universal_shape  # noqa: PLC0415  (the K_{5/3} integral the betatron figure checks against the engine)

    bm = S_.synchrotron_liga_bending_magnet()
    db = _dq(bm)
    ec, e_sel_ev, f_sel, p_mrad, p_mono = _need(db, "LIGA bending magnet", "critical_energy", "photon_energy",
                                                "flux_per_mrad_at_selection", "power_per_mrad", "mono_power_per_mrad")
    e_sel = e_sel_ev * 1e-3
    y = np.logspace(-3, math.log10(30.0), 200 if fast else 600)
    s_y = bm_universal_shape(y)
    s_sel = float(bm_universal_shape(np.array([e_sel / ec]))[0])
    flux = f_sel * s_y / s_sel  # photons/s/mrad/0.1 % BW, per mrad of horizontal angle, integrated over the vertical
    kev_j = 1.602176634e-16
    # per 0.1 % BW → per unit ln E is × 1000; power = ∫ 1000 F(E) E d(ln E) = 1000 (F_sel / S_sel) E_c ∫ S(y) dy
    p_int = 1000.0 * f_sel / s_sel * ec * np.trapezoid(s_y, y) * kev_j
    assert abs(p_int / p_mrad - 1) < 5e-3, (p_int, p_mrad, "the scaled S(E/E_c) does not integrate to the engine's power per mrad")
    assert abs(f_sel * e_sel * kev_j / p_mono - 1) < 1e-6, "mono power ≠ selection flux × photon energy (0.1 % band)"
    outer = np.sort(100 * samples[:, 1] / samples[:, 1].sum())[:-1]
    for value, text in ((outer.min(), "0.8"), (outer.max(), "0.9"), (ring["z"], "0.089"), (f_sel, "8.0e12"),
                        (f_sel * e_sel * kev_j * 1e3, "7.98"), (p_int, "19.8")):  # the page's numbers; "less than 1 %" in the caption
        stated(value, text)
    return {"lam0": lam0, "fwhm_pm": fwhm_pm, "samples": samples, "ks": ks, "harmonics": harmonics, "eps": eps, "zeta": zeta_plane,
            "ring": ring, "photon_emit": photon_emit, "n_periods": n_periods,
            "line_power": dq["central_cone_power"], "total_power": dq["total_undulator_power"],
            "bm": {"ec": ec, "e": y * ec, "flux": flux, "e_sel": e_sel, "f_sel": f_sel, "p_mrad": p_mrad, "p_int": p_int,
                   "lam_sel_nm": float(bm.wavelength_nm)}}


def synchrotron_draw(d, th: S.Theme):
    """(a) the sampled line, (b) the harmonic factors, (c) the coherence bound, (d) the bending-magnet spectrum."""
    fig, _ground = S.canvas(590)
    w, h = 336, 190
    ax, bx = S.place(fig, 34, 48, w, h), S.place(fig, 436, 48, w - 22, h)
    cx, dx = S.place(fig, 34, 352, w, h), S.place(fig, 436, 352, w, h)
    # (a) the sampled line over the analytic sinc²
    S.style_axes(ax, th)
    dl = np.linspace(-300, 300, 1201)  # pm
    x = d["n_periods"] * dl * 1e-3 / d["lam0"]
    ax.plot(dl, np.sinc(x) ** 2, color=th.s(1), zorder=3)
    at = (d["samples"][:, 0] - d["lam0"]) * 1e3
    rel = d["samples"][:, 1] / d["samples"][:, 1].max()
    ax.vlines(at, 0, rel, color=th.s(2), linewidth=S.LINE_PT, zorder=4)
    S.dot(ax, at, rel, th.s(2), th, zorder=5)
    S.note(ax, (at.max() / 2, 0.02), "the five samples\nthe engine\nimages with", th, dx_px=0, dy_px=70, ha="left", leader=True)
    half = d["fwhm_pm"] / 2
    ax.annotate("", (-half, 0.5), (half, 0.5), arrowprops=dict(arrowstyle="<->", color=th.ink2, lw=S.HAIR_PT, shrinkA=0, shrinkB=0,
                                                              mutation_scale=7))
    S.note(ax, (-half, 0.5), f"FWHM\n{d['fwhm_pm']:.2f} pm", th, dx_px=-8)
    ax.set_xlim(-310, 310)
    ax.set_ylim(0, 1.08)
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_xlabel("λ − λ₁ (pm)")
    ax.set_ylabel("Relative intensity")
    ax.set_title(f"(a) The natural line at {d['lam0']:.3f} nm, N = {d['n_periods']}")
    # (b) F_n and Q_n: colour is the harmonic, the dash is the flux factor
    S.style_axes(bx, th)
    ends = []
    for slot, n in enumerate((1, 3, 5), start=1):
        fn, qn = d["harmonics"][n]
        bx.plot(d["ks"], fn, color=th.s(slot), zorder=3)
        bx.plot(d["ks"], qn, color=th.s(slot), linewidth=S.LINE_PT, linestyle=(0, (1.6, 1.6)), dash_capstyle="butt", zorder=3)
        ends += [(d["ks"][-1], fn[-1], f"$F_{n}$"), (d["ks"][-1], qn[-1], f"$Q_{n}$")]
    S.end_labels(bx, ends, th, dx_px=6)
    S.limit_line(bx, 1.0, th, "the preset,\nK = 1")
    bx.set_xlim(0, 3)
    bx.set_ylim(0, 1.0)
    bx.set_yticks([0, 0.5, 1.0])
    bx.set_xlabel("Undulator strength K")
    bx.set_ylabel("Harmonic factor")
    bx.set_title("(b) $F_n$ brightness, $Q_n$ flux (dashed)")
    # (c) ζ against emittance
    S.style_axes(cx, th)
    cx.set_xscale("log")
    cx.plot(d["eps"], d["zeta"], color=th.s(1), zorder=3)
    r = d["ring"]
    S.limit_line(cx, d["photon_emit"], th, f"λ/4π = {d['photon_emit']:.2f} nm·rad", side="right")
    S.limit_line(cx, r["z"], th, f"both planes: {r['z']:.4f}", axis="y", where=0.01, side="right", va="bottom")
    for eps, zeta, plane, off in ((r["ey"], r["zy"], "vertical", (-8, -14)), (r["ex"], r["zx"], "horizontal", (6, 15))):
        S.dot(cx, [eps], [zeta], th.s(2), th, zorder=4)
        S.note(cx, (eps, zeta), f"{plane},\nζ = {zeta:.3f}", th, *off)
    cx.set_xlim(1e-2, 1e2)
    cx.set_ylim(0, 1.0)
    cx.set_yticks([0, 0.5, 1.0])
    cx.set_xticks([0.01, 0.1, 1, 10, 100], ["0.01", "0.1", "1", "10", "100"])
    cx.minorticks_off()
    cx.set_xlabel("Geometric emittance ε (nm·rad)")
    cx.set_ylabel("Coherent fraction ζ")
    cx.set_title(f"(c) Coherent fraction at {d['lam0']:.1f} nm")
    # (d) the bending-magnet spectrum of the LIGA preset
    b = d["bm"]
    ec, peak = b["ec"], b["flux"].max()
    S.style_axes(dx, th)
    dx.set_xscale("log")
    dx.set_yscale("log")
    dx.axvspan(0.1 * ec, 8.0 * ec, color=th.band, zorder=0, lw=0)
    S.note(dx, (0.1 * ec, peak * 2.4e-4), "0.1 to 8 $E_c$:\nwindow of the\nLIGA model", th, dx_px=-8, va="bottom")
    dx.plot(b["e"], b["flux"], color=th.s(1), zorder=3)
    S.limit_line(dx, ec, th, f"$E_c$ = {ec:.2f} keV", side="right", where=0.99)
    S.dot(dx, [b["e_sel"]], [b["f_sel"]], th.s(2), th, zorder=4)
    S.note(dx, (b["e_sel"], b["f_sel"]), f"{b['lam_sel_nm']:g} nm\nselection", th, dx_px=-9, dy_px=-9)
    dx.set_xlim(0.03, 150)
    dx.set_ylim(peak * 1e-4, peak * 12)
    dx.set_xticks([0.1, 1, 10, 100], ["0.1", "1", "10", "100"])
    dx.minorticks_off()
    dx.set_xlabel("Photon energy (keV)")
    dx.set_ylabel("Flux (photons/s/mrad/0.1 % BW)")
    dx.set_title("(d) The bending magnet behind LIGA")
    return fig


register(FigureSpec(
    name="sources-synchrotron-physics",
    group="sources",
    compute=synchrotron_compute,
    draw=synchrotron_draw,
    alt="Four synchrotron panels: sample weights on the sinc-squared undulator line, harmonic factors F and Q against K "
        "for n = 1, 3, 5, the matched-beta coherent fraction against emittance (compact ring at 0.089), and the LIGA "
        "bending-magnet flux spectrum falling away above its 6.23 keV critical energy.",
    caption="<strong>What the synchrotron model derives from the machine.</strong> The line in (a) is that of a beam "
            "without emittance or energy spread; its outer four samples weigh less than 1 % each. (c) is an upper "
            "bound on the coherent fraction, for matched beta functions and an illustrative ring. (d) is the "
            "universal bending-magnet spectrum, scaled to the engine's flux at 0.2 nm. "
            "<em>Model: Synchrotron (bending magnet / undulator) ✅ (🔶 coherence bound) · Machine-parameter physics "
            "layer ✅.</em>",
    pages=("sources/synchrotron.md",),
))


# ===========================================================================
# XFEL SASE statistics
# ===========================================================================


def _gamma_pdf(x: np.ndarray, m: float) -> np.ndarray:
    """Gamma(M) pulse-energy pdf in units of ⟨E⟩: M^M/Γ(M) x^(M−1) e^(−Mx)."""
    x = np.asarray(x, dtype=float)
    out = np.zeros_like(x)
    pos = x > 0
    out[pos] = np.exp(m * math.log(m) - math.lgamma(m) + (m - 1) * np.log(x[pos]) - m * x[pos])
    return out


def xfel_compute(fast: bool):
    huv = native()
    S_ = huv.SourceConfig
    presets = (("FLASH-class SASE", S_.xfel_flash_13nm5(), "sase"), ("CW-SC linac SASE (projection)", S_.xfel_cw_sc_13nm5(), "sase"),
               ("ERL SASE (projection)", S_.xfel_erl_13nm5(), "sase"), ("FERMI-class seeded", S_.xfel_fermi_seeded(), "seeded"))
    rows = []
    for label, src, mode in presets:
        dq = _dq(src)
        (m,) = _need(dq, label, "longitudinal_modes")
        rms = float(src.shot_to_shot_rms)
        if mode == "sase":
            assert abs(rms - 1 / math.sqrt(m)) < 1e-9, f"{label}: shot_to_shot_rms ≠ 1/√M"
        else:
            assert m == 1.0 and abs(rms - 0.02) < 1e-9, f"{label}: seeded preset should report M = 1 and the residual 2 %"
        tp = src.wafer_throughput(TP_DOSE)
        assert tp is not None
        rows.append({"label": label, "mode": mode, "m": float(m), "rms": rms, "ppp": float(tp["pulses_per_point"]),
                     "wph": float(tp["wafers_per_hour"])})
    x = np.linspace(0, 3.0, 61 if fast else 601)
    return {"rows": rows, "x": x, "n": np.logspace(0, 5, 200)}


def xfel_draw(d, th: S.Theme):
    """(a) pulse-energy statistics, (b) how they average out, and the four presets' numbers in a table."""
    fig, ground = S.canvas(436)
    ax, bx = S.place(fig, 34, 46, 336, 210), S.place(fig, 436, 46, 336, 210)
    S.style_axes(ax, th)
    x = d["x"]
    rows = []
    for slot, r in enumerate(d["rows"], start=1):
        colour = th.s(slot)
        if r["mode"] == "sase":
            ax.plot(x, _gamma_pdf(x, r["m"]), color=colour, zorder=3)
        else:
            ax.axvline(1.0, color=colour, linewidth=S.LINE_PT, zorder=3)
        eff = r["rms"] / math.sqrt(r["ppp"])
        filled = "projection" not in r["label"]
        bx.plot(d["n"], r["rms"] / np.sqrt(d["n"]), color=colour, zorder=3)
        S.dot(bx, [r["ppp"]], [eff], colour, th, zorder=4, filled=filled)
        mark = {"color": colour} if filled else {"markerfacecolor": th.surface, "markeredgecolor": colour, "markeredgewidth": 1.6 * S.PX}
        rows.append((mark, [r["label"], f"{r['m']:.2g}", f"{r['rms'] * 100:.0f} %", f"{r['ppp']:,.0f}", f"{eff * 100:.2g} %"]))
    S.note(ax, (1.0, 1.62), "FERMI, seeded:\na line at ⟨E⟩", th, dx_px=8)
    for at, name in (((0.22, 0.75), "FLASH"), ((0.38, 1.02), "CW-SC"), ((0.64, 1.45), "ERL")):
        S.note(ax, at, name, th)
    ax.set_xlim(0, 3)
    ax.set_ylim(0, 1.8)
    ax.set_yticks([0, 0.5, 1.0, 1.5])
    ax.set_xlabel("Pulse energy E / ⟨E⟩")
    ax.set_ylabel("Probability density")
    ax.set_title("(a) Energy of one pulse")
    S.style_axes(bx, th)
    bx.set_xscale("log")
    bx.set_yscale("log")
    bx.set_xlim(1, 1e5)
    bx.set_ylim(1e-5, 1.0)
    bx.set_yticks([1e-4, 1e-2, 1], ["0.01 %", "1 %", "100 %"])
    bx.set_xticks([1, 100, 1e4], ["1", "100", "10,000"])
    bx.minorticks_off()
    S.note(bx, (d["rows"][0]["ppp"], d["rows"][0]["rms"] / math.sqrt(d["rows"][0]["ppp"])), "each preset's pulses\nper point", th,
           dx_px=8, dy_px=24, ha="center")
    bx.set_xlabel("Pulses integrated per exposure point N")
    bx.set_ylabel("Rms dose jitter σ/√N")
    bx.set_title("(b) Dose jitter after N pulses")
    S.table(ground, 312, [(0, "left", "Preset"), (400, "right", "Modes M"), (520, "right", "Rms per pulse"),
                          (648, "right", "Pulses per point"), (S.COLUMN_PX, "right", "Rms at the wafer")], rows, th)
    return fig


register(FigureSpec(
    name="sources-xfel-sase-statistics",
    group="sources",
    compute=xfel_compute,
    draw=xfel_draw,
    alt="Gamma-distribution pulse-energy densities for the FLASH-class, CW-SC and ERL SASE presets with 3, 6 and 16 "
        "longitudinal modes and the seeded FERMI preset as a line, then the effective dose jitter falling as one over root N "
        "with each preset's pulses per exposure point marked between 6,000 and 42,000.",
    caption="<strong>SASE jitter, and how the scanner averages it away.</strong> (a) A pulse holds M independent "
            "longitudinal modes, so its energy follows a Gamma distribution of relative width 1/√M; a seeded FEL "
            "keeps a residual 2 %. (b) The N pulses that expose one point of the wafer, 6,000 to 42,000 in the "
            "throughput model, divide that jitter by √N. These are model statistics, not measured FLASH shots. "
            "<em>Model: XFEL (SASE / seeded) ✅ (🧪 CW-SC and ERL presets) · Dose-limited wafer throughput 🔶.</em>",
    pages=("sources/xfel.md",),
))


# ===========================================================================
# LPA-FEL: can it lase?
# ===========================================================================

LPA_UNDULATOR = dict(undulator_period_mm=20.0, num_periods=200, peak_current_a=1000.0, norm_emittance_um=0.5, beta_m=1.0)
LPA_MACHINES = (("25 nm / 500 MeV (projection)", 25.0, 500.0, 1.672, 1000.0, 5.0), ("420 nm / 100 MeV (BELLA class)", 420.0, 100.0, 1.118, 1.0, 1.0))


def lpa_compute(fast: bool):
    huv = native()
    S_ = huv.SourceConfig
    spreads = np.logspace(-4, math.log10(3e-2), 10 if fast else 37)
    machines = []
    for label, lam, e_mev, k, rep, euj in LPA_MACHINES:
        lsat, lam_mx, rho, lu = [], [], None, None
        for sd in spreads:
            src = S_.lpa_fel(lam, electron_energy_mev=e_mev, undulator_k=k, energy_spread_rel=float(sd), rep_rate_hz=rep,
                             pulse_energy_uj=euj, **LPA_UNDULATOR)
            dq = _dq(src)
            a, b, rho, lu = _need(dq, label, "saturation_length_3d", "ming_xie_lambda", "pierce_parameter_1d", "undulator_length")
            lsat.append(a)
            lam_mx.append(b)
        lsat, lam_mx = np.array(lsat), np.array(lam_mx)
        assert np.all(np.diff(lsat) > 0), f"{label}: L_sat,3D must grow with the energy spread"
        machines.append({"label": label, "lam": lam, "lsat": lsat, "lambda": lam_mx, "rho": rho, "lu": lu})
    preset = _dq(S_.lpa_fel_bella_25nm())
    pts = []
    for label, lam, e_mev, k, rep, euj, sd in ((f"1 % → {preset['saturation_length_3d']:.0f} m", 25.0, 500.0, 1.672, 1000.0, 5.0, 1e-2),
                                               ("0.1 %", 25.0, 500.0, 1.672, 1000.0, 5.0, 1e-3),
                                               ("420 nm at 1 %", 420.0, 100.0, 1.118, 1.0, 1.0, 1e-2)):
        dq = _dq(S_.lpa_fel(lam, electron_energy_mev=e_mev, undulator_k=k, energy_spread_rel=sd, rep_rate_hz=rep, pulse_energy_uj=euj,
                            **LPA_UNDULATOR))
        pts.append({"label": label if "→" in label else f"{label} → {dq['saturation_length_3d']:.1f} m", "sd": sd,
                    "lsat": dq["saturation_length_3d"], "lambda": dq["ming_xie_lambda"], "machine": 0 if lam == 25.0 else 1})
    assert abs(pts[0]["lsat"] - preset["saturation_length_3d"]) < 1e-3 * preset["saturation_length_3d"], \
        "the 25 nm sweep at 1 % does not reproduce the preset's saturation_length_3d"
    assert abs(preset["energy_spread_over_rho"] - 1e-2 / machines[0]["rho"]) < 1e-3 * preset["energy_spread_over_rho"], \
        "the sweep's ρ differs from the preset's"
    return {"spreads": spreads, "machines": machines, "points": pts, "preset_ratio": preset["energy_spread_over_rho"]}


def lpa_draw(d, th: S.Theme):
    """(a) the undulator the beam would need, (b) the Ming-Xie degradation, both against the energy spread."""
    fig, ground = S.canvas(384)
    ax, bx = S.place(fig, 46, 86, 324, 250), S.place(fig, 448, 86, 324, 250)
    for axis in (ax, bx):
        S.style_axes(axis, th)
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.set_xlim(1e-4, 3e-2)
        axis.set_xticks([1e-4, 1e-3, 1e-2], ["0.01 %", "0.1 %", "1 %"])
        axis.set_xlabel("Relative energy spread $σ_δ$")
    for slot, m in enumerate(d["machines"], start=1):
        ax.plot(d["spreads"], m["lsat"], color=th.s(slot), zorder=3)
        bx.plot(d["spreads"], m["lambda"], color=th.s(slot), zorder=3)
        for axis in (ax, bx):  # the spread that equals ρ: a short mark on the axis, in the beam's colour
            axis.plot([m["rho"]], [0.0], transform=axis.get_xaxis_transform(), linestyle="none", marker="^", markersize=9 * S.PX,
                      markerfacecolor=th.s(slot), markeredgecolor=th.surface, markeredgewidth=S.HAIR_PT, clip_on=False, zorder=7)
    S.limit_line(ax, d["machines"][0]["lu"], th, f"the {d['machines'][0]['lu']:g} m undulator", axis="y", where=1.0, va="top")
    S.limit_line(bx, 5.0, th, "Λ ≈ 5: no practical gain above", axis="y", where=0.01, side="right", va="bottom")
    for p in d["points"]:
        first = p["machine"] == 0
        beside = dict(dx_px=-9) if first and p["sd"] > 5e-3 else dict(dy_px=8) if first else dict(dx_px=9, dy_px=-4)
        above = beside if first else dict(dx_px=-9, dy_px=2)  # clear of the limit just below the point
        for axis, value, text, off in ((ax, p["lsat"], f"{p['lsat']:.0f} m" if p["lsat"] > 100 else f"{p['lsat']:.1f} m", beside),
                                       (bx, p["lambda"], f"{p['lambda']:.2g}", above)):
            S.dot(axis, [p["sd"]], [value], th.s(p["machine"] + 1), th, zorder=4, filled=not first)
            S.note(axis, (p["sd"], value), text, th, color=th.ink, **off)
    ax.set_ylim(1, 1e4)
    ax.set_yticks([1, 10, 100, 1e3, 1e4], ["1", "10", "100", "1,000", "10,000"])
    ax.set_ylabel("Saturation length $L_{sat,3D}$ (m)")
    ax.set_title("(a) Undulator needed to saturate")
    bx.set_ylim(0.1, 2e3)
    bx.set_yticks([0.1, 1, 10, 100, 1e3], ["0.1", "1", "10", "100", "1,000"])
    bx.set_ylabel("Ming-Xie Λ (3D gain-length degradation)")
    bx.set_title("(b) Can it lase?")
    for axis in (ax, bx):
        axis.minorticks_off()
    S.key_row(ground, 46, 12, [*(S.swatch(th.s(k), th) for k in (1, 2)), S.swatch(th.ink2, th, "^")],
              [*(f"{m['label']}" for m in d["machines"]), "where the spread equals the Pierce parameter ρ"])
    return fig


register(FigureSpec(
    name="sources-lpa-fel-energy-spread",
    group="sources",
    compute=lpa_compute,
    draw=lpa_draw,
    alt="Two log-log panels against relative energy spread for the 25 nm and 420 nm LPA-FEL beams: the Ming-Xie saturation "
        "length rising past the 4 m undulator to 186 m at 1 percent for 25 nm, and the degradation parameter crossing the "
        "no-gain line near 5, with the preset points marked.",
    caption="<strong>At 25 nm a 1 % energy spread leaves no practical gain; 0.1 % would restore it.</strong> The 420 "
            "nm beam is marginal at 1 % but can lase, as LPA-FELs have done at that wavelength. The curves are 1D "
            "theory with the Ming-Xie fit; well above Λ ≈ 5 they say only that there is no practical gain. Both beams "
            "are illustrative, not BELLA's. "
            "<em>Model: LPA-FEL 🔶.</em>",
    pages=("sources/lpa-fel.md",),
))


# ===========================================================================
# The power landscape (published values + presets), panel order: 13.5 nm first
# ===========================================================================


def _csv_family(row) -> str | None:
    cls = row["class"]
    lam = float(row["wavelength_nm"])
    if abs(lam - 13.5) > 0.5:
        return None
    if "LPP" in cls:
        return "Sn LPP"
    if "DPP" in cls or "LDP" in cls:
        return "Discharge plasma"
    if "ERL" in cls:
        return "ERL FEL"
    if "SSMB" in cls or "microbunching" in cls:
        return "SSMB"
    if "Synchrotron" in cls:
        return "Storage-ring undulator"
    if "FEL" in cls or "linac" in cls.lower():
        return "Linac FEL"
    if "HHG" in cls:
        return "HHG"
    if "ICS" in cls or "Compton" in cls:
        return "Inverse Compton"
    if "X-ray laser" in cls:
        return "Soft-X-ray laser"
    return None


def landscape_compute(fast: bool):
    huv = native()
    rows = []
    with open(CSV_PATH, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            lo, hi = float(r["power_w_low"]), float(r["power_w_high"])
            rows.append({
                "id": int(r["id"]), "label": r["machine_or_paper"], "cls": r["class"],
                "lam": float(r["wavelength_nm"]), "lo": lo, "hi": hi,
                "projected": r["status"].upper().startswith("PROJECTED"),
                "at_source": "AT THE SOURCE" in r["plane_or_definition"].upper(),
                "family13": _csv_family(r),
            })
    assert len(rows) == 51, f"the dataset has {len(rows)} rows; the caption says 51"
    presets = []
    for key, factory, label, fam, status in PRESETS:
        src = factory(huv.SourceConfig)
        power = src.average_power_w
        if power is None and key == "noon":
            power = src.derived_quantity("photon_power")
        span = None
        if key.startswith("tube"):
            spec = src.xray_spectrum(200)
            e = np.array([p[0] for p in spec])
            span = (HC_EV_NM / 1e3 / e.max(), HC_EV_NM / 1e3 / e.min())
        if key == "betatron":
            ec = src.derived_quantity("critical_energy_kev")
            span = (HC_EV_NM / 1e3 / (8 * ec), HC_EV_NM / 1e3 / (0.1 * ec))  # photon_spectrum window [0.1, 8] E_c
        presets.append({"key": key, "label": label, "family13": fam, "status": status,
                        "lam": src.wavelength_nm, "power": power, "span": span})
    return {"rows": rows, "presets": presets}


def _draw_csv_point(ax, x, r, th, y=None):
    """One published value (a circle, a square for a discharge plasma) with its range; ``y`` puts it on a row."""
    blue = th.s(1)
    marker = "s" if r["at_source"] else "o"
    value = math.sqrt(r["lo"] * r["hi"])
    if r["hi"] > r["lo"]:
        xs, ys = ([r["lo"], r["hi"]], [y, y]) if y is not None else ([x, x], [r["lo"], r["hi"]])
        ax.plot(xs, ys, color=blue, linewidth=S.LINE_PT, zorder=2, clip_on=False)
    S.dot(ax, [value if y is not None else x], [y if y is not None else value], blue, th, marker=marker, filled=not r["projected"],
          size_px=8.4 if marker == "o" else 7.6)


def _draw_preset(ax, x, y, p, th):
    S.dot(ax, [x], [y], th.s(2), th, marker="D", filled=p["status"] == "measured", size_px=7.4, zorder=4)


def landscape_draw(d, th: S.Theme):
    """(a) the 13.5 nm families on one power axis, published values over presets, (b) power against wavelength."""
    row, names_w, values_w = 32, 178, 168
    top_a = 84
    h_a = row * len(FAMILIES_13)
    top_b = top_a + h_a + 88
    h_b = 330
    fig, ground = S.canvas(top_b + h_b + 38)
    blue, orange = th.s(1), th.s(2)
    S.key_row(ground, 0, 12, [S.swatch(blue, th, "o"), S.swatch(blue, th, "s", size_px=7.6), S.swatch(orange, th, "D", size_px=7.4),
                              S.swatch(th.ink2, th, "o", filled=False), S.swatch(_band(th), th, "box")],
              ["published", "discharge plasma, into 2π", "simulator preset", "open: a projection", "production need, 250 W to 1 kW"],
              columnspacing=1.2)
    # ---- (a) the 13.5 nm column by family: the question every reader brings
    S.heading(ground, 0, 52, "(a) At 13.5 ± 0.5 nm, by source family", th)
    ax = S.place(fig, names_w, top_a, S.COLUMN_PX - names_w - values_w, h_a)
    S.style_axes(ax, th, grid="x")
    ax.spines["left"].set_visible(False)
    ax.set_xscale("log")
    ax.set_xlim(1e-10, 1e5)
    ax.set_ylim(h_a, 0)
    ax.set_yticks([])
    ax.set_xticks([1e-9, 1e-6, 1e-3, 1, 1e3], ["1 nW", "1 µW", "1 mW", "1 W", "1 kW"])
    ax.minorticks_off()
    ax.axvspan(*HVM_BAND_W, color=_band(th), zorder=0, lw=0)
    ground.text(S.COLUMN_PX, top_a - 9, "Presets", fontsize=S.SMALL_PT, color=th.ink2, ha="right")
    for i, fam in enumerate(FAMILIES_13):
        y = i * row
        ground.plot([0, S.COLUMN_PX], [top_a + y] * 2, color=th.grid, linewidth=S.HAIR_PT, solid_capstyle="butt")
        ground.text(0, top_a + y + row / 2 + 4.5, fam, fontsize=S.SMALL_PT, color=th.ink)
        for r in d["rows"]:
            if r["family13"] == fam:
                _draw_csv_point(ax, None, r, th, y=y + 10)
        members = sorted((p for p in d["presets"] if p["family13"] == fam and p["power"] is not None), key=lambda p: -p["power"])
        for p in members:
            _draw_preset(ax, p["power"], y + 22, p, th)
        values = [fmt_si(p["power"], "W") for p in members]
        text = f"{values[-1]} to {values[0]}" if len(values) > 3 else ", ".join(values)
        ground.text(S.COLUMN_PX, top_a + y + row / 2 + 4.5, text, fontsize=S.SMALL_PT, color=th.ink, ha="right")
    # ---- (b) everything on log-log axes
    bx = S.place(fig, 46, top_b, S.COLUMN_PX - 56, h_b)
    S.style_axes(bx, th, grid="both")
    bx.set_xscale("log")
    bx.set_yscale("log")
    bx.set_xlim(0.012, 700)
    bx.set_ylim(1e-12, 1e5)
    bx.add_patch(Rectangle((6.0, HVM_BAND_W[0]), 20.0 - 6.0, HVM_BAND_W[1] - HVM_BAND_W[0], facecolor=_band(th), edgecolor="none", zorder=1))
    for r in d["rows"]:  # published values drawn 4 % left of their wavelength, presets 4 % right
        _draw_csv_point(bx, r["lam"] / DODGE, r, th)
    for p in d["presets"]:
        if p["power"] is None:
            continue
        if p["span"]:
            bx.plot(p["span"], [p["power"]] * 2, color=orange, linewidth=S.LINE_PT * 0.75, zorder=3)
        _draw_preset(bx, p["lam"] * DODGE, p["power"], p, th)
    for x, y, text, ha in (
            (330, 90, "excimer\nlasers", "left"), (126, 0.9, "Ar₂, hypothetical", "center"), (0.13, 60, "X-ray tubes, into 4π", "center"),
            (0.3, 4e-7, "betatron", "center"), (62, 1e-3, "high harmonics and soft-X-ray\nlasers, 26 to 57 nm", "left"),
            (140, 2.6e-12, "NOON photons", "right"), (30, 1.4e-7, "laser-plasma FEL", "left"), (5.2, 13, "Gd and Tb,\nprojections", "right"),
            (11.5, 2e-10, "Smith–Purcell", "right")):
        bx.text(x, y, text, color=th.ink2, fontsize=S.SMALL_PT, ha=ha, va="center", linespacing=1.25, path_effects=S.halo(th), zorder=6)
    bx.set_xticks([0.1, 1, 10, 100], ["0.1", "1", "10", "100"])
    bx.set_yticks([1e-12, 1e-9, 1e-6, 1e-3, 1, 1e3], ["1 pW", "1 nW", "1 µW", "1 mW", "1 W", "1 kW"])
    bx.minorticks_off()
    bx.set_xlabel("Wavelength (nm)")
    bx.set_ylabel("Average power")
    S.heading(ground, 0, top_b - 32, "(b) Against wavelength", th)
    return fig


register(FigureSpec(
    name="sources-landscape",
    group="sources",
    compute=landscape_compute,
    draw=landscape_draw,
    alt="Average source power at 13.5 nm per family, where only tin LPP reaches the 250 W to 1 kW band and accelerator "
        "sources are hollow projections, then on log-log axes against wavelength from X-ray tubes to excimer lasers with 51 "
        "published values beside the simulator's presets.",
    caption="<strong>Only tin LPP reaches the production band: 51 published values beside every preset.</strong> Open "
            "marks are projections or designs and discharge plasmas are quoted at the source, so neither counts. The "
            "other powers sit at different planes too: compare orders of magnitude. Blue bars are published ranges, "
            "orange bars spectral spans. (b) shifts published values 4 % left, presets 4 % right. "
            "<em>Reported values from source_power_vs_wavelength.csv beside the presets; each family page grades its "
            "model.</em>",
    pages=("sources/index.md", "python-api-modules.md"),
))


# ---------------------------------------------------------------------------
# Dose-limited wafer throughput per preset
# ---------------------------------------------------------------------------

#: The engine's optics presets and what each lets through, mask included, as the chart's key spells it out.
TP_COLUMNS = {"refractive": 0.3 * 0.9, "euv": 0.70 ** 10 * 0.65, "beuv": 0.641 ** 11}


def throughput_compute(fast: bool):
    huv = native()
    out = []
    for key, factory, label, _fam, status in PRESETS:
        if key.startswith("tube") or key in ("betatron", "noon"):
            continue  # proximity/LIGA sources and the photon-power-only NOON source: no scanner throughput
        src = factory(huv.SourceConfig)
        lam = src.wavelength_nm
        column = "refractive" if lam > 100 else "beuv" if key in ("lpp_gd", "lpp_tb") else "euv"
        res = src.wafer_throughput(TP_DOSE, preset=column)
        if res is None:
            continue
        assert math.isclose(res["optics_transmission"] * res["mask_efficiency"], TP_COLUMNS[column], rel_tol=1e-6), key
        out.append({"label": label, "key": key, "status": status, "column": column, "lam": lam,
                    "wph": res["wafers_per_hour"], "power": res["source_power_w"],
                    "at_wafer": res["power_at_wafer_w"], "pulses": res["pulses_per_point"]})
    out.sort(key=lambda r: r["wph"])
    wph = {r["key"]: r["wph"] for r in out}
    stated(wph["lpp_gd"], "14.8")  # as on the LPP and playground pages
    # the alt text: "about 150 to 185", and "hundreds of thousands to tens of billions of times short"
    assert all(150 < wph[k] < 185 for k in ("lpp_sn", "lpp_sn_500", "krf", "f2", "arf"))
    short = [wph["lpp_sn"] / wph[r["key"]] for r in out if r["key"].startswith(("hhg", "sxrl", "ics", "smith"))]
    assert 1e5 < min(short) < 1e6 and 1e10 < max(short) < 1e11, short
    return out


def throughput_draw(rows, th: S.Theme):
    row, top, names_w = 21, 62, 178
    h = row * len(rows)
    fig, ground = S.canvas(top + h + 26)
    S.heading(ground, 0, 14, f"Wafers per hour at {TP_DOSE:.0f} mJ/cm²", th)
    markers = {"refractive": "o", "euv": "D", "beuv": "s"}
    blue = th.s(1)
    S.key_row(ground, 0, 36, [S.swatch(blue, th, "o"), S.swatch(blue, th, "D", size_px=7.4), S.swatch(blue, th, "s", size_px=7.6),
                              S.swatch(th.ink2, th, "o", filled=False)],
              ["refractive column (T 0.3, mask 0.9)", "EUV column (10 mirrors × 0.70)", "BEUV column (11 × 0.641)", "open: a projection"],
              columnspacing=1.3)
    lo, hi = 1e-9, 1e3
    ax = S.place(fig, names_w, top, S.COLUMN_PX - names_w - 84, h)
    S.style_axes(ax, th, grid="x")
    ax.spines["left"].set_visible(False)
    ax.set_xscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(h, 0)
    ax.set_yticks([])
    ticks = [1e-9, 1e-6, 1e-3, 1, 1e3]
    ax.set_xticks(ticks, ["10⁻⁹", "10⁻⁶", "10⁻³", "1", "1,000"])
    ax.minorticks_off()
    for i, r in enumerate(reversed(rows)):
        y = (i + 0.5) * row
        ax.plot([lo, r["wph"]], [y, y], color=th.grid, linewidth=S.HAIR_PT, zorder=1)
        S.dot(ax, [r["wph"]], [y], blue, th, marker=markers[r["column"]], filled=r["status"] == "measured",
              size_px=8.4 if r["column"] == "refractive" else 7.4)
        ground.text(0, top + y + 4.5, r["label"], fontsize=S.SMALL_PT, color=th.ink)
        ground.text(S.COLUMN_PX, top + y + 4.5, S.sci(r["wph"]), fontsize=S.SMALL_PT, color=th.ink, ha="right")
    return fig


register(FigureSpec(
    name="sources-throughput",
    group="sources",
    compute=throughput_compute,
    draw=throughput_draw,
    alt="Dot plot on a log axis of wafers per hour for every source preset at 30 mJ/cm2: excimer lasers and CO₂-driven "
        "tin LPP reach about 150 to 185, accelerator designs are similar; harmonics, X-ray lasers, inverse Compton and "
        "Smith–Purcell fall hundreds of thousands to tens of billions of times short.",
    caption="<strong>Dose-limited throughput of every preset.</strong> The strongest sources bunch up below 196 "
            "wafers per hour, the ceiling that the model's overheads set; far below it, throughput follows the power "
            "on the wafer. Each preset runs through the optics train assumed for its wavelength, onto 300 mm wafers. "
            "X-ray tubes, the betatron and the NOON source are left out: they do not feed a projection scanner. "
            "<em>Model: Dose-limited wafer throughput 🔶 (illustrative overheads; no stage-acceleration or vendor "
            "calibration).</em>",
    pages=("sources/index.md", "README.md"),
    extra={"width": {"README.md": S.COLUMN_PX}},
))


# ---------------------------------------------------------------------------
# Spectrum + pupil fill per family (needs SourceConfig.spectrum() / pupil_fill())
# ---------------------------------------------------------------------------

GALLERY = (
    ("ArF laser", lambda S_: S_.arf_laser(0.7)),
    ("Sn LPP 13.5 nm", lambda S_: S_.lpp_sn_13nm5()),
    ("Compact undulator", lambda S_: S_.synchrotron_compact_euv()),
    ("FLASH-class SASE FEL", lambda S_: S_.xfel_flash_13nm5()),
    ("HHG Ne comb", lambda S_: S_.hhg(full_comb=True, comb_passband_nm=(12.8, 14.4))),
    ("ICS design", lambda S_: S_.ics_compact_euv_13nm5()),
)


def gallery_compute(fast: bool):
    huv = native()
    out = []
    n = 61 if fast else 121
    p = np.linspace(-1.2, 1.2, n)
    for label, factory in GALLERY:
        src = factory(huv.SourceConfig)
        weights = np.array(src.spectrum())
        fill = np.asarray(src.pupil_fill(n, float(p[-1])))
        out.append({"label": label, "weights": weights, "fill": fill, "lam": src.wavelength_nm})
    return {"rows": out, "p": p}


def gallery_draw(d, th: S.Theme):
    """Three sources to a row: the pupil fill, and beside it the sampled spectrum."""
    disk, cell, row = 96, 272, 186
    rows = d["rows"]
    fig, ground = S.canvas(row * math.ceil(len(rows) / 3) - 12)
    cmap = S.field_cmap()
    for k, r in enumerate(rows):
        x, y = cell * (k % 3), row * (k // 3)
        w = r["weights"]
        lam0 = float(np.sum(w[:, 0] * w[:, 1]) / np.sum(w[:, 1]))
        ground.text(x, y + 14, r["label"], fontsize=S.TITLE_PT, fontweight="semibold", color=th.ink)
        ground.text(x, y + 31, f"{lam0:.2f} nm", fontsize=S.SMALL_PT, color=th.ink2)
        px = S.place(fig, x, y + 44, disk, disk)
        S.bare(px)
        im = px.imshow(r["fill"], origin="lower", extent=[d["p"][0], d["p"][-1]] * 2, cmap=cmap, vmin=0,
                       vmax=max(float(np.max(r["fill"])), 1e-12), interpolation="bilinear")
        rim = plt.Circle((0, 0), 1.0, facecolor="none", edgecolor=th.axis, linewidth=S.HAIR_PT * 1.3)
        px.add_patch(rim)
        im.set_clip_path(rim)
        px.set_xlim(-1.03, 1.03)
        px.set_ylim(-1.03, 1.03)
        ax = S.place(fig, x + disk + 20, y + 50, cell - disk - 20 - 34, 84)
        S.style_axes(ax, th, grid=None)
        ax.spines["left"].set_visible(False)
        ax.set_yticks([])
        dl, rel = (w[:, 0] - lam0) * 1e3, w[:, 1] / w[:, 1].max()
        ax.vlines(dl, 0, rel, color=th.s(1), linewidth=S.LINE_PT)
        S.dot(ax, dl, rel, th.s(1), th, size_px=6.5)
        span = max(abs(dl.min()), abs(dl.max())) * 1.12
        ax.set_xlim(-span, span)
        ax.set_ylim(0, 1.08)
        step = 10 ** math.floor(math.log10(span))
        step *= next(m for m in (5, 2, 1, 0.5) if m * step <= span * 0.9)
        ax.set_xticks([-step, 0, step], [f"−{step:g}", "0", f"{step:g} pm"])
    return fig


register(FigureSpec(
    name="sources-spectra-pupils",
    group="sources",
    compute=gallery_compute,
    draw=gallery_draw,
    alt="Six source presets, each with its pupil fill (illumination intensity over the pupil, unit circle = NA) beside "
        "its sampled spectrum (spectral weights used by the imaging engine).",
    caption="<strong>What each preset hands the imaging engine: a pupil fill and spectral samples.</strong> Each "
            "pupil's rim is the NA; wavelengths are in pm from the samples' mean. The excimer laser and the plasma "
            "fill a disc, the others a near-coherent Gaussian whose σ follows from their transverse coherence. The "
            "HHG comb is three harmonics (q 57, 59, 61), each sampled across its own linewidth. "
            "<em>From each preset's <code>spectrum()</code> and <code>pupil_fill()</code>; each family page grades its "
            "model.</em>",
    pages=("sources/index.md",),
    requires=("spectrum", "pupil_fill"),
))
