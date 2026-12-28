#!/usr/bin/env python3
"""Data charts for "The Future" section (docs/future/), standard library only.

Every chart is an :class:`registry.AssetSpec` written as a light/dark pair into ``docs/assets/images/future/`` with
``<title>``/``<desc>`` = the alt, drawn with :mod:`plate` and :mod:`svgkit`, so the files are the same bytes on every
platform. Light has the colour of its wavelength; amber marks the one thing a chart is about; hollow marks are systems
nobody has built.

* ``readiness-matrix`` — every technology of ``readiness.csv`` on a line of its own, grouped by family: the column is its
  readiness rung, the mark the grade of the simulator's model (a struck-out circle = not modelled). No links (the collapsed
  ladder table under it carries them). The narrow twin lists the technologies rung by rung.
* ``photons-per-feature`` — photons on a (half-pitch)² square at 30 mJ/cm² vs half-pitch
  at 193 / 13.5 / 6.7 nm (CODATA constants, ASML resolution specs, hypothetical hollow points).
* ``noon-fringes``         — one-photon, classical two-photon (I²) and ideal N = 2 NOON fringes.
* ``source-landscape``     — average power vs wavelength, every sourced row of
  ``../sim/data/source_power_vs_wavelength.csv`` (the one dataset shared with ``fig_sources.py``).
* ``source-landscape-euv`` — the 13.5 nm rows as a dot plot by source class.
* ``multilayer-reflectance`` — best measured normal-incidence peak reflectance per class and
  what ``N_REFLECTIONS`` reflections leave.
* ``poisson-floor``    — exact Poisson P(X ≤ μ/2) vs μ with the page's example counts.
* ``two-routes``       — Hyper-NA at 13.5 nm vs BEUV at 6.7 nm at k₁ = 0.30, three quantities.
* ``ebeam-write-time`` — t = D·A/I for a 300 mm wafer vs delivered current.

    python docs/figures/future/make_future_figures.py                    # all
    python docs/figures/future/make_future_figures.py readiness-matrix   # a subset
    python docs/figures/future/make_future_figures.py --check            # the asserts
"""

from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "reference"))
sys.path.insert(0, str(HERE))

import check_readiness as CR  # noqa: E402
import plate as P  # noqa: E402
import registry  # noqa: E402
import svgkit as K  # noqa: E402

OUT = registry.IMAGES / "future"
GENERATOR = "docs/figures/future/make_future_figures.py"
DATA_CSV = HERE.parent / "sim" / "data" / "source_power_vs_wavelength.csv"

# --- physical constants (CODATA 2018) ---------------------------------------
HC_EV_NM = 1239.84193
E_CHARGE = 1.602176634e-19


def photon_energy_ev(wavelength_nm: float) -> float:
    return HC_EV_NM / wavelength_nm


def photons_per_nm2_per_mj_cm2(wavelength_nm: float) -> float:
    """Photons per nm² carried by 1 mJ/cm² (= 1e-17 J/nm²)."""
    return 1e-17 / (photon_energy_ev(wavelength_nm) * E_CHARGE)


def light(s: K.Svg, nm: float) -> str:
    """The colour of light on these charts: violet at 193 nm, cyan at 13.5 nm, and a greyer cyan at 6.7 nm, which has to
    stand apart from 13.5 nm where the two are compared."""
    if nm > 100:
        return s.c("brand:violet600")
    euv = s.c("brand:cyan700")
    return euv if nm > 10 else K.tokens.mix(euv, s.c("muted"), 0.35)


def _spec(name, kind, alt, caption, pages, gen, **kw) -> registry.AssetSpec:
    return registry.AssetSpec(name=name, kind=kind, group="future", subdir="future", fmt="svg", alt=alt, caption=caption,
                              pages=pages, generator=gen, platform_independent=True, **kw)


# ============================================================================
# 1. Photons per feature: the λ³ squeeze
# ============================================================================
DOSE_MJ_CM2 = 30.0
#: (label, NA, wavelength nm, half-pitch nm, kind). "spec": vendor resolution spec (ASML product
#: pages, retrieved 2026-09-30): NXT:2000i 38 nm dipole, NXE:3400C 13 nm, EXE:5000 8 nm.
#: "extrap": NOT a product — k₁ = 0.32 (implied by the two EUV specs) at a hypothetical NA.
K1_EXTRAP = 0.32
TOOLS = [
    ("ArF immersion", 1.35, 193.0, 38.0, "spec"),
    ("EUV", 0.33, 13.5, 13.0, "spec"),
    ("High-NA", 0.55, 13.5, 8.0, "spec"),
    ("Hyper-NA", 0.75, 13.5, K1_EXTRAP * 13.5 / 0.75, "extrap"),
    ("BEUV", 0.55, 6.7, K1_EXTRAP * 6.7 / 0.55, "extrap"),
]
NOISE_LINE = 900  # 3σ/mean = 10 % ⇔ N = 900


def photons_per_feature(lam_nm: float, hp_nm: float, dose: float = DOSE_MJ_CM2) -> float:
    return photons_per_nm2_per_mj_cm2(lam_nm) * dose * hp_nm**2


PHOTON_COUNTS = [photons_per_feature(lam, hp) for _l, _na, lam, hp, _k in TOOLS]
PHOTONS_ALT = ("Photons incident on a (half-pitch)² square at 30 mJ/cm² versus half-pitch for 193, 13.5 and 6.7 nm light: "
               f"about {PHOTON_COUNTS[0]:,.0f} at ArF immersion 38 nm, {PHOTON_COUNTS[1]:,.0f} at EUV 13 nm, "
               f"{PHOTON_COUNTS[2]:,.0f} at High-NA 8 nm, and hypothetical {PHOTON_COUNTS[3]:,.0f} at 5.8 nm and "
               f"{PHOTON_COUNTS[4]:,.0f} at 3.9 nm; a line at 900 photons marks 10 % three-sigma noise.")
PHOTONS_CAPTION = ("<strong>At fixed dose and k₁, photons per feature fall as λ³.</strong> Incident photons on a (half-pitch)² "
                   f"square at {DOSE_MJ_CM2:.0f} mJ/cm²: filled points are ASML resolution specs (38, 13, 8 nm — about "
                   f"{PHOTON_COUNTS[0]:,.0f}, {PHOTON_COUNTS[1]:,.0f} and {PHOTON_COUNTS[2]:,.0f} photons), hollow points "
                   f"hypothetical systems at k₁ = {K1_EXTRAP}; the {NOISE_LINE}-photon line marks 10 % three-sigma noise, "
                   "and the absorbed fraction depends on the resist. <em>Closed form; not the engine.</em>")


def draw_photons(theme: str) -> str:
    """Every system is named in a row above the plot, over its own point: beside the points the lines leave no room."""
    s = K.Svg(P.W, 570, theme, "Photons per feature fall as λ³", PHOTONS_ALT, generator=GENERATOR)
    lo, hi = 3.0, 50.0
    ax = P.Axes(s, 92, 140, 748, 350, (lo, hi), (50, 1.2e6), log="xy")
    P.opening(s, f"Photons on a (half-pitch)² square at {DOSE_MJ_CM2:.0f} mJ/cm²")
    decades = [100, 1000, 10_000, 100_000, 1_000_000]
    ax.ygrid(decades, [f"{d:,}" for d in decades])
    ax.xaxis([3, 5, 10, 20, 30, 50])
    ax.xtitle("Half-pitch, nm")
    ax.refline(NOISE_LINE, f"{NOISE_LINE} photons: 3σ noise of 10 %", side="end", above=False)
    for (name, na, lam, hp, kind), n in zip(TOOLS, PHOTON_COUNTS):
        x = ax.px(hp)
        s.line(x, 126, x, ax.py(n) - 8, "muted", 0.9)
        P.block(s, x, 74, name, size=P.BODY, color="ink", anchor="middle", weight=600)
        P.block(s, x, 95, f"NA {na:g}\n{hp:.2g} nm", anchor="middle")
    for lam, name in ((193.0, "193 nm, ArF"), (13.5, "13.5 nm, EUV"), (6.7, "6.7 nm, BEUV")):
        ax.curve([(hp, photons_per_feature(lam, hp)) for hp in (lo, hi)], light(s, lam), 2.4)
        s.text(ax.x + ax.w + 10, ax.py(photons_per_feature(lam, hi)) + 5.5, name, size=P.NOTE, anchor="start")
    for (name, na, lam, hp, kind), n in zip(TOOLS, PHOTON_COUNTS):
        ax.mark(hp, n, light(s, lam), hollow=kind == "extrap", r=5.5)
        # left above its point, unless a line runs there
        dx, dy, anchor = {"BEUV": (11, 14, "start"), "Hyper-NA": (-9, -26, "end")}.get(name, (-11, -13, "end"))
        ax.note(hp, n, f"{n:,.0f}", dx, dy, anchor=anchor, size=P.BODY, color="ink", line=False)
    y = ax.y + ax.h + 86
    P.key(s, P.X0, y, [("dot", "ink2", "ASML resolution spec"), ("dot-open", "ink2", f"hypothetical system at k₁ = {K1_EXTRAP}")])
    s.h = y + 12
    return s.render()


# ============================================================================
# 2. NOON fringes vs classical two-photon exposure
# ============================================================================
NOON_ALT = ("Three curves over two classical fringe periods, filled strongly above half their peak: the one-photon classical fringe "
            "(raised cosine, period one), the classical two-photon exposure I squared with the same period but narrower peaks, and "
            "the ideal N = 2 NOON pattern whose period is halved.")
NOON_CAPTION = ("<strong>Sharper is not finer.</strong> Classical one-photon exposure I = (1 + cos φ)/2, classical two-photon "
                "exposure I² (exactly what quantum_aerial_image returns for N = 2 and fidelity 1: narrower lines at the "
                "classical period) and the ideal N = 2 NOON pattern (1 + cos 2φ)/2, which alone halves the period; all three "
                "are closed forms. <em>Model: Quantum lithography (N-photon / N00N) 🧪 (closed forms drawn here, not the engine).</em>")


def draw_noon(theme: str) -> str:
    s = K.Svg(P.W, 470, theme, "NOON fringes versus classical two-photon exposure", NOON_ALT, generator=GENERATOR)
    x0, x1, h, step = 288.0, 924.0, 74, 132
    rows = [  # name, note, exposure(position in classical periods), period, colour
        ("One photon", "classical light: I", lambda u: 0.5 * (1 + math.cos(2 * math.pi * u)), 1.0, "ink2"),
        ("Two photons", "classical light: I²\nnarrower lines, same period", lambda u: (0.5 * (1 + math.cos(2 * math.pi * u))) ** 2, 1.0, "ink2"),
        ("NOON state, N = 2", "ideal: ½(1 + cos 2φ)\nhalf the period", lambda u: 0.5 * (1 + math.cos(4 * math.pi * u)), 0.5, "accent"),
    ]

    def px(u: float) -> float:
        return x0 + (x1 - x0) * u / 2

    n = 240
    for i, (name, note, f, period, color) in enumerate(rows):
        base = 122 + i * step
        P.rule(s, base - h - 47, color="axis")
        pts = [(2 * k / n, f(2 * k / n)) for k in range(n + 1)]
        s.polyline([(px(0), base)] + [(px(u), base - h * v) for u, v in pts] + [(px(2), base)], "none", 0,
                   fill=s.tint(color, 0.14), close=True)
        # the part of each line above half its peak, which is where "narrower" can be read off
        run: list[tuple[float, float]] = []
        for u, v in pts + [(2.0, -1.0)]:
            if v >= 0.5:
                run.append((px(u), base - h * v))
            elif run:
                s.polyline([(run[0][0], base)] + run + [(run[-1][0], base)], "none", 0, fill=s.tint(color, 0.42), close=True)
                run = []
        s.polyline([(px(u), base - h * v) for u, v in pts], color, 2.2)
        s.line(x0, base, x1, base, "axis", 1.0)
        P.span(s, px(0), base - h - 16, px(period), base - h - 16)
        s.text(px(period) + 14, base - h - 10.5, "one period", size=P.NOTE, anchor="start", color="ink2")
        s.text(P.X0, base - h + 8, name, size=P.BODY, anchor="start", weight=600)
        P.block(s, P.X0, base - h + 30, note)
    base = 122 + 2 * step
    for u in (0, 0.5, 1, 1.5, 2):
        s.line(px(u), base, px(u), base + 5, "axis", 1.0)
        s.text(px(u), base + 23, f"{u:g}", size=P.NOTE, color="muted")
    s.text(x0, base + 50, "Position in classical fringe periods Λ = λ / (2 sin θ)", size=P.NOTE, anchor="start", color="ink2")
    s.text(P.X0, base + 50, "Strong fill: above half the peak", size=P.NOTE, anchor="start", color="muted")
    s.h = base + 60
    return s.render()


# ============================================================================
# 3. Source landscape: every sourced row of the shared CSV
# ============================================================================
HVM_BAND_W = (250.0, 1000.0)  # 13.5 nm at IF: 250 W (NXE:3400B, 2017) → ~1 kW (ASML, ~2030)


def _status(raw: str) -> str:
    raw = raw.upper()
    if raw.startswith("PRODUCTION"):
        return "production"
    if raw.startswith("DEMONSTRATED"):
        return "demonstrated"
    return "projected"


def load_sources() -> list[dict]:
    rows = []
    with DATA_CSV.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            lo, hi = float(r["power_w_low"]), float(r["power_w_high"])
            rows.append({"id": int(r["id"]), "cls": r["class"], "name": r["machine_or_paper"], "lam": float(r["wavelength_nm"]),
                         "lo": lo, "hi": hi, "mid": math.sqrt(lo * hi), "status": _status(r["status"]),
                         "at_source": "AT THE SOURCE" in r["plane_or_definition"].upper()})
    return rows


#: The rows of the 13.5 nm chart: source class, a word on it, and for each status it has the numbers in words.
CLASSES_135 = [
    ("Tin plasma", "laser-produced", {
        "production": "250 W (2017) to 600 W (2026)", "demonstrated": "125 W to 1 kW (2025)", "projected": "roadmap, 1.5 to 2 kW"}),
    ("Discharge plasma", "xenon or tin", {
        "production": "xenon metrology lamps, 10 to 40 W into 2π;\n~20 W at IF on the NXE:3100 (2011)",
        "demonstrated": "200 W to 1 kW into 2π at the source"}),
    ("Free-electron laser", "linac or energy recovery", {
        "demonstrated": "FLASH, 20 mW at 13.7 nm (2007)",
        "projected": "1.7 kW (DESY), ~5 kW (Socol), 9 to 22 kW (KEK),\n38 kW for 16 scanners (xLight)"}),
    ("Microbunching ring", "steady-state, SSMB", {
        "demonstrated": "no EUV power yet: mechanism tests at 1064 nm (2021, 2024)",
        "projected": "1 kW (Tsinghua target), 1.1 kW (SLAC, 2016),\n4 kW (2015 example)"}),
    ("Synchrotron", "undulator beamline", {"production": "PSI XIL-II, 11 mW"}),
    ("High harmonics", "of a femtosecond laser", {"demonstrated": "0.4 to 1 µW (2017, 2012)"}),
]


def _class_135(r: dict) -> str | None:
    if not 13.2 <= r["lam"] <= 13.8:
        return None
    c = r["cls"]
    for key, g in (("LPP", 0), ("DPP", 1), ("LDP", 1), ("FEL", 2), ("SSMB", 3), ("Synchrotron", 4), ("HHG", 5)):
        if key in c:
            return CLASSES_135[g][0]
    return None


N_SOURCE_ROWS = len(load_sources())
LANDSCAPE_ALT = (f"Average power versus wavelength for {N_SOURCE_ROWS} sourced light-source rows from 5 to 250 nm: tin plasma in "
                 "production at 13.5 nm near the shaded 250 W to 1 kW need, accelerator designs above it, synchrotron, FEL, HHG "
                 "and soft-X-ray lasers far below, ArF and KrF lasers at 30–120 W.")
LANDSCAPE_CAPTION = ("<strong>Reported and projected average power of lithography-relevant light sources.</strong> Every point "
                     f"is a sourced row of source_power_vs_wavelength.csv ({N_SOURCE_ROWS} rows); EUV values are in-band power at "
                     "intermediate focus unless marked into 2π at the source, DUV values are laser output; the band is the "
                     "250 W → 1 kW need at 13.5 nm. <em>Reported values from source_power_vs_wavelength.csv, not simulated.</em>")
LANDSCAPE_EUV_ALT = ("Average power at 13.5 nm by source class from 1 µW to 10 kW: tin laser-produced plasma in production at "
                     "250–600 W and demonstrated to 1 kW inside the shaded HVM band, discharge plasma at tens of watts, FEL and "
                     "SSMB designs of 1 to 38 kW as hollow projections, FLASH at 20 mW and HHG at a microwatt.")
LANDSCAPE_EUV_CAPTION = ("<strong>At 13.5 nm only tin plasma delivers HVM power; accelerator kilowatts are still designs.</strong> "
                         "The 13.2–13.8 nm rows of the same dataset by source class, with in production, demonstrated and "
                         "projected on separate lines; the xLight point is a company design shared by 16 scanners. "
                         "<em>Reported values from source_power_vs_wavelength.csv, not simulated.</em>")


def _source_mark(s: K.Svg, x: float, y: float, status: str, color: str, at_source: bool = False, r: float = 5.2) -> None:
    """One source, the more solid the more real: a filled disc in production, a tinted diamond once demonstrated, an open
    square while it is a design. A triangle is power into 2π at the source, which says little about the power at IF."""
    fill = {"production": color, "demonstrated": K.tokens.mix(color, s.t["surface"], 0.40), "projected": s.c("surface")}[status]
    if at_source:
        shape = [(x, y - 1.25 * r), (x + 1.15 * r, y + 0.8 * r), (x - 1.15 * r, y + 0.8 * r)]
    elif status == "demonstrated":
        shape = [(x, y - 1.3 * r), (x + 1.3 * r, y), (x, y + 1.3 * r), (x - 1.3 * r, y)]
    elif status == "projected":
        a = 0.95 * r
        shape = [(x - a, y - a), (x + a, y - a), (x + a, y + a), (x - a, y + a)]
    else:
        s.circle(x, y, r + 1.6, fill="surface", stroke="none")
        s.circle(x, y, r, fill=fill, stroke="none")
        return
    s.polyline(shape, "surface", 4.2, close=True)  # a ring in the card colour keeps overlapping marks apart
    s.polyline(shape, color, 1.5, fill=fill, close=True)


def _source_key(s: K.Svg, x: float, y: float, color: str) -> None:
    for status, at_source, label in (("production", False, "in production"), ("demonstrated", False, "demonstrated"),
                                     ("projected", False, "projected or design study"),
                                     ("production", True, "into 2π at the source, not at IF")):
        _source_mark(s, x + 6, y - 5, status, color, at_source)
        s.text(x + 19, y, label, size=P.NOTE, anchor="start", color="ink2")
        x += 19 + K.text_width(label, P.NOTE) * 0.94 + 26


#: Labels of the all-wavelength chart: text, the point it stands beside, offset, anchor.
LABELS_WIDE = [
    ("KEK FEL", 6.7, 1.8e4, 14, 0, "start"), ("Gd plasma", 6.7, 1e3, 14, 0, "start"),
    ("inverse Compton,\ntwo designs", 6.7, 1.13e-4, 14, -10, "start"),
    ("tin and discharge plasma,\naccelerator designs", 13.5, 1.2e4, 16, -8, "start"),
    ("FLASH, 18.2 nm", 18.2, 0.35, 14, 0, "start"), ("FLASH, 13.7 nm", 13.7, 0.02, 14, -4, "start"),
    ("synchrotron beamline", 13.48, 1.1e-2, -14, 4, "end"), ("FERMI, 15 nm", 15.0, 3.9e-4, 14, 0, "start"),
    ("Ni-like Mo laser,\n18.9 nm", 18.9, 1e-4, 14, 4, "start"), ("high harmonics, 13.5 nm", 13.5, 6.6e-7, -16, 0, "end"),
    ("plasma-accelerator FEL, 27 nm", 27.0, 1.5e-7, 14, 0, "start"),
    ("high harmonics and\nsoft X-ray lasers,\n41 to 57 nm", 57.1, 8.3e-4, 16, -18, "start"),
    ("ArF lasers,\n60 to 120 W", 193.0, 120.0, 0, -44, "middle"), ("KrF lasers,\n30 to 60 W", 248.0, 30.0, 0, 26, "middle"),
]


def draw_landscape(theme: str) -> str:
    s = K.Svg(P.W, 640, theme, "Reported and projected average source power vs wavelength", LANDSCAPE_ALT, generator=GENERATOR)
    ax = P.Axes(s, 82, 90, 850, 460, (4, 320), (5e-8, 1.2e5), log="xy")
    P.opening(s, "Average power", "EUV in band at intermediate focus (IF), DUV at the laser")
    ax.ygrid([1e-6, 1e-4, 1e-2, 1, 1e2, 1e4], ["1 µW", "100 µW", "10 mW", "1 W", "100 W", "10 kW"])
    ax.xaxis([5, 6.7, 10, 13.5, 20, 30, 50, 100, 193, 248])
    ax.xtitle("Wavelength, nm")
    _source_key(s, P.X0, 58, s.c("ink2"))
    x0, x1, y0, y1 = ax.px(11.0), ax.px(16.6), ax.py(HVM_BAND_W[1]), ax.py(HVM_BAND_W[0])
    s.rect(x0, y0, x1 - x0, y1 - y0, fill=s.tint("accent", 0.34))
    s.text(x1 + 10, (y0 + y1) / 2 - 4, "needed for EUV at IF:", size=P.NOTE, anchor="start")
    s.text(x1 + 10, (y0 + y1) / 2 + 16, "250 W to about 1 kW", size=P.NOTE, anchor="start")
    for r in load_sources():
        col = light(s, r["lam"]) if r["lam"] > 100 or r["lam"] < 20 else s.light(r["lam"])
        if r["hi"] > r["lo"] * 1.01:
            ax.range(r["lam"], r["lo"], r["hi"], col, cap=0)
    for r in sorted(load_sources(), key=lambda r: ("projected", "demonstrated", "production").index(r["status"])):
        col = light(s, r["lam"]) if r["lam"] > 100 or r["lam"] < 20 else s.light(r["lam"])
        _source_mark(s, ax.px(r["lam"]), ax.py(r["mid"]), r["status"], col, r["at_source"], r=4.6)
    for text, lam, power, dx, dy, anchor in LABELS_WIDE:
        ax.note(lam, power, text, dx, dy, anchor=anchor, line=False)
    s.h = ax.y + ax.h + 60
    return s.render()


def draw_landscape_euv(theme: str) -> str:
    s = K.Svg(P.W, 640, theme, "Average power at 13.5 nm by source class", LANDSCAPE_EUV_ALT, generator=GENERATOR)
    rows = load_sources()
    words = {"production": "in production", "demonstrated": "demonstrated", "projected": "projected"}
    top, single, double, gap = 92.0, 27.0, 49.0, 22.0
    y, placed = top + 14, []  # (class index, status, first baseline of its row, height)
    for i, (_name, _note, texts) in enumerate(CLASSES_135):
        for status, text in texts.items():
            h = double if "\n" in text else single
            placed.append((i, status, y, h))
            y += h
        if len(texts) == 1 and "\n" not in next(iter(texts.values())):
            y += single * 0.65  # room for the second line of the class's own name
        y += gap
    ax = P.Axes(s, 316, top, 616, y - gap - top, (1e-7, 1e5), (0, 1), log="x")
    P.heading(s, P.X0, P.TOP, "Average power at 13.5 nm", "in band, at intermediate focus (IF) unless marked", w=P.X1 - P.X0)
    color = light(s, 13.5)
    x0, x1 = ax.px(HVM_BAND_W[0]), ax.px(HVM_BAND_W[1])
    s.rect(x0, top - 10, x1 - x0, ax.h + 10, fill=s.tint("accent", 0.28))
    P.block(s, (x0 + x1) / 2, top - 40, "needed at IF:\n250 W to ~1 kW", anchor="middle", color="ink")
    ax.xaxis([1e-6, 1e-4, 1e-2, 1, 1e2, 1e4], ["1 µW", "100 µW", "10 mW", "1 W", "100 W", "10 kW"])
    s.line(ax.x, ax.y + ax.h, ax.x + ax.w, ax.y + ax.h, "axis", 1.2)
    for i, (name, note, texts) in enumerate(CLASSES_135):
        mine = [p for p in placed if p[0] == i]
        y0 = mine[0][2]
        if i:
            P.rule(s, y0 - gap / 2 - 9)
        s.text(P.X0, y0 + 5, name, size=P.BODY, anchor="start", weight=600)
        s.text(P.X0, y0 + 25, note, size=P.NOTE, anchor="start", color="muted")
        for _i, status, yy, h in mine:
            s.text(206, yy + 5, words[status], size=P.NOTE, anchor="start", color="ink2")
            here = sorted((r for r in rows if _class_135(r) == name and r["status"] == status), key=lambda r: r["mid"])
            if not here:
                s.text(x0 - 12, yy + 5, texts[status], size=P.NOTE, anchor="end", color="muted")
                continue
            for r in here:
                if r["hi"] > r["lo"] * 1.01:
                    s.line(ax.px(r["lo"]), yy, ax.px(r["hi"]), yy, color, 1.8)
            for r in here:
                _source_mark(s, ax.px(r["mid"]), yy, status, color, r["at_source"])
            if ax.px(here[0]["mid"]) < 420:
                P.block(s, ax.px(here[-1]["hi"]) + 16, yy + 5, texts[status])
            else:
                P.block(s, min(ax.px(here[0]["lo"]) - 14, x0 - 12), yy + 5, texts[status], anchor="end")
    s.h = ax.y + ax.h + 66
    _source_mark(s, P.X0 + 6, s.h - 17, "production", s.c("ink2"), at_source=True)
    s.text(P.X0 + 19, s.h - 12, "into 2π at the source, not at IF", size=P.NOTE, anchor="start", color="ink2")
    return s.render()


# ============================================================================
# 4. Multilayer mirrors: best measured peak reflectance, and what ~11 reflections leave
# ============================================================================
#: (coating, wavelength and year, measured peak R %, BEUV?) — each value checked in the paper's abstract (2026-09-30):
#: Mo/Si Yakshin 2007 doi:10.1117/12.711796; Ru/Be Smertin 2022 doi:10.1364/OE.475079; Mo/Be Skulina 1995
#: doi:10.1364/AO.34.003727; La/B Kuznetsov 2015 doi:10.1364/OL.40.003778; LaN/B Makhotkin 2013 doi:10.1364/OE.21.029894.
MIRRORS = [
    ("Mo/Si, B₄C barriers", "13.5 nm, 2007", 70.15, False),
    ("Ru/Be, Mo interlayers", "11.4 nm, 2022", 72.2, False),
    ("Mo/Be", "11.3 nm, 1995", 68.7, False),
    ("La/B, nitridated", "6.65 nm, 2015", 64.1, True),
    ("LaN/B", "6.6 nm, 2013", 57.3, True),
]
N_REFLECTIONS = 11


def left_after(r_percent: float, n: int = N_REFLECTIONS) -> float:
    return (r_percent / 100.0) ** n * 100.0


MIRROR_ALT = ("Two bar charts: best measured peak reflectance of one multilayer mirror — Mo/Si 70.15 % at 13.5 nm, Ru/Be 72.2 % "
              "at 11.4 nm, Mo/Be 68.7 % at 11.3 nm, La/B 64.1 % at 6.65 nm, LaN/B 57.3 % at 6.6 nm — and the fraction left "
              f"after {N_REFLECTIONS} reflections, from {left_after(72.2):.1f} % down to {left_after(57.3):.2f} %.")
MIRROR_CAPTION = ("<strong>A few points less per mirror becomes 3–9× less light at the wafer.</strong> Best measured "
                  "normal-incidence peak reflectance per paper abstract (Mo/Si 70.15 %, Ru/Be 72.2 %, Mo/Be 68.7 %, La/B 64.1 %, "
                  f"LaN/B 57.3 %) and the fraction left after {N_REFLECTIONS} reflections, a representative count rather than a "
                  "specific scanner. <em>Reported values from the cited abstracts, not simulated.</em>")


def draw_mirrors(theme: str) -> str:
    s = K.Svg(P.W, 370, theme, "Multilayer mirror records and what eleven reflections leave", MIRROR_ALT, generator=GENERATOR)
    xa, wa, xb, wb, y0, step, h = 206.0, 380.0, 630.0, 318.0, 88, 54, 24
    P.heading(s, xa, P.TOP, "One mirror", "best measured peak reflectance", w=wa)
    P.heading(s, xb, P.TOP, f"After {N_REFLECTIONS} reflections", "the light that is left, R¹¹", w=wb)
    for i, (coating, detail, r, beuv) in enumerate(MIRRORS):
        y = y0 + i * step
        fill = s.tint("accent", 0.85) if beuv else s.tint("ink2", 0.38)
        s.text(P.X0, y + 9, coating, size=P.BODY, anchor="start", weight=600)
        s.text(P.X0, y + 28, detail, size=P.NOTE, anchor="start", color="ink2")
        full = wa - 84  # 100 %
        s.rect(xa, y, full, h, fill=s.tint("ink2", 0.10))
        s.rect(xa, y, full * r / 100, h, fill=fill)
        s.text(xa + full + 12, y + 17.5, f"{r:g} %", size=P.BODY, anchor="start")
        left = left_after(r)
        s.rect(xb, y, (wb - 70) * left / 2.8, h, fill=fill)
        s.text(xb + (wb - 70) * left / 2.8 + 12, y + 17.5, f"{left:.2f} %", size=P.BODY, anchor="start")
    s.h = y0 + len(MIRRORS) * step - step + h + 14
    return s.render()


# ============================================================================
# 5. The Poisson failure floor
# ============================================================================
#: Absorbed photons per (HP)² from the recorded output of stochastic-frontier.md's first example
#: (``check()`` verifies the page still prints them).
EXAMPLE_COUNTS = [("CAR, 8 nm", 209), ("MOR, 8 nm", 533), ("CAR, 5.8 nm", 110), ("MOR, 5.8 nm", 280)]
TARGETS = [1e-9, 1e-12]


def poisson_cdf_half(mu: float) -> float:
    """Exact P(X ≤ floor(μ/2)) for X ~ Poisson(μ), summed in log space."""
    k_max = int(math.floor(mu / 2))
    total = 0.0
    for k in range(k_max + 1):
        total += math.exp(-mu + k * math.log(mu) - math.lgamma(k + 1))
    return total


def mu_for(target: float) -> int:
    """The smallest even μ with P(X ≤ μ/2) below ``target`` (the page's convention: μ/2 an integer, so
    the thresholds are the upper envelope of the odd/even zigzag — 122 and 166 on stochastic-frontier.md)."""
    mu = 2
    while poisson_cdf_half(mu) >= target:
        mu += 2
    return mu


MU_TARGETS = [mu_for(t) for t in TARGETS]
POISSON_ALT = ("Exact Poisson probability that a feature collects at most half its mean count, on a log axis from 1 to 1e-15, "
               f"versus the mean from 10 to 1000: 1e-9 needs a mean of about {MU_TARGETS[0]}, 1e-12 about {MU_TARGETS[1]}; "
               "markers above the plot at 110, 209, 280 and 533 absorbed photons from the page's example.")
POISSON_CAPTION = ("<strong>A feature whose events fall to half their mean fails.</strong> Exact Poisson P(X ≤ μ/2) against the mean "
                   f"count μ: a failure rate below 10⁻⁹ needs μ ≳ {MU_TARGETS[0]}, below 10⁻¹² μ ≳ {MU_TARGETS[1]}; the markers are "
                   "the absorbed-photon counts of this page's first example (CAR 209 / MOR 533 at 8 nm, 110 / 280 at 5.8 nm). "
                   "A toy model: the critical volume at an edge is smaller than the feature. <em>Closed form; not the engine.</em>")


def draw_poisson(theme: str) -> str:
    s = K.Svg(P.W, 560, theme, "The Poisson failure floor", POISSON_ALT, generator=GENERATOR)
    ax = P.Axes(s, 214, 178, 718, 330, (10, 1000), (1e-15, 1), log="xy")
    # the example's counts on the same scale, one line per half-pitch
    P.opening(s, "Photons this page’s example absorbs", "per (half-pitch)² square")
    lanes = {"8 nm": 66.0, "5.8 nm": 96.0}
    for hp, y in lanes.items():
        s.text(P.X0, y + 5, f"{hp} half-pitch", size=P.NOTE, anchor="start", color="ink2")
        s.line(ax.x, y, ax.x + ax.w, y, "grid", 1.0)
    for target, mu in zip(TARGETS, MU_TARGETS):
        s.line(ax.px(mu), lanes["8 nm"] - 12, ax.px(mu), ax.y + ax.h, "accent", 1.4, dash="5 4")
    for label, n in EXAMPLE_COUNTS:
        resist, hp = label.split(", ")
        P.mark(s, ax.px(n), lanes[hp], s.c("ink2"), r=5.5)
        side = -1 if n == 110 else 1
        s.text(ax.px(n) + 12 * side, lanes[hp] + 5, f"{resist} {n}", size=P.NOTE, anchor="end" if side < 0 else "start", halo=6)
    P.opening(s, "Probability that a feature fails", y=ax.y - 24)
    ax.ygrid([1, 1e-3, 1e-6, 1e-9, 1e-12, 1e-15], ["1", "10⁻³", "10⁻⁶", "10⁻⁹", "10⁻¹²", "10⁻¹⁵"])
    ax.xaxis([10, 20, 50, 100, 200, 500, 1000], ["10", "20", "50", "100", "200", "500", "1000"])
    ax.xtitle("Mean number of events μ in the critical volume")
    ax.curve([(m, poisson_cdf_half(m)) for m in range(10, 210, 2)], "ink", 2.4)
    for target, mu, word, dx, dy, anchor in ((*z, *o) for z, o in zip(zip(TARGETS, MU_TARGETS, ("10⁻⁹", "10⁻¹²")),
                                                                       ((-14, 16, "end"), (14, -14, "start")))):
        ax.mark(mu, target, s.c("accent"), r=5.5)
        ax.note(mu, target, f"below {word} from {mu} events", dx, dy, anchor=anchor, line=False)
    s.h = ax.y + ax.h + 60
    return s.render()


# ============================================================================
# 6. Two routes to 5–6 nm half-pitch at k₁ = 0.30
# ============================================================================
K1_ROUTES = 0.30
#: (target half-pitch, route label, wavelength) — the beyond-euv.md table; everything is arithmetic.
ROUTES = [
    (6.0, "13.5 nm, high NA", 13.5), (6.0, "6.7 nm (BEUV)", 6.7),
    (5.4, "13.5 nm, hyper-NA", 13.5), (5.4, "6.7 nm (BEUV)", 6.7),
]


def route_numbers(hp: float, lam: float, k1: float = K1_ROUTES) -> dict:
    na = k1 * lam / hp
    sin_t = lam / (4 * hp)
    cos2t = 1 - 2 * sin_t**2
    return {"na": na, "lam_na2": lam / na**2, "sin": sin_t, "tm": abs(cos2t), "photons": photons_per_feature(lam, hp)}


ROUTE_ROWS = [(hp, label, lam, route_numbers(hp, lam)) for hp, label, lam in ROUTES]
#: The page table's values (rounded as printed) — ``check()`` asserts the arithmetic reproduces them.
ROUTE_TABLE = [(0.675, 29.6, 0.56, 0.37, 734), (0.335, 59.7, 0.28, 0.84, 364), (0.75, 24.0, 0.63, 0.22, 595), (0.37, 48.4, 0.31, 0.81, 295)]
ROUTES_ALT = ("Paired marks in three columns set 13.5 nm high-NA routes against 6.7 nm BEUV at 6.0 and 5.4 nm half-pitch, k1 = 0.30: "
              "lambda over NA squared 29.6 vs 59.7 and 24.0 vs 48.4 nm, TM contrast 0.37 vs 0.84 and 0.22 vs 0.81, photons 734 vs "
              "364 and 595 vs 295; every mark hollow (hypothetical).")
ROUTES_CAPTION = ("<strong>Two routes to 5–6 nm half-pitch at k₁ = 0.30.</strong> Hyper-NA at 13.5 nm against BEUV at 6.7 nm on "
                  "three quantities — λ/NA² (depth of focus), TM two-beam contrast |cos 2θ| and incident photons per (half-pitch)² "
                  "at 30 mJ/cm²; the shorter wavelength wins focus and polarization and loses photons. Hollow marks are "
                  "hypothetical systems. <em>Closed form; not the engine.</em>")


def draw_routes(theme: str) -> str:
    s = K.Svg(P.W, 330, theme, "Two routes to 5–6 nm half-pitch at k₁ = 0.30", ROUTES_ALT, generator=GENERATOR)
    x_plots, w, gap = 262.0, 200.0, 43.0
    panels = [("λ/NA², nm", "depth of focus", "lam_na2", 62.0, ".1f"),
              ("TM contrast |cos 2θ|", "two beams", "tm", 1.0, ".2f"),
              ("Photons", "per (half-pitch)², 30 mJ/cm²", "photons", 760.0, ".0f")]
    ys = [104.0, 136.0, 200.0, 232.0]
    for j, (title, note, _key, _full, _fmt) in enumerate(panels):
        P.heading(s, x_plots + j * (w + gap), P.TOP, title, note, w=w)
    for i, ((hp, _label, lam, nums), y) in enumerate(zip(ROUTE_ROWS, ys)):
        if i % 2 == 0:
            s.text(P.X0, y + 5, f"{hp:.1f} nm", size=P.BODY, anchor="start", weight=600)
            if i:
                P.rule(s, y - 32)
        s.text(P.X0 + 78, y + 5, f"{lam:g} nm at NA {ROUTE_TABLE[i][0]:g}", size=P.NOTE, anchor="start", color="ink2")
        for j, (_t, _n, key, full, fmt) in enumerate(panels):
            x0 = x_plots + j * (w + gap)
            x = x0 + (w - 44) * nums[key] / full
            s.line(x0, y, x - 5, y, light(s, lam), 2.4)
            P.mark(s, x, y, light(s, lam), hollow=True, r=5.5)
            better = nums[key] == max(r[3][key] for r in ROUTE_ROWS if r[0] == hp)
            s.text(x + 13, y + 5.5, format(nums[key], fmt), size=P.BODY, anchor="start", weight=600 if better else 400,
                   color="ink" if better else "ink2")
    y = ys[-1] + 46
    P.block(s, P.X0, y, f"Half-pitch on the left, every system hypothetical, at k₁ = {K1_ROUTES:.2f}. More is better in all three columns.", color="muted")
    s.h = y + 12
    return s.render()


# ============================================================================
# 7. Electron-beam write time
# ============================================================================
WAFER_AREA_CM2 = math.pi * 15.0**2  # 300 mm wafer ≈ 707 cm²
DOSES_UC_CM2 = (10.0, 50.0, 200.0)  # assumed round numbers (the page's illustration uses 50)
WPH_GUIDES = (1.0, 100.0)
MAPPER_WPH = 1.0  # "a modest throughput of 1 wafer an hour" (alternative-patterning.md); the current is not public


def write_time_s(dose_uc_cm2: float, current_a: float, area_cm2: float = WAFER_AREA_CM2) -> float:
    return dose_uc_cm2 * 1e-6 * area_cm2 / current_a


EBEAM_ALT = ("Electron-beam write time per 300 mm wafer, minutes to days, versus delivered current from 1 nA to 10 mA at 10, "
             "50 and 200 µC/cm²: 50 µC/cm² at 1 µA takes about 10 hours and 100 wafers per hour needs about 1 mA; guides at 1 "
             "and 100 wafers per hour and MAPPER's reported 1 wafer per hour.")
EBEAM_CAPTION = ("<strong>Electron-beam write time is charge divided by current.</strong> t = D·A/I for a 300 mm wafer at 10, 50 "
                 "and 200 µC/cm² against delivered current from 1 nA to 10 mA, with guides at 1 and 100 wafers per hour and "
                 "MAPPER's reported ~1 wph; 50 µC/cm² at 1 µA is about 10 hours, and 100 wph needs about 1 mA. Doses are "
                 "assumed round numbers; the MAPPER current is not public. <em>Closed form; not the engine.</em>")


def draw_ebeam(theme: str) -> str:
    s = K.Svg(P.W, 540, theme, "Electron-beam write time versus delivered current", EBEAM_ALT, generator=GENERATOR)
    t_top, t_low = 1e7, 10.0
    ax = P.Axes(s, 86, 96, 836, 380, (1e-9, 1e-2), (t_low, t_top), log="xy")
    P.opening(s, "Write time per 300 mm wafer")
    ax.ygrid([60, 600, 3600, 36000, 86400, 864000], ["1 min", "10 min", "1 h", "10 h", "1 day", "10 days"])
    ax.xaxis([10.0**e for e in range(-9, -1)], ["1 nA", "10 nA", "100 nA", "1 µA", "10 µA", "100 µA", "1 mA", "10 mA"])
    ax.xtitle("Beam current delivered to the wafer")
    for wph, label in zip(WPH_GUIDES, ("1 wafer per hour", "100 wafers per hour")):
        ax.refline(3600 / wph)
        s.text(ax.x + 30, ax.py(3600 / wph) - 7, label, size=P.NOTE, anchor="start", color="ink2", halo=True)
    for d in DOSES_UC_CM2:
        charge = d * 1e-6 * WAFER_AREA_CM2
        lo, hi = max(1e-9, charge / t_top), min(1e-2, charge / t_low)
        ax.curve([(lo, charge / lo), (hi, charge / hi)], "accent" if d == 50 else "ink2", 2.4 if d == 50 else 1.8)
        s.text(ax.px(lo) + (0 if d > 10 else 2), ax.y - 10, f"{d:g}", size=P.BODY, anchor="middle" if d > 10 else "start", weight=600)
    s.text(ax.px(DOSES_UC_CM2[-1] * 1e-6 * WAFER_AREA_CM2 / t_top) + 22, ax.y - 10, "µC/cm²: the dose the resist needs", size=P.NOTE, anchor="start", color="ink2")
    t50, i100 = write_time_s(50.0, 1e-6), 50e-6 * WAFER_AREA_CM2 / 36.0
    ax.mark(1e-6, t50, s.c("accent"), r=5.5)
    ax.note(1e-6, t50, f"1 µA: about {t50 / 3600:.0f} h per wafer", 74, -46)
    ax.mark(i100, 36.0, s.c("accent"), r=5.5)
    ax.note(i100, 36.0, f"100 wafers per hour:\nabout {i100 * 1e3:.0f} mA", -10, -110, anchor="middle")
    ax.mark(1.35e-9, 3600 / MAPPER_WPH, s.c("ink2"), "D", hollow=True)
    ax.note(1.35e-9, 3600 / MAPPER_WPH, "MAPPER, 2018: about 1 wafer per hour reported;\nits current is not public", 14, 17, line=False)
    s.h = ax.y + ax.h + 60
    return s.render()


# ============================================================================
# 8. The readiness × model matrix, from readiness.csv
# ============================================================================
FAMILY_LINES = {"More NA": "More NA", "Shorter wavelength": "Shorter\nwavelength", "Brighter sources": "Brighter\nsources",
                "Resists and stochastics": "Resists and\nstochastics", "Alternatives to projection": "Alternatives\nto projection",
                "Quantum and exotic": "Quantum\nand exotic"}
FAMILY_SHORT = {"Resists and stochastics": "Resists", "Alternatives to projection": "Alternatives"}  #: on the phone twin
GLYPH_SLUG = {"✅": "implemented", "🔶": "simplified", "🧪": "theoretical", "🗺": "planned"}


def _rows() -> list[dict]:
    rows = CR.load()
    errs = CR.validate(rows)
    if errs:
        raise SystemExit("readiness.csv is invalid:\n" + "\n".join(errs))
    return rows


def _counts(rows) -> tuple[int, dict]:
    return len(rows), {g: sum(1 for r in rows for b in r["badges"] if b == g) for g in ("✅", "🔶", "🧪", "∅")}


def _matrix_alt(rows) -> str:
    n, c = _counts(rows)
    return (f"{n} technologies, grouped by family, each marked at one of seven readiness rungs (In production to Speculative) with "
            f"the grade of the simulator's model: {c['✅']} implemented, {c['🔶']} simplified, {c['🧪']} theoretical marks, {c['∅']} not "
            "modelled; Shipping and Roadmap hold no technology today.")


MATRIX_CAPTION = ("<strong>Readiness of the technology (rungs) against what the simulator models (marks).</strong> Rung words are "
                  "defined on this page as of September 2026; marks are copied from the capability matrix, a second, smaller mark is "
                  "the grade of the part the technology uses, and ∅ means no code at all. A ✅ model of a source that does not exist "
                  "is still a model of a source that does not exist. <em>Marks copied from the matrix.</em>")


def _grade_mark(s: K.Svg, badge: str, cx: float, cy: float, em: float) -> None:
    """The site's mark for one badge, centred; a struck-out circle where the simulator has no model."""
    if badge == CR.NOT_MODELLED:
        r = 0.40 * em
        s.circle(cx, cy, r, stroke="muted", sw=1.4)
        s.line(cx - 0.7 * r, cy + 0.7 * r, cx + 0.7 * r, cy - 0.7 * r, "muted", 1.4)
        return
    K._glyph_mark(s, GLYPH_SLUG[badge], cx - em / 2, cy, em, s.t["grades"][GLYPH_SLUG[badge]])


def _grade_key(s: K.Svg, x: float, y: float, size: float, per_line: int = 4, lead: float = 26) -> None:
    items = [("✅", "Implemented"), ("🔶", "Simplified"), ("🧪", "Theoretical"), (CR.NOT_MODELLED, "not modelled")]
    x0 = x
    for i, (badge, word) in enumerate(items):
        if i and i % per_line == 0:
            x, y = x0, y + lead
        _grade_mark(s, badge, x + size * 0.5, y - size * 0.34, size)
        s.text(x + size * 1.3, y, word, size=size, anchor="start", color="ink2")
        x += size * 1.3 + K.text_width(word, size) + size * 1.1


def draw_matrix(theme: str) -> str:
    """One line per technology, so a name is never broken; within a family the lines run from ready to speculative."""
    rows = _rows()
    name_x, marks_x, pitch, pad = 134.0, 350.0, 22.5, 11.0
    y_head, y_top = 60.0, 74.0
    size, step = 14.5, 5.0  # of the column heads; between two dots of a leader
    widths = {rung: K.text_width(rung, size) * 0.94 for rung in CR.RUNGS}
    gap = (P.X1 - marks_x - sum(widths.values())) / (len(CR.RUNGS) - 1)
    centre, x = {}, marks_x
    for rung in CR.RUNGS:
        centre[rung] = x + widths[rung] / 2
        x += widths[rung] + gap
    H = y_top + len(rows) * pitch + len(CR.FAMILIES) * 2 * pad + 70
    s = K.Svg(P.W, H, theme, "Readiness of the technology against what the simulator models", _matrix_alt(rows), generator=GENERATOR)
    bottom = y_top + len(rows) * pitch + len(CR.FAMILIES) * 2 * pad
    used = {r["rung"] for r in rows}
    s.line(marks_x + 34, 24, marks_x, 24, "muted", 1.2, arrow="end")
    s.text(marks_x + 44, 29, "closer to volume manufacturing", size=P.NOTE, anchor="start", color="muted")
    for rung in CR.RUNGS:
        s.text(centre[rung], y_head, rung, size=size, color="ink" if rung in used else "muted")
        s.line(centre[rung], y_top, centre[rung], bottom, "grid", 1.0)
    y = y_top
    for fam in CR.FAMILIES:
        s.line(P.X0, y, P.X1, y, "axis", 1.0)
        y += pad
        P.block(s, P.X0, y + pitch / 2 + 5.5, FAMILY_LINES[fam], size=P.BODY, color="ink", weight=600)
        for r in sorted((r for r in rows if r["family"] == fam), key=lambda r: CR.RUNGS.index(r["rung"])):
            cy, cx = y + pitch / 2, centre[r["rung"]]
            s.text(name_x, cy + 5.5, r["label"], size=P.NOTE, anchor="start")
            x0 = step * math.ceil((name_x + K.text_width(r["label"], P.NOTE) + 8) / step)  # so that the dots of all rows align
            if x0 < cx - 18:
                s.line(x0, cy, cx - 15, cy, "axis", 1.2, dash=f"0.1 {step - 0.1:g}")
            _grade_mark(s, r["badges"][0], cx, cy, 17)
            for k, b in enumerate(r["badges"][1:], 1):
                _grade_mark(s, b, cx + 1 + 15 * k, cy, 11.5)
            y += pitch
        y += pad
    s.line(P.X0, bottom, P.X1, bottom, "axis", 1.0)
    _grade_key(s, P.X0, bottom + 30, P.NOTE)
    s.text(P.X0, bottom + 54, "The mark grades the simulator’s model, not the technology; a second, smaller one the part of the model the technology uses.",
           size=P.NOTE, anchor="start", color="muted")
    s.h = bottom + 64
    return s.render()


def draw_matrix_narrow(theme: str) -> str:
    """The phone twin: the technologies rung by rung, their family at the right edge."""
    rows = _rows()
    f, pitch = P.NNOTE, 29.0
    s = K.Svg(P.NW, 100, theme, "Readiness of the technology against what the simulator models", _matrix_alt(rows), generator=GENERATOR)
    y = float(P.TOP)
    for rung in CR.RUNGS:
        mine = [r for r in rows if r["rung"] == rung]
        s.line(P.NX0, y - P.TOP + 1, P.NX1, y - P.TOP + 1, "axis", 1.0)
        s.text(P.NX0, y, rung, size=P.NHEAD, anchor="start", weight=600, color="ink" if mine else "muted")
        if not mine:
            s.text(P.NX1, y, "none today", size=f, anchor="end", color="muted")
        for r in sorted(mine, key=lambda r: CR.FAMILIES.index(r["family"])):
            y += pitch
            for k, b in enumerate(r["badges"]):
                _grade_mark(s, b, P.NX0 + 11 + 20 * k, y - 6, 19 if k == 0 else 13.5)
            s.text(P.NX0 + 46, y, r["label"], size=f, anchor="start")
            s.text(P.NX1, y, FAMILY_SHORT.get(r["family"], r["family"]), size=f, anchor="end", color="muted")
        y += P.TOP + 16
    s.line(P.NX0, y - P.TOP + 1, P.NX1, y - P.TOP + 1, "axis", 1.0)
    P.block(s, P.NX0, y, "The mark grades the simulator’s model, not the technology;\na second, smaller one the part the technology uses.", size=f)
    _grade_key(s, P.NX0, y + 58, f, per_line=2, lead=30)
    s.h = y + 100
    return s.render()


# ============================================================================
# registry
# ============================================================================
#: name -> (drawing, phone twin or None)
CHARTS = {
    "readiness-matrix": (draw_matrix, draw_matrix_narrow), "photons-per-feature": (draw_photons, None), "noon-fringes": (draw_noon, None),
    "source-landscape": (draw_landscape, None), "source-landscape-euv": (draw_landscape_euv, None),
    "multilayer-reflectance": (draw_mirrors, None), "poisson-floor": (draw_poisson, None), "two-routes": (draw_routes, None),
    "ebeam-write-time": (draw_ebeam, None),
}


def _gen(name: str):
    def gen() -> list[Path]:
        draw, narrow = CHARTS[name]
        return K.write_pair(name, draw, OUT, narrow=narrow)

    gen.__name__ = f"gen_{name.replace('-', '_')}"
    return gen


registry.register(_spec("readiness-matrix", "schematic", _matrix_alt(CR.load()), MATRIX_CAPTION, ("future/index.md",),
                        _gen("readiness-matrix"), narrow=True, hero_on=("future/index.md",)),
                  module="make_future_figures.py")
for _name, _alt, _caption, _page, _kw in (
    ("photons-per-feature", PHOTONS_ALT, PHOTONS_CAPTION, "future/stochastic-frontier.md", {}),
    ("noon-fringes", NOON_ALT, NOON_CAPTION, "future/quantum-and-exotic.md", {}),
    ("source-landscape", LANDSCAPE_ALT, LANDSCAPE_CAPTION, "future/quantum-and-exotic.md", {}),
    ("source-landscape-euv", LANDSCAPE_EUV_ALT, LANDSCAPE_EUV_CAPTION, "future/accelerator-light-sources.md",
     {"hero_on": ("future/accelerator-light-sources.md",)}),
    ("multilayer-reflectance", MIRROR_ALT, MIRROR_CAPTION, "future/beyond-euv.md", {}),
    ("poisson-floor", POISSON_ALT, POISSON_CAPTION, "future/stochastic-frontier.md", {}),
    ("two-routes", ROUTES_ALT, ROUTES_CAPTION, "future/beyond-euv.md", {}),
    ("ebeam-write-time", EBEAM_ALT, EBEAM_CAPTION, "future/alternative-patterning.md", {}),
):
    registry.register(_spec(_name, "figure", _alt, _caption, (_page,), _gen(_name), **_kw), module="make_future_figures.py")


def check() -> tuple[list[str], list[str]]:
    """Physical-correctness asserts (no drawing): the numbers printed on the figures and in the captions."""
    errors: list[str] = []
    warnings: list[str] = []
    # photons: the page's own numbers (future/index.md § Photons)
    for lam, want in ((193.0, 9.72), (13.5, 0.680), (6.7, 0.337)):
        got = photons_per_nm2_per_mj_cm2(lam)
        if abs(got - want) / want > 0.001:
            errors.append(f"photons-per-feature: {lam} nm gives {got:.3f} photons/nm² per mJ/cm², page says {want}")
    if not (800 < NOISE_LINE < 1000):
        errors.append("photons-per-feature: the 10 % 3σ line must be N = 900")
    # Poisson floor
    for t, mu in zip(TARGETS, MU_TARGETS):
        if not (poisson_cdf_half(mu) < t <= poisson_cdf_half(mu - 2)):
            errors.append(f"poisson-floor: μ for {t:g} is not the threshold")
    if MU_TARGETS != [122, 166]:
        errors.append(f"poisson-floor: thresholds {MU_TARGETS} differ from the page's 122 / 166")
    for mu, want in ((100, 2.4e-8), (144, 2.4e-11), (200, 3.7e-15)):
        got = poisson_cdf_half(mu)
        if abs(got - want) / want > 0.05:
            errors.append(f"poisson-floor: P(X ≤ μ/2) at μ = {mu} is {got:.2e}, page says {want:.1e}")
    page = registry.DOCS / "future" / "stochastic-frontier.md"
    if page.exists():
        text = page.read_text(encoding="utf-8")
        for _label, n in EXAMPLE_COUNTS:
            if f"{n} absorbed" not in text:
                warnings.append(f"poisson-floor: stochastic-frontier.md no longer prints '{n} absorbed'")
    # two routes: reproduce the page table
    for (hp, label, lam, nums), (na, lam_na2, sin_t, tm, ph) in zip(ROUTE_ROWS, ROUTE_TABLE):
        if abs(nums["na"] - na) > 0.0051 or abs(nums["lam_na2"] - lam_na2) > 0.06 or abs(nums["sin"] - sin_t) > 0.006 \
                or abs(nums["tm"] - tm) > 0.006 or abs(nums["photons"] - ph) > 0.6:
            errors.append(f"two-routes: {hp} nm via {label}: computed {nums}, page table says NA {na}, {lam_na2}, {sin_t}, {tm}, {ph}")
    # e-beam
    if abs(write_time_s(50.0, 1e-6) / 3600 - 9.8) > 0.2:
        errors.append("ebeam-write-time: 50 µC/cm² at 1 µA should be about 10 h")
    if abs(50e-6 * WAFER_AREA_CM2 / 36.0 - 1e-3) > 0.1e-3:
        errors.append("ebeam-write-time: 100 wph at 50 µC/cm² should need about 1 mA")
    # mirrors: the page table (R = 0.70: 11 reflections → 2.0 %)
    if abs(left_after(70.0) - 2.0) > 0.05:
        errors.append(f"multilayer-reflectance: 0.70^11 = {left_after(70.0):.2f} %, page table says 2.0 %")
    # readiness
    errors += CR.validate()
    # source CSV
    if N_SOURCE_ROWS != 51:
        warnings.append(f"source-landscape: {N_SOURCE_ROWS} rows in source_power_vs_wavelength.csv (captions say 51)")
    return errors, warnings


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if "--check" in argv:
        e, w = check()
        for x in w:
            print("warning:", x)
        for x in e:
            print("error:", x)
        print(f"future figures check: {len(e)} error(s), {len(w)} warning(s)")
        return 1 if e else 0
    only = [a for a in argv if not a.startswith("--")]
    for name in CHARTS:
        if only and name not in only:
            continue
        for p in _gen(name)():
            print(f"wrote {registry.rel_to_repo(p)} ({p.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
