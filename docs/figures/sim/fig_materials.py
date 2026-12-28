"""Materials figures (group ``materials``).

* ``materials-bragg-anim`` — a two-layer CSS-animated SVG (svgkit) whose curves are the engine's
  ``MultilayerMirror`` reflectance; the stack and phasor panels are schematic and say so;
* ``materials-optical-constants`` — δ, β from the embedded CXRO/Henke tables and n(λ) of the VUV
  crystals from the database's Sellmeier fits, with the derived crop ``materials-optical-constants-vuv``
  for ``history/157nm-detour.md``;
* ``materials-coverage-bands`` — the range policy *probed* from ``refractive_index`` (a band where it
  returns a value, a gap where it raises) and asserted against the page's range table in ``compute()``.

Every number is computed in ``compute()`` so ``make_all.py --verify`` runs the asserts without drawing.
"""

from __future__ import annotations

import math

import numpy as np

import style as S
import svgkit as K
from common import FigureSpec, native, register

EV_NM = 1239.84193          # hc in eV·nm
GENERATOR = "docs/figures/sim/fig_materials.py"

# ---------------------------------------------------------------------------
# The Bragg animation: eight bilayers, their phasor sum, the engine's R(λ) and R(θ)
# ---------------------------------------------------------------------------

MOSI = dict(periods=40, period_nm=6.9, gamma=0.4)
SHOWN_BILAYERS = 8
BRAGG_ANGLES = (0.0, 5.0, 10.0, 15.0, 20.0)
#: materials.md "Multilayer mirrors" table — the page's own numbers, asserted against the engine in compute()
BRAGG_DOC = dict(peak_nm=13.48, peak_r=0.730, fwhm_nm=0.63,
                 s=(72.9, 72.2, 53.2, 15.8, 4.2), p=(72.9, 71.5, 44.0, 10.2, 1.5))
T_A, T_B, T_HOLD, T_BACK = 6.0, 5.0, 1.5, 0.5     # λ sweep · θ sweep · hold at 20° · return to the resting state
T_TOTAL = T_A + T_B + T_HOLD + T_BACK
DT = 0.25


def bragg_compute(fast: bool):
    huv = native()
    m40 = huv.MultilayerMirror.mo_si(MOSI["periods"], MOSI["period_nm"], MOSI["gamma"])
    m8 = huv.MultilayerMirror.mo_si(SHOWN_BILAYERS, MOSI["period_nm"], MOSI["gamma"])
    lam = np.linspace(12.5, 14.5, 81 if fast else 201)
    r_lam = {th: np.asarray(m40.reflectance_curve(lam, angle_deg=th, polarization="s")) for th in BRAGG_ANGLES}
    r_lam_8 = np.asarray(m8.reflectance_curve(lam, angle_deg=0.0, polarization="s"))
    peak_nm, peak_r = m40.peak(12.8, 14.2)
    fwhm = m40.bandwidth_fwhm_nm(12.8, 14.2)
    theta = np.linspace(0.0, 25.0, 51 if fast else 126)
    r_s = np.asarray(m40.reflectance_vs_angle(13.5, theta, "s"))
    r_p = np.asarray(m40.reflectance_vs_angle(13.5, theta, "p"))
    s_marks = [float(m40.reflectance(13.5, th, "s")) for th in BRAGG_ANGLES]
    p_marks = [float(m40.reflectance(13.5, th, "p")) for th in BRAGG_ANGLES]
    # the mean index of a bilayer at 13.5 nm (for the refraction term of the schematic phase step)
    d_mo, _ = huv.xray_optical_constants("Mo", [13.5])
    d_si, _ = huv.xray_optical_constants("Si", [13.5])
    n_bar = 1.0 - (MOSI["gamma"] * float(np.asarray(d_mo)[0]) + (1 - MOSI["gamma"]) * float(np.asarray(d_si)[0]))
    # --- physical asserts (make_all.py --verify): the engine reproduces the page's table ---
    assert abs(peak_nm - BRAGG_DOC["peak_nm"]) < 0.015, f"Mo/Si peak at {peak_nm:.3f} nm, page says {BRAGG_DOC['peak_nm']}"
    assert abs(peak_r - BRAGG_DOC["peak_r"]) < 0.002, f"Mo/Si peak {peak_r:.4f}, page says {BRAGG_DOC['peak_r']}"
    assert abs(fwhm - BRAGG_DOC["fwhm_nm"]) < 0.01, f"FWHM {fwhm:.3f} nm, page says {BRAGG_DOC['fwhm_nm']}"
    for got, want in zip(s_marks, BRAGG_DOC["s"]):
        assert abs(100 * got - want) < 0.15, f"R_s at 13.5 nm: {100 * got:.1f} % vs the page's {want}"
    for got, want in zip(p_marks, BRAGG_DOC["p"]):
        assert abs(100 * got - want) < 0.15, f"R_p at 13.5 nm: {100 * got:.1f} % vs the page's {want}"
    assert r_lam_8.max() < peak_r, "eight bilayers must reflect less than forty"
    return {"lam": lam, "r_lam": r_lam, "r_lam_8": r_lam_8, "peak": (float(peak_nm), float(peak_r)), "fwhm": float(fwhm),
            "theta": theta, "r_s": r_s, "r_p": r_p, "n_bar": n_bar, "peak_8": float(r_lam_8.max())}


def _timeline():
    """(t, λ, θ) samples of the 13 s timeline: λ 12.5 → 14.5 → 13.5 at θ = 0, then θ 0 → 20° at 13.5, hold, return.

    The two quick returns are sampled more finely, so that the markers stay on their curves.
    """
    out = []
    t = 0.0
    while t <= T_TOTAL + 1e-9:
        if t <= T_A - 0.5:
            lam, th = 12.5 + 2.0 * t / (T_A - 0.5), 0.0
        elif t <= T_A:
            lam, th = 14.5 - 1.0 * (t - (T_A - 0.5)) / 0.5, 0.0
        elif t <= T_A + T_B:
            lam, th = 13.5, 20.0 * (t - T_A) / T_B
        elif t <= T_A + T_B + T_HOLD:
            lam, th = 13.5, 20.0
        else:
            lam, th = 13.5, 20.0 * (1 - (t - T_A - T_B - T_HOLD) / T_BACK)
        out.append((round(t, 3), lam, th))
        returning = T_A - 0.5 <= t < T_A or t >= T_TOTAL - T_BACK
        t = round(t + (DT / 5 if returning else DT), 3)
    return out


def _phase_step(lam: float, theta_deg: float, peak_nm: float, n_bar: float) -> float:
    """Schematic phase step per bilayer: 2π at the computed peak, scaled by λ_peak/λ and the refraction term q̄(θ)/q̄(0)."""
    q0 = n_bar
    q = math.sqrt(max(n_bar ** 2 - math.sin(math.radians(theta_deg)) ** 2, 1e-9))
    return 2 * math.pi * (peak_nm / lam) * (q / q0)


def bragg_draw(d, th: S.Theme) -> str:
    s = K.Svg(K.PLATE_W, 404, th.name, "Why a 13.5 nm mirror is a Bragg stack", BRAGG_ALT, generator=GENERATOR, pad=2)
    anim = K.Anim(s, loops=3)
    peak_nm, peak_r = d["peak"]
    n_bar = d["n_bar"]
    timeline = _timeline()
    light = s.light(13.5)
    xs, xp, xc = 0, 262, 522   # the three parts: stack, phasors, charts
    # ---------------------------------------------------------------- the stack (schematic)
    s.heading(xs, 1, 228, f"Eight of {MOSI['periods']} Mo/Si bilayers")
    s.para(xs, 44, f"d = {MOSI['period_nm']} nm, Γ(Mo) = {MOSI['gamma']}; one partial reflection each, drawn side by side", 228)
    d_mo, d_si, stack_w = 10.0, 15.0, 196.0    # Γ = 0.4 of a 25-unit bilayer
    x_hit, y_top = 46.0, 156.0                 # where the incident ray meets the top interface
    for k in range(SHOWN_BILAYERS):
        y = y_top + k * (d_mo + d_si)
        s.rect(xs, y, stack_w, d_mo, fill=s.tint("ink", 0.34), stroke="none")
        s.rect(xs, y + d_mo, stack_w, d_si, fill=s.tint("ink", 0.12), stroke="none")
    y_bot = y_top + SHOWN_BILAYERS * (d_mo + d_si)
    s.rich(xs + stack_w + 8, y_top + 9.5, "Mo")
    s.rich(xs + stack_w + 8, y_top + d_mo + 12.5, "Si")
    s.rich(xs, y_bot + 22, "32 more bilayers on SiO₂", color="muted")
    y_ray = y_top - 60
    reflections = [(x_hit + 12 + 9.5 * k, y_top + k * (d_mo + d_si)) for k in range(SHOWN_BILAYERS)]

    def rays(moving: bool):
        """The incident ray, its path through the stack and a reflected ray per bilayer, each turning about its foot."""
        def turning(cls, x, y):  # CSS turns an SVG group about the viewport's origin unless told otherwise
            return s.group(cls if moving else None,
                           extra=f'style="transform-origin:{K.fmt(x)}px {K.fmt(y)}px"' if moving else "")
        with turning("ain", x_hit, y_top):
            s.line(x_hit, y_ray, x_hit, y_top, light, 2.4, arrow="end")
        with turning("atr", x_hit, y_top):
            s.line(x_hit, y_top, x_hit, y_bot, light, 1.2, dash="3 3")
        for x, y in reflections:
            with turning("ar", x, y):
                s.line(x, y, x, y_ray, light, 1.4, arrow="end")

    # ---------------------------------------------------------------- the phasors (schematic)
    s.heading(xp, 1, 228, "The sum of their amplitudes")
    s.para(xp, 44, f"Equal lengths, no absorption; the phase step is set to line them up at the computed peak, {peak_nm:.2f} nm", 228)
    step = 21.0
    cx0, cy0 = xp + (228 - SHOWN_BILAYERS * step) / 2, 238.0     # the tail of the first phasor
    x_read, y_read = xp + 114, y_bot + 22

    def phasor_chain(dphi: float):
        """(tail, angle°) of each phasor and the tip of the chain for one phase step (math angle → SVG y down)."""
        tails, tx, ty = [], cx0, cy0
        for k in range(SHOWN_BILAYERS):
            ang = k * dphi
            tails.append((tx, ty, -math.degrees(ang)))
            tx += step * math.cos(ang)
            ty -= step * math.sin(ang)
        return tails, (tx, ty)

    for lam_end, dy in ((12.5, -14), (14.5, 21)):    # the two ends of the sweep, for comparison
        tails, tip = phasor_chain(_phase_step(lam_end, 0.0, peak_nm, n_bar))
        s.polyline([*((tx, ty) for tx, ty, _a in tails), tip], "axis", 1.4)
        s.circle(*tip, 3, fill="muted", stroke="none")
        s.rich(tip[0] - 4, tip[1] + dy, f"{lam_end} nm", color="muted")

    def phasors(moving: bool, dphi: float):
        """The chain of eight phasors and their sum: static (still) or class-driven (animated)."""
        tails, tip = phasor_chain(dphi)
        for k, (tx, ty, ang) in enumerate(tails):
            still = f"translate({K.fmt(tx)} {K.fmt(ty)}) rotate({K.fmt(ang)})"
            with s.group(f"ap{k}" if moving else None, transform=None if moving else still):
                s.line(0, 0, step - 2, 0, light, 2.0, arrow="end")
        if moving:
            # a filled 1-unit bar (not a stroked line: round caps would scale with the length) stretched to the tip
            with s.group("ares", extra=f'style="transform-origin:{K.fmt(cx0)}px {K.fmt(cy0)}px"'):
                s.rect(cx0, cy0 - 1.2, 1, 2.4, fill="accent", stroke="none")
            s.circle(0, 0, 5, fill="accent", stroke="surface", sw=1.5, cls="atip")
        else:
            s.line(cx0, cy0, tip[0], tip[1], "accent", 2.4)
            s.circle(tip[0], tip[1], 5, fill="accent", stroke="surface", sw=1.5)

    # ---------------------------------------------------------------- the charts (engine data)
    lam = d["lam"]
    s.heading(xc, 1, 278, "Computed reflectance")
    s.para(xc, 44, f"{MOSI['periods']} bilayers, ideal interfaces: {100 * peak_r:.1f} % at {peak_nm:.2f} nm, {d['fwhm']:.2f} nm wide", 278)
    percent = [(0.0, "0"), (0.4, "40 %"), (0.8, "80 %")]
    c1 = K.Plot(s, xc + 38, 90, 224, 104, (12.5, 14.5), (0.0, 0.8))
    c1.yaxis(percent)
    c1.xaxis([(v, f"{v:g}") for v in (12.5, 13.0, 13.5, 14.0, 14.5)], label="wavelength (nm), s-polarized")
    c1.curve(list(zip(lam, d["r_lam_8"])), "muted", 1.4, dash="4 3")
    for th_ in BRAGG_ANGLES:
        c1.curve(list(zip(lam, d["r_lam"][th_])), "blue", cls=f"lc{int(th_)}", opacity=1.0 if th_ == 0 else 0.0)
    s.rich(c1.px(14.5), c1.py(d["peak_8"]) - 4, "8 bilayers", anchor="end", halo=True)
    c2 = K.Plot(s, xc + 38, 262, 224, 94, (0.0, 25.0), (0.0, 0.8))
    c2.yaxis(percent)
    c2.xaxis([(v, f"{v}°") for v in range(0, 26, 5)], label="angle of incidence at 13.5 nm")
    c2.curve(list(zip(d["theta"], d["r_s"])), "blue")
    c2.curve(list(zip(d["theta"], d["r_p"])), "orange")
    r_s_at = lambda th_: float(np.interp(th_, d["theta"], d["r_s"]))  # noqa: E731
    r_p_at = lambda th_: float(np.interp(th_, d["theta"], d["r_p"]))  # noqa: E731
    s.rich(c2.px(10.4) + 10, c2.py(r_s_at(10.4)) + 3, "s (TE)")
    s.rich(c2.px(10.6) - 10, c2.py(r_p_at(10.6)) + 6, "p (TM)", anchor="end")

    # ---------------------------------------------------------------- the animation
    # phasor transforms, ray rotations, markers and readouts, all keyed on the same timeline
    kf_p = [anim.keyframes(f"ph{k}", T_TOTAL) for k in range(SHOWN_BILAYERS)]
    kf_tip = anim.keyframes("tip", T_TOTAL)
    kf_res = anim.keyframes("res", T_TOTAL)
    kf_m1 = anim.keyframes("m1", T_TOTAL)
    kf_ms = anim.keyframes("ms", T_TOTAL)
    kf_mp = anim.keyframes("mp", T_TOTAL)
    kf_in = anim.keyframes("rin", T_TOTAL)
    kf_tr = anim.keyframes("rtr", T_TOTAL)
    kf_r = anim.keyframes("rr", T_TOTAL)           # one rotate() track for all eight reflected rays
    nearest_angle = lambda th_: min(BRAGG_ANGLES, key=lambda a: abs(a - th_))  # noqa: E731
    tracks = [*kf_p, kf_tip, kf_res, kf_m1, kf_ms, kf_mp, kf_in, kf_tr, kf_r]
    samples: dict[int, list[tuple[float, str]]] = {id(kf): [] for kf in tracks}

    def put(kf, t, css):
        samples[id(kf)].append((t, css))
    for t, lam_t, th_t in timeline:
        dphi = _phase_step(lam_t, th_t, peak_nm, n_bar)
        tails, tip = phasor_chain(dphi)
        for k, (tx, ty, ang) in enumerate(tails):
            put(kf_p[k], t, f"transform:translate({K.fmt(tx)}px,{K.fmt(ty)}px) rotate({K.fmt(ang)}deg)")
        put(kf_tip, t, f"transform:translate({K.fmt(tip[0])}px,{K.fmt(tip[1])}px)")
        length = math.hypot(tip[0] - cx0, tip[1] - cy0)
        res_ang = math.degrees(math.atan2(tip[1] - cy0, tip[0] - cx0))
        put(kf_res, t, f"transform:rotate({K.fmt(res_ang)}deg) scale({K.fmt(max(length, 0.5))},1)")
        r_here = float(np.interp(lam_t, lam, d["r_lam"][nearest_angle(th_t)]))
        put(kf_m1, t, f"transform:translate({K.fmt(c1.px(lam_t))}px,{K.fmt(c1.py(r_here))}px)")
        put(kf_ms, t, f"transform:translate({K.fmt(c2.px(th_t))}px,{K.fmt(c2.py(r_s_at(th_t)))}px)")
        put(kf_mp, t, f"transform:translate({K.fmt(c2.px(th_t))}px,{K.fmt(c2.py(r_p_at(th_t)))}px)")
        put(kf_in, t, f"transform:rotate({K.fmt(-th_t)}deg)")
        put(kf_tr, t, f"transform:rotate({K.fmt(-th_t * 1.03)}deg)")
        put(kf_r, t, f"transform:rotate({K.fmt(th_t)}deg)")
    # a keyframe is emitted only where an element's state changes (the ends of every constant run are kept, so the
    # linear interpolation between kept frames reproduces the dense timeline exactly); this keeps the file under the cap
    for kf in tracks:
        seq = samples[id(kf)]
        for i, (t, css) in enumerate(seq):
            if i == 0 or i == len(seq) - 1 or css != seq[i - 1][1] or css != seq[i + 1][1]:
                kf.at(t, css)
    for k in range(SHOWN_BILAYERS):
        anim.animate(f".ap{k}", f"ph{k}", T_TOTAL)
    anim.animate(".ar", "rr", T_TOTAL)
    anim.animate(".atip", "tip", T_TOTAL)
    anim.animate(".ares", "res", T_TOTAL)
    anim.animate(".am1", "m1", T_TOTAL)
    anim.animate(".ams", "ms", T_TOTAL)
    anim.animate(".amp", "mp", T_TOTAL)
    anim.animate(".ain", "rin", T_TOTAL)
    anim.animate(".atr", "rtr", T_TOTAL)

    def switch(name: str, shown):
        """An element of class ``name`` that is visible while ``shown(λ, θ)`` holds, with 50 ms cross-fades."""
        kf = anim.keyframes(name, T_TOTAL)
        seq = [(t, 1.0 if shown(lam_t, th_t) else 0.0) for t, lam_t, th_t in timeline]
        for i, (t, v) in enumerate(seq):
            if i == 0 or v != seq[i - 1][1]:
                if i > 0:
                    kf.at(t - 0.05, f"opacity:{seq[i - 1][1]:g}")
                kf.at(t, f"opacity:{v:g}")
        kf.at(T_TOTAL, f"opacity:{seq[-1][1]:g}")
        anim.animate(f".{name}", name, T_TOTAL)
    for th_ in BRAGG_ANGLES:
        switch(f"lc{int(th_)}", lambda _lam, th_t, a=th_: nearest_angle(th_t) == a)
    readouts = [(12.5 + 0.25 * i, 0.0) for i in range(9)] + [(13.5, a) for a in BRAGG_ANGLES]

    def current(lam_t, th_t):
        """Index of the readout text that is visible at (λ, θ)."""
        if th_t > 0.01:
            return 9 + BRAGG_ANGLES.index(nearest_angle(th_t))
        return int(round((lam_t - 12.5) / 0.25))
    for j in range(len(readouts)):
        switch(f"ro{j}", lambda lam_t, th_t, j=j: current(lam_t, th_t) == j)

    def readout(lam_r, th_r, **kw):
        s.text(x_read, y_read, f"λ = {lam_r:.2f} nm, θ = {th_r:.0f}°", size=K.HEAD, weight=600, **kw)
    with anim.layer("anim"):
        rays(True)
        phasors(True, _phase_step(12.5, 0.0, peak_nm, n_bar))     # draws the chain, the bar of the sum and its tip
        s.circle(0, 0, 5, fill="blue", stroke="surface", sw=1.5, cls="am1")
        s.circle(0, 0, 5, fill="blue", stroke="surface", sw=1.5, cls="ams")
        s.circle(0, 0, 5, fill="orange", stroke="surface", sw=1.5, cls="amp")
        for j, (lam_r, th_r) in enumerate(readouts):
            readout(lam_r, th_r, cls=f"ro{j}", opacity=0.0)
    with anim.layer("still"):
        rays(False)
        phasors(False, _phase_step(13.5, 0.0, peak_nm, n_bar))
        s.circle(c1.px(13.5), c1.py(float(np.interp(13.5, lam, d["r_lam"][0.0]))), 5, fill="blue", stroke="surface", sw=1.5)
        s.circle(c2.px(0.0), c2.py(r_p_at(0.0)), 5, fill="orange", stroke="surface", sw=1.5)
        s.circle(c2.px(0.0), c2.py(r_s_at(0.0)), 5, fill="blue", stroke="surface", sw=1.5)
        readout(13.5, 0.0)
    anim.install()
    return s.render()


BRAGG_ALT = ("Animated cross-section of eight Mo/Si bilayers with one reflected ray each, the eight reflections "
             "summed as rotating phasors that line up at the Bragg peak, and the computed reflectance against "
             "wavelength near 13.5 nm and against incidence angle for s and p polarization.")

register(FigureSpec(
    name="materials-bragg-anim",
    group="materials",
    compute=bragg_compute,
    draw=bragg_draw,
    fmt="svg",
    subdir="anim",
    alt=BRAGG_ALT,
    caption="<strong>A 13.5 nm mirror is a Bragg stack: the partial reflections add up only near the peak.</strong> The "
            "bilayers and the sum of their amplitudes are a schematic with equal amplitudes and no absorption; the "
            "reflectance is computed, for ideal interfaces. The sweep tunes the wavelength at normal incidence, then "
            "the angle, where the peak walks to shorter wavelengths and s and p separate. <em>Model: EUV/BEUV "
            "multilayer mirrors ✅ (Parratt recursion, CXRO/Henke constants; measured Mo/Si mirrors reach ~70 %).</em>",
    pages=("materials.md",),
    extra={"loops": 3, "duration_s": T_TOTAL},
))


# ---------------------------------------------------------------------------
# Optical constants across the bands (Henke δ, β; Sellmeier n(λ) in the VUV)
# ---------------------------------------------------------------------------

HENKE_MATERIALS = ("Si", "Mo", "Ru", "Ta", "La", "B4C", "Au")
HENKE_LABELS = {"B4C": "B₄C"}
#: the Si L₂,₃, B K and Mo M₄,₅ edges (X-ray Data Booklet values, for orientation only)
EDGES_EV = {"Si": 99.8, "B4C": 188.0, "Mo": 228.0}
LINES_NM = {"13.5 nm": 13.5, "6.7 nm": 6.7}
#: materials.md "Range policy" + "Sellmeier models" tables: accepted range and where the page calls the fit checked.
SELLMEIER = {
    "CaF2": dict(label="CaF₂", lo=125.0, checked_from=230.0),
    "MgF2": dict(label="MgF₂", lo=115.0, checked_from=200.0),
    "LiF": dict(label="LiF", lo=105.0, checked_from=200.0),
    "BaF2": dict(label="BaF₂", lo=135.0, checked_from=200.0),
    "SiO2": dict(label="SiO₂ (fused silica)", lo=165.0, checked_from=165.0),
}
VUV_TABLE = {"AlF3": "AlF₃", "Na3AlF6": "Na₃AlF₆", "LaF3": "LaF₃", "GdF3": "GdF₃", "VUV_resist": "resist stand-in"}
#: which tabulated entries share a dot at 157 nm, and where their names stand (pixels from it)
VUV_DOT_LABELS = ((("AlF3",), 9, 0), (("Na3AlF6",), 9, 0), (("LaF3",), 14, 62), (("GdF3", "VUV_resist"), 27, 36))
VUV_LINES = {"Ar₂ 126": 126.0, "F₂ 157.63": 157.63, "ArF 193.4": 193.4, "KrF 248": 248.0}
#: capability-matrix.md "Materials database" row: Si at 13.5 nm through the Henke fallback
SI_EUV_DOC = (0.999001, 0.001826)


def optical_constants_compute(fast: bool):
    huv = native()
    energy = np.logspace(np.log10(30.5), np.log10(29900.0), 160 if fast else 420)
    lam = EV_NM / energy
    henke = {}
    for f in HENKE_MATERIALS:
        delta, beta = huv.xray_optical_constants(f, lam)
        henke[f] = (np.asarray(delta), np.asarray(beta))
    d_si, b_si = huv.xray_optical_constants("Si", [13.5])
    n_si = huv.refractive_index("Si", 13.5)          # the fallback the matrix row describes
    assert abs((1 - float(np.asarray(d_si)[0])) - SI_EUV_DOC[0]) < 1e-5 and abs(float(np.asarray(b_si)[0]) - SI_EUV_DOC[1]) < 1e-5
    assert abs(n_si.real - SI_EUV_DOC[0]) < 1e-5 and abs(n_si.imag - SI_EUV_DOC[1]) < 1e-5, "Si fallback differs from the matrix row"
    _, b_b4c = huv.xray_optical_constants("B4C", [6.5, 6.7])
    assert float(np.asarray(b_b4c)[1]) < float(np.asarray(b_b4c)[0]), "B4C must be more transparent at 6.7 nm than above the B K edge"
    # the VUV crystals: n(λ) inside each accepted range, probed point by point (no extrapolation exists to draw)
    lam_v = np.arange(100.0, 300.0 + 1e-9, 1.0 if fast else 0.5)
    sell = {}
    for name, info in SELLMEIER.items():
        vals = []
        for l in lam_v:
            try:
                vals.append(huv.refractive_index(name, float(l)).real)
            except ValueError:
                vals.append(np.nan)
        vals = np.asarray(vals)
        inside = lam_v >= info["lo"]
        assert np.all(np.isfinite(vals[inside])), f"{name}: a lookup inside its accepted range failed"
        assert np.all(~np.isfinite(vals[~inside])), f"{name}: a lookup below its stated range returned a value"
        try:
            huv.refractive_index(name, info["lo"] - 1.0)
            raise AssertionError(f"{name}: no error 1 nm below its accepted range")
        except ValueError:
            pass
        sell[name] = vals
    dots = {name: [(l, huv.refractive_index(name, l).real) for l in (126.0, 157.0)] for name in VUV_TABLE}
    return {"energy": energy, "henke": henke, "lam_v": lam_v, "sell": sell, "dots": dots}


def _split_sign(x, y):
    """Segments of (x, |y|) where y keeps one sign: [(xs, ys, negative?), …]."""
    out, start = [], 0
    sign = np.sign(y)
    for i in range(1, len(y) + 1):
        if i == len(y) or sign[i] != sign[start]:
            out.append((x[start:i], np.abs(y[start:i]), bool(sign[start] < 0)))
            start = i
    return out


def optical_constants_draw(d, th: S.Theme):
    fig, ground = S.canvas(VUV_TOP_PX + 342)
    energy = d["energy"]
    ax_d, ax_b = (S.place(fig, x0, 46, 296, 240) for x0 in (34, 436))
    ends_d, ends_b = [], []
    for slot, f in enumerate(HENKE_MATERIALS, start=1):
        delta, beta = d["henke"][f]
        col = th.s(slot)
        for xs, ys, neg in _split_sign(energy, delta):
            ax_d.plot(xs, ys, color=col, linestyle=(0, (2, 1.4)) if neg else "-", zorder=3)
        ax_b.plot(energy, beta, color=col, zorder=3)
        label = HENKE_LABELS.get(f, f)
        ends_d.append((3e4, max(abs(delta[-1]), 4e-7), label))
        ends_b.append((3e4, max(beta[-1], 1e-10), label))   # B₄C's β leaves the axes before 30 keV
    for ax, lo, ends in ((ax_d, 1e-7, ends_d), (ax_b, 1e-10, ends_b)):
        S.style_axes(ax, th)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(30, 3e4)
        ax.set_ylim(lo, 8.0)
        ax.set_yticks([10.0 ** e for e in range(-10, 1, 2) if 10.0 ** e >= lo])
        ax.minorticks_off()
        ax.set_xticks([100, 1e3, 1e4], ["100 eV", "1 keV", "10 keV"])
        ax.set_xlabel("Photon energy")
        for (name, nm), side in zip(LINES_NM.items(), ("left", "right")):
            S.limit_line(ax, EV_NM / nm, th, name, where=0.985, side=side)
        S.pointers(ax, list(EDGES_EV.values()), [th.s(HENKE_MATERIALS.index(f) + 1) for f in EDGES_EV], th)
        S.end_labels(ax, ends, th)
    ax_d.set_title("Refraction: δ")
    ax_d.set_ylabel("n = 1 − δ + iβ, dashed where δ is negative")
    ax_b.set_title("Absorption: β")
    ax_b.set_ylabel("The imaginary part of the index")
    # the VUV crystals under them: a picture of its own, cropped for the history chapter
    S.heading(ground, 34, VUV_TOP_PX + 18, "Refractive index of the VUV crystals", th)
    marks = [S.swatch(th.ink2, th), S.swatch(th.ink2, th, "dash"), S.swatch(th.ink2, th, "o", filled=False), S.swatch(th.ink2, th, "o")]
    S.key_row(ground, 34, VUV_TOP_PX + 38, marks,
              ["fit in its checked range", "extrapolated", "start of the accepted range", "approximate VUV table"], columnspacing=1.6)
    ax_n = S.place(fig, 34, VUV_TOP_PX + 54, 610, 240)
    S.style_axes(ax_n, th)
    lam_v = d["lam_v"]
    ends_n = []
    for slot, (name, info) in enumerate(SELLMEIER.items(), start=1):
        vals, col = d["sell"][name], th.s(slot)
        inside = np.isfinite(vals)
        checked = inside & (lam_v >= info["checked_from"])
        extrapolated = inside & (lam_v <= info["checked_from"])
        ax_n.plot(lam_v[extrapolated], vals[extrapolated], color=col, linestyle=(0, (3, 1.8)), zorder=3)
        ax_n.plot(lam_v[checked], vals[checked], color=col, zorder=3)
        first = int(np.argmax(inside))
        S.dot(ax_n, [lam_v[first]], [vals[first]], col, th, filled=False, zorder=5)
        ends_n.append((300.0, vals[-1], info["label"]))
    for pts in d["dots"].values():
        S.dot(ax_n, *zip(*pts), th.ink2, th, 7.4, zorder=4)
    for names, dx, dy in VUV_DOT_LABELS:
        S.note(ax_n, d["dots"][names[0]][-1], " and\n".join(VUV_TABLE[n] for n in names), th, dx, dy, leader=dy != 0, va="center")
    ax_n.set_xlim(100, 300)
    ax_n.set_ylim(1.2, 2.1)
    ax_n.set_yticks([1.2, 1.4, 1.6, 1.8, 2.0])
    ax_n.set_xlabel("Wavelength (nm)")
    for name, nm in VUV_LINES.items():
        S.limit_line(ax_n, nm, th, f"{name} nm", where=0.985, side="right")
    S.end_labels(ax_n, ends_n, th)
    return fig


OPTICAL_ALT = ("Henke optical constants delta and beta of seven materials on log axes from 30 eV to 30 keV, with the "
               "Si, B and Mo edges and the 13.5 and 6.7 nm lines; below them the refractive index of five VUV crystals "
               "from 100 to 300 nm, each drawn only inside its range and dashed where extrapolated.")
VUV_ALT = ("Refractive index of calcium fluoride, magnesium fluoride, lithium fluoride, barium fluoride and fused silica "
           "between 100 and 300 nm, each curve starting at its accepted-range edge and dashed where the Sellmeier fit is "
           "extrapolated, with the 126, 157.63, 193.4 and 248 nm lines marked.")
#: where the crystals' part of the canvas begins; its crop, in pixels of the 2× PNG, is everything below
VUV_TOP_PX = 352
VUV_CROP_BOX = (0, 2 * VUV_TOP_PX, 2 * S.COLUMN_PX, 2 * 342)

register(FigureSpec(
    name="materials-optical-constants",
    group="materials",
    compute=optical_constants_compute,
    draw=optical_constants_draw,
    alt=OPTICAL_ALT,
    caption="<strong>The database spans the bands: CXRO/Henke constants from 30 eV to 30 keV, Sellmeier "
            "fits in the VUV.</strong> Above, δ and β of Si, Mo, Ru, Ta, La, B₄C and Au (triangles: the Si L, "
            "B K and Mo M edges); below, n(λ) of the VUV crystals inside each entry's accepted range, with "
            "dots for the tabulated VUV coatings and the resist stand-in (approximate transcriptions, "
            "never measured resist data). <em>Model: X-ray/EUV/BEUV optical constants (CXRO/Henke) ✅ · "
            "materials database 🔶 (Sellmeier fits extrapolated into the VUV; VUV tables "
            "approximate).</em>",
    pages=("materials.md",),
    extra={"crops": {"vuv": dict(
        pages=("history/157nm-detour.md",),
        alt=VUV_ALT,
        caption="<strong>Of the lens materials, only the fluorides reach 157 nm.</strong> Refractive index from the "
                "Sellmeier fits in the materials database, each curve drawn only inside its accepted range (CaF₂ from "
                "125 nm, MgF₂ 115, LiF 105, BaF₂ 135, fused silica 165) and dashed where the fit is extrapolated. At "
                "the F₂ line, 157.63 nm, the fit gives CaF₂ 1.557 against about 1.559 measured. <em>Model: materials "
                "database 🔶 (Sellmeier fits extrapolated into the VUV; VUV tables approximate).</em>",
        kind="figure",
        box=VUV_CROP_BOX,
    )}},
))


# ---------------------------------------------------------------------------
# Coverage bands: the range policy probed from refractive_index
# ---------------------------------------------------------------------------

HENKE_LO, HENKE_HI = 0.0413, 41.3
#: materials.md "Range policy (no silent extrapolation)" table, transcribed: entry → [(lo, hi, source), …]
PAGE_RANGES = {
    "CaF2": [(125.0, 2000.0, "sellmeier")], "MgF2": [(115.0, 2000.0, "sellmeier")], "LiF": [(105.0, 2000.0, "sellmeier")],
    "BaF2": [(135.0, 2000.0, "sellmeier")],
    "SiO2": [(HENKE_LO, HENKE_HI, "fallback"), (165.0, 2000.0, "sellmeier")],
    "Cr": [(HENKE_LO, HENKE_HI, "fallback"), (125.0, 161.0, "vuv")], "Si": [(HENKE_LO, HENKE_HI, "fallback"), (125.0, 161.0, "vuv")],
    "AlF3": [(125.0, 158.0, "vuv")], "Na3AlF6": [(125.0, 158.0, "vuv")], "LaF3": [(125.0, 158.0, "vuv")], "GdF3": [(125.0, 158.0, "vuv")],
    "VUV_resist": [(125.0, 158.0, "vuv")], "VUV_BARC": [(125.0, 158.0, "vuv")],
    "Si_euv": [(HENKE_LO, HENKE_HI, "henke")], "Mo_euv": [(HENKE_LO, HENKE_HI, "henke")], "Ru_euv": [(HENKE_LO, HENKE_HI, "henke")],
    "Ta_euv": [(HENKE_LO, HENKE_HI, "henke")], "La_beuv": [(HENKE_LO, HENKE_HI, "henke")], "B4C_beuv": [(HENKE_LO, HENKE_HI, "henke")],
    "EUV_resist": [(HENKE_LO, HENKE_HI, "standin")], "MOx_resist": [(HENKE_LO, HENKE_HI, "standin")], "BEUV_resist": [(HENKE_LO, HENKE_HI, "standin")],
    "henke:B4C@2.52": [(HENKE_LO, HENKE_HI, "henke")],
}
SELLMEIER_CHECKED = {"CaF2": 230.0, "MgF2": 200.0, "LiF": 200.0, "BaF2": 200.0, "SiO2": 165.0}
#: the figure's groups: heading, grade of the matrix row the source belongs to, entries in the page's order
COVERAGE_GROUPS = (
    ("Sellmeier fits", "implemented", ("CaF2", "MgF2", "LiF", "BaF2", "SiO2")),
    ("VUV tables, 126 to 160 nm, approximate", "simplified",
     ("Cr", "Si", "AlF3", "Na3AlF6", "LaF3", "GdF3", "VUV_resist", "VUV_BARC")),
    ("CXRO/Henke, computed at λ", "implemented",
     ("Si_euv", "Mo_euv", "Ru_euv", "Ta_euv", "La_beuv", "B4C_beuv", "henke:B4C@2.52")),
    ("Resist stand-ins, a formula and a density", "simplified", ("EUV_resist", "MOx_resist", "BEUV_resist")),
)
COVERAGE_LINES = {"6.7": (6.7, 0), "13.5": (13.5, 0), "126": (126.0, 0), "158": (157.63, 1), "193": (193.4, 0), "248": (248.0, 1), "365": (365.0, 0)}


def coverage_compute(fast: bool):
    huv = native()
    lams = np.logspace(np.log10(0.03), np.log10(3000.0), 350 if fast else 900)
    names = list(huv.material_names()) + ["henke:B4C@2.52"]
    probed = {}
    for name in names:
        ok = []
        for l in lams:
            try:
                huv.refractive_index(name, float(l))
                ok.append(True)
            except ValueError:
                ok.append(False)
        ok = np.asarray(ok)
        segs, start = [], None
        for i, v in enumerate(ok):
            if v and start is None:
                start = i
            if not v and start is not None:
                segs.append((float(lams[start]), float(lams[i - 1])))
                start = None
        if start is not None:
            segs.append((float(lams[start]), float(lams[-1])))
        probed[name] = (ok, segs)
    # --- the test: the probed behaviour equals the page's range table (grid resolution ≈ 1.3 %) ---
    step = lams[1] / lams[0]
    tol = 2 * np.log(step) + 1e-9
    for name, rows in PAGE_RANGES.items():
        ok, segs = probed[name]
        assert len(segs) == len(rows), f"{name}: probed {len(segs)} range(s), the page lists {len(rows)}"
        for (lo, hi, _src), (plo, phi) in zip(rows, segs):
            inside = (lams >= lo * step) & (lams <= hi / step)
            assert np.all(ok[inside]), f"{name}: a lookup inside the page's range {lo}–{hi} nm failed"
            assert abs(np.log(plo / lo)) < tol, f"{name}: probed start {plo:.4f} nm vs the page's {lo}"
            assert abs(np.log(phi / hi)) < tol, f"{name}: probed end {phi:.1f} nm vs the page's {hi}"
    extra = sorted(set(names) - set(PAGE_RANGES))
    assert not extra, f"database entries missing from the page's range table: {extra}"
    return {"lams": lams, "names": names, "probed": {n: segs for n, (_ok, segs) in probed.items()}}


def coverage_draw(d, th: S.Theme) -> str:
    row_h, head_h, x0, x1 = 15.0, 34.0, 132.0, float(K.PLATE_W)
    lo_nm, hi_nm = 0.03, 3000.0
    y0 = 56.0
    H = y0 + sum(head_h + row_h * len(names) for _t, _g, names in COVERAGE_GROUPS) + 46
    s = K.Svg(K.PLATE_W, int(H), th.name, "Every entry has a stated range", COVERAGE_ALT, generator=GENERATOR, pad=2)
    chip = dict(size=K.NOTE / K.tokens.CHIP["font_scale"])
    hatch = s.hatch("fallback-hatch", s.tint("blue", 0.75), spacing=5.0, sw=1.0)
    bar = {"sellmeier": dict(fill="blue"), "vuv": dict(fill="blue"), "henke": dict(fill="blue"), "standin": dict(fill="blue"),
           "extrapolated": dict(fill=s.tint("blue", 0.22), stroke="blue", sw=0.9, dash="3 2"),
           "fallback": dict(fill=hatch, stroke=s.tint("blue", 0.75), sw=0.9)}

    def xpx(nm):
        return x0 + (math.log10(nm) - math.log10(lo_nm)) / (math.log10(hi_nm) - math.log10(lo_nm)) * (x1 - x0)

    # the two marks that are not a plain band, with the grade of the matrix row each belongs to
    x = 0.0
    for src, label, grade in (("extrapolated", "Sellmeier fit extrapolated into the VUV", "simplified"),
                              ("fallback", "CXRO/Henke fallback of a VUV name", "implemented")):
        s.rect(x, 3, 18, 9, rx=1.5, **bar[src])
        s.rich(x + 26, 12, label)
        x += 26 + K.rich_width(label) + 10
        x += K.chip(s, x, 7.5, grade, **chip) + 30
    y_end = H - 40
    for dec, label in ((0.1, "0.1 nm"), (1.0, "1 nm"), (10.0, "10 nm"), (100.0, "100 nm"), (1000.0, "1 µm")):
        s.line(xpx(dec), y0 - 12, xpx(dec), y_end, "grid", 1.0)
        s.rich(xpx(dec), y0 - 18, label, anchor="middle", color="muted")
    y = y0
    for title, grade, names in COVERAGE_GROUPS:
        s.line(0, y, x1, y, "axis", 1.0)
        s.rich(0, y + 20, title, size=K.BODY, color="ink", weight=600, halo=True)
        K.chip(s, K.rich_width(title, K.BODY, 600) + 14, y + 15.5, grade, **chip)
        y += head_h
        for name in names:
            s.text(x0 - 12, y + 10.5, name, size=K.NOTE, anchor="end", color="ink2", mono=True)
            for (_lo, _hi, src), (plo, phi) in zip(PAGE_RANGES[name], d["probed"][name]):
                xa, xb = xpx(plo), xpx(phi)
                if src == "sellmeier" and xpx(SELLMEIER_CHECKED[name]) > xa + 1:
                    xc = xpx(SELLMEIER_CHECKED[name])
                    s.rect(xa, y + 2, xc - xa, row_h - 6, rx=1.5, **bar["extrapolated"])
                    xa = xc
                s.rect(xa, y + 2, xb - xa, row_h - 6, rx=1.5, **bar[src])
            y += row_h
    # the lines the presets use, over the bands: two rows of names, because five of them stand within a decade
    for label, (nm, row) in COVERAGE_LINES.items():
        s.line(xpx(nm), y0 + 1, xpx(nm), y_end + 4, "ink2", 0.9, dash="2 3")
        s.rich(xpx(nm), y_end + 17 + 15 * row, label, anchor="middle")
    s.line(0, y_end, x1, y_end, "axis", 1.0)
    s.rich(0, y_end + 17, "Lines of the presets (nm)", color="muted")
    return s.render()


COVERAGE_ALT = ("One row per materials-database entry on a log wavelength axis from 0.03 to 3000 nm, in four groups by "
                "source, each with its grade: a band where a refractive-index lookup returns a value, nothing where it "
                "raises an error, a dashed outline where a fit is extrapolated, hatching for the Henke fallback.")

register(FigureSpec(
    name="materials-coverage-bands",
    group="materials",
    compute=coverage_compute,
    draw=coverage_draw,
    fmt="svg",
    kind="schematic",
    alt=COVERAGE_ALT,
    caption="<strong>Every entry has a stated range; outside it the lookup fails.</strong> One row per "
            "database entry on a log wavelength axis: a band where <code>refractive_index</code> returns "
            "a value, empty where it raises <code>WavelengthOutOfRange</code>, grouped by the source of the "
            "value. Probed from the compiled module and asserted against the page's range table, not "
            "transcribed from it. <em>Model: materials database 🔶 (no extrapolation; "
            "VUV tables approximate; resist entries are stand-ins) · X-ray/EUV/BEUV optical constants "
            "(CXRO/Henke) ✅.</em>",
    pages=("materials.md",),
))
