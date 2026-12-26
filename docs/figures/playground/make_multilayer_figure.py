#!/usr/bin/env python3
"""The EUV multilayer-mirror explorer's static fallback figure (``playground-multilayer``).

The figure stands in for ``docs/javascripts/explore/multilayer.js`` where JavaScript does not run
(github.com, print, no-JS) and shows the explorer's opening state: one Mo/Si mirror of 40 bilayers
(d = 6.9 nm, Γ = 0.4, normal incidence, unpolarized), a train of 11 such mirrors, and peak
reflectance against the number of bilayers.

The physics is written here independently of the JavaScript: the browser runs the Parratt
recursion from the substrate up; this script multiplies 2×2 matrices instead — the Abelès
characteristic (field) matrices of thin-film optics for ideal interfaces, cross-checked against the
amplitude transfer matrices (interface × propagation) that also carry the Névot–Croce roughness
factor — raises the period matrix to the N-th power by repeated squaring, finds peaks by
golden-section search and half-maximum points by bisection, and tunes the period by bisection.
Only the optical-constant table is shared: it is exported from the engine (``--export-table``) and
the same 41 rows sit in the JavaScript, which ``check()`` confirms by reading the .js file.
``check()`` asserts the pins of ``docs/javascripts/tests/explore-multilayer.test.mjs`` (engine
values printed on ``docs/playground/euv-mirrors.md``, Fresnel by hand, the engine's Bragg and
saturation criteria) plus energy conservation of a lossless stack, before every write and with
``--check``. Nothing here is the engine; the caption ends in the no-badge trailer.

    python docs/figures/playground/make_multilayer_figure.py            # check the pins, write the pair
    python docs/figures/playground/make_multilayer_figure.py --check    # pins only; writes nothing
    PYTHONPATH=python <engine venv>/python docs/figures/playground/make_multilayer_figure.py --export-table
                                     # print the table from highuvlith.xray_optical_constants (needs the engine)
    PYTHONPATH=python <engine venv>/python docs/figures/playground/make_multilayer_figure.py --check-engine
                                     # compare every embedded row with the engine (needs the engine)
"""

from __future__ import annotations

import cmath
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import registry  # noqa: E402
import svgkit as K  # noqa: E402

OUT = registry.IMAGES / "playground"
GENERATOR = "docs/figures/playground/make_multilayer_figure.py"
JS_FILE = registry.REPO / "docs" / "javascripts" / "explore" / "multilayer.js"
TRAILER = "<em>Closed-form toy, same formulas as the explorer; not the engine. No model badge.</em>"

# ---------------------------------------------------------------------------
# Optical constants (exported from the engine; the same rows as multilayer.js)
# ---------------------------------------------------------------------------

#: (formula, density g/cm³) as MultilayerMirror.mo_si uses them: Si 2.33 and Mo 10.22 (CXRO bulk), SiO2 2.2.
MATERIALS = (("Mo", 10.22), ("Si", 2.33), ("SiO2", 2.2))
TABLE_START, TABLE_STEP = 12.5, 0.05
#: δ, β of Mo, Si, SiO2 at 12.50, 12.55, …, 14.50 nm; n = 1 − δ + iβ.
TABLE = (
    (0.0614981, 0.0050698, -0.0101004, 0.0018124, 0.0145151, 0.0088565),  # 12.50
    (0.0621796, 0.0051044, -0.0089833, 0.0018067, 0.0151266, 0.0089466),  # 12.55
    (0.0628653, 0.0051392, -0.0078604, 0.0018011, 0.0157408, 0.0090373),  # 12.60
    (0.0635552, 0.0051740, -0.0067236, 0.0017955, 0.0163614, 0.0091288),  # 12.65
    (0.0642492, 0.0052167, -0.0055728, 0.0017900, 0.0169884, 0.0092209),  # 12.70
    (0.0649466, 0.0052752, -0.0049768, 0.0017908, 0.0173767, 0.0093127),  # 12.75
    (0.0656404, 0.0053098, -0.0044028, 0.0017919, 0.0177559, 0.0094051),  # 12.80
    (0.0663635, 0.0053621, -0.0038218, 0.0017931, 0.0181385, 0.0094982),  # 12.85
    (0.0670910, 0.0054148, -0.0032337, 0.0017942, 0.0185245, 0.0095918),  # 12.90
    (0.0678197, 0.0054843, -0.0027988, 0.0017967, 0.0188449, 0.0096867),  # 12.95
    (0.0685564, 0.0055518, -0.0023889, 0.0017994, 0.0191550, 0.0097823),  # 13.00
    (0.0693069, 0.0056013, -0.0019741, 0.0018022, 0.0194675, 0.0098786),  # 13.05
    (0.0700433, 0.0056886, -0.0015544, 0.0018049, 0.0197825, 0.0099755),  # 13.10
    (0.0707836, 0.0057777, -0.0011948, 0.0018076, 0.0200721, 0.0100730),  # 13.15
    (0.0715546, 0.0058536, -0.0008635, 0.0018103, 0.0203497, 0.0101712),  # 13.20
    (0.0723045, 0.0059422, -0.0005285, 0.0018130, 0.0206293, 0.0102700),  # 13.25
    (0.0730759, 0.0060158, -0.0001896, 0.0018157, 0.0209109, 0.0103694),  # 13.30
    (0.0738475, 0.0061073, 0.0001282, 0.0018184, 0.0211837, 0.0104695),  # 13.35
    (0.0746379, 0.0062198, 0.0004154, 0.0018211, 0.0214437, 0.0105702),  # 13.40
    (0.0753999, 0.0063105, 0.0007058, 0.0018238, 0.0217055, 0.0106716),  # 13.45
    (0.0762003, 0.0064350, 0.0009994, 0.0018265, 0.0219689, 0.0107736),  # 13.50
    (0.0769640, 0.0065228, 0.0012915, 0.0018295, 0.0222321, 0.0108764),  # 13.55
    (0.0777657, 0.0066317, 0.0015495, 0.0018349, 0.0224808, 0.0109810),  # 13.60
    (0.0785615, 0.0067259, 0.0018102, 0.0018403, 0.0227310, 0.0110861),  # 13.65
    (0.0793881, 0.0068340, 0.0020737, 0.0018457, 0.0229827, 0.0111920),  # 13.70
    (0.0802195, 0.0069433, 0.0023400, 0.0018511, 0.0232360, 0.0112985),  # 13.75
    (0.0810503, 0.0070672, 0.0025847, 0.0018575, 0.0234801, 0.0114061),  # 13.80
    (0.0818802, 0.0072070, 0.0028228, 0.0018642, 0.0237218, 0.0115145),  # 13.85
    (0.0827133, 0.0073451, 0.0030634, 0.0018709, 0.0239648, 0.0116236),  # 13.90
    (0.0835444, 0.0074648, 0.0033065, 0.0018777, 0.0242092, 0.0117333),  # 13.95
    (0.0843894, 0.0075860, 0.0035450, 0.0018844, 0.0244520, 0.0118437),  # 14.00
    (0.0852392, 0.0077087, 0.0037677, 0.0018911, 0.0246881, 0.0119548),  # 14.05
    (0.0860938, 0.0078330, 0.0039927, 0.0018979, 0.0249254, 0.0120666),  # 14.10
    (0.0869532, 0.0079588, 0.0042199, 0.0019046, 0.0251641, 0.0121790),  # 14.15
    (0.0878614, 0.0081319, 0.0044492, 0.0019113, 0.0254040, 0.0122921),  # 14.20
    (0.0888089, 0.0082504, 0.0046658, 0.0019181, 0.0256386, 0.0124059),  # 14.25
    (0.0896613, 0.0084114, 0.0048795, 0.0019248, 0.0258722, 0.0125203),  # 14.30
    (0.0906265, 0.0085187, 0.0050952, 0.0019315, 0.0261070, 0.0126355),  # 14.35
    (0.0915444, 0.0086937, 0.0053129, 0.0019382, 0.0263429, 0.0127513),  # 14.40
    (0.0925011, 0.0088543, 0.0055312, 0.0019450, 0.0265794, 0.0128678),  # 14.45
    (0.0934803, 0.0090086, 0.0057430, 0.0019517, 0.0268132, 0.0129850),  # 14.50
)


def export_table() -> str:
    """The table rows from the engine (``highuvlith.xray_optical_constants``), as JS and Python literals."""
    import highuvlith as huv  # noqa: PLC0415  (engine venv only)

    lams = [round(TABLE_START + TABLE_STEP * i, 2) for i in range(41)]
    cols = []
    for formula, rho in MATERIALS:
        d, b = huv.xray_optical_constants(formula, lams, rho)
        cols += [list(d), list(b)]
    return "\n".join("[" + ", ".join(f"{c[i]:.7f}" for c in cols) + f"],  // {lam:.2f}" for i, lam in enumerate(lams))


def index(material: int, lam: float) -> complex:
    """n = 1 − δ + iβ of material 0 (Mo), 1 (Si) or 2 (SiO2), linear between table rows."""
    t = (lam - TABLE_START) / TABLE_STEP
    if not -1e-9 < t < len(TABLE) - 1 + 1e-9:
        raise ValueError(f"{lam} nm is outside the 12.5-14.5 nm table")
    i = min(len(TABLE) - 2, max(0, int(math.floor(t))))
    f = t - i
    d = TABLE[i][2 * material] + f * (TABLE[i + 1][2 * material] - TABLE[i][2 * material])
    b = TABLE[i][2 * material + 1] + f * (TABLE[i + 1][2 * material + 1] - TABLE[i][2 * material + 1])
    return complex(1 - d, b)


# ---------------------------------------------------------------------------
# The mirror, by 2×2 matrices
# ---------------------------------------------------------------------------

def _matmul(a, b):
    return ((a[0][0] * b[0][0] + a[0][1] * b[1][0], a[0][0] * b[0][1] + a[0][1] * b[1][1]),
            (a[1][0] * b[0][0] + a[1][1] * b[1][0], a[1][0] * b[0][1] + a[1][1] * b[1][1]))


def _matpow(m, n):
    out = ((1 + 0j, 0j), (0j, 1 + 0j))
    while n:
        if n & 1:
            out = _matmul(out, m)
        m = _matmul(m, m)
        n >>= 1
    return out


def _q(n: complex, sin_t: float) -> complex:
    """Normal wave-vector component in units of k0, on the decaying branch (Im q ≥ 0)."""
    q = cmath.sqrt(n * n - sin_t * sin_t)
    return -q if (q.imag < 0 or (q.imag == 0 and q.real < 0)) else q


def _media(lam, angle_deg, pol, lossless=False):
    """(q, η) of vacuum, Si, Mo, SiO2 at lam; η = q for s, n²/q for p (tangential-field admittance)."""
    s = math.sin(math.radians(angle_deg))
    out = []
    for n in (1 + 0j, index(1, lam), index(0, lam), index(2, lam)):
        if lossless:
            n = complex(n.real, 0.0)
        q = _q(n, s)
        out.append((q, n * n / q if pol == "p" else q))
    return out


def abeles(p: dict, lam: float, pol: str, lossless: bool = False) -> tuple[float, float]:
    """(R, T) from characteristic matrices: [B, C] = Π M_j [1, η_sub], M = [[cos φ, −i sin φ/η], [−iη sin φ, cos φ]]."""
    (q0, e0), (qs, es), (qm, em), (_qb, eb) = _media(lam, p["angle"], pol, lossless)
    k0 = 2 * math.pi / lam

    def layer(q, eta, d):
        phi = k0 * q * d
        return ((cmath.cos(phi), -1j * cmath.sin(phi) / eta), (-1j * eta * cmath.sin(phi), cmath.cos(phi)))

    period = _matmul(layer(qs, es, (1 - p["gamma"]) * p["period"]), layer(qm, em, p["gamma"] * p["period"]))  # Si on Mo
    m = _matpow(period, p["bilayers"])
    b = m[0][0] + m[0][1] * eb
    c = m[1][0] + m[1][1] * eb
    r = (e0 * b - c) / (e0 * b + c)
    t = 4 * e0.real * eb.real / abs(e0 * b + c) ** 2
    return abs(r) ** 2, t


def amplitude_matrix(p: dict, lam: float, pol: str) -> float:
    """R = |M21/M11|² of Π (interface × propagation) amplitude matrices; Névot–Croce r·exp(−2k0²q_a q_b σ²)."""
    med = _media(lam, p["angle"], pol)
    k0 = 2 * math.pi / lam
    sig2 = p["sigma"] ** 2

    def iface(a, b):
        (qa, ea), (qb, eb) = med[a], med[b]
        r = (ea - eb) / (ea + eb) * cmath.exp(-2 * k0 * k0 * qa * qb * sig2)
        return ((1, r), (r, 1))  # the 1/t factor cancels in M21/M11

    def prop(i, d):
        phi = k0 * med[i][0] * d
        return ((cmath.exp(-1j * phi), 0), (0, cmath.exp(1j * phi)))

    d_si, d_mo = (1 - p["gamma"]) * p["period"], p["gamma"] * p["period"]
    if p["bilayers"] == 0:
        m = iface(0, 3)
    else:
        unit = _matmul(_matmul(prop(1, d_si), iface(1, 2)), _matmul(prop(2, d_mo), iface(2, 1)))  # Si, Si|Mo, Mo, Mo|Si
        m = _matmul(iface(0, 1), _matpow(unit, p["bilayers"] - 1))
        m = _matmul(m, _matmul(_matmul(prop(1, d_si), iface(1, 2)), _matmul(prop(2, d_mo), iface(2, 3))))
    return abs(m[1][0] / m[0][0]) ** 2


def refl(p: dict, lam: float) -> float:
    """Reflectance for p['pol'] in {'s', 'p', 'u'} (u = mean of s and p)."""
    f = (lambda pol: abeles(p, lam, pol)[0]) if p["sigma"] == 0 else (lambda pol: amplitude_matrix(p, lam, pol))
    return 0.5 * (f("s") + f("p")) if p["pol"] == "u" else f(p["pol"])


def golden_max(f, a: float, b: float, scan: int = 200) -> tuple[float, float]:
    xs = [a + (b - a) * i / scan for i in range(scan + 1)]
    k = max(range(len(xs)), key=lambda i: f(xs[i]))
    lo, hi = xs[max(0, k - 1)], xs[min(scan, k + 1)]
    g = (math.sqrt(5) - 1) / 2
    for _ in range(60):
        x1, x2 = hi - g * (hi - lo), lo + g * (hi - lo)
        if f(x1) > f(x2):
            hi = x2
        else:
            lo = x1
    x = (lo + hi) / 2
    return x, f(x)


def bisect(f, a: float, b: float) -> float:
    fa = f(a)
    for _ in range(60):
        m = (a + b) / 2
        if (f(m) > 0) == (fa > 0):
            a, fa = m, f(m)
        else:
            b = m
    return (a + b) / 2


def peak(p: dict) -> tuple[float, float]:
    return golden_max(lambda lam: refl(p, lam), 12.5, 14.5)


def fwhm(p: dict) -> float:
    lam0, r0 = peak(p)
    g = lambda lam: refl(p, lam) - r0 / 2  # noqa: E731
    step = 0.01
    lo = lam0
    while g(lo - step) > 0:
        lo -= step
    hi = lam0
    while g(hi + step) > 0:
        hi += step
    return bisect(g, hi, hi + step) - bisect(g, lo - step, lo)


def train(p: dict, lam: float, mirrors: int) -> float:
    """M mirrors sharing a plane of incidence: R^M for s or p; unpolarized light is half s, half p, each kept."""
    if p["pol"] == "u":
        return 0.5 * (refl(dict(p, pol="s"), lam) ** mirrors + refl(dict(p, pol="p"), lam) ** mirrors)
    return refl(p, lam) ** mirrors


def band_mean(p: dict, mirrors: int, lo: float = 13.365, hi: float = 13.635, n: int = 540) -> float:
    """Mean of the train's transmission over [lo, hi] by Simpson's rule."""
    h = (hi - lo) / n
    s = sum((1 if i in (0, n) else 4 if i % 2 else 2) * train(p, lo + i * h, mirrors) for i in range(n + 1))
    return s * h / 3 / (hi - lo)


def bragg(p: dict) -> float:
    """λ = 2d·sqrt(cos²θ − 2δ̄), δ̄ = Γδ_Mo + (1 − Γ)δ_Si at that λ (fixed point)."""
    c2 = math.cos(math.radians(p["angle"])) ** 2
    lam = 2 * p["period"] * math.sqrt(c2)
    for _ in range(6):
        dbar = p["gamma"] * (1 - index(0, lam).real) + (1 - p["gamma"]) * (1 - index(1, lam).real)
        lam = 2 * p["period"] * math.sqrt(c2 - 2 * dbar)
    return lam


def tune_period(p: dict, target: float, lo: float = 6.6, hi: float = 7.5) -> float:
    return bisect(lambda d: peak(dict(p, period=d))[0] - target, lo, hi)


# ---------------------------------------------------------------------------
# Pins (the same as tests/explore-multilayer.test.mjs) and checks
# ---------------------------------------------------------------------------

BASE = {"bilayers": 40, "period": 6.9, "gamma": 0.4, "sigma": 0.0, "angle": 0.0, "pol": "u"}
MIRRORS = 11
#: Printed by the engine (highuvlith 0.2.0) in the verify-example blocks of docs/playground/euv-mirrors.md.
ENGINE = {
    "rows": {12.5: (0.0614981, 0.0050698, -0.0101004, 0.0018124, 0.0145151, 0.0088565),
             13.0: (0.0685564, 0.0055518, -0.0023889, 0.0017994, 0.0191550, 0.0097823),
             13.5: (0.0762003, 0.0064350, 0.0009994, 0.0018265, 0.0219689, 0.0107736),
             14.0: (0.0843894, 0.0075860, 0.0035450, 0.0018844, 0.0244520, 0.0118437),
             14.5: (0.0934803, 0.0090086, 0.0057430, 0.0019517, 0.0268132, 0.0129850)},
    "peak40": 0.7300, "lambda40": 13.4796, "fwhm40": 0.6287, "n10": 0.3088, "n60": 0.7389, "n100": 0.7396,
    "s": {5: 0.7215, 10: 0.5315, 15: 0.1582, 20: 0.0418}, "p": {5: 0.7148, 10: 0.4405, 15: 0.1022, 20: 0.0146},
    "rough03": 0.7192, "rough05": 0.6991, "tilt15": 13.0335, "d15": 7.1786, "train11": 0.0314, "band11": 0.0260, "band15": 0.0203,
}
#: Fresnel |(n1 − n2)/(n1 + n2)|² at 13.5 nm, worked by hand from the 13.5 nm row (notes/e4.md).
HAND = {"vac_sio2": 1.5301e-4, "si_mo": 1.5353e-3, "vac_mo": 1.5801e-3,
        "bragg": 13.3808}  # λ_B = 2d·sqrt(1 − 2δ̄), δ̄ = 0.029917 between the 13.35 and 13.40 nm rows


def js_table() -> list[tuple[float, ...]]:
    """The rows embedded in multilayer.js (to confirm both copies are the same export)."""
    text = JS_FILE.read_text(encoding="utf-8")
    block = re.search(r"rows: \[\n(.*?)\n    \]", text, re.S).group(1)
    return [tuple(float(v) for v in re.findall(r"-?\d+\.\d+", line)) for line in block.splitlines()]


def check() -> list[str]:
    errs: list[str] = []

    def close(name, got, want, tol):
        if not abs(got - want) <= tol:
            errs.append(f"{name}: {got:.6g} vs {want:.6g} ± {tol:g}")

    if len(TABLE) != 41:
        errs.append(f"table has {len(TABLE)} rows, not 41")
    for lam, row in ENGINE["rows"].items():
        if TABLE[round((lam - TABLE_START) / TABLE_STEP)] != row:
            errs.append(f"table row {lam} nm differs from the engine printout")
    if JS_FILE.exists() and js_table() != list(TABLE):
        errs.append("the table in multilayer.js differs from this one")

    def fres(a, b):
        return abs((a - b) / (a + b)) ** 2

    n_mo, n_si, n_sub = index(0, 13.5), index(1, 13.5), index(2, 13.5)
    close("Fresnel vacuum|SiO2 (hand)", fres(1, n_sub), HAND["vac_sio2"], 2e-8)
    close("Fresnel Si|Mo (hand)", fres(n_si, n_mo), HAND["si_mo"], 2e-7)
    close("Fresnel vacuum|Mo (hand)", fres(1, n_mo), HAND["vac_mo"], 2e-7)
    close("bare substrate by the amplitude matrices", amplitude_matrix(dict(BASE, bilayers=0), 13.5, "s"), HAND["vac_sio2"], 2e-8)

    for lam, deg, pol in ((13.5, 0, "s"), (13.2, 10, "p"), (12.9, 18, "s")):  # two formalisms, ideal interfaces
        q = dict(BASE, angle=deg)
        close(f"Abelès vs amplitude matrices {lam} nm {deg}° {pol}", abeles(q, lam, pol)[0], amplitude_matrix(q, lam, pol), 1e-10)
    for lam in (13.0, 13.5, 14.0):  # a lossless stack conserves energy
        r, t = abeles(BASE, lam, "s", lossless=True)
        close(f"lossless R + T at {lam} nm", r + t, 1.0, 1e-10)

    lam40, r40 = peak(BASE)
    close("peak R, 40 bilayers", r40, ENGINE["peak40"], 1e-4)
    close("peak wavelength (nm)", lam40, ENGINE["lambda40"], 0.005)
    close("FWHM (nm)", fwhm(BASE), ENGINE["fwhm40"], 0.002)
    close("R^11 at the peak", r40 ** MIRRORS, ENGINE["train11"], 1e-4)
    close("R^11 over the 2 % band", band_mean(BASE, MIRRORS), ENGINE["band11"], 1e-4)
    close("re-tuned 7.178 nm at 15°, 11 mirrors, band", band_mean(dict(BASE, angle=15.0, period=7.178), MIRRORS), ENGINE["band15"], 1e-4)
    close("s = p at normal incidence", refl(dict(BASE, pol="s"), 13.5), refl(dict(BASE, pol="p"), 13.5), 1e-12)
    peaks = {n: peak(dict(BASE, bilayers=n))[1] for n in (10, 60, 100)}
    for n in (10, 60, 100):
        close(f"peak R, {n} bilayers", peaks[n], ENGINE[f"n{n}"], 1e-4)
    if not peaks[100] - peaks[60] < 5e-3:
        errs.append("not saturated between 60 and 100 bilayers (engine criterion 5e-3)")
    for deg in (5, 10, 15, 20):
        for pol in ("s", "p"):
            close(f"R(13.5) {pol} at {deg}°", refl(dict(BASE, angle=deg, pol=pol), 13.5), ENGINE[pol][deg], 1e-4)
    close("roughness 0.3 nm", peak(dict(BASE, sigma=0.3))[1], ENGINE["rough03"], 1e-4)
    r05 = peak(dict(BASE, sigma=0.5))[1]
    close("roughness 0.5 nm", r05, ENGINE["rough05"], 1e-4)
    close("R^11 at roughness 0.5 nm (page: 1.9 %)", r05 ** MIRRORS, ENGINE["rough05"] ** MIRRORS, 3e-4)
    close("peak wavelength tilted to 15°", peak(dict(BASE, angle=15.0))[0], ENGINE["tilt15"], 0.005)
    close("Bragg estimate (hand)", bragg(BASE), HAND["bragg"], 2e-4)
    close("period for 13.5 nm at 15°", tune_period(dict(BASE, angle=15.0), 13.5), ENGINE["d15"], 0.003)
    previous = math.inf
    for deg in (0, 10, 20):
        q = dict(BASE, angle=deg, pol="s")
        lam_p, lam_b = peak(q)[0], bragg(q)
        if not (lam_p > lam_b and lam_p / lam_b - 1 < 0.02 and lam_p < previous):
            errs.append(f"Bragg at {deg}°: peak {lam_p:.4f} vs {lam_b:.4f}")
        previous = lam_p
    return errs


# ---------------------------------------------------------------------------
# The figure
# ---------------------------------------------------------------------------

class Chart:
    def __init__(self, svg, x, y, w, h, xlim, ylim):
        self.s, self.x, self.y, self.w, self.h, self.xlim, self.ylim = svg, x, y, w, h, xlim, ylim

    def px(self, v):
        return self.x + (v - self.xlim[0]) / (self.xlim[1] - self.xlim[0]) * self.w

    def py(self, v):
        return self.y + self.h - (v - self.ylim[0]) / (self.ylim[1] - self.ylim[0]) * self.h

    def frame(self, xticks, yticks, xlabel, ylabel, *, xfmt, yfmt, title=None, xaxis=True):
        s = self.s
        for v in yticks:
            s.line(self.x, self.py(v), self.x + self.w, self.py(v), "grid", 1.0)
            s.text(self.x - 6, self.py(v) + 4, yfmt(v), size=K.SMALL, anchor="end", color="ink2")
        for v in xticks:
            s.line(self.px(v), self.y, self.px(v), self.y + self.h, "grid", 1.0)
            if xaxis:
                s.text(self.px(v), self.y + self.h + 16, xfmt(v), size=K.SMALL, color="ink2")
        s.rect(self.x, self.y, self.w, self.h, fill="none", stroke="axis", sw=1.2)
        if xlabel:
            s.text(self.x + self.w / 2, self.y + self.h + 34, xlabel, size=K.LABEL, color="ink2")
        s.text(self.x - 50, self.y + self.h / 2, ylabel, size=K.LABEL, color="ink2", rotate=-90)
        if title:
            s.text(self.x, self.y - 10, title, size=K.BASE, anchor="start", color="ink", weight=600)

    def curve(self, pts, color, *, dash=None, sw=2.2):
        self.s.polyline([(self.px(a), self.py(b)) for a, b in pts], color, sw, dash=dash)

    def vline(self, xv, color, label, *, dash="5 4", above=True):
        s = self.s
        s.line(self.px(xv), self.y, self.px(xv), self.y + self.h, color, 1.2, dash=dash)
        if label:
            s.text(self.px(xv) - 5, self.y + self.h - 8, label, size=K.SMALL, anchor="end", color=color, halo=True)


def _pct(v):
    return f"{100 * v:.1f} %"


LAMS = [12.5 + 2.0 * i / 400 for i in range(401)]
_R = [refl(BASE, lam) for lam in LAMS]
_PEAK = peak(BASE)
_FWHM = fwhm(BASE)
_BRAGG = bragg(BASE)
_BAND = band_mean(BASE, MIRRORS)
_NS = list(range(1, 101))
_VSN = [peak(dict(BASE, bilayers=n))[1] for n in _NS]

ALT = (f"The EUV mirror explorer's opening state: a Mo/Si mirror of 40 bilayers, period 6.9 nm, reflects {_pct(_PEAK[1])} "
       f"at {_PEAK[0]:.2f} nm in a band {_FWHM:.2f} nm wide; a train of 11 such mirrors passes {100 * _PEAK[1] ** MIRRORS:.1f} % at "
       f"the peak and {100 * _BAND:.1f} % of a flat 2 % band; peak reflectance against bilayers rises and levels off near 74 %.")
CAPTION = (f"<strong>The EUV mirror explorer's opening state.</strong> Mo/Si, 40 bilayers of 6.9 nm with a Mo fraction of 0.4 on "
           f"SiO<sub>2</sub>, ideal interfaces, normal incidence, unpolarized: one mirror peaks at {_pct(_PEAK[1])} at "
           f"{_PEAK[0]:.2f} nm with a {_FWHM:.2f} nm bandwidth (dashed: the refraction-corrected Bragg estimate, "
           f"{_BRAGG:.2f} nm); a train of 11 identical mirrors passes {100 * _PEAK[1] ** MIRRORS:.1f} % at the peak and "
           f"{100 * _BAND:.1f} % averaged over the 2 % band at 13.5 nm; peak reflectance saturates with the number of bilayers. "
           "Optical constants exported from the engine's CXRO tables; the toy's reflectance stays within 6 × 10⁻⁴ of the "
           "engine's multilayer model. " + TRAILER)


def draw(theme: str) -> str:
    s = K.Svg(900, 470, theme, "EUV multilayer mirrors: one mirror, a train of 11, and saturation", ALT, generator=GENERATOR)
    fx = lambda v: f"{v:g}"  # noqa: E731
    top = Chart(s, 76, 44, 380, 150, (12.5, 14.5), (0, 0.8))
    top.frame([12.5, 13.0, 13.5, 14.0, 14.5], [0, 0.2, 0.4, 0.6, 0.8], None, "R, one mirror", xfmt=fx, yfmt=fx,
              title="Reflectance against wavelength", xaxis=False)
    top.vline(_BRAGG, "muted", "Bragg")
    top.curve(list(zip(LAMS, _R)), "blue")
    s.text(top.px(13.9), top.py(0.62), f"{_pct(_PEAK[1])} at {_PEAK[0]:.2f} nm", size=K.SMALL, anchor="start", color="ink2", halo=True)
    s.text(top.px(13.9), top.py(0.52), f"FWHM {_FWHM:.2f} nm", size=K.SMALL, anchor="start", color="ink2", halo=True)
    tr = [r ** MIRRORS for r in _R]
    bot = Chart(s, 76, 222, 380, 150, (12.5, 14.5), (0, 0.04))
    bot.frame([12.5, 13.0, 13.5, 14.0, 14.5], [0, 0.01, 0.02, 0.03, 0.04], "wavelength (nm)", "R¹¹, train", xfmt=fx, yfmt=fx)
    s.rect(bot.px(13.365), bot.y, bot.px(13.635) - bot.px(13.365), bot.h, fill=s.tint("ink", 0.07), stroke="none")
    bot.curve(list(zip(LAMS, tr)), "orange", dash="7 4")
    s.text(bot.px(13.7), bot.py(0.030), f"11 mirrors: {100 * _PEAK[1] ** MIRRORS:.1f} % at the peak", size=K.SMALL, anchor="start",
           color="ink2", halo=True)
    s.text(bot.px(13.7), bot.py(0.022), f"{100 * _BAND:.1f} % over the 2 % band", size=K.SMALL, anchor="start", color="ink2", halo=True)
    right = Chart(s, 560, 44, 310, 328, (0, 100), (0, 0.8))
    right.frame([0, 20, 40, 60, 80, 100], [0, 0.2, 0.4, 0.6, 0.8], "bilayers N", "reflectance", xfmt=fx, yfmt=fx,
                title="Peak reflectance against bilayers")
    right.curve(list(zip(_NS, _VSN)), "blue")
    s.circle(right.px(40), right.py(_VSN[39]), 4.5, fill="blue", stroke="surface", sw=1.5)
    s.text(right.px(40) + 8, right.py(_VSN[39]) + 20, f"N = 40: {_pct(_VSN[39])}", size=K.SMALL, anchor="start", color="ink2", halo=True)
    s.text(right.px(100) - 4, right.py(_VSN[99]) - 10, f"N = 100: {_pct(_VSN[99])}", size=K.SMALL, anchor="end", color="ink2", halo=True)
    s.swatch_legend(76, 428, [("blue", "one mirror / peak", "line"), ("orange", "train of 11 (R¹¹)", "dash"),
                              ("muted", "refraction-corrected Bragg estimate", "dash")], size=K.SMALL, gap=18)
    s.text(76, 456, "shaded: the 2 % band at 13.5 nm (13.365–13.635 nm) · ideal interfaces · optical constants exported from the engine",
           size=K.SMALL, anchor="start", color="muted")
    return s.render()


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------

def gen_multilayer():
    errs = check()
    if errs:
        raise AssertionError("multilayer pins: " + "; ".join(errs))
    return K.write_pair("playground-multilayer", draw, OUT)


registry.register(registry.AssetSpec(
    name="playground-multilayer", kind="schematic", group="playground", subdir="playground", fmt="svg",
    alt=ALT, caption=CAPTION, pages=("playground/euv-mirrors.md",),
    generator=gen_multilayer, platform_independent=True,
), module="make_multilayer_figure.py")

GENERATORS = (("playground-multilayer", gen_multilayer),)


#: Settings compared curve against curve with the engine: (bilayers, period, gamma, angle, pol, sigma).
CURVE_SETTINGS = ((40, 6.9, 0.4, 0.0, "u", 0.0), (10, 6.9, 0.4, 0.0, "u", 0.0), (40, 7.178, 0.4, 15.0, "p", 0.0),
                  (40, 6.9, 0.4, 0.0, "u", 0.5), (60, 7.0, 0.3, 5.0, "s", 0.2))
CURVE_TOL = 6e-4  # quoted on the page: the toy's R(λ) stays within this of the engine's along every compared curve


def check_engine() -> list[str]:
    """Every embedded row against the engine to the printed precision, and five whole R(λ) curves (needs the engine)."""
    import highuvlith as huv  # noqa: PLC0415

    fresh = [tuple(float(v) for v in re.findall(r"-?\d+\.\d+", line.split("//")[0])) for line in export_table().splitlines()]
    errs = [f"row {TABLE_START + TABLE_STEP * i:.2f} nm differs from the engine" for i, (a, b) in enumerate(zip(fresh, TABLE)) if a != b]
    names = {"u": "unpolarized", "s": "te", "p": "tm"}
    for n, d, g, deg, pol, sig in CURVE_SETTINGS:
        m = huv.MultilayerMirror.mo_si(n, d, g)
        if sig:
            m = m.with_roughness(sig)
        eng = m.reflectance_curve(LAMS, deg, names[pol])
        q = {"bilayers": n, "period": d, "gamma": g, "angle": deg, "pol": pol, "sigma": sig}
        worst = max(abs(refl(q, lam) - e) for lam, e in zip(LAMS, eng))
        print(f"  curve N {n}, d {d}, Γ {g}, {deg:g}°, {pol}, σ {sig}: max |toy − engine| = {worst:.2e}")
        if worst > CURVE_TOL:
            errs.append(f"curve {(n, d, g, deg, pol, sig)} differs from the engine by {worst:.2e}")
    return errs


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if "--export-table" in argv:
        print(export_table())
        return 0
    errs = check() + (check_engine() if "--check-engine" in argv else [])
    for e in errs:
        print("error:", e)
    print(f"multilayer pins: {len(errs)} error(s)")
    if "--check" in argv or "--check-engine" in argv or errs:
        return 1 if errs else 0
    for p in gen_multilayer():
        print(f"wrote {registry.rel_to_repo(p)} ({p.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
