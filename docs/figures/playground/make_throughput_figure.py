#!/usr/bin/env python3
"""Explorer e5 · the throughput explorer's static fallback figure (``playground-throughput``).

The engine's lumped dose-limited scanner model (``crates/highuvlith-core/src/source_models/throughput.rs``,
``SourceConfig.wafer_throughput`` from Python), written here from its equations, not ported from
``docs/javascripts/explore/throughput.js``: this script works in SI units (W, J/m², m/s) where the JS and the
engine work in mm and J/mm², and it counts fields per wafer column by column with closed-form floors where they
loop over a grid. ``check()`` asserts the same pins as ``tests/explore-throughput.test.mjs``, whose expected
values are the engine's own output (and a hand calculation), before anything is written.

Two panels for the explorer's opening state (Sn LPP 250 W at IF, the engine's illustrative EUV column and
overheads): wafers per hour against dose at 125, 250, 500 and 1000 W, and against source power at 30 mJ/cm²
with the scan-time-only asymptote and the overhead ceiling. Not the engine; the caption ends in the no-badge
trailer.

    python docs/figures/playground/make_throughput_figure.py           # check the pins, write the pair
    python docs/figures/playground/make_throughput_figure.py --check   # pins only; writes nothing
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import registry  # noqa: E402
import svgkit as K  # noqa: E402

OUT = registry.IMAGES / "playground"
GENERATOR = "docs/figures/playground/make_throughput_figure.py"
TRAILER = "<em>Closed-form toy, same formulas as the explorer; not the engine. No model badge.</em>"

# ---------------------------------------------------------------------------
# The model, from its equations, in SI units
# ---------------------------------------------------------------------------

#: The engine's EUV-like scanner (ThroughputParams::euv_hvm_like), illustrative values, SI units.
EUV = dict(power_w=250.0, dose_mj_cm2=30.0, t_optics=0.70 ** 10, t_mask=0.65, wafer_m=0.300, field_w_m=0.026,
           field_h_m=0.033, slit_m=0.002, t_field_s=0.1, t_wafer_s=10.0, v_max_m_s=None, rep_hz=50e3)


def _count_axis(half_chord: float, pitch: float, offset: float) -> int:
    """Grid centres (k + offset)·pitch, k integer, with |centre| <= half_chord (offset 0 or 1/2)."""
    if half_chord < 0:
        return 0
    if offset == 0:
        return 2 * math.floor(half_chord / pitch) + 1
    return 2 * math.floor(half_chord / pitch + 0.5)


def fields_on_wafer(wafer_m: float, field_w_m: float, field_h_m: float) -> int:
    """Fields whose centre lies on the wafer, best of the four grid registrations, by columns of constant x."""
    r = wafer_m / 2
    best = 0
    for ox in (0.0, 0.5):
        for oy in (0.0, 0.5):
            n, k = 0, 0
            while True:
                xs = {(k + ox) * field_w_m, (-k - 1 + ox) * field_w_m} if ox else ({0.0} if k == 0 else {k * field_w_m, -k * field_w_m})
                inside = [x for x in xs if abs(x) <= r]
                if not inside:
                    break
                n += sum(_count_axis(math.sqrt(max(0.0, r * r - x * x)), field_h_m, oy) for x in inside)
                k += 1
            best = max(best, n)
    return best


def model(power_w, dose_mj_cm2, t_optics, t_mask, wafer_m, field_w_m, field_h_m, slit_m, t_field_s, t_wafer_s,
          v_max_m_s=None, rep_hz=0.0, fields=None) -> dict:
    p_wafer = power_w * t_optics * t_mask                       # W on the wafer
    dose_j_m2 = dose_mj_cm2 * 1e-3 / 1e-4                       # mJ/cm² → J/m²
    v_dose = p_wafer / (dose_j_m2 * field_w_m)                  # m/s: the scan delivers D over a slit W wide
    v = min(v_dose, v_max_m_s) if v_max_m_s else v_dose
    n = fields_on_wafer(wafer_m, field_w_m, field_h_m) if fields is None else fields
    t_scan = n * (field_h_m + slit_m) / v if v > 0 else math.inf  # each field is overscanned by the slit
    t_over = n * t_field_s + t_wafer_s
    t_total = t_scan + t_over
    return {"p_wafer": p_wafer, "v_mm_s": 1e3 * v, "fields": n, "t_scan": t_scan, "t_over": t_over, "t_total": t_total,
            "wph": 3600 / t_total if t_total > 0 and math.isfinite(t_total) else 0.0,
            "pulses": rep_hz * slit_m / v if rep_hz > 0 and v > 0 else None}


def euv(**kw) -> dict:
    return model(**{**EUV, **kw})


def photons_in_square(dose_mj_cm2: float, wavelength_nm: float, side_nm: float) -> float:
    """N = D a² / (h c / λ) with CODATA h and c (not the eV·nm shortcut the JS and the engine use)."""
    h, c = 6.62607015e-34, 299792458.0
    return dose_mj_cm2 * 10 * (side_nm * 1e-9) ** 2 / (h * c / (wavelength_nm * 1e-9))


def _knee() -> float:
    """Power at which the scan time equals the overheads (then wph is half the ceiling)."""
    sn = euv()
    return 250.0 * sn["t_scan"] / sn["t_over"]


def check() -> list[str]:
    """The pins of tests/explore-throughput.test.mjs; expected values from the engine (SourceConfig.wafer_throughput)."""
    errs: list[str] = []

    def close(name, got, want, tol=1e-9):
        if got is None or not abs(got - want) <= tol * max(1.0, abs(want)):
            errs.append(f"{name}: {got!r} != pinned {want!r}")

    if fields_on_wafer(0.300, 0.026, 0.033) != 84:
        errs.append(f"84 fields of 26 × 33 mm: got {fields_on_wafer(0.300, 0.026, 0.033)}")
    if fields_on_wafer(0.300, 0.026, 0.0165) != 170:
        errs.append(f"170 fields of 26 × 16.5 mm: got {fields_on_wafer(0.300, 0.026, 0.0165)}")
    sn = euv()
    close("sn250 power at wafer", sn["p_wafer"], 4.590222796249997)
    close("sn250 scan speed", sn["v_mm_s"], 588.490102083333)
    close("sn250 exposure", sn["t_scan"], 4.995835936053997)
    close("sn250 total", sn["t_total"], 23.395835936054)
    close("sn250 wph", sn["wph"], 153.87353586508289)
    close("sn250 pulses", sn["pulses"], 169.926392382789)
    gd = euv(power_w=13.565891472868218, t_optics=0.641 ** 10, t_mask=0.641, rep_hz=10e3)
    close("gd power at wafer", gd["p_wafer"], 0.1018325603111191)
    close("gd wph", gd["wph"], 14.778737737794975)
    close("gd pulses", gd["pulses"], 1531.9265225522013)
    arf = euv(power_w=90.0, t_optics=0.30, t_mask=0.90, slit_m=0.008, rep_hz=6e3)
    close("arf power at wafer", arf["p_wafer"], 24.3)
    close("arf wph", arf["wph"], 184.56350351658034)
    close("arf pulses", arf["pulses"], 15.407407407407407)
    cu = euv(power_w=500.0, dose_mj_cm2=20.0, t_optics=0.68 ** 11, t_mask=0.70, field_h_m=0.0165, v_max_m_s=0.5,
             t_field_s=0.05, t_wafer_s=8.0)
    close("custom wph", cu["wph"], 157.96401930671348)
    close("custom exposure", cu["t_scan"], 6.29)
    close("scenario double-dose wph", euv(dose_mj_cm2=60.0)["wph"], 126.79774605089895)
    close("scenario sn500 wph", euv(power_w=500.0)["wph"], 172.26596474863476)
    close("photons 13.5 nm 20 nm square", photons_in_square(30, 13.5, 20), 8155.269196797074, 1e-6)
    close("photons 193.368 nm", photons_in_square(30, 193.368, 20), 116812.45141083382, 1e-6)
    # the power for 150 wph, by bisection on the forward model (the JS solves it in closed form: 223.028 W)
    lo, hi = 1.0, 1e5
    for _ in range(200):
        mid = math.sqrt(lo * hi)
        lo, hi = (mid, hi) if euv(power_w=mid)["wph"] < 150 else (lo, mid)
    close("power for 150 wph", lo, 223.02839000241053, 1e-9)
    # the page's comparison with the line through the NXE:3400C minimums (170 @ 20, 135 @ 30 mJ/cm²)
    slope = (3600 / 135 - 3600 / 170) / 10
    per_dose = sn["t_scan"] / 30
    for name, got, want in (("line slope", f"{slope:.2f}", "0.55"), ("model slope", f"{per_dose:.3f}", "0.167"),
                            ("wafer power for the line", f"{sn['p_wafer'] * per_dose / slope:.1f}", "1.4"),
                            # the line's intercept: matching it needs this much dose-independent time as well (review r3)
                            ("line intercept s", f"{3600 / 170 - 20 * slope:.1f}", "10.2"),
                            ("model overheads s", f"{sn['t_over']:.1f}", "18.4"),
                            ("doubling cost %", f"{100 * (1 - euv(dose_mj_cm2=60.0)['wph'] / sn['wph']):.0f}", "18"),
                            ("knee W", f"{_knee():.0f}", "68")):
        if got != want:
            errs.append(f"{name}: {got} != {want}")
    # the page's rounded quotes
    for name, got, want in (("154", sn["wph"], "154"), ("127", euv(dose_mj_cm2=60.0)["wph"], "127"),
                            ("172", euv(power_w=500.0)["wph"], "172"), ("183", euv(power_w=1000.0)["wph"], "183"),
                            ("196", 3600 / sn["t_over"], "196"), ("14.8", gd["wph"], "14.8"), ("185", arf["wph"], "185")):
        if f"{got:.3g}" != want:
            errs.append(f"rounded {name}: {got:.3g}")
    return errs


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------

POWERS = ((125.0, "orange", "6 4"), (250.0, "blue", None), (500.0, "aqua", "2 4"), (1000.0, "yellow", "10 4 2 4"))
_SN = euv()
_CEIL = 3600 / _SN["t_over"]
_KNEE = 250.0 * _SN["t_scan"] / _SN["t_over"]

ALT = (f"Two charts for a 250 W tin source and the engine's illustrative EUV scanner: wafers per hour against dose at "
       f"125 to 1000 W, 154 at 30 mJ/cm² and 250 W, under an overhead ceiling of {_CEIL:.0f}; and against source power "
       f"at 30 mJ/cm² on log axes, proportional to power up to a knee near {_KNEE:.0f} W, then flat.")
CAPTION = (f"<strong>The throughput explorer's opening state.</strong> Sn LPP 250 W at intermediate focus through "
           f"ten mirrors at R = 0.70 and a 0.65 mask leaves {_SN['p_wafer']:.2f} W on the wafer; 84 fields of 26 × 33 mm "
           f"at 30 mJ/cm² scan in {_SN['t_scan']:.2f} s, and 0.1 s per field plus 10 s per wafer of illustrative overheads "
           f"make it {_SN['wph']:.0f} wafers per hour. Left: wafers per hour against dose at four source powers; right: "
           f"against source power at 30 mJ/cm², proportional to power below the {_KNEE:.0f} W knee (dashed: scan time only) "
           f"and capped near {_CEIL:.0f} by the overheads. " + TRAILER)


class Axes:
    def __init__(self, s, x, y, w, h, xlim, ylim, *, log=False):
        self.s, self.x, self.y, self.w, self.h, self.xlim, self.ylim, self.log = s, x, y, w, h, xlim, ylim, log

    def _f(self, v, lim):
        if self.log:
            return (math.log10(v) - math.log10(lim[0])) / (math.log10(lim[1]) - math.log10(lim[0]))
        return (v - lim[0]) / (lim[1] - lim[0])

    def px(self, v):
        return self.x + self._f(v, self.xlim) * self.w

    def py(self, v):
        return self.y + self.h - self._f(v, self.ylim) * self.h

    def frame(self, xt, yt, xlabel, ylabel, title, fmt=lambda v: f"{v:g}"):
        s = self.s
        for v in yt:
            s.line(self.x, self.py(v), self.x + self.w, self.py(v), "grid", 1.0)
            s.text(self.x - 6, self.py(v) + 4, fmt(v), size=K.SMALL, anchor="end", color="ink2")
        for v in xt:
            s.line(self.px(v), self.y, self.px(v), self.y + self.h, "grid", 1.0)
            s.text(self.px(v), self.y + self.h + 16, fmt(v), size=K.SMALL, color="ink2")
        s.rect(self.x, self.y, self.w, self.h, fill="none", stroke="axis", sw=1.2)
        s.text(self.x + self.w / 2, self.y + self.h + 34, xlabel, size=K.LABEL, color="ink2")
        s.text(self.x - 44, self.y + self.h / 2, ylabel, size=K.LABEL, color="ink2", rotate=-90)
        s.text(self.x, self.y - 10, title, size=K.BASE, anchor="start", color="ink", weight=600)

    def curve(self, pts, color, dash=None, sw=2.0):
        pts = [(self.px(a), self.py(b)) for a, b in pts
               if self.xlim[0] <= a <= self.xlim[1] and self.ylim[0] <= b <= self.ylim[1]]
        self.s.polyline(pts, color, sw, dash=dash)


def _si(v):
    return {1: "1", 10: "10", 100: "100", 1000: "1k", 10000: "10k", 100000: "100k"}.get(round(v), f"{v:g}")


def draw(theme: str) -> str:
    s = K.Svg(900, 430, theme, "Wafers per hour against dose and source power", ALT, generator=GENERATOR)
    left = Axes(s, 70, 44, 350, 280, (0, 150), (0, 220))
    left.frame([0, 30, 60, 90, 120, 150], [0, 50, 100, 150, 200], "dose (mJ/cm²)", "wafers per hour",
               "Against dose, four source powers")
    doses = [1 + 0.5 * i for i in range(299)]
    s.line(left.x, left.py(_CEIL), left.x + left.w, left.py(_CEIL), "muted", 1.0, dash="4 4")
    s.text(left.x + left.w - 4, left.py(_CEIL) - 5, f"overhead ceiling {_CEIL:.0f}", size=K.SMALL, anchor="end",
           color="muted", halo=True)
    for p, col, dash in POWERS:
        ys = [(d, euv(power_w=p, dose_mj_cm2=d)["wph"]) for d in doses]
        left.curve(ys, col, dash, 2.6 if p == 250 else 1.7)
        s.text(left.px(150) - 4, left.py(ys[-1][1]) - 6, f"{p:g} W", size=K.SMALL, anchor="end", color="ink2", halo=True)
    s.line(left.px(30), left.y, left.px(30), left.y + left.h, "axis", 1.0, dash="3 3")
    s.circle(left.px(30), left.py(_SN["wph"]), 4.5, fill="blue", stroke="surface", sw=1.5)
    s.text(left.px(34), left.py(22), f"dot: {_SN['wph']:.0f} wph at 30 mJ/cm² and 250 W", size=K.SMALL, anchor="start",
           color="ink2", halo=True)

    right = Axes(s, 520, 44, 350, 280, (1, 1e5), (1, 1000), log=True)
    right.frame([1, 10, 100, 1000, 10000, 100000], [1, 10, 100, 1000], "source power (W)", "wafers per hour",
                "Against source power at 30 mJ/cm²", fmt=_si)
    ps = [10 ** (5 * i / 240) for i in range(241)]
    s.line(right.x, right.py(_CEIL), right.x + right.w, right.py(_CEIL), "muted", 1.0, dash="4 4")
    right.curve([(p, 3600 / euv(power_w=p)["t_scan"]) for p in ps], "violet", "6 4", 1.6)
    right.curve([(p, euv(power_w=p)["wph"]) for p in ps], "blue", None, 2.6)
    s.line(right.px(_KNEE), right.y, right.px(_KNEE), right.y + right.h, "muted", 1.0, dash="4 4")
    s.text(right.px(_KNEE) - 4, right.y + right.h - 8, f"knee {_KNEE:.0f} W", size=K.SMALL, anchor="end", color="muted", halo=True)
    s.circle(right.px(250), right.py(_SN["wph"]), 4.5, fill="blue", stroke="surface", sw=1.5)
    s.text(right.px(250) + 6, right.py(_SN["wph"]) + 20, "250 W", size=K.SMALL, anchor="start", color="ink2", halo=True)
    s.text(right.x + right.w - 4, right.py(_CEIL) - 5, f"ceiling {_CEIL:.0f}", size=K.SMALL, anchor="end", color="muted", halo=True)

    s.swatch_legend(70, 384, [("blue", "250 W, the opening state (other powers labelled at their curves)", "line"),
                              ("violet", "scan time only (right)", "dash"), ("muted", "overhead ceiling, knee", "dash")],
                    size=K.SMALL, gap=18)
    s.text(70, 412, "Engine presets: ten Mo/Si mirrors at 0.70, mask 0.65, 300 mm wafer, 2 mm slit; overheads illustrative, no stage limit.",
           size=K.SMALL, anchor="start", color="muted")
    return s.render()


def _gen():
    errs = check()
    if errs:
        raise AssertionError("throughput pins: " + "; ".join(errs))
    return K.write_pair("playground-throughput", draw, OUT)


gen_throughput = _gen

registry.register(registry.AssetSpec(
    name="playground-throughput", kind="schematic", group="playground", subdir="playground", fmt="svg",
    alt=ALT, caption=CAPTION, pages=("playground/throughput.md",), generator=gen_throughput, platform_independent=True,
), module="make_throughput_figure.py")

GENERATORS = (("playground-throughput", gen_throughput),)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    errs = check()
    for e in errs:
        print("error:", e)
    print(f"throughput pins: {len(errs)} error(s)")
    if "--check" in argv or errs:
        return 1 if errs else 0
    for p in gen_throughput():
        print(f"wrote {registry.rel_to_repo(p)} ({p.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
