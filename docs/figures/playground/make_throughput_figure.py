#!/usr/bin/env python3
"""The throughput explorer's static fallback figure (``playground-throughput``).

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
sys.path[:0] = [str(HERE.parent), str(HERE)]

import explorer_panel as P  # noqa: E402
import registry  # noqa: E402
import svgkit as K  # noqa: E402

OUT = registry.IMAGES / "playground"
GENERATOR = "docs/figures/playground/make_throughput_figure.py"
TRAILER = "<em>Closed-form toy, same formulas as the explorer; not the engine.</em>"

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
                            # the line's intercept: matching it needs this much dose-independent time as well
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

POWERS = ((125.0, 2, "6 4"), (250.0, 1, None), (500.0, 3, "2 4"), (1000.0, 4, "10 4 2 4"))  # W, the explorer's series slot, dash
_SN = euv()
_CEIL = 3600 / _SN["t_over"]
_KNEE = 250.0 * _SN["t_scan"] / _SN["t_over"]

ALT = (f"Two charts for a 250 W tin source and the engine's illustrative EUV scanner: wafers per hour against dose at "
       f"125 to 1000 W, 154 at 30 mJ/cm² and 250 W, under an overhead ceiling of {_CEIL:.0f}; and against source power "
       f"at 30 mJ/cm² on log axes, proportional to power up to a knee near {_KNEE:.0f} W, then flat.")
CAPTION = (f"<strong>The throughput explorer's opening state.</strong> 250 W at intermediate focus leaves {_SN['p_wafer']:.2f} W on "
           f"the wafer after ten mirrors at R = 0.70 and a 0.65 mask. At 30 mJ/cm² 84 fields scan in {_SN['t_scan']:.2f} s; with "
           f"illustrative overheads of 0.1 s a field and 10 s a wafer that is {_SN['wph']:.0f} wafers per hour. Left: against dose at "
           f"four source powers. Right: against source power, proportional below the {_KNEE:.0f} W knee, capped near {_CEIL:.0f}. "
           + TRAILER)


def draw(theme: str) -> str:
    s = K.Svg(K.PLATE_W, 392, theme, "Wafers per hour against dose and source power", ALT, generator=GENERATOR)
    c = P.SERIES[theme]
    s.heading(0, 1, 384, "Against dose, at four source powers")
    s.rich(0, 44, f"**{_SN['wph']:.0f}** wafers per hour at 30 mJ/cm² and 250 W")
    left = P.Panel(s, 34, 88, 290, 232, (0, 150), (0, 220))
    left.frame([0, 30, 60, 90, 120, 150], [0, 50, 100, 150, 200], "dose (mJ/cm²)", "wafers per hour", left=0)
    left.href(_CEIL)
    left.name(150, _CEIL, f"overhead ceiling, {_CEIL:.0f}", dy=-9, anchor="end", color="ink2")
    left.pointer(30)
    for p, slot, dash in POWERS:
        ys = [(d, euv(power_w=p, dose_mj_cm2=d)["wph"]) for d in (1 + 0.5 * i for i in range(299))]
        left.curve(ys, c[slot], 2.6 if p == 250 else 1.75, dash=dash)
        left.name(150, ys[-1][1], f"{p:,.0f} W", dx=8)
    left.dot(30, _SN["wph"], c[1])

    s.heading(416, 1, 384, "Against source power, at 30 mJ/cm²")
    s.rich(416, 44, f"in proportion up to the knee, {_KNEE:.0f} W; then the overheads cap it")
    right = P.Panel(s, 462, 88, 322, 232, (1, 1e5), (1, 1000), xlog=True, ylog=True)
    right.frame([1, 10, 100, 1000, 10000, 100000], [1, 10, 100, 1000], "source power (W)", "wafers per hour, log scale", left=416,
                xfmt=lambda v: f"{v:g}" if v < 1000 else f"{v / 1000:g}k", yfmt=lambda v: f"{v:,g}")
    right.href(_CEIL)
    right.vref(_KNEE)
    right.pointer(250)
    ps = [10 ** (5 * i / 240) for i in range(241)]
    right.curve([(p, 3600 / euv(power_w=p)["t_scan"]) for p in ps], c[2], 1.75, dash="6 4")
    right.curve([(p, euv(power_w=p)["wph"]) for p in ps], c[1], 2.6)
    right.dot(250, _SN["wph"], c[1])
    right.name(250, _SN["wph"], "250 W", dx=5, dy=17)
    right.name(1e5, _CEIL, f"ceiling, {_CEIL:.0f}", dy=-10, anchor="end", color="ink2")
    right.name(_KNEE, 1.7, "knee", dx=6, color="ink2")
    right.name(9, 420, "scan time only", anchor="middle")
    s.rich(0, 386, "Engine presets: ten Mo/Si mirrors at 0.70, mask 0.65, 300 mm wafer, 2 mm slit; overheads illustrative, no stage limit.",
           color="muted")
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
