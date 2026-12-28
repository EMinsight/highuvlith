#!/usr/bin/env python3
"""The multiple-patterning explorer's static fallback figure.

One scripted SVG pair (svgkit, standard library only, so platform independent) that stands in
for ``docs/javascripts/explore/multipatterning.js`` where JavaScript does not run (github.com,
print, no-JS); the page hides it when the widget mounts. It shows the explorer's opening state:
ArF immersion (193 nm, NA 1.35), a 36 nm target pitch, practical k₁ 0.28, one cut mask, and the
SAQP cross-section drawn for that target.

The arithmetic is written here from the equations, not ported from the JavaScript: the
explorer runs the engine's interval model (each spacer step replaces every line [a, b] by
[a − t, a] and [b, b + t]); this script uses the closed forms of docs/research-modules.md
(SADP pitches W + t and P − W − t; SAQP spaces t₁, W − 2t₂, t₁, P − W − 2t₁ − 2t₂) and writes
the line edges out by hand. ``check()`` asserts the same pins as
``docs/javascripts/tests/explore-multipatterning.test.mjs``, whose expected values come from the
site's pages and from the engine's own tests, before every write and under ``--check``.
Nothing here is the engine; the caption ends in the no-badge trailer.

    python docs/figures/playground/make_multipatterning_figure.py           # check the pins, write the pair
    python docs/figures/playground/make_multipatterning_figure.py --check   # pins only; writes nothing
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]

import explorer_panel as P  # noqa: E402
import registry  # noqa: E402
import svgkit as K  # noqa: E402

OUT = registry.IMAGES / "playground"
GENERATOR = "docs/figures/playground/make_multipatterning_figure.py"
TRAILER = "<em>Closed-form toy, same formulas as the explorer; not the engine.</em>"

# ---------------------------------------------------------------------------
# The arithmetic, from the equations
# ---------------------------------------------------------------------------

#: The explorer's scanners (huv-physics.js PRESETS ids): λ (nm), NA.
TOOLS = {"arfi": (193.0, 1.35), "arf": (193.0, 0.93), "euv": (13.5, 0.33), "hna": (13.5, 0.55)}
FLOOR = 0.25

#: Scheme: (final-pitch division f, lithography exposures, spacer steps).
SCHEMES = {"LE": (1, 1, 0), "LELE": (2, 2, 0), "LE³": (3, 3, 0), "LE⁴": (4, 4, 0), "SADP": (2, 1, 1), "SAQP": (4, 1, 2)}


def k1_needed(final_pitch: float, f: int, lam: float, na: float) -> float:
    """k₁ = HP·NA/λ of one exposure printing f × the final pitch (litho-math.md)."""
    return f * final_pitch / 2.0 * na / lam


def smallest_final_pitch(k1: float, f: int, lam: float, na: float) -> float:
    """Invert k₁ = (f·p/2)·NA/λ for p."""
    return 2.0 * k1 * lam / (na * f)


def masks(name: str, cuts: int) -> int:
    f, litho, spacer = SCHEMES[name]
    return litho + (max(cuts, 1) if spacer else cuts)


def sadp(P: float, W: float, t: float) -> dict:
    """SADP, spacer-is-line, mandrel centred in the period: closed form."""
    a, b = (P - W) / 2, (P + W) / 2
    lines = [(a - t, a), (b, b + t)]
    return {"lines": lines, "cds": [t, t], "spaces": [W, P - W - 2 * t], "pitches": [W + t, P - W - t],
            "ok": P - W > 2 * t and 0 < W < P and t > 0}


def saqp(P: float, W: float, t1: float, t2: float) -> dict:
    """SAQP: first spacers [a − t₁, a] and [b, b + t₁] around the mandrel [a, b], then t₂ around each."""
    a, b = (P - W) / 2, (P + W) / 2
    s1 = [(a - t1, a), (b, b + t1)]
    lines = [(s1[0][0] - t2, s1[0][0]), (s1[0][1], s1[0][1] + t2), (s1[1][0] - t2, s1[1][0]), (s1[1][1], s1[1][1] + t2)]
    spaces = [t1, W - 2 * t2, t1, P - W - 2 * t1 - 2 * t2]  # after each line, in order
    pitches = [t1 + t2, W - t2, t1 + t2, P - W - 2 * t1 - t2]
    ok = 0 < W < P and t1 > 0 and t2 > 0 and P - W > 2 * t1 and min(W, P - W - 2 * t1) > 2 * t2
    return {"spacer1": s1, "lines": lines, "cds": [t2] * 4, "spaces": spaces, "pitches": pitches, "ok": ok}


def walk(r: dict) -> float:
    return max(r["pitches"]) - min(r["pitches"])


OPEN = dict(tool="arfi", pitch=36.0, k1=0.28, cuts=1)


def check() -> list[str]:
    """The pins of tests/explore-multipatterning.test.mjs (sources in brackets)."""
    errs: list[str] = []

    def eq(name, got, want):
        if got != want:
            errs.append(f"{name}: {got!r} != pinned {want!r}")

    def close(name, got, want, tol=1e-9):
        if abs(got - want) > tol:
            errs.append(f"{name}: {got!r} != pinned {want!r}")

    lam, na = TOOLS["arfi"]
    # [litho-math.md, "What multipatterning buys, in k₁"] 36 nm on 193i: 0.13 / 0.25 / 0.25 / 0.50.
    for name, want in (("LE", "0.13"), ("LELE", "0.25"), ("SADP", "0.25"), ("SAQP", "0.50")):
        eq(f"k1 {name} 36 nm 193i", f"{k1_needed(36, SCHEMES[name][0], lam, na):.2f}", want)
    # [7-and-5nm.md] 0.13–0.14 on 193i, 0.44–0.49 on EUV NA 0.33 for 36–40 nm.
    eq("k1 40 nm 193i", f"{k1_needed(40, 1, lam, na):.2f}", "0.14")
    eq("k1 36 nm EUV", f"{k1_needed(36, 1, *TOOLS['euv']):.2f}", "0.44")
    eq("k1 40 nm EUV", f"{k1_needed(40, 1, *TOOLS['euv']):.2f}", "0.49")
    # [litho-math.md scanner table] pitch at k₁ = 0.25: 71.5, 20.5, 12.3 nm.
    for tool, want in (("arfi", "71.5"), ("euv", "20.5"), ("hna", "12.3")):
        eq(f"floor pitch {tool}", f"{smallest_final_pitch(FLOOR, 1, *TOOLS[tool]):.1f}", want)
    # [litho-math.md node table, IRDS 2025 row] 20 nm: EUV 0.24, High-NA 0.41.
    eq("k1 20 nm EUV", f"{k1_needed(20, 1, *TOOLS['euv']):.2f}", "0.24")
    eq("k1 20 nm High-NA", f"{k1_needed(20, 1, *TOOLS['hna']):.2f}", "0.41")
    # By hand: at k₁ 0.28 only LE³, LE⁴ and SAQP reach 36 nm on 193i; SAQP has the fewest masks (2).
    reach = [n for n, (f, _l, _s) in SCHEMES.items() if k1_needed(36, f, lam, na) >= 0.28]
    eq("schemes reaching 36 nm", reach, ["LE³", "LE⁴", "SAQP"])
    eq("masks with one cut", [masks(n, 1) for n in SCHEMES], [2, 3, 4, 5, 2, 2])
    eq("SAQP smallest pitch at 0.28", f"{smallest_final_pitch(0.28, 4, lam, na):.1f}", "20.0")
    # [22-to-10nm.md] "about 19 nm" for SAQP from a ~76 nm limit; "40 nm or below needs quad-patterning (or LELELE)".
    eq("one exposure at k1 0.27", f"{smallest_final_pitch(0.27, 1, lam, na):.1f}", "77.2")
    eq("SAQP at k1 0.27", f"{smallest_final_pitch(0.27, 4, lam, na):.1f}", "19.3")
    eq("LELE/SADP at k1 0.28", f"{smallest_final_pitch(0.28, 2, lam, na):.1f}", "40.0")
    # [engine test_sadp_exact_pitch_halving, test_sadp_pitch_walk_formula]
    r = sadp(128, 32, 32)
    eq("SADP ideal pitches", r["pitches"], [64, 64])
    eq("SADP ideal cds/spaces", r["cds"] + r["spaces"], [32, 32, 32, 32])
    r = sadp(128, 34, 32)
    eq("SADP W+2 spaces", sorted(r["spaces"]), [30, 34])
    eq("SADP W+2 pitches", sorted(r["pitches"]), [62, 66])
    eq("SADP W+2 walk", walk(r), 4)
    eq("SADP W+2 lines (engine run on the page)", r["lines"], [(15.0, 47.0), (81.0, 113.0)])
    eq("SADP t+1.5 walk", walk(sadp(128, 32, 33.5)), 3)
    eq("SADP merge W 68 t 32", sadp(128, 68, 32)["ok"], False)
    for w in (26, 30, 35.5, 40):
        for t in (24, 29, 33):
            close(f"SADP closed form W {w} t {t}", walk(sadp(128, w, t)), abs(2 * w + 2 * t - 128))
    # [engine test_saqp_exact_pitch_quartering_and_walk]
    r = saqp(128, 48, 16, 16)
    eq("SAQP ideal", r["cds"] + r["spaces"], [16] * 8)
    r = saqp(128, 50, 17, 15)
    eq("SAQP (50,17,15) spaces", sorted(r["spaces"]), [14, 17, 17, 20])
    eq("SAQP (50,17,15) pitches", sorted(r["pitches"]), [29, 32, 32, 35])
    eq("SAQP (50,17,15) walk", walk(r), 6)
    eq("SAQP (50,17,15) lines (engine run on the page)", r["lines"], [(7.0, 22.0), (39.0, 54.0), (74.0, 89.0), (106.0, 121.0)])
    eq("SAQP merge W 30 t2 15", saqp(128, 30, 16, 15)["ok"], False)
    # By hand: walk-free recipes at T give lines = spaces = T/2 and pitch T.
    for T in (20, 36, 64):
        a, b = sadp(2 * T, T / 2, T / 2), saqp(4 * T, 1.5 * T, T / 2, T / 2)
        for rr, nm_ in ((a, "SADP"), (b, "SAQP")):
            for v in rr["pitches"]:
                close(f"{nm_} recipe pitch at {T}", v, T)
            for v in rr["cds"] + rr["spaces"]:
                close(f"{nm_} recipe cd/space at {T}", v, T / 2)
    return errs


# ---------------------------------------------------------------------------
# The figure: the opening state
# ---------------------------------------------------------------------------

_LAM, _NA = TOOLS[OPEN["tool"]]
_K1 = {f: k1_needed(OPEN["pitch"], f, _LAM, _NA) for f in (1, 2, 3, 4)}
_MIN = {f: smallest_final_pitch(OPEN["k1"], f, _LAM, _NA) for f in (1, 2, 3, 4)}
_T = OPEN["pitch"]
_P = 4 * _T
_SAQP = saqp(_P, 1.5 * _T, _T / 2, _T / 2)
NAME_F = {1: "LE", 2: "LELE, SADP", 3: "LE³", 4: "LE⁴, SAQP"}
DASH_F = {1: None, 2: "7 5", 3: "2 4", 4: "10 4 2 4"}  # with the series slots 1–4, as in the explorer

ALT = (f"Opening state, ArF immersion NA 1.35, {_T:g} nm target, k₁ {OPEN['k1']:g}: left, k₁ per exposure against final pitch "
       f"for LE, LELE/SADP, LE³, LE⁴/SAQP ({_K1[1]:.2f}, {_K1[2]:.2f}, {_K1[3]:.2f}, {_K1[4]:.2f} at {_T:g} nm), 0.25 floor; "
       f"right, the walk-free SAQP cross-section, {_P:g} nm mandrel pitch to {_T / 2:g} nm lines at {_T:g} nm pitch.")
CAPTION = (f"<strong>The explorer's opening state.</strong> ArF immersion (193 nm, NA 1.35), a {_T:g} nm target pitch and a "
           f"practical k₁ of {OPEN['k1']:g}. Left: the k₁ each exposure needs when its scheme prints a multiple of the final pitch: "
           f"alone {_K1[1]:.2f}, LELE or SADP {_K1[2]:.2f}, LE³ {_K1[3]:.2f}, LE⁴ or SAQP {_K1[4]:.2f}; rings mark the smallest pitch "
           f"each reaches. Right: the SAQP recipe for that target, without pitch walk, from the engine's geometric spacer model. "
           + TRAILER)


def draw(theme: str) -> str:
    s = K.Svg(K.PLATE_W, 392, theme, "The multiple-patterning explorer's opening state", ALT, generator=GENERATOR)
    c = P.SERIES[theme]
    s.heading(0, 1, 400, "The k₁ each exposure needs")
    s.rich(0, 44, f"rings: the smallest pitch at k₁ {OPEN['k1']:g}: " + ", ".join(f"{_MIN[f]:.1f}" for f in (1, 2, 3, 4)) + " nm")
    left = P.Panel(s, 30, 88, 292, 254, (0, 100), (0, 1.0))
    left.frame([0, 20, 40, 60, 80, 100], [0, 0.2, 0.4, 0.6, 0.8, 1.0], "final pitch (nm)", "k₁ per exposure", left=0)
    left.vref(_T)
    left.pointer(_T)
    left.href(FLOOR)
    s.line(left.x, left.py(OPEN["k1"]), left.x + left.w, left.py(OPEN["k1"]), "ink2", 1.2)
    left.name(100, OPEN["k1"], f"practical, {OPEN['k1']:g}", dx=8, dy=-9, color="ink2")
    left.name(100, FLOOR, f"floor, {FLOOR:g}", dx=8, dy=9, color="ink2")
    left.name(_T, 0.97, f"target {_T:g} nm", dx=-6, anchor="end", color="ink2")
    for f in (1, 2, 3, 4):
        end = min(100.0, 1.0 / k1_needed(1.0, f, _LAM, _NA))  # where the line leaves the panel
        left.curve([(0, 0), (end, k1_needed(end, f, _LAM, _NA))], c[f], 2.2, dash=DASH_F[f])
        left.dot(_MIN[f], OPEN["k1"], c[f], hollow=True)
    left.name(100, k1_needed(100, 1, _LAM, _NA), NAME_F[1], dx=8, dy=-8)
    left.name(100, k1_needed(100, 2, _LAM, _NA), NAME_F[2], dx=8)
    left.name(86, k1_needed(86, 3, _LAM, _NA), NAME_F[3], dx=9, dy=6)
    left.name(62, k1_needed(62, 4, _LAM, _NA), NAME_F[4], dx=-8, dy=-4, anchor="end")

    # the SAQP cross-section over two mandrel periods, step by step
    s.heading(432, 1, 368, f"SAQP for {_T:g} nm, step by step")
    s.rich(432, 44, f"mandrel {1.5 * _T:g} nm on a {_P:g} nm pitch, spacers {_T / 2:g} nm")
    rx = P.Panel(s, 432, 88, 356, 254, (0, 2 * _P), (0, 1))
    mandrel = [((_P - 1.5 * _T) / 2, (_P + 1.5 * _T) / 2)]
    rows = (("the mandrel, printed", mandrel, 4, None), ("spacer 1 on its sides", _SAQP["spacer1"], 2, mandrel),
            ("spacer 2 on spacer 1", _SAQP["lines"], 3, _SAQP["spacer1"]), ("the final lines", _SAQP["lines"], 3, None))
    for i, (label, bars, slot, gone) in enumerate(rows):
        y = rx.y + 8 + i * 66
        s.rich(rx.x, y, label, color="ink2")
        base = y + 38
        for k in (0, 1):
            for a, b in gone or []:  # what the step removes
                s.rect(rx.px(a + k * _P), base - 26, rx.px(b) - rx.px(a), 26, fill="none", stroke="muted", sw=1.0, dash="4 3")
            for a, b in bars:
                s.rect(rx.px(a + k * _P), base - 26, rx.px(b) - rx.px(a), 26, fill=s.tint(c[slot], 1.0 if i == 3 else 0.55), stroke="none")
        s.line(rx.x, base, rx.x + rx.w, base, "axis", 1.0)
    base = rx.y + 8 + 3 * 66 + 38
    for v in (0, 72, 144, 216, 288):
        s.line(rx.px(v), base, rx.px(v), base + 4, "axis", 1.0)
        s.rich(rx.px(v), base + 21, f"{v:g}", anchor="start" if v == 0 else "middle", color="muted")
    s.rich(rx.x + rx.w, base + 41, "position (nm)", anchor="end")
    s.rich(rx.x, base + 41, f"lines and spaces **{_SAQP['cds'][0]:g} nm**, walk {walk(_SAQP):g} nm")
    return s.render()


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------


def generate():
    errs = check()
    if errs:
        raise AssertionError("multipatterning pins: " + "; ".join(errs))
    return K.write_pair("playground-multipatterning", draw, OUT)


registry.register(registry.AssetSpec(
    name="playground-multipatterning", kind="schematic", group="playground", subdir="playground", fmt="svg",
    alt=ALT, caption=CAPTION, pages=("playground/multipatterning.md",),
    generator=generate, platform_independent=True,
), module="make_multipatterning_figure.py")


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    errs = check()
    for e in errs:
        print("error:", e)
    print(f"multipatterning pins: {len(errs)} error(s)")
    if "--check" in argv or errs:
        return 1 if errs else 0
    for p in generate():
        print(f"wrote {registry.rel_to_repo(p)} ({p.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
