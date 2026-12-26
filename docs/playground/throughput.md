---
hide:
  - toc
description: "A browser explorer for scanner throughput: how source power, the optics column, dose and overheads set wafers per hour, using the engine's own lumped scanner model, with the engine run beside it."
---

# Dose, power and throughput

**Status:** 🔶 Simplified — the engine's lumped dose-limited scanner model, re-implemented in your browser with the same formulas and preset numbers; a teaching toy, not the Rust engine · [matrix](../capability-matrix.md#frontends-and-infrastructure) · engine row: [Dose-limited wafer throughput 🔶](../capability-matrix.md#light-sources)

<p class="huv-lead">Why does a four times more powerful EUV source buy only about a fifth more wafers per hour, and why does doubling the dose cost far less than half the throughput? A scanner's time per wafer is a scan, whose length is set by dose over power, plus overheads that no power shortens. Move the source power and the dose and watch which of the two dominates. This toy runs the same lumped model as the <a href="../sources/index.md#dose-limited-throughput">engine's throughput calculation</a>, with the same illustrative scanner numbers. It is a teaching toy, not a model of any real tool.</p>

<figure markdown="span">

![Two charts for a 250 W tin source and the engine's illustrative EUV scanner: wafers per hour against dose at 125 to 1000 W, 154 at 30 mJ/cm² and 250 W, under an overhead ceiling of 196; and against source power at 30 mJ/cm² on log axes, proportional to power up to a knee near 68 W, then flat.](../assets/images/playground/playground-throughput-light.svg#gh-light-mode-only)
![Two charts for a 250 W tin source and the engine's illustrative EUV scanner: wafers per hour against dose at 125 to 1000 W, 154 at 30 mJ/cm² and 250 W, under an overhead ceiling of 196; and against source power at 30 mJ/cm² on log axes, proportional to power up to a knee near 68 W, then flat.](../assets/images/playground/playground-throughput-dark.svg#gh-dark-mode-only)

<figcaption><strong>The throughput explorer's opening state.</strong> Sn LPP 250 W at intermediate focus through ten mirrors at R = 0.70 and a 0.65 mask leaves 4.59 W on the wafer; 84 fields of 26 × 33 mm at 30 mJ/cm² scan in 5.00 s, and 0.1 s per field plus 10 s per wafer of illustrative overheads make it 154 wafers per hour. Left: wafers per hour against dose at four source powers; right: against source power at 30 mJ/cm², proportional to power below the 68 W knee (dashed: scan time only) and capped near 196 by the overheads. <em>Closed-form toy, same formulas as the explorer; not the engine. No model badge.</em></figcaption>
</figure>

<div class="huv-calc" data-huv-calc="throughput">
<noscript>This explorer needs JavaScript. The figure above shows its opening state and the formulas below describe what it computes.</noscript>
</div>

## What to try

1. **Double the dose.** At 250 W, raise the dose from 30 to 60 mJ/cm². Wafers per hour fall
   from 154 to 127, an 18 % loss rather than half: only the scan, 5.00 s per wafer, doubles,
   to 9.99 s, while the 18.4 s of overheads stay. The photon tile shows what the dose bought.
   Twice the photons in a 20 nm square lowers their 1σ fluctuation only by √2, to 0.78 %. The
   line under the tiles links to the [shot-noise explorer](shot-noise.md) at the same dose and wavelength.
2. **Add source power.** Choose the 500 W preset: 172 wafers per hour instead of 154. Then
   type 1000 W, the power ASML reported demonstrating [[2]](#references): the scan shrinks to 1.25 s and the
   model gives 183. The lower plot shows why. Well below the knee, about 68 W here, wafers per hour
   rise almost in proportion to power. Above it, overheads are most of the wafer time, and at 1 kW
   they are 94 % of it. ASML rates the NXE:3800E at ≥ 220 wafers per hour at 30 mJ/cm²
   [[1]](#references), above this model's ceiling of 196, so a real tool's overheads must be
   shorter than the model's illustrative 0.1 s per field and 10 s per wafer.
3. **Ask for a target.** Set *Target wafers per hour* to 150 and read the power tile: 223 W at
   30 mJ/cm². Now ask for 330, the output per machine ASML expects by 2030 according to
   Reuters [[2]](#references): the tile says *unreachable*. No source power reaches a target at
   or above the overhead ceiling; only shorter overheads or fewer, larger fields do.
4. **A weak source.** Choose *Gd LPP*: a projected 13.6 W at 6.7 nm through eleven La/B
   reflections at 0.641 (0.75 % of the power) leaves 0.102 W on the wafer, 14.8 wafers per
   hour. The source sits far left of the knee, where wafers per hour are nearly proportional to power
   and every watt counts.
5. **A lens column.** Choose *ArF laser, 90 W*. A refractive column passes 0.30 × 0.90 of the
   light, so 24.3 W reach the wafer, more than five times the 4.59 W the EUV preset gets from 250 W: 185
   wafers per hour from only 15.4 pulses per exposure point. At 193 nm each photon carries
   about fourteen times less energy than at 13.5 nm, so the same dose holds 14 times as many photons
   per square.
6. **Cap the stage.** Tick *Cap the stage scan speed*. At 250 W and 30 mJ/cm² the dose allows
   588 mm/s, so the illustrative 500 mm/s cap already binds and a message says so: the stage,
   not the dose, now sets the scan, and above 212 W the power plot goes flat. The engine has the
   same switch (`max_scan_speed_mm_s`) and no default for it.

## The model

A step-and-scan tool exposes each field by sweeping a slit of height h along the field's
length H, while the slit's length W spans the field's width. The dose D is delivered
by scanning at the speed v at which the slit's power, spread over its width, deposits D. The scan
covers H + h because the slit must enter and leave the field. These are the
engine's equations ([`source_models/throughput.rs`](../../crates/highuvlith-core/src/source_models/throughput.rs)),
in the symbols of the [sources page](../sources/index.md#dose-limited-throughput), which states them once for the site:

```math
\begin{aligned}
P_w &= P_\text{source}\,T_\text{optics}\,T_\text{mask}, \qquad T_\text{optics} = R^N \ \text{(mirrors) or } T \ \text{(lenses)} \\
v &= \min\left(v_\text{dose},\ v_\text{max}\right), \qquad v_\text{dose} = \frac{P_w}{D\,W} \\
\text{WPH} &= \frac{3600}{N_\text{fields}\left(\frac{H + h}{v} + t_\text{field}\right) + t_\text{wafer}} \\
N_p &= \frac{f_\text{rep}\,h}{v}
\end{aligned}
```

N<sub>fields</sub> counts the W × H fields whose centres lie on a 300 mm wafer, best of the
four grid registrations: 84 for 26 × 33 mm. Two limits follow. At low dose or high power
the scan vanishes and WPH tends to the overhead ceiling
3600 / (N<sub>fields</sub> t<sub>field</sub> + t<sub>wafer</sub>), with times in seconds. At high dose or low
power the overheads are negligible and WPH ∝ P<sub>w</sub>/D. The knee between them is the power at which
the scan takes as long as the overheads, where WPH is half the ceiling:

```math
P_\text{knee} = P_\text{source}\,\frac{N_\text{fields}\,(H + h)/v_\text{dose}}{N_\text{fields}\,t_\text{field} + t_\text{wafer}} .
```

The power for a target throughput inverts the same equation: subtract the overheads from
the time per wafer 3600 s / WPH<sub>target</sub>, divide N<sub>fields</sub>(H + h) by what is left to get v, then
P = v D W / (T<sub>optics</sub> T<sub>mask</sub>). The photon tile is the core
[shot-noise](shot-noise.md) calculation N = D a² / (hc/λ) for a = 20 nm, which equals the
engine's `photons_per_cd_square`.

<!-- huv-table: stack -->
| Symbol | Control | Opening value |
|---|---|---|
| P<sub>source</sub>, f<sub>rep</sub>, λ | Source power · repetition rate · wavelength (or a source preset) | 250 W at IF, 50 kHz, 13.5 nm (`lpp_sn_13nm5`) |
| D | Dose | 30 mJ/cm² |
| N, R or T | Optics column: mirrors N and reflectivity R, or one lens transmission T | 10 mirrors at 0.70 |
| T<sub>mask</sub> | Mask efficiency | 0.65 |
| W, H, h | Field width (slit length) · field length · slit height | 26 mm, 33 mm, 2 mm |
| t<sub>field</sub>, t<sub>wafer</sub> | Overhead per field · overhead per wafer (illustrative) | 0.1 s, 10 s |
| v<sub>max</sub> | Stage speed limit (off by default, as in the engine) | none |
| WPH<sub>target</sub> | Target wafers per hour (for the power tile) | 150 |

## Verify

<!-- huv-table: stack -->
| Setting | Calculator gives | By hand or published |
|---|---|---|
| Opening state: 250 W, 30 mJ/cm² | 4.59 W at the wafer, 588 mm/s, 154 wafers per hour, 170 pulses per point | 250 × 0.70¹⁰ × 0.65 = 4.590 W; v = 4.590 W / (3 × 10⁻⁴ J/mm² × 26 mm) = 588.5 mm/s; 84 × 35 mm / v = 5.00 s; + 8.4 s + 10 s = 23.40 s; 3600 / 23.40 = 153.9; 50 kHz × 2 mm / v = 169.9. The [sources page](../sources/index.md#dose-limited-throughput) table lists 153.9 |
| Dose towards zero | the dose curves rise towards the 196 ceiling line (194 at 1 mJ/cm² and 250 W) | 3600 / (84 × 0.1 s + 10 s) = 195.7, the ceiling the [sources page](../sources/index.md#dose-limited-throughput) quotes as "near 196" |
| Power typed as 67.88 W, where the power plot draws its knee line | 97.8 wafers per hour | scan time = overheads ⇒ 2 × 18.4 s per wafer, half the ceiling: 3600 / 36.8 = 97.8 |
| 500 W at 60 mJ/cm² | 154 wafers per hour, as at 250 W and 30 mJ/cm² | power and dose enter only as P/D |
| Gd LPP, La/B column | 0.102 W, 14.8 wafers per hour | 0.641¹¹ = 0.75 % of the IF power; the [LPP page](../sources/lpp.md) quotes 14.8 wph |
| ArF 90 W, lens column | 185 wafers per hour, 15.4 pulses per point | the [sources page](../sources/index.md#dose-limited-throughput) table: 185 and 15 |
| 20 nm square at 13.5 nm, 30 mJ/cm² | 8,155 photons | the [shot-noise explorer](shot-noise.md)'s pinned 8155.27 |

**Against tool specifications.** The model is not calibrated to any scanner, and its
dependence on dose is weaker than the vendor figures quoted elsewhere on this site. A straight line through the
NXE:3400C minimums quoted on the [stochastic-frontier page](../future/stochastic-frontier.md#dose-throughput-and-money)
(≥ 170 wafers per hour at 20 mJ/cm², ≥ 135 at 30 [[3]](#references)) costs 0.55 s of wafer time per
mJ/cm², so doubling 30 to 60 mJ/cm² would cost 38 % of the throughput (an extrapolation, our arithmetic). The model at 250 W
spends 0.167 s per mJ/cm², so the same doubling costs 18 %. To match the line it would need
both about 1.4 W on the wafer instead of 4.59 W (for the slope) and about 10.2 s of
dose-independent time per wafer instead of 18.4 s (the line's intercept). Which of its assumptions accounts for the gap (column
transmission, the source power the specification assumed, the slit overscan, the overheads)
we do not know; the specifications are minimums, and the model uses illustrative values, not a
fit.

## In the engine

The engine computes the same quantity: `SourceConfig.wafer_throughput` reads each source's
`average_power_w` and `rep_rate_hz` and applies the model above. First, the source presets
the explorer copies:

<!-- verify-example -->
```python
import highuvlith as huv

S = huv.SourceConfig
for name, src in [("lpp_sn_13nm5", S.lpp_sn_13nm5(sigma=0.9)), ("lpp_sn_13nm5_500w", S.lpp_sn_13nm5_500w(sigma=0.9)),
                  ("lpp_gd_6nm7", S.lpp_gd_6nm7()), ("arf_laser", S.arf_laser()), ("krf_laser", S.krf_laser())]:
    print(f"{name:18s} {src.wavelength_nm:8.3f} nm {src.average_power_w:10.6f} W {src.rep_rate_hz / 1e3:5.1f} kHz")
```

???+ success "Output"

    ```text
    lpp_sn_13nm5         13.500 nm 250.000000 W  50.0 kHz
    lpp_sn_13nm5_500w    13.500 nm 500.000000 W  50.0 kHz
    lpp_gd_6nm7           6.700 nm  13.565891 W  10.0 kHz
    arf_laser           193.368 nm  90.000000 W   6.0 kHz
    krf_laser           248.300 nm  40.000000 W   4.0 kHz
    ```

Then the model at four parameter sets: the opening state, the Gd and ArF presets with the
engine's `beuv` and `refractive` columns, and a custom set that changes every other input
(eleven mirrors at 0.68, a 0.70 mask, a 26 × 16.5 mm half field, a 500 mm/s stage cap and
shorter overheads at 20 mJ/cm²):

<!-- verify-example -->
```python
import highuvlith as huv

S = huv.SourceConfig
cases = [
    ("Sn 250 W, EUV", S.lpp_sn_13nm5(sigma=0.9), {}),
    ("Gd, La/B", S.lpp_gd_6nm7(), {"preset": "beuv"}),
    ("ArF 90 W, lens", S.arf_laser(), {"preset": "refractive"}),
    ("500 W, custom", S.lpp_sn_13nm5_500w(sigma=0.9),
     {"dose_mj_cm2": 20.0, "n_mirrors": 11, "mirror_reflectivity": 0.68, "mask_efficiency": 0.7,
      "field_height_mm": 16.5, "max_scan_speed_mm_s": 500.0, "field_overhead_s": 0.05, "wafer_overhead_s": 8.0}),
]
for name, src, kw in cases:
    r = src.wafer_throughput(**{"dose_mj_cm2": 30.0, **kw})
    print(f"{name:15s} {r['power_at_wafer_w']:8.4f} W  {r['fields_per_wafer']:3d} fields  "
          f"{r['scan_speed_mm_s']:7.1f} mm/s{' (stage)' if r['stage_limited'] else ''}  "
          f"{r['wafers_per_hour']:.6f} wph  {r['pulses_per_point']:.4g} pulses")
```

???+ success "Output"

    ```text
    Sn 250 W, EUV     4.5902 W   84 fields    588.5 mm/s  153.873536 wph  169.9 pulses
    Gd, La/B          0.1018 W   84 fields     13.1 mm/s  14.778738 wph  1532 pulses
    ArF 90 W, lens   24.3000 W   84 fields   3115.4 mm/s  184.563504 wph  15.41 pulses
    500 W, custom     5.0311 W  170 fields    500.0 mm/s (stage)  157.964019 wph  200 pulses
    ```

The explorer's tests pin these four results to a relative 10⁻¹², and the fallback figure's
script, written separately in SI units, asserts the same values before it draws. The toy and
the engine agree to rounding because they are the same model; what differs is around it:

<!-- huv-table: stack -->
| Compared | Toy (this page) | Engine |
|---|---|---|
| Wafers per hour, opening state | 153.873536 | 153.873536 (recorded above) |
| Source power | a slider, or one of five presets copied from the engine | `average_power_w()` of any of the fourteen source families; `None` (no estimate) for sources without one |
| Fields per wafer | counted from W × H on a 300 mm wafer | the same count, or `fields_per_wafer` and `wafer_diameter_mm` given explicitly |
| Photons per square | a fixed 20 nm square | any `cd_nm`, plus `relative_shot_noise` |

## What the toy leaves out

The toy shares every simplification of the engine's model, which the matrix grades
🔶 Simplified (lumped scanner model, illustrative presets): one transmission factor for the
whole optics train, a scan at exactly the dose-limited speed, and two lumped overheads. The
engine's model status lists what neither includes:

| What the toy leaves out | In the engine |
|---|---|
| Stage acceleration and settling profiles | not modelled; lumped into t<sub>field</sub> |
| Reticle exchange, metrology, partial-field edge policies | not modelled; edge fields count as whole fields if their centre is on the wafer |
| Illuminator pupil-fill losses, flare and absorber duty | not modelled; a single T<sub>optics</sub> |
| Downtime: wafers per day assumes 24 hours of exposure | not modelled |
| What the dose buys in yield: stochastic defects and roughness | separate models ([stochastic failures](stochastic-failures.md), [stochastics](../research-modules.md#stochastic-shot-noise-dose-jitter-lerlwr)), not coupled to throughput |
| Calibration to a real scanner | none; the presets are illustrative, not vendor data |

**Where next:** [Photon shot noise](shot-noise.md) · [Stochastic failures](stochastic-failures.md) · [EUV mirrors](euv-mirrors.md) · [Sources — dose-limited throughput](../sources/index.md#dose-limited-throughput) · [Laser-produced plasma](../sources/lpp.md) · [The stochastic frontier — dose, throughput and money](../future/stochastic-frontier.md#dose-throughput-and-money) · [Accelerator light sources — the bar to clear](../future/accelerator-light-sources.md#the-bar-to-clear-power-at-intermediate-focus) · [Playground](index.md) · [Capability matrix](../capability-matrix.md#light-sources)

## References

1. ASML, [TWINSCAN NXE:3800E](https://www.asml.com/en/products/euv-lithography-systems/twinscan-nxe-3800e);
   first shipment in ASML's [Q1 2024 investor presentation](https://www.sec.gov/Archives/edgar/data/937966/000093796624000013/presentationinvestorrela.htm).
   (Reference 26 of [The road to EUV](../history/euv.md).)
2. Reuters, "ASML unveils EUV light source advance that could yield 50% more chips by 2030,"
   23 February 2026, via
   [Investing.com](https://www.investing.com/news/stock-market-news/exclusiveasml-unveils-euv-light-source-advance-that-could-yield-50-more-chips-by-2030-4518955).
   (Reference 21 of [The stochastic frontier](../future/stochastic-frontier.md).)
3. ASML, "TWINSCAN NXE:3400C" product page (throughput ≥ 170 wph at 20 mJ/cm², ≥ 135 wph at
   30 mJ/cm²), [link](https://www.asml.com/en/products/euv-lithography-systems/twinscan-nxe3400c).
   (Reference 20 of [The stochastic frontier](../future/stochastic-frontier.md).)
