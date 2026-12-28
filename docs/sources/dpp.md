---
description: "Discharge-produced and laser-assisted discharge plasma sources at 13.5 nm: the electrical → 2π-at-source → collected → intermediate-focus power chain on reported anchors, with the two planes the literature quotes kept apart."
---

# Discharge-produced plasma

**Status:** 🔶 Simplified — the power chain from electrical input to intermediate focus is live on reported anchors; conversion efficiency, pinch size, collector and étendue are stated assumptions; the Sn preset gives 34 W at intermediate focus · [matrix](../capability-matrix.md#light-sources)

<p class="huv-lead">A discharge-produced plasma pinches a xenon or tin-vapour column with a capacitor bank's current until it radiates at 13.5 nm, with no multi-kilowatt drive laser. The Sn preset puts 360 W into 2π sr at the source and 34 W at intermediate focus, the plane scanners specify. DPP lost the high-volume race for two reasons. The model computes one, a large pinch that wastes étendue, and takes the other as an input: electrode heat caps the electrical power. Use it to compare power planes and source sizes, not to design a discharge.</p>

<div class="huv-physics" markdown>

<figure markdown="span">

![Two lanes to a top-hat pupil of sigma 0.9: a CO2 laser hits 25 to 30 micrometre Sn droplets, the plasma emits into 2 pi sr and a collector focuses it at the intermediate focus; a capacitor bank pinches Xe or Sn, grazing shells collect it and an etendue cut sets the IF power.](../assets/images/diagrams/sources-cluster-plasma-light.svg#gh-light-mode-only)
![Two lanes to a top-hat pupil of sigma 0.9: a CO2 laser hits 25 to 30 micrometre Sn droplets, the plasma emits into 2 pi sr and a collector focuses it at the intermediate focus; a capacitor bank pinches Xe or Sn, grazing shells collect it and an etendue cut sets the IF power.](../assets/images/diagrams/sources-cluster-plasma-dark.svg#gh-dark-mode-only)

<figcaption><strong>Both plasma sources deliver at the intermediate focus.</strong> A discharge column is many times larger than a droplet plasma, so part of its light may not fit the illuminator; the étendue cut takes that part off. The model follows the power along each lane: the plasma itself and its debris are not simulated. <em>Schematic, not to scale.</em></figcaption>
</figure>

<!-- huv-table: stack -->

| What is modelled | Grade | Dominant approximation | Details |
|---|---|---|---|
| The power chain P_elec → CE → collector → étendue cut → IF | 🔶 Simplified | CE reported order of magnitude (Xe ~0.5 %, Sn ~2 %); pinch size, collector and illuminator étendue assumed | [Key equations](#key-equations) |
| In-band spectrum and pupil fill | 🔶 Simplified | Gaussian line inside the mirror band; incoherent top-hat fill | [What the model does](#what-the-model-does) |
| Shot-to-shot dose jitter | ✅ Implemented | an assumed 5 % rms feeds the Gamma dose factor of the stochastic module | [What the model does](#what-the-model-does) |
| Wafers per hour from the IF power | 🔶 Simplified | ten 0.70 mirrors and a 0.65 mask, lumped overheads | [Throughput](index.md#dose-limited-throughput) |
| Discharge dynamics, out-of-band emission, debris, electrode lifetime | not modelled | out of scope | [What the model does](#what-the-model-does) |

</div>

<div class="huv-glance" markdown>

| Property | Value |
|---|---|
| Wavelength | 13.5 nm, the mirror band (Xe DPP, Sn DPP/LDP) |
| Band / class | 2 % ≈ 270 pm Gaussian inside the Mo/Si band; capacitor-bank pinch, optionally laser-assisted |
| Coherence → pupil | spatially incoherent plasma → uniform disc fill, σ 0.9 |
| Power | tin: 360 W into 2π sr at the source (TRINITI anchor) → 34.4 W at intermediate focus; xenon: 10 W into 2π sr → 0.70 W at IF |
| Presets | `dpp_sn_13nm5(sigma)`, `dpp_xe_13nm5(sigma)` |
| Compare with | [LPP](lpp.md) (the HVM winner) · [Synchrotron](synchrotron.md) · [The road to EUV](../history/euv.md#the-source-problem-20012013) (history) |

**Same thing elsewhere:** Python `SourceConfig.dpp_sn_13nm5(sigma=0.9)` · TOML `[source] type = "dpp"` · CLI `highuvlith sources --family dpp` · GUI Source panel · physics → [Pipeline](../pipeline.md#stage-1--source)

</div>

<details markdown="1">
<summary>Flowchart — how the light is made</summary>

```mermaid
flowchart TD
    A["Capacitor bank<br/><i>P_elec: kW to tens of kW<br/>(electrode heat limit)</i>"] --> B["Discharge / pinch<br/><i>Xe gas, or Sn vapour<br/>(laser-assisted: LDP)</i>"]
    B --> C["Hot plasma column<br/><i>d ~ 0.4–1 mm, l ~ 1–3 mm<br/>Xe¹⁰⁺ / Sn⁸⁺–Sn¹⁴⁺</i>"]
    C --> D["In-band 13.5 nm into 2π sr<br/><i>at the source, not at focus:<br/>P_2π = CE · P_elec</i>"]
    D --> E["Collector + debris trap<br/><i>Ω_c, throughput η_c</i>"]
    E --> F["Étendue cut<br/><i>f_G = min(1, G_ill / G_src)</i>"]
    F --> G["Intermediate focus<br/><i>P_IF (scanner convention)</i>"]
```

</details>

## Key equations

**Two power planes.** DPP outputs are customarily quoted into 2π sr at the source, while scanner requirements are at intermediate focus (IF), several times lower. The model reports both and never mixes them.

DPP lost the high-volume race on two counts that the chain below makes explicit. Nearly all the electrical input ends as electrode heat (the conversion efficiency is a few percent), which caps the input at tens of kilowatts. And a sub-mm-to-mm pinch is far larger than a ~0.1 mm LPP plasma, so less of the collected light fits the illuminator's étendue.

**From the capacitor bank to the collector.** The conversion efficiency CE turns electrical input into in-band radiation (2 % bandwidth at 13.5 nm) in the 2π half-space at the source. A collector of grazing-incidence shells behind a debris trap subtends Ω_c and passes the light on with the throughput η_c, mirror reflectivity × debris-mitigation transmission:

```math
P_{2\pi} = \mathrm{CE}\; P_\text{elec}, \qquad P_\text{coll} = P_{2\pi}\,\frac{\Omega_c}{2\pi}\,\eta_c
```

**The étendue cut.** For a cylindrical emitter of diameter d and length l the source étendue uses the side-on projected area and the small-angle form G = AΩ, a conservative upper estimate for a large collection angle. It sets the usable fraction and the power at intermediate focus:

```math
G_\text{src} = d\, l\, \Omega_c, \qquad f_G = \min\!\left(1, \frac{G_\text{ill}}{G_\text{src}}\right), \qquad P_\text{IF} = P_\text{coll}\, f_G
```

**In-band radiance** is the figure of merit for metrology:

```math
L = \frac{P_{2\pi}}{d\,l\;2\pi}\quad[\mathrm{W\,mm^{-2}\,sr^{-1}}]
```

## Real machines

<figure markdown="span">

![The Sn LDP and Xe DPP chains on a log power axis, from electrical input through in-band emission into 2π, collected power and power at intermediate focus to the wafer, with a table of every value: 360 W into 2π becomes 34 W at intermediate focus for tin, 10 W becomes 0.7 W for xenon.](../assets/images/sim/sources-power-chain-dpp-light.png#gh-light-mode-only)
![The Sn LDP and Xe DPP chains on a log power axis, from electrical input through in-band emission into 2π, collected power and power at intermediate focus to the wafer, with a table of every value: 360 W into 2π becomes 34 W at intermediate focus for tin, 10 W becomes 0.7 W for xenon.](../assets/images/sim/sources-power-chain-dpp-dark.png#gh-dark-mode-only)

<figcaption><strong>Of 360 W at a tin discharge, 34 W reach the intermediate focus.</strong> Only the emission into 2π sr is a reported value; the grey band applies at the intermediate focus, not to that column. Efficiencies known to an order of magnitude imply the electrical input. Pinch size, collector, illuminator étendue and the optics to the wafer are assumptions. <em>Model: Discharge-produced plasma 🔶 · Dose-limited wafer throughput 🔶.</em></figcaption>
</figure>

The current pinches the column and heats it to tens of eV, and Xe¹⁰⁺ or Sn⁸⁺–Sn¹⁴⁺ ions radiate into the 2 % band that Mo/Si mirrors reflect. The laser-assisted variant (LDP) vaporizes tin from a rotating electrode with a laser pulse to trigger and localize the discharge.

With no multi-kilowatt drive laser, DPP was the leading low-cost alternative during EUV development, and a laser-assisted Sn source lit the pre-production ASML NXE:3100. Discharge sources remain in use at lower power for actinic metrology, where brightness matters more than watts.

Reported in-band powers at 13.5 nm; note the plane of each number:

<!-- huv-table: stack -->

| Source | Fuel | In-band power | Plane and provenance | Year | Reference |
|---|---|---|---|---|---|
| Energetiq EQ-10 / EQ-10HP | Xe | 10 → 20 W | 2π sr at the source, product specification | — | [Energetiq](https://www.energetiq.com/euv-lithography-high-brightness-extreme-ultraviolet-light-source-electrodeless-z-pinch-eq-10hp) |
| EQ-10HP at the LBNL MET5 | Xe | 27 W | 2π sr at the source, measured | 2024 | [Miyakawa](https://euvlitho.com/2024/P13.pdf) |
| Fraunhofer ILT FS5440 | Xe | 20–40 W (2 % BW) | 2π sr at the source, reported | 2020 | [Vieker](https://euvlitho.com/2020/P32.pdf) |
| Philips Extreme UV lamp | Sn | 200 W continuous | 2π sr at the source, reported | 2005 | [Banine & Moors](https://www.euvlitho.com/2011/S8.pdf) |
| TRINITI rotating-disc-electrode DPP | Sn | 360 W continuous for ≥ 44 min (180 mJ × 2 kHz); 1 kW for 10 s at 63 kW electrical (CE ≈ 1.6 %) | 2π sr at the source, measured | 2010 | [Borisov et al.](https://euvlitho.com/2010/P1.pdf) |
| XTREME/Ushio laser-assisted DPP on the ASML NXE:3100 | Sn | "20 W at 90 % duty" (≈ 18 W time-averaged) | intermediate focus (exposure power), reported | 2011 | [Banine & Moors](https://www.euvlitho.com/2011/S8.pdf) |

For scale between the two planes, a 2013 LPP example quoted "720 W in 2π → 176 W raw at IF" (Cymer).

The two presets, step by step:

<!-- huv-table: stack -->

| Step | `dpp_sn_13nm5` (TRINITI anchor) | `dpp_xe_13nm5` (Energetiq class) |
|---|---|---|
| Electrical input | 18 kW | 2 kW (implied) |
| Conversion efficiency | 2 % | 0.5 % |
| In band, into 2π sr | 360 W | 10 W |
| Pinch, d × l | 0.4 × 1 mm | 1 × 3 mm |
| Collector | 1.5 sr, η_c 0.4 | 1.5 sr, η_c 0.4 |
| Étendue cut | G_src 0.6 mm²·sr, f_G 1 | G_src 4.5 mm²·sr, f_G 0.733 |
| Power at IF | 34.4 W, ×7.3 short of 250 W | 0.70 W, ×357 short of 250 W |

The Sn preset's 34 W at IF is the same order as the ≈ 18–20 W that the laser-assisted DPP delivered on the NXE:3100. Every preset number that is not in a reported row is an assumption labelled in the code. The default illuminator étendue of 3.3 mm²·sr is of the order of published EUV scanner budgets, the value the [LPP](lpp.md) model uses too; set `illuminator_etendue_mm2_sr` for your illuminator.

## What the model does

`DppSource` in [`dpp.rs`](../../crates/highuvlith-core/src/source_models/dpp.rs) models Xe DPP and Sn DPP/LDP behind one struct, selected by `DppFuel`.

- **Spectrum:** `wavelength_nm()` is the in-band centre and `bandwidth_pm()` the mirror-selected 2 % band (270 pm), sampled as a Gaussian by `spectral_weights()`, as for [LPP](lpp.md). The narrow band keeps per-sample-focus polychromatic imaging honest.
- **Power chain:** live from the electrical input to IF. Every step has a method with the name of its [derived quantity](#derived-quantities), from `in_band_power_2pi_w()` at the source to `power_at_if_w()`. `average_power_w()` reports the usable power at IF, and `pulse_energy_j()` divides it by `rep_rate_hz`.
- **Stochastics:** `shot_to_shot_rms()` is 5 % by default, an assumed few-percent pulse-to-pulse stability. It feeds the Gamma dose-jitter term of the stochastic module, so DPP and LPP stability profiles can be compared there.
- **Pupil:** the plasma is spatially incoherent, so `transverse_coherence()` is 0 and the default pupil is `Conventional { sigma }` with σ in (0, 1].
- **Presets:** `xe_13nm5(sigma)` and `sn_13nm5(sigma)`; `validate()` checks every field after overrides.
- **Not modelled:** discharge-circuit and pinch MHD dynamics; fuel spectra outside the mirror band (xenon's strongest EUV emission lies near 11 nm); debris, electrode erosion and lifetime; the exact étendue integral of an elongated emitter over a large collection angle.

The stored fields, and what consumes each one:

<!-- huv-table: fields -->

| Field | Used by | Status |
|---|---|---|
| `fuel`, `laser_assisted` | preset selection; provenance of the preset parameters | stored (inert) |
| `wavelength_nm`, `bandwidth_pm` | imaging, photon energy, photon rate; `spectral_weights()` | live |
| `electrical_power_w`, `conversion_efficiency` | P_2π, heat load | live |
| `source_diameter_mm`, `source_length_mm` | G_src, radiance | live |
| `collector_solid_angle_sr`, `collector_efficiency`, `illuminator_etendue_mm2_sr` | P_coll, G_src, f_G | live |
| `rep_rate_hz`, `shot_to_shot_rms` | `pulse_energy_j()`, energy per discharge; stochastic dose jitter | live |
| `spectral_samples`, `spectral_shape`, `illumination` | sampling density, line shape, `intensity_at()` pupil fill | live |
| out-of-band spectrum, debris, electrode lifetime | — | planned |

## Derived quantities

`derived_quantities()` reports the chain plane by plane for information; the imaging pipeline never reads it. `highuvlith simulate` prints the list, and `derived_quantity(name)` reads one value in Python.

<!-- huv-table: stack -->

| Name | Sn (LDP) | Xe | Unit | Meaning |
|---|---|---|---|---|
| `in_band_power_2pi_w` | 360 | 10 | W | CE × P_elec, into 2π sr at the source |
| `collected_power_w` | 34.38 | 0.955 | W | P_2π × Ω_c/2π × η_c |
| `source_etendue_mm2_sr` | 0.6 | 4.5 | mm²·sr | d · l · Ω_c |
| `etendue_usable_fraction` | 1.0 | 0.733 | — | min(1, G_ill/G_src) |
| `power_at_if_w` | 34.38 | 0.700 | W | `average_power_w()`, at intermediate focus |
| `in_band_radiance_w_mm2_sr` | 143 | 0.53 | W mm⁻² sr⁻¹ | P_2π / (d l 2π) |
| `in_band_pulse_energy_2pi_mj` | 180 | 5 | mJ | in-band energy per discharge into 2π sr |
| `hvm_power_gap` | 7.27 | 357 | — | 250 W / P_IF |
| `photon_rate_at_if` | 2.34 × 10¹⁸ | 4.76 × 10¹⁶ | photons/s | photon rate at IF |
| `electrode_heat_load_w` | 17,640 | 1990 | W | P_elec − P_2π, the power-scaling limit |

Through the [throughput model](index.md#dose-limited-throughput) the Sn preset's 34 W at IF gives about 66 wafers per hour at 30 mJ/cm², against 154 for the 250 W LPP; the Xe preset's 0.70 W gives about 2.

## Use it in Python

<!-- verify-example -->
```python
import highuvlith as huv

src = huv.SourceConfig.dpp_sn_13nm5(sigma=0.9)  # or .dpp_xe_13nm5()
dq = {name: value for name, value, *_ in src.derived_quantities()}
print(f"{dq['in_band_power_2pi_w']:.3g} W into 2 pi at the source, "
      f"{src.average_power_w:.3g} W at IF")
print(f"etendue fraction {dq['etendue_usable_fraction']:.3g}, "
      f"gap to 250 W: {dq['hvm_power_gap']:.3g} x")

optics = huv.OpticsConfig.schwarzschild(numerical_aperture=0.33)
mask = huv.MaskConfig.line_space(cd_nm=30.0, pitch_nm=90.0)
grid = mask.commensurate_grid(size=64, target_pixel_nm=2.0)
engine = huv.SimulationEngine(src, optics, mask, grid=grid)
aerial = engine.compute_aerial_image(focus_nm=0.0)
```

???+ success "Output"

    ```text
    360 W into 2 pi at the source, 34.4 W at IF
    etendue fraction 1, gap to 250 W: 7.27 x
    ```

## TOML keys

Every key is optional and defaults to the fuel preset; where the two fuels differ, the table gives Sn / Xe. The power at IF is P_elec × CE (2π) × collector × étendue cut. The list is `DPP_KEYS` in [`config.rs`](../../crates/highuvlith-cli/src/config.rs).

<!-- huv-table: fields -->

| Key | Default | Unit | Meaning |
|---|---|---|---|
| `type` | — | — | `"dpp"` |
| `fuel` | `"sn"` | — | `sn` (laser-assisted) or `xe` |
| `sigma` | 0.7 | — | top-hat pupil radius, (0, 1]; not with `[illumination]`; the Python presets use 0.9 |
| `wavelength_nm` | 13.5 | nm | centre of the mirror band |
| `bandwidth_pm` | 270 | pm | width of the mirror band |
| `spectral_samples` | 5 | — | polychromatic samples |
| `electrical_power_w` | 18000 / 2000 | W | electrical input P_elec |
| `conversion_efficiency` | 0.02 / 0.005 | — | CE: P_2π = CE × P_elec |
| `source_diameter_mm` | 0.4 / 1.0 | mm | pinch diameter; or `source_diameter_um`, not both |
| `source_length_mm` | 1.0 / 3.0 | mm | pinch length |
| `collection_solid_angle_sr` | 1.5 | sr | the collector; alias `collector_solid_angle_sr` |
| `collector_efficiency` | 0.4 | — | throughput of the collector |
| `illuminator_etendue_mm2_sr` | 3.3 | mm²·sr | the étendue cut |
| `rep_rate_hz` | 2000 | Hz | discharges per second; sets the energy of each |

The Sn preset written out; [`sim_dpp.toml`](../../examples/sim_dpp.toml) is a complete config:

```toml
[source]
type  = "dpp"
fuel  = "sn"  # "sn" (DPP/LDP) | "xe"
sigma = 0.9
electrical_power_w         = 18000.0
conversion_efficiency      = 0.02
source_diameter_mm         = 0.4
source_length_mm           = 1.0
collector_solid_angle_sr   = 1.5
collector_efficiency       = 0.4
illuminator_etendue_mm2_sr = 3.3
rep_rate_hz                = 2000.0
```

<details markdown="1">
<summary>Validation — 8 tests</summary>

<!-- huv-table: fields -->

| Test | What it pins | Tolerance |
|---|---|---|
| `test_xe_power_chain_fixture` | 10 W into 2π; 0.95493 W collected; G_src = 4.5 mm²·sr; f_G = 3.3/4.5; radiance 10/(6π) W mm⁻² sr⁻¹ | 1e-6 |
| `test_sn_power_chain_fixture_and_hvm_gap` | 360 W into 2π (180 mJ per discharge at 2 kHz); 34.3775 W at IF, which is 17.19 mJ per discharge; gap 250/34.3775 = 7.2722 | 1e-4 |
| `test_etendue_scaling` | doubling the diameter doubles G_src and halves f_G when étendue-limited | exact |
| `test_fuel_ordering_and_band` | the CE of tin above that of xenon; 91.84 eV and the 2 % band; weights that sum to 1; coherence 0; 5 % jitter | — |
| `test_validation` | out-of-range fields are rejected | — |
| `test_derived_quantities_finite` | every derived quantity is finite; the electrode heat is above 97 % of the input | — |
| CLI `test_dpp_fuel_and_etendue_overrides` | fuel and étendue overrides; the key aliases are in `test_lab_compact_key_names_aliases_and_fallbacks` | — |
| Python `TestDpp` | the chain through the bindings, and an imaging smoke test (`tests/python/test_sources_new.py`) | — |

</details>

## See also

- **Sources:** [Laser-produced plasma](lpp.md), the HVM winner, with the same power-chain conventions; [Synchrotron](synchrotron.md) and [XFEL](xfel.md), the accelerator routes
- **History:** [The road to EUV](../history/euv.md)
- **Setup:** [Throughput, stated once](index.md#dose-limited-throughput), [TOML configuration](../configuration.md), [`sim_dpp.toml`](../../examples/sim_dpp.toml)

## References

1. V. Bakshi (ed.), *EUV Sources for Lithography*, SPIE Press (2006), on DPP/LDP and LPP source technology of the HVM-candidate era.
2. Workshop presentations and product information for the machines in the table above, where they are linked: Borisov et al. (2010); Banine & Moors (2011); Vieker (2020); Miyakawa (2024); Energetiq EQ-10 / EQ-10HP.

**Where next:** ← [Laser-produced plasma](lpp.md) · [Synchrotron](synchrotron.md) → · Related: [The road to EUV](../history/euv.md) · [Capability matrix](../capability-matrix.md#light-sources)
