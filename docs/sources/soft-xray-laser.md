---
description: "Plasma soft-X-ray lasers (capillary Ne-like Ar 46.9 nm; transient Ni-like Ag, Cd, Mo): fixed atomic lasing lines, exact photon bookkeeping and coherence length; presets reproduce reported average powers with assumed durations and linewidths."
---

# Soft X-ray laser

**Status:** ✅ Implemented (🔶 assumed splits, no gain) — fixed atomic lasing lines with exact photon number and coherence length; the presets reproduce reported average laser output at the source, but pulse durations, linewidth and coherent fraction are order-of-magnitude assumptions and gain is not modelled · [matrix](../capability-matrix.md#light-sources)

<p class="huv-lead">Plasma soft-X-ray lasers are the table-top route to narrow-line, partially coherent EUV and soft-X-ray light, at wavelengths fixed by the lasing ion. Their reported average powers, ≈ 1 µW to a few mW of laser output at the source, are five to eight orders of magnitude below the 250 W HVM class. <code>SxrlSource</code> keeps the line physics exact and labels the output numbers as inputs. Use it for interference-lithography and metrology studies, not production exposure.</p>

<div class="huv-physics" markdown>

<figure markdown="span">

![Two lanes to coherent-core pupils: a femtosecond driver in a Ne or Ar jet drives the three-step process that emits an odd-harmonic comb up to Ip plus 3.17 Up; a capillary discharge or picosecond laser pumps a plasma column that lases by amplified spontaneous emission on a fixed atomic line.](../assets/images/diagrams/sources-cluster-tabletop-light.svg#gh-light-mode-only)
![Two lanes to coherent-core pupils: a femtosecond driver in a Ne or Ar jet drives the three-step process that emits an odd-harmonic comb up to Ip plus 3.17 Up; a capillary discharge or picosecond laser pumps a plasma column that lases by amplified spontaneous emission on a fixed atomic line.](../assets/images/diagrams/sources-cluster-tabletop-dark.svg#gh-dark-mode-only)

<figcaption><strong>A harmonic comb and a lasing ion line: two table-top routes to coherent light.</strong> The gas jet gives a comb, of which a monochromator passes one harmonic; the plasma column gives one line, fixed by the ion. The model's wavelengths are exact, its powers are not: the harmonic yield is an order-of-magnitude estimate and the laser's pulse energy an input. <em>Schematic, not to scale.</em></figcaption>
</figure>

<!-- huv-table: stack -->

| What is modelled | Grade | Dominant approximation | Details |
|---|---|---|---|
| Plasma soft-X-ray laser (Ne-like Ar 46.9, Ni-like Ag 13.9 / Cd 13.2 / Mo 18.9 nm) | ✅ Implemented (🔶 assumed splits, no gain) | fixed lines, exact photon bookkeeping; pulse energy, duration, linewidth and ζ are inputs, no gain or saturation model | [Key equations](#key-equations) |
| EUV/BEUV multilayer mirrors | ✅ Implemented | the Mo/Si band in the engine figure is Parratt reflectance of an ideal 40-bilayer stack | [Materials](../materials.md) |
| Illumination pupil fills | ✅ Implemented | the graded `CoherentGaussian` fill from the σ_core/√ζ bridge (a bookkeeping heuristic) | [What the model does](#what-the-model-does) |
| Dose-limited wafer throughput | 🔶 Simplified | the Ag preset through the EUV-like optics train: ≈ 3 × 10⁻⁴ wafers per hour; the CLI refuses the 46.9 and 18.9 nm lines outside every mirror band | [Throughput](index.md#dose-limited-throughput) |

</div>

<div class="huv-glance" markdown>

| Property | Value |
|---|---|
| Wavelength | 46.9 nm (Ne-like Ar), 13.9 nm (Ni-like Ag), 13.2 nm (Ni-like Cd), 18.9 nm (Ni-like Mo); set by the ion, not tunable |
| Band / class | table-top coherent EUV: Δλ/λ = 10⁻⁴ (assumed), pulsed (ns capillary, ps transient) |
| Coherence → pupil | coherent Gaussian from ζ = 0.3 (Ar) / 0.2 (Ag, Cd, Mo) through σ_core/√ζ (σ ≈ 0.09 / 0.11) |
| Power | average laser output at the source: 0.156 mW (Ar), 0.1 mW (Ag, Mo), 1 µW (Cd); pulse energy × rate, five to eight orders below 250 W |
| Presets | `sxrl_ar_46nm9()`, `sxrl_ag_13nm9()`, `sxrl(scheme=…)` (`ar_46nm9`, `ag_13nm9`, `cd_13nm2`, `mo_18nm9`) |
| Compare with | [HHG](hhg.md) · [Synchrotron](synchrotron.md) · [Interference and two-photon lithography](../processes/interference-volumetric.md) |

**Same thing elsewhere:** Python `SourceConfig.sxrl_ar_46nm9()` · TOML `[source] type = "sxrl"` · CLI `highuvlith sources --family sxrl` · GUI Source panel

</div>

<details markdown="1">
<summary>Flowchart — how the light is made</summary>

```mermaid
flowchart TD
    A["Pump<br/><i>capillary discharge (Ar)<br/>or ps laser (Ag, Cd, Mo)</i>"] --> B["Hot dense plasma column<br/><i>closed-shell-like ions:<br/>Ne-like Ar⁸⁺, Ni-like Ag¹⁹⁺ …</i>"]
    B --> C["Collisional excitation<br/><i>ground → J = 0 upper level</i>"]
    C --> D["Population inversion<br/><i>J = 1 lower level decays<br/>radiatively</i>"]
    D --> E["Amplified spontaneous emission<br/><i>along the column:<br/>fixed atomic line</i>"]
    E --> F["Narrow-line, partially<br/>coherent EUV beam"]
```

</details>

## Key equations

In the collisional-excitation scheme, electron collisions in a hot, dense plasma column pump a J = 0 level of a closed-shell-like ion straight from its ground state. The J = 1 lower level empties radiatively, and spontaneous emission is amplified along the column. The transition is fixed by atomic structure, so the wavelength is set by the choice of ion, not by a machine parameter.

Two pumping schemes are modelled: the capillary discharge (Ne-like Ar, 46.9 nm [1]) and transient collisional excitation of a laser-heated solid target (Ni-like Ag, Cd and Mo). Each preset is one transition:

<!-- huv-table: stack -->

| Scheme (`SxrlScheme`) | Ion | Transition | λ (nm) | Photon energy (eV) |
|---|---|---|---|---|
| `CapillaryNeLikeAr` | Ar⁸⁺ (Ne-like) | 3p ¹S₀ → 3s ¹P₁ | 46.9 | 26.44 |
| `NiLikeAg` | Ag¹⁹⁺ (Ni-like) | 4d ¹S₀ → 4p ¹P₁ | 13.9 | 89.20 |
| `NiLikeCd` | Cd²⁰⁺ (Ni-like) | 4d ¹S₀ → 4p ¹P₁ | 13.2 | 93.93 |
| `NiLikeMo` | Mo¹⁴⁺ (Ni-like) | 4d ¹S₀ → 4p ¹P₁ | 18.9 | 65.60 |

**Photon bookkeeping.** With E_γ = hc/λ, the photons per pulse, the average power, the peak power and the temporal coherence length (order-unity line-shape factor omitted) are

```math
N_\gamma = \frac{E_\text{pulse}}{E_\gamma}, \qquad P = E_\text{pulse}\, f, \qquad P_\text{peak} = \frac{E_\text{pulse}}{\tau},
\qquad l_c = \frac{\lambda^2}{\Delta\lambda} = \frac{\lambda}{\Delta\lambda/\lambda}
```

**Interference.** Two beams at half-angle θ write a period p = λ/(2 sin θ), so the minimum half-pitch is λ/4: 11.7 nm for Ar, 3.3 nm for Cd.

**Coherence.** The coherent fraction ζ maps to a mode count M ≈ 1/ζ and to a Gaussian pupil fill through the shared `sigma_from_coherence` heuristic.

## Real machines

Narrow lines and partial coherence make these lasers natural sources for interference-type lithography: table-top 46.9 nm capillary lasers have printed nanoscale periodic patterns by Lloyd's-mirror and Talbot exposure. They are pattern-demonstration and metrology sources, not production ones. The reported average outputs:

<!-- huv-table: stack -->

| Laser | λ | Average output | Provenance | Reference |
|---|---|---|---|---|
| Capillary-discharge Ne-like Ar (large amplifier) | 46.9 nm | 3.5 mW (0.88 mJ × 4 Hz) | measured | Macchietto et al. [2] |
| Desk-top capillary-discharge Ne-like Ar | 46.9 nm | 0.16 mW (13 µJ × 12 Hz) | measured | Heinbuch et al. [3] |
| Diode-pumped transient Ni-like Mo | 18.9 nm | ~0.1 mW at 100 Hz (~1 µJ) | measured | Reagan et al. [4] |
| Transient Ni-like Ag | 13.9 nm | ~0.1 mW | reported order of magnitude | — |
| Transient Ni-like Cd | 13.2 nm | ~1 µW | reported order of magnitude | — |
| Transient Ni-like Sn (no preset) | 11.9 nm | ~20 µW | reported order of magnitude | — |

*The three rows without a reference are not independently verified here.*

Other device parameters are order of magnitude: capillary pulses ~1 ns, transient pulses ~ps; relative linewidth ~10⁻⁴ class (assumed); partial spatial coherence that improves with column length (assumed ζ = 0.3 / 0.2). The presets' pulse energy × repetition rate reproduce the anchors. The Ar and Mo splits are the published ones; the Ag and Cd splits are assumptions matched to the reported orders of magnitude.

<figure markdown="span">

![Four plasma soft-X-ray-laser presets on a log power axis, from peak power to average power, with a table of every value: pulses of 11 kW to 2 MW become averages of 1 µW to 0.16 mW at 10 to 100 Hz.](../assets/images/sim/sources-power-chain-sxrl-light.png#gh-light-mode-only)
![Four plasma soft-X-ray-laser presets on a log power axis, from peak power to average power, with a table of every value: pulses of 11 kW to 2 MW become averages of 1 µW to 0.16 mW at 10 to 100 Hz.](../assets/images/sim/sources-power-chain-sxrl-dark.png#gh-dark-mode-only)

<figcaption><strong>Peak power is not average power.</strong> Pulse energy ÷ duration gives the kW–MW peaks; pulse energy × repetition rate the averages, which reproduce the reported orders of magnitude (the Ar and Mo pulse–rate splits are published; the Ag and Cd splits and all durations are assumptions). <em>Model: Plasma soft-X-ray laser ✅ (🔶 assumed splits, no gain).</em></figcaption>
</figure>

## What the model does

<figure markdown="span">

![Left, the four soft-X-ray laser presets as stems at 46.9, 18.9, 13.9 and 13.2 nm with reported powers from 1 µW to 0.16 mW and the computed Mo/Si reflectance band near 13.48 nm; right, coherence length against relative linewidth with the assumed 10⁻⁴ marked and the λ/4 limit.](../assets/images/sim/sources-sxrl-lines-light.png#gh-light-mode-only)
![Left, the four soft-X-ray laser presets as stems at 46.9, 18.9, 13.9 and 13.2 nm with reported powers from 1 µW to 0.16 mW and the computed Mo/Si reflectance band near 13.48 nm; right, coherence length against relative linewidth with the assumed 10⁻⁴ marked and the λ/4 limit.](../assets/images/sim/sources-sxrl-lines-dark.png#gh-dark-mode-only)

<figcaption><strong>Fixed lines, assumed widths.</strong> (a) The lasing wavelengths are atomic transitions (<code>sxrl(scheme).wavelength_nm</code>), the stems the reported average powers, the band a 40-bilayer Mo/Si mirror's computed reflectance FWHM: Cd 13.2 nm falls inside, Ag 13.9 nm just outside. The ticks are neon harmonics, the other table-top route. (b) <code>coherence_length_um</code> = λ²/Δλ, with the presets' assumed 10⁻⁴ linewidth open and the λ/4 two-beam limit exact. <em>Model: Plasma soft-X-ray laser ✅ (🔶 assumed splits, no gain: powers reproduce reports, linewidth and durations assumed) · EUV/BEUV multilayer mirrors ✅.</em></figcaption>
</figure>

`SxrlSource` in [`sxrl.rs`](../../crates/highuvlith-core/src/source_models/sxrl.rs) implements `LithographySource`; `SxrlScheme` selects the ion:

- **Wavelength:** the scheme's fixed line. There is no free wavelength field to drift out of sync, and the CLI rejects a `wavelength_nm` more than 1 % from the lasing line.
- **Line:** `bandwidth_pm()` is `rel_linewidth` × λ, and `spectral_weights()` samples a Gaussian line (the true line shape is not modelled). The narrow line makes polychromatic imaging honest.
- **Pupil:** `transverse_coherence()` reports ζ. The default pupil is `CoherentGaussian` with σ = `sigma_from_coherence(ζ, 0.05)`, the approximate Gaussian–Schell bridge documented in [`source.rs`](../../crates/highuvlith-core/src/source.rs).
- **Pulses:** `pulse_energy_j()`, `rep_rate_hz()` and `pulse_duration_s()` are live; `shot_to_shot_rms()`, 10 % by default and assumed, feeds the stochastic dose-jitter term.
- **Constructors:** `ar_46nm9()`, `ag_13nm9()`, `cd_13nm2()`, `mo_18nm9()`, `preset(scheme)`, and `new(scheme, pulse_energy_uj, rep_rate_hz, pulse_duration_ps, coherence)`.
- **Not modelled:** the gain, saturation and refraction physics of the amplifier (the output energy is an input), the beam profile, the line shape, polarization.

The stored fields, and what consumes each one:

<!-- huv-table: fields -->

| Field | Used by | Status |
|---|---|---|
| `scheme` | wavelength (fixed atomic line), photon energy, the reported-power anchor in the derived-quantity note | live |
| `rel_linewidth` | `bandwidth_pm()`, coherence length | live |
| `pulse_energy_uj`, `rep_rate_hz`, `pulse_duration_ps` | `pulse_energy_j()`, photons per pulse, average power; `rep_rate_hz()`; `pulse_duration_s()`, peak power | live |
| `transverse_coherence_fraction` | `transverse_coherence()`; pupil σ at construction | live |
| `shot_to_shot_rms` | `shot_to_shot_rms()` → stochastic dose jitter | live |
| `spectral_samples`, `illumination` | spectral sampling density; `intensity_at()` pupil fill | live |
| gain and saturation model, beam profile, polarization | — | planned |

## Derived quantities

`derived_quantities()` reports these values; `highuvlith simulate` prints them, and `derived_quantity(name)` reads one in Python. The note of `average_power_w` carries the reported anchor for the scheme. For the four presets:

<!-- huv-table: stack -->

| Name | `ar_46nm9` | `ag_13nm9` | `cd_13nm2` | `mo_18nm9` | Unit |
|---|---|---|---|---|---|
| `photon_energy_ev` | 26.44 | 89.20 | 93.93 | 65.60 | eV |
| `photons_per_pulse` | 3.07 × 10¹² | 7.0 × 10¹¹ | 6.6 × 10⁹ | 9.5 × 10¹⁰ | photons |
| `average_power_w` | 1.56 × 10⁻⁴ | 1 × 10⁻⁴ | 1 × 10⁻⁶ | 1 × 10⁻⁴ | W |
| `peak_power_w` | 1.08 × 10⁴ | 2 × 10⁶ | 2 × 10⁴ | 2 × 10⁵ | W |
| `coherence_length_um` | 469 | 139 | 132 | 189 | µm |
| `interference_min_half_pitch_nm` | 11.7 | 3.5 | 3.3 | 4.7 | nm |
| `coherent_mode_count` | 3.3 | 5 | 5 | 5 | — |
| `hvm_power_gap` | 1.6 × 10⁶ | 2.5 × 10⁶ | 2.5 × 10⁸ | 2.5 × 10⁶ | — |

## Use it in Python

<!-- verify-example -->
```python
import highuvlith as huv

ar = huv.SourceConfig.sxrl_ar_46nm9()    # desk-top capillary Ne-like Ar
ag = huv.SourceConfig.sxrl_ag_13nm9()    # transient Ni-like Ag
mo = huv.SourceConfig.sxrl(scheme="mo_18nm9", pulse_energy_uj=2.0)

print(f"Ar {ar.wavelength_nm} nm, {ar.bandwidth_pm:.3g} pm, {ar.average_power_w:.3g} W")
dq = {name: value for name, value, *_ in ar.derived_quantities()}
print(f"coherence length {dq['coherence_length_um']:.3g} um, "
      f"finest half-pitch {dq['interference_min_half_pitch_nm']:.3g} nm")
print(f"Ag {ag.wavelength_nm} nm")
print(f"Mo {mo.average_power_w:.3g} W at 2 uJ x 100 Hz")
```

???+ success "Output"

    ```text
    Ar 46.9 nm, 4.69 pm, 0.000156 W
    coherence length 469 um, finest half-pitch 11.7 nm
    Ag 13.9 nm
    Mo 0.0002 W at 2 uJ x 100 Hz
    ```

## TOML keys

Every key is optional; where the schemes differ, the table gives the defaults of `ar_46nm9` / `ag_13nm9` / `cd_13nm2` / `mo_18nm9`. A complete config is [`sim_sxrl.toml`](../../examples/sim_sxrl.toml).

<!-- huv-table: fields -->

| Key | Default | Unit | Meaning |
|---|---|---|---|
| `type` | — | — | `"sxrl"` |
| `scheme` | `"ar_46nm9"` | — | the lasing line: `ar_46nm9`, `ag_13nm9`, `cd_13nm2` or `mo_18nm9` |
| `wavelength_nm` | the line | nm | a cross-check: must be within 1 % of the scheme's line |
| `rel_linewidth` | 1e-4 | — | relative linewidth Δλ/λ |
| `rel_bandwidth` | — | — | the shared name of the same key; not together with `rel_linewidth` |
| `pulse_energy_uj` | 13 / 10 / 0.1 / 1 | µJ | pulse energy |
| `rep_rate_hz` | 12 / 10 / 10 / 100 | Hz | repetition rate |
| `pulse_duration_ps` | 1200 / 5 / 5 / 5 | ps | pulse duration |
| `spectral_samples` | 5 | — | samples of the line |

<details markdown="1">
<summary>Validation — 10 tests</summary>

The first six tests are in [`sxrl.rs`](../../crates/highuvlith-core/src/source_models/sxrl.rs).

<!-- huv-table: fields -->

| Test | What it pins |
|---|---|
| `test_fixed_atomic_lines` | 46.9, 13.9, 13.2 and 18.9 nm and their photon energies |
| `test_photon_number_and_power_fixture` | Ar: 3.0693 × 10¹² photons per 13 µJ pulse, 0.156 mW, 10.8 kW peak, gap 1.60 × 10⁶, the Heinbuch anchor in the note; Mo: 0.1 mW and 9.514 × 10¹⁰ photons per pulse; Cd: 1 µW |
| `test_narrow_line_and_coherence_length` | 4.69 pm and 469 µm; halving the linewidth doubles l_c; the λ/4 limits |
| `test_partial_coherence_sets_gaussian_pupil` | the pupil follows ζ |
| `test_spectral_weights_sum_to_one`, `test_validation_and_names` | weights, field checks and scheme names |
| CLI `test_sxrl_fixed_line_cross_check` | the 1 % rule |
| CLI `test_lab_compact_key_names_aliases_and_fallbacks` | key names, aliases and defaults |
| Python `TestSxrl`, and the imaging smoke test (Ag 13.9 nm and Ar 46.9 nm) | the bindings (`tests/python/test_sources_new.py`) |

</details>

## See also

- **Sources:** [HHG](hhg.md), the other table-top coherent EUV source; [all source families](index.md) for the trait contract, the coherence-to-σ heuristic and the throughput model
- **Process:** [Interference and two-photon lithography](../processes/interference-volumetric.md), where a 46.9 nm line prints
- **Imaging:** [Materials](../materials.md), the Mo/Si band
- **Outlook:** [Alternatives to projection](../future/alternative-patterning.md)
- **Setup:** [TOML configuration](../configuration.md), [`sim_sxrl.toml`](../../examples/sim_sxrl.toml)

## References

1. J. J. Rocca et al., "Demonstration of a discharge pumped table-top soft-x-ray laser," *Phys. Rev. Lett.* **73**, 2192 (1994).
2. Macchietto et al., *Opt. Lett.* **24**, 1115 (1999): 3.5 mW capillary-discharge Ne-like Ar laser (0.88 mJ × 4 Hz).
3. Heinbuch et al., *Opt. Express* **13**, 4050 (2005): desk-top capillary-discharge laser, 0.16 mW (13 µJ × 12 Hz).
4. Reagan et al., *Opt. Express* **21**, 28380 (2013): diode-pumped Ni-like Mo 18.9 nm laser, ~0.1 mW at 100 Hz.

**Where next:** ← [High-harmonic generation](hhg.md) · [X-ray tube](xray-tube.md) → · [Sources](index.md) · [Alternatives to projection](../future/alternative-patterning.md)
