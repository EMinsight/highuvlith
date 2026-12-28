---
description: "The mercury g/h/i lamp lines and the KrF 248 nm and ArF 193 nm excimer presets: exact photon budgets and E95 conventions on representative laser parameters, with no lamp power model."
---

# DUV/UV heritage

**Status:** ✅ Implemented (🔶 parameters) — NIST mercury-line wavelengths, photon budgets and line-width conventions are exact and test-pinned; laser bandwidths, pulse energies and rates are representative, not vendor data; ArF 90 W is laser output; lamp power is not modelled · [matrix](../capability-matrix.md#light-sources)

<p class="huv-lead">Every optical-lithography generation before EUV changed the light source: filtered mercury-arc lines g, h and i, then line-narrowed KrF and ArF excimer lasers. In highuvlith all five are presets of the same <code>VuvSource</code> as the F₂ laser. The arithmetic is exact: NIST wavelengths, photons per millijoule, the E95-to-FWHM conversion. Laser bandwidths and pulse metadata are representative. Use the page for photon budgets and bandwidth conventions, not lamp power: the lamp presets report <code>None</code> rather than an invented wattage.</p>

<div class="huv-physics" markdown>

<figure markdown="span">

![Two lanes to a top-hat pupil of sigma 0.7: a pulsed Kr/Ar/F2 discharge forms the excimer, a prism-and-grating module narrows the line to the E95 bandwidth and a silica or CaF2 lens follows; an Hg arc lamp and an interference filter isolate the g, h or i line.](../assets/images/diagrams/sources-cluster-excimer-light.svg#gh-light-mode-only)
![Two lanes to a top-hat pupil of sigma 0.7: a pulsed Kr/Ar/F2 discharge forms the excimer, a prism-and-grating module narrows the line to the E95 bandwidth and a silica or CaF2 lens follows; an Hg arc lamp and an interference filter isolate the g, h or i line.](../assets/images/diagrams/sources-cluster-excimer-dark.svg#gh-dark-mode-only)

<figcaption><strong>Two UV lanes, one top-hat pupil.</strong> The lamp's line is nanometres wide and needs a lens corrected for colour; the laser's is narrowed to picometres, which a lens of silica or CaF₂ can focus. For imaging, each source is a line and a pupil fill: the discharge, the arc and the narrowing are not simulated. <em>Schematic, not to scale.</em></figcaption>
</figure>

<!-- huv-table: stack -->

| What is modelled | Grade | Dominant approximation | Details |
|---|---|---|---|
| Wavelengths, photon budgets, E95 arithmetic | ✅ Implemented (🔶 parameters) | NIST air wavelengths; laser bandwidth and pulse × rate representative | [Key equations](#key-equations) |
| Polychromatic imaging of the pm-class lines | ✅ Implemented | narrow-band path shifts focus per sample at Δλ/λ ≈ 10⁻⁶; Gaussian samples at the stated FWHM (sampler corrected 2026-10-10) | [What the model does](#what-the-model-does) |
| Wafers per hour from laser output | 🔶 Simplified | one refractive-column transmission, lumped overheads | [Throughput](index.md#dose-limited-throughput) |
| Lamp output power, excimer dose jitter, lamp-era achromats | not modelled | out of scope: `average_power_w()` is `None`, `shot_to_shot_rms` is 0 | [What the model does](#what-the-model-does) |

</div>

<div class="huv-glance" markdown>

| Property | Value |
|---|---|
| Wavelength | fixed lines: Hg g/h/i at 435.8328 / 404.6563 / 365.0153 nm (NIST air), KrF at 248.3 nm, ArF at 193.368 nm |
| Band / class | filtered mercury arc (CW, 3 nm Gaussian passband); line-narrowed excimer lasers (Gaussian, 0.6 / 0.2 pm FWHM) |
| Coherence → pupil | multimode, trait default 0 → top-hat σ (your choice; presets 0.5–0.7) |
| Power | laser output: ArF 15 mJ × 6 kHz = 90 W, KrF 10 mJ × 4 kHz = 40 W; lamps `None` (not modelled) |
| Presets | `arf_laser()`, `krf_laser()`, `hg_i_line()`, `hg_h_line()`, `hg_g_line()`, all of the VUV type |
| Compare with | [VUV excimer](vuv-excimer.md) · [LPP](lpp.md) · [Excimer lasers and deep UV](../history/excimer-duv.md) (history) |

**Same thing elsewhere:** Python `SourceConfig.arf_laser(sigma=0.7)` · TOML `[source] type = "vuv"` + `preset = "arf"` · CLI `highuvlith sources --family vuv` · GUI Source panel · physics → [Pipeline](../pipeline.md#stage-1--source)

</div>

<details markdown="1">
<summary>Flowchart — how the light is made</summary>

```mermaid
flowchart TD
    ARC["Mercury-lamp era<br/>(g, h and i lines)<br/><i>high-pressure Hg arc lamp,<br/>broadband plasma emission</i>"] --> FIL["Interference filter<br/><i>isolates one line:<br/>g 435.8 · h 404.7 · i 365.0 nm<br/>(few-nm passband)</i>"]
    DIS["Excimer-laser era<br/>(KrF 248 nm and ArF 193 nm)<br/><i>pulsed discharge in<br/>Kr or Ar + F₂ + buffer gas</i>"] --> EXC["Rare-gas-halide excimer<br/><i>KrF* / ArF* forms and decays</i>"]
    EXC --> LN["Line narrowing<br/><i>free-running band → pm class</i>"]
    FIL --> LENS1["Colour-corrected<br/>multi-glass lens"]
    LN --> LENS2["Few-material lens<br/><i>fused silica at 248 nm;<br/>mostly silica + some CaF₂ at 193 nm;<br/>all CaF₂ at 157 nm</i>"]
    LENS1 --> WAFER["Wafer"]
    LENS2 --> WAFER
```

</details>

## Key equations

**Photon budget.** Photon energy and photon number follow from the wavelength alone, and they are what make the ladder matter for EUV: a given dose at ArF carries 14.3× more photons than at 13.5 nm, one reason EUV is so exposed to shot noise.

```math
E_\gamma = \frac{hc}{\lambda}, \qquad N_\text{photons/mJ} = \frac{1\ \text{mJ}}{E_\gamma}, \qquad \frac{n_\text{photons}(\lambda)}{n_\text{photons}(13.5\ \text{nm})} = \frac{\lambda}{13.5\ \text{nm}}
```

**Bandwidth as E95.** Lithography-laser vendors specify E95, the width that holds the central 95 % of the line energy. The conversion depends on the line shape, and the model reports the result as `e95_bandwidth`:

```math
\frac{E_{95}}{\mathrm{FWHM}} =
\begin{cases}
1.6646 & \text{Gaussian } (\pm 1.96\,\sigma) \\[.3em]
12.706 & \text{Lorentzian } (\tan(0.95\,\pi/2)) \\[.3em]
4.680 & \operatorname{sinc}^2 \text{ (undulator line)}
\end{cases}
```

A pure Lorentzian has such heavy tails that its E95 is 12.7× its FWHM, so the heritage laser presets use a Gaussian line (0.2 pm FWHM → E95 ≈ 0.33 pm). Real line-narrowed spectra sit between the two shapes.

**Bandwidth convention.** Every `bandwidth_pm` is a FWHM, in the E95 arithmetic and in the sampled spectrum alike. The Lorentzian sampler uses γ = FWHM/2, the Gaussian sampler σ = FWHM/(2√(2 ln 2)) ≈ FWHM/2.355, and the sinc² sampler puts its first zero at FWHM/0.886.

## Real machines

Each generation is a step down a wavelength ladder, and each step changed the light source. The picometre bandwidth of the excimer lasers let a lens be made from one material. Reported machines and milestones:

<!-- huv-table: stack -->

| Machine | Year | Light | What it was | Reference |
|---|---|---|---|---|
| GCA 4800 DSW | 1978 | 436 nm | first wafer stepper: 10:1, NA 0.28, Hg g-line; 1.5 µm minimum CD (1980) | Bruning [2] |
| Nikon NSR-1505EX | 1988 | 248 nm | first KrF excimer stepper: NA 0.42, 0.5 µm, R&D use | [DUV history](../history/excimer-duv.md) |
| SVGL Micrascan III | 1996–97 | 248 nm | first excimer step-and-scan: NA 0.6, CD 200 nm | Bruning [2] |
| ASML PAS 5500/900, Nikon NSR-S302A, Canon FPA-5000AS1 | 1998, 1999, 1999 | 193 nm | first ArF tools | [DUV history](../history/excimer-duv.md) |
| ASML 1250i, Nikon NSR-S609B | 2004, 2005 | 193 nm in water | first immersion scanners: NA 0.85 and 1.07 | [Immersion history](../history/immersion-multipatterning.md) |
| Cymer ELS-4000F | 1995 | 248 nm | 6 W at 600 Hz, laser output | Rokitski [5] |
| ArF immersion laser | 2013 | 193 nm | 120 W, laser output | Rokitski [5] |

The two laser presets are representative laser outputs: `krf_laser` gives 10 mJ × 4 kHz = 40 W at 248.3 nm, `arf_laser` 15 mJ × 6 kHz = 90 W at 193.368 nm. Their classes (KrF ~30–60 W, ArF immersion ~60–120 W) come from Cymer and Gigaphoton product specifications. The 3 nm lamp passband is the i-line figure Bruning quotes, applied to all three lines.

Bruning's turning points give the resolution ladder in numbers: 1.5 µm at 436 nm (1980), 1.0 µm at 436 nm (1985), 0.5 µm at 365 nm (1990), 0.25 µm at 248 nm (1993). The [history pages](../history/excimer-duv.md) tell of the KrF-to-ArF transition, the chemically amplified resists it needed and the end of 157 nm.

<figure markdown="span">

![The ArF and KrF excimer presets on a log power axis: 90 W and 40 W of laser output become 24 W and 11 W on the wafer through the refractive column's transmission.](../assets/images/sim/sources-power-chain-duv-light.png#gh-light-mode-only)
![The ArF and KrF excimer presets on a log power axis: 90 W and 40 W of laser output become 24 W and 11 W on the wafer through the refractive column's transmission.](../assets/images/sim/sources-power-chain-duv-dark.png#gh-dark-mode-only)

<figcaption><strong>Representative excimer outputs, one transmission factor.</strong> Pulse energy × repetition rate gives the laser output; the refractive column (optics 0.3 × mask 0.9, an assumption) the power on the wafer. The Hg g/h/i lamps carry no power model and are not drawn. <em>Model: DUV/UV heritage ✅ (🔶 parameters) · Dose-limited wafer throughput 🔶.</em></figcaption>
</figure>

## What the model does

<figure markdown="span">

![Gaussian, Lorentzian and sinc-squared lines at equal full width at half maximum over bars for their 95 percent-energy intervals of 1.66, 12.7 and 4.68 widths; below, the five sampled spectral weights of the ArF preset over a Gaussian and of the F2 preset over a Lorentzian, in picometre offsets.](../assets/images/sim/sources-line-shapes-e95-light.png#gh-light-mode-only)
![Gaussian, Lorentzian and sinc-squared lines at equal full width at half maximum over bars for their 95 percent-energy intervals of 1.66, 12.7 and 4.68 widths; below, the five sampled spectral weights of the ArF preset over a Gaussian and of the F2 preset over a Lorentzian, in picometre offsets.](../assets/images/sim/sources-line-shapes-e95-dark.png#gh-dark-mode-only)

<figcaption><strong>Why a vendor E95 is not the model's FWHM.</strong> (a) At equal FWHM the 95 %-energy interval is 1.66 FWHM for a Gaussian, 4.68 for the undulator sinc² and 12.7 for a Lorentzian, as <code>e95_bandwidth</code> reports. (b, c) <code>spectrum()</code> samples five points over ±2.5 FWHM of the ArF preset's 0.2 pm Gaussian and the F₂ preset's 1.1 pm Lorentzian, as parameterized, not measured. <em>Model: excimer sources ✅.</em></figcaption>
</figure>

All five presets are constructors of [`VuvSource`](../../crates/highuvlith-core/src/source.rs) and serialize with the TOML tag `type = "vuv"`. The wavelengths are public constants, and `e95_bandwidth_pm(shape, fwhm_pm)` implements the conversion.

- **Wavelength:** `wavelength_nm()` is the excimer line, or the NIST air wavelength of the mercury line. Vacuum values are ~0.1 nm longer, a 3 × 10⁻⁴ relative difference, immaterial for imaging.
- **Laser line:** `spectral_weights()` takes five Gaussian samples.
- **Lamp line:** one sample (`spectral_samples = 1`), because the engine's default chromatic coefficient of 15 nm per pm is a CaF₂/157 nm figure, and sampling a 3 nm lamp band through it would add tens of micrometres of spurious defocus. For multi-sample lamp imaging set `axial_chromatic_nm_per_pm = 0` on an achromat: `OpticsConfig.immersion(numerical_aperture=..., immersion_index=1.0)`, or TOML `[optics] immersion_index = 1.0`.
- **Pupil:** `intensity_at()` is the top-hat disc of radius σ. Lamps and excimer lasers are spatially incoherent or multimode, so `transverse_coherence()` keeps the trait default 0.
- **Power:** live for the lasers. A lamp preset sets `rep_rate_hz = 0`, the continuous-wave convention, under which `pulse_energy_j()`, `rep_rate_hz()`, `average_power_w()` and `wafer_throughput()` all return `None`.
- **Not modelled:** lamp output power and arc spectrum; excimer pulse-energy jitter and E95 stabilization (`shot_to_shot_rms = 0`); colour-corrected lamp-era lens designs, which are an optics setting, not the source.

The stored fields, and what consumes each one:

<!-- huv-table: fields -->

| Field | Used by | Status |
|---|---|---|
| `wavelength_nm` | TCC pupil scaling, photon energy and density, derived photon budget | live |
| `bandwidth_pm` (FWHM) | polychromatic sampling range; `relative_bandwidth`, `e95_bandwidth`, `coherence_length` | live |
| `spectral_samples` | polychromatic samples (1 for the lamp presets) | live |
| `spectral_shape` | line weighting (Gaussian for the heritage presets); E95 conversion | live |
| `pulse_energy_mj`, `rep_rate_hz` | `average_power_w()` → throughput; `rep_rate_hz = 0` marks a CW lamp | live |
| `illumination` | pupil `intensity_at()` during TCC construction | live |
| lamp power, laser jitter, lamp-era achromat | not modelled | planned |

## Derived quantities

`derived_quantities()` reports physics computed from the stored fields for information; the imaging pipeline never reads it. `highuvlith simulate` prints the list, and `derived_quantity(name)` reads one value in Python.

<!-- huv-table: stack -->

| Name | i-line | KrF | ArF | Unit | Meaning |
|---|---|---|---|---|---|
| `photon_energy` | 3.397 | 4.993 | 6.412 | eV | hc/λ |
| `e95_bandwidth` | 4994 | 0.999 | 0.333 | pm | 95 %-energy width of the configured shape |
| `coherence_length` | 44.4 | 102,755 | 186,956 | µm | λ²/Δλ |
| `photons_per_mj` | 1.838 × 10¹⁵ | 1.250 × 10¹⁵ | 9.734 × 10¹⁴ | photons | 1 mJ / (hc/λ) |
| `photon_density_per_dose` | 18.38 | 12.50 | 9.734 | nm⁻² | incident photons per nm² at 1 mJ/cm² |
| `photons_vs_13nm5` | 27.04 | 18.39 | 14.32 | — | photons per dose relative to 13.5 nm (λ/13.5 nm) |
| `average_power` | — | 40 | 90 | W | pulse energy × rep rate (laser output) |
| `continuous_wave` | 1 | — | — | bool | 1 for a CW lamp (no pulse metadata) |

<details markdown="1">
<summary>The g- and h-lines, and the remaining rows</summary>

| Name | g-line | h-line | i-line | KrF | ArF | Unit |
|---|---|---|---|---|---|---|
| `photon_energy` | 2.845 | 3.064 | 3.397 | 4.993 | 6.412 | eV |
| `photons_per_mj` | 2.194 × 10¹⁵ | 2.037 × 10¹⁵ | 1.838 × 10¹⁵ | 1.250 × 10¹⁵ | 9.734 × 10¹⁴ | photons |
| `photon_density_per_dose` | 21.94 | 20.37 | 18.38 | 12.50 | 9.734 | nm⁻² |
| `photons_vs_13nm5` | 32.28 | 29.97 | 27.04 | 18.39 | 14.32 | — |
| `e95_bandwidth` | 4994 | 4994 | 4994 | 0.999 | 0.333 | pm |
| `coherence_length` | 63.3 | 54.6 | 44.4 | 102,755 | 186,956 | µm |
| `relative_bandwidth` | 6.88 × 10⁻³ | 7.41 × 10⁻³ | 8.22 × 10⁻³ | 2.42 × 10⁻⁶ | 1.03 × 10⁻⁶ | — |
| `photons_per_pulse` | — | — | — | 1.250 × 10¹⁶ | 1.460 × 10¹⁶ | photons |
| `photon_rate` | — | — | — | 5.00 × 10¹⁹ | 8.76 × 10¹⁹ | photons/s |

*`relative_bandwidth` is FWHM/λ.*

</details>

## Use it in Python

The factories are in [`py_config.rs`](../../crates/highuvlith-py/src/py_config.rs):

<!-- verify-example -->
```python
import highuvlith as huv

arf = huv.SourceConfig.arf_laser(sigma=0.7)       # 193.368 nm, 90 W representative
krf = huv.SourceConfig.krf_laser(sigma=0.7)       # 248.3 nm, 40 W representative
i_line = huv.SourceConfig.hg_i_line(sigma=0.6)    # 365.0153 nm, CW lamp
print(f"ArF E95 {arf.derived_quantity('e95_bandwidth'):.3g} pm, "
      f"{arf.derived_quantity('photons_vs_13nm5'):.3g} x the photons of 13.5 nm "
      "per dose")
print(i_line.average_power_w, i_line.rep_rate_hz)  # CW lamp: power not modelled
tp = krf.wafer_throughput(dose_mj_cm2=30.0, optics_transmission=0.3,
                          mask_efficiency=0.9, slit_height_mm=8.0)
print(f"KrF {tp['wafers_per_hour']:.3g} wph, "
      f"{tp['pulses_per_point']:.3g} pulses per point")
```

???+ success "Output"

    ```text
    ArF E95 0.333 pm, 14.3 x the photons of 13.5 nm per dose
    None 0.0
    KrF 172 wph, 23.1 pulses per point
    ```

With these refractive-tool settings at 30 mJ/cm² the [throughput model](index.md#dose-limited-throughput) puts 10.8 W (KrF) and 24.3 W (ArF) on the wafer. That gives ≈ 172 and ≈ 185 wafers per hour, dominated by overheads, with ≈ 23 and ≈ 15 pulses per exposure point. The dose-limited scan speeds (1.4 and 3.1 m/s) exceed real stages, so pass `max_scan_speed_mm_s` to cap them. The KrF row coincides with the F₂ row on the index because both presets are 40 W lasers.

`highuvlith simulate --config examples/sim_arf.toml` prints the derived quantities. The examples are dry systems; `[optics] preset = "immersion_193i"` gives water immersion at NA 1.35.

## TOML keys

These are the keys of `type = "vuv"` (`VUV_KEYS` in [`config.rs`](../../crates/highuvlith-cli/src/config.rs)); the same set serves the [F₂ and Ar₂ presets](vuv-excimer.md#toml-keys). Without `preset` the explicit-wavelength source of older configs is built: 157.63 nm, Lorentzian 1.1 pm, 10 mJ, 4 kHz.

<!-- huv-table: fields -->

| Key | Default | Unit | Meaning |
|---|---|---|---|
| `type` | `"vuv"` | — | optional: an absent tag also means `vuv` |
| `preset` | none | — | `arf`, `krf`, `hg_i` / `i_line`, `hg_h` / `h_line`, `hg_g` / `g_line`, `f2`, `ar2` |
| `sigma` | 0.7 | — | top-hat pupil radius, (0, 1]; not with `[illumination]` |
| `wavelength_nm` | preset | nm | overrides the preset line (157.63 without a preset) |
| `bandwidth_pm` | preset | pm | FWHM; overrides the preset width (1.1 without a preset) |
| `rep_rate_hz` | preset | Hz | overrides the preset rate (4000 without a preset); the pulse energy stays the preset's |
| `spectral_samples` | preset | — | polychromatic samples: 5, lamps 1 |

```toml
[source]
preset = "arf"  # type "vuv" implied; f2 | ar2 | arf | krf | hg_i | hg_h | hg_g
sigma  = 0.7
```

Four complete configs: [`sim_arf.toml`](../../examples/sim_arf.toml) (dry ArF, NA 0.93), [`sim_krf.toml`](../../examples/sim_krf.toml) (NA 0.8), [`sim_hg_iline.toml`](../../examples/sim_hg_iline.toml) (NA 0.6, 350 nm lines) and [`sim_hg_gline.toml`](../../examples/sim_hg_gline.toml) (NA 0.45, 700 nm lines).

<details markdown="1">
<summary>Validation — 9 tests</summary>

<!-- huv-table: fields -->

| Test | What it pins |
|---|---|
| `test_heritage_presets_photon_budget` | photon energies and photons per mJ of all five presets against mpmath fixtures; NIST wavelengths; the λ/13.5 ratio; the 90 W and 40 W budgets; σ validation |
| `test_hg_lamps_are_cw_single_sample` | lamps are CW with one spectral sample: `average_power_w()` is `None`, `continuous_wave` is 1; E95 of the 3 nm passband |
| `test_e95_bandwidth_conventions` | E95/FWHM 1.6646 / 12.706 / 4.680; a tabulated triangle; degenerate tables |
| `test_vuv_derived_quantities` | photons per pulse, photon rate and coherence length of the F₂ preset, the struct's common arithmetic |
| `test_every_family_reports_derived_quantities` | the derived quantities of every family are finite and documented |
| CLI `test_vuv_heritage_presets` | presets, aliases, explicit overrides, the path without a preset; an unknown preset is rejected |
| CLI `test_every_example_config_validates` | the four example TOMLs above |
| CLI `test_toml_back_compat_without_type_tag` | an absent `type` means VUV |
| Python `TestHeritage` | wavelengths and photon energies through the bindings; a one-sample lamp images identically monochromatic and polychromatic (`tests/python/test_sources_physics.py`) |

</details>

<details markdown="1">
<summary>Changes</summary>

Until 2026-10-10 the Gaussian line sampler used σ = FWHM/(2√ln 2), so the polychromatic samples of every Gaussian-line preset were √2 wider than stated: the ArF 0.2 pm line was sampled as 0.283 pm. `e95_bandwidth` and the Lorentzian and sinc² samples were always exact. The correction is recorded in the [matrix audit log](../capability-matrix.md#audit-log).

</details>

## See also

- **Sources:** [VUV excimer](vuv-excimer.md), the same struct with F₂ and the Ar₂ what-if; [Laser-produced plasma](lpp.md), 13.5 nm with 14× fewer photons per dose
- **History:** [Excimer lasers and deep UV](../history/excimer-duv.md), [The 157 nm detour](../history/157nm-detour.md)
- **Setup:** [Throughput, stated once](index.md#dose-limited-throughput), [TOML configuration](../configuration.md), [`sim_arf.toml`](../../examples/sim_arf.toml)

## References

1. NIST, *Handbook of Basic Atomic Spectroscopic Data*, [Hg I strong lines](https://physics.nist.gov/PhysRefData/Handbook/Tables/mercurytable2.htm), air wavelengths 435.8328 nm (g), 404.6563 nm (h) and 365.0153 nm (i).
2. J. H. Bruning, "Optical Lithography … 40 years and holding," *Proc. SPIE* **6520**, 652004 (2007).
3. ASML, ["Light & lasers"](https://www.asml.com/en/technology/lithography-principles/light-and-lasers) (Lithography principles).
4. Ewing & Brau, *Appl. Phys. Lett.* **27**, 350 (1975), KrF and XeCl lasers; Hoffman, Hays & Tisone, *Appl. Phys. Lett.* **28**, 538 (1976), ArF; Jain, Willson & Lin, *IEEE Electron Device Lett.* **3**, 53 (1982), doi:10.1109/EDL.1982.25476, excimer-laser lithography.
5. Rokitski et al., "High power 120W ArF immersion XLR laser system," *Proc. SPIE* **8683**, 86831H (2013), doi:10.1117/12.2012681.

**Where next:** ← [Sources](index.md) · [VUV excimer](vuv-excimer.md) → · Related: [Excimer lasers and deep UV](../history/excimer-duv.md) · [Capability matrix](../capability-matrix.md#light-sources)
