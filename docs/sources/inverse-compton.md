---
description: "The inverse-Compton-scattering source: exact kinematics and a photon yield derived from the Thomson luminosity and an exact collection fraction; even an aggressive design point reaches only 71 µW in the 2 % EUV band."
---

# Inverse Compton

**Status:** 🧪 Theoretical — the collision kinematics are exact and the photon yield is derived, not stored; even the aggressive design point puts only ≈ 71 µW into the 2 % band at the source, 3.5 million times short of 250 W at intermediate focus · [matrix](../capability-matrix.md#light-sources)

<p class="huv-lead">Inverse Compton scattering collides a laser pulse head-on with a relativistic electron bunch and upshifts each scattered photon by about 4γ². Electrons of only 1.73 MeV turn 1030 nm light into 13.5 nm. Even the aggressive design point puts just ≈ 71 µW into the 2 % band at the source. The model keeps the kinematics exact and derives the yield rather than storing it. Use it to size the flux gap, not as a candidate production source.</p>

<div class="huv-physics" markdown>

<figure markdown="span">

![Inverse Compton scattering, before and after: an electron bunch meets a counter-propagating laser pulse; scattered photons leave in a forward cone of half-angle 1 over gamma, 4 gamma squared shorter in wavelength — 1030 nm on 1.73 MeV electrons gives 13.5 nm in a 13 degree cone.](../assets/images/future/ics-collision-light.svg#gh-light-mode-only)
![Inverse Compton scattering, before and after: an electron bunch meets a counter-propagating laser pulse; scattered photons leave in a forward cone of half-angle 1 over gamma, 4 gamma squared shorter in wavelength — 1030 nm on 1.73 MeV electrons gives 13.5 nm in a 13 degree cone.](../assets/images/future/ics-collision-dark.svg#gh-dark-mode-only)

<figcaption><strong>Inverse Compton scattering, head-on.</strong> A 1030 nm laser on 1.73 MeV electrons (γ ≈ 4.4) gives 13.5 nm on axis inside a cone of half-angle 1/γ ≈ 13°, and the wavelength changes across the cone. <em>Schematic, not to scale.</em></figcaption>
</figure>

<!-- huv-table: stack -->

| What is modelled | Grade | Dominant approximation | Details |
|---|---|---|---|
| Inverse Compton scattering | 🧪 Theoretical | linear Thomson regime, round Gaussian spots, head-on, no hourglass loss; every real effect lowers the yield | [Key equations](#key-equations) |
| Machine-parameter physics layer | ✅ Implemented | `ics_wavelength_nm`, Thomson yield and the exact boosted-dipole collection fraction, fixture-tested | [Derived quantities](#derived-quantities) |
| Illumination pupil fills | ✅ Implemented | the graded `CoherentGaussian` fill from the σ_core/√ζ bridge (a bookkeeping heuristic) | [What the model does](#what-the-model-does) |
| Dose-limited wafer throughput | 🔶 Simplified | 71 µW through the EUV-like optics train: ≈ 2 × 10⁻⁴ wafers per hour, about 200 days per wafer | [Throughput](index.md#dose-limited-throughput) |

</div>

<div class="huv-glance" markdown>

| Property | Value |
|---|---|
| Wavelength | 13.5 nm, derived from the Compton condition: a 1030 nm laser on 1.726 MeV electrons (γ = 4.378, a₀ = 0.1) |
| Band / class | accelerator EUV concept; quadrature bandwidth 2.24 % (302 pm) when the whole 2 % band is collected |
| Coherence → pupil | coherent Gaussian σ ≈ 0.071 from ζ = 0.5 (assumed) through σ_core/√ζ |
| Power | 71 µW in the 2 % band at the source, collected inside 32.4 mrad and derived at 100 MHz; the older `for_wavelength` source stores 10 µW |
| Presets | `ics_compact_euv_13nm5()` (the aggressive design point); `ics(...)` for your own collision or a stored yield |
| Compare with | [SSMB](ssmb.md) · [Sn LPP](lpp.md) (the 250 W benchmark) · [XFEL](xfel.md) |

**Same thing elsewhere:** Python `SourceConfig.ics_compact_euv_13nm5()` · TOML `[source] type = "ics"` · CLI `highuvlith sources --family ics` · GUI Source panel

</div>

<details markdown="1">
<summary>Flowchart — how the light is made</summary>

```mermaid
flowchart TD
    A["Yb scattering laser<br/><i>1030 nm, a₀ ≲ 0.1<br/>N_L photons per pulse</i>"] --> C["Head-on collision<br/><i>luminosity ∝ N_e N_L / (σ_e² + σ_L²)</i>"]
    B["Electron bunch<br/><i>MeV-class linac,<br/>γ ≈ 4.4 for 13.5 nm</i>"] --> C
    C --> D["Thomson-backscattered photons<br/><i>N_x = σ_T × luminosity,<br/>cone ~1/γ ≈ 230 mrad</i>"]
    D --> E["Collection aperture θ<br/><i>2 % Mo/Si band ⇒ θ ≈ 32 mrad<br/>≈ 2.8 % of the photons</i>"]
```

</details>

## Key equations

The catch is flux. The Thomson cross-section times the laser photon areal density gives ≈ 3 × 10⁻³ scattered photons per electron even for a 10 mJ pulse focused to 10 µm. At MeV energies the 1/γ emission cone is ~230 mrad wide, so only a few percent of those photons stay inside the 2 % reflectance band of Mo/Si mirrors. `IcsSource` derives this shortfall against HVM power and reports it instead of hiding it.

**Kinematics.** For a head-on collision observed at angle θ from the electron direction, with a₀ the normalized laser vector potential and $\gamma = 1 + E_\mathrm{kin}/(m_e c^2)$:

```math
\begin{aligned}
\lambda_X &= \lambda_L\,\frac{1 + a_0^2/2 + \gamma^2\theta^2}{4\gamma^2}, \\[.7em]
\gamma &= \sqrt{\frac{\lambda_L\,(1 + a_0^2/2)}{4\,\lambda_X}} = 4.378, \qquad E_\text{kin} = 1.726\ \text{MeV}
\end{aligned}
```

Scattering is linear for a₀ ≪ 1; a larger a₀ red-shifts the line. The `for_wavelength` constructor inverts the on-axis relation, so the machine parameters follow from the target.

**Photon yield.** For round Gaussian electron and laser beams colliding head-on, the photons scattered per collision into all angles are

```math
N_x = \sigma_T\,\frac{N_e\,N_L}{2\pi\,(\sigma_e^2 + \sigma_L^2)},
\qquad N_e = \frac{Q}{e},\quad N_L = \frac{E_L}{hc/\lambda_L}
```

**Collection.** In the electron rest frame the azimuth-averaged scattering pattern is the dipole distribution (3/16π)(1 + cos²θ′). The exact aberration formula maps a lab cone of half-angle θ_c to a rest-frame cone whose half-angle has the cosine u. A photon at angle θ is red-shifted by γ²θ²/(1 + a₀²/2), so staying inside a relative band BW requires θ ≤ θ_bw:

```math
\begin{aligned}
f(\theta_c) &= \frac{3}{8}\left[(1 - u) + \frac{1 - u^3}{3}\right], \qquad u = \frac{\cos\theta_c - \beta}{1 - \beta\cos\theta_c} \\[.7em]
\theta_\text{bw} &= \frac{\sqrt{\mathrm{BW}\,(1 + a_0^2/2)}}{\gamma} = 32.4\ \text{mrad}, \qquad f(\theta_\text{bw}) = 2.83\ \%
\end{aligned}
```

For γ ≫ 1 exactly half the photons fall inside θ = 1/γ.

<details markdown="1">
<summary>Full formulas</summary>

The code states these assumptions: the linear Thomson regime (a₀ ≪ 1; the recoil parameter 4γE_L/(m_e c²) ≈ 4 × 10⁻⁵ is negligible), round Gaussian spots, head-on geometry with no crossing angle, and a laser Rayleigh range and electron β* much longer than pulse and bunch (no hourglass loss). The collection fraction is implemented in a cancellation-free form, and direct lab-frame quadrature of the boosted pattern confirmed its fixture.

The relative bandwidth is a quadrature sum of the collection-angle spread and the electron energy spread; the laser bandwidth is neglected. This is a documented approximation, since the angular term is really a one-sided red tail:

```math
\frac{\Delta\lambda}{\lambda} = \sqrt{\left(\frac{\gamma^2\theta^2}{1 + a_0^2/2}\right)^2 + \left(2\,\frac{\Delta E}{E}\right)^2}
```

</details>

## Real machines

The selling point is compactness. The upshift is quadratic in γ, so MeV-class electrons turn an optical photon into EUV: a benchtop accelerator against hundreds of MeV for an FEL or a storage ring. No EUV ICS lithography source exists, and no production-scale EUV-lithography ICS proposal is known. Operating compact ICS machines are hard X-ray imaging sources that deliver ~10¹⁰ photons/s (µW class); the model's EUV rows are design points.

<!-- huv-table: stack -->

| Machine or concept | Photons | Flux or power | Provenance | Reference |
|---|---|---|---|---|
| Munich Compact Light Source (Lyncean ring and laser cavity, TU Munich) | hard X-rays from a compact storage ring | 1–3 × 10¹⁰ photons/s (µW class) | measured | Eggl et al. [2] |
| ThomX | 45 keV from a compact storage ring | ~10¹⁰ photons/s (≈ 70 µW, derived) | reported | — |
| Waseda 6.7 nm designs | 6.7 nm, per 2 % bandwidth | 1.28 × 10⁻⁵ W (100 kHz) to 1 × 10⁻³ W (100 MHz) | design | Sakaue et al. [4] |
| Burst-mode compact ICS concept | keV-class X-rays from a linac of tens of MeV | design study | design | Graves et al. [3] |
| `for_wavelength(13.5, 1030, 0.1)`, a placeholder | 13.5 nm from 1.726 MeV (derived) | 1 nJ × 10 kHz = 10 µW | this model, stored | — |
| `compact_euv_13nm5()`, the aggressive design point | 13.5 nm, 2 % band, from 1.726 MeV and 100 pC at 100 MHz (10 mA) | 71 µW in band from a 10 mJ / ~1 MW cavity collision with 10 µm spots | this model, derived | — |

**Flux reality check.** The design point scatters 1.71 × 10⁶ photons per collision, and 4.84 × 10⁴ of them (2.83 %) fall in the 2 % Mo/Si band. That is 0.712 pJ per collision and 71 µW at 100 MHz, 3.5 × 10⁶ times short of the 250 W at intermediate focus of a production [Sn LPP source](./lpp.md). Even so it needs 10 mA of 1.73 MeV electrons (17.3 kW of beam power) and a megawatt of circulating laser power.

The model's 71 µW is ~14× below the Waseda 100 MHz design, which targets 6.7 nm with its own unmodelled beam and laser assumptions. The shortfall is of the same order either way: kW-class EUV from Compton scattering is on no published roadmap.

<figure markdown="span">

![The inverse-Compton design point on a log power axis: 17 kW of electron-beam power and 1 MW of circulating laser power produce 71 µW in the 2 % band, 3.5 million times short of the 250 W to 1 kW band drawn behind it.](../assets/images/sim/sources-power-chain-ics-light.png#gh-light-mode-only)
![The inverse-Compton design point on a log power axis: 17 kW of electron-beam power and 1 MW of circulating laser power produce 71 µW in the 2 % band, 3.5 million times short of the 250 W to 1 kW band drawn behind it.](../assets/images/sim/sources-power-chain-ics-dark.png#gh-dark-mode-only)

<figcaption><strong>Two large inputs, one small output.</strong> The output follows from the Thomson cross-section for two beams that collide head-on at 10 µm spots, and counts only the light inside the 2 % Mo/Si band. The beam and cavity numbers are the design point's own assumptions; no operating Compton source has produced EUV. <em>Model: Inverse Compton scattering 🧪.</em></figcaption>
</figure>

## What the model does

<figure markdown="span">

![Two log-log panels for the 13.5 nm inverse-Compton design point at gamma 4.378: the collected photon fraction rises from 0.003 percent at 1 mrad to 2.8 percent at the 32.4 mrad band edge and half at 1 over gamma; the off-axis red-shift crosses the 2 percent Mo/Si band at the same 32.4 mrad.](../assets/images/sim/sources-ics-collection-light.png#gh-light-mode-only)
![Two log-log panels for the 13.5 nm inverse-Compton design point at gamma 4.378: the collected photon fraction rises from 0.003 percent at 1 mrad to 2.8 percent at the 32.4 mrad band edge and half at 1 over gamma; the off-axis red-shift crosses the 2 percent Mo/Si band at the same 32.4 mrad.](../assets/images/sim/sources-ics-collection-dark.png#gh-dark-mode-only)

<figcaption><strong>Only 2.8 % of the scattered photons are usable.</strong> A wider cone collects more light (a), but photons farther from the axis are redder, and past 32.4 mrad they leave the 2 % band of the mirrors (b). The dotted line adds the electrons' energy spread in quadrature, an approximation. The curves hold for 1.73 MeV electrons meeting a 1030 nm laser head-on. <em>Model: Inverse Compton scattering 🧪 (✅ exact kinematics; 🔶 quadrature bandwidth).</em></figcaption>
</figure>

`IcsSource` in [`ics.rs`](../../crates/highuvlith-core/src/source_models/ics.rs) implements `LithographySource`; the shared formulas are in [`physics.rs`](../../crates/highuvlith-core/src/source_models/physics.rs).

- **Wavelength:** derived. `wavelength_nm()` evaluates `physics::ics_wavelength_nm(laser_wavelength_nm, gamma(), laser_a0, 0.0)` on axis, so no stored output wavelength can fall out of sync.
- **Yield:** derived when an `IcsCollision` (bunch charge, laser pulse energy, two spot sizes) is attached. `photons_per_collision()`, `collected_fraction()` and `pulse_energy_j()` then feed `average_power_w()` = pulse energy × `rep_rate_hz`. The pulse energy is collected photons × on-axis photon energy, a ≤ 2 % overestimate inside the band. Without a collision the stored `pulse_energy_nj` is used.
- **Constructors:** `for_wavelength(target, laser, a0)` solves for the electron energy, rejects impossible upshifts (a laser shorter than the target) and keeps the stored values of older versions: 1 mrad, 1 nJ, 10 kHz. `compact_euv_13nm5()` adds the 2 % band aperture (32.4 mrad), 100 MHz and `IcsCollision::high_average_power_design()` (100 pC, 10 mJ, 10 µm, 10 µm).
- **Line:** `bandwidth_pm()` applies the quadrature model; `spectral_weights()` samples a Gaussian line at 5 points.
- **Pupil:** `transverse_coherence()` reports 0.5 and the pupil is `CoherentGaussian` with σ ≈ 0.071 from `sigma_from_coherence(0.5, 0.05)`. The trait default of 0 adds no dose jitter.
- **Not modelled:** multiple scattering, crossing angles, ponderomotive broadening beyond the 1 + a₀²/2 shift (`laser_a0` is not cross-checked against pulse energy and spot), laser bandwidth, emittance beyond the spot size, electron recoil.

The stored fields, and what consumes each one:

<!-- huv-table: fields -->

| Field | Used by | Status |
|---|---|---|
| `electron_energy_mev` | `gamma()` → derived `wavelength_nm()`, bandwidth, collection fraction, beam power | live |
| `laser_wavelength_nm`, `laser_a0` | wavelength derivation, photon count N_L; nonlinear red-shift, in-band half-angle | live |
| `collection_half_angle_mrad`, `electron_energy_spread_rel` | angular and energy terms of `relative_bandwidth()`; the collected fraction with a collision model | live |
| `pulse_energy_nj`, `rep_rate_hz` | stored pulse energy without a collision model; `average_power_w()`, beam current, laser power | live |
| `collision`: `bunch_charge_pc`, `laser_pulse_energy_mj`, `electron_spot_um`, `laser_spot_um` | Thomson yield → `pulse_energy_j()` → `average_power_w()` | live (optional) |
| `transverse_coherence_fraction`, `spectral_samples`, `illumination` | pupil σ at construction; sampling density; `intensity_at()` | live |
| consistency of laser a₀ with pulse energy and spot | — | planned |

## Derived quantities

`derived_quantities()` reports these values for the `compact_euv_13nm5()` design point; `highuvlith simulate` prints them, and `derived_quantity(name)` reads one in Python. The `for_wavelength` source reports the kinematic rows, a 1 mrad `collected_fraction` of 2.8 × 10⁻⁵ and its stored 10 µW (gap 2.5 × 10⁷).

<!-- huv-table: fields -->

| Name | Value | Unit | Meaning |
|---|---|---|---|
| `electron_gamma` | 4.378 | — | Lorentz factor derived from the target wavelength |
| `relative_bandwidth` | 0.0224 | — | quadrature bandwidth model |
| `in_band_half_angle` | 32.4 | mrad | half-angle keeping the red shift inside the 2 % band |
| `collected_fraction` | 0.0283 | — | fraction of scattered photons inside the collection half-angle |
| `photons_per_collision` | 1.713 × 10⁶ | photons | Thomson luminosity yield, all angles |
| `electron_beam_power` | 1.73 × 10⁴ | W | what the accelerator must supply (10 mA × 1.73 MeV) |
| `average_power` | 7.12 × 10⁻⁵ | W | derived collected power |
| `hvm_power_gap` | 3.51 × 10⁶ | — | factor short of 250 W |

<details markdown="1">
<summary>The other 7 derived quantities</summary>

<!-- huv-table: fields -->

| Name | Value | Unit | Meaning |
|---|---|---|---|
| `photon_energy` | 91.84 | eV | on-axis photon energy |
| `in_band_fraction_max` | 0.0283 | — | the largest fraction the 2 % band allows |
| `collected_photons_per_collision` | 4.84 × 10⁴ | photons | photons per collision × collected fraction |
| `electron_beam_current` | 0.01 | A | bunch charge × repetition rate |
| `laser_average_power` | 1 × 10⁶ | W | circulating laser power |
| `photon_rate` | 4.84 × 10¹² | photons/s | collected photons per second |
| `hvm_power_ratio` | 2.85 × 10⁻⁷ | — | average power / 250 W |

</details>

## Use it in Python

Without collision arguments `ics()` keeps the stored 1 nJ × 10 kHz. With any of them, `collection_half_angle_mrad` defaults to the 2 % band. An impossible upshift (a laser shorter than the target) raises. The factories are in [`py_config.rs`](../../crates/highuvlith-py/src/py_config.rs).

<!-- verify-example -->
```python
import highuvlith as huv

src = huv.SourceConfig.ics_compact_euv_13nm5()  # derived yield, 2 % band, 100 MHz
print(f"{src.wavelength_nm} nm from {src.electron_energy_mev:.3g} MeV electrons")
print(f"{src.average_power_w:.3g} W in band, "
      f"{src.derived_quantity('hvm_power_gap'):.3g} x short of 250 W")
print(f"{src.wafer_throughput(dose_mj_cm2=30.0)['wafers_per_hour']:.3g} wafers per hour")

# Halving both spots quadruples the yield
tight = huv.SourceConfig.ics(
    target_wavelength_nm=13.5, laser_wavelength_nm=1030.0, laser_a0=0.1,
    bunch_charge_pc=100.0, laser_pulse_energy_mj=10.0,
    electron_spot_um=5.0, laser_spot_um=5.0, rep_rate_hz=1e8,
)
print(f"{tight.average_power_w:.3g} W with 5 um spots")
```

???+ success "Output"

    ```text
    13.5 nm from 1.73 MeV electrons
    7.12e-05 W in band, 3.51e+06 x short of 250 W
    0.000205 wafers per hour
    0.000285 W with 5 um spots
    ```

## TOML keys

`wavelength_nm` is the target, and the electron energy is derived from it. Giving any of the four collision keys (bunch charge, laser pulse energy, the two spots) derives the yield as Thomson luminosity × collection; the ones left out take the design point's value. A complete config is [`sim_ics.toml`](../../examples/sim_ics.toml), and the field names come from [`config.rs`](../../crates/highuvlith-cli/src/config.rs).

<!-- huv-table: fields -->

| Key | Default | Unit | Meaning |
|---|---|---|---|
| `type` | — | — | `"ics"` |
| `wavelength_nm` | 13.5 | nm | the target wavelength |
| `laser_wavelength_nm` | 1030 | nm | wavelength of the scattering laser |
| `laser_a0` | 0.1 | — | normalized laser vector potential a₀ |
| `electron_energy_mev` | derived | MeV | a cross-check: must satisfy the Compton condition within 5 % |
| `bunch_charge_pc` | 100 | pC | collision: electron bunch charge |
| `laser_pulse_energy_mj` | 10 | mJ | collision: laser pulse energy |
| `electron_spot_um` | 10 | µm | collision: electron spot σ_e |
| `laser_spot_um` | 10 | µm | collision: laser spot σ_L |
| `collection_half_angle_mrad` | 1.0 | mrad | collection aperture; with a collision, the 2 % Mo/Si band |
| `electron_energy_spread_rel` | 0.005 | — | relative energy spread ΔE/E |
| `pulse_energy_nj` | 1.0 | nJ | stored pulse energy; not with collision keys |
| `rep_rate_hz` | 10000 | Hz | collisions per second |
| `spectral_samples` | 5 | — | samples of the line |

<details markdown="1">
<summary>Validation — 18 tests</summary>

The first eight tests are in [`ics.rs`](../../crates/highuvlith-core/src/source_models/ics.rs), the next three in [`physics.rs`](../../crates/highuvlith-core/src/source_models/physics.rs).

<!-- huv-table: fields -->

| Test | What it pins |
|---|---|
| `test_wavelength_derived_from_kinematics` | 1030 nm and a₀ = 0.1 give exactly 13.5 nm |
| `test_derived_yield_fixture` | γ = 4.3783; 1.713 × 10⁶ photons per collision; 2.825 %; 0.712 pJ and 71.2 µW (scipy fixtures); 10 mA and 17.3 kW |
| `test_old_constructor_keeps_stored_yield` | `for_wavelength` stays at the stored values |
| `test_yield_scaling` | double the laser energy, double the power; double both spots, a quarter; 1 mrad collects ~1000× less than the band |
| `test_bandwidth_monotone_in_collection_angle` | a wider aperture gives a wider line |
| `test_nonlinear_redshift` | a larger a₀ red-shifts the line |
| `test_weights_sum_to_one` | the spectral weights sum to 1 |
| `test_invalid_targets_rejected` | impossible upshifts are errors |
| `test_ics_wavelength_fixture`, `test_thomson_yield_fixture` | the two formulas against fixtures |
| `test_thomson_collection_fraction_fixture` | 32.38 mrad; 2.825 %, confirmed by lab-frame quadrature; 2.8 × 10⁻⁵ at 1 mrad; half inside 1/γ |
| CLI `test_ics_electron_energy_cross_check` | the 5 % rule |
| CLI `test_ics_ssmb_entangled_machine_fields` | the collision fields give 71.2 µW |
| CLI `test_legacy_family_tomls_unchanged_by_new_fields`, `test_every_example_config_validates` | older TOML files and the example |
| Python `TestIcs`, `TestThroughput`, `TestIcsSource` | the bindings (`tests/python/test_sources_physics.py`, `test_sources.py`) |

</details>

<details markdown="1">
<summary>Changes</summary>

**The design point collects the whole band.** `compact_euv_13nm5()` now collects the 2 % band (half-angle 32.4 mrad instead of 1 mrad), so its relative bandwidth rose from ≈ 1.0 % (135 pm) to ≈ 2.24 % (302 pm) and polychromatic imaging samples a wider line. It runs at 100 MHz with the derived yield, so `average_power_w` changed from the stored 10 µW to the derived 71 µW. `for_wavelength()` and `SourceConfig.ics()` without collision arguments are unchanged. Dated entries live in the audit log of the [capability matrix](../capability-matrix.md#audit-log).

</details>

## See also

- **Sources:** [SSMB](ssmb.md), the other compact-EUV accelerator concept; [Sn LPP](lpp.md), the 250 W benchmark; [Smith–Purcell](smith-purcell.md); [all source families](index.md) for the trait contract, the coherence-to-σ heuristic and the throughput model
- **Outlook:** [Accelerator light sources](../future/accelerator-light-sources.md)
- **Setup:** [TOML configuration](../configuration.md), [`sim_ics.toml`](../../examples/sim_ics.toml)

## References

1. G. A. Krafft and G. Priebe, "Compton sources of electromagnetic radiation," *Rev. Accel. Sci. Technol.* **3**, 147 (2010).
2. E. Eggl et al., *J. Synchrotron Rad.* **23**, 1137–1142 (2016): performance of the Munich Compact Light Source.
3. W. S. Graves et al., "Compact x-ray source based on burst-mode inverse Compton scattering," *Phys. Rev. ST Accel. Beams* **17**, 120701 (2014).
4. Sakaue et al., 6.7 nm inverse-Compton source designs, 2011 International Workshop on EUV Lithography (euvlitho.com, 2011/P30).

**Where next:** ← [SSMB](ssmb.md) · [Smith–Purcell](smith-purcell.md) → · [Sources](index.md) · [Accelerator light sources](../future/accelerator-light-sources.md)
