---
description: "The laser-wakefield betatron X-ray source: a planar-orbit, synchrotron-like model (plasma and betatron frequencies, K, critical energy, S(y) spectrum) of a keV broadband imaging source that feeds LIGA like a bending magnet."
---

# Betatron

**Status:** 🧪 Theoretical — textbook synchrotron-like formulas for the plasma wiggler, fixture-tested; a keV, ~10 Hz imaging source with 3.5 µW of average X-ray power, not a lithography source · [matrix](../capability-matrix.md#light-sources)

<p class="huv-lead">A laser-wakefield accelerator turns a plasma into a wiggler: trapped electrons oscillate in an ion column and radiate femtosecond bursts of keV X-rays. The oscillation is micrometres wide, the wiggler millimetres long, and the preset gives 3.5 µW of average X-ray power at the source. <code>BetatronSource</code> derives every number from the plasma density, electron energy, oscillation amplitude, interaction length and bunch charge. Use it to put numbers on LIGA-style shadow printing, not to plan a lithography source.</p>

<div class="huv-physics" markdown>

<figure markdown="span">

![Two lanes ending in shadow printing with no pupil: electrons accelerated to the kVp hit a thick W, Mo, Cu or Rh anode, giving the Kramers continuum and K and L lines that a Be window hardens; a 100 TW laser drives a plasma bubble whose electrons oscillate and emit a femtosecond keV burst.](../assets/images/diagrams/sources-cluster-labxray-light.svg#gh-light-mode-only)
![Two lanes ending in shadow printing with no pupil: electrons accelerated to the kVp hit a thick W, Mo, Cu or Rh anode, giving the Kramers continuum and K and L lines that a Be window hardens; a 100 TW laser drives a plasma bubble whose electrons oscillate and emit a femtosecond keV burst.](../assets/images/diagrams/sources-cluster-labxray-dark.svg#gh-dark-mode-only)

<figcaption><strong>No projection lens: both hard X-ray sources cast shadows.</strong> The tube stops its electrons in metal and shines steadily in all directions; the betatron source wiggles them in a plasma and sends femtosecond bursts into a narrow cone. The tube's continuum is simplified: absorption in the anode itself is left out. <em>Schematic, not to scale.</em></figcaption>
</figure>

<!-- huv-table: stack -->

| What is modelled | Grade | Dominant approximation | Details |
|---|---|---|---|
| Laser-wakefield betatron X-rays | 🧪 Theoretical | planar sinusoidal orbits, one electron energy and amplitude, constant γ, a flat-top cone of half-angle K/γ | [Key equations](#key-equations) |
| LIGA / deep X-ray depth dose and exposure time | ✅ Implemented | the beam feeds LIGA as a bending-magnet spectrum of the same critical energy; an exposure time needs `[deep] source_distance_m` or a flux-density table | [What the model does](#what-the-model-does) |
| Machine-parameter physics layer | ✅ Implemented | ω_p, ω_β, K, E_c, N_γ ≈ 3.31 × 10⁻² K and the S(y) spectrum, fixture-tested | [Derived quantities](#derived-quantities) |
| Illumination pupil fills | ✅ Implemented | not a projection source: `intensity_at()` is reached only if forced through projection imaging | [What the model does](#what-the-model-does) |

</div>

<div class="huv-glance" markdown>

| Property | Value |
|---|---|
| Wavelength | 0.499 nm, the mean photon energy of 2.48 keV = 0.308 E_c (E_c = 8.07 keV for the preset); bookkeeping only, Δλ/λ = 1 |
| Band / class | lab white beam: a synchrotron-like S(E/E_c) continuum from a plasma wiggler (K = 8.3), fs bursts at 10 Hz |
| Coherence → pupil | incoherent (ζ = 0; the 3.5 × 10⁻⁶ coherent fraction is reported, not used); shadow-printed, no projection pupil |
| Power | 3.5 µW of average X-ray power into the K/γ cone at the source (0.35 µJ per shot × 10 Hz), 7 × 10⁷ times short of 250 W |
| Presets | `betatron()` is `lwfa_100tw` (200 MeV, 10¹⁹ cm⁻³, 1 µm, 3 mm, 50 pC, 10 Hz); any custom set of the six inputs |
| Compare with | [X-ray tube](xray-tube.md) · [Synchrotron](synchrotron.md) (bending-magnet S(y)) · [LPA-FEL](lpa-fel.md) (the same accelerator driving an undulator) |

**Same thing elsewhere:** Python `SourceConfig.betatron()` · TOML `[source] type = "betatron"` · CLI `highuvlith sources --family betatron` · GUI Source panel

</div>

<details markdown="1">
<summary>Flowchart — how the light is made</summary>

```mermaid
flowchart TD
    A["Drive laser<br/><i>~100 TW, fs,<br/>~10 Hz</i>"] --> B["Plasma wake (bubble)<br/><i>n_e ~ 10¹⁸–10¹⁹ cm⁻³<br/>ω_p = √(n_e e²/ε₀ m_e)</i>"]
    B --> C["Trapped electrons<br/><i>accelerated to γ ~ 400<br/>(~200 MeV)</i>"]
    C --> D["Betatron oscillation<br/><i>ω_β = ω_p/√(2γ),<br/>amplitude r_β ~ 1 µm</i>"]
    D --> E["Wiggler-regime radiation<br/><i>K = γ k_β r_β ≫ 1</i>"]
    E --> F["fs keV X-ray burst<br/><i>synchrotron-like S(E/E_c),<br/>cone θ ≈ K/γ</i>"]
```

</details>

## Key equations

In a laser-wakefield accelerator an intense short pulse drives a plasma wave. In the blow-out ("bubble") regime the electrons are expelled from behind the pulse, leaving a column of ions. Electrons trapped in that cavity reach hundreds of MeV over millimetres, and because the ion column pulls them back towards the axis with a linear force, they oscillate transversely. These betatron oscillations radiate a femtosecond, synchrotron-like burst of keV X-rays from a µm-size source into a ~10 mrad cone [2].

**The plasma wiggler.** The plasma frequency, the betatron frequency in the ion channel (γ ≫ 1) and the strength parameter follow from the electron density, the energy and the oscillation amplitude:

```math
\omega_p = \sqrt{\frac{n_e e^2}{\varepsilon_0 m_e}}, \quad \omega_\beta = \frac{\omega_p}{\sqrt{2\gamma}}, \quad \lambda_\beta = \lambda_p\sqrt{2\gamma}, \quad K = \gamma\, k_\beta\, r_\beta = \frac{\gamma\,\omega_\beta\, r_\beta}{c}
```

In practical units ω_p ≈ 5.64 × 10⁴ √n_e rad/s and K ≈ 1.33 × 10⁻¹⁰ √(γ n_e) r_β, with n_e in cm⁻³ and r_β in µm.

**Critical energy.** In the wiggler regime (K ≫ 1) it is the synchrotron result ω_c = (3/2) γ³ c/ρ at the orbit's minimum radius of curvature, 1/ρ = r_β k_β²:

```math
\hbar\omega_c = \frac{3}{2}\,\frac{\gamma^3\,\hbar\,\omega_\beta^2\, r_\beta}{c} = \frac{3}{2}\,K\gamma^2\,\hbar\omega_\beta
\;\approx\; 5.24\times10^{-24}\,\gamma^2\, n_e[\mathrm{cm^{-3}}]\, r_\beta[\mu\mathrm{m}]\,\mathrm{keV}
```

Note the γ³: the form (3/2) γ² ħ ω_β² r_β / c is dimensionally consistent but low by a factor γ. At fixed n_e and r_β, E_c ∝ γ², so doubling the electron energy quadruples the critical energy.

<figure markdown="span">

![Log-log critical energy against electron energy from 10 to 1000 MeV at plasma densities of 10¹⁸ and 10¹⁹ cm⁻³ and 1 µm amplitude: two γ² lines, the preset at 200 MeV and 8.07 keV, and dotted low-energy ends where the strength parameter K drops below one.](../assets/images/sim/sources-betatron-scaling-light.png#gh-light-mode-only)
![Log-log critical energy against electron energy from 10 to 1000 MeV at plasma densities of 10¹⁸ and 10¹⁹ cm⁻³ and 1 µm amplitude: two γ² lines, the preset at 200 MeV and 8.07 keV, and dotted low-energy ends where the strength parameter K drops below one.](../assets/images/sim/sources-betatron-scaling-dark.png#gh-dark-mode-only)

<figcaption><strong>Doubling the electron energy quadruples the critical energy.</strong> <code>betatron(electron_energy_mev=…, plasma_density_cm3=…)</code> at the preset's 1 µm amplitude: E<sub>c</sub> = (3/2) K γ² ħω<sub>β</sub> ∝ γ² n<sub>e</sub> r<sub>β</sub>, so the two densities are parallel lines a decade apart; the model accepts a point only in the wiggler regime K ≥ 1 and the dotted ends are the closed form where it refuses. <em>Model: Laser-wakefield betatron X-rays 🧪.</em></figcaption>
</figure>

**Photons per period.** For a planar sinusoidal orbit the Larmor energy radiated per period is W = e²γ²K²ω_β/(6ε₀c). Divided by the mean photon energy of a synchrotron spectrum, ⟨ħω⟩ = 8/(15√3) ħω_c = 0.3079 ħω_c, it gives N_γ ≈ 3.31 × 10⁻² K photons per period and electron. A shot then holds N_shot = (Q/e) (L/λ_β) N_γ photons, spread over the bending magnet's universal function S(y), which the [synchrotron](./synchrotron.md) family uses too:

```math
\begin{aligned}
N_\gamma &= \frac{5\pi\sqrt3}{6}\,\alpha K, \qquad & S(y) &= y\int_y^\infty K_{5/3}(x)\,dx \\[.7em]
\frac{dN}{dE} &= N_\text{shot}\,\frac{S(E/E_c)}{E\,(5\pi/3)}, \qquad & \int_0^\infty \frac{S(y)}{y}\,dy &= \frac{5\pi}{3}
\end{aligned}
```

The divergence half-angle is θ ≈ K/γ. A helical orbit of the same amplitude would radiate twice the energy and twice the photons per period; the model's round flat-top cone stands for an ensemble of randomly oriented orbit planes, not for helical orbits.

## Real machines

Betatron sources are compact and ultrafast, and their small source size gives excellent spatial resolution. They are used for phase-contrast imaging, not lithography. With 100-TW-class drivers they deliver ~10⁸–10⁹ photons per shot at ≲ 10 Hz, or microwatts of average X-ray power; for lithography they are at most a curiosity for LIGA-style shadow printing. The published ranges [1] beside the preset:

<!-- huv-table: stack -->

| Quantity | Published range | Preset `lwfa_100tw` | Provenance |
|---|---|---|---|
| Plasma density | 10¹⁸–10¹⁹ cm⁻³ | 1 × 10¹⁹ cm⁻³ | order of magnitude · illustrative |
| Electron energy | ~100 MeV to several hundred MeV | 200 MeV (γ = 392.4) | order of magnitude · illustrative |
| Betatron amplitude | ~µm | 1 µm | order of magnitude · illustrative |
| Interaction length | ~mm | 3 mm (10.1 periods) | order of magnitude · illustrative |
| Critical energy | ~1 to tens of keV | 8.07 keV (derived) | reported · this model |
| Photons per shot | ~10⁸–10⁹ | 8.7 × 10⁸ (derived from 50 pC) | reported · this model |
| Divergence | ~10 mrad | 21.2 mrad = K/γ (derived) | reported · this model |
| Repetition rate | ≲ 10 Hz (100-TW class) | 10 Hz | reported · illustrative |
| Shot-to-shot rms | tens of percent | 30 % | reported · assumed |

The preset is illustrative within the published ranges, not a specific machine. The code computes every value marked "derived" from the six inputs.

<figure markdown="span">

![The laser-wakefield betatron preset on a log power axis: 3.5 µW of average X-ray power at 10 Hz and its coherent part near twelve picowatts.](../assets/images/sim/sources-power-chain-betatron-light.png#gh-light-mode-only)
![The laser-wakefield betatron preset on a log power axis: 3.5 µW of average X-ray power at 10 Hz and its coherent part near twelve picowatts.](../assets/images/sim/sources-power-chain-betatron-dark.png#gh-dark-mode-only)

<figcaption><strong>Microwatts of keV X-rays, incoherent.</strong> 8.7 × 10⁸ photons per shot at a mean energy of 2.48 keV, ten times a second, give 3.5 µW; the K = 8.3 wiggler regime leaves a coherent fraction of 3.5 × 10⁻⁶. The preset is illustrative within published ranges, not a specific machine; it feeds LIGA as a synchrotron-like spectrum, not projection imaging. <em>Model: Laser-wakefield betatron X-rays 🧪.</em></figcaption>
</figure>

## What the model does

<figure markdown="span">

![Log-log betatron flux density against E/E_c for E_c = 8.07 keV: the engine's spectrum inside the 0.1–8 E_c window the LIGA module samples, holding 46 % of the photons, the universal synchrotron shape dashed outside it and the mean photon energy at 0.308 E_c.](../assets/images/sim/sources-betatron-spectrum-light.png#gh-light-mode-only)
![Log-log betatron flux density against E/E_c for E_c = 8.07 keV: the engine's spectrum inside the 0.1–8 E_c window the LIGA module samples, holding 46 % of the photons, the universal synchrotron shape dashed outside it and the mean photon energy at 0.308 E_c.](../assets/images/sim/sources-betatron-spectrum-dark.png#gh-dark-mode-only)

<figcaption><strong>A synchrotron spectrum from a plasma wiggler.</strong> The engine computes the flux of the illustrative preset inside the window that the LIGA module samples; the dashed line continues the universal synchrotron shape. The model takes one electron energy and one oscillation amplitude, and spreads the light evenly over a cone of half-angle K/γ, which is an assumption. <em>Model: Laser-wakefield betatron X-rays 🧪.</em></figcaption>
</figure>

`BetatronSource` in [`betatron.rs`](../../crates/highuvlith-core/src/source_models/betatron.rs) implements `LithographySource`. Its methods compose five public free functions:

<!-- huv-table: fields -->

| Quantity | Free function | Method of the struct |
|---|---|---|
| Plasma frequency ω_p | `plasma_frequency_rad_s` | `plasma_wavelength_um()` |
| Betatron frequency ω_β | `betatron_frequency_rad_s` | `betatron_wavelength_um()`, `num_periods()` |
| Strength K | `betatron_strength` | `strength_k()`, `divergence_mrad()` |
| Critical energy E_c | `betatron_critical_energy_kev` | `critical_energy_kev()`, `mean_photon_energy_kev()` |
| Photons N_γ | `photons_per_period_per_electron` | `photons_per_shot()`, `xray_energy_per_shot_j()` |
| Coherence | — | `coherent_fraction()` |

- **Spectrum:** `photon_spectrum(n)` bins the photons of one shot on log-spaced energies over [0.1, 8] E_c, the window the LIGA module uses for a bending magnet. It holds 46 % of the photons; 54 % lie below 0.1 E_c.
- **Flux density:** `spectral_flux_density(distance_mm, n_bins)` spreads each shot uniformly over the K/γ cone, which is an assumption, and averages over the repetition rate.
- **LIGA:** `xray_spectrum()` returns `XraySpectrum::BendingMagnet { critical_energy_kev }`, a relative spectrum without an exposure time, so `highuvlith deep` accepts `[source] type = "betatron"` directly. In [`sim_betatron.toml`](../../examples/sim_betatron.toml), with 100 µm of PMMA, the top receives 4.59 times the bottom dose. For an absolute exposure give `[deep] source_distance_m`, or pass `spectral_flux_density` as a flux-density table.
- **Wavelength:** `wavelength_nm()` is hc/⟨E⟩ at the mean photon energy 0.3079 E_c, because the photon-weighted mean *wavelength* of a synchrotron spectrum diverges. `bandwidth_pm()` is a nominal Δλ/λ = 1, and `spectral_weights()` is the photon spectrum on 16 log bins.
- **Pulses:** the pulse metadata is live and `shot_to_shot_rms()` feeds the stochastic dose jitter; `transverse_coherence()` stays 0.
- **Checks:** `validate()` rejects K < 1 (the undulator regime, whose narrow harmonics this model does not describe), energies below 10 MeV, and overdense plasma above the 1.74 × 10²¹ cm⁻³ critical density of a 0.8 µm driver.
- **Assumptions:** the orbits are planar sinusoids, randomly oriented across the bunch (helical orbits would double the photon count). One electron energy, one amplitude and a constant γ hold over the interaction length; real spectra are ensemble averages fitted with an effective E_c, which is what this model provides. The photon count is evaluated at the peak critical energy, and the orbit-averaged spectrum is somewhat softer.

The stored fields, and what consumes each one:

<!-- huv-table: fields -->

| Field | Used by | Status |
|---|---|---|
| `electron_energy_mev`, `plasma_density_cm3`, `betatron_amplitude_um` | γ, ω_p → ω_β, K, E_c, divergence, coherent fraction | live |
| `interaction_length_mm`, `bunch_charge_pc` | number of periods and electrons per bunch → photons per shot | live |
| `rep_rate_hz`, `pulse_duration_fs`, `shot_to_shot_rms` | average power and flux density; `pulse_duration_s()`; stochastic dose jitter | live |
| `spectral_samples`, `illumination` | bins of `spectral_weights()`; `intensity_at()` (not a projection source) | live |
| energy and amplitude distributions, γ evolution | — | planned |

## Derived quantities

`derived_quantities()` reports these values for the `lwfa_100tw` preset; `highuvlith simulate` prints them, and `derived_quantity(name)` reads one in Python.

<!-- huv-table: fields -->

| Name | Value | Unit | Meaning |
|---|---|---|---|
| `plasma_wavelength_um` | 10.56 | µm | λ_p = 2πc/ω_p (ω_p = 1.784 × 10¹⁴ rad/s) |
| `betatron_wavelength_um` | 295.8 | µm | λ_β = λ_p √(2γ) |
| `betatron_strength_k` | 8.34 | — | K = γ k_β r_β (≫ 1: wiggler regime) |
| `critical_energy_kev` | 8.07 | keV | (3/2) K γ² ħω_β |
| `photons_per_shot` | 8.7 × 10⁸ | photons | N_e × N_β × N_γ (0.276 per period per electron, 10.1 periods) |
| `mean_photon_energy_kev` | 2.48 | keV | 0.3079 E_c |
| `average_power_w` | 3.5 × 10⁻⁶ | W | 0.35 µJ per shot × 10 Hz |
| `coherent_fraction` | 3.5 × 10⁻⁶ | — | Kim's ε_r/(ε + ε_r) per plane, both planes |

<details markdown="1">
<summary>The other 6 derived quantities</summary>

<!-- huv-table: fields -->

| Name | Value | Unit | Meaning |
|---|---|---|---|
| `plasma_frequency_rad_s` | 1.784 × 10¹⁴ | rad/s | ω_p |
| `photons_per_electron_per_period` | 0.276 | — | N_γ |
| `betatron_periods` | 10.1 | — | interaction length / λ_β |
| `xray_energy_per_shot_uj` | 0.348 | µJ | photons per shot × mean photon energy |
| `divergence_half_angle_mrad` | 21.2 | mrad | K/γ |
| `hvm_power_gap` | 7.2 × 10⁷ | — | 250 W / the average X-ray power, for context only |

</details>

## Use it in Python

<!-- verify-example -->
```python
import highuvlith as huv

src = huv.SourceConfig.betatron(
    electron_energy_mev=200.0, plasma_density_cm3=1e19, betatron_amplitude_um=1.0,
    interaction_length_mm=3.0, bunch_charge_pc=50.0, rep_rate_hz=10.0,
)
dq = {name: value for name, value, *_ in src.derived_quantities()}
print(f"K = {dq['betatron_strength_k']:.3g}, E_c = {dq['critical_energy_kev']:.3g} keV")
print(f"{dq['photons_per_shot']:.3g} photons per shot, {src.average_power_w:.3g} W")
print(f"{src.wavelength_nm:.3g} nm at the mean photon energy")

spectrum = src.xray_spectrum(n_bins=64)  # [(E_keV, photon fraction)]
flux = src.spectral_flux_density(1000.0, n_bins=64)  # on-axis photons/s/mm^2/keV at 1 m
```

???+ success "Output"

    ```text
    K = 8.34, E_c = 8.07 keV
    8.73e+08 photons per shot, 3.48e-06 W
    0.499 nm at the mean photon energy
    ```

## TOML keys

The example [`sim_betatron.toml`](../../examples/sim_betatron.toml) runs with `highuvlith deep` and `[deep] mode = "liga"`. An absolute exposure also needs `[deep] source_distance_m` (a point source, inverse square; see [LIGA deep X-ray](../processes/liga-deep-xray.md)). The first six machine keys derive the critical energy, the photon number and the wavelength; a K below 1 is rejected.

<!-- huv-table: fields -->

| Key | Default | Unit | Meaning |
|---|---|---|---|
| `type` | — | — | `"betatron"` |
| `electron_energy_mev` | 200 | MeV | electron energy |
| `plasma_density_cm3` | 1e19 | cm⁻³ | plasma electron density |
| `betatron_amplitude_um` | 1.0 | µm | oscillation amplitude r_β |
| `interaction_length_mm` | 3.0 | mm | length over which the electrons oscillate |
| `bunch_charge_pc` | 50 | pC | radiating bunch charge |
| `rep_rate_hz` | 10 | Hz | shots per second |
| `pulse_duration_fs` | 10 | fs | duration of the X-ray burst |
| `wavelength_nm` | derived | nm | cross-checked within 5 % against hc / the mean photon energy |
| `spectral_samples` | 16 | — | log bins of `spectral_weights()` |

<details markdown="1">
<summary>Validation — 12 tests</summary>

The fixtures come from an independent NumPy evaluation (SI constants; K₅/₃ from its integral representation). Unless a file is named, the tests are in [`betatron.rs`](../../crates/highuvlith-core/src/source_models/betatron.rs).

<!-- huv-table: fields -->

| Test | What it pins |
|---|---|
| `test_plasma_frequency_fixture` | ω_p(10¹⁹ cm⁻³) = 1.78399 × 10¹⁴ rad/s, λ_p = 10.5587 µm |
| `test_betatron_frequency_and_strength_fixture` | λ_β = 295.79 µm, K = 8.3352, 10.14 periods |
| `test_critical_energy_fixture_and_forms` | E_c = 8.0691 keV |
| `test_critical_energy_scaling_laws` | E_c ∝ γ², linear in n_e and r_β |
| `test_photon_yield_fixture` | N_γ = 0.27581, 8.7299 × 10⁸ photons per shot, 3.4752 µW |
| `test_spectrum_normalization_and_shape` | the window holds the fraction 0.462807 of the photons |
| `test_derived_quantities_and_metadata` | coherent fraction 3.4815 × 10⁻⁶ |
| `test_spectral_flux_density_scaling` | inverse square with the distance; one bin against the closed form |
| `test_trait_wavelength_is_mean_photon_energy` | `wavelength_nm()` is hc over the mean photon energy |
| `test_validation` | K < 1, energies below 10 MeV, overdense plasma and non-positive inputs are rejected |
| CLI `test_betatron_undulator_regime_rejected` | K < 1 is a config error; `test_liga_from_xray_tube_and_betatron_sources` runs LIGA end to end |
| Python `TestBetatron` | the derived values, the spectrum and the rejected regimes through the bindings (`tests/python/test_sources_new.py`) |

</details>

## See also

- **Sources:** [Synchrotron](synchrotron.md) for the bending-magnet S(y) and critical energy, [LPA-FEL](lpa-fel.md) for the same accelerator driving an undulator, [X-ray tube](xray-tube.md)
- **Process:** [LIGA deep X-ray](../processes/liga-deep-xray.md)
- **Outlook:** [Accelerator light sources](../future/accelerator-light-sources.md), [Beyond EUV](../future/beyond-euv.md)
- **Setup:** [all source families](index.md), [TOML configuration](../configuration.md), [`sim_betatron.toml`](../../examples/sim_betatron.toml)

## References

1. S. Corde et al., "Femtosecond x rays from laser-plasma accelerators," *Rev. Mod. Phys.* **85**, 1 (2013).
2. A. Rousse et al., "Production of a keV X-ray beam from synchrotron radiation in relativistic laser-plasma interaction," *Phys. Rev. Lett.* **93**, 135005 (2004).
3. E. Esarey et al., "Synchrotron radiation from electron beams in plasma-focusing channels," *Phys. Rev. E* **65**, 056505 (2002).

**Where next:** ← [X-ray tube](xray-tube.md) · [Entangled photons](entangled-photon.md) → · [Sources](index.md) · [Accelerator light sources](../future/accelerator-light-sources.md)
