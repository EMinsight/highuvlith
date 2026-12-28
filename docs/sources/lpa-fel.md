---
description: "The laser-plasma-accelerator FEL source: resonance, 1D / Ming-Xie gain and the 2ρλ bandwidth derived from optional machine parameters; the 25 nm preset is a design projection whose 1 % energy spread gives no practical gain."
---

# LPA-FEL

**Status:** 🔶 Simplified — resonance, gain and bandwidth are derived from optional machine parameters; the imaging wavelength stays a set-point; the 25 nm / 1 kHz preset is a projection with 5 mW assumed at the FEL exit (BELLA lased at 420 nm, 1 Hz) · [matrix](../capability-matrix.md#light-sources)

<p class="huv-lead">A laser-plasma accelerator reaches hundreds of MeV in millimetres; send that bunch through an undulator and it can lase. No LPA-FEL has lased at 13.5 nm, and the 25 nm / 500 MeV / 1 kHz study point stores an assumed 5 mW at the FEL exit. The model's central result is negative: with a percent-level energy spread the illustrative 25 nm beam has no practical gain. Use it to test whether a beam could lase, not to quote LPA-FEL power.</p>

<div class="huv-physics" markdown>

<figure markdown="span">

![Three lanes: a storage ring feeds a bending magnet or an undulator whose sinc-squared line and coherent fraction set a coherent-core pupil; a 100 TW laser drives a wakefield bunch that lases in an undulator only if its energy spread is below rho; a keV electron skims a grating (Smith-Purcell).](../assets/images/diagrams/sources-cluster-accelerator-light.svg#gh-light-mode-only)
![Three lanes: a storage ring feeds a bending magnet or an undulator whose sinc-squared line and coherent fraction set a coherent-core pupil; a 100 TW laser drives a wakefield bunch that lases in an undulator only if its energy spread is below rho; a keV electron skims a grating (Smith-Purcell).](../assets/images/diagrams/sources-cluster-accelerator-dark.svg#gh-dark-mode-only)

<figcaption><strong>Ring, wakefield and grating: three electron-beam routes to EUV light.</strong> Only the undulator's pupil follows from the machine: the ring's emittance, measured against λ/4π, sets its coherent core. The other two lanes use a pupil the user chooses. The 25 nm FEL preset is a projection without practical gain at its 1 % energy spread; Smith–Purcell light is undemonstrated in the EUV. <em>Schematic, not to scale.</em></figcaption>
</figure>

<!-- huv-table: stack -->

| What is modelled | Grade | Dominant approximation | Details |
|---|---|---|---|
| LPA-FEL | 🔶 Simplified | stored λ and pulse energy; resonance, ρ, L_g, Λ and 2ρλ derived from an illustrative machine | [Key equations](#key-equations) |
| Machine-parameter physics layer | ✅ Implemented | 1D FEL theory and the Ming Xie fit (≈ 10–20 %), fixture-tested | [Derived quantities](#derived-quantities) |
| Dose-limited wafer throughput | 🔶 Simplified | the stored 5 mW through the EUV-like optics train: 0.014 wafers per hour | [Throughput](index.md#dose-limited-throughput) |

</div>

<div class="huv-glance" markdown>

| Property | Value |
|---|---|
| Wavelength | 25 nm (stored set-point, resonance cross-checked to 5 %); 420 nm demonstrated |
| Band / class | accelerator EUV concept: SASE, Δλ = 2ρλ = 266 pm (1.06 %) when a beam is attached |
| Coherence → pupil | top-hat σ 0.7 (coherence 0.9 reported, not coupled to the pupil) |
| Power | 5 mW stored at the FEL exit (5 µJ × 1 kHz, assumed); Ming Xie saturation of the same beam: 17 µW |
| Presets | `lpa_fel_bella_25nm(sigma)`, a projection; `lpa_fel(...)` for a custom machine |
| Compare with | [XFEL](xfel.md) · [Synchrotron](synchrotron.md) · [Betatron](betatron.md) |

**Same thing elsewhere:** Python `SourceConfig.lpa_fel_bella_25nm(sigma=0.7)` · TOML `[source] type = "lpa_fel"` · CLI `highuvlith sources --family lpa_fel` · GUI Source panel

</div>

<details markdown="1">
<summary>Flowchart — how the light is made</summary>

```mermaid
flowchart TD
    FB["Closed-loop laser stabilization<br/><i>unamplified front end at 1 kHz;<br/>FEL shots at 1 Hz, >8 h unattended</i>"] -.-> D["Drive laser (BELLA class)<br/><i>~100 TW pulse, ~30 fs,<br/>800 nm Ti:sapphire</i>"]
    D --> P["Plasma cell<br/><i>H₂ / He gas jet,<br/>n_e ~ 10¹⁸ cm⁻³</i>"]
    FB -.-> P
    P --> W["Laser wakefield acceleration<br/><i>~100 GV/m gradient<br/>(1000× RF cavities)</i>"]
    W --> E["Electron bunch<br/><i>100–500 MeV, kA-class peak current,<br/>sub-µm normalized emittance,<br/>~1 % energy spread</i>"]
    E --> U["Undulator<br/><i>period λ_u ~ cm, K tunable</i>"]
    U --> G{"σ_δ < ρ ?<br/>(1D gain criterion)"}
    G -- "yes" --> R["FEL gain → saturation<br/><i>narrow-band, coherent,<br/>20–30 nm at γ ≈ 980</i>"]
    G -- "no (LPA at 25 nm)" --> S["No useful gain<br/><i>needs decompression or a<br/>transverse-gradient undulator</i>"]
    R --> LITH["Lithography mask<br/><i>partially coherent EUV imaging</i>"]
```

</details>

## Key equations

The model derives the resonance, the Pierce parameter, the gain lengths and the SASE bandwidth from the machine. The bandwidth 2ρλ is that of a lasing FEL, while the 1 % energy spread of the illustrative beam violates σ_δ &lt; ρ at 25 nm (no practical gain). That bandwidth is therefore self-consistent bookkeeping, not a prediction, and the imaging wavelength stays a stored set-point.

**Resonance.** The on-axis undulator fundamental is

```math
\lambda_r = \frac{\lambda_u}{2\gamma^2}\left(1 + \frac{K^2}{2}\right),
\qquad \gamma = 1 + \frac{E_\mathrm{kin}}{m_ec^2},
\qquad K = 0.09337\,B_0[\mathrm{T}]\,\lambda_u[\mathrm{mm}]
```

so doubling the electron energy quarters the wavelength. The demonstrated 100 MeV machine lases near 420 nm; the projected 500 MeV point lands near 25 nm, with a different K.

**Gain in one dimension.** Standard 1D FEL theory gives the Pierce parameter and the gain and saturation lengths of a planar undulator, with $[JJ] = J_0(\xi) - J_1(\xi)$, $\xi = K^2/(4+2K^2)$ and I_A = 17,045 A:

```math
\rho = \left[\frac{1}{16}\,\frac{I}{I_A}\,\frac{K^2[JJ]^2}{\gamma^3\sigma_x^2k_u^2}\right]^{1/3},
\quad L_{g} = \frac{\lambda_u}{4\pi\sqrt3\,\rho},
\quad L_\mathrm{sat} \approx \frac{\lambda_u}{\rho},
\quad \frac{\Delta\lambda}{\lambda} \approx 2\rho
```

**Three-dimensional losses.** Diffraction, emittance and energy spread lengthen the gain length by the empirical Ming Xie fit, whose 19 coefficients are listed on the [XFEL page](./xfel.md#key-equations):

```math
\begin{aligned}
L_{g,3D} &= L_g\,(1+\Lambda(\eta_d,\eta_\varepsilon,\eta_\gamma)), \qquad \eta_\gamma = 4\pi\,\frac{L_g}{\lambda_u}\,\frac{\sigma_\gamma}{\gamma}, \\[.7em]
P_\mathrm{sat,3D} &\approx 1.6\,\rho\left(\frac{L_g}{L_{g,3D}}\right)^2 P_\mathrm{beam}
\end{aligned}
```

The beam size is $\sigma_x = \sqrt{\varepsilon_n\beta/\gamma}$, the beam power $P_\mathrm{beam} = \gamma m_ec^2 I/e$ and the saturation length $L_\mathrm{sat,3D} = (\lambda_u/\rho)(1+\Lambda)$.

**Two criteria** decide whether the beam lases:

- The energy spread must stay below the Pierce parameter, $\sigma_\gamma/\gamma < \rho$. At equality $\eta_\gamma = 1/\sqrt3$ and $\Lambda \approx 1$ already.
- The emittance must satisfy $\varepsilon \lesssim \lambda/4\pi$ for a transversely coherent mode.

The SASE samples span ±2.5 FWHM, which is ±2.7 % of λ at 25 nm. Use `compute_multiwavelength`, which rebuilds the kernels per sample, when the band matters.

## Real machines

LBNL's BELLA has lased at 420 nm from 100 MeV, at 1 Hz, for more than 8 hours and ~15,000 shots without an operator [1]. (Some lay coverage reported "1,000 bunches per second"; the FEL ran at 1 Hz.) Other LPA-FEL results are 27 nm with ≤ 150 nJ per shot at ≤ 1 Hz (2021), seeded lasing at 269 nm (2023) and a gain above 1000 at 420 nm (2025) [2]; there is none at 13.5 nm.

The 25 nm / 500 MeV / 1 kHz machine this page centres on is a study point, not a published plan:

<!-- huv-table: stack -->

| Property | BELLA LPA-FEL (2026) | 25 nm preset | F₂ excimer, for scale | Provenance |
|---|---|---|---|---|
| Wavelength | 420 nm (SASE) | 25 nm | 157.63 nm | measured · projection · set-point |
| Electron energy | 100 MeV | ~500 MeV | — | measured · projection |
| Repetition rate | 1 Hz (laser front end 1 kHz) | 1 kHz | 4 kHz | measured · assumed · representative |
| Pulse energy | 1 µJ (baseline preset) | 5 µJ | ~10 mJ | assumed · assumed · representative |
| Relative bandwidth | SASE | 1.06 % = 2ρ (266 pm) | ~7 × 10⁻⁶ | — · this model · representative |

The presets' undulator and beam parameters are illustrative, LPA-class assumptions, not BELLA machine specifications.

<figure markdown="span">

![The 25 nm projection and the 420 nm BELLA-class LPA-FEL on a log power axis: average electron-beam power, the Ming-Xie saturated FEL average power and the stored average power; the 25 nm beam's 1 % energy spread would saturate at 17 µW average while the stored 5 mW is an assumption.](../assets/images/sim/sources-power-chain-lpa-fel-light.png#gh-light-mode-only)
![The 25 nm projection and the 420 nm BELLA-class LPA-FEL on a log power axis: average electron-beam power, the Ming-Xie saturated FEL average power and the stored average power; the 25 nm beam's 1 % energy spread would saturate at 17 µW average while the stored 5 mW is an assumption.](../assets/images/sim/sources-power-chain-lpa-fel-dark.png#gh-dark-mode-only)

<figcaption><strong>The gain physics and the stored number disagree at 25 nm.</strong> The energy spread is 1.9 times the Pierce parameter, so the Ming-Xie fit leaves no practical gain: saturation would average 17 µW, while the preset stores an assumed 5 mW. The 420 nm beam is marginal but can lase, consistent with BELLA's demonstration; its 1 µJ is assumed. Both beams are illustrative, not BELLA's. <em>Model: LPA-FEL 🔶.</em></figcaption>
</figure>

## What the model does

<figure markdown="span">

![Two log-log panels against relative energy spread for the 25 nm and 420 nm LPA-FEL beams: the Ming-Xie saturation length rising past the 4 m undulator to 186 m at 1 percent for 25 nm, and the degradation parameter crossing the no-gain line near 5, with the preset points marked.](../assets/images/sim/sources-lpa-fel-energy-spread-light.png#gh-light-mode-only)
![Two log-log panels against relative energy spread for the 25 nm and 420 nm LPA-FEL beams: the Ming-Xie saturation length rising past the 4 m undulator to 186 m at 1 percent for 25 nm, and the degradation parameter crossing the no-gain line near 5, with the preset points marked.](../assets/images/sim/sources-lpa-fel-energy-spread-dark.png#gh-dark-mode-only)

<figcaption><strong>At 25 nm a 1 % energy spread leaves no practical gain; 0.1 % would restore it.</strong> The 420 nm beam is marginal at 1 % but can lase, as LPA-FELs have done at that wavelength. The curves are 1D theory with the Ming-Xie fit; well above Λ ≈ 5 they say only that there is no practical gain. Both beams are illustrative, not BELLA's. <em>Model: LPA-FEL 🔶.</em></figcaption>
</figure>

`LpaFelSource` in [`source.rs`](../../crates/highuvlith-core/src/source.rs) implements `LithographySource`:

- **Wavelength:** `wavelength_nm()` is the stored set-point. `with_machine()` derives the resonance and rejects a K that misses it by more than 5 %; `resonant_wavelength_nm()`, `check_resonance()` and `fel_estimate()` expose the derivation.
- **Bandwidth:** `bandwidth_pm()` is `bandwidth_override_pm` if set, else the derived 2ρλ when an undulator and a beam are attached, else the stored value (0.1 % of λ from `new`). The `bandwidth_fwhm` derived quantity says which.
- **Line and pupil:** the shared Gaussian line and `evaluate_illumination`. The default pupil stays `Conventional { sigma }` because the factories' `sigma` is a top-hat radius; opt in to a coherent one with `CoherentGaussian { sigma: sigma_from_coherence(0.9, 0.05) }`.
- **Power:** `average_power_w()` is live arithmetic on the stored 5 µJ × the repetition rate, not the saturation estimate.
- **Jitter:** `shot_to_shot_rms()` is an assumed 3 %. Through `StochasticParams::from_source` it widens the simulated linewidth distribution (÷ √N for N-pulse exposures).
- **Not modelled:** the spontaneous line a non-lasing beam would really emit, start-up noise, slippage, chirp and pointing jitter. The resonance never replaces the imaging λ.

The stored fields, and what consumes each one:

<!-- huv-table: fields -->

| Field | Used by | Status |
|---|---|---|
| `wavelength_nm` | Hopkins TCC, resist exposure, photon derivations; the 5 % resonance cross-check | live |
| `bandwidth_pm`, `bandwidth_override_pm` | FWHM for the spectral sampling when there is no FEL estimate; an override always wins | live |
| `electron_energy_mev` | γ → resonance, 5 % rule, FEL estimate (never the imaging wavelength) | live (derived quantities) |
| `rep_rate_hz`, `pulse_energy_uj`, `pulse_duration_fs` | `average_power_w()`; saturation pulse energy; no time-domain physics | live |
| `shot_to_shot_stability` | Gamma dose jitter in the LER/LWR Monte Carlo | live |
| `undulator`: `period_mm`, `k`, `num_periods` | resonance, field, length, FEL estimate | live (derived quantities) |
| `electron_beam`: `peak_current_a`, `norm_emittance_um`, `energy_spread_rel`, `beta_m` | ρ, gain lengths, Ming Xie, saturation, the two criteria | live (derived quantities) |
| FEL-derived pulse energy replacing the stored value | — | planned |

## Derived quantities

`derived_quantities()` reports these values for `lpa_fel_bella_25nm` for information; the imaging pipeline never reads them. `highuvlith simulate` prints the list, and `derived_quantity(name)` reads one value in Python.

<!-- huv-table: fields -->

| Name | Value | Unit | Meaning |
|---|---|---|---|
| `resonant_wavelength` | 25.0 | nm | λ_u(1+K²/2)/(2γ²), from the undulator |
| `bandwidth_fwhm` | 266 | pm | the width in use (here the derived 2ρλ) |
| `pierce_parameter_1d` | 5.32 × 10⁻³ | — | 1D ρ |
| `energy_spread_over_rho` | 1.88 | — | σ_γ/(γρ); must be < 1 |
| `ming_xie_lambda` | 48.6 | — | 3D degradation Λ (≳ 5: no practical gain) |
| `gain_length_3d` | 8.56 | m | L_g(1+Λ) |
| `saturation_length_3d` | 186 | m | (λ_u/ρ)(1+Λ), against a 4 m undulator |

<details markdown="1">
<summary>The other 17 derived quantities</summary>

<!-- huv-table: fields -->

| Name | Value | Unit | Meaning |
|---|---|---|---|
| `photon_energy` | 49.59 | eV | hc/λ |
| `photons_per_pulse` | 6.29 × 10¹¹ | photons | stored pulse energy / photon energy |
| `average_power` | 0.005 | W | stored pulse energy × repetition rate |
| `hvm_power_ratio` | 2 × 10⁻⁵ | — | average power / 250 W at IF |
| `electron_gamma` | 979.5 | — | Lorentz factor |
| `resonance_mismatch` | ~0 | — | rejected above 0.05 |
| `undulator_field` | 0.896 | T | peak field for this K |
| `undulator_length` | 4.0 | m | period × number of periods |
| `beam_size_rms` | 22.6 | µm | σ_x |
| `gain_length_1d` | 0.173 | m | L_g |
| `emittance_over_photon_emittance` | 0.257 | — | ε / (λ/4π) |
| `beam_power_peak` | 5.0 × 10¹¹ | W | P_beam |
| `saturation_power_1d` | 2.66 × 10⁹ | W | saturation power without the 3D losses |
| `saturation_power_3d` | 1.73 × 10⁶ | W | P_sat,3D |
| `saturation_pulse_energy_3d` | 1.7 × 10⁻⁸ | J | P_sat,3D × pulse duration |
| `undulator_over_saturation_length` | 0.021 | — | how far 4 m gets towards saturation |
| `sase_bandwidth_from_rho` | 266 | pm | 2ρλ |

</details>

**What the energy spread decides.** For the illustrative 25 nm beam the 1 % spread is 1.9 ρ. Λ ≈ 49 stretches the 3D gain length to 8.6 m, and saturation would need ~186 m of undulator instead of 4 m. ρ falls as γ^(−2/3) at fixed emittance, β and current, so a spread that is tolerable at 420 nm is fatal at 25 nm:

<!-- huv-table: stack -->

| Beam | ρ | Spread/ρ | Λ | 3D saturation length | Outcome |
|---|---|---|---|---|---|
| 100 MeV, 420 nm, 1 % spread | ≈ 1.24 × 10⁻² | ≈ 0.80 | ≈ 6 | ≈ 11 m | marginal but lasing-capable, consistent with LPA-FELs having lased at 420 nm |
| 500 MeV, 25 nm, 1 % spread | 5.32 × 10⁻³ | 1.9 | ≈ 49 | ~186 m | no practical gain |
| 500 MeV, 25 nm, 0.1 % spread | 5.32 × 10⁻³ | ≈ 0.19 | ≈ 0.45 | ≈ 5.5 m | restored |

This is why LPA-FEL schemes rely on beam decompression or transverse-gradient undulators.

## Use it in Python

A custom machine's K must put the resonance within 5 % of the set-point, or `ValueError` is raised: K = 1.6724 at 20 mm and 500 MeV resonates at 25 nm. Missing beam fields take the illustrative LPA defaults (1 kA, 0.5 µm, 1 %, β = 1 m). The factories are in [`py_config.rs`](../../crates/highuvlith-py/src/py_config.rs).

<!-- verify-example -->
```python
import highuvlith as huv

fel = huv.SourceConfig.lpa_fel_bella_25nm(sigma=0.7)  # 500 MeV design projection
print(f"{fel.wavelength_nm} nm, {fel.bandwidth_pm:.3g} pm = 2 rho lambda")
print(f"{fel.average_power_w:.3g} W, {fel.shot_to_shot_rms:.3g} rms jitter")
print(f"energy spread / rho = {fel.derived_quantity('energy_spread_over_rho'):.3g}, "
      f"saturation in {fel.derived_quantity('saturation_length_3d'):.3g} m")
print(f"{fel.wafer_throughput(dose_mj_cm2=30.0)['wafers_per_hour']:.3g} wafers per hour")

# The same machine with a tenth of the energy spread
cool = huv.SourceConfig.lpa_fel(
    25.0, sigma=0.6, electron_energy_mev=500.0, undulator_period_mm=20.0,
    undulator_k=1.6724, num_periods=200, energy_spread_rel=1e-3,
)
print(f"0.1 % spread: {cool.derived_quantity('energy_spread_over_rho'):.3g}")
```

???+ success "Output"

    ```text
    25.0 nm, 266 pm = 2 rho lambda
    0.005 W, 0.03 rms jitter
    energy spread / rho = 1.88, saturation in 186 m
    0.0144 wafers per hour
    0.1 % spread: 0.188
    ```

## TOML keys

`highuvlith simulate` prints the derived quantities of the example, [`sim_lpa_fel.toml`](../../examples/sim_lpa_fel.toml). Without the two undulator keys the source is a stored set-point. With them the beam keys derive ρ, the gain length and the bandwidth 2ρλ; giving only one of the two is a config error. The field names come from [`config.rs`](../../crates/highuvlith-cli/src/config.rs).

<!-- huv-table: fields -->

| Key | Default | Unit | Meaning |
|---|---|---|---|
| `type` | — | — | `"lpa_fel"` |
| `wavelength_nm` | 25.0 | nm | the set-point; with an undulator it must match the derived resonance within 5 % |
| `bandwidth_pm` | 0.1 % of λ; 2ρλ once a beam key is given | pm | spectral width, FWHM; a value here overrides either |
| `sigma` | 0.7 | — | top-hat pupil radius, (0, 1] |
| `spectral_samples` | 5 | — | polychromatic samples |
| `electron_energy_mev` | 500 | MeV | electron energy |
| `period_mm` | — | mm | undulator period λ_u; needs `undulator_k` |
| `undulator_k` | — | — | undulator K; needs `period_mm` |
| `num_periods` | 200 | — | undulator periods; needs the undulator |
| `peak_current_a` | 1000 | A | beam: peak current |
| `norm_emittance_um` | 0.5 | µm | beam: normalized emittance |
| `electron_energy_spread_rel` | 0.01 | — | beam: relative energy spread |
| `beta_m` | 1.0 | m | beam: beta function |
| `pulse_energy_uj` | 5 | µJ | stored pulse energy, a design projection |
| `rep_rate_hz` | 1000 | Hz | repetition rate, a design projection |
| `pulse_duration_fs` | 10 | fs | pulse duration |

<details markdown="1">
<summary>Validation — 25 tests</summary>

The first thirteen tests are in `source.rs`, the next five in `source_models/physics.rs` and two in `stochastic.rs`.

<!-- huv-table: fields -->

| Test | What it pins |
|---|---|
| `test_lpa_fel_wavelength_in_target_range` | the wavelength of the 25 nm preset |
| `test_lpa_fel_photon_energy_at_25nm` | ~49.6 eV |
| `test_lpa_fel_spectral_weights_sum_to_one`, `test_lpa_fel_narrow_bandwidth_finite` | the sampled line |
| `test_lpa_fel_new_default_bandwidth_is_sase_class` | 0.1 % of λ from `new` |
| `test_lpa_fel_bandwidth_follows_beam` | 2ρλ = 266.2 pm at 25 nm and ~10.4 nm at 420 nm; ρ ∝ I^(1/3); an override wins; TOML files without the override field parse |
| `test_lpa_fel_invalid_sigma_rejected` | σ outside (0, 1] is an error |
| `test_pulse_metadata_live_through_trait` | 5 µJ × 1 kHz → 5 mW |
| `test_lpa_fel_machine_derivation` | K = 1.6724, ρ = 5.32 × 10⁻³, L_g = 0.173 m against scipy fixtures; σ_δ/ρ > 1.8 and Λ > 40 at 1 % spread, Λ < 5 at 0.1 % |
| `test_lpa_fel_resonance_five_percent_rule` | 4 % accepted, 10 % rejected |
| `test_new_presets_toml_roundtrip`, `test_source_kind_toml_roundtrip`, `test_every_family_reports_derived_quantities` | serialization and the derived quantities of every family |
| `test_pierce_parameter_fixture_and_scaling` | ρ against its fixture and scaling laws |
| `test_ming_xie_fixture_and_limits` | σ_δ = ρ gives η_γ = 1/√3 and Λ = 1 |
| `test_fel_estimate_saturation_consistency`, `test_undulator_k_inverse_resonance`, `test_undulator_harmonic_functions_fixture` | the rest of the physics layer |
| `test_from_source_pulls_dose_jitter`, `test_multi_pulse_jitter_averages_down` | the jitter in the stochastic module |
| CLI `test_lpa_fel_source_type_accepted`, `test_toml_lpa_fel_parsing`, `test_lpa_fel_undulator_resonance_rule`, `test_every_example_config_validates` | the keys above and the example |
| Python `TestLpaFel` | the bindings (`tests/python/test_sources_physics.py`) |

</details>

<details markdown="1">
<summary>Changes</summary>

**Bandwidth follows the beam.** Earlier versions stored an independent 25 pm (Δλ/λ = 10⁻³) for the 25 nm preset, ten times narrower than the 2ρλ ≈ 266 pm of its own beam, and 420 pm for the 420 nm preset (2ρλ ≈ 10.4 nm). Both presets now use the derived value. The fields `undulator`, `electron_beam` and `bandwidth_override_pm` are `#[serde(default)]`, so older configs parse unchanged. Dated entries live in the audit log of the [capability matrix](../capability-matrix.md#audit-log).

</details>

## See also

- **Sources:** [XFEL](xfel.md), the linac-scale counterpart, with the Ming Xie coefficients; [Synchrotron](synchrotron.md), the derived-wavelength undulator model; [Betatron](betatron.md), the same accelerator driving a plasma wiggler; [all source families](index.md) for the trait contract, the coherence-to-σ heuristic and the throughput model
- **Outlook:** [Accelerator light sources](../future/accelerator-light-sources.md)
- **Setup:** [TOML configuration](../configuration.md), [`sim_lpa_fel.toml`](../../examples/sim_lpa_fel.toml)

## References

1. F. Kohrell et al., "Over 8 hours of continuous operation of a free-electron laser driven by a laser-plasma accelerator," *Phys. Rev. Accel. Beams* **29**, 041301 (2026), doi:10.1103/z2d3-bhyt: 100 MeV, 1 Hz, SASE at 420 nm.
2. LPA-FEL lasing at 27 nm: Wang et al., *Nature* **595**, 516 (2021); seeded at 269 nm: *Nat. Photon.* **17**, 150 (2023); gain > 1000 at 420 nm: *Phys. Rev. Lett.* **135**, 055001 (2025).
3. E. Esarey, C. B. Schroeder, W. P. Leemans, "Physics of laser-driven plasma-based electron accelerators," *Rev. Mod. Phys.* **81**, 1229 (2009).
4. Z. Huang, K.-J. Kim, "Review of x-ray free-electron laser theory," *Phys. Rev. ST Accel. Beams* **10**, 034801 (2007).
5. M. Xie, "Design optimization for an X-ray free electron laser driven by SLAC linac," *Proc. PAC'95*: the 3D gain-length fit.

**Where next:** ← [XFEL](xfel.md) · [SSMB](ssmb.md) → · [Sources](index.md) · [Accelerator light sources](../future/accelerator-light-sources.md)
