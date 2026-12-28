---
description: "The high-harmonic-generation source: exact comb spacing, cutoff law, Keldysh parameter and critical ionization; harmonic power from an assumed driver times an order-of-magnitude efficiency, checked against measured records."
---

# High-harmonic generation

**Status:** ✅ Implemented (🔶 harmonic intensities) — the harmonic comb, cutoff law and ionization physics are exact; harmonic power is an assumed driver times an order-of-magnitude efficiency: the neon preset derives 0.90 µW at 13.5 nm at the source, against about 1 µW measured · [matrix](../capability-matrix.md#light-sources)

<p class="huv-lead">High-harmonic generation is the leading table-top route to coherent EUV: a femtosecond laser focused into a noble-gas jet emits odd harmonics of its frequency. The neon preset derives 0.90 µW in the harmonic at the source at 13.5 nm. Its comb is far wider than the narrow-band shortcut can handle; the per-wavelength path images every harmonic exactly. Use it for actinic-metrology budgets, not for wafer exposure: both presets give less than a nanojoule per pulse.</p>

<div class="huv-physics" markdown>

<figure markdown="span">

![Two lanes to coherent-core pupils: a femtosecond driver in a Ne or Ar jet drives the three-step process that emits an odd-harmonic comb up to Ip plus 3.17 Up; a capillary discharge or picosecond laser pumps a plasma column that lases by amplified spontaneous emission on a fixed atomic line.](../assets/images/diagrams/sources-cluster-tabletop-light.svg#gh-light-mode-only)
![Two lanes to coherent-core pupils: a femtosecond driver in a Ne or Ar jet drives the three-step process that emits an odd-harmonic comb up to Ip plus 3.17 Up; a capillary discharge or picosecond laser pumps a plasma column that lases by amplified spontaneous emission on a fixed atomic line.](../assets/images/diagrams/sources-cluster-tabletop-dark.svg#gh-dark-mode-only)

<figcaption><strong>A harmonic comb and a lasing ion line: two table-top routes to coherent light.</strong> The gas jet gives a comb, of which a monochromator passes one harmonic; the plasma column gives one line, fixed by the ion. The model's wavelengths are exact, its powers are not: the harmonic yield is an order-of-magnitude estimate and the laser's pulse energy an input. <em>Schematic, not to scale.</em></figcaption>
</figure>

<!-- huv-table: stack -->

| What is modelled | Grade | Dominant approximation | Details |
|---|---|---|---|
| High-harmonic generation | ✅ Implemented (🔶 harmonic intensities) | positions, cutoff, Keldysh and η_cr exact; power = assumed driver × an order-of-magnitude efficiency (λ⁻⁵·⁵ scaling, ±1 decade) | [Key equations](#key-equations) |
| Illumination pupil fills | ✅ Implemented | the graded `CoherentGaussian` fill from the σ_core/√ζ bridge | [What the model does](#what-the-model-does) |
| Dose-limited wafer throughput | 🔶 Simplified | 0.90 µW through the EUV-like optics train: ≈ 2.6 × 10⁻⁶ wafers per hour | [Throughput](index.md#dose-limited-throughput) |

</div>

<div class="huv-glance" markdown>

| Property | Value |
|---|---|
| Wavelength | 13.56 nm = 800 nm / 59 (Ne preset); 29.63 nm = 800 / 27 (Ar preset); every odd harmonic below the cutoff |
| Band / class | table-top coherent EUV: one monochromatized harmonic (15–30 pm); full-comb mode is spectral bookkeeping |
| Coherence → pupil | coherent Gaussian σ ≈ 0.05 from ζ = 0.9 through σ_core/√ζ |
| Power | in the harmonic at the source: 0.90 µW (0.8995) from an assumed 20 W driver (Ne), 30 µW from 3 W (Ar); never the milliwatt class, which exists only at 21.7–26.5 eV |
| Presets | `hhg_ne_13nm5()`, `hhg_ar_30nm()`; `hhg(...)` for your own gas, intensity, harmonic and driver |
| Compare with | [Soft X-ray laser](soft-xray-laser.md) · [Synchrotron](synchrotron.md) · [XFEL](xfel.md) |

**Same thing elsewhere:** Python `SourceConfig.hhg_ne_13nm5()` · TOML `[source] type = "hhg"` · CLI `highuvlith sources --family hhg` · GUI Source panel

</div>

<details markdown="1">
<summary>Flowchart — how the light is made</summary>

```mermaid
flowchart TD
    A["fs driver pulse<br/><i>800 nm, ~10¹⁴ W/cm²<br/>Keldysh γ_K < 1</i>"] --> B["Step 1: tunnel ionization<br/><i>field suppresses the<br/>Coulomb barrier near<br/>each field crest</i>"]
    B --> C["Step 2: acceleration<br/><i>free electron quivers<br/>in the laser field,<br/>gains up to 3.17 U_p</i>"]
    C --> D["Step 3: recombination<br/><i>electron returns to the<br/>parent ion, emits one<br/>photon of I_p + KE</i>"]
    D --> E["Attosecond burst<br/>every half-cycle"]
    E --> F["Odd-harmonic comb<br/><i>spacing 2ħω, cutoff<br/>E_max = I_p + 3.17 U_p</i>"]
    F --> G["Macroscopic build-up<br/><i>phase matching needs<br/>ionization < η_cr;<br/>absorption-limited yield η_q</i>"]
```

</details>

## Key equations

**Cutoff.** In the semiclassical three-step model [1] the ponderomotive energy U_p sets the maximum return energy of the electron. The tunnelling picture applies when the Keldysh parameter is below one:

```math
\begin{aligned}
U_p\,[\mathrm{eV}] &= 9.33\times10^{-14}\; I\,[\mathrm{W/cm^2}]\; \lambda^2\,[\mathrm{\mu m^2}] \\[.7em]
E_{\max} &= I_p + 3.17\,U_p, \qquad \gamma_K = \sqrt{\frac{I_p}{2\,U_p}} < 1
\end{aligned}
```

**Comb.** The process repeats every half-cycle with alternating sign, so the spectrum is a comb of odd harmonics spaced by two driver photons:

```math
\Delta E = 2\hbar\omega_{\mathrm{driver}}, \qquad \lambda_q = \frac{\lambda_{\mathrm{driver}}}{q}, \quad q = 1, 3, 5, \dots
```

Harmonics between I_p and ~0.9 E_max form a flat plateau. The last ~10 % roll off steeply, with the envelope $g = \exp[-(E - 0.9E_\mathrm{max})/(0.05E_\mathrm{max})]$.

**Phase matching.** Neutral-gas and free-electron dispersion cancel at the critical ionization fraction η_cr. Above it no pressure restores phase matching, so the phase-matched cutoff lies below the single-atom one. The model reports η_cr; it does not compute ionization dynamics:

```math
\eta_{cr} = \frac{\Delta n}{\Delta n + N_\text{atm}\,r_e\,\lambda_L^2/(2\pi)}
```

**Power.** The absolute yield has no closed form, so the model uses an explicitly labelled order-of-magnitude estimate. It takes an assumed absorption-limited plateau efficiency per gas at 800 nm, the single-atom driver-wavelength scaling (measured exponents 5–6.5, midpoint used: a 1030 nm driver pays 0.249) and the cutoff envelope, and multiplies them by an assumed driver average power:

```math
\eta_q = \eta_\text{gas}(800\ \text{nm})\,\left(\frac{\lambda_L}{800\ \text{nm}}\right)^{-5.5} g\!\left(\frac{E_q}{E_{\max}}\right), \qquad P_q = P_\text{driver}\,\eta_q
```

The driver is 5 W for `hhg()` and the CLI default, 3 W for the Ar preset and 20 W for the Ne preset. A measured `conversion_efficiency` can replace the estimate.

<details markdown="1">
<summary>Full formulas — gas data and the preset arithmetic</summary>

| Gas | I_p (eV) | n − 1 at STP | η_cr at 800 nm | η_cr at 1030 nm | Assumed plateau CE (800 nm) | Typical use |
|---|---|---|---|---|---|---|
| Helium | 24.587 | 3.5 × 10⁻⁵ | 0.45 % | 0.27 % | 1 × 10⁻⁸ | highest cutoff, lowest yield |
| Neon | 21.565 | 6.7 × 10⁻⁵ | 0.86 % | 0.52 % | 1 × 10⁻⁷ | 13.5 nm band at ≳ 4 × 10¹⁴ W/cm² |
| Argon | 15.760 | 2.81 × 10⁻⁴ | 3.5 % | 2.2 % | 1 × 10⁻⁵ | workhorse 30–50 nm, best yield/effort |
| Krypton | 14.000 | 4.27 × 10⁻⁴ | 5.2 % | 3.2 % | 2 × 10⁻⁵ | longer-wavelength XUV |
| Xenon | 12.130 | 7.02 × 10⁻⁴ | 8.3 % | 5.2 % | 3 × 10⁻⁵ | highest single-atom yield, lowest cutoff |

Ionization potentials are NIST values. The refractivities are the visible values at 0 °C and 1 atm (within ~1–2 % at 800–1030 nm). The plateau efficiencies are the model's assumptions (`HhgGas` in [`hhg.rs`](../../crates/highuvlith-core/src/source_models/hhg.rs)).

| Step | Ar preset | Ne preset |
|---|---|---|
| Gas, intensity | Ar, 2 × 10¹⁴ W/cm² | Ne, 4 × 10¹⁴ W/cm² |
| Driver | 3 W at 100 kHz | 20 W at 10 kHz |
| Ponderomotive energy U_p | 11.94 eV | 23.88 eV |
| Cutoff E_max | 53.6 eV | 97.3 eV |
| Harmonic | q = 27, 41.8 eV, on the plateau | q = 59, 91.4 eV, in the roll-off (envelope 0.45) |
| Keldysh γ_K | 0.812 | 0.672 |
| Efficiency η_q | 1 × 10⁻⁵ | ≈ 4.5 × 10⁻⁸ |
| Harmonic power | 30 µW, 0.3 nJ per pulse | 0.90 µW (0.8995 µW), 90 pJ per pulse |
| Measured | the record curve at 41.8 eV is 56 µW: 0.54 of it | between 0.43 µW and ~1 µW |
| Driver power for 250 W | 25 MW | ≈ 5.6 GW |

At 2 × 10¹⁴ W/cm² the neon cutoff is 59.4 eV, and the guard rejects q = 59.

</details>

## Real machines

The driver is an intense femtosecond laser (800 nm Ti:Sapphire or 1030 nm Yb), and the harmonics reach into the EUV and the soft-X-ray plateau. The flux is low, so HHG's lithographic relevance is actinic metrology: mask inspection, pellicle and resist characterization, and coherent diffractive imaging at exactly 13.5 nm from a source that fits on an optical table. The comb also makes `HhgSource` the stress test for the polychromatic imaging boundary.

Measured and reported single harmonics; the milliwatt class exists only at 21.7–26.5 eV, with fibre-laser drivers:

<!-- huv-table: stack -->

| Photon energy | Output | System | Provenance | Reference |
|---|---|---|---|---|
| 21.7 eV (57.1 nm) | 0.83 mW | high-rep-rate fibre laser | measured | Klas et al. 2016 [4] |
| 26.5 eV (46.8 nm) | 12.9 mW | high-rep-rate fibre laser | measured | Klas et al. 2021 [4] |
| 30 eV (41.3 nm) | 3 × 10¹³ photons/s ≈ 0.14 mW | high-rep-rate fibre laser | measured | Hädrich et al. 2014 [4] |
| 13.5 nm, 59th harmonic | ~1 µW | ~800 nm class, University of Hyogo / RIKEN | reported | EUVL workshop 2012 [5] |
| 92 eV (13.48 nm) | 2.9 × 10¹⁰ photons/s ≈ 0.43 µW | KMLabs / JILA | reported | EUVL workshop 2017 [5] |
| 13.5 nm | ~60 nW | — | reported | Drs et al. 2024 [5] |

<figure markdown="span">

![Log-scale HHG average power versus photon energy: the engine's record curve steps from 12.9 mW below 26.5 eV to 0.14 mW at 30 eV and is interpolated down to 1 microwatt at 92 eV, with six cited measurements, the two presets below the curve and a 50 W-driver projection nine times above it.](../assets/images/sim/sources-hhg-record-curve-light.png#gh-light-mode-only)
![Log-scale HHG average power versus photon energy: the engine's record curve steps from 12.9 mW below 26.5 eV to 0.14 mW at 30 eV and is interpolated down to 1 microwatt at 92 eV, with six cited measurements, the two presets below the curve and a 50 W-driver projection nine times above it.](../assets/images/sim/sources-hhg-record-curve-dark.png#gh-dark-mode-only)

<figcaption><strong>Both presets sit below what HHG has delivered.</strong> The engine's record curve rests on three of these measurements. Between 30 and 92 eV it is an interpolation and above 92 eV it ends, so a power derived there has no anchor. The presets multiply an assumed driver, 3 W for argon and 20 W for neon, by an efficiency known to an order of magnitude. <em>Model: High-harmonic generation ✅ (🔶 harmonic intensities: the conversion efficiency is an order-of-magnitude estimate).</em></figcaption>
</figure>

<figure markdown="span">

![The neon 13.56 nm and argon 29.6 nm HHG presets on a log power axis: an assumed driver power times an order-of-magnitude conversion efficiency gives 0.90 µW and 30 µW, each below the record curve at its photon energy and far below the 250 W to 1 kW band.](../assets/images/sim/sources-power-chain-hhg-light.png#gh-light-mode-only)
![The neon 13.56 nm and argon 29.6 nm HHG presets on a log power axis: an assumed driver power times an order-of-magnitude conversion efficiency gives 0.90 µW and 30 µW, each below the record curve at its photon energy and far below the 250 W to 1 kW band.](../assets/images/sim/sources-power-chain-hhg-dark.png#gh-dark-mode-only)

<figcaption><strong>An assumed driver, an order-of-magnitude efficiency, a record curve beside it.</strong> The harmonic power is driver power × conversion efficiency (±1 decade); the diamond is the engine's record curve at that photon energy, interpolated between measured records at 30 and 92 eV; both presets stay below it. The band marks what a production source delivers at intermediate focus, more than eight decades above the neon preset. <em>Model: High-harmonic generation ✅ (🔶 harmonic intensities).</em></figcaption>
</figure>

## What the model does

<figure markdown="span">

![Two odd-harmonic combs on a photon-energy axis: argon from an 800 nm driver spans harmonics 11 to 33 (cutoff 53.6 eV) and neon spans 15 to 61 (cutoff 97.3 eV); each comb sits on a flat plateau that rolls off below the cutoff, with the 25 to 35 nm passband and the selected harmonics 27 and 59 marked.](../assets/images/sim/sources-hhg-comb-spectrum-light.png#gh-light-mode-only)
![Two odd-harmonic combs on a photon-energy axis: argon from an 800 nm driver spans harmonics 11 to 33 (cutoff 53.6 eV) and neon spans 15 to 61 (cutoff 97.3 eV); each comb sits on a flat plateau that rolls off below the cutoff, with the 25 to 35 nm passband and the selected harmonics 27 and 59 marked.](../assets/images/sim/sources-hhg-comb-spectrum-dark.png#gh-dark-mode-only)

<figcaption><strong>The comb the engine samples: odd harmonics flat on the plateau, rolling off near the cutoff.</strong> Both presets are drawn in full-comb mode with their 800 nm driver; the thin line is the envelope that sets the heights. The passband in (a) keeps harmonics 23 to 31. The two bright lines are the single harmonics that the presets select with a monochromator. <em>Model: High-harmonic generation ✅ (🔶 harmonic intensities: line positions and the cutoff are exact, the relative intensities are an empirical envelope).</em></figcaption>
</figure>

[`HhgSource`](../../crates/highuvlith-core/src/source_models/hhg.rs) stores the driver (wavelength, peak intensity, average power), the gas, an optional monochromator `HarmonicSelection { harmonic, bandwidth_pm }`, the pulse metadata and a pupil.

- **Cutoff guard:** `HhgSource::new` computes E_max through [`physics::hhg_cutoff_ev`](../../crates/highuvlith-core/src/source_models/physics.rs) and returns an error for a harmonic beyond it, an even one or zero. Every construction path goes through it: Rust, the Python factory and the CLI's TOML.
- **Wavelength:** `wavelength_nm()` is λ_driver/q with the monochromator, and the median comb line in full-comb mode.
- **Spectrum:** `spectral_weights()` is a Gaussian of the post-monochromator bandwidth. In full-comb mode it is `comb_lines()`: every odd harmonic above I_p up to the cutoff, restricted to `comb_passband_nm`, a flat plateau with the roll-off and 1 % linewidth per line.
- **Power:** with `driver_average_power_w` set, as every constructor does, P_q = P_driver η_q is derived and `pulse_energy_j()` is P_q/f_rep, so changing the repetition rate changes the pulse energy, not the power. With `None` the stored `pulse_energy_nj` × `rep_rate_hz` is used and the implied driver power is reported.
- **Pupil:** a coherence of 0.9 maps to a tight `CoherentGaussian` fill via `sigma_from_coherence`. The pupil then spans many grid frequencies, and the engine's memory guard (`PupilSamplingTooDense`, see the [pipeline](../pipeline.md)) rejects a configuration whose factorized TCC would exceed ~1 GiB. Coarsen the grid, shrink the field or reduce `source_points_per_axis`.
- **Not modelled:** HHG's strong intensity noise (`shot_to_shot_rms()` stays 0), ionization dynamics, focusing geometry, pressure.

> **One harmonic is the honest default.** Full-comb results are bookkeeping unless imaged per wavelength. A pm-scale single harmonic is handled correctly by the narrow-band path (`compute_polychromatic`, CLI `[imaging] spectrum = "narrow_band"`). Full-comb mode spans tens of nm: the Ar preset's comb has 12 lines from 72.7 to 24.2 nm. Through the monochromatic default or the narrow-band path its results are weights, bandwidth span and photon accounting, not honest aerial images.
>
> The exact per-wavelength path (`SimulationEngine.compute_multiwavelength()`, CLI `spectrum = "per_wavelength"`) rebuilds the kernels at every spectral sample and turns a comb into an incoherent sum of per-harmonic images. For that, set `spectral_samples = 1` (one TCC per harmonic) and `comb_passband_nm` to the band the optics actually pass; `[25.0, 35.0]` keeps the Ar harmonics 23–31.

<figure markdown="span">

![Contrast versus pitch near the resolution limit for a three-harmonic HHG comb: the exact per-wavelength curve lies between the single-harmonic curves, while the narrow-band approximation is identical to the centre harmonic alone.](../assets/images/sim/imaging-hhg-comb-light.png#gh-light-mode-only)
![Contrast versus pitch near the resolution limit for a three-harmonic HHG comb: the exact per-wavelength curve lies between the single-harmonic curves, while the narrow-band approximation is identical to the centre harmonic alone.](../assets/images/sim/imaging-hhg-comb-dark.png#gh-dark-mode-only)

<figcaption><strong>The exact path images every harmonic; the narrow-band path only the centre one.</strong> Neon HHG (800 nm driver) filtered to 12.8–14.4 nm keeps harmonics 57, 59 and 61 (grey: each alone). Through reflective EUV optics (NA 0.33, unobscured, σ ≈ 0.05, no flare) the narrow-band path equals q 59 alone; the exact comb lies between the single-harmonic curves. <em>Model: broadband imaging (<code>compute_multiwavelength</code>) ✅ · narrow-band polychromatic (<code>compute_polychromatic</code>) 🔶 (valid for Δλ/λ ≪ 1) · high-harmonic generation ✅ (🔶 power: comb and cutoff exact, driver power assumed).</em></figcaption>
</figure>

The stored fields, and what consumes each one:

<!-- huv-table: fields -->

| Field | Used by | Status |
|---|---|---|
| `driver_wavelength_nm`, `gas`, `driver_intensity_w_cm2` | λ_q, U_p and the cutoff guard, comb positions, Keldysh, η_cr, the λ⁻⁵·⁵ scaling, the efficiency anchor | live |
| `monochromator.harmonic`, `monochromator.bandwidth_pm`, `comb_passband_nm` | `wavelength_nm()`; `bandwidth_pm()` → spectral weights → chromatic focus loop; the comb filter | live |
| `driver_average_power_w`, `conversion_efficiency` | derived harmonic power → `average_power_w()`, `pulse_energy_j()`; the override replaces the estimate | live |
| `pulse_energy_nj`, `rep_rate_hz` | `pulse_energy_j()` × rate only when the driver power is `None`; derived pulse energy | live (fallback) |
| `transverse_coherence_fraction`, `spectral_samples`, `illumination` | pupil σ at construction; samples per line; `intensity_at()` | live |
| intensity noise → dose jitter; phase-matched cutoff from ionization dynamics | only η_cr is reported | planned |

## Derived quantities

`derived_quantities()` reports these values for the two presets; `highuvlith simulate` prints them, and `derived_quantity(name)` reads one in Python.

<!-- huv-table: stack -->

| Name | Ar preset | Ne preset | Unit | Meaning |
|---|---|---|---|---|
| `cutoff_energy` | 53.62 | 97.28 | eV | single-atom I_p + 3.17 U_p |
| `keldysh_parameter` | 0.812 | 0.672 | — | √(I_p / 2U_p) |
| `critical_ionization` | 0.0352 | 0.00861 | — | phase-matching limit η_cr |
| `conversion_efficiency` | 1 × 10⁻⁵ | 4.5 × 10⁻⁸ | — | estimate (or the override), ±1 decade |
| `derived_harmonic_power` | 3.0 × 10⁻⁵ | 9.0 × 10⁻⁷ | W | P_driver × η_q (= `average_power`) |
| `driver_power_for_hvm` | 2.5 × 10⁷ | 5.6 × 10⁹ | W | 250 W / η_q |
| `power_vs_measured_record` | 0.54 | 0.86 | — | average power / record; > 1 is labelled a projection |

<details markdown="1">
<summary>The other 7 derived quantities</summary>

<!-- huv-table: stack -->

| Name | Ar preset | Ne preset | Unit | Meaning |
|---|---|---|---|---|
| `photon_energy` | 41.84 | 91.44 | eV | energy of the selected harmonic |
| `ponderomotive_energy` | 11.94 | 23.88 | eV | U_p |
| `wavelength_scaling_factor` | 1 | 1 | — | the λ⁻⁵·⁵ factor for the 800 nm driver |
| `measured_power_record` | 5.57 × 10⁻⁵ | 1.05 × 10⁻⁶ | W | the record curve at the photon energy |
| `hvm_power_ratio` | 1.2 × 10⁻⁷ | 3.6 × 10⁻⁹ | — | average power / 250 W at IF |
| `comb_line_count` | 12 | — | — | lines of the full comb; 5 in the 25–35 nm passband |
| `implied_driver_power` | — | — | W | reported only without a driver power |

</details>

## Use it in Python

`hhg()` raises `ValueError` for an even harmonic or one beyond the cutoff, and a driver power derives the harmonic power. The factories are in [`py_config.rs`](../../crates/highuvlith-py/src/py_config.rs).

<!-- verify-example -->
```python
from highuvlith import SourceConfig

src = SourceConfig.hhg_ne_13nm5()  # neon, harmonic 59 -> 13.56 nm
for name in ("keldysh_parameter", "critical_ionization",
             "driver_power_for_hvm", "power_vs_measured_record"):
    print(f"{name} {src.derived_quantity(name):.3g}")
print(f"{src.average_power_w:.3g} W from an assumed 20 W driver")

# A 50 W driver x 1e-5 = 0.5 mW, above the record at this photon energy: a projection
ar = SourceConfig.hhg(
    driver_wavelength_nm=800.0, gas="argon", driver_intensity_w_cm2=2e14,
    harmonic=27, monochromator_bandwidth_pm=30.0, driver_average_power_w=50.0,
)
print(f"{ar.wavelength_nm:.3g} nm, {ar.average_power_w:.3g} W, "
      f"{ar.derived_quantity('power_vs_measured_record'):.3g} x the record")
```

???+ success "Output"

    ```text
    keldysh_parameter 0.672
    critical_ionization 0.00861
    driver_power_for_hvm 5.56e+09
    power_vs_measured_record 0.86
    9e-07 W from an assumed 20 W driver
    29.6 nm, 0.0005 W, 8.97 x the record
    ```

## TOML keys

`highuvlith simulate --config examples/sim_hhg.toml` prints the derived quantities in a "Derived source physics" block. The complete config is [`sim_hhg.toml`](../../examples/sim_hhg.toml), and the field names come from [`config.rs`](../../crates/highuvlith-cli/src/config.rs).

<!-- huv-table: fields -->

| Key | Default | Unit | Meaning |
|---|---|---|---|
| `type` | — | — | `"hhg"` |
| `gas` | `"neon"` | — | `helium`/`he`, `neon`/`ne`, `argon`/`ar`, `krypton`/`kr`, `xenon`/`xe` |
| `driver_wavelength_nm` | 800 | nm | wavelength of the driver laser |
| `driver_intensity_w_cm2` | 4e14 | W/cm² | peak intensity in the gas |
| `harmonic` | 59 | — | odd and inside the cutoff; not with `full_comb` |
| `monochromator_bandwidth_pm` | 15 | pm | bandwidth of the selected harmonic; not with `full_comb` |
| `full_comb` | false | — | images the whole comb; bookkeeping unless imaged per wavelength |
| `comb_passband_nm` | none | nm | `[min_nm, max_nm]`, filters the comb; only with `full_comb` |
| `driver_average_power_w` | 5 | W | assumed; derives the harmonic power as driver × efficiency |
| `conversion_efficiency` | estimate | — | a measured value in (0, 1] replaces the gas and wavelength estimate |
| `pulse_energy_nj` | derived | nJ | used as stored; not with a driver power |
| `rep_rate_hz` | 10000 | Hz | pulses per second |
| `pulse_duration_fs` | 20 | fs | pulse duration |
| `wavelength_nm` | derived | nm | a cross-check within 1 %; adjacent harmonics are only 2/q apart |
| `spectral_samples` | 5 | — | samples per line |

<details markdown="1">
<summary>Validation — 20 tests</summary>

The first twelve tests are in [`hhg.rs`](../../crates/highuvlith-core/src/source_models/hhg.rs), the next two in [`physics.rs`](../../crates/highuvlith-core/src/source_models/physics.rs).

<!-- huv-table: fields -->

| Test | What it pins |
|---|---|
| `test_comb_spacing_is_two_driver_photons` | the comb spacing 2ħω |
| `test_cutoff_rejection` | Ar at 2 × 10¹⁴ W/cm² rejects q = 59, Ne at 4 × 10¹⁴ accepts it |
| `test_even_harmonic_rejected` | even harmonics are errors |
| `test_preset_wavelengths` | the wavelengths of the two presets |
| `test_weights_sum_to_one_in_both_modes` | the spectral weights, with and without the monochromator |
| `test_plateau_starts_above_ionization_potential` | no comb line below I_p |
| `test_comb_passband_filter` | 25–35 nm keeps q = 23–31 |
| `test_pulse_metadata_live` | 30 µW for Ar; Ne between the 0.43 µW and 1 µW records |
| `test_power_anchored_to_measured_records` | presets and defaults ≤ the record; no default 800 nm configuration reaches 0.2 mW below 45 nm; a 50 W Ar driver is flagged |
| `test_keldysh_and_critical_ionization` | 0.812 and 0.672; η_cr 3.5 % for Ar |
| `test_efficiency_estimate_and_scaling` | 0.2491 at 1030 nm; the roll-off for Ne q = 59 |
| `test_derived_power_from_driver` | P_q = P_driver η_q |
| `test_ponderomotive_and_cutoff_fixture` | U_p = 11.94 eV and the cutoff 53.6 eV for Ar |
| `test_hhg_critical_ionization_and_keldysh` | independent scipy values |
| CLI `test_hhg_cutoff_violation_rejected_from_config` | the guard on a TOML file |
| CLI `test_toml_hhg_parsing`, `test_hhg_driver_power_and_passband` | the keys above |
| CLI `test_every_example_config_validates` | the example TOML |
| Python `TestHhgSource`, `TestHhg` | phase matching and efficiency, the derived power, the anchored defaults and the comb passband through the bindings (`tests/python/test_sources.py`, `test_sources_physics.py`) |

</details>

<details markdown="1">
<summary>Changes</summary>

**Power is derived, not stored.** Earlier versions stored flat values: 1 mW for every `HhgSource::new` configuration, then 1 µW (Ne preset 1 µW, Ar preset 0.1 mW). Every constructor now sets an assumed driver power and derives P_q = P_driver η_q, writing the value into `pulse_energy_nj` for reference. The GUI shows the Ne preset's derived power as 0.8995 µW, the 0.90 µW quoted here. Dated entries live in the audit log of the [capability matrix](../capability-matrix.md#audit-log).

</details>

## See also

- **Sources:** [Soft X-ray laser](soft-xray-laser.md), the other table-top coherent EUV source; [Synchrotron](synchrotron.md); [all source families](index.md) for the trait contract, the coherence-to-σ heuristic and the throughput model
- **Imaging:** [Spectral imaging](../pipeline.md#spectral-imaging) in the pipeline
- **Outlook:** [Quantum and exotic lithography](../future/quantum-and-exotic.md), [Alternatives to projection](../future/alternative-patterning.md)
- **Setup:** [TOML configuration](../configuration.md), [`sim_hhg.toml`](../../examples/sim_hhg.toml)

## References

1. The three-step model: P. B. Corkum, *Phys. Rev. Lett.* **71**, 1994 (1993); J. L. Krause, K. J. Schafer, K. C. Kulander, *Phys. Rev. Lett.* **68**, 3535 (1992); M. Lewenstein et al., *Phys. Rev. A* **49**, 2117 (1994).
2. Phase matching and macroscopic power scaling: A. Rundquist et al., "Phase-matched generation of coherent soft X-rays," *Science* **280**, 1412 (1998); C. M. Heyl et al., *J. Phys. B* **50**, 013001 (2017).
3. D. Gardner et al., "Subwavelength coherent imaging of periodic samples using a 13.5 nm tabletop high-harmonic light source," *Nat. Photon.* **11**, 259 (2017): full spatial coherence at 13.5 nm shown by CDI.
4. R. Klas et al., *Optica* **3**, 1167 (2016) and *PhotoniX* **2**, 4 (2021), doi:10.1186/s43074-021-00028-y; S. Hädrich et al., *Nat. Photonics* **8**, 779 (2014), doi:10.1038/nphoton.2014.214.
5. Measured 13.5 nm HHG: ~1 µW, 59th harmonic (University of Hyogo / RIKEN), [2012 EUVL workshop](https://euvlitho.com/2012/P33.pdf); 0.43 µW at 92 eV (Kapteyn, Murnane et al., KMLabs / JILA), [2017 EUVL workshop](https://euvlitho.com/2017/P4.pdf); ~60 nW (Drs et al., 2024).
6. Ionization potentials: [NIST Atomic Spectra Database](https://www.nist.gov/pml/atomic-spectra-database).

**Where next:** ← [Smith–Purcell](smith-purcell.md) · [Soft X-ray laser](soft-xray-laser.md) → · [Sources](index.md) · [Quantum and exotic lithography](../future/quantum-and-exotic.md)
