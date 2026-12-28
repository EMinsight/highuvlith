---
description: "The steady-state microbunching storage-ring source: integer-harmonic check and first-principles coherent power, with the 1 kW design point turned into the bunching factor it requires — undemonstrated at any EUV harmonic."
---

# SSMB

**Status:** 🧪 Theoretical — the integer-harmonic check is live and the coherent power at the radiator is derived, but the 1 kW design point needs a bunching factor of 0.146 (≈ 4 nm microbunches every turn), undemonstrated at any EUV harmonic · [matrix](../capability-matrix.md#light-sources)

<p class="huv-lead">Steady-state microbunching would make a storage ring radiate coherently on every turn, as a free-electron laser does once, by locking a modulation laser to the stored beam. The design point projects 1 kW of coherent EUV power at the radiator, a design value at a different plane from the 250–500 W the tin presets deliver at intermediate focus. <code>SsmbSource</code> derives that power from current, bunching factor and radiator, but never shows the needed bunching is reachable. Use it to see how steeply power depends on bunching, not as a source forecast.</p>

<div class="huv-physics" markdown>

<figure markdown="span">

![A phase-locked laser co-propagates with the electrons through a modulator undulator and imprints an energy modulation; the ring lattice turns it into microbunches at a radiator undulator that emits coherent EUV at a laser harmonic on every turn; inset: microbunches spaced by the laser wavelength.](../assets/images/future/ssmb-concept-light.svg#gh-light-mode-only)
![A phase-locked laser co-propagates with the electrons through a modulator undulator and imprints an energy modulation; the ring lattice turns it into microbunches at a radiator undulator that emits coherent EUV at a laser harmonic on every turn; inset: microbunches spaced by the laser wavelength.](../assets/images/future/ssmb-concept-dark.svg#gh-dark-mode-only)

<figcaption><strong>The SSMB concept.</strong> A phase-locked laser imprints an energy modulation in the modulator, the ring lattice turns it into microbunches at the radiator and re-forms them on every turn, so the beam radiates coherently at a laser harmonic (coherent power ∝ N²|bₙ|²). <em>Schematic, not to scale.</em></figcaption>
</figure>

<!-- huv-table: stack -->

| What is modelled | Grade | Dominant approximation | Details |
|---|---|---|---|
| SSMB storage ring | 🧪 Theoretical | coherent emission of a given b through Kim's central-cone spectral density; b itself is an input, never derived | [Key equations](#key-equations) |
| Machine-parameter physics layer | ✅ Implemented | the coherent undulator power, the microbunch form factor and Q₁(K) from Bessel functions, fixture-tested | [Derived quantities](#derived-quantities) |
| Illumination pupil fills | ✅ Implemented | the graded `CoherentGaussian` fill from the σ_core/√ζ bridge (a bookkeeping heuristic) | [What the model does](#what-the-model-does) |
| Dose-limited wafer throughput | 🔶 Simplified | 1 kW through the EUV-like optics train: ≈ 183 wafers per hour, already overhead-limited (ceiling ≈ 196) | [Throughput](index.md#dose-limited-throughput) |

</div>

<div class="huv-glance" markdown>

| Property | Value |
|---|---|
| Wavelength | 13.5 nm = 1053 nm / 78 (must be an integer harmonic of the modulation laser, ±0.2 %) |
| Band / class | accelerator EUV concept: quasi-CW storage ring, Δλ/λ = 10⁻³ (assumed), no pulse structure |
| Coherence → pupil | coherent Gaussian σ ≈ 0.056 from ζ = 0.8 (projected) through σ_core/√ζ |
| Power | 1 kW coherent power at the radiator, the stored projection, reached only with b = 0.146 (assumed); no collector or IF chain is modelled |
| Presets | `ssmb_euv_13nm5()` (Tsinghua design class), `ssmb(...)` for your own radiator, b or stored power |
| Compare with | [Sn LPP](lpp.md) (the 250 W baseline) · [XFEL](xfel.md) (ERL, another kW-class projection) · [Inverse Compton](inverse-compton.md) |

**Same thing elsewhere:** Python `SourceConfig.ssmb_euv_13nm5()` · TOML `[source] type = "ssmb"` · CLI `highuvlith sources --family ssmb` · GUI Source panel

</div>

<details markdown="1">
<summary>Flowchart — how the light is made</summary>

```mermaid
flowchart TD
    A["Modulation laser<br/><i>1053 nm, phase-locked<br/>to ring revolution</i>"] --> B["Modulator undulator<br/><i>sinusoidal energy<br/>modulation each turn</i>"]
    B --> C["Ring optics<br/><i>energy → density:<br/>microbunches ≪ λ</i>"]
    C --> D["Radiator undulator<br/><i>resonant at 13.5 nm:<br/>λ_u = 2γ²λ/(1 + K²/2)</i>"]
    D --> C
    D --> E["Coherent emission<br/><i>P ∝ N Q₁(K) b² I²<br/>13.5 nm = 1053/78, quasi-CW</i>"]
```

</details>

## Key equations

Storage rings carry amperes of average current but radiate incoherently at short wavelengths, because their bunches are vastly longer than the light. Free-electron lasers radiate coherently (power ∝ N_e²) but throw the beam away after one pass. Steady-state microbunching proposes both at once: a modulation laser phase-locked to the ring imprints and sustains microbunching on the stored beam, so that every turn radiates coherently at a harmonic of the laser. If it worked at scale, kW-class average EUV power would remove the source-power bottleneck, at several times the 250 W of production Sn LPP sources and with high coherence as a bonus.

**The harmonic and the radiator.** The stored beam passes the modulator every revolution, and the lattice converts the energy modulation into density microbunching that is re-formed each turn: the "steady state". Radiation occurs at integer harmonics of the modulation wavelength, and the radiator must be resonant there, which fixes its period from the ring energy and K:

```math
\begin{aligned}
\lambda_r &= \frac{\lambda_\text{mod}}{n}, \qquad \frac{1053\ \text{nm}}{78} = 13.5\ \text{nm} \\[.7em]
\lambda_u &= \frac{2\gamma^2\lambda_r}{1 + K^2/2} = 7.27\ \text{mm} \qquad (400\ \text{MeV},\ \gamma = 783.8,\ K = 1.6)
\end{aligned}
```

**Coherent power.** The field radiated by N_e electrons is the single-electron field times a phase sum, so the energy carries an incoherent term ∝ N_e and a coherent term ∝ N_e²|b|². With Kim's central-cone single-electron spectral density of a planar undulator at its line [4], and I² replaced by ⟨I²⟩ = I_avg·I_pk for a beam with time structure:

```math
\begin{aligned}
P_\text{coh} &= 2\pi^2\,\alpha\,\hbar\,N\,Q_1(K)\,|b|^2\,\frac{I_\text{avg}}{e}\,\frac{I_\text{pk}}{e} \\[.7em]
&\approx 592\ \text{W} \times N\,Q_1(K)\,|b|^2\,I_\text{avg}[\text{A}]\,I_\text{pk}[\text{A}]
\end{aligned}
```

Here Q₁(K) = K²[J₀(ξ) − J₁(ξ)]²/(1 + K²/2) with ξ = K²/(4 + 2K²), and Q₁ = 0.795 at K = 1.6.

**Bunching.** For Gaussian microbunches of rms length σ_z the bunching factor is

```math
b = \exp\!\left[-\tfrac{1}{2}(k\sigma_z)^2\right], \qquad k = \frac{2\pi}{\lambda}
```

Power scales as b², and b depends exponentially on σ_z: shrinking the microbunches from 6.5 nm to 4.2 nm rms raises the power ~200×. With the design-point radiator (1 A DC-like beam, N = 100, K = 1.6):

| b at 13.5 nm | Coherent power | rms microbunch length | Enhancement over spontaneous |
|---|---|---|---|
| 0.01 | 4.7 W | 6.52 nm | 2.8 |
| 0.05 | 118 W | 5.26 nm | 70 |
| 0.073 | 250 W (HVM benchmark) | 4.92 nm | 149 |
| 0.1 | 470 W | 4.61 nm | 281 |
| 0.146 | 1000 W (design projection) | 4.22 nm | 597 |

<figure markdown="span">

![Log-log coherent power versus bunching factor for the SSMB design point: a b-squared line from 47 kW at full bunching, crossing 250 W at b 0.073 and 1 kW at b 0.146 (4.2 nm rms microbunches), above a 1.67 W spontaneous floor, with five points of the line in a table.](../assets/images/sim/sources-ssmb-bunching-light.png#gh-light-mode-only)
![Log-log coherent power versus bunching factor for the SSMB design point: a b-squared line from 47 kW at full bunching, crossing 250 W at b 0.073 and 1 kW at b 0.146 (4.2 nm rms microbunches), above a 1.67 W spontaneous floor, with five points of the line in a table.](../assets/images/sim/sources-ssmb-bunching-dark.png#gh-dark-mode-only)

<figcaption><strong>Every watt of the SSMB projection is a bunching factor nobody has sustained.</strong> The second axis turns b into σ<sub>z</sub>, the rms length of the microbunches. The line is the 400 MeV, 1 A design point with a 100-period radiator chosen by the model. No SSMB experiment has shown bunching at an EUV harmonic; one-turn microbunching was shown at 1064 nm. <em>Model: SSMB storage ring 🧪.</em></figcaption>
</figure>

<details markdown="1">
<summary>Full formulas</summary>

The phase sum is |Σ_j e^{iωt_j}|² = N_e + N_e(N_e − 1)|b(ω)|² with b(ω) = ⟨e^{iωt_j}⟩. For a quasi-CW beam of duration T bunched at ω₀, ∫|b(ω)|² dω = 2π|b|²/T, so the coherent term radiates P = 2π(I/e)²|b|² dW₁/dω with dW₁/dω = παNQ₁(K)ħ [4].

The assumptions are stated in [`physics::coherent_undulator_power_w`](../../crates/highuvlith-core/src/source_models/physics.rs): transversely coherent emission (beam size well below the radiation mode), bunching constant along the radiator, no FEL gain or feedback on the bunching, and the radiator detuned for maximum angle-integrated emission. Exactly on resonance the power is half this value.

Relative to the spontaneous central-cone power παQ₁(I/e)E_ph of the same radiator, the enhancement is P_coh/P_inc = N|b|²(I_pk/e)(λ/c): the electrons in one slippage length Nλ times |b|² (≈ 600 at the design point).

</details>

## Real machines

Two experiments have shown the mechanism, for one turn and at 1064 nm. Steady-state operation, EUV harmonics and kW power all remain to be shown, and no SSMB facility approval has been found (a Xiong'an site discussion is not an approval).

<!-- huv-table: stack -->

| Machine | Ring | Output | Provenance | Reference |
|---|---|---|---|---|
| MLS proof of principle (Tsinghua/PTB, Berlin) | Metrology Light Source; 1064 nm, one-turn imprint | coherent radiation at the modulation wavelength one turn after modulation | demonstrated (mechanism, one turn) | Deng et al. [2] |
| Follow-up mechanism test at the MLS | Metrology Light Source; 1064 nm | one-turn microbunching | demonstrated (mechanism, one turn) | Kruschinski et al. [3] |
| Tsinghua SSMB-EUV design | ≥ 400 MeV, ≥ 1 A | ≥ 1 kW in a 2 % band at 13.5 nm | design | [5]; 2018 EUVL Workshop |
| SLAC SSMB design (Chao et al.) | — | 1.12 kW per tool at 13.7 nm | design | [6] |
| Ratner & Chao sample parameter set | — | 4 kW at 13.5 nm | projection | 2015 EUVL Workshop |

The preset `euv_1kw_13nm5` is a projection in the Tsinghua design class, after Ratner & Chao [1]: 400 MeV and 1 A give 1 kW at 13.5 nm if b ≈ 0.146 is reached. Its radiator (1053 nm, harmonic 78, 100 periods, K = 1.6) is this model's own choice, not a quoted design.

<figure markdown="span">

![The SSMB design point on a log power axis: 47 kW of coherent power at full bunching, times an assumed bunching factor squared, gives the stored 1 kW projection, with the 1.7 W incoherent floor of the same radiator below it.](../assets/images/sim/sources-power-chain-ssmb-light.png#gh-light-mode-only)
![The SSMB design point on a log power axis: 47 kW of coherent power at full bunching, times an assumed bunching factor squared, gives the stored 1 kW projection, with the 1.7 W incoherent floor of the same radiator below it.](../assets/images/sim/sources-power-chain-ssmb-dark.png#gh-dark-mode-only)

<figcaption><strong>1 kW rests on b² = 0.021.</strong> The projection needs a bunching factor b of 0.146 on every turn, which no SSMB experiment has shown at any EUV harmonic: the two tests lasted one turn each, at 1064 nm. Without bunching, the same radiator would give 1.7 W. The powers are at the radiator, the production need at the intermediate focus. <em>Model: SSMB storage ring 🧪.</em></figcaption>
</figure>

## What the model does

`SsmbSource` in [`ssmb.rs`](../../crates/highuvlith-core/src/source_models/ssmb.rs) implements `LithographySource`. It enforces the one hard constraint the concept imposes, that the radiated wavelength is an integer harmonic of the modulation wavelength. It derives the coherent power from current, bunching factor and radiator, so the quadratic sensitivity to the bunching factor is explicit instead of hidden inside a projected number.

- **Harmonic check:** `new(ring_energy_mev, modulation_wavelength_nm, target_wavelength_nm, average_power_w)` rejects any target that is not an integer harmonic within 0.2 % (1053/13.9 = 75.75 is rejected at construction); `harmonic()` returns the integer.
- **Coherent power:** with a radiator attached (`with_radiator(SsmbRadiator { … })`), `average_power_w()` returns the derived `coherent_power_w()`; without one it returns the stored projection. The radiator must have positive currents, periods and K, b in [0, 1], and a peak current of at least the average. `bunching_required(radiator, P)` inverts the formula.
- **Line:** `bandwidth_pm()` is 10⁻³ λ, and `spectral_weights()` samples a Gaussian at 5 points.
- **Time structure:** quasi-CW. `pulse_energy_j()` and `rep_rate_hz()` are `None`, so no shot-to-shot jitter enters the stochastic module: an absence of a model, not a validated stability claim.
- **Pupil:** `transverse_coherence()` reports 0.8 and the pupil is `CoherentGaussian` with σ from `sigma_from_coherence(0.8, 0.05)` ≈ 0.056; the CLI `sigma` key is not consulted.
- **Imaging:** the pipeline reads only the trait surface, so 13.5 nm drives the TCC and photon statistics like any other 13.5 nm source. There is no "SSMB bonus" beyond the narrow band and the coherent pupil.
- **Not modelled:** the microbunching dynamics that would set an achievable b. The model derives what a given b radiates, never that a b is reachable.

The stored fields, and what consumes each one:

<!-- huv-table: fields -->

| Field | Used by | Status |
|---|---|---|
| `ring_energy_mev` | γ → radiator period (derived quantities); not the power formula | live (derived quantities) |
| `modulation_wavelength_nm`, `target_wavelength_nm` | harmonic check at construction; `wavelength_nm()` → imaging, photon energy, microbunch length | live |
| `average_power_w` | `average_power_w()` without a radiator; reference for `bunching_for_projection` | live (fallback) |
| `radiator`: `average_current_a`, `peak_current_a`, `bunching_factor`, `num_periods`, `k` | derived coherent power → `average_power_w()` | live (optional) |
| `rel_bandwidth`, `spectral_samples`, `illumination` | `bandwidth_pm()`, spectral sampling, `intensity_at()` | live |
| `transverse_coherence_fraction` | `transverse_coherence()`; pupil σ at construction | live |
| microbunching dynamics (laser power, lattice, IBS and quantum-excitation limits on σ_z) | — | planned |

## Derived quantities

`derived_quantities()` reports these values for the `euv_1kw_13nm5()` design point; `highuvlith simulate` prints them, and `derived_quantity(name)` reads one in Python.

<!-- huv-table: fields -->

| Name | Value | Unit | Meaning |
|---|---|---|---|
| `harmonic_number` | 78 | — | modulation / target wavelength |
| `radiator_period` | 7.27 | mm | resonant period 2γ²λ/(1 + K²/2) |
| `bunching_factor` | 0.1458 | — | assumed; must be sustained every turn |
| `microbunch_rms_length` | 4.22 | nm | Gaussian σ_z giving this b |
| `coherent_power` | 1000 | W | derived; `average_power_w` |
| `power_at_full_bunching` | 4.70 × 10⁴ | W | coherent power at b = 1; P = this × b² |
| `incoherent_power` | 1.67 | W | spontaneous central-cone power of the same radiator |
| `bunching_for_hvm` | 0.0729 | — | b needed for 250 W |

<details markdown="1">
<summary>The other 8 derived quantities</summary>

<!-- huv-table: fields -->

| Name | Value | Unit | Meaning |
|---|---|---|---|
| `photon_energy` | 91.84 | eV | hc/λ |
| `electron_gamma` | 783.8 | — | Lorentz factor |
| `radiator_length` | 0.727 | m | number of periods × period |
| `coherent_enhancement` | 597 | — | P_coh/P_inc = N\|b\|²(I_pk/e)λ/c |
| `bunching_for_projection` | 0.1458 | — | b needed for the stored projection |
| `projected_power` | 1000 | W | the stored projection |
| `photon_rate` | 6.80 × 10¹⁹ | photons/s | average power / photon energy |
| `hvm_power_ratio` | 4.0 | — | average power / 250 W at IF |

</details>

## Use it in Python

The preset derives its power with b set to what 1 kW requires. `ssmb(bunching_factor=…)` moves the power as b², `ssmb(average_current_a=…, peak_current_a=…)` uses ⟨I²⟩ = I_avg·I_pk, and `ssmb(average_power_w=…)` without radiator fields reports the stored projection. The factories are in [`py_config.rs`](../../crates/highuvlith-py/src/py_config.rs).

<!-- verify-example -->
```python
import highuvlith as huv

src = huv.SourceConfig.ssmb_euv_13nm5()                 # harmonic 78 of 1053 nm
print(f"{src.wavelength_nm} nm, {src.average_power_w:.3g} W")
print(f"b = {src.derived_quantity('bunching_factor'):.3g}, "
      f"microbunches {src.derived_quantity('microbunch_rms_length'):.3g} nm rms")
print(f"{src.wafer_throughput(dose_mj_cm2=30.0)['wafers_per_hour']:.3g} wafers per hour")

weaker = huv.SourceConfig.ssmb(bunching_factor=0.1)     # P scales as b^2
print(f"b = 0.1: {weaker.average_power_w:.3g} W")
```

???+ success "Output"

    ```text
    13.5 nm, 1e+03 W
    b = 0.146, microbunches 4.22 nm rms
    183 wafers per hour
    b = 0.1: 470 W
    ```

## TOML keys

Without radiator keys the power is the stored projection. Any of the five radiator keys derives the coherent power instead; without `bunching_factor`, the b that `average_power_w` needs is used and reported. A complete config is [`sim_ssmb.toml`](../../examples/sim_ssmb.toml), and the field names come from [`config.rs`](../../crates/highuvlith-cli/src/config.rs).

<!-- huv-table: fields -->

| Key | Default | Unit | Meaning |
|---|---|---|---|
| `type` | — | — | `"ssmb"` |
| `ring_energy_mev` | 400 | MeV | electron energy of the ring |
| `modulation_wavelength_nm` | 1053 | nm | the modulation laser |
| `wavelength_nm` | 13.5 | nm | the radiated wavelength: an integer harmonic of the modulation (±0.2 %), or the config is rejected before any simulation runs |
| `average_power_w` | 1000 | W | the stored projection; not with `bunching_factor` |
| `average_current_a` | 1.0 | A | radiator: average ring current |
| `peak_current_a` | the average | A | radiator: peak current |
| `bunching_factor` | derived | — | radiator: bunching factor b at 13.5 nm |
| `radiator_periods` | 100 | — | radiator: periods N |
| `radiator_k` | 1.6 | — | radiator: undulator K |
| `spectral_samples` | 5 | — | samples of the line |

<details markdown="1">
<summary>Validation — 15 tests</summary>

The first six tests are in [`ssmb.rs`](../../crates/highuvlith-core/src/source_models/ssmb.rs), the next three in [`physics.rs`](../../crates/highuvlith-core/src/source_models/physics.rs).

<!-- huv-table: fields -->

| Test | What it pins |
|---|---|
| `test_harmonic_consistency_enforced` | harmonic 78 accepted, 75.75 rejected |
| `test_preset_is_78th_harmonic` | 13.5 nm = 1053 nm / 78 |
| `test_cw_power_passthrough` | derived power 1 kW; `pulse_energy_j()` and `rep_rate_hz()` are `None`; the stored projection without a radiator |
| `test_derived_coherent_power_fixture` | b = 0.14580, σ_z = 4.216 nm, period 7.275 mm; b = 0.1 → 470.4 W (scipy fixtures) |
| `test_radiator_validation`, `test_weights_sum_to_one` | non-physical radiators are errors; the weights sum to 1 |
| `test_coherent_undulator_power_fixture` | 591.77 W per N·Q₁·b²·I², quadratic in b and I |
| `test_microbunch_form_factor_round_trip` | 4.61 nm ↔ b = 0.1 |
| `test_undulator_harmonic_functions_fixture` | Q₁(1.6) = 0.7949 |
| CLI `test_ics_ssmb_entangled_machine_fields` | `bunching_factor = 0.1` → 470.4 W |
| CLI `test_legacy_family_tomls_unchanged_by_new_fields`, `test_every_example_config_validates` | files without radiator keys keep the stored value; the example |
| Python `TestSsmb`, `TestSsmbSource`, and the imaging smoke test at NA 0.33 | the bindings (`tests/python/test_sources_physics.py`, `test_sources.py`) |

</details>

<details markdown="1">
<summary>Changes</summary>

**Derived coherent power.** The preset's `average_power_w` used to be a stored 1000 W projection. It is now derived from the radiator, with b set to the value the projection requires (0.1458), so the number is unchanged but its meaning is explicit. Configs without radiator fields keep the stored value. Dated entries live in the audit log of the [capability matrix](../capability-matrix.md#audit-log).

</details>

## See also

- **Sources:** [Inverse Compton](inverse-compton.md), the other compact-EUV accelerator concept; [Sn LPP](lpp.md), the production baseline SSMB aims to beat; [XFEL](xfel.md), the ERL design point; [all source families](index.md) for the trait contract, the coherence-to-σ heuristic and the throughput model
- **Outlook:** [Accelerator light sources](../future/accelerator-light-sources.md)
- **Setup:** [TOML configuration](../configuration.md), [`sim_ssmb.toml`](../../examples/sim_ssmb.toml)

## References

1. D. F. Ratner and A. W. Chao, "Steady-state microbunching in a storage ring for generating coherent radiation," *Phys. Rev. Lett.* **105**, 154801 (2010).
2. X. Deng et al., "Experimental demonstration of the mechanism of steady-state microbunching," *Nature* **590**, 576 (2021).
3. Kruschinski et al., *Commun. Phys.* **7**, 160 (2024).
4. K.-J. Kim, "Characteristics of synchrotron radiation," X-ray Data Booklet §2.1: central-cone undulator flux used for the single-electron spectral density.
5. Tsinghua SSMB-EUV design, *Acta Phys. Sin.* **71**, 152901.
6. SLAC design, 1.12 kW per tool, IPAC2016 TUXB01, doi:10.18429/JACoW-IPAC2016-TUXB01.

**Where next:** ← [LPA-FEL](lpa-fel.md) · [Inverse Compton](inverse-compton.md) → · [Sources](index.md) · [Accelerator light sources](../future/accelerator-light-sources.md)
