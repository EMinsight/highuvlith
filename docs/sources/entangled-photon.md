---
description: "The entangled-photon (NOON-state) source: imaged classically at the physical wavelength, with the N-photon and ideal NOON models an explicit opt-in and exposure times derived from the pair rate and the disputed ETPA cross-sections."
---

# Entangled photons

**Status:** 🧪 Theoretical — reports the physical wavelength and images classically; N-photon models are an explicit opt-in; no NOON sub-Rayleigh pattern has been recorded in a material; clearing 1 cm² takes ≥ 10¹⁶–10¹⁸ s at the independent absorption bounds · [matrix](../capability-matrix.md#light-sources)

<p class="huv-lead">N entangled photons in a NOON state would write interference fringes at λ/N: two photons at 157.63 nm would print like 78.8 nm light. No entangled sub-Rayleigh pattern has ever been recorded in a material, and the preset carries 2.5 pW of photon power in the entangled beam. <code>EntangledPhotonSource</code> reports the physical wavelength and applies N-photon models only on explicit request. Use it to quantify the flux gap entangled-photon lithography faces, not to plan an exposure.</p>

<div class="huv-physics" markdown>

<figure markdown="span">

![A pump laser drives a chi-2 crystal emitting degenerate photon pairs at 157.63 nm, an interferometer prepares the NOON state, and its N-photon phase would write a fringe of period lambda over 2N sin theta; the N-photon resist is hypothetical. The engine's pupil is a coherent core of sigma 0.05.](../assets/images/diagrams/sources-cluster-quantum-light.svg#gh-light-mode-only)
![A pump laser drives a chi-2 crystal emitting degenerate photon pairs at 157.63 nm, an interferometer prepares the NOON state, and its N-photon phase would write a fringe of period lambda over 2N sin theta; the N-photon resist is hypothetical. The engine's pupil is a coherent core of sigma 0.05.](../assets/images/diagrams/sources-cluster-quantum-dark.svg#gh-dark-mode-only)

<figcaption><strong>The NOON source needs a resist that does not exist.</strong> All N photons take one path or the other together, so their phase runs N times faster than a single photon's, and the fringe would be N times finer if a resist absorbed them as one event. The pipeline images the source classically; the quantum module is an explicit opt-in. <em>Schematic, not to scale.</em></figcaption>
</figure>

<!-- huv-table: stack -->

| What is modelled | Grade | Dominant approximation | Details |
|---|---|---|---|
| Entangled-photon (NOON) source | 🧪 Theoretical | the trait reports the physical λ; exposure times rest on N = 2 cross-sections measured on dyes in the visible/NIR, with p_clear = 0.1 assumed | [Key equations](#key-equations) |
| Quantum lithography (N-photon / N00N) | 🧪 Theoretical | classical N-photon absorption I^N keeps the classical period; the NOON fringe and λ/N image are an idealization with fidelity F | [What the model does](#what-the-model-does) |
| Illumination pupil fills | ✅ Implemented | a fully coherent `CoherentGaussian` fill, σ 0.05 | [What the model does](#what-the-model-does) |
| Dose-limited wafer throughput | 🔶 Simplified | not applicable: `average_power_w()` is `None` and `wafer_throughput()` returns `None` | [Derived quantities](#derived-quantities) |

</div>

<div class="huv-glance" markdown>

| Property | Value |
|---|---|
| Wavelength | 157.63 nm physical, which is what the pipeline images; λ/N = 78.8 nm is the ideal NOON fringe scale, never the trait wavelength |
| Band / class | quantum concept: an N = 2 path-entangled NOON state in a narrow Gaussian line (Δλ/λ = 10⁻⁶), fully coherent |
| Coherence → pupil | coherent Gaussian σ 0.05 (ζ = 1: an interferometric setup) |
| Power | 2.5 pW of photon power in the entangled beam (10⁶ pairs/s × 2 × 7.9 eV); `average_power_w()` is `None`, so no throughput figure |
| Presets | `entangled_noon(wavelength_nm, n, fidelity, pair_rate_hz)` with defaults 157.63, 2, 1.0, 10⁶ |
| Compare with | [VUV excimer](vuv-excimer.md) (the classical F₂ baseline at the same λ) · [HHG](hhg.md) · [Research modules](../research-modules.md) (quantum) · [Heralded ghost lithography](../processes/ghost-lithography.md) (entangled electron–photon pairs: a process, not a source family) |

**Same thing elsewhere:** Python `SourceConfig.entangled_noon(n=2)` · TOML `[source] type = "entangled"` · CLI `highuvlith sources --family entangled` · GUI Source panel

</div>

<details markdown="1">
<summary>Flowchart — how the light is made</summary>

```mermaid
flowchart TD
    A["Pump laser<br/><i>λ_p</i>"] --> B["SPDC crystal (χ⁽²⁾)<br/><i>degenerate pairs at 2λ_p,<br/>~10⁶–10⁷ pairs/s</i>"]
    B --> C["NOON-state preparation<br/><i>interferometer / beamsplitters</i>"]
    C --> D["Interferometric exposure<br/><i>N-photon phase e^{iNφ}</i>"]
    D --> E["N-photon absorbing resist<br/><i>hypothetical: does not exist;<br/>ETPA cross-section disputed</i>"]
```

</details>

## Key equations

**Phase super-resolution.** An N-photon path-entangled NOON state (also written N00N), (|N,0⟩ + |0,N⟩)/√2, accumulates interferometric phase N times faster than classical light: the N-photon amplitude acquires e^{iNφ} where a single photon acquires e^{iφ}. In an interferometer with phase φ it gives p(φ) ∝ 1 + cos(Nφ), so the fringe period shrinks by N, and in the ideal limit [1] so does the printable pitch:

```math
\lambda_\text{eff} = \frac{\lambda}{N}, \qquad
R_\text{quantum} = \frac{0.61\,\lambda}{N\,\mathrm{NA}} \quad \text{vs.} \quad R_\text{classical} = \frac{0.61\,\lambda}{\mathrm{NA}}
```

The classical limit is beaten by N without shortening the physical wavelength. The temptation is obvious: N = 2 at 157.63 nm would print like 78.8 nm light through F₂-compatible optics.

**Two N-photon exposures.** The [quantum module](../research-modules.md) keeps two physically different cases apart:

- Classical N-photon absorption of the classical aerial image, E = I^N (`n_photon_absorption_image`), sharpens lines but keeps the classical period.
- Ideal NOON absorption divides the period by N: `TwoBeamNPhoton` in closed form, and `noon_ideal_image` for general masks, which is the same system at λ/N.

Imperfect entanglement is a fidelity F, the share of the exposure from the ideal NOON component. The remainder is classical N-photon absorption, not linear absorption:

```math
\begin{aligned}
E &= F\,E_\mathrm{NOON} + (1 - F)\,E_\mathrm{cl} && \text{(two beams)} \\[.4em]
E &= F\,I_{\lambda/N} + (1 - F)\,I_\lambda^{\,N} && \text{(general masks)}
\end{aligned}
```

**Exposure time from the pair rate.** Entangled two-photon absorption is linear in the pair flux Φ: each molecule reacts at the rate σ_E Φ. If a fraction p_clear of the molecules must react to clear the resist, the pair fluence and the exposure time for an area A at a pair rate R_pairs are

```math
F_\text{clear} = \frac{p_\text{clear}}{\sigma_E}, \qquad
t = \frac{F_\text{clear}\,A}{R_\text{pairs}}
```

with p_clear = 0.1 (an optimistic, chemically-amplified-like assumption) and a 1 cm² reference area. The independent bounds are upper bounds on σ_E, so the default-scenario fluences and times are lower bounds. The cross-section data come from visible and near-IR experiments on dyes. Nothing exists at 157 nm, and nothing at all for N ≥ 3, where the N = 2 numbers serve as optimistic stand-ins and the two clearing-fluence notes say so.

<figure markdown="span">

![Marks on a log time axis for clearing 1 cm² with entangled pairs under four cross-section scenarios at 10⁶ and 10⁹ pairs/s: 320 years for the largest disputed claim, at least 10¹⁶ s for the independent bound and beyond the age of the Universe for the tightest, against 45 ms classically.](../assets/images/sim/sources-noon-exposure-ladder-light.png#gh-light-mode-only)
![Marks on a log time axis for clearing 1 cm² with entangled pairs under four cross-section scenarios at 10⁶ and 10⁹ pairs/s: 320 years for the largest disputed claim, at least 10¹⁶ s for the independent bound and beyond the age of the Universe for the tightest, against 45 ms classically.](../assets/images/sim/sources-noon-exposure-ladder-dark.png#gh-dark-mode-only)

<figcaption><strong>Exposure time from the pair rate: months at best, longer than the age of the Universe at worst.</strong> The best case needs a hypothetical pair rate and a disputed cross-section. Upper bounds on the cross-section are lower bounds on the time (arrows). The times are for 1 cm², with an assumed 10 % of molecules reacting; the classical exposure is 30 mJ/cm² at 0.67 W. <em>Model: Entangled-photon (NOON) source 🧪.</em></figcaption>
</figure>

<details markdown="1">
<summary>Full formulas — the flux budget</summary>

The flux side (`FluxBudget`) is derived from this source's constants with no free efficiency.

**The ceiling.** Photon pairs behave as isolated, entangled pairs only below about one photon per spectral mode. The crossover flux is roughly the down-converted bandwidth in Hz, Φ_max ≈ Δν (Eq. 1 of [4]). The broadband source of that work (31 nm at 1064 nm) ran at ~10¹² pairs/s (0.3 µW) against a crossover of 8.2 × 10¹² photons/s (≈ 1.5 µW); the model uses 10¹³ photons/s as the order of magnitude.

**Against a scanner.** An NXE:3400C at 170 wafers/hour and 20 mJ/cm² delivers ≈ 0.67 W to the wafer (derived). At 157.63 nm the ceiling is ≈ 1.9 × 10⁻⁵ of that photon rate. An N = 2 exposure therefore takes many times longer than a classical 30 mJ/cm² exposure at HVM wafer power, and the ratio grows linearly with N:

| Cross-section σ_E | Times longer |
|---|---|
| 10⁻²³ cm², the loosest independent bound | at least 4.5 × 10¹⁰ |
| 10⁻²⁵ cm², the tightest bound | 4.5 × 10¹² |
| 10⁻¹⁷ cm², the disputed claim | 4.5 × 10⁴ |

**In photons.** A classical 30 mJ/cm² dose at 157.63 nm is 2.4 × 10¹⁶ photons/cm², and a 40 W F₂ laser emits 3.2 × 10¹⁹ photons/s, against 10⁶–10⁷ pairs/s from SPDC sources.

</details>

## Real machines

There is no entangled-photon lithography machine. The grade is Theoretical rather than Simplified for physical reasons, and the model quantifies them:

- No entangled sub-Rayleigh pattern has ever been recorded in a material. Every demonstration used coincidence detection; the one material-recorded sub-Rayleigh fringe used classical light in PMMA.
- No resist absorbs N photons coherently as one event at lithographic wavelengths.
- The entangled two-photon-absorption (ETPA) cross-section is tiny and disputed: early claims of 10⁻¹⁷–10⁻²¹ cm² stand against independent upper bounds of 10⁻²³–10⁻²⁵ cm² and several null results.
- Pairs stop acting entangled above ~10¹³ photons/s, six orders of magnitude in power below what an HVM scanner delivers to the wafer.
- The photon budget is 9–13 orders short before absorption.
- A χ⁽²⁾ medium pumped near 79 nm does not exist.

Demonstrated quantum-optics hardware beside what lithography would require:

<!-- huv-table: stack -->

| Quantity | Demonstrated | Required for lithography | Provenance |
|---|---|---|---|
| Wavelength | visible/NIR SPDC (BBO, KTP, ppKTP) | 157 nm / 13.5 nm photons | measured [1, 2] |
| N | 2 (routine), 3–5 (heroic) | ≥ 2 | measured [2, 3] |
| Pair / N-tuple rate | ~10⁶–10⁷ s⁻¹ | a 30 mJ/cm² dose is 2.4 × 10¹⁶ photons/cm²; a 40 W F₂ laser emits 3.2 × 10¹⁹ photons/s: 10⁹–10¹³ short | derived (`classical_photons_30mj`, F₂ `photon_rate`) |
| ETPA cross-section | disputed: early claims 10⁻¹⁷–10⁻²¹ cm²; independent upper bounds 10⁻²³–10⁻²⁵ cm² plus null results (dyes, visible/NIR) | clearing 1 cm² in 1 s at 10⁶ pairs/s needs σ_E ≈ 10⁻⁷ cm², ≥ 10¹⁰× the largest claim and ≥ 10¹⁶× the bound | reported, disputed [7]; derived |
| Entangled-regime flux | below ~one photon per spectral mode (crossover ≈ Δν): 8.2 × 10¹² photons/s (≈ 1.5 µW) for a 31 nm band at 1064 nm | an NXE:3400C delivers ≈ 0.67 W to the wafer, ~6 orders more | measured [4]; derived |
| Fringe-doubling proof | coincidence-detected 2-photon fringes at λ/2 (D'Angelo 2001; Kawabe 2007; Rosen 2012; Rozema 2014) | direct resist recording, never achieved with entangled light (Chang 2006 used classical light in PMMA) | measured [2, 6] |
| N-photon resist | none (coherent-N-photon, entangled regime) | essential | — |

<figure markdown="span">

![The entangled NOON source on a log power axis: 2.5 picowatts of photon power at a million pairs per second, the 25 kW-equivalent pair rate a one-second exposure would need at the cross-section bound, and a 40 W F₂ laser for scale.](../assets/images/sim/sources-power-chain-noon-light.png#gh-light-mode-only)
![The entangled NOON source on a log power axis: 2.5 picowatts of photon power at a million pairs per second, the 25 kW-equivalent pair rate a one-second exposure would need at the cross-section bound, and a 40 W F₂ laser for scale.](../assets/images/sim/sources-power-chain-noon-dark.png#gh-dark-mode-only)

<figcaption><strong>Picowatts against a 40 W laser.</strong> A million pairs per second of N = 2 photons at 157.63 nm is 2.5 pW; clearing 1 cm² in one second at the loosest independent ETPA cross-section bound (10⁻²³ cm²) would need 10²² pairs per second, 10¹⁶ times as many, and no such source exists. The classical dose is 2.4 × 10¹⁶ photons/cm² at 30 mJ/cm². <em>Model: Entangled-photon (NOON) source 🧪.</em></figcaption>
</figure>

## What the model does

<figure markdown="span">

![Three image panels of a 100 nm pitch grating at 157.63 nm, NA 0.75, sigma 0.5: the classical image and its square are flat at zero contrast because the pitch lies below the 140 nm cutoff, while the ideal NOON limit imaged at 78.8 nm resolves the grating.](../assets/images/sim/sources-noon-honesty-split-light.png#gh-light-mode-only)
![Three image panels of a 100 nm pitch grating at 157.63 nm, NA 0.75, sigma 0.5: the classical image and its square are flat at zero contrast because the pitch lies below the 140 nm cutoff, while the ideal NOON limit imaged at 78.8 nm resolves the grating.](../assets/images/sim/sources-noon-honesty-split-dark.png#gh-dark-mode-only)

<figcaption><strong>Three exposures the engine keeps apart.</strong> A 100 nm pitch lies below the 140 nm cutoff here (F₂, NA 0.75, σ 0.5): the classical image is flat, and squaring it, as classical two-photon absorption does, sharpens nothing. Only the idealized NOON limit, the same system at λ/2, prints the pitch, and it presumes a state preparation and a resist that do not exist. <em>Model: Entangled-photon (NOON) source 🧪 · Quantum lithography (N-photon / N00N) 🧪.</em></figcaption>
</figure>

`EntangledPhotonSource` in [`entangled.rs`](../../crates/highuvlith-core/src/source_models/entangled.rs) is the illumination side of the quantum research module. It implements `LithographySource` with a deliberate honesty split:

- **Wavelength:** the trait reports the physical one. `wavelength_nm()` returns 157.63, never λ/N, so the Hopkins TCC/SOCS pipeline, the thin-film stack and the resist models see ordinary classical light. Nothing quantum happens implicitly anywhere.
- **N photons:** only on request. `quantum_params(na)` packages {N, λ, NA, fidelity} for the [quantum module](../research-modules.md). `n_photon_absorption_image` returns I^N of a classical image, as does its deprecated alias `compute_quantum_aerial_image`, which ignores `fidelity`. `TwoBeamNPhoton` and `noon_ideal_image` are the separate ideal-NOON calls; `effective_wavelength_nm()` and `quantum_resolution_nm()` are reference figures for that ideal limit.
- **Exposure time:** `derived_quantities()` turns `pair_rate_hz` into the clearing fluence and time for two scenarios, DEFAULT at the independent bounds (10⁻²³ and 10⁻²⁵ cm²) and OPTIMISTIC at the claims (10⁻¹⁷ and 10⁻²¹ cm²). `clearing_time_s(sigma_cm2, area_cm2)` exposes the formula and the `ETPA_CROSS_SECTION_*` constants name the scenarios; nothing in the imaging pipeline reads them.
- **Line and pupil:** a narrow Gaussian line (Δλ/λ = 10⁻⁶, 3 samples) and `CoherentGaussian { sigma: 0.05 }` with `transverse_coherence()` = 1.
- **Checks:** `noon(wavelength_nm, n, fidelity)` rejects non-positive wavelengths, N < 2 and a fidelity outside [0, 1]; the Python and CLI layers reject negative pair rates.
- **Not modelled:** N-photon absorption statistics in the stochastic module, whose Poisson counting assumes one-photon events; SPDC generation physics, NOON preparation losses and the pump chain. There is no meaningful exposure power either, so `average_power_w()` and `wafer_throughput()` return `None`; `photon_power` reports the beam's optical power instead.

> **Entangled electron–photon pairs are not a source family.** The pairs shown to be entangled in an electron microscope in December 2026, a fast electron and the photon it emits, are not light for a projection lens. They have no `[source]` type and no `SourceKind` variant, and they never reach this struct or the imaging engine. The [heralded ghost lithography](../processes/ghost-lithography.md) process models them; its own pair source feeds a counting budget for electrons instead of a pupil.

The stored fields, and what consumes each one:

<!-- huv-table: fields -->

| Field | Used by | Status |
|---|---|---|
| `wavelength_nm` | classical imaging (physical λ); `quantum_params()`; photon energy in the derived quantities | live |
| `num_entangled_photons` | quantum module only (I^N, NOON models, flux budget) via `quantum_params()`, never the classical pipeline; λ/N and the N ≥ 3 caveat | live |
| `fidelity` | the quantum module's NOON mixture (the non-NOON share is classical N-photon absorption); ignored by the I^N alias | live |
| `pair_rate_hz` | derived exposure-time and fluence estimates; not the quantum module's flux budget (set by the entangled-regime ceiling) | live (derived quantities) |
| `bandwidth_pm`, `spectral_samples`, `illumination` | `spectral_weights()`; sampling density; `intensity_at()` | live |
| N-photon absorption statistics in the stochastic module | — | planned |

## Derived quantities

`derived_quantities()` reports these values for the default `noon(157.63, 2, 1.0)` source at 10⁶ pairs/s; `highuvlith simulate` prints them, and `derived_quantity(name)` reads one in Python.

<!-- huv-table: fields -->

| Name | Value | Unit | Meaning |
|---|---|---|---|
| `effective_wavelength` | 78.8 | nm | λ/N (ideal-limit fringe scale) |
| `photon_power` | 2.52 × 10⁻¹² | W | pair rate × N × photon energy |
| `exposure_time_bound` | 1 × 10¹⁶ | s | DEFAULT: time to clear 1 cm² at σ_E = 10⁻²³ cm², a lower bound (≈ 3 × 10⁸ years) |
| `exposure_time_bound_tight` | 1 × 10¹⁸ | s | same at the tightest bound 10⁻²⁵ cm² (longer than the age of the Universe) |
| `exposure_time_claims_optimistic` | 1 × 10¹⁰ | s | OPTIMISTIC: the largest disputed claim 10⁻¹⁷ cm² (≈ 320 years) |
| `pair_rate_for_1s_bound` | 1 × 10²² | pairs/s | pair rate needed to clear 1 cm² in 1 s at the upper-bound σ_E |
| `hvm_rate_over_flux_ceiling` | 5.32 × 10⁴ | — | HVM wafer photon rate (0.67 W at 157.63 nm) / entangled-regime ceiling (10¹³ photons/s) |
| `classical_rate_gap` | 2.38 × 10¹⁰ | — | classical photons for 30 mJ/cm² per cm² per second / pair rate |

<details markdown="1">
<summary>The other 6 derived quantities</summary>

<!-- huv-table: fields -->

| Name | Value | Unit | Meaning |
|---|---|---|---|
| `clearing_fluence_bound` | 1 × 10²² | pairs/cm² | DEFAULT clearing fluence, a lower bound |
| `clearing_fluence_claims_optimistic` | 1 × 10¹⁶ | pairs/cm² | the same at the largest claim |
| `exposure_time_claims_pessimistic` | 1 × 10¹⁴ | s | the smallest early claim, 10⁻²¹ cm² |
| `entangled_flux_ceiling` | 1 × 10¹³ | photons/s | the entangled-regime ceiling; scales with bandwidth |
| `hvm_wafer_photon_rate` | 5.32 × 10¹⁷ | photons/s | 0.67 W at 157.63 nm |
| `classical_photons_30mj` | 2.38 × 10¹⁶ | photons/cm² | a classical 30 mJ/cm² dose |

At 10⁹ pairs/s every time shrinks a thousandfold: ≥ 10¹³ s at the bound, 116 days for the largest claim.

</details>

## Use it in Python

The two steps, a classical image and then an explicit quantum post-step, mirror the physics honestly. The factory is in [`py_config.rs`](../../crates/highuvlith-py/src/py_config.rs), the post-step `highuvlith.quantum_aerial_image` in [`py_volumetric.rs`](../../crates/highuvlith-py/src/py_volumetric.rs).

<!-- verify-example -->
```python
import numpy as np
import highuvlith as huv

src = huv.SourceConfig.entangled_noon(wavelength_nm=157.63, n=2, fidelity=0.9,
                                      pair_rate_hz=1e6)
for name in ("exposure_time_bound", "exposure_time_bound_tight",
             "exposure_time_claims_optimistic", "hvm_rate_over_flux_ceiling"):
    print(f"{name} {src.derived_quantity(name):.3g}")

optics = huv.OpticsConfig(numerical_aperture=0.75)
mask = huv.MaskConfig.line_space(cd_nm=90.0, pitch_nm=180.0)
grid = mask.commensurate_grid(size=256, target_pixel_nm=1.0)  # whole periods
engine = huv.SimulationEngine(src, optics, mask, grid=grid)
aerial = engine.compute_aerial_image()  # classical, at 157.63 nm

# Explicit opt-in: classical I^N, which ignores the fidelity
quantum = huv.quantum_aerial_image(
    np.asarray(aerial.intensity), n=2, wavelength_nm=157.63, na=0.75, fidelity=0.9,
)
```

???+ success "Output"

    ```text
    exposure_time_bound 1e+16
    exposure_time_bound_tight 1e+18
    exposure_time_claims_optimistic 1e+10
    hvm_rate_over_flux_ceiling 5.32e+04
    ```

## TOML keys

The CLI runs the classical simulation only and prints the derived exposure-time estimates; `highuvlith simulate` has no quantum post-step. A complete config is [`sim_entangled.toml`](../../examples/sim_entangled.toml), and the field names come from [`config.rs`](../../crates/highuvlith-cli/src/config.rs).

<!-- huv-table: fields -->

| Key | Default | Unit | Meaning |
|---|---|---|---|
| `type` | — | — | `"entangled"` |
| `wavelength_nm` | 157.63 | nm | the physical wavelength |
| `num_photons` | 2 | — | N ≥ 2 |
| `fidelity` | 1.0 | — | share of the ideal NOON component, in [0, 1] |
| `pair_rate_hz` | 1e6 | Hz | SPDC-class N-tuple rate, ≥ 0; sets the derived exposure-time estimates |
| `spectral_samples` | 3 | — | samples of the line |

<details markdown="1">
<summary>Validation — 16 tests</summary>

The first six tests are in [`entangled.rs`](../../crates/highuvlith-core/src/source_models/entangled.rs), the next six in [`quantum.rs`](../../crates/highuvlith-core/src/quantum.rs).

<!-- huv-table: fields -->

| Test | What it pins |
|---|---|
| `test_n2_halves_effective_wavelength` | λ_eff = λ/2 while the trait reports the physical λ |
| `test_quantum_params_round_trip` | N, λ, NA and fidelity reach the quantum module unchanged |
| `test_invalid_parameters_rejected` | out-of-range parameters are errors |
| `test_exposure_time_range` | 10²² pairs/cm²; ≥ 10¹⁶ s and 10¹⁸ s at the bounds, 10¹⁰ s and 10¹⁴ s for the claims; inverse scaling with the pair rate; 2.38 × 10¹⁶ classical photons/cm² (scipy fixture); a zero pair rate gives an infinite time without NaN |
| `test_weights_sum_to_one` | the spectral weights sum to 1 |
| `test_fully_coherent` | coherence 1 |
| `test_quantum_sharpening` | I^N sharpens the classical image |
| `test_alias_is_classical_n_photon_absorption_for_any_fidelity` | the deprecated alias ignores the fidelity |
| `test_two_beam_noon_peaks_at_n_k_classical_keeps_k` | two-beam NOON fringes peak at N k; classical absorption keeps k |
| `test_noon_limit_resolves_what_n_photon_absorption_cannot` | 100 nm pitch at 157.63 nm, NA 0.75, σ 0.5: classical and I² contrast 0, ideal λ/2 limit 0.73 |
| `test_flux_budget_tied_to_entangled_source_constants` | relative flux 1.88 × 10⁻⁵; exposure-time ratios 4.47 × 10¹⁰ / 4.47 × 10¹² / 4.47 × 10⁴ |
| `test_quantum_resolution_better` | R_quantum below R_classical |
| CLI `test_ics_ssmb_entangled_machine_fields` | `pair_rate_hz = 1e9` gives `exposure_time_bound` = 10¹³ s; a negative rate is rejected |
| CLI `test_every_example_config_validates` | the example TOML |
| Python `TestEntangled`, `TestEntangledSource` | the bindings, and a classical imaging smoke test at NA 0.75 (`tests/python/test_sources_physics.py`, `test_sources.py`) |

</details>

<details markdown="1">
<summary>Changes</summary>

**Reference corrected.** Earlier versions cited Dayan et al., *PRL* **93**, 023005 (2004), for the entangled-regime ceiling, a high-power two-photon-absorption experiment that does not give the crossover flux. The number comes from Eq. (1) of the same authors' *PRL* **94**, 043602 (2005). The exposure-time derived quantities and the split into DEFAULT and OPTIMISTIC scenarios came with the ETPA bounds. Dated entries live in the audit log of the [capability matrix](../capability-matrix.md#audit-log).

</details>

## See also

- **Sources:** [VUV excimer](vuv-excimer.md), the classical F₂ baseline at the same wavelength; [all source families](index.md)
- **Process:** [Heralded ghost lithography](../processes/ghost-lithography.md), entangled electron–photon pairs as a process
- **Research:** [Research modules](../research-modules.md) for the quantum module
- **Outlook:** [Quantum and exotic lithography](../future/quantum-and-exotic.md) for exposure time and the flux problem
- **Setup:** [TOML configuration](../configuration.md), [`sim_entangled.toml`](../../examples/sim_entangled.toml)

## References

1. A. N. Boto, P. Kok, D. S. Abrams, S. L. Braunstein, C. P. Williams, and J. P. Dowling, "Quantum interferometric optical lithography: exploiting entanglement to beat the diffraction limit," *Phys. Rev. Lett.* **85**, 2733 (2000).
2. M. D'Angelo, M. V. Chekhova, and Y. Shih, "Two-photon diffraction and quantum lithography," *Phys. Rev. Lett.* **87**, 013602 (2001).
3. V. Giovannetti, S. Lloyd, and L. Maccone, "Quantum-enhanced measurements: beating the standard quantum limit," *Science* **306**, 1330 (2004).
4. B. Dayan, A. Pe'er, A. A. Friesem, Y. Silberberg, "Nonlinear interactions with an ultrahigh flux of broadband entangled photons," *Phys. Rev. Lett.* **94**, 043602 (2005), arXiv:quant-ph/0411023. Eq. (1): crossover flux ≈ down-converted bandwidth.
5. Boyd &amp; Dowling, *Quantum Inf. Process.* (2012), a review of quantum lithography ("no compelling laboratory demonstrations").
6. Coincidence-detected sub-Rayleigh demonstrations (no material recording): D'Angelo et al. 2001 [2]; Kawabe et al. 2007; Rosen et al. 2012; Rozema et al. 2014. Classical-light sub-Rayleigh fringes recorded in PMMA: Chang et al. 2006.
7. ETPA cross-section literature. Independent upper bounds: Parzuchowski et al. 2021 and 2025; He et al. 2024. Null results and artifact explanations: Landes et al. 2021 and 2024; Mikhaylov et al. 2022 (hot-band absorption); Corona-Aquino et al. 2022 (linear losses); Hickam et al. 2022 (scattering). Early claims of 10⁻¹⁷–10⁻²¹ cm² came from several groups; positive claims persist.

**Where next:** ← [Betatron](betatron.md) · [Processes](../processes/index.md) → · [Sources](index.md) · [Quantum and exotic lithography](../future/quantum-and-exotic.md)
