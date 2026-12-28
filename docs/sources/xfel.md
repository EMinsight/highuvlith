---
description: "Linac-driven free-electron lasers as EUV sources: the SASE bandwidth and Gamma pulse-energy statistics derived from the machine and fed to the stochastic module as live dose jitter, with the kilowatt CW-superconducting and energy-recovery presets marked as design projections."
---

# XFEL

**Status:** ✅ Implemented (🧪 CW-SC and ERL presets) — SASE bandwidth, pulse-energy statistics and the resulting dose jitter are derived from the machine; gain length and saturation are 1D and Ming Xie estimates; the FLASH-class preset gives 0.1 W of FEL output · [matrix](../capability-matrix.md#light-sources)

<p class="huv-lead">Linac-driven free-electron lasers deliver femtosecond pulses from the EUV to hard X-rays; a SASE machine starts from electron shot noise, so every pulse differs. <code>XfelSource</code> derives that fluctuation from the machine and feeds it to the stochastic module as dose jitter. The FLASH-class preset gives 0.1 W of FEL output; the kilowatt presets are design projections, not machines. Use it for dose-jitter studies and FEL power scaling, not as an existing EUV source.</p>

<div class="huv-physics" markdown>

<figure markdown="span">

![An injector feeds a superconducting linac through a merger; the accelerated beam is turned by an arc into a long undulator that emits EUV to the scanners, a return arc brings the spent beam back half an RF period late so the linac decelerates it and recovers its energy before a low-energy beam dump.](../assets/images/future/erl-fel-loop-light.svg#gh-light-mode-only)
![An injector feeds a superconducting linac through a merger; the accelerated beam is turned by an arc into a long undulator that emits EUV to the scanners, a return arc brings the spent beam back half an RF period late so the linac decelerates it and recovers its energy before a low-energy beam dump.](../assets/images/future/erl-fel-loop-dark.svg#gh-dark-mode-only)

<figcaption><strong>Energy-recovery-linac FEL: accelerate, lase, then decelerate the same beam in the same cavities.</strong> The spent beam returns half an RF period late and hands its energy back before a low-energy dump, so the beam current — and the average FEL power — can far exceed what single-pass RF power would allow. <em>Schematic, not to scale.</em></figcaption>
</figure>

<!-- huv-table: stack -->

| What is modelled | Grade | Dominant approximation | Details |
|---|---|---|---|
| Gap-tuned K, the Pierce parameter ρ and the SASE bandwidth 2ρλ | ✅ Implemented (🧪 CW-SC and ERL presets) | 1D FEL theory on illustrative machine parameters, not FLASH or KEK specifications | [Key equations](#key-equations) |
| Gamma(M) pulse-energy statistics → live dose jitter | ✅ Implemented | ensemble statistic; the spike realization is a Rust-only research mode | [What the model does](#what-the-model-does) |
| Gain length and saturation | 🔶 Simplified | 1D and the Ming Xie fit (≈ 10–20 % inside its range) | [Full formulas](#key-equations) |
| Wafers per hour from the FEL output | 🔶 Simplified | ten 0.70 mirrors and a 0.65 mask, lumped overheads (the ERL sits at the ceiling) | [Throughput](index.md#dose-limited-throughput) |

</div>

<div class="huv-glance" markdown>

| Property | Value |
|---|---|
| Wavelength | 13.5 nm set-point (gap-tunable; the undulator K is derived from it by inverse resonance) |
| Band / class | linac-driven FEL: SASE 2ρλ = 62.5 pm (FLASH-class), externally seeded 0.675 pm (FERMI-class) |
| Coherence → pupil | 0.85 (SASE), 0.95 (seeded) → coherent-core σ through the Gaussian–Schell bridge |
| Power | FEL output: FLASH-class 0.1 W and FERMI-class 1 mW (measured-class pulse energies); CW-SC ≈ 135 W and ERL ≈ 10.5 kW, both design projections |
| Presets | `xfel_flash_13nm5()`, `xfel_fermi_seeded()`, `xfel_cw_sc_13nm5()`, `xfel_erl_13nm5()` |
| Compare with | [Synchrotron](synchrotron.md) · [LPA-FEL](lpa-fel.md) · [SSMB](ssmb.md) |

**Same thing elsewhere:** Python `SourceConfig.xfel_flash_13nm5()` · TOML `[source] type = "xfel"` · CLI `highuvlith sources --family xfel` · GUI Source panel · physics → [Stochastics in the pipeline](../pipeline.md#stage-1--source)

</div>

<details markdown="1">
<summary>Flowchart — how the light is made</summary>

```mermaid
flowchart TD
    M["Machine: E, λ_u, I_peak,<br/>ε_n, σ_δ, β"] --> K["Gap tuning:<br/>K from the λ set-point"]
    K --> R["Pierce parameter ρ<br/>(1D FEL theory)"]
    A["GeV electron bunch<br/><i>linac, fs duration</i>"] --> B["Long undulator"]
    B --> C["Startup from shot noise<br/><i>spontaneous emission,<br/>no seed</i>"]
    C --> D["Microbunching instability<br/><i>exponential gain,<br/>L_g = λ_u / (4π√3 ρ)</i>"]
    R --> D
    D --> E["Saturation<br/><i>P_sat ≈ ρ P_beam<br/>(Ming Xie in 3D)</i>"]
    E --> F["SASE pulse<br/><i>bandwidth ~2ρ, M longitudinal<br/>modes, Gamma energy statistics</i>"]
    C -. "external seed /<br/>HGHG (FERMI)" .-> G["Seeded pulse<br/><i>10–100× narrower,<br/>~% energy stability</i>"]
```

</details>

## Key equations

**SASE statistics.** Self-amplified spontaneous emission amplifies the noise within the FEL gain bandwidth, which the Pierce parameter ρ sets. A pulse of duration T is a train of temporally coherent spikes and contains M independent longitudinal modes, each exponentially distributed. The total pulse energy therefore follows a Gamma distribution of order M [1]:

```math
\begin{aligned}
\frac{\Delta\lambda}{\lambda} &\simeq 2\rho, \qquad t_{\mathrm{coh}} = \frac{\lambda^2}{c\,\Delta\lambda}, \qquad M = \max\!\left(1,\ \frac{T}{t_{\mathrm{coh}}}\right) \\[.7em]
p(E) &= \frac{M^M}{\Gamma(M)} \left(\frac{E}{\langle E\rangle}\right)^{M-1} \frac{e^{-M E/\langle E\rangle}}{\langle E\rangle}, \qquad \frac{\sigma_E}{\langle E\rangle} = \frac{1}{\sqrt{M}}
\end{aligned}
```

**Seeding** (self-seeding at LCLS and the European XFEL, the HGHG cascade at FERMI) replaces the noise start with a coherent seed. The bandwidth narrows 10–100×, and the energy stabilizes to the percent level.

**Gap tuning.** For an undulator of period λ_u and a beam of Lorentz factor γ, inverting the resonance gives the K that puts the fundamental at the set-point λ:

```math
K = \sqrt{2\left(\frac{2\gamma^2\lambda}{\lambda_u} - 1\right)}
```

A λ shorter than the K = 0 limit λ_u/2γ² is unreachable: `undulator_k()` returns `None`, and the CLI reports an error.

**FEL theory in one dimension.** For a planar undulator, with $[JJ] = J_0(\xi) - J_1(\xi)$, $\xi = K^2/(4 + 2K^2)$, I_A = 17,045 A, k_u = 2π/λ_u and $\sigma_x = \sqrt{\varepsilon_n\beta/\gamma}$:

```math
\begin{aligned}
\rho &= \left[\frac{1}{16}\,\frac{I}{I_A}\,\frac{K^2[JJ]^2}{\gamma^3\sigma_x^2k_u^2}\right]^{1/3}, \qquad L_g = \frac{\lambda_u}{4\pi\sqrt3\,\rho} \\[.7em]
P_\mathrm{sat} &\approx \rho\,\frac{\gamma m_ec^2 I}{e}, \qquad L_\mathrm{sat} \approx \frac{\lambda_u}{\rho}
\end{aligned}
```

For the FLASH-class preset at 13.5 nm this gives K = 1.025, ρ = 2.31 × 10⁻³ and Δλ = 62.5 pm. With T = 30 fs, t_coh = 9.73 fs, M ≈ 3.1 and σ_E/⟨E⟩ ≈ 57 %.

<details markdown="1">
<summary>Full formulas — the Ming Xie fit and its 19 coefficients</summary>

The fit [4] adds three-dimensional losses to the gain length through the scaled parameters η_d = L_g/(2kσ_x²) for diffraction, η_ε = (L_g/β)(4πε/λ) for emittance and η_γ = 4π(L_g/λ_u)σ_γ/γ for energy spread:

```math
\begin{aligned}
\Lambda ={}& a_1\eta_d^{a_2} + a_3\eta_\varepsilon^{a_4} + a_5\eta_\gamma^{a_6} + a_7\eta_\varepsilon^{a_8}\eta_\gamma^{a_9} \\[.4em]
&{}+ a_{10}\eta_d^{a_{11}}\eta_\gamma^{a_{12}} + a_{13}\eta_d^{a_{14}}\eta_\varepsilon^{a_{15}} + a_{16}\eta_d^{a_{17}}\eta_\varepsilon^{a_{18}}\eta_\gamma^{a_{19}}
\end{aligned}
```

```math
L_{g,3D} = L_g(1+\Lambda), \qquad P_\mathrm{sat,3D} \approx 1.6\,\rho\left(\frac{L_g}{L_{g,3D}}\right)^2 P_\mathrm{beam}
```

The nineteen coefficients a₁ … a₁₉ are 0.45, 0.57, 0.55, 1.6, 3, 2, 0.35, 2.9, 2.4, 51, 0.95, 3, 5.4, 0.7, 1.9, 1140, 2.2, 2.9 and 3.2. The fit is empirical, ≈ 10–20 % inside its range of order-unity scaled parameters; Λ ≳ 5 only means "no practical gain".

</details>

## Real machines

Linac-driven FELs deliver femtosecond pulses of extreme peak power. For lithography their interest is threefold:

- **Exposure:** single-shot full-field exposure studies.
- **Statistics:** the shot-to-shot fluctuation of spectrum and pulse energy propagates into dose jitter and LER.
- **Average power:** superconducting CW linacs and energy-recovery linacs push the repetition rate to the MHz–100 MHz range, the route by which FEL-based EUV sources are proposed to reach the kilowatt class.

<!-- huv-table: stack -->

| Machine or concept | λ | Mode | Pulses and power | Provenance | Reference |
|---|---|---|---|---|---|
| FLASH (DESY) | 4.2–52 nm | SASE | 10–500 µJ / 30–200 fs; 10 Hz bursts (up to ~5 kHz in-burst); 20 mW at 13.7 nm (2007), 0.35 W at 18.2 nm (2015) | FEL output, measured | Ackermann [5]; Schreiber & Faatz [10] |
| FERMI (Trieste) | 100–4 nm | HGHG seeded | FEL-2: 10–30 µJ at 10–20 nm / 20–100 fs; 10 or 50 Hz → ~0.1–1.5 mW | FEL output, measured | Allaria [6] |
| LCLS | 0.13–4.4 nm | SASE / seeded | mJ-class / fs–100 fs; 120 Hz | FEL output, measured | Emma [7] |
| European XFEL | 0.05–4.7 nm | SASE / seeded | mJ-class / fs–100 fs; 27 kHz effective | FEL output, measured | Decking [8] |
| SwissFEL | 0.1–5 nm | SASE / seeded | mJ-class / fs–100 fs; 100 Hz | FEL output, measured | Prat [9] |
| KEK ERL EUV-FEL | 13.5 nm | SASE | 800 MeV, 60 pC, 9.75 mA → 9–13.7 kW (cERL has run ~1 mA and lased at 20 µm) | design | Nakamura [11] |
| DESY FLASH-technology EUV FEL | 13.5 nm | SASE | 1.7 kW | design | Schneidmiller |
| Fab-scale FEL | 13.5 nm | SASE | 500–1000 W per scanner | proposed | Hosler [12] |
| xLight | 13.5 nm | SASE | 120 kW → 38 kW at 16 scanners, prototype targeted for 2028 | announced | company announcements |

The four presets share the 13.5 nm set-point:

<!-- huv-table: stack -->

| Parameter | `flash` | `fermi` | `cw_sc` (projection) | `erl` (projection) |
|---|---|---|---|---|
| Mode | SASE | seeded, Δλ/λ = 5 × 10⁻⁵ | SASE | SASE |
| Beam energy | 680 MeV | 1.2 GeV | 1 GeV | 800 MeV |
| Undulator: period, length | 31.4 mm, 30 m | 35 mm, 15 m | 39 mm, 30 m | 28 mm, 30 m |
| Peak current | 2.5 kA | 700 A | 1 kA | 300 A (60 pC, 200 fs) |
| Normalized emittance | 1.5 µm | 1 µm | 0.5 µm | 0.6 µm |
| Energy spread σ_δ | 7 × 10⁻⁴ | 1.25 × 10⁻⁴ | 10⁻⁴ | 5 × 10⁻⁴ |
| Beta function | 6 m | 10 m | 10 m | 5 m |
| Pulse energy | 100 µJ (stored) | 20 µJ (stored) | 135 µJ (derived) | 64.8 µJ (derived) |
| Pulse duration, rate | 30 fs, 1 kHz | 50 fs, 50 Hz | 50 fs, 1 MHz | 200 fs, 162.5 MHz |
| Average power | 0.1 W | 1 mW | 135 W | 10.5 kW |
| Bandwidth | 62.5 pm | 0.675 pm | 68.7 pm | 48.2 pm |
| Dose jitter per pulse | 57 % | 2 % | 42 % | 25 % |

These machine parameters are illustrative values in the class of each machine, not FLASH, FERMI, LCLS-II or KEK specifications. The CW-SC preset scales the LCLS-II CW superconducting-linac architecture to 13.5 nm. The ERL preset follows the KEK design (energy, charge and repetition rate), and its derived 10.5 kW falls inside KEK's 9–13.7 kW.

> **No 13.5 nm machine of either projected kind exists.** The model does not cover energy-recovery stability, beam loss, the 7.8 MW the ERL must recover or the 50 kW beam dump of the CW-SC case.

The HVM requirement band at intermediate focus is ~250 W rising to ~1 kW ([LPP](lpp.md)).

<figure markdown="span">

![Four FEL presets on a log power axis, from average electron-beam power through FEL output to the wafer, with a table of every value: FLASH-class 0.1 W and FERMI-class 1 mW are reported-class values, the CW-SC 135 W and ERL 10.5 kW are design projections.](../assets/images/sim/sources-power-chain-xfel-light.png#gh-light-mode-only)
![Four FEL presets on a log power axis, from average electron-beam power through FEL output to the wafer, with a table of every value: FLASH-class 0.1 W and FERMI-class 1 mW are reported-class values, the CW-SC 135 W and ERL 10.5 kW are design projections.](../assets/images/sim/sources-power-chain-xfel-dark.png#gh-dark-mode-only)

<figcaption><strong>The beam power that a kilowatt FEL would need.</strong> FEL efficiency ≈ ρ at saturation turns 51 W of average beam power into FLASH's 0.1 W and would turn 7.8 MW into the ERL design's 10.5 kW; the CW-SC and ERL presets are projections, their machine parameters illustrative of each class, not specifications. The step to the wafer assumes the ten-mirror Mo/Si train. <em>Model: XFEL (SASE / seeded) ✅ (🧪 CW-SC and ERL presets) · Dose-limited wafer throughput 🔶.</em></figcaption>
</figure>

## What the model does

<figure markdown="span">

![Gamma-distribution pulse-energy densities for the FLASH-class, CW-SC and ERL SASE presets with 3, 6 and 16 longitudinal modes and the seeded FERMI preset as a line, then the effective dose jitter falling as one over root N with each preset's pulses per exposure point marked between 6,000 and 42,000.](../assets/images/sim/sources-xfel-sase-statistics-light.png#gh-light-mode-only)
![Gamma-distribution pulse-energy densities for the FLASH-class, CW-SC and ERL SASE presets with 3, 6 and 16 longitudinal modes and the seeded FERMI preset as a line, then the effective dose jitter falling as one over root N with each preset's pulses per exposure point marked between 6,000 and 42,000.](../assets/images/sim/sources-xfel-sase-statistics-dark.png#gh-dark-mode-only)

<figcaption><strong>SASE jitter, and how the scanner averages it away.</strong> (a) A pulse holds M independent longitudinal modes, so its energy follows a Gamma distribution of relative width 1/√M; a seeded FEL keeps a residual 2 %. (b) The N pulses that expose one point of the wafer, 6,000 to 42,000 in the throughput model, divide that jitter by √N. These are model statistics, not measured FLASH shots. <em>Model: XFEL (SASE / seeded) ✅ (🧪 CW-SC and ERL presets) · Dose-limited wafer throughput 🔶.</em></figcaption>
</figure>

[`XfelSource`](../../crates/highuvlith-core/src/source_models/xfel.rs) derives the light from a machine, which every preset carries: the undulator K from the wavelength set-point, the Pierce parameter ρ from the electron beam, and bandwidth, mode count and jitter from ρ. The contrast with the [synchrotron](synchrotron.md) page is deliberate. XFEL undulators are gap-tunable and operators dial a photon energy, so the wavelength here is a set-point, whereas a storage-ring undulator's wavelength follows from its fixed K.

- **Wavelength:** a stored set-point. With a machine, `undulator_k()` derives the gap-tuned K by inverse resonance.
- **Pierce parameter:** `pierce_parameter()` is the ρ of 1D theory (`physics::fel_estimate`). The presets store the derived ρ as the fallback, so both agree at construction.
- **Bandwidth:** 2ρλ through `physics::sase_bandwidth_pm` for SASE, the imposed relative bandwidth when seeded.
- **Jitter:** `longitudinal_modes()` evaluates M from the pulse duration and bandwidth. `shot_to_shot_rms()` is then 1/√M for SASE and a residual 2 % when seeded.
- **Stochastics:** `StochasticParams::from_source` copies the jitter into `dose_jitter_rms`, and `from_source_multi_pulse(source, n)` divides it by √n (use the throughput model's `pulses_per_point`). The LER/LWR Monte Carlo multiplies each realization's dose by a Gamma(k, 1/k) factor with k = 1/rms².
- **Spectrum:** `spectral_weights()` is the ensemble average by default, a smooth Gaussian envelope of the SASE or seeded bandwidth, honest for multi-shot exposures. `sase_spike_seed` (Rust API only) draws M spikes with Exp(1) amplitudes under the envelope, deterministic per seed.
- **Pulse energy:** FLASH and FERMI keep measured-class pulse energies and report the ratio to the derived saturation estimate. CW-SC and ERL initialize it from the Ming Xie saturation power × pulse duration.
- **Overrides:** when a TOML changes the machine, the set-point or `pulse_duration_fs`, the CLI rescales the pulse energy to keep the preset's `pulse_energy_over_saturation` ratio (ERL with `peak_current_a = 600`: 195 µJ, 31.7 kW). An explicit `pulse_energy_uj` always wins, and an explicit `pierce_parameter` drops the machine.
- **Imaging:** the narrow-band path is fine at SASE's ~0.5 % bandwidth (`compute_multiwavelength` is exact), scalar by default, with [vector imaging](../vector-imaging.md) on request. The pupil is a tight `CoherentGaussian` from the stored coherence through `sigma_from_coherence`.

The stored fields, and what consumes each one:

<!-- huv-table: fields -->

| Field | Used by | Status |
|---|---|---|
| `mode`: `Sase.pierce_parameter` | bandwidth → spectral weights, M, `shot_to_shot_rms()`; the stored ρ only without a machine | live |
| `mode`: `SelfSeeded.rel_bandwidth` | bandwidth; seeded sources keep a 2 % residual jitter | live |
| `wavelength_nm` | imaging wavelength, photon energy, t_coh; gap-tuned K | live (set-point) |
| `pulse_energy_uj`, `pulse_duration_fs`, `rep_rate_hz` | `average_power_w()` → throughput; M → jitter; saturation pulse energy; pulses per point | live |
| `transverse_coherence_fraction`, `spectral_samples`, `illumination` | pupil σ at construction; sample count; `intensity_at()` | live |
| `sase_spike_seed` | one deterministic spike realization | live (Rust API only) |
| `machine`: `electron_energy_mev`, `undulator_period_mm`, `undulator_length_m`, `beam` | γ → K, ρ (→ bandwidth → M → jitter), Ming Xie Λ, saturation, beam power; undulator / saturation-length ratio | live (optional) |
| time-domain pulse structure, slippage, start-up noise beyond the Gamma statistic | — | planned |

## Derived quantities

`derived_quantities()` reports the chain for information; the imaging pipeline reads only the bandwidth and jitter consequences above. `highuvlith simulate` prints the list, and `derived_quantity(name)` reads one value in Python.

<!-- huv-table: stack -->

| Name | FLASH-like | FERMI-like | CW-SC | ERL | Unit | Meaning |
|---|---|---|---|---|---|---|
| `average_power` | 0.1 | 0.001 | 135.0 | 10,537 | W | pulse energy × repetition rate |
| `hvm_power_ratio` | 4 × 10⁻⁴ | 4 × 10⁻⁶ | 0.54 | 42.1 | — | power / 250 W (13.5 nm HVM at IF) |
| `longitudinal_modes` | 3.08 | 1 | 5.65 | 15.8 | — | M = T/t_coh |
| `undulator_k` | 1.025 | 2.553 | 1.819 | 1.653 | — | gap-tuned K; if none exists, `wavelength_reachable` is 0 |
| `pierce_parameter_1d` | 2.31 × 10⁻³ | 1.78 × 10⁻³ | 2.54 × 10⁻³ | 1.78 × 10⁻³ | — | 1D ρ |
| `sase_bandwidth_from_rho` | 62.5 | 48.1¹ | 68.7 | 48.2 | pm | 2ρλ |
| `saturation_length_3d` | 17.3 | 23.7¹ | 18.8 | 22.8 | m | (λ_u/ρ)(1+Λ) |
| `beam_power_average` | 51 | 2.1 | 5.0 × 10⁴ | 7.8 × 10⁶ | W | E_kin × (I_peak T) × f_rep |

*¹ Seeded start-up: the SASE saturation length and the 2ρλ bandwidth are upper bounds, flagged by a `seeded_note` quantity; imaging uses the imposed seed bandwidth.*

<details markdown="1">
<summary>The other 17 derived quantities</summary>

<!-- huv-table: stack -->

| Name | FLASH-like | FERMI-like | CW-SC | ERL | Unit | Meaning |
|---|---|---|---|---|---|---|
| `photon_energy` | 91.84 | 91.84 | 91.84 | 91.84 | eV | hc/λ |
| `photon_rate` | 6.8 × 10¹⁵ | 6.8 × 10¹³ | 9.2 × 10¹⁸ | 7.2 × 10²⁰ | photons/s | average power / photon energy |
| `coherence_time` | 9.73 | 901 | 8.85 | 12.6 | fs | t_coh |
| `electron_gamma` | 1332 | 2349 | 1958 | 1567 | — | Lorentz factor |
| `beam_size_rms` | 82.2 | 65.2 | 50.5 | 43.8 | µm | σ_x |
| `gain_length_1d` | 0.624 | 0.902 | 0.704 | 0.721 | m | L_g |
| `gain_length_3d` | 0.794 | 1.088 | 0.865 | 1.049 | m | L_g(1+Λ) |
| `ming_xie_lambda` | 0.274 | 0.205 | 0.228 | 0.454 | — | Λ |
| `energy_spread_over_rho` | 0.30 | 0.07 | 0.04 | 0.28 | — | must be < 1 |
| `emittance_over_photon_emittance` | 1.05 | 0.40 | 0.24 | 0.36 | — | ε / (λ/4π) |
| `beam_power_peak` | 1.70 × 10¹² | 8.4 × 10¹¹ | 1.0 × 10¹² | 2.4 × 10¹¹ | W | γ m_e c² I/e |
| `saturation_power_1d` | 3.94 × 10⁹ | 1.50 × 10⁹ | 2.55 × 10⁹ | 4.28 × 10⁸ | W | ρ P_beam |
| `saturation_power_3d` | 3.88 × 10⁹ | 1.65 × 10⁹ | 2.70 × 10⁹ | 3.24 × 10⁸ | W | P_sat,3D |
| `saturation_pulse_energy_3d` | 1.16 × 10⁻⁴ | 8.2 × 10⁻⁵ | 1.35 × 10⁻⁴ | 6.48 × 10⁻⁵ | J | P_sat,3D × pulse duration |
| `undulator_over_saturation_length` | 1.73 | 0.63¹ | 1.59 | 1.31 | — | ≥ 1: long enough to saturate |
| `pulse_energy_over_saturation` | 0.86 | 0.24 | 1 | 1 | — | pulse energy / the saturation estimate |
| `fel_efficiency` | 2.0 × 10⁻³ | 4.8 × 10⁻⁴ | 2.7 × 10⁻³ | 1.4 × 10⁻³ | — | FEL power / beam power |

</details>

Through the [throughput model](index.md#dose-limited-throughput) at 30 mJ/cm² the CW-SC preset gives ~130 wafers per hour and the ERL ~194. The ERL's 42× the power of the LPP preset buys only ~26 % more wafers, because per-field and per-wafer overheads dominate (ceiling ≈ 196). Each ERL exposure point integrates ~1.3 × 10⁴ pulses, so its 25 % single-pulse SASE jitter averages to ~0.2 % in dose.

## Use it in Python

The factories are in [`py_config.rs`](../../crates/highuvlith-py/src/py_config.rs).

<!-- verify-example -->
```python
from highuvlith import SourceConfig

sase = SourceConfig.xfel_flash_13nm5()
print(f"FLASH-class: {sase.bandwidth_pm:.3g} pm (2 rho lambda), "
      f"rms {sase.shot_to_shot_rms:.3g}, {sase.average_power_w:.3g} W, "
      f"3D gain length {sase.derived_quantity('gain_length_3d'):.3g} m")
seeded = SourceConfig.xfel_fermi_seeded()
print(f"FERMI-class: {seeded.bandwidth_pm:.3g} pm seeded, "
      f"rms {seeded.shot_to_shot_rms:.3g}")

# The two projections
cw = SourceConfig.xfel_cw_sc_13nm5()
erl = SourceConfig.xfel_erl_13nm5()
print(f"CW-SC: {cw.average_power_w:.3g} W at {cw.electron_energy_mev:.0f} MeV")
print(f"ERL: {erl.average_power_w:.3g} W "
      f"from {erl.derived_quantity('beam_power_average'):.3g} W of beam power")
tp = erl.wafer_throughput(dose_mj_cm2=30.0)  # simplified dose-limited model
print(f"ERL: {tp['wafers_per_hour']:.3g} wph, "
      f"{tp['pulses_per_point']:.3g} pulses per point")
```

???+ success "Output"

    ```text
    FLASH-class: 62.5 pm (2 rho lambda), rms 0.57, 0.1 W, 3D gain length 0.794 m
    FERMI-class: 0.675 pm seeded, rms 0.02
    CW-SC: 135 W at 1000 MeV
    ERL: 1.05e+04 W from 7.8e+06 W of beam power
    ERL: 194 wph, 1.31e+04 pulses per point
    ```

## TOML keys

Complete configs are [`sim_xfel.toml`](../../examples/sim_xfel.toml) (FLASH-like SASE) and the two projections, [`sim_xfel_cw_sc.toml`](../../examples/sim_xfel_cw_sc.toml) and [`sim_xfel_erl.toml`](../../examples/sim_xfel_erl.toml); `highuvlith simulate` prints their derived quantities. "By preset" refers to the table of the four presets above.

An explicit `pierce_parameter` disables the machine derivation, so the machine keys are then rejected. Changing a machine key, the set-point or the pulse duration re-derives the pulse energy at the preset's saturation ratio, unless `pulse_energy_uj` is given. The key lists are `XFEL_KEYS` and its subset `XFEL_MACHINE_KEYS` in [`config.rs`](../../crates/highuvlith-cli/src/config.rs).

<!-- huv-table: fields -->

| Key | Default | Unit | Meaning |
|---|---|---|---|
| `type` | — | — | `"xfel"` |
| `xfel_preset` | `"flash"` | — | `flash`, `fermi` (`fermi_seeded`), `cw_sc` (🧪) or `erl` (🧪) |
| `preset` | — | — | alias of `xfel_preset`; if both are given they must agree |
| `mode` | by preset | — | `sase` or `seeded` (`self_seeded`) |
| `pierce_parameter` | derived | — | SASE only: ρ; 3e-3 if `mode = "sase"` is forced without a machine |
| `rel_bandwidth` | 5e-5 | — | seeded only: the seed bandwidth |
| `wavelength_nm` | 13.5 | nm | the set-point; K is gap-tuned to it (an error below the K = 0 resonance) |
| `pulse_energy_uj` | by preset | µJ | pulse energy |
| `pulse_duration_fs` | by preset | fs | pulse duration T |
| `rep_rate_hz` | by preset | Hz | repetition rate |
| `electron_energy_mev` | by preset | MeV | machine: beam energy |
| `period_mm` | by preset | mm | machine: undulator period λ_u |
| `undulator_length_m` | by preset | m | machine: undulator length |
| `peak_current_a` | by preset | A | machine: peak current |
| `norm_emittance_um` | by preset | µm | machine: normalized emittance |
| `electron_energy_spread_rel` | by preset | — | machine: relative energy spread |
| `beta_m` | by preset | m | machine: beta function |
| `spectral_samples` | 7 / 5 | — | samples of the ensemble spectrum; 5 for `fermi` |

<details markdown="1">
<summary>Validation — 24 tests</summary>

The first ten tests are in [`xfel.rs`](../../crates/highuvlith-core/src/source_models/xfel.rs).

<!-- huv-table: fields -->

| Test | What it pins |
|---|---|
| `test_sase_bandwidth_is_two_rho` | derived ρ = 2.3137 × 10⁻³ and Δλ = 62.47 pm (scipy fixtures); 81 pm with a stored ρ = 3 × 10⁻³ and no machine |
| `test_gap_tuning_rederives_rho` | K = 1.0247; a longer set-point opens K; a set-point below the K = 0 limit is unreachable |
| `test_seeded_much_narrower_than_sase` | seeded is > 50× narrower |
| `test_sase_jitter_from_mode_count` | M = 3.083, rms = 1/√M; a longer pulse lowers the jitter; seeded is pinned at 2 % |
| `test_spike_realization_deterministic_and_normalized` | the spike mode |
| `test_ensemble_weights_sum_to_one` | the weights of all presets |
| `test_pulse_metadata_live` | 0.1 W, 91.84 eV, 116 µJ at saturation |
| `test_machine_class_presets` | CW-SC 135 µJ / 135 W and ERL 64.8 µJ / 10.5 kW / 7.8 MW; both saturate within 30 m |
| `test_machine_override_rescales_pulse_energy` | ERL at 600 A: 195 µJ and 31.7 kW; the FLASH ratio 0.859 is kept |
| `test_legacy_toml_without_machine_parses` | older files without a machine |
| Physics layer, 6 tests in `physics.rs` | SASE bandwidth, inverse resonance, ρ, Ming Xie, saturation and [JJ] fixtures |
| `test_from_source_pulls_dose_jitter`, `test_multi_pulse_jitter_averages_down`, `test_dose_jitter_increases_lwr` | in `stochastic.rs`: the jitter reaches the stochastic module, 100 pulses → jitter / 10, dose jitter increases LWR |
| CLI `test_xfel_presets_and_machine_fields`, `test_legacy_family_tomls_unchanged_by_new_fields`, `test_every_example_config_validates` | presets and machine keys; explicit ρ → 81 pm; the examples |
| Python `TestXfel`, `TestXfelSource` | the bindings (`tests/python/test_sources_physics.py`, `test_sources.py`) |

</details>

<details markdown="1">
<summary>Changes</summary>

**ρ is derived.** The FLASH-class preset's bandwidth moved from 81 pm (the old stored ρ = 3 × 10⁻³) to 62.5 pm when the `machine` field was added and ρ became a 1D-theory derivation. Older configs with an explicit `pierce_parameter` keep their 2ρλ bandwidth.

**Pulse energy follows the machine.** Machine, set-point or duration overrides without `pulse_energy_uj` now re-derive the pulse energy at the preset's `pulse_energy_over_saturation` ratio; previously the stored value was kept.

</details>

## See also

- **Sources:** [Synchrotron](synchrotron.md), the fixed-K resonance as contrast; [LPA-FEL](lpa-fel.md), the same FEL formulas on a laser-plasma beam; [SSMB](ssmb.md) and [Inverse Compton](inverse-compton.md), the other accelerator routes; [LPP](lpp.md), the 250 W to 1 kW bar
- **Outlook:** [Accelerator light sources](../future/accelerator-light-sources.md#the-bar-to-clear-power-at-intermediate-focus), [The stochastic frontier](../future/stochastic-frontier.md)
- **Setup:** [Throughput](index.md#dose-limited-throughput), [TOML configuration](../configuration.md), [`sim_xfel.toml`](../../examples/sim_xfel.toml)

## References

1. E. L. Saldin, E. A. Schneidmiller, M. V. Yurkov, *The Physics of Free Electron Lasers* (Springer, 2000).
2. P. Schmüser, M. Dohlus, J. Rossbach, C. Behrens, *Free-Electron Lasers in the Ultraviolet and X-Ray Regime*, 2nd ed. (Springer, 2014).
3. Z. Huang, K.-J. Kim, "Review of x-ray free-electron laser theory," *Phys. Rev. ST Accel. Beams* **10**, 034801 (2007).
4. M. Xie, "Design optimization for an X-ray free electron laser driven by SLAC linac," *Proc. PAC'95*.
5. W. Ackermann et al., *Nat. Photon.* **1**, 336 (2007): FLASH.
6. E. Allaria et al., *Nat. Photon.* **6**, 699 (2012): FERMI.
7. P. Emma et al., *Nat. Photon.* **4**, 641 (2010): LCLS.
8. W. Decking et al., *Nat. Photon.* **14**, 391 (2020): European XFEL.
9. E. Prat et al., *Nat. Photon.* **14**, 748 (2020): SwissFEL.
10. S. Schreiber, B. Faatz, *High Power Laser Sci. Eng.* **3**, e20 (2015): FLASH average SASE power.
11. N. Nakamura et al., ERL2015 (JACoW), doi:10.18429/JACoW-ERL2015-MOPCTH010: the KEK ERL EUV-FEL design.
12. E. Hosler et al., *Proc. SPIE* **9422**, 94220D (2015): FEL-based EUV lithography sources.

**Where next:** ← [Synchrotron](synchrotron.md) · [LPA-FEL](lpa-fel.md) → · Related: [Accelerator light sources](../future/accelerator-light-sources.md) · [Capability matrix](../capability-matrix.md#light-sources)
