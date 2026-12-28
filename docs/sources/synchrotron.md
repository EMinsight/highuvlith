---
description: "Storage-ring synchrotron radiation as a lithography source: the bending-magnet white beam that exposes LIGA and the undulator line whose wavelength, flux, power and coherence are derived from the machine parameters."
---

# Synchrotron

**Status:** ✅ Implemented (🔶 coherence bound) — wavelength, undulator line, harmonics, absolute flux and power are derived from machine parameters and fixture-tested; the coherent fraction from emittance is an upper bound; 0.232 W central-cone line power at the source · [matrix](../capability-matrix.md#light-sources)

<p class="huv-lead">Storage-ring synchrotron radiation anchors two lithographic roles: the bending-magnet white beam exposes LIGA deep X-ray resists, and undulator EUV serves actinic mask metrology. <code>SynchrotronSource</code> derives the wavelength, line shape, absolute flux and power and the coherent fraction from the machine: change the machine and the light changes. One compact-ring undulator delivers 0.23 W in its usable line, three orders of magnitude below a 250 W production EUV source. Use it for LIGA exposure and metrology beamlines, not as a production candidate.</p>

<div class="huv-physics" markdown>

<figure markdown="span">

![Three lanes: a storage ring feeds a bending magnet or an undulator whose sinc-squared line and coherent fraction set a coherent-core pupil; a 100 TW laser drives a wakefield bunch that lases in an undulator only if its energy spread is below rho; a keV electron skims a grating (Smith-Purcell).](../assets/images/diagrams/sources-cluster-accelerator-light.svg#gh-light-mode-only)
![Three lanes: a storage ring feeds a bending magnet or an undulator whose sinc-squared line and coherent fraction set a coherent-core pupil; a 100 TW laser drives a wakefield bunch that lases in an undulator only if its energy spread is below rho; a keV electron skims a grating (Smith-Purcell).](../assets/images/diagrams/sources-cluster-accelerator-dark.svg#gh-dark-mode-only)

<figcaption><strong>Ring, wakefield and grating: three electron-beam routes to EUV light.</strong> Only the undulator's pupil follows from the machine: the ring's emittance, measured against λ/4π, sets its coherent core. The other two lanes use a pupil the user chooses. The 25 nm FEL preset is a projection without practical gain at its 1 % energy spread; Smith–Purcell light is undemonstrated in the EUV. <em>Schematic, not to scale.</em></figcaption>
</figure>

<!-- huv-table: stack -->

| What is modelled | Grade | Dominant approximation | Details |
|---|---|---|---|
| Undulator resonance, sinc² line, F_n/Q_n harmonics, Kim central-cone flux and power | ✅ Implemented (🔶 coherence bound) | filament-beam (on-axis, zero-emittance) flux formulas; emittance and energy spread reported, not folded in | [Key equations](#key-equations) |
| Bending-magnet E_c, S(E/E_c), flux and power per mrad | ✅ Implemented | Kostroun evaluation of the K₅/₃ integral, h = 0.25 (10⁻¹⁴ relative) | [Full formulas](#key-equations) |
| Coherent fraction and the coherent-core pupil | 🔶 Simplified | matched-beta convolution (an upper bound) and the Gaussian–Schell σ bridge | [From coherence to pupil fill](index.md#from-coherence-to-pupil-fill) |
| The LIGA white beam | ✅ Implemented | `XraySpectrum::from_synchrotron` samples S(E/E_c) from the critical energy | [LIGA deep X-ray](../processes/liga-deep-xray.md#spectrum-and-absolute-flux) |

</div>

<div class="huv-glance" markdown>

| Property | Value |
|---|---|
| Wavelength | undulator: derived from the resonance (compact preset 13.51 nm); bending magnet: a monochromator selection (0.2 nm) on a white beam with derived E_c = 6.23 keV |
| Band / class | undulator: sinc² line, FWHM 0.8859 λ/(nN) = 119.65 pm for the compact preset; bending magnet: a 0.2 pm Gaussian passband |
| Coherence → pupil | undulator: emittance-derived ζ = 0.089 (compact ring) → coherent-core σ 0.168; bending magnet: 0 → top-hat σ 0.8 |
| Power | undulator: 0.232 W central-cone line power at the source (200 mA); bending magnet: per mrad only (19.8 W/mrad white beam), `average_power_w()` = `None` |
| Presets | `synchrotron_undulator(...)`, `synchrotron_compact_euv()`, `synchrotron_liga_bending_magnet()` |
| Compare with | [XFEL](xfel.md) (gap-tunable, so a set-point) · [SSMB](ssmb.md) · [LIGA deep X-ray](../processes/liga-deep-xray.md) · [X-ray tube](xray-tube.md) |

**Same thing elsewhere:** Python `SourceConfig.synchrotron_compact_euv()` · TOML `[source] type = "synchrotron"` · CLI `highuvlith sources --family synchrotron` · GUI Source panel · physics → [Pipeline](../pipeline.md#stage-1--source)

</div>

<details markdown="1">
<summary>Flowchart — how the light is made</summary>

```mermaid
flowchart TD
    A["Storage ring<br/><i>electron energy E, γ = 1 + E/(m_e c²),<br/>ring current I, emittances ε_x, ε_y</i>"] --> B{Beamline}
    B --> C["Bending magnet, field B<br/><i>smooth broadband spectrum,<br/>fully characterized by E_c</i>"]
    B --> D["Undulator, period λ_u, strength K<br/><i>N-period interference →<br/>quasi-monochromatic odd harmonics</i>"]
    C --> E["White beam → LIGA shadow printing<br/>or monochromator → projection λ<br/><i>flux & power per mrad ∝ I</i>"]
    D --> F["Resonance line λ_n, sinc² shape<br/><i>first zeros ±λ/(nN);<br/>central-cone power ∝ I Q_n(K)</i>"]
    A -. "ε_x, ε_y vs λ/4π" .-> G["Coherent fraction ζ_x ζ_y<br/><i>→ CoherentGaussian pupil</i>"]
    F --> G
```

</details>

## Key equations

**The undulator line.** On-axis interference over N undulator periods produces odd harmonics at the resonance wavelength, with a sinc² as the natural (filament-beam) line shape:

```math
\begin{aligned}
\lambda_n &= \frac{\lambda_u}{2 n \gamma^2}\left(1 + \frac{K^2}{2}\right) \\[.6em]
K &= 0.09337\, B_0\,[\mathrm{T}]\, \lambda_u\,[\mathrm{mm}] \\[.6em]
I(\lambda) &\propto \mathrm{sinc}^2\!\left(\pi n N \frac{\Delta\lambda}{\lambda}\right) \\[.6em]
\mathrm{FWHM} &= \frac{0.8859}{nN}
\end{aligned}
```

The first zeros lie at ±1/(nN), and the side lobes carry ~10 % of the line energy.

**Harmonic strength and power.** The harmonic strengths use the planar-undulator Bessel factor [JJ] in Kim's notation [2]. The central-cone power in the natural line is the flux times the natural width, so N cancels:

```math
\begin{aligned}
F_n(K) &= \frac{n^2K^2}{(1 + K^2/2)^2}\,[JJ]_n^2 \\[.6em]
Q_n(K) &= \left(1 + \frac{K^2}{2}\right)\frac{F_n(K)}{n} \\[.6em]
P_\text{line} &= \pi\alpha\, Q_n(K)\,\frac{I}{e}\, E_{\gamma,1}
\end{aligned}
```

**Coherent fraction.** An electron beam of geometric emittance ε is convolved with the single-electron photon emittance λ/4π (Kim's convention). With optimally matched beta functions, the transversely coherent fraction per plane is

```math
\zeta_{x,y} = \frac{\lambda/4\pi}{\varepsilon_{x,y} + \lambda/4\pi}, \qquad \zeta = \zeta_x\,\zeta_y
```

This is the smooth form of the textbook ratio. It tends to 1 for a zero-emittance beam and is an upper bound for real lattices. Conventions that use λ/2π give up to 2× larger fractions in the incoherent limit.

**Bending magnet.** The spectrum is universal once scaled by the critical energy, with half the radiated power above it and half below:

```math
\begin{aligned}
E_c\,[\mathrm{keV}] &= 0.665\, E^2\,[\mathrm{GeV^2}]\, B\,[\mathrm{T}] \\[.6em]
S(y) &= y \int_y^{\infty} K_{5/3}(x)\,dx, \qquad y = E/E_c
\end{aligned}
```

<details markdown="1">
<summary>Full formulas</summary>

**Bessel factor.** With $\xi = nK^2/(4 + 2K^2)$, $[JJ]_n = J_{(n-1)/2}(\xi) - J_{(n+1)/2}(\xi)$. The $J_m$ come from `physics::bessel_j`: a power series for |x| ≤ 12, Miller backward recurrence above. Even harmonics vanish on axis. For n = 1 the central-cone power equals Attwood's πeγ²I/(ε₀λ_u) · K²/(1+K²/2)² [JJ]².

**Kim's flux formulas** in engineering units (X-ray Data Booklet §2.1 [2]):

<!-- huv-table: stack -->

| Quantity | Formula | Unit |
|---|---|---|
| Central-cone flux | 1.431 × 10¹⁴ N Q_n I[A] | photons/s/0.1%BW |
| On-axis angular flux density | 1.744 × 10¹⁴ N² E²[GeV] I[A] F_n | photons/s/mrad²/0.1%BW |
| Total undulator power, all harmonics and angles | 632.7 E²[GeV] B₀²[T] L[m] I[A] | W |

**Energy spread.** The ring energy spread broadens the line homogeneously by ~2nσ_E. The derived ratio 2nσ_E/(1/nN) says whether the natural sinc² line survives (≪ 1).

**Bending magnet.** S(y) peaks near y ≈ 0.29 (≈ 0.92) and integrates to 8π/(9√3) ≈ 1.61. The K₅/₃ integral uses the Kostroun exponential-sum algorithm [1] with h = 0.25; its relative error is below 10⁻¹⁴ for 0.01 ≤ y ≤ 3 and ~3 × 10⁻¹² at y = 10:

```math
\int_y^{\infty} K_\nu(t)\,dt \approx h\left[\frac{e^{-y}}{2} + \sum_{r\ge1} \frac{e^{-y\cosh(rh)}\cosh(\nu r h)}{\cosh(rh)}\right]
```

The absolute flux per mrad of horizontal angle (integrated over the vertical) and the radiated power are

```math
\begin{aligned}
\frac{d\dot F}{d\theta} &= 2.457\times10^{13}\,E[\mathrm{GeV}]\,I[\mathrm{A}]\,G_1(y)\ \ \tfrac{\text{photons}}{\mathrm{s\cdot mrad\cdot 0.1\%\,BW}} \\[.7em]
\frac{dP}{d\theta} &= \frac{e\,\gamma^4\,I}{6\pi\varepsilon_0\,\rho}\ \text{per rad}, \qquad \rho = \frac{p}{eB}
\end{aligned}
```

The power is the energy loss per turn U₀ = e²γ⁴/(3ε₀ρ), 88.46 keV at 1 GeV and ρ = 1 m, times I/e, spread over 2π.

</details>

## Real machines

Synchrotron radiation spans VUV to hard X-ray with high average power and sub-percent stability. The bending-magnet white beam is the canonical exposure source for LIGA deep X-ray lithography: millimetre-thick PMMA at aspect ratios above 50 (the [LIGA page](../processes/liga-deep-xray.md#process-regime) cites > 100:1). Undulator beamlines provide the quasi-monochromatic, partially coherent EUV used for actinic mask metrology and resist studies.

<!-- huv-table: stack -->

| Machine and role | Ring | Output | Provenance | Reference |
|---|---|---|---|---|
| KARA (ex-ANKA), KIT: LIGA beamlines (LITHO 1/2/3) | 2.5 GeV, 1.5 T bend | E_c ≈ 6.2 keV white beam at the source | reported | Saile et al. [3] |
| BESSY II (PTB), Berlin: EUV radiometry and mask metrology | 1.7 GeV, undulator and monochromator | 13.5 nm, ~0.1 % bandwidth | reported | Scholze et al. [4] |
| ALS, Berkeley: actinic inspection and interference-lithography heritage | 1.9 GeV, undulator | 13.5 nm coherent fraction | reported | Naulleau et al. [5] |
| PSI SLS, XIL-II beamline: EUV interference lithography | undulator | 13.48 nm; 3 × 10¹⁵ photons/s/cm² in a 4 % band at 0.3 A on 5 × 5 mm² ≈ 44 mW/cm², ≈ 11 mW at the sample | measured (derived power) | [PSI XIL](https://www.psi.ch/en/sls/xil) |

The XIL-II figure is power delivered to the sample after the beamline optics. It is a measured anchor for what a production undulator beamline puts onto a 5 × 5 mm² area at 13.5 nm (~10 mW), against the undulator preset's 0.232 W central-cone line power at the source.

The two presets, worked:

- **Undulator:** `compact_euv_undulator()` is a study point for ring-based EUV illumination, with 538 MeV, λ_u = 20 mm, K = 1, N = 100, n = 1 and 200 mA. It gives γ = 1053.8, λ₁ = 13.51 nm, FWHM = 119.65 pm, B₀ = 0.535 T, F₁(1) = 0.368 and Q₁(1) = 0.552. The central-cone flux of 1.58 × 10¹⁵ photons/s/0.1%BW is 1.58 × 10¹⁶ photons/s ≈ 0.232 W in the line, 1.1 % of the 21.0 W radiated in total. The third and fifth harmonics carry 16 % and 3 % of the fundamental's central-cone flux per 0.1 % BW.
- **Bending magnet:** `liga_bending_magnet()` is KIT/ANKA-class, with 2.5 GeV, 1.5 T and 200 mA. It gives E_c = 0.665 · 2.5² · 1.5 = 6.234 keV (λ_c = 0.199 nm), ρ = 5.56 m and dP/dθ = 19.8 W/mrad, and 8.04 × 10¹² photons/s/mrad/0.1%BW at the 0.2 nm setting (y = 0.994).

<figure markdown="span">

![Two storage-ring sources on a log power axis: the compact EUV undulator from 21 W of total radiated power to 0.23 W in the central-cone line and 21 mW of coherent power, and the LIGA bending magnet's 20 W per mrad of white beam and 8 mW per mrad after the monochromator.](../assets/images/sim/sources-power-chain-synchrotron-light.png#gh-light-mode-only)
![Two storage-ring sources on a log power axis: the compact EUV undulator from 21 W of total radiated power to 0.23 W in the central-cone line and 21 mW of coherent power, and the LIGA bending magnet's 20 W per mrad of white beam and 8 mW per mrad after the monochromator.](../assets/images/sim/sources-power-chain-synchrotron-dark.png#gh-dark-mode-only)

<figcaption><strong>A storage ring spends its watts across harmonics, angles and modes.</strong> The undulator's first harmonic holds 0.23 W in its natural line for any number of periods, 1.1 % of the total with this preset's 100. At most 9 % of the line is coherent: the bound assumes matched beta functions, which real lattices miss. The bending magnet is another machine, counted per horizontal mrad. <em>Model: Synchrotron (bending magnet / undulator) ✅ (🔶 coherence bound).</em></figcaption>
</figure>

## What the model does

<figure markdown="span">

![Four synchrotron panels: sample weights on the sinc-squared undulator line, harmonic factors F and Q against K for n = 1, 3, 5, the matched-beta coherent fraction against emittance (compact ring at 0.089), and the LIGA bending-magnet flux spectrum falling away above its 6.23 keV critical energy.](../assets/images/sim/sources-synchrotron-physics-light.png#gh-light-mode-only)
![Four synchrotron panels: sample weights on the sinc-squared undulator line, harmonic factors F and Q against K for n = 1, 3, 5, the matched-beta coherent fraction against emittance (compact ring at 0.089), and the LIGA bending-magnet flux spectrum falling away above its 6.23 keV critical energy.](../assets/images/sim/sources-synchrotron-physics-dark.png#gh-dark-mode-only)

<figcaption><strong>What the synchrotron model derives from the machine.</strong> The line in (a) is that of a beam without emittance or energy spread; its outer four samples weigh less than 1 % each. (c) is an upper bound on the coherent fraction, for matched beta functions and an illustrative ring. (d) is the universal bending-magnet spectrum, scaled to the engine's flux at 0.2 nm. <em>Model: Synchrotron (bending magnet / undulator) ✅ (🔶 coherence bound) · Machine-parameter physics layer ✅.</em></figcaption>
</figure>

[`SynchrotronSource`](../../crates/highuvlith-core/src/source_models/synchrotron.rs) holds a `SynchrotronBeamline`, either a `BendingMagnet` or an `Undulator`, and derives the light from it. Flux values are filament-beam figures, and the coherent fraction is an upper bound.

- **Wavelength:** an undulator's is derived from the ring energy through `physics::undulator_resonance_nm`. The constructor rejects even harmonics and non-positive parameters, and the CLI rejects an explicit `wavelength_nm` that disagrees with the derived value by more than 5 %: the resonance condition owns the wavelength. A bending magnet's is the monochromator selection, used only when the magnet feeds the projection pipeline; LIGA takes the white beam.
- **Line:** `spectral_weights()` samples `SpectralShape::SincSquared` for undulators, with `bandwidth_pm()` = 0.8859 λ/(nN); bending magnets keep a Gaussian monochromator passband.
- **Power:** `average_power_w()` is the central-cone power of the selected undulator harmonic in its natural line. It is `None` for bending magnets, whose usable power depends on the beamline's horizontal acceptance; their per-mrad figures are derived quantities instead.
- **Coherence:** with `ring_beam` set, `transverse_coherence()` is the derived ζ_x ζ_y and the `CoherentGaussian` pupil is rebuilt through `sigma_from_coherence`. Without emittances the stored constant 0.2 is used. Bending magnets stay incoherent (`Conventional`, σ 0.8).
- **Ring beam:** the compact preset carries ε_x = 10 nm·rad, ε_y = 0.1 nm·rad and σ_E = 5 × 10⁻⁴, assumed values of the right order, not a machine.
- **Time structure:** quasi-CW, MHz bunch rates with sub-percent stability. Pulse metadata are `None` and `shot_to_shot_rms()` is 0, so there is no dose jitter, correctly. The engine's memory guard (`PupilSamplingTooDense`, [pipeline](../pipeline.md)) applies.
- **LIGA coupling:** `XraySpectrum::from_synchrotron` in [`deep_xray.rs`](../../crates/highuvlith-core/src/deep_xray.rs) reads `critical_energy_kev()`, which only bending magnets have, and samples S(E/E_c) through `physics::bm_universal_flux`. `bm_spectral_flux(E)` and `bm_flux_per_mrad(E)` serve direct callers.

The stored fields, and what consumes each one:

<!-- huv-table: fields -->

| Field | Used by | Status |
|---|---|---|
| `BendingMagnet`: `electron_energy_gev`, `field_t` | E_c → LIGA via `XraySpectrum::from_synchrotron`; γ and ρ → flux and power per mrad | live |
| `BendingMagnet`: `selected_wavelength_nm`, `mono_bandwidth_pm` | `wavelength_nm()` for projection imaging; `bandwidth_pm()` → spectral weights; mono photon rate | live |
| `Undulator`: `electron_energy_gev`, `period_mm`, `k`, `num_periods`, `harmonic` | derived resonance wavelength, B₀, F_n / Q_n → flux and power, line width 0.8859/(nN), odd-only guard | live |
| `ring_current_ma` | central-cone flux and power → `average_power_w()`; bending-magnet flux and power per mrad | live |
| `ring_beam`: `emittance_x_nm_rad`, `emittance_y_nm_rad`, `energy_spread_rel` | derived coherent fraction → `transverse_coherence()` and pupil; broadening ratio | live (optional) |
| `transverse_coherence_fraction`, `spectral_samples`, `illumination` | pupil σ at construction without a `ring_beam`; sample count; `intensity_at()` | live |
| emittance and energy-spread broadening of the flux and line | reported only | planned |

## Derived quantities

`derived_quantities()` reports the chain; `highuvlith simulate` prints it, and `derived_quantity(name)` reads one value in Python. For `compact_euv_undulator()`:

<!-- huv-table: fields -->

| Name | Value | Unit | Meaning |
|---|---|---|---|
| `photon_energy` | 91.80 | eV | hc/λ |
| `undulator_field` | 0.535 | T | B₀ = 2π m_e c K/(e λ_u) |
| `harmonic_factor_fn` | 0.368 | — | F_n(K) |
| `harmonic_factor_qn` | 0.552 | — | Q_n(K) |
| `central_cone_flux` | 1.58 × 10¹⁵ | photons/s/0.1%BW | πα N Q_n I/e |
| `central_cone_power` | 0.232 | W | `average_power_w()` |
| `total_undulator_power` | 21.04 | W | all harmonics, all angles |
| `coherent_fraction` | 0.0888 | — | ζ_x ζ_y = 0.0971 × 0.915, `transverse_coherence()` |
| `hvm_power_ratio` | 9.3 × 10⁻⁴ | — | line power / 250 W |

Through the [throughput model](index.md#dose-limited-throughput) the undulator's 0.232 W gives 0.67 wafers per hour at 30 mJ/cm².

<details markdown="1">
<summary>The other 11 of the undulator, and the bending magnet</summary>

<!-- huv-table: fields -->

| Name | Value | Unit | Meaning |
|---|---|---|---|
| `electron_gamma` | 1053.8 | — | Lorentz factor |
| `natural_bandwidth_first_zero` | 0.01 | — | 1/(nN) |
| `harmonic3_over_1` | 0.162 | — | flux of the third harmonic over the first |
| `harmonic5_over_1` | 0.0299 | — | flux of the fifth harmonic over the first |
| `on_axis_flux_density` | 3.72 × 10¹⁶ | photons/s/mrad²/0.1%BW | α N² γ² F_n I/e |
| `photon_rate` | 1.58 × 10¹⁶ | photons/s | photons in the natural line |
| `line_power_fraction` | 0.011 | — | line power / total undulator power |
| `coherent_fraction_x` | 0.0971 | — | ζ_x |
| `coherent_fraction_y` | 0.915 | — | ζ_y |
| `coherent_power` | 0.0206 | W | line power × coherent fraction |
| `energy_spread_broadening_ratio` | 0.1 | — | 2nσ_E/(1/nN) |

For `liga_bending_magnet()`:

<!-- huv-table: fields -->

| Name | Value | Unit | Meaning |
|---|---|---|---|
| `photon_energy` | 6199 | eV | at the monochromator selection |
| `critical_energy` | 6.234 | keV | E_c |
| `critical_wavelength` | 0.1989 | nm | hc/E_c |
| `bending_radius` | 5.56 | m | ρ = p/(eB) |
| `power_per_mrad` | 19.80 | W/mrad | all photon energies |
| `flux_per_mrad_at_selection` | 8.04 × 10¹² | photons/s/mrad/0.1%BW | flux at the selection |
| `mono_photon_rate_per_mrad` | 8.04 × 10¹² | photons/s/mrad | flux × passband |
| `mono_power_per_mrad` | 7.98 × 10⁻³ | W/mrad | power behind the monochromator |

</details>

## Use it in Python

The wavelength, the line, the flux and the coherence are all derived. The factories are in [`py_config.rs`](../../crates/highuvlith-py/src/py_config.rs).

<!-- verify-example -->
```python
from highuvlith import SourceConfig

src = SourceConfig.synchrotron_undulator(
    electron_energy_gev=0.538, period_mm=20.0, k=1.0, num_periods=100, harmonic=1,
    ring_current_ma=200.0, emittance_x_nm_rad=10.0, emittance_y_nm_rad=0.1,
    energy_spread_rel=5e-4,
)
print(f"{src.wavelength_nm:.4g} nm computed, {src.bandwidth_pm:.3g} pm sinc^2 FWHM")
print(f"{src.average_power_w:.3g} W in the line of "
      f"{src.derived_quantity('total_undulator_power'):.3g} W radiated")
print(f"coherent fraction {src.transverse_coherence_fraction:.3g} (an upper bound)")

compact = SourceConfig.synchrotron_compact_euv()        # the same machine as a preset
liga = SourceConfig.synchrotron_liga_bending_magnet()   # 2.5 GeV, 1.5 T, E_c = 6.23 keV
print(f"{liga.derived_quantity('power_per_mrad'):.3g} W/mrad of white beam, "
      f"usable power {liga.average_power_w}")
```

???+ success "Output"

    ```text
    13.51 nm computed, 120 pm sinc^2 FWHM
    0.232 W in the line of 21 W radiated
    coherent fraction 0.0888 (an upper bound)
    19.8 W/mrad of white beam, usable power None
    ```

## TOML keys

`beamline` selects which set of keys is accepted; where the two differ, the default is given as undulator / bending magnet. Complete configs are [`sim_synchrotron.toml`](../../examples/sim_synchrotron.toml) for the undulator, whose derived quantities `highuvlith simulate` prints and includes in the JSON output, and [`liga.toml`](../../examples/liga.toml) for the bending magnet with `highuvlith deep`. The key lists are `SYNCHROTRON_UNDULATOR_KEYS` and `SYNCHROTRON_BM_KEYS` in [`config.rs`](../../crates/highuvlith-cli/src/config.rs).

<!-- huv-table: fields -->

| Key | Default | Unit | Meaning |
|---|---|---|---|
| `type` | — | — | `"synchrotron"` |
| `beamline` | `"undulator"` | — | `"undulator"` or `"bending_magnet"` |
| `electron_energy_gev` | 0.538 / 2.5 | GeV | ring energy |
| `ring_current_ma` | 200 | mA | ring current, for absolute flux and power |
| `wavelength_nm` | derived / 0.2 | nm | undulator: cross-checked against the resonance (> 5 % is an error); bending magnet: the monochromator selection |
| `spectral_samples` | 5 | — | polychromatic samples |
| `period_mm` | 20 | mm | undulator: period λ_u |
| `undulator_k` | 1.0 | — | undulator: K |
| `num_periods` | 100 | — | undulator: periods N |
| `harmonic` | 1 | — | undulator: harmonic n, odd |
| `emittance_x_nm_rad` | 10, once either emittance is given | nm·rad | undulator: ring beam; giving either emittance derives the coherent fraction and the pupil |
| `emittance_y_nm_rad` | 0.1, once either emittance is given | nm·rad | undulator: ring beam |
| `electron_energy_spread_rel` | 5e-4 | — | undulator: ring beam; read only with an emittance |
| `field_t` | 1.5 | T | bending magnet: field B |
| `bandwidth_pm` | 0.2 | pm | bending magnet: monochromator passband |

<details markdown="1">
<summary>Validation — 35 tests</summary>

The model itself, in [`synchrotron.rs`](../../crates/highuvlith-core/src/source_models/synchrotron.rs):

<!-- huv-table: fields -->

| Test | What it pins | Tolerance |
|---|---|---|
| `test_undulator_wavelength_is_derived` | 13.5 nm from 538 MeV; doubling the energy quarters λ | 13.3–13.7 nm |
| `test_undulator_natural_bandwidth` | FWHM 0.8859 % = 119.65 pm, first zero at 1/(nN) | 1e-9 |
| `test_undulator_line_is_sinc_squared` | the line ≈ 0 at the first zero, half maximum at ±FWHM/2 | 5 % |
| `test_even_harmonic_rejected` | even harmonics are errors | — |
| `test_liga_bending_magnet_critical_energy` | E_c = 6.234 keV | 1e-3 |
| `test_bending_magnet_absolute_flux_and_power` | 19.797 W/mrad and 8.036 × 10¹² at 0.2 nm, linear in current | 1e-6 |
| `test_undulator_absolute_power` | 0.2324 W central cone, 21.04 W total, Q₃/Q₁ = 0.1623 | 1e-6 |
| `test_emittance_derived_coherence` | ζ = 0.08879, pupil σ 0.1678, 0.2 without a ring beam, broadening ratio 0.1 | 1e-9 |
| `test_undulator_has_no_bm_spectrum`, `test_undulator_coherent_gaussian_pupil` | no critical energy for an undulator; the pupil peaks on axis | — |
| `test_spectral_weights_sum_to_one` | the weights sum to one | 1e-12 |
| `test_legacy_toml_without_ring_beam_parses` | files without a ring beam keep 0.2 | exact |

The layers around it:

- **Physics:** 15 tests in `physics.rs` against scipy and mpmath fixtures. They pin the resonance, K, the Bessel branches, F_n/Q_n and their weak-field limits (F₁ → K², F₃ ∝ K⁶), Kim's constants, 632.69 W per GeV² T² m A, U₀ = 88.46 keV, E_c, the peak and the asymptote 2.1495 y^{1/3} of S(y), and the coherent-fraction limits.
- **Sampler:** `test_sinc_squared_line_shape` in `source.rs`.
- **CLI:** five tests in `config.rs` for the accepted type, the 5 % cross-check, the emittance fields, and the older and example TOML files.
- **Python:** `TestSynchrotron` (derived coherence, absolute flux and sinc² line, bending-magnet power per mrad) in `tests/python/test_sources_physics.py`, and `TestSynchrotronSource` in `test_sources.py`.

</details>

<details markdown="1">
<summary>Changes</summary>

**Line shape, flux and power.** The undulator line used to be a Gaussian of FWHM λ/(nN). It is now the true sinc² with FWHM 0.8859 λ/(nN), so the compact preset's bandwidth moved from 135 pm to 119.65 pm. `ring_current_ma`, previously documentary, now sets the central-cone flux and power, and `average_power_w()` returns the line power for undulators (previously `None`).

**Derived coherence.** `compact_euv_undulator()` gained the illustrative compact-ring beam, so its coherence changed from 0.2 to 0.0888 and its pupil σ from 0.112 to 0.168. `SynchrotronSource::undulator(...)` and the Python `synchrotron_undulator()` without emittances keep 0.2. Struct literals must set `ring_beam: None`; the fields LIGA reads are unchanged.

**Kostroun accuracy.** This page used to claim ~10⁻¹⁰ accuracy for the step h = 0.5; checked against 30-digit mpmath quadrature it was ~10⁻⁸ near the peak and 7 × 10⁻⁴ at y = 10. The step is now h = 0.25 (relative error below 10⁻¹⁴ for 0.01 ≤ y ≤ 3). LIGA spectra moved by < 10⁻⁷ for y ≤ 1 and < 10⁻⁶ at y = 3.

</details>

## See also

- **Sources:** [XFEL](xfel.md), the deliberate contrast: a gap-tunable set-point instead of a fixed-K resonance; [SSMB](ssmb.md) and [LPA-FEL](lpa-fel.md), the other accelerator concepts; [X-ray tube](xray-tube.md) and [Betatron](betatron.md), the laboratory white beams
- **Process:** [LIGA deep X-ray](../processes/liga-deep-xray.md), what the white beam exposes
- **Outlook:** [Accelerator light sources](../future/accelerator-light-sources.md#the-bar-to-clear-power-at-intermediate-focus), [Beyond EUV](../future/beyond-euv.md)
- **Setup:** [Throughput](index.md#dose-limited-throughput), [TOML configuration](../configuration.md), [`sim_synchrotron.toml`](../../examples/sim_synchrotron.toml)

## References

1. V. O. Kostroun, "Simple numerical evaluation of modified Bessel functions of fractional order," *Nucl. Instrum. Methods* **172**, 371 (1980).
2. K.-J. Kim, "Characteristics of synchrotron radiation," *AIP Conf. Proc.* **184**, 565 (1989); X-ray Data Booklet (LBNL), section 2.1; D. Attwood, *Soft X-Rays and Extreme Ultraviolet Radiation* (Cambridge University Press, 1999); J. A. Clarke, *The Science and Technology of Undulators and Wigglers* (Oxford Univ. Press, 2004).
3. V. Saile et al. (eds.), *LIGA and its Applications*, Advanced Micro & Nanosystems vol. 7 (Wiley-VCH, 2009).
4. F. Scholze et al., PTB EUV radiometry at BESSY II, *Proc. SPIE* (2001).
5. P. Naulleau et al., EUV interferometry at the Advanced Light Source (1999).

**Where next:** ← [Discharge-produced plasma](dpp.md) · [XFEL](xfel.md) → · Related: [LIGA deep X-ray](../processes/liga-deep-xray.md) · [Accelerator light sources](../future/accelerator-light-sources.md) · [Capability matrix](../capability-matrix.md#light-sources)
