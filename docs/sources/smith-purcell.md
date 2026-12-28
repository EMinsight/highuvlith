---
description: "The Smith–Purcell free-electron grating source: exact dispersion, tuning and evanescent-coupling kinematics for an EUV preset that has never been demonstrated, with a power estimate kept explicitly order-of-magnitude."
---

# Smith–Purcell

**Status:** 🧪 Theoretical — the emission kinematics are exact, but EUV emission is undemonstrated (measured only to ~230 nm); the power is an order-of-magnitude estimate with an assumed coupling: sub-nW emitted at the structure, ≥ 10¹¹ below HVM · [matrix](../capability-matrix.md#light-sources)

<p class="huv-lead">An electron passing a periodic grating radiates at a wavelength set by its velocity, the period and the viewing angle (Smith &amp; Purcell 1953). Emission has been demonstrated only down to ~230 nm, and the preset's 0.67 nW emitted at the structure sits ≥ 10¹¹ below HVM. <code>SmithPurcellSource</code> makes the kinematics exact and the power gap explicit. Use it for tuning studies, not as an EUV power source.</p>

<div class="huv-physics" markdown>

<figure markdown="span">

![Three lanes: a storage ring feeds a bending magnet or an undulator whose sinc-squared line and coherent fraction set a coherent-core pupil; a 100 TW laser drives a wakefield bunch that lases in an undulator only if its energy spread is below rho; a keV electron skims a grating (Smith-Purcell).](../assets/images/diagrams/sources-cluster-accelerator-light.svg#gh-light-mode-only)
![Three lanes: a storage ring feeds a bending magnet or an undulator whose sinc-squared line and coherent fraction set a coherent-core pupil; a 100 TW laser drives a wakefield bunch that lases in an undulator only if its energy spread is below rho; a keV electron skims a grating (Smith-Purcell).](../assets/images/diagrams/sources-cluster-accelerator-dark.svg#gh-dark-mode-only)

<figcaption><strong>Ring, wakefield and grating: three electron-beam routes to EUV light.</strong> Only the undulator's pupil follows from the machine: the ring's emittance, measured against λ/4π, sets its coherent core. The other two lanes use a pupil the user chooses. The 25 nm FEL preset is a projection without practical gain at its 1 % energy spread; Smith–Purcell light is undemonstrated in the EUV. <em>Schematic, not to scale.</em></figcaption>
</figure>

<!-- huv-table: stack -->

| What is modelled | Grade | Dominant approximation | Details |
|---|---|---|---|
| Smith–Purcell free-electron grating | 🧪 Theoretical | α·ε·N·exp(−h/h_int) photons per electron with ε = 10⁻³ assumed; no grating-efficiency theory, no angular pattern | [Key equations](#key-equations) |
| Machine-parameter physics layer | ✅ Implemented | the dispersion relation, tuning limits, h_int and the quadrature line width, fixture-tested | [Derived quantities](#derived-quantities) |
| Illumination pupil fills | ✅ Implemented | a user-chosen top-hat fill; the source's coherence is not modelled | [What the model does](#what-the-model-does) |
| Dose-limited wafer throughput | 🔶 Simplified | 13.5 nm selects the EUV-like optics train; the sub-nW estimate gives ≈ 2 × 10⁻⁹ wafers per hour | [Throughput](index.md#dose-limited-throughput) |

</div>

<div class="huv-glance" markdown>

| Property | Value |
|---|---|
| Wavelength | 13.5 nm at 90° from 30 keV electrons and a derived 4.433 nm period; tunable 9.1–17.9 nm by angle |
| Band / class | accelerator EUV concept; Δλ/λ = 1.05 % (quadrature of 1/(mN), collection angle, energy spread) |
| Coherence → pupil | top-hat σ 0.7 (user choice); coherence not modelled (ζ = 0) |
| Power | 0.67 nW emitted at the structure for 10 nA with ε = 10⁻³ (assumed); 0.67 µW at ideal coupling; 3.7 × 10¹¹ times short of 250 W |
| Presets | `smith_purcell()` (13.5 nm, 30 keV, 90°), `smith_purcell(grating_period_nm=0.335)` (vdW-crystal period, 1.02 nm) |
| Compare with | [Inverse Compton](inverse-compton.md) · [SSMB](ssmb.md) · [Synchrotron](synchrotron.md) |

**Same thing elsewhere:** Python `SourceConfig.smith_purcell()` · TOML `[source] type = "smith_purcell"` · CLI `highuvlith sources --family smith_purcell` · GUI Source panel

</div>

<details markdown="1">
<summary>Flowchart — how the light is made</summary>

```mermaid
flowchart TD
    A["Electron beam<br/><i>SEM/TEM class<br/>1–300 keV, nA–µA</i>"] --> B["Evanescent field<br/><i>reach h_int = βγλ/4π<br/>(sub-nm at EUV)</i>"]
    B --> C["Periodic structure<br/><i>period a, N periods<br/>(grating, multilayer,<br/>vdW crystal planes)</i>"]
    C --> D["Radiation at every period<br/><i>in phase only at<br/>λ = (a/m)(1/β − cos θ)</i>"]
    D --> E["Angle-tuned emission<br/><i>Δλ/λ ≥ 1/(mN)<br/>sub-nW (estimate)</i>"]
```

</details>

## Key equations

An electron moving past or through a periodic structure radiates at every period, and the contributions add in phase only at the Smith–Purcell wavelength. One device is therefore tunable by angle, beam energy or period, with no resonator and no population inversion. Pushing this "free-electron grating" into the EUV with the keV beams of electron microscopes requires nanometre and sub-nanometre periods.

**Dispersion.** For diffraction order m and observation angle θ from the electron direction, with $\gamma = 1 + T/(m_e c^2)$ and β = √(1 − γ⁻²):

```math
\lambda = \frac{a}{m}\left(\frac{1}{\beta} - \cos\theta\right)
```

The angle tunes the line from the forward limit (a/m)(1/β − 1) to the backward limit (a/m)(1/β + 1), with slope dλ/dθ = (a/m) sin θ.

**Evanescent coupling.** The electron's field component at frequency ω decays transversely as exp[−ωx/(βγc)], so the intensity radiated from a structure at impact height h scales as exp(−h/h_int) with

```math
h_\text{int} = \frac{\beta\gamma\lambda}{4\pi}
```

For 13.5 nm from 30 keV electrons h_int is 0.37 nm. EUV emission from a beam passing *above* a grating is therefore exponentially suppressed (h = 5 nm costs ~10⁻⁶), and practical short-wavelength schemes traverse the structure instead.

**Power** is an order-of-magnitude estimate, not a grating-efficiency calculation. The yield Y per electron and the emitted power are

```math
Y = \alpha\,\varepsilon\,N\,e^{-h/h_\text{int}}, \qquad P = \frac{I}{e}\,Y\,\frac{hc}{\lambda}
```

The α photons per electron per period is what order-unity coupling gives, the same α-scale yield per period as an undulator with K ~ 1. The factor ε ≤ 1 lumps the grating form factor, absorption and beam overlap. Its default ε = 10⁻³ is an optimistic assumption: it gives ~4.6 × 10⁶ photons/s per nA, about 5 × 10⁴ times the measured van-der-Waals X-ray yield, and realistic EUV couplings are unknown. The value at ε = 1 and h = 0 is reported as the ideal coupling *of this estimate*, a heuristic scale and not a rigorous limit.

<details markdown="1">
<summary>Full formulas</summary>

The line width is a quadrature of the finite number of periods, the collection angle Δθ and the electron energy spread ΔT/T:

```math
\begin{aligned}
\left(\frac{\Delta\lambda}{\lambda}\right)^2 &= \left(\frac{1}{mN}\right)^2 + \left(\frac{\sin\theta\,\Delta\theta}{1/\beta - \cos\theta}\right)^2 \\[.7em]
&\quad + \left(\frac{1}{\beta^2\gamma^2}\,\frac{\gamma-1}{\gamma}\,\frac{\Delta T}{T}\,\frac{1/\beta}{1/\beta - \cos\theta}\right)^2
\end{aligned}
```

As β → 1 at θ = 90°, λ → a/m. The vdW-crystal anchor (~80 photons/s per nA) is about 1.3 × 10⁻⁸ photons per electron.

</details>

## Real machines

Two measured anchors set the scale: Smith–Purcell emission down to ~230 nm, and free-electron X-rays from the atomic planes of van-der-Waals crystals at ~80 photons/s per nA [2]. The obstacle is power. The electron's field at EUV frequencies reaches only a fraction of a nanometre from its path, beam currents are nA–µA, and even ideal coupling yields of order α photons per electron per period.

<!-- huv-table: stack -->

| Quantity | Typical range | Provenance |
|---|---|---|
| Electron energy | 1–30 keV (SEM), 60–300 keV (TEM) | instrument classes |
| Beam current | nA to µA | order of magnitude |
| Structure period | ≳ tens of nm (nanofabricated gratings); ~0.3 nm (crystal planes, e.g. graphite 0.335 nm) | order of magnitude |
| Shortest demonstrated Smith–Purcell wavelength | ~230 nm | measured (Ye et al. 2019) |
| vdW-crystal free-electron X-ray yield | ~80 photons/s per nA | measured (Huang et al. 2023) |

In the model, every power number is the estimate with the assumed ε = 10⁻³. The EUV preset is `euv_13nm5` (m = 1, θ = 90°, N = 100); the vdW-scale case is `new(30, 0.335, 1, 90)`:

<!-- huv-table: stack -->

| Step | EUV preset | vdW-scale case |
|---|---|---|
| Electron energy | 30 keV, β = 0.328 | 30 keV, β = 0.328 |
| Period | 4.433 nm (derived) | 0.335 nm |
| Emission | 13.5 nm | 1.020 nm (1.2 keV) |
| Interaction height h_int | 0.373 nm | 0.028 nm |
| Photons per electron | 7.3 × 10⁻⁴ | 7.3 × 10⁻⁴ |
| Power at 10 nA | 0.67 nW | 8.9 nW |
| Power at ideal coupling | 0.67 µW | 8.9 µW |
| Gap to 250 W | 3.7 × 10¹¹ times | 2.8 × 10¹⁰ times |

The measured vdW anchor at that photon energy and 10 nA is ≈ 0.16 pW, about 5 × 10⁴ below the estimate and ~10¹⁵ below 250 W. Depending on the coupling, the estimates span sub-pW to nW, which is 10¹¹–10¹⁵ below the HVM class; even the ideal-coupling value is ~4 × 10⁸ below it.

<figure markdown="span">

![The Smith–Purcell preset and a crystal-period case on a log power axis: the ideal-coupling scale, the estimate at an assumed coupling of 0.001, and the measured van-der-Waals-crystal yield, which the crystal-period estimate exceeds by about fifty thousand times.](../assets/images/sim/sources-power-chain-smith-purcell-light.png#gh-light-mode-only)
![The Smith–Purcell preset and a crystal-period case on a log power axis: the ideal-coupling scale, the estimate at an assumed coupling of 0.001, and the measured van-der-Waals-crystal yield, which the crystal-period estimate exceeds by about fifty thousand times.](../assets/images/sim/sources-power-chain-smith-purcell-dark.png#gh-dark-mode-only)

<figcaption><strong>Sub-nanowatts, and the measured anchor is fifty thousand times lower still.</strong> The power estimate is photons per electron α·ε·N·exp(−h/h_int) × beam current × photon energy with ε = 10⁻³ assumed; the measured van-der-Waals-crystal X-ray yield (~80 photons/s per nA) sits about 5 × 10⁴ below the estimate at the crystal period. Smith–Purcell emission has been demonstrated only to ~230 nm. <em>Model: Smith–Purcell free-electron grating 🧪.</em></figcaption>
</figure>

## What the model does

<figure markdown="span">

![Left, Smith–Purcell wavelength against observation angle for a 4.43 nm period at 30 and 100 keV, 13.5 nm at the 90° design point; right, the evanescent coupling exp(−h/h_int) falling to about 10⁻⁶ at 5 nm for the preset's 0.37 nm reach and far faster for a 0.028 nm reach.](../assets/images/sim/sources-smith-purcell-tuning-light.png#gh-light-mode-only)
![Left, Smith–Purcell wavelength against observation angle for a 4.43 nm period at 30 and 100 keV, 13.5 nm at the 90° design point; right, the evanescent coupling exp(−h/h_int) falling to about 10⁻⁶ at 5 nm for the preset's 0.37 nm reach and far faster for a 0.028 nm reach.](../assets/images/sim/sources-smith-purcell-tuning-dark.png#gh-dark-mode-only)

<figcaption><strong>The kinematics are exact; the reach is the problem.</strong> (a) One grating, its period derived for 13.5 nm at 90° from 30 keV electrons, is tuned by angle and electron energy: 100 keV gives 8.1 nm. (b) The field that couples to it fades within a fraction of a nanometre, so a beam 5 nm above the grating loses a factor of about a million. <em>Model: Smith–Purcell free-electron grating 🧪 (✅ kinematics; the sub-nW power estimate with its assumed coupling is not drawn).</em></figcaption>
</figure>

`SmithPurcellSource` in [`smith_purcell.rs`](../../crates/highuvlith-core/src/source_models/smith_purcell.rs) implements `LithographySource`:

- **Wavelength:** derived. `wavelength_nm()` evaluates the Smith–Purcell condition at `observation_angle_deg`; `wavelength_at_angle_nm(θ)`, `tuning_range_nm()` and `tuning_slope_nm_per_deg()` expose the tuning.
- **Constructors:** `for_wavelength(target, T, m, θ)` inverts the relation for the period, the derived direction, like [inverse Compton](./inverse-compton.md). `euv_13nm5()` is `for_wavelength(13.5, 30.0, 1, 90.0)`.
- **Line:** `bandwidth_pm()` applies the quadrature line width and `spectral_weights()` samples a Gaussian line. The line is narrow, so the imaging path is formally usable; the model's point is the power, not the image.
- **Power:** `average_power_w()` is `emitted_power_w()`, the power at the structure. `interaction_height_nm()`, `coupling_factor()`, `photons_per_electron()`, `photon_rate()` and `ideal_coupling_power_w()` expose the steps.
- **Pupil:** a user choice, `Conventional { sigma: 0.7 }` by default. Coherence is not modelled (`transverse_coherence()` is 0), and there is no pulse structure, so no dose-jitter term.
- **Not modelled:** the grating-profile efficiency (van den Berg / surface-current theories); the angular emission pattern (one angle only); beam energy loss, scattering and absorption inside a penetrated structure; crystal-lattice physics (coherent bremsstrahlung, parametric X-rays) beyond the shared kinematics.

The stored fields, and what consumes each one:

<!-- huv-table: fields -->

| Field | Used by | Status |
|---|---|---|
| `electron_energy_kev` | β, γ → wavelength, h_int, line width | live |
| `grating_period_nm`, `diffraction_order`, `observation_angle_deg` | wavelength, tuning, 1/(mN) and angular widths | live |
| `num_periods`, `beam_current_na` | photon yield; photon rate and power | live |
| `impact_height_nm`, `coupling_efficiency` | evanescent factor exp(−h/h_int); photon yield (ε assumed) | live |
| `collection_half_angle_mrad`, `electron_energy_spread_rel` | angular and energy-spread line-width terms | live |
| `spectral_samples`, `illumination` | spectral sampling density; `intensity_at()` pupil fill | live |
| grating-profile efficiency, angular pattern | — | planned |

## Derived quantities

`derived_quantities()` reports these values for the `euv_13nm5` preset; `highuvlith simulate` prints them, and `derived_quantity(name)` reads one in Python.

<!-- huv-table: fields -->

| Name | Value | Unit | Meaning |
|---|---|---|---|
| `electron_beta` | 0.328 | — | v/c from the beam energy |
| `tuning_min_wavelength_nm` | 9.07 | nm | forward emission limit |
| `tuning_max_wavelength_nm` | 17.9 | nm | backward emission limit |
| `interaction_height_nm` | 0.373 | nm | evanescent 1/e height βγλ/4π |
| `photons_per_electron` | 7.30 × 10⁻⁴ | photons | order-of-magnitude α·ε·N·exp(−h/h_int), ε assumed |
| `photon_rate_per_na` | 4.55 × 10⁶ | photons s⁻¹ nA⁻¹ | its note carries the measured vdW and Smith–Purcell anchors |
| `emitted_power_w` | 6.70 × 10⁻¹⁰ | W | the estimate at the assumed coupling |
| `ideal_coupling_power_w` | 6.70 × 10⁻⁷ | W | ε = 1, h = 0 (heuristic scale, not a limit) |
| `hvm_power_gap` | 3.73 × 10¹¹ | — | 250 W / this estimate |

<details markdown="1">
<summary>The other 6 derived quantities</summary>

<!-- huv-table: fields -->

| Name | Value | Unit | Meaning |
|---|---|---|---|
| `emitted_wavelength_nm` | 13.5 | nm | (a/m)(1/β − cos θ) |
| `photon_energy_ev` | 91.84 | eV | hc/λ |
| `tuning_slope_nm_per_deg` | 0.0774 | nm/deg | (a/m) sin θ |
| `evanescent_coupling_factor` | 1 | — | exp(−h/h_int), here h = 0 |
| `photon_rate` | 4.55 × 10⁷ | photons/s | (I/e) × photons per electron |
| `relative_bandwidth` | 0.0105 | — | the quadrature line width |

</details>

## Use it in Python

<!-- verify-example -->
```python
import highuvlith as huv

sp = huv.SourceConfig.smith_purcell()  # 13.5 nm from 30 keV electrons, period derived
dq = {name: value for name, value, *_ in sp.derived_quantities()}
print(f"{sp.wavelength_nm} nm, {sp.average_power_w:.3g} W at the assumed coupling")
print(f"{dq['ideal_coupling_power_w']:.3g} W at ideal coupling")
print(f"{dq['photon_rate_per_na']:.3g} photons/s per nA, "
      f"gap to 250 W: {dq['hvm_power_gap']:.3g} x")

vdw = huv.SourceConfig.smith_purcell(grating_period_nm=0.335)  # graphite-like period
print(f"{vdw.wavelength_nm:.3g} nm from a 0.335 nm period")
```

???+ success "Output"

    ```text
    13.5 nm, 6.7e-10 W at the assumed coupling
    6.7e-07 W at ideal coupling
    4.55e+06 photons/s per nA, gap to 250 W: 3.73e+11 x
    1.02 nm from a 0.335 nm period
    ```

## TOML keys

Give either the target `wavelength_nm`, from which the period is derived, or `grating_period_nm`, from which the wavelength is derived. The Python factory calls the target `target_wavelength_nm`, as the [inverse Compton](./inverse-compton.md) factory does. A complete config is [`sim_smith_purcell.toml`](../../examples/sim_smith_purcell.toml).

<!-- huv-table: fields -->

| Key | Default | Unit | Meaning |
|---|---|---|---|
| `type` | — | — | `"smith_purcell"` |
| `wavelength_nm` | 13.5 | nm | the target; with a period, a cross-check within 5 % |
| `grating_period_nm` | derived | nm | structure period a |
| `electron_energy_kev` | 30 | keV | beam energy T |
| `diffraction_order` | 1 | — | order m |
| `observation_angle_deg` | 90 | deg | angle θ from the electron direction, inside (0, 180) |
| `num_periods` | 100 | — | periods N |
| `beam_current_na` | 10 | nA | beam current |
| `impact_height_nm` | 0 | nm | height h of the beam above the structure |
| `coupling_efficiency` | 1e-3 | — | ε, assumed (EUV emission is undemonstrated) |
| `collection_half_angle_mrad` | 10 | mrad | angular term of the line width |
| `electron_energy_spread_rel` | 1e-4 | — | energy term of the line width |
| `spectral_samples` | 5 | — | samples of the line |

<details markdown="1">
<summary>Validation — 10 tests</summary>

The first seven tests are in [`smith_purcell.rs`](../../crates/highuvlith-core/src/source_models/smith_purcell.rs), with fixtures from an independent NumPy evaluation.

<!-- huv-table: fields -->

| Test | What it pins |
|---|---|
| `test_electron_kinematics_fixture` | γ and β at 30 and 100 keV |
| `test_dispersion_relation_fixture` | period 4.433078 nm; λ(45°) = 10.36534 nm; second order halves λ; the 0.335 nm lattice gives 1.020171 nm |
| `test_tuning_range_and_limits` | the forward and backward limits |
| `test_interaction_height_and_evanescent_suppression` | h_int = 0.373484 nm; exp(−5/h_int) < 2 × 10⁻⁶ |
| `test_power_estimate_fixture_and_hvm_gap` | 7.2974 × 10⁻⁴ photons per electron, 0.67019 nW, 0.67019 µW ideal, gap 3.7303 × 10¹¹; 4.5546 × 10⁶ photons/s per nA = 5.69 × 10⁴ × the vdW anchor |
| `test_bandwidth_fixture` | 1.05255 % |
| `test_validation` | non-physical fields are errors |
| CLI `test_smith_purcell_period_or_target` | the two ways of giving the wavelength |
| Python `TestSmithPurcell`, and the imaging smoke test | the bindings (`tests/python/test_sources_new.py`) |

</details>

## See also

- **Sources:** [Inverse Compton](inverse-compton.md) and [SSMB](ssmb.md), the other electron-beam concepts; [Synchrotron](synchrotron.md), the undulator, whose yield per period sets the α scale; [all source families](index.md) for the trait contract and the throughput model
- **Outlook:** [Quantum and exotic lithography](../future/quantum-and-exotic.md)
- **Setup:** [TOML configuration](../configuration.md), [`sim_smith_purcell.toml`](../../examples/sim_smith_purcell.toml)

## References

1. S. J. Smith and E. M. Purcell, "Visible light from localized surface charges moving across a grating," *Phys. Rev.* **92**, 1069 (1953).
2. Measured anchors (hedged, author + year): Ye et al. (2019), shortest demonstrated Smith–Purcell wavelength ~230 nm; Huang et al. (2023), van-der-Waals-crystal free-electron X-rays, ~80 photons/s per nA.

**Where next:** ← [Inverse Compton](inverse-compton.md) · [High-harmonic generation](hhg.md) → · [Sources](index.md) · [Quantum and exotic lithography](../future/quantum-and-exotic.md)
