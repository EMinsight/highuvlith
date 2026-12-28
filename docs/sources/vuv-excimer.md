---
description: "The F₂ 157.63 nm excimer laser the framework was built around, and the hypothetical Ar₂ 126 nm preset: line shape, pupil fill, pulse-metadata power and photon budget, with the bandwidth-through-CaF₂ problem made visible."
---

# VUV excimer

**Status:** ✅ Implemented (🧪 Ar₂) — the F₂ line shape, pupil fill, power arithmetic and photon budget are live and test-pinned; the Ar₂ 126 nm preset is a hypothetical line-narrowed laser and says so; F₂ gives 40 W of laser output · [matrix](../capability-matrix.md#light-sources)

<p class="huv-lead">The F₂ laser at 157.63 nm was the industry's post-193 nm candidate until 2003, when water-immersion ArF displaced it; it is this framework's founding use case. At 157 nm every lens element is CaF₂, so laser bandwidth turns directly into axial chromatic blur. The F₂ preset gives 40 W of laser output; the Ar₂ 126 nm preset is a what-if. Use it for chromatic-blur and photon-budget studies, not for excimer coherence or dose jitter, which the model leaves at zero.</p>

<div class="huv-physics" markdown>

<figure markdown="span">

![Two lanes to a top-hat pupil of sigma 0.7: a pulsed Kr/Ar/F2 discharge forms the excimer, a prism-and-grating module narrows the line to the E95 bandwidth and a silica or CaF2 lens follows; an Hg arc lamp and an interference filter isolate the g, h or i line.](../assets/images/diagrams/sources-cluster-excimer-light.svg#gh-light-mode-only)
![Two lanes to a top-hat pupil of sigma 0.7: a pulsed Kr/Ar/F2 discharge forms the excimer, a prism-and-grating module narrows the line to the E95 bandwidth and a silica or CaF2 lens follows; an Hg arc lamp and an interference filter isolate the g, h or i line.](../assets/images/diagrams/sources-cluster-excimer-dark.svg#gh-dark-mode-only)

<figcaption><strong>Two UV lanes, one top-hat pupil.</strong> The lamp's line is nanometres wide and needs a lens corrected for colour; the laser's is narrowed to picometres, which a lens of silica or CaF₂ can focus. For imaging, each source is a line and a pupil fill: the discharge, the arc and the narrowing are not simulated. <em>Schematic, not to scale.</em></figcaption>
</figure>

<!-- huv-table: stack -->

| What is modelled | Grade | Dominant approximation | Details |
|---|---|---|---|
| F₂ line, pupil fill, pulse-metadata power, photon budget | ✅ Implemented (🧪 Ar₂) | only the 157.63 nm line of the doublet; Ar₂ is a hypothetical 5 pm line | [Key equations](#key-equations) |
| Chromatic blur through a CaF₂ singlet | ✅ Implemented | linear axial chromatic coefficient (15 nm per pm by default) in the optics, not the source | [Optics](../optics.md) |
| Wafers per hour from laser output | 🔶 Simplified | one refractive-column transmission, lumped overheads | [Throughput](index.md#dose-limited-throughput) |
| Excimer coherence, dose jitter, the Ar₂* continuum | not modelled | trait defaults 0; no line-narrowing physics | [What the model does](#what-the-model-does) |

</div>

<div class="huv-glance" markdown>

| Property | Value |
|---|---|
| Wavelength | 157.63 nm (the strong line of the F₂ doublet, fixed); 126.0 nm (Ar₂* second-continuum centre) |
| Band / class | F₂: discharge-pumped excimer laser, Lorentzian 1.1 pm FWHM (E95 13.98 pm); Ar₂: 5 pm, never demonstrated |
| Coherence → pupil | multimode, trait default 0 → top-hat σ (your choice; 0.5–0.8 typical) |
| Power | laser output: F₂ 10 mJ × 4 kHz = 40 W; Ar₂ 5 mJ × 1 kHz = 5 W (what-if) |
| Presets | `f2_laser(sigma)`, `ar2_laser(sigma)`; `SourceConfig(wavelength_nm=…, sigma_outer=…, bandwidth_pm=…)` for a custom VUV line |
| Compare with | [DUV/UV heritage](duv-heritage.md) · [LPP](lpp.md) · [The 157 nm detour](../history/157nm-detour.md) |

**Same thing elsewhere:** Python `SourceConfig.f2_laser(sigma=0.7)` · TOML `[source] type = "vuv"` + `preset = "f2"` · CLI `highuvlith sources --family vuv` · GUI Source panel · physics → [Pipeline](../pipeline.md#stage-1--source)

</div>

<details markdown="1">
<summary>Flowchart — how the light is made</summary>

```mermaid
flowchart TD
    HV["Pump, F₂<br/><i>pulsed discharge, ~ns rise time,<br/>~1 bar of He/Ne buffer + ~0.1 % F₂</i>"] --> F2K["Upper state<br/><i>electron impact:<br/>F₂ + e → F₂* (D′ state)</i>"]
    EB["Pump, Ar₂<br/><i>intense e-beam into<br/>high-pressure, high-purity Ar</i>"] --> ARK["Upper state<br/><i>Ar + e → Ar*, then three-body<br/>Ar* + 2Ar → Ar₂* + Ar</i>"]
    F2K --> F2E["Bound-bound emission<br/><i>F₂ D′ → A′,<br/>157.52 / 157.63 nm doublet</i>"]
    ARK --> ARE["Bound-free emission<br/><i>Ar₂* second continuum,<br/>~126 nm, ~5–10 nm FWHM</i>"]
    F2E --> DEL["Delivery<br/><i>line selection / narrowing,<br/>CaF₂ optics, N₂ or vacuum purge</i>"]
    ARE -. "pm-class narrowing:<br/>never demonstrated" .-> DEL
```

</details>

## Key equations

VUV lithography (120–160 nm) is the deepest optical regime reachable with refractive projection optics. The Ar₂ excimer at 126 nm marks the practical short end of transmissive optics, as a what-if only: 126 nm lithography never left laboratory discussion. No second lens material exists for achromatization, so polychromatic simulation is the point rather than an option. Three more things make the regime hard:

- CaF₂ is intrinsically birefringent at 157 nm [4].
- O₂ and water absorb below ~185 nm, so there is vacuum or N₂ purge everywhere and no workable organic pellicle.
- Conventional resists are opaque (fluoropolymers were needed), and the 7.9 eV photon opens new photochemistry.

**The emitters.** F₂ lases on a bound–bound molecular transition, a narrow doublet. Ar₂* is a true excimer whose ground state is repulsive: population inversion is automatic because the lower state dissociates in picoseconds, but the emission is a broad continuum (~5–10 nm FWHM). The photon energy follows from the wavelength:

```math
E_\gamma = \frac{hc}{\lambda} = \frac{1239.84\ \text{eV·nm}}{157.63\ \text{nm}} = 7.87\ \text{eV},
\qquad
\frac{1239.84}{126.0} = 9.84\ \text{eV}
```

**Line shape.** Spectral weights come from the shared `evaluate_spectral_weights` helper: N samples over λ₀ ± 2.5 Δλ_FWHM, weighted by the line shape and normalized to sum to 1. The default is the Lorentzian that matches excimer line profiles:

```math
w(\lambda) \;\propto\; \frac{\gamma^2}{(\lambda-\lambda_0)^2 + \gamma^2},
\qquad \gamma = \tfrac{1}{2}\,\Delta\lambda_{\mathrm{FWHM}}
```

Its heavy tails are why the vendor E95 of the 1.1 pm preset is 13.98 pm (12.7 × FWHM). A Gaussian would give 1.66 × FWHM, the convention the [heritage presets](duv-heritage.md#key-equations) use.

<figure markdown="span">

![Gaussian, Lorentzian and sinc-squared lines at equal full width at half maximum over bars for their 95 percent-energy intervals of 1.66, 12.7 and 4.68 widths; below, the five sampled spectral weights of the ArF preset over a Gaussian and of the F2 preset over a Lorentzian, in picometre offsets.](../assets/images/sim/sources-line-shapes-e95-light.png#gh-light-mode-only)
![Gaussian, Lorentzian and sinc-squared lines at equal full width at half maximum over bars for their 95 percent-energy intervals of 1.66, 12.7 and 4.68 widths; below, the five sampled spectral weights of the ArF preset over a Gaussian and of the F2 preset over a Lorentzian, in picometre offsets.](../assets/images/sim/sources-line-shapes-e95-dark.png#gh-dark-mode-only)

<figcaption><strong>Why a vendor E95 is not the model's FWHM.</strong> (a) At equal FWHM the 95 %-energy interval is 1.66 FWHM for a Gaussian, 4.68 for the undulator sinc² and 12.7 for a Lorentzian, as <code>e95_bandwidth</code> reports. (b, c) <code>spectrum()</code> samples five points over ±2.5 FWHM of the ArF preset's 0.2 pm Gaussian and the F₂ preset's 1.1 pm Lorentzian, as parameterized, not measured. <em>Model: excimer sources ✅.</em></figcaption>
</figure>

**Why the Ar₂ preset is hypothetical.** Laser action on the Ar₂* second continuum has only been demonstrated with intense relativistic electron-beam pumping of high-pressure argon, as a broad, low-repetition-rate emitter; discharge- and barrier-pumped Ar₂* sources are incoherent excimer *lamps* [3]. A kHz, mJ-class Ar₂ laser line-narrowed from a ~5–10 nm continuum to 5 pm, a factor of order 10³, has never been built. The preset is a what-if for imaging studies at 126 nm, and the model says so: its `relative_bandwidth` carries that caveat and it reports `demonstrated = 0`.

## Real machines

<!-- huv-table: stack -->

| Machine or measurement | Wavelength | Value | Provenance | Reference |
|---|---|---|---|---|
| MIT Lincoln Laboratory 157 nm demonstration (1997) | 157.63 nm | features down to 80 nm | measured | Bloomstein et al. [1] |
| F₂ Micrascan VII (2003), NA 0.75 | 157.63 nm | CD 100 nm; the only step-and-scan class reached | reported | Bruning [7] |
| Lithography-class F₂ laser | 157.63 nm | ~1 pm line-selected single line | reported | Bloomstein et al. [1]; Ishchenko et al. [2] |
| Ar₂* second continuum (e-beam-pumped laser; DBD lamps) | ~126 nm | ~5–10 nm FWHM; no rep-rated laser | measured | Kogelschatz [3] |

The programme that followed the 1997 demonstration reached step-and-scan hardware. Then Intel dropped 157 nm from its roadmap in May 2003, TSMC cancelled its orders in October 2003 and backed water immersion (193 nm in water has an effective wavelength of ~134 nm [5]), and 157 nm work stopped in 2004 [6]. [The 157 nm detour](../history/157nm-detour.md) tells the story. The materials layer of the regime, the mature VUV n,k database (126–160 nm), is on [materials](../materials.md).

The two presets are quoted as laser output. `f2_laser` is a 1.1 pm Lorentzian line with 10 mJ × 4 kHz = 40 W; `ar2_laser` is the what-if, with 5 pm and 5 mJ × 1 kHz = 5 W.

<figure markdown="span">

![The F₂ preset and the hypothetical Ar₂ preset on a log power axis: 40 W and 5 W of laser output become 11 W and 1.4 W on the wafer through the refractive column's transmission.](../assets/images/sim/sources-power-chain-vuv-light.png#gh-light-mode-only)
![The F₂ preset and the hypothetical Ar₂ preset on a log power axis: 40 W and 5 W of laser output become 11 W and 1.4 W on the wafer through the refractive column's transmission.](../assets/images/sim/sources-power-chain-vuv-dark.png#gh-dark-mode-only)

<figcaption><strong>The F₂ chain, and a laser that does not exist.</strong> Pulse energy × repetition rate gives the output; the refractive column (optics 0.3 × mask 0.9, an assumption) the power on the wafer. The Ar₂ preset is a projection: a line-narrowed Ar₂ laser has never been built. <em>Model: VUV excimer ✅ (🧪 Ar₂) · Dose-limited wafer throughput 🔶.</em></figcaption>
</figure>

## What the model does

<figure markdown="span">

![Contrast of 100 nm lines at 157 nm versus laser bandwidth from 0.1 to 5 picometres: it falls as the bandwidth grows because the single-material lens focuses each wavelength at a different depth; the exact per-wavelength and the narrow-band calculations lie on top of each other.](../assets/images/sim/site/site-f2-bandwidth-light.png#gh-light-mode-only)
![Contrast of 100 nm lines at 157 nm versus laser bandwidth from 0.1 to 5 picometres: it falls as the bandwidth grows because the single-material lens focuses each wavelength at a different depth; the exact per-wavelength and the narrow-band calculations lie on top of each other.](../assets/images/sim/site/site-f2-bandwidth-dark.png#gh-dark-mode-only)

<figcaption><strong>Why a single lens material makes bandwidth matter.</strong> Each of the 7 spectral samples per line is focused at a different depth by the default chromatic coefficient of a CaF<sub>2</sub> lens at 157 nm, so contrast falls with FWHM; the exact path (<code>compute_multiwavelength</code>) and the narrow-band approximation (<code>compute_polychromatic</code>, circles) agree at Δλ/λ ~ 10<sup>−5</sup>. Default 2 % flare. <em>Model: broadband imaging ✅ · narrow-band approximation 🔶 · refractive optics ✅ (linear axial chromatic coefficient).</em></figcaption>
</figure>

`VuvSource` in [`source.rs`](../../crates/highuvlith-core/src/source.rs) implements `LithographySource`; the same struct carries the [heritage presets](duv-heritage.md). The factories `f2_laser(sigma)` and `ar2_laser(sigma)` validate σ ∈ (0, 1], and everything below is derived from the seven stored fields.

- **Line:** `wavelength_nm()` and `bandwidth_pm()` are the stored line and its FWHM. Only the 157.63 nm line of the F₂ doublet is modelled.
- **Sampling:** `spectral_weights()` takes five Lorentzian samples by default, seven for Ar₂. `SpectralShape` also offers Gaussian, SincSquared and Tabulated. Use `Tabulated` with a measured spectrum to model a broadband Ar₂* lamp, and expect severe chromatic blur.
- **Pupil:** `intensity_at()` is the shared `evaluate_illumination`: binary top-hat fills for conventional, annular, quadrupole and dipole shapes. Excimer beams are highly multimode, so `transverse_coherence()` keeps the trait default 0. That is correct physics, represented by a wide fill whose σ is your model choice.
- **Power:** `average_power_w()` is pulse energy × repetition rate, live arithmetic and the input of the [throughput model](index.md#dose-limited-throughput). `rep_rate_hz = 0` is the CW convention of the lamp presets.
- **Jitter:** `shot_to_shot_rms()` keeps the default 0. Real excimer dose jitter (~1 %) is not modelled; set `StochasticParams::dose_jitter_rms` yourself.
- **Imaging:** scalar by default, with [vector imaging](../vector-imaging.md) on request. The narrow-band path shifts focus per spectral sample with centre-wavelength kernels, honest at Δλ/λ ≈ 7 × 10⁻⁶ where only the chromatic focus term matters; `compute_multiwavelength` is the exact per-wavelength sum.

The stored fields, and what consumes each one:

<!-- huv-table: fields -->

| Field | Used by | Status |
|---|---|---|
| `wavelength_nm` | TCC pupil scaling, photon energy and density, resist exposure, photon budget | live |
| `bandwidth_pm` | polychromatic sampling range; chromatic defocus span; `relative_bandwidth`, `e95_bandwidth`, `coherence_length` | live |
| `spectral_samples`, `spectral_shape` | number and weighting of the polychromatic samples | live |
| `pulse_energy_mj`, `rep_rate_hz` | `average_power_w()` → throughput, `photons_per_pulse`; a rate of 0 marks a CW source | live |
| `illumination` | pupil `intensity_at` during TCC construction | live |
| coherence, jitter; Ar₂ continuum and line-narrowing physics | trait defaults 0; not modelled | planned |

## Derived quantities

`derived_quantities()` reports the photon budget for information; the imaging pipeline never reads it. `highuvlith simulate` prints the list and writes it into its JSON output, and `derived_quantity(name)` reads one value in Python.

<!-- huv-table: stack -->

| Name | F₂ | Ar₂ | Unit | Meaning |
|---|---|---|---|---|
| `photon_energy` | 7.866 | 9.840 | eV | hc/λ (the note names the line) |
| `relative_bandwidth` | 6.98 × 10⁻⁶ | 3.97 × 10⁻⁵ | — | Δλ_FWHM/λ (Ar₂ carries the "never demonstrated" caveat) |
| `e95_bandwidth` | 13.98 | 63.5 | pm | width holding 95 % of the line energy for the configured shape |
| `coherence_length` | 22,588 | 3,175 | µm | λ²/Δλ |
| `photon_density_per_dose` | 7.935 | 6.343 | photons/nm² per mJ/cm² | incident photons at 1 mJ/cm² |
| `photons_vs_13nm5` | 11.68 | 9.33 | — | photons per dose relative to 13.5 nm (λ/13.5 nm) |
| `photons_per_mj` | 7.935 × 10¹⁴ | 6.343 × 10¹⁴ | photons | 1 mJ / photon energy |
| `photons_per_pulse` | 7.94 × 10¹⁵ | 3.17 × 10¹⁵ | photons | pulse energy / photon energy |
| `average_power` | 40 | 5 | W | pulse energy × repetition rate (laser output) |
| `photon_rate` | 3.17 × 10¹⁹ | 3.17 × 10¹⁸ | photons/s | average power / photon energy |
| `demonstrated` | — | 0 | — | only in the Ar₂* band (120–132 nm); 0 = no line-narrowed Ar₂ laser exists |

For a CW source (`rep_rate_hz = 0`, the Hg lamps) `continuous_wave` replaces the pulse rows.

Through a refractive-like scanner at 30 mJ/cm² the [throughput model](index.md#dose-limited-throughput) puts 10.8 W of the F₂ laser on the wafer. It gives ≈ 172 wafers per hour (overhead-dominated), ≈ 23 pulses per exposure point and ~4.8 × 10⁵ photons on a (45 nm)² area, or 0.14 % shot noise. KrF gives the same wafer rate and pulse count, because both presets are 40 W, 4 kHz lasers.

## Use it in Python

The factories are in [`py_config.rs`](../../crates/highuvlith-py/src/py_config.rs).

<!-- verify-example -->
```python
import highuvlith as huv

f2 = huv.SourceConfig.f2_laser(sigma=0.7)      # 157.63 nm preset
ar2 = huv.SourceConfig.ar2_laser(sigma=0.7)    # 126.0 nm preset (hypothetical)
print(f"{f2.kind}: {f2.wavelength_nm} nm, {f2.average_power_w:.3g} W")
print(f"{f2.derived_quantity('photons_per_pulse'):.3g} photons per pulse, "
      f"E95 {f2.derived_quantity('e95_bandwidth'):.3g} pm for the 1.1 pm Lorentzian")
print(f"Ar2 demonstrated = {ar2.derived_quantity('demonstrated'):.3g}")

tp = f2.wafer_throughput(dose_mj_cm2=30.0, optics_transmission=0.30,
                         mask_efficiency=0.90, slit_height_mm=8.0, cd_nm=45.0)
print(f"{tp['wafers_per_hour']:.3g} wph, {tp['pulses_per_point']:.3g} pulses per point")
```

???+ success "Output"

    ```text
    vuv: 157.63 nm, 40 W
    7.94e+15 photons per pulse, E95 14 pm for the 1.1 pm Lorentzian
    Ar2 demonstrated = 0
    172 wph, 23.1 pulses per point
    ```

## TOML keys

A `[source]` without `type` is a `"vuv"` source, so older files keep working. With `preset`, explicit `wavelength_nm`, `bandwidth_pm` and `rep_rate_hz` override it. Without one, the explicit-wavelength source is built: Lorentzian, with the defaults below and 10 mJ per pulse. The canonical 65 nm / 180 nm run, [`sim.toml`](../../examples/sim.toml), uses that implicit F₂ source. The key list is `VUV_KEYS` in [`config.rs`](../../crates/highuvlith-cli/src/config.rs).

<!-- huv-table: fields -->

| Key | Default | Unit | Meaning |
|---|---|---|---|
| `type` | `"vuv"` | — | optional |
| `preset` | none | — | `f2`, `ar2` (the hypothetical 126 nm laser), `arf`, `krf`, `hg_i`, `hg_h` or `hg_g` |
| `wavelength_nm` | 157.63 | nm | the line; overrides the preset |
| `sigma` | 0.7 | — | top-hat pupil radius, (0, 1]; not with `[illumination]` |
| `bandwidth_pm` | 1.1 | pm | FWHM; overrides the preset shape width |
| `rep_rate_hz` | 4000 | Hz | overrides the preset rate; the pulse energy stays the preset's |
| `spectral_samples` | preset | — | polychromatic samples: 5, Ar₂ 7, lamps 1 |

```toml
[source]
preset = "f2"  # type "vuv" implied; "ar2" is the hypothetical 126 nm laser
sigma  = 0.7
```

<details markdown="1">
<summary>Validation — 18 tests</summary>

The first fifteen tests are in [`source.rs`](../../crates/highuvlith-core/src/source.rs).

<!-- huv-table: fields -->

| Test | What it pins | Tolerance |
|---|---|---|
| `test_f2_laser_wavelength`, `test_ar2_laser_wavelength` | the two preset wavelengths | 0.01 / 0.1 nm |
| `test_photon_energy_ev` | F₂ photon energy ≈ 7.9 eV | 0.01 eV |
| `test_spectral_weights_sum_to_one`, `test_spectral_weights_centered` | Lorentzian sampling normalized and peaked at the centre | 1e-12 |
| `test_conventional_source_inside`, `test_conventional_source_outside` | the binary pupil boundary | exact |
| `test_invalid_sigma_rejected` | σ outside (0, 1] is an error | — |
| `test_pulse_metadata_live_through_trait` | 10 mJ × 4 kHz → 40 W through the trait, coherence 0 | 1e-9 |
| `test_vuv_derived_quantities` | 7.935 × 10¹⁵ photons per pulse, photon rate, coherence length 22,588 µm, the Ar₂ `demonstrated = 0` flag | scipy fixtures |
| `test_e95_bandwidth_conventions` | E95/FWHM 1.6646 / 12.706 / 4.680 for the Gaussian, Lorentzian and sinc² | 1e-12 |
| `test_hg_lamps_are_cw_single_sample` | the CW convention | exact |
| `test_heritage_presets_photon_budget` | the heritage presets | mpmath fixtures |
| `test_source_kind_trait_dispatch`, `test_source_kind_toml_roundtrip` | type-erased dispatch and the `type = "vuv"` serde tag | — |
| CLI `test_toml_back_compat_without_type_tag` | absent tag → VUV | exact |
| CLI `test_vuv_heritage_presets` | the `preset` field and its overrides | exact |
| Python `TestVuv` | photon budget and the Ar₂ flag through the bindings (`tests/python/test_sources_physics.py`) | 1e-6 |

</details>

<details markdown="1">
<summary>Changes</summary>

**A continuous-wave convention.** `rep_rate_hz = 0` became the continuous-wave convention when the Hg-lamp presets were added: `pulse_energy_j()` and `rep_rate_hz()` return `None`, so `average_power_w()` is `None`. Pulsed F₂ and Ar₂ configurations behave exactly as before.

</details>

## See also

- **Sources:** [DUV/UV heritage](duv-heritage.md), the same struct for ArF, KrF and the Hg lines, with the bandwidth conventions; [Laser-produced plasma](lpp.md), what replaced 157 nm
- **Imaging:** [Materials](../materials.md), the VUV n,k database
- **History:** [The 157 nm detour](../history/157nm-detour.md)
- **Setup:** [Throughput](index.md#dose-limited-throughput), [TOML configuration](../configuration.md), [`sim.toml`](../../examples/sim.toml)

## References

1. T. M. Bloomstein et al., "Lithography with 157 nm lasers," *J. Vac. Sci. Technol. B* **15**, 2112 (1997), doi:10.1116/1.589230.
2. V. N. Ishchenko, S. A. Kochubei, A. M. Razhev, "High-power efficient vacuum ultraviolet F₂ laser," *Sov. J. Quantum Electron.* (1986).
3. U. Kogelschatz, "Dielectric-barrier discharges: their history, discharge physics, and industrial applications," *Plasma Chem. Plasma Process.* **23**, 1 (2003): rare-gas excimer emission.
4. Burnett, Levine & Shirley, *Phys. Rev. B* **64**, 241102(R) (2001), doi:10.1103/PhysRevB.64.241102: intrinsic birefringence of CaF₂.
5. Switkes & Rothschild, *J. Vac. Sci. Technol. B* **19**, 2353 (2001), doi:10.1116/1.1412895: immersion lithography.
6. Ronse, *C. R. Physique* **7**, 844 (2006), doi:10.1016/j.crhy.2006.10.007: the end of 157 nm.
7. J. H. Bruning, "Optical Lithography … 40 years and holding," *Proc. SPIE* **6520**, 652004 (2007).

**Where next:** ← [DUV/UV heritage](duv-heritage.md) · [Laser-produced plasma](lpp.md) → · Related: [The 157 nm detour](../history/157nm-detour.md) · [Capability matrix](../capability-matrix.md#light-sources)
