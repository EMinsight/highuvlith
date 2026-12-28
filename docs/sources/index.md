---
description: "The fourteen light-source families highuvlith can image with, in six clusters: what every source hands the engine, where power is measured, and what one preset's watts buy in wafers per hour."
---

# Sources

<p class="huv-lead">Every source reaches the image through four things: a wavelength, a set of spectral weights, a pupil map and a bandwidth. Fourteen families are in code, from excimer lasers to entangled photons, and every page carries its own grade.</p>

## Excimer and lamp lines

<!-- huv-index: 500-0.02 nm -->
-   **[DUV/UV heritage](duv-heritage.md)** · ✅ Implemented (🔶 parameters) · 436–193 nm

    Hg g/h/i lamp lines and the KrF and ArF excimer presets: exact photon budgets, representative laser parameters, no lamp power model.

-   **[VUV excimer](vuv-excimer.md)** · ✅ Implemented (🧪 Ar₂) · 157.63 / 126 nm

    The F₂ laser the framework was built around, and a 126 nm Ar₂ preset that is a what-if and says so.

## Plasma EUV

<!-- huv-index: 500-0.02 nm -->
-   **[Laser-produced plasma](lpp.md)** · ✅ Implemented (🔶 CE defaults, étendue; 🧪 Gd/Tb power) · 13.5 / 6.7 / 6.5 nm

    The production EUV source: a calibrated drive → CE → intermediate-focus chain landing on 250 W.

-   **[Discharge-produced plasma](dpp.md)** · 🔶 Simplified · 13.5 nm

    Xe and Sn pinch sources on reported anchors, with the 2π-at-source and at-IF planes kept apart.

## Accelerator EUV concepts

<!-- huv-index: 500-0.02 nm -->
-   **[Synchrotron](synchrotron.md)** · ✅ Implemented (🔶 coherence bound) · 13.5 nm, derived

    Undulator line, flux and coherence computed from the ring; the bending magnet is the LIGA white beam.

-   **[XFEL](xfel.md)** · ✅ Implemented (🧪 CW-SC and ERL presets) · 13.5 nm set-point

    SASE statistics as live dose jitter; the kilowatt presets are design projections.

-   **[LPA-FEL](lpa-fel.md)** · 🔶 Simplified · 25 nm set-point

    A laser-plasma accelerator driving an undulator; the derived FEL physics says the illustrative beam has no practical gain at 25 nm.

-   **[SSMB](ssmb.md)** · 🧪 Theoretical · 13.5 nm

    Steady-state microbunching: 1 kW derived, at a bunching factor nobody has demonstrated.

-   **[Inverse Compton](inverse-compton.md)** · 🧪 Theoretical · 13.5 nm, derived

    Exact kinematics, a derived yield of 71 µW in band — millions short of a scanner.

-   **[Smith–Purcell](smith-purcell.md)** · 🧪 Theoretical · 13.5 nm, derived

    A free-electron grating: exact dispersion, an assumed coupling, sub-nanowatt power.

## Table-top coherent EUV

<!-- huv-index: 500-0.02 nm -->
-   **[High-harmonic generation](hhg.md)** · ✅ Implemented (🔶 harmonic intensities) · 29.6 / 13.56 nm

    Exact comb positions and cutoff; harmonic power from an assumed driver, checked against measured records.

-   **[Soft X-ray laser](soft-xray-laser.md)** · ✅ Implemented (🔶 assumed splits, no gain) · 46.9 / 18.9 / 13.9 / 13.2 nm

    Plasma lasers on fixed atomic lines, reproducing reported average powers.

## Lab white-beam X-rays (LIGA)

<!-- huv-index: 500-0.02 nm -->
-   **[X-ray tube](xray-tube.md)** · 🔶 Simplified (✅ lines, edges, Duane–Hunt, Be window) · 0.02–1.2 nm

    Kramers continuum plus characteristic lines, as an absolute flux table for LIGA shadow printing.

-   **[Betatron](betatron.md)** · 🧪 Theoretical · 0.499 nm, derived

    Laser-wakefield betatron X-rays: a textbook synchrotron-like spectrum at microwatts, not a lithography source.

## Quantum

<!-- huv-index: 500-0.02 nm -->
-   **[Entangled photons](entangled-photon.md)** · 🧪 Theoretical · 157.63 nm

    An SPDC NOON source whose sub-Rayleigh pattern has never been recorded in a material; the quantum module is an explicit opt-in.

**Status:** ✅ Implemented — the `LithographySource` trait, the type-erased `SourceKind` dispatch and all fourteen families are in code; each family page carries its own grade, copied here from the matrix · [matrix](../capability-matrix.md#light-sources)

The clusters are the navigation's: fifteen pages for fourteen families, because the DUV/UV heritage presets share the VUV source type. Everything else a source model computes — plasma power chains, FEL gain lengths, undulator flux — is reported as a derived quantity and never enters the image, which is why a 157 nm excimer laser and a 13.5 nm free-electron laser run through the same Hopkins code path.

Entangled *electron–photon* pairs are not a fifteenth family, because they are not light that the engine images. The theoretical [heralded ghost lithography](../processes/ghost-lithography.md) process carries its own pair source, has no `[source]` type and counts electrons instead of filling a pupil.

## Every preset on one ruler

<figure markdown="span">

<picture><source media="(max-width: 600px)" srcset="../assets/images/diagrams/spectrum-strip-ruler-narrow-light.svg"><img class="huv-no-zoom" src="../assets/images/diagrams/spectrum-strip-ruler-light.svg#gh-light-mode-only" alt="One row per source family in six clusters, its presets marked at their wavelength on a log axis from 500 to 0.05 nm: most families meet at 13.5 nm, the X-ray tube and the betatron show their spectra as spans. Each row ends in the family's grade; a last row gives the optic each range takes."></picture>
<picture><source media="(max-width: 600px)" srcset="../assets/images/diagrams/spectrum-strip-ruler-narrow-dark.svg"><img class="huv-no-zoom" src="../assets/images/diagrams/spectrum-strip-ruler-dark.svg#gh-dark-mode-only" alt="One row per source family in six clusters, its presets marked at their wavelength on a log axis from 500 to 0.05 nm: most families meet at 13.5 nm, the X-ray tube and the betatron show their spectra as spans. Each row ends in the family's grade; a last row gives the optic each range takes."></picture>

<figcaption><strong>Every source preset by wavelength.</strong> ◆ derived from machine parameters (moves with them), ● set-point, ▲ fixed line, ■ representative, drawn with its spectrum; a mark is hollow when all its presets are projections or design points. The tinted column is 13.5 nm, the last row is the optic each range needs, and the log axis is expanded above 100 nm. <em>Grades copied from the matrix.</em></figcaption>
</figure>

## Every family in one table

Wavelengths are **derived** when the machine fixes them (undulator resonance, Compton kinematics, betatron critical energy, Smith–Purcell dispersion; the CLI rejects an explicit `wavelength_nm` that disagrees by more than 5 %), **set-points** when the real machine is tunable (XFEL gap, LPA-FEL beam energy, a monochromator), and **fixed lines** when atomic or molecular physics sets them.

<!-- huv-table: stack -->

| Family | `type` | λ (nm) | Class | Grade |
|---|---|---|---|---|
| [DUV/UV heritage](duv-heritage.md) | `vuv` + `preset` | 435.83 / 404.66 / 365.02 lines; 248.3; 193.368 | filtered Hg arc (CW); line-narrowed excimer lasers | ✅ Implemented (🔶 parameters) |
| [VUV excimer](vuv-excimer.md) | `vuv` | 157.63 (F₂); 126.0 (Ar₂) | discharge-pumped excimer laser | ✅ Implemented (🧪 Ar₂) |
| [Laser-produced plasma](lpp.md) | `lpp` | 13.5 (Sn); 6.7 (Gd); 6.5 (Tb) | laser-driven plasma, mirror-band selected | ✅ Implemented (🔶 CE defaults, étendue; 🧪 Gd/Tb power) |
| [Discharge-produced plasma](dpp.md) | `dpp` | 13.5 (Xe, Sn) | pinch discharge, optionally laser-assisted | 🔶 Simplified |
| [Synchrotron](synchrotron.md) | `synchrotron` | derived: 13.51 (compact undulator); 0.2 selected on a white beam | storage-ring undulator / bending magnet | ✅ Implemented (🔶 coherence bound) |
| [XFEL](xfel.md) | `xfel` | 13.5 set-point | linac-driven FEL, SASE or seeded | ✅ Implemented (🧪 CW-SC and ERL presets) |
| [LPA-FEL](lpa-fel.md) | `lpa_fel` | 25 set-point (420 demonstrated) | laser-plasma accelerator + undulator | 🔶 Simplified |
| [High-harmonic generation](hhg.md) | `hhg` | 29.6 (Ar, q 27); 13.56 (Ne, q 59) | table-top harmonic comb | ✅ Implemented (🔶 harmonic intensities) |
| [Soft X-ray laser](soft-xray-laser.md) | `sxrl` | 46.9 / 18.9 / 13.9 / 13.2 fixed lines | capillary-discharge / collisional plasma laser | ✅ Implemented (🔶 assumed splits, no gain) |
| [Inverse Compton](inverse-compton.md) | `ics` | derived (13.5 needs ≈ 1.73 MeV electrons) | laser–electron backscatter | 🧪 Theoretical |
| [SSMB](ssmb.md) | `ssmb` | 13.5 = 1053 / 78 | steady-state-microbunching ring | 🧪 Theoretical |
| [Smith–Purcell](smith-purcell.md) | `smith_purcell` | derived from grating, β and angle | free-electron grating | 🧪 Theoretical |
| [X-ray tube](xray-tube.md) | `xray_tube` | 0.153 mean (W 60 kV); 0.021–1.24 span | bremsstrahlung + characteristic lines | 🔶 Simplified (✅ lines, edges, Duane–Hunt, Be window) |
| [Betatron](betatron.md) | `betatron` | derived: 0.499 = hc/⟨E⟩ | laser-wakefield betatron X-rays | 🧪 Theoretical |
| [Entangled photons](entangled-photon.md) | `entangled` | 157.63 physical | SPDC NOON interferometry | 🧪 Theoretical |

## Where power is measured

"Source power" is quoted at five different planes. A plasma emits into 2π sr at the source; a collector brings a fraction to the intermediate focus (IF), the hand-off to the scanner and the plane every HVM figure is quoted at; the illuminator, mask and projection optics pass a few percent of that to the wafer. What a preset reports as `average_power_w()` is the usable output into the illuminator, which for plasma sources means in-band power at intermediate focus; every family page states the plane of every number in its glance strip.

<figure markdown="span">

<picture><source media="(max-width: 600px)" srcset="../assets/images/diagrams/power-planes-narrow-light.svg"><img class="huv-no-zoom" src="../assets/images/diagrams/power-planes-light.svg#gh-light-mode-only" alt="An unfolded light path with five marked planes: a drive hits a plasma, which radiates into a half space; a collector focuses part of it at the intermediate focus, in amber; ten mirrors and the mask lead to the wafer. Below, tin LPP falls from 21.5 kW to 4.59 W and tin DPP from 18 kW to 0.63 W."></picture>
<picture><source media="(max-width: 600px)" srcset="../assets/images/diagrams/power-planes-narrow-dark.svg"><img class="huv-no-zoom" src="../assets/images/diagrams/power-planes-dark.svg#gh-dark-mode-only" alt="An unfolded light path with five marked planes: a drive hits a plasma, which radiates into a half space; a collector focuses part of it at the intermediate focus, in amber; ten mirrors and the mask lead to the wafer. Below, tin LPP falls from 21.5 kW to 4.59 W and tin DPP from 18 kW to 0.63 W."></picture>

<figcaption><strong>The same watt, five planes.</strong> Numbers on this site always say which plane they are in. The two chains are the code's tin presets: η is calibrated to a reported pair, the DPP collector and étendue are assumed, and the train of ten mirrors at 0.70 and a mask at 0.65 is illustrative. <em>Schematic.</em></figcaption>
</figure>

Every family's chain, drawn from its own `derived_quantities()` with the provenance of each factor marked, is on its page. Together they show where each family's watts end up:

<figure markdown="span">

![Dot rows on one log power axis, 0.1 pW to 10 MW, for the power chains of the fifteen source pages, the power the code reports at each row's end and the 250 W to 1 kW band behind the 13.5 nm families: only tin LPP reaches it on demonstrated machines; table-top sources sit at microwatts to picowatts.](../assets/images/sim/sources-power-chain-light.png#gh-light-mode-only)
![Dot rows on one log power axis, 0.1 pW to 10 MW, for the power chains of the fifteen source pages, the power the code reports at each row's end and the 250 W to 1 kW band behind the 13.5 nm families: only tin LPP reaches it on demonstrated machines; table-top sources sit at microwatts to picowatts.](../assets/images/sim/sources-power-chain-dark.png#gh-dark-mode-only)

<figcaption><strong>Every source family's watts, from the machine to the plane the code reports.</strong> Each row is one chain, each mark one plane of it. The planes differ from family to family (laser output, into 2π sr, intermediate focus, wafer), so compare orders of magnitude, not percent. The bending magnet's mark is its white beam per mrad of horizontal angle. <em>Grades copied from the matrix.</em></figcaption>
</figure>

Against the published record, the presets sit where the literature puts their families:

<figure markdown="span">

![Average source power at 13.5 nm per family, where only tin LPP reaches the 250 W to 1 kW band and accelerator sources are hollow projections, then on log-log axes against wavelength from X-ray tubes to excimer lasers with 51 published values beside the simulator's presets.](../assets/images/sim/sources-landscape-light.png#gh-light-mode-only)
![Average source power at 13.5 nm per family, where only tin LPP reaches the 250 W to 1 kW band and accelerator sources are hollow projections, then on log-log axes against wavelength from X-ray tubes to excimer lasers with 51 published values beside the simulator's presets.](../assets/images/sim/sources-landscape-dark.png#gh-dark-mode-only)

<figcaption><strong>Only tin LPP reaches the production band: 51 published values beside every preset.</strong> Open marks are projections or designs and discharge plasmas are quoted at the source, so neither counts. The other powers sit at different planes too: compare orders of magnitude. Blue bars are published ranges, orange bars spectral spans. (b) shifts published values 4 % left, presets 4 % right. <em>Reported values from source_power_vs_wavelength.csv beside the presets; each family page grades its model.</em></figcaption>
</figure>

## Dose-limited throughput

The throughput model is stated once, here; every family page links this section. [`source_models/throughput.rs`](../../crates/highuvlith-core/src/source_models/throughput.rs) turns any source's `average_power_w()` into wafers per hour for a step-and-scan tool — 🔶 Simplified: one optics-transmission factor, a dose-limited scan, two lumped overheads:

```math
\begin{aligned}
P_w &= P_\text{source} T_\text{optics} T_\text{mask} \\
v &= \frac{P_w}{D W} \\
\text{WPH} &= \frac{3600}{N_\text{fields}\left(\frac{H + h}{v} + t_\text{field}\right) + t_\text{wafer}} \\
N_p &= \frac{f_\text{rep} h}{v}
\end{aligned}
```

with dose D, slit length W across the scan, field length H, slit height h, and N_p the pulses per exposure point (which averages single-pulse jitter down by 1/√N_p; feed it to `StochasticParams::from_source_multi_pulse`). From Python:

<!-- verify-example -->
```python
import highuvlith as huv

r = huv.SourceConfig.lpp_sn_13nm5(sigma=0.9).wafer_throughput(dose_mj_cm2=30.0, cd_nm=16.0)
print(f"{r['wafers_per_hour']:.3g} wph, {r['power_at_wafer_w']:.3g} W at the wafer, "
      f"{r['pulses_per_point']:.3g} pulses per point")
```

???+ success "Output"

    ```text
    154 wph, 4.59 W at the wafer, 170 pulses per point
    ```

`wafer_throughput` returns `None` for sources without an average power (the bending magnet, the lamps, the entangled source). The method's EUV-like defaults at 30 mJ/cm² are **illustrative** assumptions, not vendor data: 10 mirrors of R = 0.70 between IF and wafer and a mask efficiency of 0.65 (together 1.8 % of the IF power), 300 mm wafers with 84 fields of 26 × 33 mm, 2 mm slit, 0.1 s per field and 10 s per wafer — overheads that cap the model near 196 wph however much power is supplied. The excimer lasers run with a refractive tool's settings, `optics_transmission=0.3, mask_efficiency=0.9, slit_height_mm=8`.

At 13.5 nm and 30 mJ/cm² a (16 nm)² pixel receives about 5,200 photons — 1.4 % relative shot noise (`throughput::photons_per_square`, `relative_shot_noise`). For 6.x nm work `ThroughputParams::beuv_la_b_like` swaps in La/B multilayers at the record 64.1 % reflectance (0.641¹¹ ≈ 0.75 % of the IF power reaches the wafer); from Python pass `n_mirrors=10, mirror_reflectivity=0.641, mask_efficiency=0.641`.

<figure markdown="span">

![Dot plot on a log axis of wafers per hour for every source preset at 30 mJ/cm2: excimer lasers and CO₂-driven tin LPP reach about 150 to 185, accelerator designs are similar; harmonics, X-ray lasers, inverse Compton and Smith–Purcell fall hundreds of thousands to tens of billions of times short.](../assets/images/sim/sources-throughput-light.png#gh-light-mode-only)
![Dot plot on a log axis of wafers per hour for every source preset at 30 mJ/cm2: excimer lasers and CO₂-driven tin LPP reach about 150 to 185, accelerator designs are similar; harmonics, X-ray lasers, inverse Compton and Smith–Purcell fall hundreds of thousands to tens of billions of times short.](../assets/images/sim/sources-throughput-dark.png#gh-dark-mode-only)

<figcaption><strong>Dose-limited throughput of every preset.</strong> The strongest sources bunch up below 196 wafers per hour, the ceiling that the model's overheads set; far below it, throughput follows the power on the wafer. Each preset runs through the optics train assumed for its wavelength, onto 300 mm wafers. X-ray tubes, the betatron and the NOON source are left out: they do not feed a projection scanner. <em>Model: Dose-limited wafer throughput 🔶 (illustrative overheads; no stage-acceleration or vendor calibration).</em></figcaption>
</figure>

<details markdown="1">
<summary>The main presets as a table: power, wafers per hour, pulses</summary>

<!-- huv-table: stack -->
| Preset | Source power | Plane | WPH | Note |
|---|---|---|---|---|
| `lpp_sn_13nm5` | 250 W | IF | 153.9 | 4.59 W at the wafer, ≈ 170 pulses per point |
| `lpp_sn_13nm5_500w` | 500 W | IF | 172.3 | increasingly overhead-limited |
| `xfel_erl_13nm5` | ≈ 10.5 kW | FEL output | 194 | design projection, at the overhead ceiling |
| `ssmb_euv_13nm5` | 1 kW | ring output | 183 | design projection |
| `xfel_cw_sc_13nm5` | ≈ 135 W | FEL output | 130 | design projection |
| `synchrotron_compact_euv` | 0.232 W | source | 0.67 | central-cone line power |
| `xfel_flash_13nm5` | 0.1 W | source | 0.29 | measured-class FEL |
| `ics_compact_euv_13nm5` | 71 µW | source | 2.1 × 10⁻⁴ | derived ICS yield |
| `arf_laser` | 90 W | laser output | 185 | 15 pulses per point |
| `krf_laser` | 40 W | laser output | 172 | 23 pulses per point |
| `f2_laser` | 40 W | laser output | 172 | 23 pulses per point; the KrF and F₂ rows coincide because both presets are 40 W lasers through the same column |

</details>

**Explore it:** the playground's [dose and throughput explorer](../playground/throughput.md?calc=throughput&scenario=double-dose)
is a browser teaching toy that runs this lumped model with the same illustrative scanner numbers;
its *Double the dose* scenario shows why twice the dose costs far less than half the wafers.

## The `LithographySource` trait contract

From here on the page is about the code: what every source must hand the engine, and what the engine does with it. The trait is defined in [`source.rs`](../../crates/highuvlith-core/src/source.rs); it is `Send + Sync` and the core pipeline takes `impl LithographySource`, so there is no dynamic dispatch inside the imaging code.

<!-- huv-table: stack -->

| Method | Required / default | Used by |
|---|---|---|
| `wavelength_nm() -> f64` | **required** | pupil cutoff NA/λ, source-point scaling σ·NA/λ, defocus phase, photon energy and density, every downstream stage |
| `bandwidth_pm() -> f64` | **required** (FWHM) | the ±2.5 FWHM span that each family's `spectral_weights` samples; derived bandwidth figures; reporting (PyO3 `bandwidth_pm`) — the aerial engine reads only the weights |
| `intensity_at(fx_norm, fy_norm) -> f64` | **required** | pupil-fill sampling in `aerial::sample_source` (adaptive source grid) when the kernels are built |
| `spectral_weights() -> Vec<(f64, f64)>` | **required** (weights sum to 1) | `compute_polychromatic` (narrow band) and `compute_multiwavelength` (exact per-λ TCC); ignored by the monochromatic `compute` |
| `photon_energy_ev() -> f64` | default `1239.84193 / λ` | reporting |
| `photon_density_per_mj_cm2() -> f64` | default: photons/nm² at 1 mJ/cm² from hc/λ | `StochasticParams::from_source` (live shot-noise photon counts); the X-ray tube overrides it with its mean photon energy |
| `pulse_energy_j()`, `rep_rate_hz()`, `pulse_duration_s()` | default `None` | the default `average_power_w()` arithmetic; pulses per exposure point in the throughput model; the duration is reported only |
| `average_power_w() -> Option<f64>` | default `pulse_energy × rep_rate` when both are known | the dose-limited throughput model; PyO3 `average_power_w`; CW and machine-derived families override it |
| `transverse_coherence() -> f64` | default `0.0` (unknown / multimode) | reported (PyO3 `transverse_coherence_fraction`); the high-coherence families use it at construction to size their pupil through `sigma_from_coherence` |
| `shot_to_shot_rms() -> f64` | default `0.0` | `StochasticParams::from_source` (single-pulse rms as dose jitter) and `from_source_multi_pulse` (rms / √N) → Gamma-distributed dose factor in the LER/LWR Monte Carlo (live) |
| `derived_quantities() -> Vec<DerivedQuantity>` | default: empty | `highuvlith simulate` (stderr and the JSON output), Python `SourceConfig.derived_quantities()` / `derived_quantity(name)`; informational only |

A `DerivedQuantity` is `{ name, value, unit, note }` — a snake_case identifier, the number, its unit and a one-line provenance or caveat (`pierce_parameter_1d`, `in_band_power_at_if`, `hvm_power_ratio`, …).

**Every front end reaches the trait through one enum, `SourceKind`**, with a variant per family: Python through the static factories of `SourceConfig`, the CLI through the `type` key of the `[source]` table (`vuv` when there is none; the tag equals `kind_label()`), the GUI through its source dropdown. The enum forwards every method, so a per-family override such as the X-ray tube's photon density reaches `StochasticParams::from_source` from all of them (`test_source_kind_forwards_every_trait_method`).

## What the pipeline does with a source

<!-- huv-table: stack -->
| Stage | What happens | Where |
|---|---|---|
| Source sampling | `intensity_at` is sampled on an adaptive grid that zooms onto the illuminated part of the pupil; a tiny source or `source_points_per_axis = 1` collapses to one coherent point | `aerial::sample_source`; inspect with `imaging_diagnostics()` |
| Spectrum, three levels of honesty | `compute` images the centre wavelength; `compute_polychromatic` (`"narrow_band"`) shifts focus per spectral sample with the centre-λ kernels, valid for Δλ/λ ≪ 1; `compute_multiwavelength` (`"per_wavelength"`) rebuilds the TCC at every sample and sums incoherently — the honest path for an HHG comb | [Simulation pipeline](../pipeline.md); `[imaging] spectrum` |
| Scalar by default, vector on request | sources carry no polarization state; vector imaging is an imaging setting (`SimulationEngine(..., vector=VectorSettings(...))`) | [Vector imaging](../vector-imaging.md) |
| Memory guard | a factorized TCC that would exceed 1 GiB of complex entries returns `LithographyError::PupilSamplingTooDense` instead of mis-sampling | the engine constructor |
| Pulse metadata | pulse energy × repetition rate → average power and `shot_to_shot_rms` → dose jitter are arithmetic; no time-domain pulse physics anywhere | `StochasticParams::from_source` |
| Illumination shapes | `Conventional`, `Annular`, `Quadrupole`, `Dipole` (two symmetric poles since 2026-09-30) and the graded `CoherentGaussian`; the presets never use `Dipole`, the optimization override does | `IlluminationShape` |

## From coherence to pupil fill

High-coherence sources fill only a small core of the pupil. The bridge from a transverse coherence fraction ζ to a partial-coherence pupil σ is a Gaussian–Schell mode-count heuristic, `sigma_from_coherence(ζ, 0.05)`:

```math
\begin{aligned}
\sigma_{\text{pupil}} &= \operatorname{clamp}\left(\frac{\sigma_{\text{core}}}{\sqrt{\zeta}},\ \sigma_{\text{core}},\ 1\right) \\
\zeta \le 0 &\Rightarrow \sigma_{\text{pupil}} = 1
\end{aligned}
```

A beam with coherence fraction ζ carries roughly M ≈ 1/ζ transverse modes, and far-field divergence — hence pupil fill — grows as √M. **This is approximate by design**: a bookkeeping bridge to partial-coherence imaging, not a coherent-mode decomposition, and the code says so. The resulting pupil is the graded `CoherentGaussian`, I(ρ) = exp(−ρ²/2σ²) for ρ ≤ 1. The undulator, HHG, XFEL, ICS, SSMB and SXRL families use the bridge; the entangled source fixes σ = 0.05; VUV, LPP, DPP, the bending magnet, the X-ray tube, the betatron, Smith–Purcell and the LPA-FEL keep top-hat fills (the LPA-FEL reports a coherence of 0.85–0.9 but keeps `Conventional`, because its `sigma` argument and the GUI slider mean a top-hat radius).

<figure markdown="span">

![The coherence-to-sigma bridge curve with six coherent presets on it, five pupil-fill maps from a wide excimer disc to the near-coherent FEL core, and contrast versus pitch at 13.5 nm and NA 0.33, where the sigma 0.05 core stops at lambda over NA and the sigma 0.9 disc images down to 21.5 nm.](../assets/images/sim/sources-coherence-to-pupil-light.png#gh-light-mode-only)
![The coherence-to-sigma bridge curve with six coherent presets on it, five pupil-fill maps from a wide excimer disc to the near-coherent FEL core, and contrast versus pitch at 13.5 nm and NA 0.33, where the sigma 0.05 core stops at lambda over NA and the sigma 0.9 disc images down to 21.5 nm.](../assets/images/sim/sources-coherence-to-pupil-dark.png#gh-dark-mode-only)

<figcaption><strong>Coherent sources get small pupil fills, and their contrast cuts off at λ/NA.</strong> (a) The Gaussian–Schell heuristic σ = σ_core/√ζ, a bookkeeping bridge rather than a mode decomposition, at every preset's ζ; (b) the fills the engine receives; (c) their imaging at 13.5 nm, NA 0.33, where the discs cut off at λ/(NA(1+σ)). <em>Model: Illumination pupil fills ✅ · Synchrotron (bending magnet / undulator) ✅ (🔶 coherence bound) · High-harmonic generation ✅ (🔶 harmonic intensities) · XFEL (SASE / seeded) ✅ (🧪 CW-SC and ERL presets) · Inverse Compton scattering 🧪 · SSMB storage ring 🧪 · Hopkins imaging (factorized TCC/SOCS) ✅.</em></figcaption>
</figure>

What six presets actually hand the engine — a pupil fill and a sampled spectrum each — is drawn from their own `pupil_fill()` and `spectrum()`:

<figure markdown="span">

![Six source presets, each with its pupil fill (illumination intensity over the pupil, unit circle = NA) beside its sampled spectrum (spectral weights used by the imaging engine).](../assets/images/sim/sources-spectra-pupils-light.png#gh-light-mode-only)
![Six source presets, each with its pupil fill (illumination intensity over the pupil, unit circle = NA) beside its sampled spectrum (spectral weights used by the imaging engine).](../assets/images/sim/sources-spectra-pupils-dark.png#gh-dark-mode-only)

<figcaption><strong>What each preset hands the imaging engine: a pupil fill and spectral samples.</strong> Each pupil's rim is the NA; wavelengths are in pm from the samples' mean. The excimer laser and the plasma fill a disc, the others a near-coherent Gaussian whose σ follows from their transverse coherence. The HHG comb is three harmonics (q 57, 59, 61), each sampled across its own linewidth. <em>From each preset's <code>spectrum()</code> and <code>pupil_fill()</code>; each family page grades its model.</em></figcaption>
</figure>

## Derived quantities and the physics layer

Every family reports `derived_quantities()`: physics computed from its machine parameters rather than stored as free numbers — the LPP power chain from drive power to IF, the synchrotron's harmonic factors and central-cone flux, the FEL Pierce parameter and Ming Xie gain length, the ICS Thomson yield, the SSMB bunching factor 1 kW would need, the NOON clearing times, the X-ray tube's bremsstrahlung efficiency, the betatron critical energy. Short-wavelength families also report their power relative to the 250 W at IF of production 13.5 nm sources (`hvm_power_ratio` or `hvm_power_gap`; reference `throughput::HVM_EUV_POWER_AT_IF_W`). `highuvlith simulate` prints the table to stderr and writes it into its JSON output; the GUI's Source view lists it.

The shared formulas live in [`source_models/physics.rs`](../../crates/highuvlith-core/src/source_models/physics.rs), each fixture-tested against independent scipy/mpmath evaluations: CODATA constants, Bessel functions, undulator harmonic factors, Kim's flux formulas, bending-magnet flux with the Kostroun S(y) integral, the emittance-limited coherent fraction, gap-tuned K, the 1D Pierce parameter and the Ming Xie fit (an empirical fit, ≈ 10–20 % inside its range), Thomson yield, the Keldysh parameter, coherent undulator power.

Two further entries in the same file serve no source family: the electron de Broglie wavelength, and single-interface (Ginzburg–Frank) transition radiation, whose yield the [heralded ghost lithography](../processes/ghost-lithography.md) page uses as an order-of-magnitude cross-check for a membrane.

<details markdown="1">
<summary>Example: every derived quantity of the FLASH-class XFEL preset</summary>

<!-- verify-example -->
```python
import highuvlith as huv

src = huv.SourceConfig.xfel_flash_13nm5()
for name, value, unit, note in src.derived_quantities():
    print(f"{name:32s} {value:12.4e} {unit}")
print(f"{src.derived_quantity('pierce_parameter_1d'):.3g}")
```

???+ success "Output"

    ```text
    photon_energy                      9.1840e+01 eV
    average_power                      1.0000e-01 W
    photon_rate                        6.7961e+15 photons/s
    hvm_power_ratio                    4.0000e-04 -
    coherence_time                     9.7315e+00 fs
    longitudinal_modes                 3.0828e+00 -
    electron_gamma                     1.3317e+03 -
    undulator_k                        1.0247e+00 -
    pierce_parameter_1d                2.3137e-03 -
    beam_size_rms                      8.2208e+01 um
    gain_length_1d                     6.2353e-01 m
    ming_xie_lambda                    2.7405e-01 -
    gain_length_3d                     7.9441e-01 m
    energy_spread_over_rho             3.0255e-01 -
    emittance_over_photon_emittance    1.0485e+00 -
    beam_power_peak                    1.7013e+12 W
    saturation_power_1d                3.9362e+09 W
    saturation_power_3d                3.8799e+09 W
    saturation_pulse_energy_3d         1.1640e-04 J
    saturation_length_3d               1.7291e+01 m
    undulator_over_saturation_length   1.7343e+00 -
    sase_bandwidth_from_rho            6.2469e+01 pm
    pulse_energy_over_saturation       8.5913e-01 -
    beam_power_average                 5.1000e+01 W
    fel_efficiency                     1.9608e-03 -
    0.00231
    ```

</details>

## Sources for LIGA and proximity printing

LIGA shadow printing bypasses the projection pipeline and consumes an `XraySpectrum` directly ([LIGA deep X-ray](../processes/liga-deep-xray.md)):

- **Synchrotron bending magnet** (`synchrotron_liga_bending_magnet`, TOML `beamline = "bending_magnet"`): a relative white-beam spectrum from the critical energy, or an absolute one (dose rate and exposure time) when the beamline geometry is given (`source_distance_m`, `vertical_scan_mm`, horizontal acceptance).
- **X-ray tube**: `xray_spectrum()` gives a tabulated relative spectrum and `spectral_flux_density(distance_mm)` the absolute photons s⁻¹ mm⁻² keV⁻¹ at the mask plane, which the LIGA module accepts as an absolute flux-density table (Python `simulate_liga(flux_density=...)`, TOML `[deep] flux_density`).
- **Betatron**: a synchrotron-like spectrum characterized by its critical energy.

`highuvlith deep` (`[deep] mode = "liga"`) takes the spectrum from `[deep] flux_density`, from a bending-magnet `[source]`, from `[deep] critical_energy_kev`, or from an `xray_tube` / `betatron` `[source]`. From Python, `simulate_liga` accepts a bending-magnet `source=`, an absolute `flux_density=` table, or a relative `spectrum_table=`.

## Example configurations

At least one TOML per family lives in [`examples/`](../../examples); `highuvlith sources` lists every preset with λ, bandwidth, usable power and a headline derived quantity, and `highuvlith sources --family <type>` prints the `[source]` TOML of each preset. The per-family keys are on each family page under "TOML keys" (and in [TOML configuration](../configuration.md)); the factory signatures are in the [Python API](../python-api.md).

<details markdown="1">
<summary>The example files, by family</summary>

Run each with `highuvlith <subcommand> --config <file>`.

| File | `type` | Subcommand |
|---|---|---|
| [`sim.toml`](../../examples/sim.toml) | `vuv` (implicit, F₂) | `simulate` |
| [`sim_arf.toml`](../../examples/sim_arf.toml), [`sim_krf.toml`](../../examples/sim_krf.toml), [`sim_hg_iline.toml`](../../examples/sim_hg_iline.toml), [`sim_hg_gline.toml`](../../examples/sim_hg_gline.toml) | `vuv` with a heritage `preset` | `simulate` |
| [`sim_lpp_sn.toml`](../../examples/sim_lpp_sn.toml), [`sim_lpp_gd.toml`](../../examples/sim_lpp_gd.toml) | `lpp` | `simulate` |
| [`sim_dpp.toml`](../../examples/sim_dpp.toml) | `dpp` | `simulate` |
| [`sim_synchrotron.toml`](../../examples/sim_synchrotron.toml) | `synchrotron` (undulator) | `simulate` |
| [`liga.toml`](../../examples/liga.toml) | `synchrotron` (bending magnet) | `deep` |
| [`sim_xfel.toml`](../../examples/sim_xfel.toml), [`sim_xfel_cw_sc.toml`](../../examples/sim_xfel_cw_sc.toml), [`sim_xfel_erl.toml`](../../examples/sim_xfel_erl.toml) | `xfel` | `simulate` |
| [`sim_lpa_fel.toml`](../../examples/sim_lpa_fel.toml) | `lpa_fel` | `simulate` |
| [`sim_hhg.toml`](../../examples/sim_hhg.toml) | `hhg` | `simulate` |
| [`sim_sxrl.toml`](../../examples/sim_sxrl.toml) | `sxrl` | `simulate` |
| [`sim_ics.toml`](../../examples/sim_ics.toml) | `ics` | `simulate` |
| [`sim_betatron.toml`](../../examples/sim_betatron.toml) | `betatron` | `deep` |
| [`sim_ssmb.toml`](../../examples/sim_ssmb.toml) | `ssmb` | `simulate` |
| [`sim_smith_purcell.toml`](../../examples/sim_smith_purcell.toml) | `smith_purcell` | `simulate` |
| [`sim_xray_tube.toml`](../../examples/sim_xray_tube.toml) | `xray_tube` | `deep` |
| [`sim_entangled.toml`](../../examples/sim_entangled.toml) | `entangled` | `simulate` |

</details>

## Adding a source family

Create `source_models/<family>.rs`, implement the trait (reuse `evaluate_illumination`, `evaluate_spectral_weights` and the `physics.rs` helpers, derive the wavelength from machine parameters where the physics fixes it, and report `derived_quantities()`), add the `SourceKind` variant with its `for_each_source!` arm, `kind_label` arm and `From` impl, then wire the Python factory (with its `_native.pyi` stub), the CLI `type` tag, an example TOML, a family page and the capability-matrix row. The full recipe with the required tests is in [Extending highuvlith](../extending.md); build, test and documentation conventions are in [CONTRIBUTING.md](../../CONTRIBUTING.md).

**Where next:** [DUV/UV heritage](duv-heritage.md) → · [Laser-produced plasma](lpp.md) · [Processes](../processes/index.md) · [Capability matrix](../capability-matrix.md#light-sources)
