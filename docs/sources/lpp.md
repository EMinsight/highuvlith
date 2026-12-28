---
description: "The tin laser-produced plasma that lights production EUV scanners, and its gadolinium/terbium 6.x nm extrapolation: a calibrated drive → conversion-efficiency → intermediate-focus power chain, étendue, and what the model leaves out."
---

# Laser-produced plasma

**Status:** ✅ Implemented (🔶 CE defaults, étendue; 🧪 Gd/Tb power) — the drive-laser-to-intermediate-focus power chain is live and calibrated on the published NXE:3400B source: 250 W in band at intermediate focus; plasma dynamics, debris and collector degradation are not modelled · [matrix](../capability-matrix.md#light-sources)

<p class="huv-lead">Laser-produced plasma lights every production EUV scanner: a CO₂ laser heats tin droplets, 50,000 times a second, into a plasma that emits in the mirror band. The NXE:3400B source turned a 21.5 kW drive at 6 % conversion efficiency into 250 W in band at intermediate focus, the plane HVM figures use. The model keeps that chain live and calibrated, and projects it to gadolinium and terbium at 6.x nm. Use it for source-power and dose budgets, not plasma physics: hydrodynamics, debris and collector degradation are out of scope.</p>

<div class="huv-physics" markdown>

<figure markdown="span">

![Two lanes to a top-hat pupil of sigma 0.9: a CO2 laser hits 25 to 30 micrometre Sn droplets, the plasma emits into 2 pi sr and a collector focuses it at the intermediate focus; a capacitor bank pinches Xe or Sn, grazing shells collect it and an etendue cut sets the IF power.](../assets/images/diagrams/sources-cluster-plasma-light.svg#gh-light-mode-only)
![Two lanes to a top-hat pupil of sigma 0.9: a CO2 laser hits 25 to 30 micrometre Sn droplets, the plasma emits into 2 pi sr and a collector focuses it at the intermediate focus; a capacitor bank pinches Xe or Sn, grazing shells collect it and an etendue cut sets the IF power.](../assets/images/diagrams/sources-cluster-plasma-dark.svg#gh-dark-mode-only)

<figcaption><strong>Both plasma sources deliver at the intermediate focus.</strong> A discharge column is many times larger than a droplet plasma, so part of its light may not fit the illuminator; the étendue cut takes that part off. The model follows the power along each lane: the plasma itself and its debris are not simulated. <em>Schematic, not to scale.</em></figcaption>
</figure>

<!-- huv-table: stack -->

| What is modelled | Grade | Dominant approximation | Details |
|---|---|---|---|
| In-band spectrum, pupil fill, the drive → CE → IF power chain, the étendue check | ✅ Implemented (🔶 CE defaults, étendue; 🧪 Gd/Tb power) | Gaussian line inside the mirror band; CE defaults are order-of-magnitude; η lumped and calibrated; uniform phase-space density in an assumed NXE-like geometry | [Key equations](#key-equations) |
| The usable band: Mo/Si and La/B multilayer mirrors | ✅ Implemented | Parratt recursion with CXRO constants; the plasma UTA structure is not modelled | [Materials](../materials.md) |
| Wafers per hour from the IF power | 🔶 Simplified | ten 0.70 mirrors and a 0.65 mask, lumped overheads | [Throughput](index.md#dose-limited-throughput) |
| Pulse-to-pulse jitter, plasma hydrodynamics, debris, collector lifetime | not modelled | out of scope (`shot_to_shot_rms = 0`) | [What the model does](#what-the-model-does) |

</div>

<div class="huv-glance" markdown>

| Property | Value |
|---|---|
| Wavelength | 13.5 nm (Sn), 6.7 nm (Gd), 6.5 nm (Tb): emission bands fixed by the fuel |
| Band / class | the mirror-selected band: 2 % ≈ 270 pm (Mo/Si), ~0.6 % ≈ 40 / 39 pm (La/B); laser-driven droplet plasma |
| Coherence → pupil | spatially incoherent plasma → uniform disc fill, σ 0.9 |
| Power at IF | Sn 250 W in band (NXE:3400B chain: 21.5 kW CO₂ × 6 % × η 250/1290); 500 W (NXE:3800E class, assumed doubled drive); Gd 13.6 W and Tb 11.6 W, both projections |
| Presets | `lpp_sn_13nm5(sigma, drive_laser=…)`, `lpp_sn_13nm5_500w()`, `lpp_gd_6nm7()`, `lpp_tb_6nm5()` |
| Compare with | [DPP](dpp.md) · [XFEL](xfel.md) · [SSMB](ssmb.md) |

**Same thing elsewhere:** Python `SourceConfig.lpp_sn_13nm5(sigma=0.9)` · TOML `[source] type = "lpp"` · CLI `highuvlith sources --family lpp` · GUI Source panel · physics → [Pipeline](../pipeline.md#stage-1--source)

</div>

<details markdown="1">
<summary>Flowchart — how the light is made</summary>

```mermaid
flowchart TD
    A["Drive laser<br/><i>CO₂ ~10 µm (Sn, production)<br/>1 µm / 2 µm solid-state</i>"] --> B["Droplet target<br/><i>~25–30 µm Sn at 70 m/s, 50 kHz<br/>pre-pulse flattens, main pulse heats</i>"]
    B --> C["Dense plasma<br/><i>absorbs near n_c ∝ 1/λ²<br/>Sn⁸⁺–Sn¹⁴⁺ / Gd, Tb UTA</i>"]
    C --> D["In-band emission into 2π sr<br/><i>P_2π = P_drive · CE</i>"]
    D --> E["Collector → intermediate focus<br/><i>η_2π→IF (lumped) ·<br/>étendue check G_src vs G_ill</i>"]
    E --> F["IF: average_power_w()<br/><i>250 W (NXE:3400B Sn)</i>"]
    F -. "illuminator + mask +<br/>projection optics (~1–4 %)" .-> G["Wafer<br/><i>source_models::throughput</i>"]
```

</details>

## Key equations

Tin droplets of around 25–30 µm leave a generator at 70 m/s. A pre-pulse flattens each one, and the main pulse of a ~10 µm CO₂ laser heats it into a plasma whose Sn⁸⁺–Sn¹⁴⁺ transition arrays emit into the 2 % band that Mo/Si mirrors reflect. The collector, a normal-incidence Mo/Si mirror, sends that light to the intermediate focus, the hand-off to the scanner's illuminator.

**The usable band.** The plasma emits broadband unresolved-transition-array radiation; the multilayer mirror train, not the plasma, defines the usable band. For Mo/Si that is 2 % ≈ 270 pm around 13.5 nm. For La/B it is ~0.6 % ≈ 40 pm near 6.65 nm, just longward of the boron K edge (188 eV = 6.595 nm); the 6.7 nm Gd preset sits slightly off that peak. The emission optima of the fuels are 6.775 nm for Gd and 6.515 nm for Tb [6].

<figure markdown="span">

![Three reflectance charts: a Mo/Si multilayer peaking near 73 percent at 13.5 nm with a 0.6 nm bandwidth; La/B4C and La/B multilayers near 6.7 nm with much narrower peaks; and Mo/Si reflectance falling with angle of incidence, faster for p polarization.](../assets/images/sim/materials-multilayer-light.png#gh-light-mode-only)
![Three reflectance charts: a Mo/Si multilayer peaking near 73 percent at 13.5 nm with a 0.6 nm bandwidth; La/B4C and La/B multilayers near 6.7 nm with much narrower peaks; and Mo/Si reflectance falling with angle of incidence, faster for p polarization.](../assets/images/sim/materials-multilayer-dark.png#gh-dark-mode-only)

<figcaption><strong>Computed peaks sit above the measured records, because every interface here is ideal.</strong> The Parratt recursion uses CXRO/Henke constants and leaves out interdiffusion and roughness. The records are the best reported measured reflectances, for La/B from Opt. Lett. 40, 3778 (2015). <em>Model: EUV/BEUV multilayer mirrors ✅ (matches the CXRO calculator within 3·10⁻³; no interdiffusion layers by default).</em></figcaption>
</figure>

**Power at intermediate focus.** The in-band power follows the live chain

```math
\begin{aligned}
P_\text{2π} &= P_\text{drive}\,\mathrm{CE}, \\[.6em]
P_\text{IF} &= P_\text{2π}\;\eta_{2\pi\to\text{IF}}\;f_\text{étendue}, \\[.6em]
E_\text{pulse} &= \frac{P_\text{IF}}{f_\text{rep}}
\end{aligned}
```

where η₂π→IF (the `transport_efficiency` field) lumps the collector's solid angle and reflectance with the debris, buffer-gas and spectral-purity losses, and f_étendue is the étendue-limited usable fraction. For the NXE:3400B chain, 21.5 kW × 6 % = 1290 W into 2π sr. The presets use η₂π→IF = 250/1290 ≈ 0.194, calibrated so that the chain lands on the published 250 W at IF (5 mJ per droplet at 50 kHz).

**Drive laser.** Light of wavelength λ_L cannot propagate beyond the plasma critical density, and deposits its energy near it:

```math
n_c = \frac{\varepsilon_0 m_e \omega_L^2}{e^2} = \frac{1.115\times10^{21}}{\lambda_L^2[\mu\text{m}]}\ \text{cm}^{-3}
```

For CO₂ light n_c is ~100× lower than for 1 µm light. The energy goes into a lower-density, optically thinner plasma, and less of the Sn array is lost to opacity broadening. This is the standard explanation for the highest conversion efficiencies being CO₂-driven [1]. In the model the drive laser sets only the CE default at construction and the reported critical density; plasma physics itself is not simulated.

<!-- huv-table: stack -->

| Drive laser | Default CE for Sn | Provenance | Critical density |
|---|---|---|---|
| `Co2` | 6 % | reported | 9.92 × 10¹⁸ cm⁻³ |
| `SolidState1um` | 3 % | reported, laboratory class | 9.85 × 10²⁰ cm⁻³ |
| `Thulium2um` | 4.5 % | projection | 2.79 × 10²⁰ cm⁻³ |

**Étendue** (area × solid angle) is conserved, so the illuminator accepts only a source whose étendue fits its budget. For a small isotropic emitter of diameter d collected over Ω:

```math
\begin{aligned}
G_\text{src} &= \frac{\pi d^2}{4}\,\Omega, \\[.6em]
f_\text{étendue} &= \min\!\left(1,\ \frac{G_\text{ill}}{G_\text{src}}\right)
\end{aligned}
```

The assumed NXE-like geometry (`LppGeometry::nxe_like()`) has d = 200 µm, Ω = 5 sr and G_ill = 3.3 mm²·sr, a commonly quoted illuminator budget, but scanner-specific. G_src is then 0.157 mm²·sr, a margin of 21, so the LPP loses nothing. A DPP-like 1 mm emitter would keep only 84 %, one reason larger discharge plasmas are harder to use ([DPP](dpp.md)).

## Real machines

Measured and announced tin and gadolinium sources; IF is the intermediate focus:

<!-- huv-table: stack -->

| Machine or measurement | Value | Plane and provenance | Reference |
|---|---|---|---|
| Cymer LPP with pre-pulse (2013) | passed 10 W after years "stuck in the watt range" | at IF, demonstrated | [The road to EUV](../history/euv.md#the-source-problem-20012013) |
| NXE:3400B source (end-2017) | 250 W; 21.5 kW CO₂, CE 6 %, 50 kHz, ~5 mJ/pulse; ≥ 125 wph at 20 mJ/cm², 140 wph measured at 246 W | at IF, production | Fomenkov [2]; Miyazaki & Yen [3] |
| NXE:3800E source (2024) | 500 W | at IF, production | ASML Investor Day [4] |
| Industrial source (2026) | ~600 W | plane not stated, reported shipping | Reuters, 23 Feb 2026 |
| Research sources | 740 W (2024); 1 kW at ~100 kHz with two-burst droplet shaping (April 2025); roadmap 1.5–2 kW | at IF, demonstrated / projected | ASML [4], [5] |
| Gd plasma, 0.6 % band (2011–2015) | CE 0.54 % (Higashiguchi; = 1.8 % in a 2 % band), 0.4 % (Cummins), 0.7 % (CO₂-driven), 0.8 % (Yoshida, best per O'Sullivan's review) | measured | [7], [8] |
| Gd plasma, 1064 nm drive (2010) | CE 1.3 %, bandwidth not stated | measured | Otsuka [9] |
| Endo kW-class BEUV concept (2012) | 1 kW at IF from CE 1.5 % and a 160 kW CO₂ drive | design | 2012 EUVL workshop |

The HVM band for charts is therefore ~250 W to ~1 kW at IF. Source power couples tightly to stochastics because each 13.5 nm photon carries 91.84 eV against 6.42 eV at 193 nm, which leaves 14.3× fewer photons per mJ/cm² ([the stochastic frontier](../future/stochastic-frontier.md)).

For gadolinium and terbium the usable band collapses to ~0.6 %, the best measured conversion efficiency is 0.54–0.8 %, and no watt-level in-band source has been demonstrated. Their powers are therefore projections and are labelled so; the tin chain is the one calibrated to the published 250 W. Russia's separate 11.2 nm programme (Xe plasma, Ru/Be mirrors) is on [Beyond EUV](../future/beyond-euv.md).

<figure markdown="span">

![Six laser-produced-plasma chains on a log power axis, from drive laser through in-band emission into 2π and intermediate focus to the wafer, with a table of every value: the tin CO₂ chain reaches 250 W at intermediate focus, the NXE:3800E class 500 W, the Gd and Tb 6.x nm projections about 12 W.](../assets/images/sim/sources-power-chain-lpp-light.png#gh-light-mode-only)
![Six laser-produced-plasma chains on a log power axis, from drive laser through in-band emission into 2π and intermediate focus to the wafer, with a table of every value: the tin CO₂ chain reaches 250 W at intermediate focus, the NXE:3800E class 500 W, the Gd and Tb 6.x nm projections about 12 W.](../assets/images/sim/sources-power-chain-lpp-dark.png#gh-dark-mode-only)

<figcaption><strong>Of six LPP chains, only CO₂-driven tin reaches the production band.</strong> The three factors are the conversion efficiency, the transport to the intermediate focus and the optics to the wafer. The transport, 19.4 %, is calibrated on the NXE:3400B's published 250 W and reused for every chain, which is optimistic for Gd and Tb. An étendue fraction of 1 and the optics trains are assumed. <em>Model: Laser-produced plasma ✅ (🔶 CE defaults, étendue; 🧪 Gd/Tb power) · Dose-limited wafer throughput 🔶.</em></figcaption>
</figure>

## What the model does

`LppSource` in [`lpp.rs`](../../crates/highuvlith-core/src/source_models/lpp.rs) models both regimes behind one struct, selected by `LppFuel` (`Sn`, `Gd`, `Tb`), with the drive-laser technology in `LppDriveLaser` and the source and collector geometry in `LppGeometry`.

- **Spectrum:** `wavelength_nm()` is the in-band centre (13.5 / 6.7 / 6.5 nm) and `bandwidth_pm()` the mirror-selected FWHM (270 / 40 / 39 pm). The line inside the band is a Gaussian, sampled at five points by default. The narrow-band path is an approximation for these 0.6–2 % bands; `compute_multiwavelength` (`[imaging] spectrum = "per_wavelength"`) rebuilds the kernels at every sample.
- **Pupil:** plasma emission is spatially incoherent, so `transverse_coherence()` stays 0 and the default pupil is `Conventional { sigma: 0.9 }`, with σ in (0, 1].
- **Power chain:** live. `in_band_emission_w()` is drive × CE into 2π sr. `in_band_power_w()` multiplies by the transport and étendue fractions and is the power at IF, which `average_power_w()` reports; `pulse_energy_j()` divides it by `rep_rate_hz`. For Sn with CO₂: 1290 W into 2π → 250 W at IF, 5 mJ per droplet, 1.70 × 10¹⁹ photons/s.
- **Tin presets:** `sn_13nm5` equals `sn_with_drive_laser(σ, Co2)`. `sn_13nm5_500w` is the NXE:3800E class: 500 W at IF is ASML's stated source power, and the preset reaches it by an assumed doubling of the drive to 43 kW at the same efficiencies.
- **Gd and Tb presets:** `gd_6nm7` and `tb_6nm5` assume a 10 kW, 1 µm drive at 10 kHz and the Sn-calibrated collection, which is optimistic for La/B collectors. Their `in_band_power_at_if` is labelled a projection.
- **Not modelled:** pulse-to-pulse energy jitter (`shot_to_shot_rms = 0`, so pulses per point has no stochastic effect for LPP today), plasma hydrodynamics, UTA opacity, debris, collector degradation.

The stored fields, and what consumes each one:

<!-- huv-table: fields -->

| Field | Used by | Status |
|---|---|---|
| `fuel` | preset selection; gates the Sn CE report and the Gd/Tb projection label | stored (construction-time) |
| `wavelength_nm`, `bandwidth_pm` | imaging, photon energy and density; `spectral_weights()` → polychromatic focus shifts | live |
| `drive_laser_power_w`, `conversion_efficiency`, `transport_efficiency` | `in_band_emission_w()` → `in_band_power_w()` → `average_power_w()` (transport = 2π sr → IF) | live |
| `rep_rate_hz` | `pulse_energy_j()`; pulses per exposure point in the throughput model | live |
| `spectral_samples`, `spectral_shape`, `illumination` | sampling density, line shape, `intensity_at()` pupil fill | live |
| `drive_laser`, `geometry` | Sn CE default and critical density; étendue-limited fraction | live (optional) |
| pulse jitter, hydrodynamics, opacity, debris, collector lifetime | — | not modelled |

## Derived quantities

`derived_quantities()` reports the chain for each preset; `highuvlith simulate` prints it, and `derived_quantity(name)` reads one value in Python. The 2 µm column rests on a projected CE, and the Gd and Tb powers are projections.

<!-- huv-table: stack -->

| Name | Sn (CO₂) | Sn (2 µm) | Gd 6.7 nm | Tb 6.5 nm | Unit | Meaning |
|---|---|---|---|---|---|---|
| `photon_energy` | 91.84 | 91.84 | 185.05 | 190.74 | eV | hc/λ |
| `in_band_emission_2pi` | 1290 | 967.5 | 70 | 60 | W | P_drive × CE |
| `conversion_efficiency_default` | 0.06 | 0.045 | — | — | — | Sn default for the drive laser, with its provenance |
| `etendue_margin` | 21.0 | 21.0 | 21.0 | 21.0 | — | G_ill / G_src |
| `in_band_power_at_if` | 250 | 187.5 | 13.57 | 11.63 | W | `average_power_w()` |
| `pulse_energy_at_if` | 5.0 × 10⁻³ | 3.75 × 10⁻³ | 1.36 × 10⁻³ | 1.16 × 10⁻³ | J | per droplet |
| `drive_watts_per_if_watt` | 86 | 115 | 737 | 860 | — | P_drive / P_IF |
| `hvm_power_ratio` | 1.00 | 0.75 | 0.054 | 0.047 | — | P_IF / 250 W |

The 1 µm-driven Sn variant has CE 3 %: 645 W into 2π sr, 125 W at IF, ratio 0.50.

<details markdown="1">
<summary>The other 5 derived quantities</summary>

<!-- huv-table: stack -->

| Name | Sn (CO₂) | Sn (2 µm) | Gd 6.7 nm | Tb 6.5 nm | Unit | Meaning |
|---|---|---|---|---|---|---|
| `drive_laser_wavelength` | 10.6 | 2.0 | 1.064 | 1.064 | µm | λ_L |
| `critical_density` | 9.92 × 10¹⁸ | 2.79 × 10²⁰ | 9.85 × 10²⁰ | 9.85 × 10²⁰ | cm⁻³ | n_c |
| `source_etendue` | 0.157 | 0.157 | 0.157 | 0.157 | mm²·sr | G_src |
| `etendue_limited_fraction` | 1 | 1 | 1 | 1 | — | f_étendue |
| `photon_rate_at_if` | 1.70 × 10¹⁹ | 1.27 × 10¹⁹ | 4.58 × 10¹⁷ | 3.80 × 10¹⁷ | photons/s | P_IF / photon energy |

</details>

**From IF to the wafer** the [throughput model](index.md#dose-limited-throughput) applies ten 0.70 mirrors and a 0.65 mask (1.84 %). For the 250 W preset that leaves 4.59 W on the wafer and gives:

- ≈ 154 wafers per hour at 30 mJ/cm²; ≈ 166 at 20 mJ/cm², or ≈ 154 with the specification's 96 fields;
- ≈ 170 pulses per point at 30 mJ/cm²;
- 5,219 photons per (16 nm)² at 30 mJ/cm², or 1.4 % Poisson noise.

The overheads cap the model near 196 wph, whereas the NXE:3800E reaches ≥ 220 wph with faster stages that are not modelled. Through record La/B mirrors (0.641¹¹ ≈ 0.75 %) the 13.6 W Gd projection delivers 0.10 W, ≈ 15 wph.

## Use it in Python

The factories are in [`py_config.rs`](../../crates/highuvlith-py/src/py_config.rs).

<!-- verify-example -->
```python
import highuvlith as huv

src = huv.SourceConfig.lpp_sn_13nm5(sigma=0.9)   # NXE:3400B chain, CO2 drive
gd = huv.SourceConfig.lpp_gd_6nm7()              # projection
tm = huv.SourceConfig.lpp_sn_13nm5(drive_laser="thulium_2um")  # projected 4.5 % CE
print(f"{src.average_power_w:.3g} W at IF, "
      f"etendue margin {src.derived_quantity('etendue_margin'):.3g}")
print(f"2 um drive {tm.average_power_w:.3g} W, Gd {gd.average_power_w:.3g} W")

# The simplified scanner model
r = src.wafer_throughput(dose_mj_cm2=30.0, cd_nm=16.0)
print(f"{r['power_at_wafer_w']:.3g} W at the wafer, {r['wafers_per_hour']:.3g} wph, "
      f"{r['pulses_per_point']:.3g} pulses per point")
rg = gd.wafer_throughput(
    dose_mj_cm2=30.0, optics_transmission=0.641**10, mask_efficiency=0.641)
print(f"Gd through La/B mirrors: {rg['wafers_per_hour']:.3g} wph")

# An aerial image through the NA 0.33 EUV projection pupil
mask = huv.MaskConfig.line_space(cd_nm=27.0, pitch_nm=81.0)
grid = mask.commensurate_grid(size=128, target_pixel_nm=2.0)
engine = huv.SimulationEngine(src, huv.OpticsConfig.euv_nxe(), mask, grid=grid)
aerial = engine.compute_aerial_image(focus_nm=0.0)
```

???+ success "Output"

    ```text
    250 W at IF, etendue margin 21
    2 um drive 188 W, Gd 13.6 W
    4.59 W at the wafer, 154 wph, 170 pulses per point
    Gd through La/B mirrors: 14.8 wph
    ```

## TOML keys

Every key is optional and defaults to the fuel preset; where the fuels differ, the table gives Sn / Gd / Tb. The power at IF is drive × CE × transport × étendue fraction. Complete configs are [`sim_lpp_sn.toml`](../../examples/sim_lpp_sn.toml) and [`sim_lpp_gd.toml`](../../examples/sim_lpp_gd.toml); `highuvlith simulate` prints their derived quantities and includes them in the JSON output. The key list is `LPP_KEYS` in [`config.rs`](../../crates/highuvlith-cli/src/config.rs).

<!-- huv-table: fields -->

| Key | Default | Unit | Meaning |
|---|---|---|---|
| `type` | — | — | `"lpp"` |
| `fuel` | `"sn"` | — | `sn` (13.5 nm), `gd` (6.7 nm) or `tb` (6.5 nm) |
| `preset` | `"nxe3400b"` | — | Sn only: `nxe3400b` (250 W at IF) or `nxe3800e` (500 W; the 43 kW drive behind it is an assumed scaling) |
| `drive_laser` | `"co2"` for Sn | — | `co2`, `solid_state_1um` (`1um`, `nd_yag`) or `thulium_2um` (`2um`, `thulium`); sets the Sn CE default |
| `sigma` | 0.7 | — | top-hat pupil radius, (0, 1]; not with `[illumination]`; the Python presets use 0.9 |
| `wavelength_nm` | 13.5 / 6.7 / 6.5 | nm | centre of the band |
| `bandwidth_pm` | 270 / 40 / 39 | pm | width of the band |
| `spectral_samples` | 5 | — | polychromatic samples |
| `drive_laser_power_w` | 21500 / 10000 / 10000 | W | drive power on the droplets |
| `conversion_efficiency` | 0.06 / 0.007 / 0.006 | — | CE into 2π sr; Sn with CO₂ |
| `transport_efficiency` | 250/1290 | — | in-band 2π sr → IF |
| `rep_rate_hz` | 50000 / 10000 / 10000 | Hz | droplet rate |
| `source_diameter_um` | 200 | µm | plasma diameter for the étendue check |
| `source_diameter_mm` | — | mm | the same in millimetres; give the diameter once |
| `collection_solid_angle_sr` | 5 | sr | collector solid angle |
| `illuminator_etendue_mm2_sr` | 3.3 | mm²·sr | étendue the illuminator accepts |

<details markdown="1">
<summary>Validation — 17 tests</summary>

The first nine tests are in [`lpp.rs`](../../crates/highuvlith-core/src/source_models/lpp.rs), the tenth in `physics.rs` and the next two in `throughput.rs`.

<!-- huv-table: fields -->

| Test | What it pins | Tolerance |
|---|---|---|
| `test_sn_preset_band_and_energy` | 13.5 nm ⇒ 91.84 eV, and the band is 2 % | 0.01 eV |
| `test_power_chain_is_live` | 21.5 kW × 6 % = 1290 W into 2π sr, η = 250/1290, 250 W at IF, 5 mJ per droplet, `hvm_power_ratio` 1; the 500 W class: 500 W, 10 mJ, ratio 2 | exact |
| `test_etendue_check` | G_src = 0.1571 mm²·sr, margin 21.008; a 1 mm source keeps 0.8403; without a geometry there is no limit | fixtures |
| `test_drive_laser_options` | the CE ordering sets the ordering of the IF powers; critical densities for CO₂ and 1.064 µm | fixtures |
| `test_beuv_presets_in_band` | Gd 6.7 nm → 13.57 W at IF, labelled a projection; Tb 11.63 W | exact |
| `test_spectral_weights_sum_to_one` | the weights of the Sn and Gd lines sum to one | 1e-12 |
| `test_incoherent_plasma`, `test_invalid_sigma_rejected` | coherence 0; σ outside (0, 1] is an error | — |
| `test_legacy_toml_without_new_fields_parses` | a file without `drive_laser` and geometry: 68.75 W from its own 25 kW / 5.5 % / 0.05 | 1e-9 |
| `test_plasma_critical_density_fixture` | n_c(λ_L) | fixture |
| `test_beuv_column_transmission` | 0.641¹¹ = 0.75 %, the EUV column inside 1–4 %, ≈ 166 wph at 250 W and 20 mJ/cm² | ranges |
| `test_euv_hvm_like_fixture` | 4.59 W at the wafer, scan speed and pulses per point at 30 mJ/cm² | fixture |
| CLI `test_lpp_nxe3800e_preset` | the two Sn presets; `nxe3800e` with another fuel is an error | exact |
| CLI `test_lpp_drive_laser_and_etendue_fields` | the drive-laser and étendue keys | — |
| CLI `test_legacy_family_tomls_unchanged_by_new_fields` | the legacy 0.05 factor → 64.5 W | exact |
| Python `TestLpp`, `TestThroughput` | the bindings (`tests/python/test_sources_physics.py`) | — |

</details>

<details markdown="1">
<summary>Changes</summary>

**Power is quoted at intermediate focus.** The first versions documented `transport_efficiency` as a "collector-to-wafer" factor (0.05) and reported 68.75 W "at the wafer" (25 kW × 5.5 % × 0.05). That contradicted the ~250 W at IF the page quoted and double-counted optics losses. `average_power_w()` now follows every other family and the industry convention: usable power into the illuminator, in band at IF.

The change came in two steps. `transport_efficiency` became 2π sr → IF (lumped 0.18 → 247.5 W); then the Sn preset adopted the published chain (21.5 kW, 6 %, η = 250/1290 → 250 W). Gd and Tb moved from 3.5 and 3.0 W "at the wafer" to 13.6 and 11.6 W at IF, both projections.

A TOML that sets only `transport_efficiency = 0.05` on the Sn preset now gives 64.5 W at IF; a fully serialized legacy source still gives 68.75 W.

</details>

## See also

- **Sources:** [Discharge-produced plasma](dpp.md), the HVM runner-up with the same power-chain conventions; [XFEL](xfel.md) and [SSMB](ssmb.md), the kilowatt-class accelerator alternatives
- **Imaging:** [Materials](../materials.md) for the multilayer mirrors
- **Playground:** [EUV mirrors](../playground/euv-mirrors.md?calc=multilayer&scenario=ten) and [dose and throughput](../playground/throughput.md?calc=throughput&scenario=kilowatt), browser teaching toys
- **History:** [The road to EUV](../history/euv.md)
- **Outlook:** [Beyond EUV](../future/beyond-euv.md), [Accelerator light sources](../future/accelerator-light-sources.md#the-bar-to-clear-power-at-intermediate-focus), [The stochastic frontier](../future/stochastic-frontier.md)
- **Setup:** [Throughput](index.md#dose-limited-throughput), [TOML configuration](../configuration.md), [`sim_lpp_sn.toml`](../../examples/sim_lpp_sn.toml)

## References

1. O. O. Versolato, "Physics of laser-driven tin plasma sources of EUV radiation for nanolithography," *Plasma Sources Sci. Technol.* **28**, 083001 (2019), doi:10.1088/1361-6595/ab3302.
2. I. Fomenkov, NXE:3400B source parameters, [2017 Source Workshop](https://www.euvlitho.com/2017/S1.pdf); I. Fomenkov et al., *Adv. Opt. Technol.* **6**, 173 (2017), doi:10.1515/aot-2017-0029.
3. Miyazaki & Yen (2019), doi:10.2494/photopolymer.32.195.
4. ASML Investor Day, 14 November 2024 (SEC exhibit 99.4): NXE:3800E "500W EUV Source", 740 W demonstrated.
5. ASML Annual Report 2025, p. 31: 1 kW EUV source demonstrated (April 2025).
6. Gd/Tb emission optima (6.775 nm / 6.515 nm), doi:10.1063/1.3506520.
7. T. Higashiguchi et al., *Appl. Phys. Lett.* **99**, 191502 (2011), doi:10.1063/1.3660275: 0.54 % CE in the 0.6 % band.
8. CO₂-laser-driven Gd plasma, 0.7 % CE in the 0.6 % band, *Opt. Express* **21**, 31837 (2013).
9. T. Otsuka et al., *Appl. Phys. Lett.* **97**, 111503 (2010): 1.3 % CE with a 1064 nm drive.

**Where next:** ← [VUV excimer](vuv-excimer.md) · [Discharge-produced plasma](dpp.md) → · Related: [The road to EUV](../history/euv.md) · [Beyond EUV](../future/beyond-euv.md) · [Capability matrix](../capability-matrix.md#light-sources)
