---
description: "Every TOML table and key the highuvlith CLI reads, with its default, its validation, the subcommand that reads it and the Python name beside it; grades copied from the capability matrix."
---

# TOML configuration

**Status:** ✅ Implemented — every table and key on this page is parsed, defaulted and validated by the CLI (`config.rs` and the subcommand modules); the physics behind a key keeps its own grade, copied from the matrix beside each table · [matrix](capability-matrix.md#frontends-and-infrastructure)

<p class="huv-lead">The reference for the TOML files the command line reads: one file describes one run, every table is strict, and every key was checked against the code. Use it to write or debug a config, not to learn the physics: each table names its Python equivalent (Python and the GUI never read these files) and links the page that explains its keys.</p>

**Same thing elsewhere:** Python `highuvlith.api` keywords (the Python column of each table) · CLI `highuvlith <subcommand> --config file.toml` · GUI panels build the same objects · physics → [Simulation pipeline](pipeline.md)

## Find by task

| I want to … | Go to |
|---|---|
| pick a light source and see which keys it reads | [`[source]`](#source) — the family index, then the per-family rows |
| understand why a key was rejected | [Strict keys](#strict-keys) |
| choose the optics and its preset | [`[optics]`](#optics) |
| override the source's pupil fill | [`[illumination]`](#illumination) |
| draw the pattern | [`[mask]`](#mask) |
| control the grid, dose, focus and threshold | [`[grid]`](#grid) · [`[process]`](#process) |
| switch the imaging model (vector, polychromatic, defocus) | [`[imaging]`](#imaging) |
| run a LIGA, grayscale, interference, volumetric, Talbot or ghost-lithography job | [`[deep]`](#deep) — and the measured dose window under [mode: volumetric](#mode-volumetric) |
| run ILT, OPC, SRAF or SADP/SAQP | [`[optimize]`](#optimize) |
| estimate wafers per hour | [`[throughput]`](#throughput) |
| find the config that shows a feature | [Examples](#examples) |
| compare the volumetric defaults of the CLI, Python and the GUI | [Reference → Defaults by front end](reference/index.md#defaults-by-front-end) |

## File structure

```toml
[source]          # light source (selected by `type`)
[optics]          # projection optics (selected by `type`)
[illumination]    # optional pupil fill, overrides the source's own fill
[mask]            # pattern (selected by `pattern`)
[grid]            # simulation grid (optional)
[process]         # dose, focus, threshold, CD target (optional)
[imaging]         # engine settings (optional), incl. [imaging.vector]
[deep]            # `highuvlith deep` only (selected by `mode`)
[optimize]        # `highuvlith optimize` only (selected by `method`)
[throughput]      # `highuvlith throughput` only (optional)
```

Every table is optional at the schema level; each subcommand requires the tables it reads and says so (`this command needs an [optics] table (e.g. [optics] na = 0.75)`). When a value comes from a source or optics *preset*, the preset is named and `highuvlith sources --family <type>` prints its numbers and the TOML that selects it.

## Which subcommand reads which table

`✓` required, `○` optional, `–` not read. A table that a subcommand does not read is not validated: the run continues, and stderr says `note: [deep] is not read by simulate (ignored and not validated; the deep subcommand reads it)`. One file may therefore serve several subcommands. `sources` and `materials` read no config file.

<!-- huv-table: compact -->
| Subcommand | source | optics | illumination | mask | grid | process | imaging | its own |
|---|---|---|---|---|---|---|---|---|
| `simulate`, `sweep` | ✓ | ✓ | ○ | ✓ | ○ | ○ | ○ | – |
| `deep`, `liga` | ○ ¹ | – | – | ✓ | ○ | – | – | ✓ `[deep]` |
| `deep`, `grayscale` | – | – | – | – | ○ | – | – | ✓ `[deep]` |
| `deep`, `interference` | ✓ | – | – | – | ○ | – | – | ✓ `[deep]` |
| `deep`, `volumetric` | ✓ | ✓ | ○ | ✓ | ○ | ○ | ○ | ✓ `[deep]` |
| `deep`, `talbot` | ✓ | – | – | ✓ | ○ | – | – | ✓ `[deep]` |
| `deep`, `ghost` | – ² | – | – | ✓ | ○ | – | – | ✓ `[deep]` |
| `optimize`, `ilt` / `opc` / `sraf` | ✓ | ✓ | ○ | ✓ | ○ | ○ | ○ | ✓ `[optimize]` |
| `optimize`, `sadp` / `saqp` | – | – | – | – | – | – | – | ✓ `[optimize]` |
| `throughput` | ✓ | – | – | ○ ³ | – | ○ ⁴ | – | ○ `[throughput]` |

The second word is the `mode` of `[deep]` or the `method` of `[optimize]`.

1. The spectrum, unless `flux_density` or `critical_energy_kev` is given.
2. The pair source is described by `[deep]` keys.
3. The drawn CD, for the photon statistics.
4. `dose_mj_cm2` only.

## Strict keys

Silently ignored keys were a reported trap (for example a Python keyword such as `numerical_aperture` written into TOML, or the DPP spelling of a key in an LPP config). Every table is therefore strict:

1. **Unknown keys are errors** with the line, a did-you-mean suggestion and the keys the selected context reads:

    ```text
    Error: typo.toml: TOML parse error at line 3, column 1
      |
    3 | conversion_efficency = 0.05
      | ^^^^^^^^^^^^^^^^^^^^
    unknown key `conversion_efficency` in [source] — did you mean `conversion_efficiency`?
    keys read by [source] type = "lpp": type, fuel, preset, drive_laser, wavelength_nm, bandwidth_pm, sigma, spectral_samples, drive_laser_power_w, conversion_efficiency, transport_efficiency, rep_rate_hz, source_diameter_um, source_diameter_mm, collection_solid_angle_sr, illuminator_etendue_mm2_sr
    ```

2. **Keys that exist but are not read by the selected `type` / `pattern` / `shape` / `mode` / `method` are errors** naming the context that does read them:

    ```text
    Error: [source] type = "lpp" does not use 1 of the given keys:
      - `collector_efficiency` is only read by type = "dpp" — did you mean `conversion_efficiency`?
    keys read by [source] type = "lpp": type, fuel, preset, drive_laser, ...
    ```

3. **Conditional rules**: a key that only takes effect together with another one (or that another key replaces) is rejected with the reason, e.g.

    ```text
    Error: [deep] mode = "volumetric" does not use 1 of the given keys:
      - `car_k_amp` is not used here: the chemically amplified bake keys need peb = "car"
    ```

Nested tables are strict too (`[imaging.vector]`, `[[mask.features]]`, `[[deep.filters]]`).

## `[source]`

One flat table for every source family, selected by `type`. Family keys are optional and default to the family's reference preset.

**Back-compatibility.** Without `type` the legacy VUV source is built: `wavelength_nm` (default 157.63), `sigma` (0.7), `bandwidth_pm` (1.1), `rep_rate_hz` (4000) — every pre-multi-source config (e.g. [`examples/sim.toml`](../examples/sim.toml)) runs unchanged.

**Derived wavelengths.** For families whose wavelength is set by the machine (synchrotron undulator, HHG, X-ray tube, betatron, Smith–Purcell with a grating period, soft X-ray laser lines) an explicit `wavelength_nm` is a *cross-check*, rejected when it disagrees with the derived value by more than 5 % (HHG: 1 %, because adjacent harmonics are only 2/q apart; SXRL: 1 % of the fixed lasing line).

### Family index

One row per `type`, with the family's page (linked at its TOML-keys section, where every key the CLI reads for that family is documented), the Python factories that build the same presets, and the grade copied from the [capability matrix](capability-matrix.md#light-sources). The DUV/UV heritage presets are `vuv`-family sources selected by `preset`.

<!-- huv-table: stack -->
| `type` | Family page | Python (`SourceConfig.…`) | Grade (matrix) |
|---|---|---|---|
| `vuv` | [VUV excimer](sources/vuv-excimer.md#toml-keys) | `f2_laser()`, `ar2_laser()` | ✅ Implemented (🧪 Ar₂ preset) |
| `vuv` + `preset = "arf"`, `"krf"`, `"hg_i"`, `"hg_h"`, `"hg_g"` | [DUV/UV heritage](sources/duv-heritage.md#toml-keys) | `arf_laser()`, `krf_laser()`, `hg_i_line()`, `hg_h_line()`, `hg_g_line()` | ✅ Implemented (🔶 representative parameters) |
| `lpa_fel` | [LPA-FEL](sources/lpa-fel.md#toml-keys) | `lpa_fel_bella_25nm()`, `lpa_fel(...)` | 🔶 Simplified |
| `lpp` | [Laser-produced plasma](sources/lpp.md#toml-keys) | `lpp_sn_13nm5()`, `lpp_sn_13nm5_500w()`, `lpp_gd_6nm7()`, `lpp_tb_6nm5()` | ✅ Implemented (🔶 CE defaults, étendue; 🧪 Gd/Tb power) |
| `dpp` | [Discharge-produced plasma](sources/dpp.md#toml-keys) | `dpp_sn_13nm5()`, `dpp_xe_13nm5()` | 🔶 Simplified |
| `synchrotron` | [Synchrotron](sources/synchrotron.md#toml-keys) | `synchrotron_compact_euv()`, `synchrotron_undulator(...)`, `synchrotron_liga_bending_magnet()` | ✅ Implemented (🔶 coherence bound) |
| `hhg` | [High-harmonic generation](sources/hhg.md#toml-keys) | `hhg_ne_13nm5()`, `hhg_ar_30nm()`, `hhg(...)` | ✅ Implemented (🔶 harmonic intensities) |
| `xfel` | [XFEL](sources/xfel.md#toml-keys) | `xfel_flash_13nm5()`, `xfel_fermi_seeded()`, `xfel_cw_sc_13nm5()`, `xfel_erl_13nm5()` | ✅ Implemented (🧪 CW-SC and ERL presets) |
| `sxrl` | [Soft X-ray laser](sources/soft-xray-laser.md#toml-keys) | `sxrl_ar_46nm9()`, `sxrl_ag_13nm9()`, … | ✅ Implemented (🔶 assumed splits, no gain) |
| `xray_tube` | [X-ray tube](sources/xray-tube.md#toml-keys) | `xray_tube(...)` | 🔶 Simplified (✅ lines, edges, Duane–Hunt, Be window) |
| `ics` | [Inverse Compton](sources/inverse-compton.md#toml-keys) | `ics_compact_euv_13nm5()`, `ics(...)` | 🧪 Theoretical |
| `betatron` | [Betatron](sources/betatron.md#toml-keys) | `betatron(...)` | 🧪 Theoretical |
| `ssmb` | [SSMB](sources/ssmb.md#toml-keys) | `ssmb_euv_13nm5()`, `ssmb(...)` | 🧪 Theoretical |
| `smith_purcell` | [Smith–Purcell](sources/smith-purcell.md#toml-keys) | `smith_purcell(...)` | 🧪 Theoretical |
| `entangled` | [Entangled photons](sources/entangled-photon.md#toml-keys) | `entangled_noon(...)` | 🧪 Theoretical |

### Shared keys

<!-- huv-table: fields -->
| Key | Type | Default | Units | Read by | Meaning |
|---|---|---|---|---|---|
| `type` | string | `"vuv"` | — | all | source family: a `type` of the family index |
| `wavelength_nm` | float | family preset | nm | all except the families noted | centre wavelength; finite, > 0; cross-checked where derived |
| `sigma` | float | 0.7 | — | `vuv`, `lpa_fel`, `lpp`, `dpp` (the others derive their fill) | radius of the top-hat pupil fill, (0, 1]; not together with `[illumination]` |
| `bandwidth_pm` | float | preset | pm | `vuv`, `lpa_fel`, `lpp`, `dpp`, synchrotron `bending_magnet` | spectral width, FWHM |
| `spectral_samples` | integer | preset | — | all | wavelength samples of polychromatic imaging; ≥ 1 |

### Per-family keys

Each family's page explains its keys, with defaults and units (linked in the index above). The exact key sets are those of `config.rs` (`*_KEYS`); a key outside the row of the selected family is rejected.

<details markdown="1">
<summary>The key set of every family</summary>

<!-- huv-table: stack -->

| `type` (status) | Keys read (besides `type`) |
|---|---|
| `vuv` ✅ (🧪 Ar₂ preset; 🔶 heritage parameters) | `preset`, `wavelength_nm`, `bandwidth_pm`, `sigma`, `rep_rate_hz`, `spectral_samples` |
| `lpa_fel` 🔶 | `wavelength_nm`, `sigma`, `bandwidth_pm`, `spectral_samples`, `electron_energy_mev`, `pulse_duration_fs`, `rep_rate_hz`, `pulse_energy_uj`, `period_mm`, `undulator_k`, `num_periods`, `peak_current_a`, `norm_emittance_um`, `electron_energy_spread_rel`, `beta_m` |
| `lpp` ✅ (🔶 CE defaults, étendue; 🧪 Gd/Tb power) | `fuel`, `preset`, `drive_laser`, `wavelength_nm`, `bandwidth_pm`, `sigma`, `spectral_samples`, `drive_laser_power_w`, `conversion_efficiency`, `transport_efficiency`, `rep_rate_hz`, `source_diameter_um`, `source_diameter_mm`, `collection_solid_angle_sr`, `illuminator_etendue_mm2_sr` |
| `synchrotron`, `beamline = "undulator"` ✅ (🔶 coherence bound) | `beamline`, `electron_energy_gev`, `period_mm`, `undulator_k`, `num_periods`, `harmonic`, `ring_current_ma`, `emittance_x_nm_rad`, `emittance_y_nm_rad`, `electron_energy_spread_rel`, `wavelength_nm`, `spectral_samples` |
| `synchrotron`, `beamline = "bending_magnet"` ✅ | `beamline`, `electron_energy_gev`, `field_t`, `ring_current_ma`, `wavelength_nm`, `bandwidth_pm`, `spectral_samples` |
| `hhg` ✅ (🔶 harmonic intensities) | `gas`, `driver_wavelength_nm`, `driver_intensity_w_cm2`, `harmonic`, `monochromator_bandwidth_pm`, `full_comb`, `comb_passband_nm`, `pulse_energy_nj`, `rep_rate_hz`, `pulse_duration_fs`, `driver_average_power_w`, `conversion_efficiency`, `wavelength_nm`, `spectral_samples` |
| `xfel` ✅ (🧪 CW-SC and ERL presets) | `xfel_preset`, `preset`, `mode`, `pierce_parameter`, `rel_bandwidth`, `wavelength_nm`, `pulse_energy_uj`, `pulse_duration_fs`, `rep_rate_hz`, `electron_energy_mev`, `period_mm`, `undulator_length_m`, `peak_current_a`, `norm_emittance_um`, `electron_energy_spread_rel`, `beta_m`, `spectral_samples` |
| `ics` 🧪 | `wavelength_nm`, `laser_wavelength_nm`, `laser_a0`, `electron_energy_mev`, `collection_half_angle_mrad`, `electron_energy_spread_rel`, `pulse_energy_nj`, `rep_rate_hz`, `bunch_charge_pc`, `laser_pulse_energy_mj`, `electron_spot_um`, `laser_spot_um`, `spectral_samples` |
| `ssmb` 🧪 | `ring_energy_mev`, `modulation_wavelength_nm`, `wavelength_nm`, `average_power_w`, `average_current_a`, `peak_current_a`, `bunching_factor`, `radiator_periods`, `radiator_k`, `spectral_samples` |
| `entangled` 🧪 | `wavelength_nm`, `num_photons`, `fidelity`, `pair_rate_hz`, `spectral_samples` |
| `xray_tube` 🔶 (✅ lines, edges, Duane–Hunt, Be window) | `anode`, `kvp`, `current_ma`, `be_window_um`, `wavelength_nm`, `spectral_samples` |
| `dpp` 🔶 | `fuel`, `sigma`, `wavelength_nm`, `bandwidth_pm`, `spectral_samples`, `electrical_power_w`, `conversion_efficiency`, `source_diameter_mm`, `source_diameter_um`, `source_length_mm`, `collection_solid_angle_sr`, `collector_efficiency`, `illuminator_etendue_mm2_sr`, `rep_rate_hz` |
| `sxrl` ✅ (🔶 assumed splits, no gain) | `scheme`, `rel_linewidth`, `rel_bandwidth`, `pulse_energy_uj`, `rep_rate_hz`, `pulse_duration_ps`, `wavelength_nm`, `spectral_samples` |
| `betatron` 🧪 | `electron_energy_mev`, `plasma_density_cm3`, `betatron_amplitude_um`, `interaction_length_mm`, `bunch_charge_pc`, `rep_rate_hz`, `pulse_duration_fs`, `wavelength_nm`, `spectral_samples` |
| `smith_purcell` 🧪 | `wavelength_nm`, `grating_period_nm`, `electron_energy_kev`, `diffraction_order`, `observation_angle_deg`, `num_periods`, `beam_current_na`, `impact_height_nm`, `coupling_efficiency`, `collection_half_angle_mrad`, `electron_energy_spread_rel`, `spectral_samples` |

</details>

### Aliases, spellings and conditional rules

<!-- huv-table: stack -->

| Case | Behaviour |
|---|---|
| `collection_solid_angle_sr` / `collector_solid_angle_sr` | Same key (sr) for **both** LPP and DPP; the DPP spelling is a serde alias. Giving both spellings is a duplicate-key error. |
| `source_diameter_um` / `source_diameter_mm` | Both accepted by LPP and DPP, converted (1 mm = 1000 µm). Giving both: `[source] give the plasma diameter once: source_diameter_um OR source_diameter_mm (1 mm = 1000 µm)`. |
| `current_ma` / `tube_current_ma` | X-ray tube current (mA); `current_ma` is the Python / serialized name, `tube_current_ma` an alias. |
| `rel_linewidth` / `rel_bandwidth` (SXRL) | Δλ/λ; `rel_bandwidth` is the fallback spelling. Both at once: rejected (`rel_bandwidth is the fallback spelling of rel_linewidth (give one)`). |
| `preset` / `xfel_preset` (XFEL) | `preset` is an alias; if both are given they must agree. |
| `sigma` with `[illumination]` | Rejected: the pupil fill comes from `[illumination]`. |
| `lpa_fel` beam keys | `num_periods`, `peak_current_a`, `norm_emittance_um`, `electron_energy_spread_rel`, `beta_m` need an undulator (`period_mm` **and** `undulator_k`). |
| synchrotron undulator `electron_energy_spread_rel` | Read only together with `emittance_x_nm_rad` / `emittance_y_nm_rad` (the ring beam). |
| HHG `full_comb = true` | `harmonic`, `monochromator_bandwidth_pm` and `wavelength_nm` rejected; without it `comb_passband_nm` is rejected. |
| HHG `driver_average_power_w` | Derives the harmonic power (driver × efficiency); `pulse_energy_nj` is then rejected. |
| XFEL seeded vs SASE | Seeded mode (`mode = "seeded"`, or the `fermi` preset) rejects `pierce_parameter`; SASE rejects `rel_bandwidth`. An explicit `pierce_parameter` disables the machine derivation, so the machine keys are then rejected. |
| ICS collision keys | Any of `bunch_charge_pc`, `laser_pulse_energy_mj`, `electron_spot_um`, `laser_spot_um` derives the yield; `pulse_energy_nj` is then rejected. |
| SSMB `bunching_factor` | With it the power is derived (∝ b²), so `average_power_w` is rejected. |

### Presets at a glance

`highuvlith sources` lists every preset with λ, bandwidth, usable power and a headline derived quantity; `--family <type>` prints the `[source]` TOML of each preset and all derived quantities. The CLI preset names map to TOML as follows (non-obvious cases):

<!-- huv-table: key -->
| `sources` preset | `[source]` TOML |
|---|---|
| `vuv / legacy` | `wavelength_nm = 157.63` (no `type`) |
| `lpp / sn_co2` | `type = "lpp"`, `fuel = "sn"` |
| `lpp / sn_500w` | `type = "lpp"`, `preset = "nxe3800e"` |
| `lpp / sn_1um` | `drive_laser = "solid_state_1um"` |
| `lpp / sn_2um` | `drive_laser = "thulium_2um"` |
| `synchrotron / compact_euv` | undulator, `emittance_x_nm_rad = 10.0`, `emittance_y_nm_rad = 0.1` |
| `hhg / ar_q27` | `gas = "ar"`, `driver_intensity_w_cm2 = 2.0e14`, `harmonic = 27` |
| `hhg / ar_full_comb` | `gas = "ar"`, `driver_intensity_w_cm2 = 2.0e14`, `full_comb = true` |
| `ics / collision` | the four collision keys, `rep_rate_hz = 1.0e8` |
| `ssmb / radiator` | `average_current_a = 1.0`, `radiator_periods = 100`, `radiator_k = 1.6` |
| `smith_purcell / xray_1nm` | `grating_period_nm = 0.335` |

## `[illumination]`

Optional pupil fill that **overrides** the source family's own fill (e.g. the near-coherent Gaussian of an FEL). Source power and étendue bookkeeping are unchanged. With `[illumination]` present, `[source] sigma` is rejected.

<!-- huv-table: stack -->

| `shape` | Keys | Defaults and validation |
|---|---|---|
| `conventional` | `sigma` | required, (0, 1] |
| `coherent_gaussian` | `sigma` (Gaussian width) | required, (0, 1] |
| `annular` | `sigma_inner`, `sigma_outer` | required; inner in [0, 1], outer in (0, 1], inner < outer |
| `dipole` | `sigma_center`, `sigma_radius`, `orientation_deg` | poles at `orientation_deg` (default 0: poles on x) and 180° from it; `sigma_radius` ≤ `sigma_center`, and their sum ≤ 1 |
| `quadrupole` | `sigma_center`, `sigma_radius`, `opening_angle_deg` | same pole checks; opening angle in (0, 90], default 90 |

Python takes the same shape names and the same parameters in the same order: `SourceConfig.with_illumination("dipole", sigma_center, sigma_radius, orientation_deg)`. `[source] sigma` corresponds to the `sigma` argument of the family factories (`f2_laser(sigma=0.7)`).

**See also:** grade ✅ Implemented ([matrix](capability-matrix.md#core-imaging)) · Python [`SourceConfig`](python-api.md)

## `[optics]`

Selected by `type` (default `"refractive"`). Keys of another type are rejected naming the owner. The physics is on [Optical systems](./optics.md).

<!-- huv-table: compact -->
| Key | Meaning | `refractive` | `schwarzschild` | `euv_projection` | `zone_plate` |
|---|---|---|---|---|---|
| `preset` | named starting point; explicit keys override it | `immersion_193i` | `euv`, `beuv`, `soft_xray` | `nxe` (default), `high_na` | — |
| `na` | numerical aperture at the wafer | 0.75 | 0.33 / 0.25 / 0.1 | 0.33 / 0.55 | 0.1 |
| `flare_fraction` | uniform stray light, as a fraction | 0.02 | 0.03 / 0.05 / 0.05 | 0 | — |
| `immersion_index` | index of the medium at the wafer | 1.0 (preset 1.437) | — | — | — |
| `central_obscuration` | radius of the blocked centre, as a fraction of NA | — | 0.25 / 0.3 / 0.3 | 0 / 0.2 (assumed) | — |
| `mirror_reflectivity` | reflectivity of each of the two mirrors | — | 0.67 / 0.50 / 0.3 | — | — |
| `transmission` | transmission of the whole system | — | — | 1.0 | — |
| `zernike` | wavefront aberrations, in waves | ✓ | — | ✓ | — |
| `axial_chromatic_nm_per_pm` | focus shift with the wavelength, nm per pm | 15 | — | — | — |
| `paraxial_defocus` | paraxial instead of exact defocus phase | false | false | false | false |
| `outer_zone_width_nm` | width of the outermost zone, nm | — | — | — | λ/(2·NA) |
| `multilayer_pupil` | angle-dependent response of the mirror coating | — | opt-in | opt-in | — |

A cell holds the default; values separated by a slash follow the order of the presets, and "—" marks a key that the type does not read. `preset` is a string, `zernike` a list `[[index, waves], ...]`, `paraxial_defocus` a boolean, `multilayer_pupil` a table (below), every other key a float.

A Schwarzschild without `preset` takes it from the wavelength: below 3 nm `soft_xray`, below 10 nm `beuv`, else `euv`. The default of `axial_chromatic_nm_per_pm` is a CaF₂ / 157 nm figure.

What is checked:

- `flare_fraction` and `central_obscuration` in [0, 1); `mirror_reflectivity` and `transmission` in [0, 1]. The last two matter only for `[imaging] normalization = "absolute"`.
- Dry NA in (0, 1); with `immersion_index` (≥ 1), NA ≤ 0.95 × index.
- Zernike indices 1–37 (Fringe).
- Zone plate: `na` **or** `outer_zone_width_nm`, not both; each follows from the other.

Grades are copied from the [capability matrix](capability-matrix.md#optical-systems):

<!-- huv-table: stack -->
| `type` (preset) | Grade (matrix) | Python |
|---|---|---|
| `refractive` | ✅ Implemented | `OpticsConfig(numerical_aperture=0.75, reduction=4.0, flare_fraction=0.02)`; `na` is `numerical_aperture`, `zernike` is `add_aberration(fringe_index, coefficient_waves)` |
| `refractive`, `preset = "immersion_193i"` | ✅ Implemented | `OpticsConfig.immersion_193i()` (`immersion_index` 1.437, NA 1.35) |
| `schwarzschild` | ✅ Implemented | `OpticsConfig.schwarzschild(...)` |
| `euv_projection` (`nxe`, `high_na`) | 🔶 Simplified — isotropic wafer-side pupil; the High-NA 0.2·NA obscuration is an assumption; anamorphic magnification and mask 3D not modelled | `OpticsConfig.euv_nxe()`, `OpticsConfig.euv_high_na()` |
| `zone_plate` | ✅ Implemented | `OpticsConfig.zone_plate(...)` |
| `[optics.multilayer_pupil]` | 🔶 Simplified — user-supplied angle maps | `OpticsConfig.with_multilayer_pupil(...)` |

Two pairings print a warning. A refractive lens below 50 nm: no transparent lens material exists there. A centrally obscured Schwarzschild with a nearly coherent fill (σ ≲ obscuration): the obscuration blocks the zero order, and the CLI warns about dark-field imaging when the clear-field intensity falls below 1 %. Use `euv_projection` or a larger fill.

### `[optics.multilayer_pupil]`

The opt-in, angle-dependent multilayer pupil (🔶), for Schwarzschild and EUV projection only; the parameters are those of Python's `OpticsConfig.with_multilayer_pupil`:

```toml
[optics]
type = "euv_projection"

[optics.multilayer_pupil]
# per mirror: [center_deg, tilt_deg, azimuth_deg, radial_deg]
mirrors   = [[0.0, 0.0, 0.0, 15.0], [0.0, 0.0, 0.0, 15.0]]
coating   = "mo_si"   # mo_si (default) | la_b4c | la_b
periods   = 40        # bilayers (default 40)
period_nm = 6.9       # default 6.9
gamma     = 0.4       # heavy-layer fraction Γ (default 0.4)
```

`mirrors` must list at least one mirror. Each mirror's incidence angle across the pupil is θ(p) = |center + tilt·(p·u_azimuth) + radial·|p|²|, with p normalized to NA. The maps are **user assumptions**: real maps come from ray-tracing a design, which the repository does not contain.

All mirrors share one coating, and the amplitude is polarization-averaged even in vector mode. With the default clear-field normalization the angle dependence shows up as apodization and phase, not as a dose change. While a multilayer is attached, `mirror_reflectivity` (Schwarzschild) is ignored and `transmission` (EUV projection) multiplies it.

Unknown keys in the sub-table are errors. `simulate` prints the mirror count and the coating on its `Optics:` line and sets `multilayer_pupil = true` in its JSON.

## `[mask]`

Selected by `pattern` (default `"line_space"`). The model is on [Masks](./masks.md), the metrics on [Metrics and process window](./metrics-and-process-window.md).

`pattern = "line_space"`:

<!-- huv-table: fields -->
| Key | Type | Default | Units | Meaning |
|---|---|---|---|---|
| `cd_nm` | float | 65 | nm | width of the opaque line |
| `pitch_nm` | float | 180 | nm | period |
| `orientation` | string | `"vertical"` | — | lines along y; or `horizontal` |
| `offset_nm` | float | 0 | nm | centre of one line along the periodic axis |

`pattern = "contact_holes"`:

<!-- huv-table: fields -->
| Key | Type | Default | Units | Meaning |
|---|---|---|---|---|
| `diameter_nm` | float | required | nm | side of the square hole |
| `pitch_nm` | float | required | nm | pitch along x |
| `pitch_y_nm` | float | `pitch_nm` | nm | pitch along y |

`pattern = "features"` reads `features`, an array of `[[mask.features]]` tables (nm) painted in order. Each entry is tagged by `type`, with the names of Python's `MaskConfig.from_features` dicts:

<!-- huv-table: key -->
| `type` | Keys |
|---|---|
| `rect` | `x`, `y`, `w`, `h` |
| `polygon` | `vertices = [[x, y], ...]`, even-odd fill |
| `gray_rect` | `x`, `y`, `w`, `h`, `transmittance` in [0, 1] |
| `line_space` | `cd`, `pitch`; optional `orientation`, `offset` |
| `rect_array` | `w`, `h`, `pitch_x`, `pitch_y`; optional `offset_x`, `offset_y` |

Every pattern also reads:

<!-- huv-table: fields -->
| Key | Type | Default | Units | Meaning |
|---|---|---|---|---|
| `dark_field` | bool | false | — | the default is true for `contact_holes` |
| `mask_type` | string | `"binary"` | — | or `att_psm` |
| `transmission` | float | 0.06 | — | `att_psm` only |
| `phase_deg` | float | 180 | deg | `att_psm` only |

Python: `MaskConfig.line_space(...)`, `MaskConfig.contact_hole(...)` and `MaskConfig.from_features(features, dark_field=False, mask_type="binary", transmission=0.06, phase_deg=180.0)` take the names of the keys above. Python's `mask_type` also accepts `"alt_psm"` (imaged as binary), which TOML rejects.

Grades are copied from the [capability matrix](capability-matrix.md#masks-metrics-and-process-window):

<!-- huv-table: key -->
| Capability | Grade (matrix) |
|---|---|
| Mask model and types (binary, attenuated PSM) | 🔶 Simplified |
| Exact thin-mask spectrum | ✅ Implemented |
| Antialiased rasterization | ✅ Implemented |

## `[grid]`

<!-- huv-table: fields -->
| Key | Type | Default | Units | Meaning |
|---|---|---|---|---|
| `size` | integer | 256 | pixels | side of the square field; a power of two |
| `pixel_nm` | float | 1.0 | nm | side of one pixel; > 0 |
| `commensurate` | bool | true | — | fit the pixel to whole mask periods, see below |

The FFT makes the field periodic, so an incommensurate field images a truncated grating. With `commensurate = true` the pixel is adjusted so that the field holds a whole number of mask periods, never coarser unless one period does not fit, and a note is printed:

```text
note: pixel 2 nm -> 1.875000 nm so the 240.000 nm field holds 4 whole periods of the 60 nm mask cell
(the FFT makes the field periodic); set [grid] commensurate = false to keep the configured pixel
```

Python: `GridConfig(size=512, pixel_nm=1.0)`; the Python default size is 512, the TOML default 256. `GridConfig.commensurate(...)` and `MaskConfig.commensurate_grid(...)` make the same adjustment; `MaskConfig.check_commensurate(grid)` raises instead of adjusting.

**See also:** commensurate periodic grids ✅ Implemented ([matrix](capability-matrix.md#masks-metrics-and-process-window))

## `[process]`

<!-- huv-table: fields -->
| Key | Type | Default | Units | Meaning |
|---|---|---|---|---|
| `dose_mj_cm2` | float | 30 | mJ/cm² | finite, > 0; the nominal dose of the threshold resist (`simulate`, `sweep`, `optimize`), and the dose that `throughput` and `deep` mode `volumetric` fall back to |
| `focus_nm` | float | 0 | nm | finite; read by `simulate` (`--focus` overrides it) and by mode `volumetric` |
| `threshold` | float | 0.3 | clear-field intensity | finite, > 0; the printing threshold at the nominal dose |
| `cd_target_nm` | float | drawn line / hole width | nm | > 0; read by `sweep`, which requires it for a free-form mask |
| `cd_tolerance_pct` | float | 10 | % of target | (0, 100); the process window of `sweep` |

Constant-threshold resist (🔶): at dose $d$ the printed contour is the intensity

```math
I_{\mathrm{print}}(d) = \mathrm{threshold} \cdot \frac{d_{\mathrm{nominal}}}{d}
```

which is how `simulate --dose` and the dose axis of `sweep` move the edge.

Python: `ProcessConfig(dose_mj_cm2=30.0, focus_nm=0.0, development_time_s=60.0)`; the threshold is the `threshold` keyword of `simulate_line_space` and `process_window`.

**See also:** process window / ED analysis 🔶 Simplified ([matrix](capability-matrix.md#masks-metrics-and-process-window)) · [Metrics and process window](metrics-and-process-window.md)

## `[imaging]`

<!-- huv-table: fields -->
| Key | Type | Default | Meaning |
|---|---|---|---|
| `defocus_model` | string | `"exact"` | `exact`: defocus inside the pupil, per source point. `kernel_phase`: legacy approximation, valid only for on-axis near-coherent fills |
| `max_kernels` | integer | 20 | ≥ 1; SOCS kernels per kernel set |
| `kernel_energy_fraction` | float | 1.0 | (0, 1]; stop once the kernels capture this fraction of the TCC trace |
| `source_points_per_axis` | integer | adaptive | ≥ 1; 1 is a single coherent point |
| `spectrum` | string | `"monochromatic"` | or `narrow_band`, `per_wavelength`; see below |
| `normalization` | string | `"clear_field"` | `clear_field`: a clear mask is 1. `absolute`: relative to the incident illumination, with mirror reflectivity and transmission |
| `vector` | table | absent | absent is scalar imaging; the [`[imaging.vector]`](#imagingvector) table |

`spectrum = "narrow_band"` shifts the focus of each spectral sample and keeps the kernels of the centre wavelength; `"per_wavelength"` rebuilds the TCC for every sample. `simulate` and `sweep` read the key; mode `volumetric` and `optimize` require `monochromatic`. In Python the choice is a method: `compute_aerial_image`, `compute_polychromatic` or `compute_multiwavelength`.

The other settings are keywords of Python's engine, `SimulationEngine(source, optics, mask, resist=None, grid=None, max_kernels=30, defocus_model="exact", kernel_energy_fraction=1.0, source_points_per_axis=None, vector=None, normalization="clear_field")`. Note its default of 30 kernels against the CLI's 20.

Grades are copied from the [capability matrix](capability-matrix.md#core-imaging):

<!-- huv-table: key -->
| Setting | Grade (matrix) |
|---|---|
| `defocus_model = "exact"` | ✅ Implemented (defocus / through-focus imaging); `kernel_phase` is the 🔶 legacy approximation |
| `spectrum = "per_wavelength"` | ✅ Implemented (broadband imaging) |
| `spectrum = "narrow_band"` | 🔶 Simplified (narrow-band polychromatic) |
| `[imaging.vector]` | ✅ Implemented (vector high-NA imaging) |

### `[imaging.vector]`

Present (even empty) is vector (polarized) imaging, absent is scalar; see [Vector imaging](./vector-imaging.md). In Python: `vector=VectorSettings(polarization=..., ...)`. The keys are strict:

<!-- huv-table: fields -->
| Key | Default | Meaning |
|---|---|---|
| `polarization` | unpolarized | `{ type = "unpolarized" }`, or `x`, `y`, `te` (alias `azimuthal`), `tm` (alias `radial`), or `{ type = "linear", angle_deg = 45.0 }` |
| `image_index` | 1.0 | image-space index; left at 1.0 it inherits the optics' `immersion_index`, any other value must equal it |
| `obliquity` | true | radiometric obliquity amplitude factor |
| `reduction` | 4.0 | replaced by the optics' reduction in the engine |
| `film` | none | `{ n = 1.7, k = 0.03 }`: Fresnel transmission at the film entrance |

```toml
[imaging.vector]
polarization = { type = "te" }
film = { n = 1.7, k = 0.03 }
```

## `[deep]`

Selected by `mode` (required): `liga`, `grayscale`, `interference`, `volumetric`, `talbot`, `ghost`. The shared tables each mode reads are in the [subcommand table](#which-subcommand-reads-which-table) above; the grades are copied from the [capability matrix](capability-matrix.md#deep-layer-and-non-projection-processes).

<!-- huv-table: stack -->
| Mode | Grade (matrix) | Python | Page |
|---|---|---|---|
| `liga` | depth dose and exposure time ✅ Implemented; proximity diffraction ✅ Implemented (🔶 thin-screen absorber) | `simulate_liga(...)` | [LIGA](./processes/liga-deep-xray.md) |
| `grayscale` | 🔶 Simplified | `simulate_grayscale(...)` | [Grayscale](./processes/grayscale.md) |
| `interference` | ✅ Implemented (🔶 two-photon, scalar absorption) | `simulate_interference(...)` | [Interference / volumetric](./processes/interference-volumetric.md) |
| `volumetric` | exposure 🔶 Simplified; fast-marching development ✅ Implemented; level set ✅ Implemented (🔶 first-order front) | `simulate_volumetric(...)` | [Volumetric exposure](./processes/volumetric-exposure.md) |
| `talbot` | 🔶 Simplified (Talbot / DTL / ATL and two-grating EUV-IL) | `simulate_talbot(...)`, `simulate_euv_il(...)` | [Talbot](./processes/talbot.md) |
| `ghost` | 🧪 Theoretical (a research projection; no such writer exists) | [`simulate_ghost_lithography(...)`](python-api-modules.md#heralded-ghost-lithography) | [Ghost lithography](./processes/ghost-lithography.md) |

The Python entry points of the five deep-layer modes take the same key names as keywords. `simulate_ghost_lithography(...)` takes `preset`, `architecture`, `dose_uc_cm2`, `resist_blur_nm`, `realizations` and `seed` under the same names, `threshold` for `print_threshold`, and the source, channel and column overrides as a `HeraldedWriter`.

### mode: liga

Deep-X-ray shadow printing: the spectral depth dose with absolute exposure time, and scalar Fresnel proximity diffraction of the absorber field (grades in the mode table above). See [LIGA](./processes/liga-deep-xray.md).

<!-- huv-table: fields -->
| Key | Default | Units | Meaning |
|---|---|---|---|
| `flux_density` | — | — | pairs `[E_keV, photons s⁻¹ mm⁻² keV⁻¹]`: absolute spectrum at the mask; overrides every other spectrum (`critical_energy_kev` and the geometry keys are then rejected) |
| `critical_energy_kev` | from `[source]` | keV | relative bending-magnet spectrum (the absolute-exposure keys are then rejected) |
| `source_distance_m` | — | m | absolute exposure from the `[source]`: a bending magnet (with `vertical_scan_mm`), or an X-ray tube or betatron (point source, inverse square; `horizontal_acceptance_mrad` and `vertical_scan_mm` are then rejected) |
| `horizontal_acceptance_mrad` | 5 | mrad | bending magnet; needs `vertical_scan_mm` |
| `vertical_scan_mm` | — | mm | bending-magnet scan height |
| `resist_thickness_um` | 500 | µm | PMMA thickness |
| `proximity_gap_um` | 100 | µm | ≥ 0 |
| `diffraction` | `"fresnel"` | — | or `gaussian` (legacy blur; `strict_sampling` is then rejected) |
| `energy_bins` | 100 | — | spectral bins, log-spaced for a bending magnet |
| `photoelectron_blur` | false | — | Grün-range upper bound |
| `filters` | none | µm | `[[deep.filters]]` tables, e.g. `material = "Be"`, `thickness_um = 100.0`; a material preset or `<formula>@<density>` |
| `absorber` | `Au` | — | mask absorber: a material as in `filters` |
| `absorber_thickness_um` | 20 | µm | mask absorber |
| `membrane` | `Ti` | — | mask membrane: a material as in `filters` |
| `membrane_thickness_um` | 2 | µm | mask membrane |
| `target_bottom_dose_kj_cm3` | 3 | kJ/cm³ | clearing dose at the resist bottom |
| `damage_dose_kj_cm3` | 20 | kJ/cm³ | ceiling for the dose at the top |
| `develop_threshold_kj_cm3` | the target bottom dose | kJ/cm³ | depth-map PNG |
| `min_feature_nm` | 5000 | nm | aspect-ratio figure |
| `nz` | 64 | — | depth slices |
| `strict_sampling` | false | — | refuse to run when the pixel under-resolves the Fresnel scale (otherwise a warning) |
| `edge_profile` | false | — | fine 1D edge profile and sidewall angle |
| `edge_dx_nm` | 10 | nm | needs `edge_profile = true` |
| `edge_half_width_nm` | 3000 | nm | needs `edge_profile = true` |

The spectrum comes from the first of these that is given:

1. `flux_density`;
2. `critical_energy_kev`;
3. `[source]`. A bending magnet is absolute with `source_distance_m` and `vertical_scan_mm`, else relative; an X-ray tube is absolute with `source_distance_m`, else its relative tabulated spectrum; a betatron is absolute with `source_distance_m`, else relative at its derived critical energy.

### mode: grayscale

2.5D height map from a log-linear contrast curve (grade in the mode table above). See [Grayscale](./processes/grayscale.md).

<!-- huv-table: fields -->
| Key | Default | Units | Meaning |
|---|---|---|---|
| `target` | `"blazed"` | — | `blazed`, `microlens` or `staircase`; keys of another target are rejected |
| `period_px` | grid/4 | px | `blazed` |
| `pitch_px` | grid/4 | px | `microlens` |
| `sag_nm` | 0.6 × thickness | nm | `microlens` |
| `n_levels` | 8 | — | `staircase` |
| `depth_nm` | 0.6 × thickness | nm | `blazed`, and `staircase` with a default of 0.8 × thickness |
| `thickness_nm` | 1000 | nm | resist film |
| `dose_mj_cm2` | 100 | mJ/cm² | contrast curve |
| `d_th` | 10 | mJ/cm² | contrast curve |
| `d_clear` | 100 | mJ/cm² | contrast curve |

### mode: interference

Multi-beam holographic recording (grade in the mode table above). See [Interference / volumetric](./processes/interference-volumetric.md).

<!-- huv-table: fields -->
| Key | Default | Units | Meaning |
|---|---|---|---|
| `preset` | `"two_beam"` | — | or `three_beam_hex`, `four_beam_umbrella` |
| `half_angle_deg` | 30 | deg | incidence half-angle in air |
| `n_medium` | 1.6 | — | index of the recording medium (resist) |
| `two_photon` | false | — | I² kinetics instead of one-photon |
| `z_span_nm` | field size | nm | recording depth |
| `nz` | 64 | — | z slices through the resist |
| `dose_scale` | 1.0 | — | scale of the dose in the Dill dose→PAC map |
| `dill_c` | 0.02 | — | Dill C of that map |
| `fill_threshold` | 0.5 | — | PAC level of the fill fraction |

### mode: volumetric

z-resolved Dill exposure, bake and development (grades in the mode table above). See [Volumetric exposure](./processes/volumetric-exposure.md) and [Resist models](./processes/resist-models.md).

<!-- huv-table: fields -->
| Key | Default | Units | Meaning |
|---|---|---|---|
| `dose_mj_cm2` | `[process]` (30) | mJ/cm² | same default as Python `simulate_volumetric`; usually too high for development, see *Choosing the dose* below |
| `resist_thickness_nm` | 150 | nm | resist layer of the default stack |
| `nz` | 64 | — | z slices through the resist |
| `n_defocus_planes` | 8 | — | defocus planes of the aerial image |
| `dose_steps` | 1 | — | > 1 is split-step bleaching |
| `develop_threshold` | 0.5 | PAC | per-slice CD |
| `peb` | `"gaussian"` | — | or `none`, `car` |
| `develop` | `"threshold"` | — | or `fmm`, `level_set` |
| `lateral_boundary` | `"periodic"` | — | or `reflecting`; needs a bake or development |
| `depletion` | `"none"` | — | `level_set` only: `exponential`, `loading` or `local_loading` |

Bake keys. The first four need `peb = "gaussian"`, the `car_` keys need `peb = "car"`:

<!-- huv-table: fields -->
| Key | Default | Units | Meaning |
|---|---|---|---|
| `peb_lateral_nm` | resist diffusion length | nm | lateral diffusion length |
| `peb_vertical_nm` | the lateral value | nm | vertical diffusion length |
| `peb_vertical_surface_ratio` | — | — | r in the depth profile 1 + (r − 1)·exp(−z/δ) of the vertical diffusivity; needs the decay length |
| `peb_vertical_decay_nm` | — | nm | decay length δ of that profile; needs the ratio |
| `car_peb_time_s` | 60 | s | bake time |
| `car_k_amp` | 0.1 | 1/s | deprotection rate constant |
| `car_k_quench` | 10 | 1/s | acid–quencher neutralization rate constant |
| `car_quencher` | 0.15 | — | base-quencher loading, as a fraction of the PAG |
| `car_acid_diffusivity_nm2_s` | 2 | nm²/s | acid diffusivity |
| `car_quencher_diffusivity_nm2_s` | 0.5 | nm²/s | quencher diffusivity |
| `car_vertical_ratio` | 1 | — | vertical-to-lateral diffusivity ratio |

Development keys, for `develop = "fmm"` or `"level_set"`:

<!-- huv-table: fields -->
| Key | Default | Units | Meaning |
|---|---|---|---|
| `dev_time_s` | 60 | s | development time |
| `surface_rate_ratio` | — | — | surface inhibition: relative dissolution rate at the top |
| `inhibition_depth_nm` | — | nm | surface inhibition: e-folding depth |
| `depletion_time_constant_s` | required | s | `depletion = "exponential"` |
| `loading_capacity_nm` | required | nm | `depletion = "loading"` and `"local_loading"` |
| `loading_length_nm` | required | nm | `depletion = "local_loading"` |

**The default stack** is resist on Si, built from the materials database at the source wavelength: `VUV_resist` on Si in the VUV tables' range, `EUV_resist` on Henke Si at 0.0413–41.3 nm, an error elsewhere. Its 150 nm are the `ResistParams` default (300 before 2026-10-01).

**The default bake** matches Python `simulate_volumetric`: σ is the resist's `peb_diffusion_nm`, 30 nm on both axes (the GUI uses σxy 10 / σz 20 nm). Without a bake each standing-wave node of the default resist-on-Si stack (16, 64 and 112 nm deep) holds the development front up. The default was `none` before 2026-10-01.

**Choosing the dose.** No fixed volumetric dose suits every config: the window depends on the pattern, the optics, the stack and the development time. The 30 mJ/cm² fallback is the nominal dose of the threshold resist and Python's default; since the exposing intensity in the resist was corrected for its index (×1.65 for the default stack, 2026-10-01) it over-develops the default stack.

The figure and the table are computed from the same `simulate_volumetric` runs (the dots are the table's rows) at the documented defaults: F₂ 157.63 nm, NA 0.75, 150/300 nm L/S, 150 nm resist on Si, Gaussian bake 30 nm, `develop = "fmm"` or `"level_set"` for 60 s, 64 × 9.375 nm grid, `nz` = 16. `fmm` and `level_set` give the same CDs at these doses.

<figure markdown="span">

![Developed resist-line width at mid-height and at the substrate, and the mean remaining resist height, against dose for the default volumetric stack; the spaces clear just above the open-frame dose-to-clear, the line then narrows with dose and the 30 mJ/cm2 fallback leaves under 10 nm of resist.](assets/images/sim/config-volumetric-dose-window-light.png#gh-light-mode-only)
![Developed resist-line width at mid-height and at the substrate, and the mean remaining resist height, against dose for the default volumetric stack; the spaces clear just above the open-frame dose-to-clear, the line then narrows with dose and the 30 mJ/cm2 fallback leaves under 10 nm of resist.](assets/images/sim/config-volumetric-dose-window-dark.png#gh-dark-mode-only)

<figcaption><strong>No single volumetric dose fits: the spaces clear late, then the line thins fast.</strong> The stack is the documented default: F<sub>2</sub>, NA 0.75, 150/300 nm lines, 150 nm resist on silicon, 30 nm bake, 60 s development. The spaces clear only above the open-frame dose-to-clear, 6.6 mJ/cm²; the fallback leaves 9 nm of resist on average. The steps are the 9.4 nm grid. <em>Model: volumetric exposure 🔶 · post-exposure bake ✅ · 3D development (fast marching) ✅; illustrative low-contrast resist; computed, not transcribed.</em></figcaption>
</figure>

<!-- dose-table:start -->
| Dose (mJ/cm²) | Developed CD mid / bottom (nm) | Mean remaining height (nm) |
|---|---|---|
| 6 | n/a / n/a (spaces do not clear) | 130 |
| 10 | 169 / 188 | 77 |
| 12 | 131 / 131 | 61 |
| 15 | 112 / 94 | 44 |
| 30 (fallback) | 56 / 19 | 9 |
<!-- dose-table:end -->

The open-frame dose-to-clear of this stack with the table's settings is about 6.6 mJ/cm² at 60 s and 8.8 at 30 s (6.7 and 8.9 at `nz` = 64; bisected on an empty bright field).

After `fmm` or `level_set` development the run checks itself. It prints `note: under-developed: …` when nothing clears to the substrate, and `note: over-developed? only N % of the resist volume remains …` when less than a quarter of the resist remains (legitimate only for mostly clear patterns). Both notes name the dose and where it came from. The JSON carries them in `developed.notes`, with `max_remaining_height_nm` and `min_remaining_height_nm`; Python `simulate_volumetric` returns the same checks in `.notes`.

The GUI Volume tab starts from its own tuned set; the three front ends' defaults are stated once, side by side, under [Defaults by front end](reference/index.md#defaults-by-front-end).

### mode: talbot

Talbot / DTL / ATL / two-grating EUV-IL (grade in the mode table above). See [Talbot](./processes/talbot.md).

<!-- huv-table: fields -->
| Key | Default | Units | Meaning |
|---|---|---|---|
| `talbot_mode` | `"carpet"` | — | `carpet`, `dtl`, `atl` or `euv_il`; the keys below name the modes that read them |
| `grating_period_nm` | `[mask] pitch_nm` | nm | all |
| `grating_type` | `amplitude` | — | or `phase` |
| `duty_cycle` | 0.5 | — | open or, for a phase grating, phase-shifted fraction of each period |
| `phase_rad` | π | rad | only with `grating_type = "phase"` |
| `max_order` | 10 | — | all |
| `propagation` | `"exact"` | — | or `paraxial`; not `euv_il` |
| `carpet_z_max_um` | 2 Talbot lengths | µm | `carpet` |
| `carpet_nz` | 256 | — | `carpet` |
| `gap_um` | per mode | µm | `dtl`: 10 Talbot lengths; `atl`: 2 achromatic distances |
| `scan_talbot_lengths` | 1 | — | `dtl` |
| `bandwidth_nm` | from `[source]` | nm | `atl`; `[source] bandwidth_pm` / 1000 |
| `spectrum_shape` | `gaussian` | — | `atl`; or `flat` |
| `il_order` | 1 | — | `euv_il`; ≤ `max_order` |

Every mode except `carpet` also records the image in resist:

<!-- huv-table: fields -->
| Key | Default | Units | Meaning |
|---|---|---|---|
| `n_medium` | 1.0 | — | index of the resist |
| `absorption_per_nm` | 0 | 1/nm | intensity absorption coefficient of the resist |
| `z_span_nm` | 50 | nm | recording depth |
| `nz` | 16 | — | z slices through the resist |
| `dose_scale` | 1.0 | — | scale of the dose in the Dill dose→PAC map |
| `dill_c` | 0.02 | — | Dill C of that map |
| `fill_threshold` | 0.5 | — | PAC level of the fill fraction |

### mode: ghost

Heralded electron–photon ghost lithography: the ghost image of the `[mask]` design, the counting budget of the herald channel, and a Monte Carlo of the exposure beside its Poisson reference (grade in the mode table above). See [Ghost lithography](./processes/ghost-lithography.md).

**A research projection, not an engineering prediction.** The pair correlations and ghost imaging were demonstrated in an electron microscope; no such writer exists, nothing has been written with heralded electrons, the `membrane` and `chip_probe` writers are assumed design points, and the gated writer is an extrapolation. Every run says so in its summary and in the `status` and `notes` of its JSON.

The mode reads `[mask]` (required: the design at wafer scale, taken as the open fraction of each pixel) and `[grid]` (the simulation pixel is the writer's address pixel). The pair source, the herald chain and the column are `[deep]` keys, so `[source]` and `[optics]` are not read.

`preset` is the baseline writer, `"membrane"` by default:

<!-- huv-table: key -->
| `preset` | Baseline writer |
|---|---|
| `membrane` | an assumed membrane writer: design points for the pair source, the herald chain and the column |
| `tu_wien_2026` | the published experiment read as a ghost imager: pair source as reported, efficiencies derived from its stated rates; it imaged a mask, it did not gate and wrote nothing |
| `chip_probe` | an assumed scanned probe fed by a photonic-chip pair source, which has no spatial correlation |

`architecture` is how the pattern reaches the electrons; each preset brings its own:

<!-- huv-table: key -->
| `architecture` | Default of | How the pattern reaches the electrons |
|---|---|---|
| `addressed` | `membrane` | a position-resolving herald detector and a quota of gates per address pixel (counted dose, no mask) |
| `mask_bucket` | `tu_wien_2026` | an optical mask and a bucket detector in the photon arm (the dose stays Poisson in every pixel) |
| `scanned_probe` | `chip_probe` | a probe that dwells until its quota has passed (counted dose) |

Every other key replaces one number of the preset. The three preset columns hold the defaults; "—" is a key that preset rejects.

<!-- huv-table: compact -->
| Key | Units | `membrane` | `tu_wien_2026` | `chip_probe` | Meaning |
|---|---|---|---|---|---|
| `electron_energy_kev` | keV | 200 | 200 | 120 | kinetic energy of the electrons; > 0 |
| `beam_current_pa` | pA | 1000 | 10 | 1000 | beam current at the emitter; > 0 |
| `photon_wavelength_nm` | nm | 550 | 550 | 1550 | centre wavelength of the collected photons; > 0 |
| `pair_probability` | per electron | 7.1e-5 | 6.4e-7 | 0.025 | photons per incident electron, (0, 1]; see below |
| `collection_na` | — | 0.58 | 0.17 | — | NA of the photon collection optics, (0, 1] |
| `divergence_urad` | µrad | 0.2 | — | — | rms beam divergence per axis; > 0; not together with `momentum_correlation_per_um` |
| `illuminated_radius_um` | µm | 100 | 11.5 | — | radius R of the illuminated disc on the emitter; > 0 |
| `position_correlation_nm` | nm | 207.19 | 1164 | — | Δx₋: rms difference between electron and photon position in the emitter plane; ≥ 1/(4π·NA/λ + Δk₊) |
| `momentum_correlation_per_um` | rad/µm | 0.5011 | 0.487 | — | Δk₊: rms sum of their transverse wave vectors; ≥ 1/R |
| `collection_efficiency` | — | 1 | 1 | 0.5 | transmission of the photon optics, the pattern mask excluded; (0, 1] |
| `detector_efficiency` | — | 0.9 | 1 | 0.9 | detection efficiency of the herald detector; (0, 1] |
| `dark_count_rate_hz` | Hz | 100 | 130 | 100 | dark counts of the herald detector; ≥ 0 |
| `gate_window_ps` | ps | 100 | 50000 | 100 | width of the gate that admits the partner electron; > 0; gate rate × window must stay below 1 |
| `timing_jitter_ps` | ps | 20 | 0 | 20 | rms jitter of the herald relative to its electron; ≥ 0 |
| `blanker_leakage` | — | 1e-6 | 0 | 1e-6 | share of the beam that passes a closed gate, [0, 1] |
| `filter_leakage` | — | 4.8e-3 | 4.8e-3 | 0.0174501 | share of the electrons without a detected herald that pass an open gate, [0, 1]; see below |
| `electron_transmission` | — | 0.35 | 0.35 | 0.57 | probability that the partner electron of a detected photon, inside its gate, reaches the resist; (0, 1] |
| `electron_demagnification` | — | 200 | 1 | — | demagnification of the electron arm, emitter to wafer; > 0; not read by `scanned_probe` |
| `photon_magnification` | — | 10 | 9.5 | — | magnification of the photon arm, emitter to mask; > 0; read by `mask_bucket` only (the reported mask scale) |
| `column_blur_nm` | nm | 1 | 0 | 2 | rms blur of the electron column at the wafer; ≥ 0; the probe radius with `scanned_probe` |

The two correlation widths are derived for `membrane` (see *How the keys resolve*) and are the published upper bounds for `tu_wien_2026`.

What `pair_probability` counts differs: photons at the detector (`membrane`, an assumed scaling of the measured value), detected photons (`tu_wien_2026`, derived from the stated rates), generated photons (`chip_probe`).

`filter_leakage` is the fraction of the electrons *without* a detected herald that reach the resist while the gate is open: the tail of the beam that the energy filter passes, plus electrons that lost the photon energy without their photon being detected. It is 1 without a filter.

The exposure:

<!-- huv-table: fields -->
| Key | Default | Units | Meaning |
|---|---|---|---|
| `dose_uc_cm2` | 100 | µC/cm² | clear-field dose of primary electrons, 0.0624 electrons/nm² per µC/cm²; > 0, and at most 5e7 electrons per field |
| `resist_blur_nm` | 3 | nm | rms Gaussian blur of the deposited energy; at least one grid pixel (`[grid] pixel_nm`, as the commensurate grid sets it), an error otherwise |
| `print_threshold` | 0.5 | — | (0, 1); fraction of the clear-field dose |
| `realizations` | 8 | — | independent Monte Carlo fields; ≥ 1 |
| `seed` | 2026 | — | the run is reproducible |

A counted dose (`addressed`, `scanned_probe`) also needs at least 0.5 gates per exposed pixel on average, counted in the least open exposed pixel (its open fraction × electrons per clear pixel / (q + a·(μ_a + ρ)); 18 for the example), and at most 1e11 gates per field; anything else is an error.

<details markdown="1">
<summary>How the keys resolve</summary>

- **`membrane` sits at the scalar-Airy reference by construction.** `photon_wavelength_nm`, `collection_na`, `electron_energy_kev` and `divergence_urad` re-derive the two correlation widths, Δx₋ = 0.2185·λ/NA (the Gaussian with the Airy pattern's FWHM: a convention for aberration-free optics, not a limit, and optimistic for NA 0.58 over a 200 nm band) and Δk₊ = kₑ·divergence, unless `position_correlation_nm` or `momentum_correlation_per_um` gives the width itself. `divergence_urad` together with `momentum_correlation_per_um` is an error.
- **`tu_wien_2026` stores measured widths** (the published upper bounds). A new NA, wavelength or energy does not replace them, and `divergence_urad` is rejected (set `momentum_correlation_per_um`).
- **`chip_probe` has no spatial correlation.** The five correlation keys are rejected, and so is every architecture but `scanned_probe`: a source that only heralds cannot drive a ghost architecture.
- **`scanned_probe` reads only `column_blur_nm` of the column**, as the probe's rms radius; `electron_demagnification` and `photon_magnification` are rejected. `photon_magnification` is read by `mask_bucket` alone.
- **The uncertainty-relation floors are enforced** on every resolved source: Δx₋ ≥ 1/(4π·NA/λ + Δk₊) for the collected photons (λ/(4π·NA) when Δk₊ is negligible; 72.7 nm for `membrane`, 228.8 nm for `tu_wien_2026`) and Δk₊ ≥ 1/R for pairs born in a disc of radius R.
- **Nothing else is re-derived.** `pair_probability` does not follow the NA, the photon band or the beam energy, and the `filter_leakage` of `chip_probe` (the zero-loss tail that the photonic-chip measurement implies — 4.6e-5 × 0.57 / 0.0011 = 2.38 % of the electrons in its loss window, less 1.42 % partners of undetected photons, leaves 0.96 % — plus the partners of photons that this chain generates but does not detect, 0.025·(1 − 0.5·0.9)·0.57: 0.0174501 in all) does not follow a new `pair_probability`, `collection_efficiency`, `detector_efficiency` or `electron_transmission`.
- **Where the stray electrons land.** Under the broad beam of `addressed` and `mask_bucket` the electrons that are not heralded partners spread over the field as a uniform background (`background_ratio`), and only the partners are ordered by the quota. A clear pixel of a pattern with open fraction a receives the share a of those strays, so its Fano factor is 1 − q²/(q + a·(μ_a + ρ)) (`pixel_fano_factor`, printed beside the Fano factor of the gates), and the write time counts the q + a·(μ_a + ρ) electrons per gate that land on the exposed resist. An `addressed` field also waits for the slowest of its open pixels to meet its quota: its write times are multiplied by `quota_fill_time_factor` = E[max of M Gamma(N)]/N (N gates per clear pixel, M open pixels; 2.51 for the example), which the summary prints. A `scanned_probe` puts every electron of a gate on its address, so its image has no uniform background and the full Fano factor enters its noise ratio.

</details>

<details markdown="1">
<summary>Reading the result: four limits of the comparison</summary>

The summary prints the Monte Carlo edge roughness of both exposures beside the closed forms for an isolated edge, and the measured beside the predicted noise-variance ratio. Both count primary electrons, as if each deposited the same energy, so the counted-versus-Poisson ratio and its dose equivalent are a best case: a random energy deposit per primary (squared coefficient of variation CV²) dilutes a ratio ℛ to (CV² + ℛ)/(CV² + 1) (`energy_deposition_noise_ratio` in Python; 0.95 instead of 0.72 for CV² = 5). Four things bound the comparison:

- **The pixel.** The grid pixel is the writer's address pixel, and the resist blur must be at least one pixel: the electrons are binned per pixel, so a `resist_blur_nm` below `[grid] pixel_nm` is rejected with an error that names both keys. Above that limit the Monte Carlo still deposits the dose averaged over a pixel, so the plateau noise variance of the Poisson exposure is $\sigma_b^2 / (\sigma_b^2 + a_\mathrm{px}^2/6)$ of the continuum closed forms for a pixel $a_\mathrm{px}$ and a resist blur $\sigma_b$: 0.98 at 1 nm and 3 nm, 0.86 at equal sizes. A counted dose (`addressed`, `scanned_probe`) also needs an address blur of at least one pixel (1.44 nm for `membrane`, the 2 nm probe of `chip_probe`; `tu_wien_2026` as a `scanned_probe` has none until `column_blur_nm` is set): binning erases where a counted electron lands inside its pixel, so a finer blur is rejected at validation with an error that names the keys it comes from. At the limit the sampled counted noise ratio lies about 4–7 % from the closed form (the pixel-binned lattice is 5.1 % above it for a 3-pixel resist blur and 3.9 % below for a 1-pixel one, with lossless gates; 0.15 % for the example).
- **The number of fields.** With the default 8 fields the noise ratio of [`examples/ghost.toml`](../examples/ghost.toml) scatters by ±16 % from seed to seed and its roughness by ±6 %; with the example's 128 fields by ±4.4 % and ±1.6 % (standard deviations over 40 seeds).
- **The design.** Edges are found along x on the feature through the field centre, so the roughness needs lines along y that the address blur resolves; without them the run says so and the JSON holds `null`.
- **The closed forms.** The predicted roughness is linearized for an isolated edge. In the Monte Carlo it is exceeded once the roughness approaches the blur (by 11 % for the example at 4 µC/cm²) or the features are only a few blurs wide (by 8–9 % for the example's 16 nm lines at a 6 nm resist blur); the predicted noise ratio holds in both cases (means over 20 seeds of 128 fields: measured / predicted = 1.01 ± 0.03 and 1.00 ± 0.07).

</details>

## `[optimize]`

Selected by `method` (required). Key names follow the Python keyword arguments; grades are copied from the [capability matrix](capability-matrix.md#optimization-and-patterning) and the models are on [Optimization & research](./research-modules.md).

<!-- huv-table: stack -->
| `method` | Grade (matrix) | Python |
|---|---|---|
| `ilt` | ✅ Implemented | `optimize_ilt(...)` |
| `opc` | ✅ Implemented | `fragment_opc(...)` |
| `sraf` | 🔶 Simplified | `insert_srafs(...)` |
| `sadp`, `saqp` | 🔶 Simplified (geometric) | `sadp(...)`, `saqp(...)` |

The imaging methods use the centre wavelength only (`[imaging] spectrum` must be `monochromatic`).

**Print threshold.** `ilt` with `cost = "resist"`, `opc` and `sraf` need the intensity at which the resist prints. They take the first of these that is given; the first two together are an error:

1. `threshold`;
2. `dose_to_size_cd_nm`, which anchors the threshold so that a line on the horizontal cut at (`cut_x_nm`, `cut_y_nm`), default (0, 0), prints this wide in focus (the cut keys need it);
3. `[process] threshold`.

### method: ilt

<!-- huv-table: fields -->
| Key | Default | Units | Meaning |
|---|---|---|---|
| `cost` | `"image"` | — | or `resist`: a sigmoid resist, which enables the threshold keys and `steepness` |
| `steepness` | 50 | — | `cost = "resist"` only |
| `gradient` | `adjoint` | — | or `proxy` (legacy) |
| `optimizer` | `cg` | — | or `sd` |
| `max_iterations` | 50 | — | iteration budget |
| `learning_rate` | 0.5 | — | initial line-search step, largest \|Δθ\| |
| `convergence_tol` | 1e-4 | — | relative decrease of the cost |
| `tv_weight` | 0.01 | — | total-variation weight |
| `binarization_weight` | 0 | — | weight of the binarization penalty |
| `binarization_after` | 0 | — | iterations before that penalty switches on |
| `min_feature_nm` | 0 (off) | nm | soft minimum feature (Gaussian density filter) |
| `sigmoid_steepness` | 4 | — | steepness β of the mask parametrization |
| `init` | `target` | — | or `uniform` |
| `init_level` | 0.5 | — | only with `init = "uniform"` |
| `conditions` | nominal | nm, —, — | `[[defocus_nm, relative_dose, weight], ...]` |

### method: opc

<!-- huv-table: fields -->
| Key | Default | Units | Meaning |
|---|---|---|---|
| `max_iterations` | 40 | — | iteration budget |
| `conditions` | nominal | nm, —, — | as for `ilt` |

These keys override the fragment-OPC settings that the engine derives (defaults scaled with λ/NA): `tolerance_nm`, `max_epe_tolerance_nm`, `feedback_gain`, `smoothing`, `max_step_nm`, `max_bias_nm`, `max_fragment_nm`, `corner_fragment_nm`, `search_range_nm`, `min_jog_nm`, `bias_grid_nm`, `correct_corners`.

### method: sraf

<!-- huv-table: fields -->
| Key | Default | Units | Meaning |
|---|---|---|---|
| `line_cd_nm` | anchor width | nm | `dose_to_size_cd_nm`, or without it the drawn width |
| `sigma_center` | from the pupil fill | — | annular: the mean radius |
| `defocus_nm` | 150 | nm | print-check corner |
| `dose_excursion` | 0.08 | — | print-check corner |
| `margin` | 0.05 | — | print-check corner |
| `compare_dof` | false | — | with true, the four keys below are read |
| `cd_tolerance_pct` | 10 | % | `compare_dof` |
| `focus_range_nm` | 300 | nm | `compare_dof` |
| `focus_steps` | 13 | — | `compare_dof` |
| `exposure_latitude_pct` | 0 | % | `compare_dof` |

### method: sadp, saqp

<!-- huv-table: fields -->
| Key | Default | Units | Meaning |
|---|---|---|---|
| `mandrel_pitch_nm` | required | nm | lithographic pitch |
| `mandrel_cd_nm` | required | nm | printed width of the mandrel |
| `spacer_nm` | required | nm | `sadp` |
| `spacer1_nm`, `spacer2_nm` | required | nm | `saqp` |
| `tone` | `"spacer_is_line"` | — | or `spacer_is_dielectric` |

## `[throughput]`

Optional overrides of the dose-limited scanner model — 🔶 Simplified in the [capability matrix](capability-matrix.md#light-sources); preset scanner numbers are illustrative assumptions, not vendor data.

<!-- huv-table: fields -->
| Key | Default | Units | Meaning |
|---|---|---|---|
| `preset` | from λ | — | an optics train of the table below |
| `optics_transmission` | preset | — | (0, 1]; or give `n_mirrors` and `mirror_reflectivity` (transmission R^n), not both |
| `n_mirrors` | — | — | ≥ 1; goes with `mirror_reflectivity` |
| `mirror_reflectivity` | — | — | (0, 1]; goes with `n_mirrors` |
| `mask_efficiency` | preset | — | (0, 1] |
| `dose_mj_cm2` | `[process]`, else 30 | mJ/cm² | `--dose` overrides |
| `wafer_diameter_mm` | 300 | mm | > 0 |
| `field_width_mm` | 26 | mm | > 0 |
| `field_height_mm` | 33 | mm | > 0 |
| `slit_height_mm` | 2 | mm | > 0 |
| `fields_per_wafer` | counted on the wafer | — | ≥ 1 |
| `max_scan_speed_mm_s` | none | mm/s | > 0 |
| `field_overhead_s` | 0.1 | s | ≥ 0 |
| `wafer_overhead_s` | 10 | s | ≥ 0 |
| `cd_nm` | drawn `[mask]` width | nm | photon-statistics square |

<!-- huv-table: key -->
| `preset` | Default for λ of | Optics train | Mask |
|---|---|---|---|
| `refractive` | ≥ 100 nm | transmission 0.30, slit 8 mm | 0.90 |
| `euv_hvm` | 12.4–15 nm | 10 mirrors at 0.70 | 0.65 |
| `beuv_la_b` | 6–7.5 nm | 10 mirrors at 0.641 | 0.641 |

The bands are where each preset's optics are a real projection train: refractive CaF₂/MgF₂/LiF optics transmit down to ~105 nm; Mo/Si mirrors work from the Si L-edge at 12.4 nm to ~15 nm; La/B mirrors just above the B K-edge at 6.6 nm. Python's `api.wafer_throughput` applies the same bands and presets.

Outside every band (X-ray tubes and the betatron, which print by proximity / LIGA; the 19–47 nm lines of the LPA-FEL, of Ar HHG and of Ar or Mo soft X-ray lasers) the run stops with an error rather than quote a mirror-train figure. Two ways to run anyway:

- Set `preset` explicitly: the output carries a `hypothetical: …` note.
- Set only the optics train (`optics_transmission`, or `n_mirrors` and `mirror_reflectivity`): the run takes the nearest preset's mask and field values, and a note says so.

## Validation order

Every run command calls `SimConfig::validate` before any work. The first failure aborts with its message.

1. Strict keys and value ranges of `[source]`, `[illumination]`, `[optics]` and `[mask]`.
2. The source is built, with every per-family check: known tags, odd harmonics, HHG cutoff, SSMB harmonic consistency, derived-wavelength cross-checks.
3. The optics are built.
4. `[grid]`: `size` a power of two, `pixel_nm` > 0.
5. `[process]` ranges.
6. `[imaging]` settings.
7. The subcommand validates its own table (`[deep]`, `[optimize]`, `[throughput]`).

## Examples

Every file in [`examples/`](https://github.com/sonoransun/highuvlith/tree/main/examples) runs through the CLI:

<!-- huv-table: stack -->

| Config | Subcommand | What it shows |
|---|---|---|
| [`sim.toml`](../examples/sim.toml) | `simulate` | F₂ 157.63 nm, legacy `[source]` without `type` |
| [`sim_arf.toml`](../examples/sim_arf.toml), [`sim_krf.toml`](../examples/sim_krf.toml), [`sim_hg_iline.toml`](../examples/sim_hg_iline.toml), [`sim_hg_gline.toml`](../examples/sim_hg_gline.toml) | `simulate` | DUV / UV heritage presets |
| [`sim_lpa_fel.toml`](../examples/sim_lpa_fel.toml) | `simulate` | LPA-FEL with undulator + beam |
| [`sim_lpp_sn.toml`](../examples/sim_lpp_sn.toml), [`sim_lpp_gd.toml`](../examples/sim_lpp_gd.toml), [`sim_dpp.toml`](../examples/sim_dpp.toml) | `simulate` | plasma sources |
| [`sim_synchrotron.toml`](../examples/sim_synchrotron.toml), [`sim_hhg.toml`](../examples/sim_hhg.toml), [`sim_xfel.toml`](../examples/sim_xfel.toml), [`sim_xfel_cw_sc.toml`](../examples/sim_xfel_cw_sc.toml), [`sim_xfel_erl.toml`](../examples/sim_xfel_erl.toml), [`sim_sxrl.toml`](../examples/sim_sxrl.toml) | `simulate` | coherent / derived-wavelength sources (`euv_projection` optics) |
| [`sim_ics.toml`](../examples/sim_ics.toml), [`sim_ssmb.toml`](../examples/sim_ssmb.toml), [`sim_smith_purcell.toml`](../examples/sim_smith_purcell.toml), [`sim_entangled.toml`](../examples/sim_entangled.toml) | `simulate` | 🧪 sources |
| [`liga.toml`](../examples/liga.toml), [`sim_xray_tube.toml`](../examples/sim_xray_tube.toml), [`sim_betatron.toml`](../examples/sim_betatron.toml) | `deep` | LIGA with bending magnet / tube / betatron spectra |
| [`grayscale.toml`](../examples/grayscale.toml), [`interference.toml`](../examples/interference.toml), [`volumetric.toml`](../examples/volumetric.toml), [`talbot.toml`](../examples/talbot.toml) | `deep` | the other deep-layer modes |
| [`ghost.toml`](../examples/ghost.toml) | `deep` | 🧪 heralded ghost lithography: counted against Poisson exposure for an assumed membrane writer |
| [`optimize_ilt.toml`](../examples/optimize_ilt.toml), [`optimize_opc.toml`](../examples/optimize_opc.toml), [`optimize_sraf.toml`](../examples/optimize_sraf.toml), [`optimize_sadp.toml`](../examples/optimize_sadp.toml) | `optimize` | ILT, fragment OPC, SRAF, SADP |

Any `simulate` config also works with `sweep` and `throughput`. For the commands and output formats see the [CLI reference](./cli.md).

**Read next:** [CLI](cli.md) · [Python API](python-api.md) · [Reference](reference/index.md) · [matrix rows](capability-matrix.md#frontends-and-infrastructure)
