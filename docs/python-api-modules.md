---
description: "The Python API by physics area: sources and throughput, vector pupil helpers, LIGA and X-ray materials, the volumetric resist chain, interference and Talbot, optimization companions, stochastics, the quantum, ghost-lithography and MNSL research modules and the viz helpers — with verified examples for most areas."
---

# Python API modules

**Status:** ✅ Implemented — the same PyO3 bindings as the [Python API](python-api.md) page, grouped by physics area; entry points in a verified example run in CI, the rest are documented but not run here; each keeps the grade of its matrix row · [matrix](capability-matrix.md#frontends-and-infrastructure)

<p class="huv-lead">The second half of the Python reference: the entry points per physics area, from the source landscape to the research modules. The core classes, the canonical run, the engine and the process window are on the Python API page; this page is for the call you reach for once the image exists.</p>

**Same thing elsewhere:** CLI [`deep`](cli.md#deep), [`throughput`](cli.md#throughput), [`sources`](cli.md#sources), [`materials`](cli.md#materials) · TOML [`[deep]`](configuration.md#deep) · GUI [Volume viewer, LIGA, Source tabs](gui.md#views) · physics [Sources](sources/index.md), [Processes](processes/index.md)

## Find by task

<!-- huv-table: stack -->

| I want to … | Use | Section |
|---|---|---|
| list every source preset or estimate wafers per hour | `source_landscape`, `wafer_throughput` | [Sources: landscape and throughput](#sources-landscape-and-throughput) |
| inspect the vector pupil or a two-beam TE/TM contrast | `VectorSettings`, `pupil_polarization_map`, `vector_two_beam_contrast` | [Vector imaging](#vector-imaging) |
| expose thick PMMA with X-rays, look up n, k or a multilayer | `simulate_liga`, `refractive_index`, `MultilayerMirror` | [LIGA, X-ray materials and multilayers](#liga-x-ray-materials-and-multilayers) |
| expose, bake and develop a resist volume | `simulate_volumetric`, `peb_gaussian`, `develop_level_set` | [Volumetric, development and bake](#volumetric-development-and-bake) |
| print with interference, Talbot or EUV-IL gratings | `simulate_interference`, `simulate_talbot`, `simulate_euv_il` | [Interference, Talbot and EUV-IL](#interference-talbot-and-euv-il) |
| estimate shot noise and line-edge roughness | `compute_ler_lwr`, `photons_per_square` | [Stochastics](#stochastics) |
| try the N-photon / NOON or moiré research models | `TwoBeamNPhoton`, `simulate_quantum_line_space`, `simulate_moire_emission` | [Quantum](#quantum-n-photon-research-module) · [MNSL](#mnsl) |
| try the heralded electron–photon ghost-lithography research model | `simulate_ghost_lithography`, `HeraldedWriter`, `epr_witness` | [Heralded ghost lithography](#heralded-ghost-lithography) |
| plot a result in both themes | `highuvlith.viz` | [Visualization](#visualization) |
| optimize a mask or lay out spacers | `optimize_ilt`, `fragment_opc`, `sadp` | [Python API → Optimization and patterning](python-api.md#optimization-and-patterning) |

## Sources: landscape and throughput

### `source_landscape`

Returns a list of `SourcePreset` records, one per preset. The numbers come live from the factories; `maturity` and `status` are curated labels taken from the capability matrix. Powers follow each family's own definition, so they are **not** all measured at the same plane.

<!-- huv-table: fields -->
| Field | Returns | Meaning |
|---|---|---|
| `label`, `family` | str | the preset's name and its source family |
| `factory` | str | the call that builds it, e.g. `"lpp_sn_13nm5()"` |
| `wavelength_nm` | float | centre wavelength; hc/⟨E⟩ for broadband sources |
| `bandwidth_pm`, `photon_energy_ev` | float | bandwidth and photon energy |
| `average_power_w` | float or None | average power, W |
| `power_definition` | str | where and how that power is defined |
| `maturity` | str | of the machine: `"demonstrated"`, `"projection"` or `"theoretical"` |
| `status` | str | the grade of the model |
| `broadband`, `note` | bool, str | X-ray tube or betatron; a remark |
| `derived` | dict | `{name: (value, unit)}`, the derived quantities |

### `wafer_throughput`

Dose-limited wafers per hour for a source. It wraps `SourceConfig.wafer_throughput`.

**🔶 Simplified** — a scanner model with preset optics trains.

```text
wafer_throughput(source, *, dose_mj_cm2=30, preset="auto", **overrides)
```

With `preset="auto"` the optics train follows the wavelength:

| Wavelength | Preset | Optics train |
|---|---|---|
| above 100 nm | `"refractive"` | optics 0.30, mask 0.90, 8 mm slit |
| 12.4 to 15 nm | `"euv"` | 10 Mo/Si mirrors at R 0.70, mask 0.65 |
| 6 to 7.5 nm | `"beuv"` | La/B mirrors |
| any other | none | no projection-lithography optics preset, so the call raises `ValueError` rather than return an EUV-optics figure |

The last row covers the X-ray tubes and the betatron (0.15–0.5 nm LIGA/proximity sources) and the 19–47 nm lines of the LPA-FEL, of Ar HHG and of the Ar and Mo soft X-ray lasers. There are two ways to a number there:

- **Give the optics train**: `optics_transmission`, or `n_mirrors` and `mirror_reflectivity`. The nearest preset then supplies only the mask and field parameters, and a note says so.
- **Name a preset.** An explicit `preset=` is honoured at any wavelength as a hypothetical train, and outside the preset's band a `"hypothetical: …"` entry is added to `notes`.

The result is the native dict (`wafers_per_hour`, `power_at_wafer_w`, `pulses_per_point`, `scan_speed_mm_s`, `stage_limited`, …) plus `status` and `notes`, or `None` when the source models no power (Hg lamps, the entangled-photon source).

The CLI `throughput` subcommand applies the same bands. The native `SourceConfig.wafer_throughput` has no wavelength check and applies whatever `preset` it is given (default `"euv"`).

### Both calls

<!-- verify-example -->
```python
import highuvlith as huv

lpp = huv.SourceConfig.lpp_sn_13nm5()
print(lpp.kind, lpp.wavelength_nm, round(lpp.average_power_w, 1), "W at IF")
for name, value, unit, note in lpp.derived_quantities()[:3]:
    print(f"  {name} = {value:.4g} {unit}")
wph = huv.wafer_throughput(lpp, dose_mj_cm2=30.0)
print(round(wph["wafers_per_hour"], 1), wph["preset"], wph["status"])

rows = huv.source_landscape()
print(len(rows), rows[0].label, rows[0].maturity, rows[0].status)
```

???+ success "Output"

    ```text
    lpp 13.5 250.0 W at IF
      photon_energy = 91.84 eV
      in_band_emission_2pi = 1290 W
      drive_laser_wavelength = 10.6 um
    153.9 euv 🔶
    30 Hg g-line demonstrated ✅/🔶
    ```

The same list, drawn beside 51 published values (`viz.plot_source_landscape()` draws the presets alone):

<!-- sources-landscape -> python-api.md -->
<figure markdown="span">

![Average source power at 13.5 nm per family, where only tin LPP reaches the 250 W to 1 kW band and accelerator sources are hollow projections, then on log-log axes against wavelength from X-ray tubes to excimer lasers with 51 published values beside the simulator's presets.](assets/images/sim/sources-landscape-light.png#gh-light-mode-only)
![Average source power at 13.5 nm per family, where only tin LPP reaches the 250 W to 1 kW band and accelerator sources are hollow projections, then on log-log axes against wavelength from X-ray tubes to excimer lasers with 51 published values beside the simulator's presets.](assets/images/sim/sources-landscape-dark.png#gh-dark-mode-only)

<figcaption><strong>Only tin LPP reaches the production band: 51 published values beside every preset.</strong> Open marks are projections or designs and discharge plasmas are quoted at the source, so neither counts. The other powers sit at different planes too: compare orders of magnitude. Blue bars are published ranges, orange bars spectral spans. (b) shifts published values 4 % left, presets 4 % right. <em>Reported values from source_power_vs_wavelength.csv beside the presets; each family page grades its model.</em></figcaption>
</figure>

**See also:** CLI [`sources`](cli.md#sources), [`throughput`](cli.md#throughput) · GUI [Source panel](gui.md#source-panel) · physics [Sources](sources/index.md)

## Vector imaging

**✅ Implemented** — polarized imaging and its pupil helpers; the physics is on [Vector imaging](./vector-imaging.md).

Pass a `VectorSettings` to `SimulationEngine(…, vector=…)`:

```text
VectorSettings(polarization="unpolarized", angle_deg=0.0, image_index=1.0,
               obliquity=True, reduction=4.0, film_n=None, film_k=0.0)
```

<!-- huv-table: fields -->
| Keyword | Default | Meaning |
|---|---|---|
| `polarization` | `"unpolarized"` | `"unpolarized"`, `"x"`, `"y"`, `"te"` (azimuthal), `"tm"` (radial) or `"linear"` (at `angle_deg`) |
| `angle_deg` | 0.0 | angle of `"linear"` polarization from x |
| `image_index` | 1.0 | index of the image medium; 1 inherits the immersion index of the optics |
| `obliquity` | `True` | apply the radiometric factor (cos θ_obj / cos θ_img)^½ |
| `reduction` | 4.0 | reduction ratio; the engine replaces it with the optics' value |
| `film_n`, `film_k` | `None`, 0.0 | an optional film entrance interface, n + ik |

Its methods are `validate(na)` and `columns_per_source_point()`. The pupil-physics helpers take the same keywords:

<!-- huv-table: fields -->
| Function | Returns | Meaning |
|---|---|---|
| `pupil_polarization_map(…)` | `PupilPolarizationMap` | the field over the pupil: `px`, `py`, `field` (complex, `(n_states, 3, n, n)`), `settings`, `na` |
| `vector_two_beam_contrast(…)` | float | the fringe contrast of two orders at pupil `(±p0, 0)` |
| `vector_pupil_field(…)` | ndarray, complex | the field of one order |
| `vector_pupil_map(…)` | ndarray, complex | the field on an (n, n) grid |
| `radiometric_factor(…)` | float | (cos θ_obj / cos θ_img)^½ |
| `fresnel_coefficients(…)` | dict | r_s, r_p, t_s, t_p, R/T |

```text
pupil_polarization_map(na, polarization="x", *, n=65, sx=0, sy=0, <the keywords above>)
vector_two_beam_contrast(na, polarization="x", *, p0=1.0, sx=0.5, sy=0, …)
vector_pupil_field(settings, na, px, py, sx=0, sy=0)
vector_pupil_map(settings, na, n=65, sx=0, sy=0)
radiometric_factor(pupil_na, image_index=1, reduction=4)
fresnel_coefficients(n1, n2_real, n2_imag, sin_theta1)
    # sx, sy: the source point
```

**See also:** TOML [`[imaging.vector]`](configuration.md#imaging) · GUI [Imaging settings](gui.md#imaging-settings) · physics [Vector imaging](vector-imaging.md)

## LIGA, X-ray materials and multilayers

### Exposures

<!-- huv-table: stack -->

| Function | Grade | What it computes |
|---|---|---|
| `simulate_liga(…)` | ✅ Implemented (🔶 thin-screen absorber laterally) | depth dose and exposure time of a deep X-ray exposure; returns a `LigaResult` |
| `liga_edge_profile(…)` | ✅ Implemented (🔶 thin-screen absorber) | the analytic Fresnel dose across one absorber edge; returns a `LigaEdgeProfile` |

An absolute exposure needs either a bending-magnet `source` with `source_distance_m` and `vertical_scan_mm`, or an absolute `flux_density` table. `warn=True` turns sampling and beamline warnings into `UserWarning`s.

<details markdown="1">
<summary>Full signature of <code>simulate_liga</code> — the 30 keywords by group</summary>

```text
simulate_liga(critical_energy_kev=None, resist_thickness_um=500, *,
    # geometry
    cd_nm=5000, pitch_nm=10000, grid_size=128, pixel_nm=200, nz=64,
    proximity_gap_um=100,
    # spectrum, one of: critical energy, a bending-magnet source,
    # a flux-density table, a spectrum table
    source=None, source_distance_m=None, horizontal_acceptance_mrad=5,
    vertical_scan_mm=None, flux_density=None, spectrum_table=None, energy_bins=100,
    # exposure and dose targets
    target_bottom_dose_kj_cm3=3, damage_dose_kj_cm3=20, diffraction="fresnel",
    photoelectron_blur=False,
    # mask stack
    filters=None, absorber="Au", absorber_thickness_um=20,
    membrane="Ti", membrane_thickness_um=2,
    # output and checks
    strict_sampling=False, warn=True) -> LigaResult

liga_edge_profile(critical_energy_kev=None, resist_thickness_um=500, *,
    proximity_gap_um=100, x_min_nm=-3000, x_max_nm=3000, dx_nm=10, depths_um=None, …)
    -> LigaEdgeProfile
```

`filters` is a list of `(material, thickness_um)` pairs.

</details>

What `LigaResult` holds:

<!-- huv-table: fields -->
| Member | Returns | Meaning |
|---|---|---|
| `depth_dose` | tuple of arrays | `(z_um, dose_kj_cm3)` |
| `top_dose_kj_cm3`, `bottom_dose_kj_cm3` | float | dose at the top and the bottom of the resist |
| `dose_ratio` | float | top over bottom |
| `exceeds_damage_ceiling` | bool | whether the top dose passes the damage ceiling |
| `exposure_time_s` | float or None | time to reach the bottom dose; absolute spectra only |
| `top_dose_rate_kj_cm3_s`, `bottom_dose_rate_kj_cm3_s` | float or None | the dose rates; absolute spectra only |
| `resist_power_density_w_mm2` | float or None | power density that reaches the resist in open areas |
| `exposure_charge_ma_h` | float or None | ring current × exposure time; bending-magnet beamlines only |
| `mean_energy_top_kev`, `mean_energy_bottom_kev` | float | dose-weighted mean photon energy, top and bottom |
| `window_power_fraction` | float | share of the transmitted beam power inside the sampled energy window |
| `diffraction`, `spectrum` | str | the proximity model and the spectrum path used |
| `fresnel_scale_nm` | tuple | dose-weighted √(λg) at the top and the bottom |
| `sampling_resolved`, `warnings` | bool, list | whether the pixel resolves that scale; what the run warned about |
| `volume` | `VolumetricResult` | the exposed volume |
| `developed_depth` | `HeightMapResult` | the developed-depth map |
| `status`, `notes` | str, list | the grade and the approximations |

What `LigaEdgeProfile` holds:

<!-- huv-table: fields -->
| Member | Returns | Meaning |
|---|---|---|
| `x_nm`, `z_um` | ndarray | positions across the edge and depths |
| `dose_kj_cm3` | ndarray | absolute dose per depth and position |
| `edge_positions_nm(threshold)` | list | the developed edge at each depth |
| `sidewall_angle_deg(threshold)` | float or None | sidewall angle |
| `max_gradient_kj_cm3_nm()` | list | the steepest gradient at each depth |

### Multilayer mirrors

**✅ Implemented** — Parratt recursion with Névot–Croce roughness.

```text
MultilayerMirror.mo_si(periods=40, period_nm=6.9, gamma=0.4)
MultilayerMirror.la_b4c(periods=200, period_nm=3.37, gamma=0.4)
MultilayerMirror.la_b(periods=200, period_nm=3.33, gamma=0.4)
tune_multilayer_period(family, target_nm, periods, gamma=0.4, angle_deg=0,
    polarization="te")
```

<!-- huv-table: fields -->
| Member | Returns | Meaning |
|---|---|---|
| `with_capping(…)`, `with_roughness(sigma_nm)` | `MultilayerMirror` | a copy with a capping layer, or with interface roughness |
| `reflectance(…)` | float | at one wavelength and angle |
| `reflectance_curve(…)`, `reflectance_vs_angle(…)` | ndarray | over wavelengths, or over angles |
| `amplitude(…)` | complex | amplitude reflection coefficient |
| `peak(λmin, λmax)` | `(λ, R)` | the peak in a range |
| `bandwidth_fwhm_nm(…)` | float | spectral width of the peak |
| `angular_acceptance_fwhm_deg(…)` | float | angular width |
| `pupil_response(…)` | dict | what the multilayer pupil uses |

`tune_multilayer_period` returns the period (nm) that puts the peak at `target_nm`.

### Optical constants

<!-- huv-table: stack -->

| Function | Grade | What it returns |
|---|---|---|
| `xray_optical_constants(formula, wavelengths_nm, density_g_cm3=None)` | ✅ Implemented | Henke/CXRO `(delta, beta)`, with n = 1 − δ + iβ |
| `refractive_index(material, wavelength_nm)` | 🔶 Simplified | complex n + ik of a database entry |
| `material_names()` | 🔶 Simplified | the names of the entries |

Every database entry has a data range, and lookups never extrapolate. The VUV entries (e.g. `"Si"`, `"CaF2"`) cover the VUV only; `"Si"`, `"Cr"` and `"SiO2"` fall back to their Henke values at 0.0413–41.3 nm. Everything else out of range raises a `ValueError` that names the range and the alternative (`_euv`/`_beuv` entries or `"henke:<formula>[@density]"`). See [Materials](materials.md#range-policy-no-silent-extrapolation).

### A beamline, a tube and a mirror

<!-- verify-example -->
```python
import highuvlith as huv

liga = huv.simulate_liga(
    source=huv.SourceConfig.synchrotron_liga_bending_magnet(),
    source_distance_m=15.0, vertical_scan_mm=50.0,
    grid_size=16, nz=8, energy_bins=20, diffraction="gaussian", warn=False,
)
print(f"top/bottom {liga.dose_ratio:.2f}, "
      f"exposure {liga.exposure_time_s:.0f} s, {liga.status}")

tube = huv.SourceConfig.xray_tube(anode="Cu")
flux = tube.spectral_flux_density(distance_mm=100.0, n_bins=100)
print(len(flux), round(tube.wavelength_nm, 4))

mirror = huv.MultilayerMirror.mo_si()
lam, r = mirror.peak(13.0, 14.0)
print(f"Mo/Si peak {r:.3f} at {lam:.2f} nm")
n = huv.refractive_index("henke:Si", 13.5)  # Henke/CXRO at 13.5 nm
print(f"Si at 13.5 nm: n = {n.real:.4f} + {n.imag:.5f}i")
```

???+ success "Output"

    ```text
    top/bottom 21.41, exposure 631 s, ✅/🔶
    100 0.1675
    Mo/Si peak 0.730 at 13.48 nm
    Si at 13.5 nm: n = 0.9990 + 0.00183i
    ```

The example uses 20 energy bins and a 16-pixel grid so that it runs fast. With the default 100 bins, the [LIGA page](./processes/liga-deep-xray.md) documents a top/bottom ratio of 20.8 and an exposure of 605 s for this geometry. The same call at full resolution gives:

<!-- liga-depth-dose -> python-api.md -->
<figure markdown="span">

![Log-scale depth-dose curves through 500 micrometres of PMMA for no filter and Be, Kapton and Al filters, over a table of their numbers; unfiltered the top dose is about 62 kJ/cm3, far above the 20 kJ/cm3 damage ceiling, while the aluminium filter keeps it near 9 kJ/cm3 for a longer exposure.](assets/images/sim/liga-depth-dose-light.png#gh-light-mode-only)
![Log-scale depth-dose curves through 500 micrometres of PMMA for no filter and Be, Kapton and Al filters, over a table of their numbers; unfiltered the top dose is about 62 kJ/cm3, far above the 20 kJ/cm3 damage ceiling, while the aluminium filter keeps it near 9 kJ/cm3 for a longer exposure.](assets/images/sim/liga-depth-dose-dark.png#gh-dark-mode-only)

<figcaption><strong>A harder beam flattens the depth dose.</strong> Only Kapton and aluminium keep the top below the damage ceiling, and each filter costs exposure time. The mask is 20 µm Au on 2 µm Ti, and every curve is scaled to 3 kJ/cm³ at the bottom. The times are absolute (2.5 GeV / 1.5 T bending magnet at 200 mA, 15 m, 50 mm scan). <em>Model: LIGA / deep X-ray depth dose and exposure time ✅ (NIST μ and μ<sub>en</sub>, bending-magnet photons per ln E; scan-averaged collimated beam, no beamline mirrors).</em></figcaption>
</figure>

**See also:** CLI [`deep`](cli.md#deep), [`materials`](cli.md#materials) · TOML [`[deep]`](configuration.md#deep) · GUI [LIGA depth dose tab](gui.md#views) · physics [LIGA](processes/liga-deep-xray.md), [Materials](materials.md)

## Volumetric, development and bake

### Functions

<!-- huv-table: stack -->

| Function | Grade | What it does |
|---|---|---|
| `simulate_volumetric` | 🔶 Simplified | the whole chain in one call, from the mask to the developed 3D profile; returns a `VolumetricProcessResult` |
| `expose_volumetric` | 🔶 Simplified | the PAC latent image, a `VolumetricResult` |
| `peb_gaussian` | ✅ Implemented | exact anisotropic Gaussian bake |
| `peb_car` | 🔶 Simplified | acid, quencher and deprotection during the bake; returns a `CarPebResult` |
| `development_rate` | — | the rate volume, nm/s |
| `develop_fast_marching` | ✅ Implemented | arrival times of the development front, s |
| `develop_level_set` | ✅ Implemented (🔶 first-order front) | a moving development front; returns a `LevelSetResult` |
| `height_map_from_times` | — | the resist height left after a time, a `HeightMapResult` |
| `simulate_grayscale` and its helpers | 🔶 Simplified | grayscale 2.5D lithography ([Grayscale](./processes/grayscale.md)); returns a `GrayscaleResult` |

The grayscale helpers are `grayscale_height_map`, `grayscale_transmittance_for_target`, `blazed_grating` and `microlens_array`.

The defaults of `simulate_volumetric` stand beside the CLI's and the GUI's in [Reference → Defaults by front end](reference/index.md#defaults-by-front-end). Its default 30 mJ/cm² over-develops the default stack; see [Configuration → choosing the dose](configuration.md#mode-volumetric).

<details markdown="1">
<summary>Full signatures of the volumetric chain</summary>

```text
expose_volumetric(source, optics, mask, film_stack, resist, grid, dose_mj_cm2=30, nz=64,
    n_defocus_planes=8, dose_steps=1, base_defocus_nm=0, resist_layer=0, max_kernels=20)
simulate_volumetric(source, optics, mask, film_stack, resist, grid, *, dose_mj_cm2=30,
    nz=32, n_defocus_planes=4, dose_steps=1, base_defocus_nm=0, max_kernels=20,
    peb="gaussian" | "none" | "car", peb_lateral_nm=None, peb_vertical_nm=None,
    car=None, develop="fmm" | "level_set", dev_time_s=60, surface_rate_ratio=1.0,
    inhibition_depth_nm=0.0, lateral="periodic", depletion="none",
    depletion_time_constant_s=None, loading_capacity_nm=None, loading_length_nm=None)
development_rate(volume, resist, surface_rate_ratio=1, inhibition_depth_nm=0)
develop_fast_marching(volume, resist, pixel_xy_nm, pixel_z_nm, surface_rate_ratio=1,
    inhibition_depth_nm=0, lateral="reflecting")
develop_level_set(volume, resist, dev_time_s, *, surface_rate_ratio=1,
    inhibition_depth_nm=0, lateral="periodic", depletion="none", …)
height_map_from_times(times, dev_time_s)
peb_gaussian(volume, lateral_nm, *, vertical_nm=None, vertical_scale=None,
    vertical_surface_ratio=None, vertical_decay_nm=None, lateral="periodic")
peb_car(volume, *, peb_time_s=60, k_amp=0.1, k_quench=10, quencher=0.15,
    acid_diffusivity_nm2_s=2, quencher_diffusivity_nm2_s=0.5, vertical_ratio=1,
    lateral="periodic", max_time_step_s=None)
simulate_grayscale(target_height_nm, thickness_nm, *, d_th, d_clear,
    exposure_dose_mj_cm2, …)
```

</details>

### Results

`VolumetricProcessResult`:

<!-- huv-table: fields -->
| Field | Returns | Meaning |
|---|---|---|
| `latent`, `baked` | `VolumetricResult` | the latent image after the exposure and after the bake |
| `arrival_times` | `VolumetricResult` | arrival time of the development front, s |
| `height_map` | `HeightMapResult` | the resist left at `dev_time_s`, nm |
| `developed_cd_nm` | list | developed CD per slice, top to bottom |
| `dev_time_s` | float | development time |
| `car`, `level_set` | results or None | the `CarPebResult` and the `LevelSetResult`, when used |
| `notes` | list | over- or under-development, the same checks as the CLI |

`VolumetricResult` and `HeightMapResult`:

<!-- huv-table: fields -->
| Member | Returns | Meaning |
|---|---|---|
| `values` | ndarray | a read-only view: (nz, ny, nx) for a volume, (ny, nx) in nm for a height map |
| `x_nm`, `y_nm`, `z_nm` | ndarray | the coordinates; a height map has no `z_nm` |
| `shape`, `extent_nm` | tuple | the size, and the extents of a volume |
| `cd_at_z(threshold)` | list | CD in every slice of a volume |
| `depth_map(threshold)` | `HeightMapResult` | development depth per column of a volume |
| `VolumetricResult.from_array(…)` | `VolumetricResult` | wraps your own array: `values`, `x_range_nm`, `y_range_nm`, `z_range_nm` |

`LevelSetResult` and `CarPebResult`:

<!-- huv-table: fields -->
| Member | Returns | Meaning |
|---|---|---|
| `arrival_times`, `phi` | `VolumetricResult` | level set: the arrival times and the final front function |
| `height_map()`, `developed(time_s=None)` | results | level set: the height map, and the developed region at a time |
| `dissolved_thickness_nm`, `final_rate_factor` | float | level set: what dissolved, and the last rate factor |
| `steps`, `reinitializations` | int | level set: solver bookkeeping |
| `protected`, `acid`, `quencher` | `VolumetricResult` | bake: the three fields after it |
| `neutralized_total` | float | bake: acid neutralized by the quencher |
| `steps`, `time_step_s` | int, float | bake: solver bookkeeping |

### From mask to profile

<!-- verify-example -->
```python
import highuvlith as huv

source = huv.SourceConfig.f2_laser(sigma=0.7)
optics = huv.OpticsConfig(numerical_aperture=0.75)
mask = huv.MaskConfig.line_space(cd_nm=100.0, pitch_nm=300.0)
grid = mask.commensurate_grid(size=32, target_pixel_nm=10.0)
res = huv.simulate_volumetric(
    source, optics, mask, huv.FilmStackConfig(),
    huv.ResistConfig.vuv_fluoropolymer(), grid,
    nz=8, n_defocus_planes=2, develop="level_set", dev_time_s=30.0,
)
print(res.latent.shape, res.level_set.status, res.height_map.shape)
```

???+ success "Output"

    ```text
    (8, 32, 32) ✅/🔶 (32, 32)
    ```

The two development solvers at full resolution, on the same exposure map:

<!-- volumetric-levelset-vs-fmm -> python-api.md -->
<figure markdown="span">

![Two cross-sections of a developing resist trench over an exposure map: the level-set and fast-marching development fronts after 3 seconds coincide; with surface inhibition both show a narrowed neck a few nanometres below the top surface (T-top).](assets/images/sim/volumetric-levelset-vs-fmm-light.png#gh-light-mode-only)
![Two cross-sections of a developing resist trench over an exposure map: the level-set and fast-marching development fronts after 3 seconds coincide; with surface inhibition both show a narrowed neck a few nanometres below the top surface (T-top).](assets/images/sim/volumetric-levelset-vs-fmm-dark.png#gh-dark-mode-only)

<figcaption><strong>Two solvers, one front: the thin and the thick line coincide.</strong> The moving-boundary level set and the static-rate fast-marching arrival time agree within a grid cell. The trench is exposed uniformly in depth (PAC m = 1 − 0.9·exp(−x²/2·20²), default Mack resist). Surface inhibition necks the opening just below the surface, the T-top. <em>Model: 3D development (fast marching) ✅ · 3D development (level set) ✅ (🔶 first order; phenomenological inhibition constants).</em></figcaption>
</figure>

**See also:** CLI [`deep`](cli.md#deep) · TOML [`[deep]`](configuration.md#deep) · GUI [Volume viewer](gui.md#views) · physics [Volumetric exposure](processes/volumetric-exposure.md), [Resist models](processes/resist-models.md)

## Interference, Talbot and EUV-IL

<!-- huv-table: stack -->

| Function | Grade | What it computes |
|---|---|---|
| `simulate_interference` | ✅ Implemented (🔶 two-photon, scalar absorption) | a multi-beam lattice exposed into a PAC volume; returns a `VolumetricResult` |
| `simulate_talbot` | 🔶 Simplified | the Talbot carpet and the wafer images of a grating; returns a `TalbotResult` |
| `simulate_euv_il` | 🔶 Simplified | the fringes of two EUV gratings, at period p/(2m); returns an `EuvIlResult` |

```text
simulate_interference(preset="two_beam", *, wavelength_nm=200, n_medium=1.6,
    half_angle_deg=30, nx=128, ny=128, nz=32, x_span_nm=1000, y_span_nm=1000,
    z_span_nm=500, dose_scale=1, dill_c=0.02, two_photon=False)
simulate_talbot(wavelength_nm=13.5, period_nm=100, *, grating="amplitude",
    duty_cycle=0.5, …, exposure="dtl", …)
simulate_euv_il(grating_period_nm=100, wavelength_nm=13.5, *, order=1, …)
```

What `TalbotResult` and `EuvIlResult` hold:

<!-- huv-table: fields -->
| Member | Returns | Meaning |
|---|---|---|
| `carpet` | ndarray (nz, nx) | Talbot: the coherent intensity along y = 0 |
| `coherent_image` | ndarray (ny, nx) | Talbot: the coherent image at the gap |
| `stationary_image`, `dtl_image` | ndarray (ny, nx) | Talbot: scanned over all gaps, and over the scan length |
| `atl_image` | ndarray or None | Talbot: averaged over the spectrum |
| `talbot_length_nm`, `talbot_length_exact_nm` | float | Talbot: 2p²/λ, and the exact length |
| `achromatic_distance_nm` | float or None | Talbot: 2p²/Δλ |
| `efficiencies` | list | Talbot: the diffraction efficiencies per order |
| `fringe_period_nm`, `diffraction_angle_deg` | float | EUV-IL: period of the fringes, angle of the order |
| `visibility`, `beam_intensities` | float, tuple | EUV-IL: fringe visibility and the two beams |
| `intensity`, `pac` | `VolumetricResult` | EUV-IL: the intensity and the PAC volume |

<!-- verify-example -->
```python
import highuvlith as huv

talbot = huv.simulate_talbot(wavelength_nm=13.5, period_nm=100.0, nx=64, carpet_nz=32)
print(f"z_T = {talbot.talbot_length_nm:.1f} nm, {talbot.status}")

il = huv.simulate_euv_il(grating_period_nm=100.0, nx=32, ny=2, nz=4)
print(f"fringe period {il.fringe_period_nm:.1f} nm, visibility {il.visibility:.3f}")
```

???+ success "Output"

    ```text
    z_T = 1481.5 nm, 🔶
    fringe period 50.0 nm, visibility 1.000
    ```

The same call at full resolution gives:

<!-- talbot-carpet -> python-api.md -->
<figure markdown="span">

![A Talbot carpet: the intensity behind a 100 nm grating, 25 percent open, lit at 13.5 nm repeats itself at the Talbot length and shows shifted and frequency-doubled images in between; beside it, the displacement Talbot image averaged over the gap has half the grating period.](assets/images/sim/talbot-carpet-light.png#gh-light-mode-only)
![A Talbot carpet: the intensity behind a 100 nm grating, 25 percent open, lit at 13.5 nm repeats itself at the Talbot length and shows shifted and frequency-doubled images in between; beside it, the displacement Talbot image averaged over the gap has half the grating period.](assets/images/sim/talbot-carpet-dark.png#gh-dark-mode-only)

<figcaption><strong>The grating re-images itself at the Talbot length, and averaging over the gap halves the period.</strong> (a) The ±10 orders of a binary amplitude grating are propagated exactly. The ±1 orders rephase after 1475 nm (2p²/λ, the paraxial length, is 1481 nm); the fine herringbone is the high orders beating. (b) Displacement Talbot lithography (DTL) prints this image by scanning the gap. <em>Model: Talbot / DTL / ATL 🔶 (scalar thin mask, coherent normal illumination, wavelength-independent grating coefficients).</em></figcaption>
</figure>

**See also:** CLI [`deep`](cli.md#deep) · GUI [Volume viewer, Talbot dataset](gui.md#views) · physics [Interference](processes/interference-volumetric.md), [Talbot](processes/talbot.md)

## Stochastics

<!-- huv-table: stack -->

| Function | Grade | What it computes |
|---|---|---|
| `compute_ler_lwr` | 🔶 Simplified | line-edge and line-width roughness from Poisson photon noise on one image row plus Gamma dose jitter; returns a `LerResult` |
| `photons_per_square` | ✅ Implemented | D·a² / (hc/λ), the mean number of photons in a square |
| `relative_shot_noise` | ✅ Implemented | 1/√N of that number |
| `resist_absorbed_fraction` | ✅ Implemented | 1 − exp(−α d) |

```text
compute_ler_lwr(aerial, dose_mj_cm2, threshold=0.3, *, source,
    photon_density_per_mj_cm2, dose_jitter_rms, pulses_per_exposure, absorbed_fraction,
    num_realizations=100)
photons_per_square(dose_mj_cm2, wavelength_nm, side_nm)
relative_shot_noise(dose_mj_cm2, wavelength_nm, side_nm)
resist_absorbed_fraction(thickness_nm, absorption_per_um)
```

A `LerResult` holds `ler_3sigma_nm`, `lwr_3sigma_nm`, `cd_mean_nm`, `cd_sigma_nm`, the edges, and `measured_realizations`.

<!-- verify-example -->
```python
import highuvlith as huv

aerial = huv.simulate_line_space(100.0, 300.0, grid_size=128, pixel_nm=2.0).aerial
ler = huv.compute_ler_lwr(
    aerial, 30.0, source=huv.SourceConfig.f2_laser(), num_realizations=20,
)
print(ler.measured_realizations, ler.status)
square = (30.0, 13.5, 16.0)  # dose, wavelength, side
print(round(huv.photons_per_square(*square)), round(huv.relative_shot_noise(*square), 4))
```

???+ success "Output"

    ```text
    20 🔶
    5219 0.0138
    ```

**See also:** physics [The stochastic frontier](future/stochastic-frontier.md), [Optimization & research](research-modules.md)

## Quantum (N-photon) research module

**🧪 Theoretical** — no N-photon resist has recorded an entangled sub-Rayleigh pattern.

The module keeps two physically different models apart:

- **Classical N-photon absorption**, $E = I^N$. It sharpens lines and raises contrast but **keeps the classical period**, so it gives no resolution gain.
- **Ideal entangled NOON models** (Boto et al., PRL 85, 2733, 2000). Two beams give fringes in closed form, at period $\lambda/(2N \sin\theta)$ instead of $\lambda/(2 \sin\theta)$. A general mask is imaged by the same system at $\lambda/N$.

The fidelity mixture for general masks is

```math
E = F \, I_{\lambda/N} + (1 - F) \, I_{\lambda}^{N}
```

where the non-NOON fraction is classical N-photon absorption, not linear absorption.

### The two models

<!-- huv-table: stack -->

| Function or class | What it computes |
|---|---|
| `n_photon_absorption_image` | the classical N-photon exposure of an image |
| `TwoBeamNPhoton` | two-beam fringes in closed form |
| `SimulationEngine.compute_noon_ideal_image` | a general mask at λ/N; returns a `NoonImageResult`. It needs clear-field normalization and a pixel no larger than $\lambda/(4 N \mathrm{NA})$ |
| `simulate_quantum_line_space` | a line/space pattern under either model; returns a `QuantumResult` |
| `quantum_flux_budget` | photon flux and exposure time against a classical exposure, from the entangled-source constants; returns a dict |

```text
n_photon_absorption_image(classical, num_photons=2)
TwoBeamNPhoton(wavelength_nm, half_angle_deg, num_photons=2, fidelity=1.0,
    phase_rad=0.0)
SimulationEngine.compute_noon_ideal_image(num_photons, fidelity, focus_nm, mask)
simulate_quantum_line_space(cd_nm, pitch_nm, *, n=2, fidelity=1.0,
    model="n_photon_absorption" | "noon", …)
quantum_flux_budget(wavelength_nm=157.63, num_photons=2)
```

The old `quantum_aerial_image(classical, n=2, …)` is a deprecated alias of the first; its `fidelity` argument has no effect.

`TwoBeamNPhoton` has methods only:

<!-- huv-table: fields -->
| Method | Returns | Meaning |
|---|---|---|
| `classical_period_nm()`, `noon_period_nm()` | float | the two fringe periods, nm |
| `fringe_wavenumber_per_nm()` | float | 4π sin θ/λ, rad/nm |
| `exposure(x)`, `noon_exposure(x)`, `classical_exposure(x)` | float | the mixed exposure and its two parts at one position |
| `profile(x_array)` | ndarray | the mixed exposure at every position of an array |
| `harmonic_amplitude(j)` | float | cosine amplitude of the j-th harmonic |
| `flux_budget()` | dict | the flux budget at this wavelength and N |

`NoonImageResult` and `QuantumResult`:

<!-- huv-table: fields -->
| Field | Returns | Meaning |
|---|---|---|
| `classical`, `n_photon_absorption`, `noon_limit`, `exposure` | `AerialImageResult` | `NoonImageResult`: the four images; `exposure` is the mixture |
| `effective_wavelength_nm` | float | λ/N |
| `classical_resolution_nm`, `noon_limit_resolution_nm` | float | the two resolution limits, in both results |
| `flux` | dict | the flux budget |
| `classical`, `quantum` | ndarray | `QuantumResult`: the two exposures |
| `classical_contrast`, `quantum_contrast` | float | their contrasts |
| `model` | str | the model used |
| `exposure_time_ratio_bound` | float | exposure time over the classical one, a lower bound |
| `status`, `notes` | str, list | 🧪 and the approximations |

The keys of a flux budget:

<!-- huv-table: fields -->
| Key | Returns | Meaning |
|---|---|---|
| `photon_energy_ev` | float | photon energy |
| `hvm_photon_rate_per_s`, `entangled_rate_ceiling_per_s` | float | the classical rate and the ceiling of the entangled one |
| `relative_flux` | float | their ratio |
| `exposure_time_ratio_bound` | float | exposure-time ratio, a **lower** bound |
| `exposure_time_ratio_tightest_bound`, `exposure_time_ratio_claimed` | float | the same at the tightest bound, and as claimed |

### Below the classical cutoff

<!-- verify-example -->
```python
import highuvlith as huv

tb = huv.TwoBeamNPhoton(157.63, 30.0, num_photons=2, fidelity=1.0)
print(f"period {tb.classical_period_nm():.2f} nm, NOON {tb.noon_period_nm():.3f} nm")

budget = huv.quantum_flux_budget(157.63, 2)
print(f"at least {budget['exposure_time_ratio_bound']:.3g} times the exposure time")

q = huv.simulate_quantum_line_space(
    50.0, 100.0, model="noon", sigma=0.5, grid_size=64, pixel_nm=2.0,
)
print(f"classical {q.classical_contrast:.3f}, "
      f"NOON limit {q.quantum_contrast:.3f}, {q.status}")
```

???+ success "Output"

    ```text
    period 157.63 nm, NOON 78.815 nm
    at least 4.47e+10 times the exposure time
    classical 0.000, NOON limit 0.731, 🧪
    ```

A 100 nm pitch lies below the classical cutoff $\lambda/(\mathrm{NA}(1+\sigma)) \approx 140$ nm, so the classical image (and $I^2$) has zero contrast. The ideal $\lambda/2$ limit resolves it, at an exposure time about $4.5 \times 10^{10}$ times the classical one. That factor is a lower bound: it uses the loosest bound on the ETPA cross-section.

**See also:** physics [Quantum and exotic lithography](future/quantum-and-exotic.md), [Entangled photons](sources/entangled-photon.md)

## Heralded ghost lithography

**🧪 Theoretical** — a research projection, not an engineering prediction. **No such writer exists.**

A fast electron that crosses a thin membrane occasionally emits one photon, and the two leave correlated in number, position and transverse momentum. In 2026 the position and momentum correlations were measured in a transmission electron microscope, found tighter than any separable state allows, and used for ghost imaging: the photon passed a mask, and the image appeared among the coincident electrons, which never met it (Preimesberger et al., Nature Physics 2026, doi:10.1038/s41567-026-03506-x).

This module asks what such pairs would do in an electron-beam writer in which the detected photon (the *herald*) opens a gate for its partner electron. The experiment post-selected coincidences in software and imaged; it did not gate a beam and did not expose a resist. The physics, the presets' provenance and the full list of assumptions are on [Heralded ghost lithography](processes/ghost-lithography.md).

### Three architectures

A `HeraldedWriter` is a `PairSource` (beam and emitter), a `HeraldChannel` (photon arm, gate, electron path), a `GhostOptics` (the two imaging arms) and an `architecture`:

- `"mask_bucket"`: a ghost image of a mask, with an optical mask and a bucket detector in the photon arm. The herald says that a photon passed the mask, not where, so the dose per pixel stays Poisson (`partitioned_fano`).
- `"addressed"`: a position-resolving herald detector, and a gate that admits the electron while its address pixel is below quota. There is no mask, and the dose is counted (dose control `"counted"`). The beam is broad, so the electrons that pass a gate without being its partner land anywhere in the field: a uniform background.
- `"scanned_probe"`: a probe that dwells on a pixel until its quota of heralded electrons has passed. The dose is counted with every electron of a gate on the address (dose control `"counted_probe"`), and no spatial correlation is needed. A single-mode source can drive nothing else.

### One call

`simulate_ghost_lithography` images a line/space pattern on a commensurate grid with such a writer and exposes it twice at the same mean dose: with Poisson counts, and with the writer's own dose control.

```text
simulate_ghost_lithography(cd_nm=16, pitch_nm=32, *, preset="membrane",
    architecture=None, writer=None, dose_uc_cm2=100, resist_blur_nm=3, threshold=0.5,
    grid_size=64, pixel_nm=1.0, realizations=8, seed=2026)
```

`preset` is `"membrane"`, `"tu_wien_2026"` or `"chip_probe"`; `architecture` overrides the preset's; `writer=` takes a ready `HeraldedWriter`. The result is a `GhostLithographyResult`:

<!-- huv-table: fields -->
| Member | Returns | Meaning |
|---|---|---|
| `writer`, `image`, `exposure` | objects | the writer, its `GhostImageResult` and its `CountedExposureResult` |
| `budget` | dict | the counting budget at the pattern's open fraction |
| `witness` | dict or None | the entanglement witness; None for a single-mode source |
| `derived` | dict | `{name: value}`, the derived quantities |
| `fano_factor` | float | variance over mean of the electrons a fixed number of gates delivers |
| `ler_poisson_3sigma_nm`, `ler_writer_3sigma_nm` | float | sampled 3σ edge roughness of the two exposures |
| `config`, `status`, `notes` | dict, str, list | the grid and settings used, 🧪, the approximations |

<!-- verify-example -->
```python
import highuvlith as huv

r = huv.simulate_ghost_lithography(16.0, 32.0, preset="membrane", realizations=32)
d, e = r.derived, r.exposure
print(f"{r.writer.architecture}: Fano {r.fano_factor:.3f}, "
      f"address blur {r.image.address_blur_nm:.2f} nm, {r.status}")
print(f"LER 3σ (closed form): Poisson {d['ler_poisson_3sigma']:.2f} nm, "
      f"counted {d['ler_writer_3sigma']:.2f} nm")
close = abs(e.measured_noise_ratio / e.predicted_noise_ratio - 1.0) < 0.2
print(f"dose-noise variance ratio {e.predicted_noise_ratio:.3f}; "
      f"sampled within 20 %: {close}")
lower = r.ler_writer_3sigma_nm < r.ler_poisson_3sigma_nm
print(f"sampled LER lower when counted: {lower}")
print(f"100 µC/cm² counted ~ {d['equivalent_poisson_dose']:.0f} µC/cm² Poisson; "
      f"300 mm wafer: {d['wafer_time_years']:.3g} years")

# the published experiment as a ghost imager
wien = huv.HeraldedWriter.tu_wien_2026()
witness = wien.source.witness()
print(f"witness {witness['variance_product']:.3f}, entangled: {witness['entangled']}")
print(f"{wien.budget(0.5)['signal_rate_hz']:.2f} coincidences/s behind the grating")
```

???+ success "Output"

    ```text
    addressed: Fano 0.658, address blur 1.44 nm, 🧪
    LER 3σ (closed form): Poisson 0.67 nm, counted 0.57 nm
    dose-noise variance ratio 0.723; sampled within 20 %: True
    sampled LER lower when counted: True
    100 µC/cm² counted ~ 138 µC/cm² Poisson; 300 mm wafer: 2.59e+05 years
    witness 0.321, entangled: True
    6.99 coincidences/s behind the grating
    ```

How to read these numbers:

- **Current.** The assumed membrane writer (1 nA at the emitter, a 100 ps gate, 200× demagnification) delivers 11 fA of counted electrons at this half-open pattern.
- **Roughness.** In this model 16 nm lines print with a closed-form 3σ edge roughness of 0.57 nm, against 0.67 nm for a Poisson exposure of the same 100 µC/cm². That is the dose noise of 138 µC/cm² uncounted, less than a factor of two in dose.
- **A best case.** The counted electrons are primaries that all deposit the same energy. A random deposit per primary dilutes the benefit (`energy_deposition_noise_ratio`).
- **Write time.** A 300 mm wafer would take about 260,000 years at the 22 fA it delivers with every herald accepted: 100,000 years of charge over current, × 2.6 because each field waits for the slowest of its open pixels to meet its quota. That is the factor at full acceptance; `derived_quantity("quota_fill_time_factor")` reports 2.5 at this half-open pattern.
- **Sampling.** The sampled values are checked against the closed forms rather than printed, because Monte Carlo digits can differ between platforms.
- **The experiment.** The last two lines are the published experiment: the witness product of its measured correlation widths (reported as ≤ 0.321 ± 0.027; every separable state has ≥ 1) and its coincidence rate.

`viz.plot_ghost_lithography(r)` draws the ghost image and one field of each exposure with their print contours. [`examples/ghost_lithography.py`](../examples/ghost_lithography.py) prints the experiment, the three assumed writers and the write time as one table.

### The parts of a writer

`PairSource`, the beam and the emitter:

<!-- huv-table: fields -->
| Member | Unit | Meaning |
|---|---|---|
| `electron_energy_kev` | keV | electron energy |
| `beam_current_pa` | pA | beam current at the emitter |
| `photon_wavelength_nm` | nm | wavelength of the photon |
| `pair_probability` | — | photons into the collection optics per electron |
| `position_correlation_nm` | nm | rms width of the position correlation; `None` for a single-mode source |
| `momentum_correlation_per_um` | rad/µm | rms width of the momentum correlation |
| `illuminated_radius_um` | µm | illuminated radius of the emitter |
| `collection_na` | — | NA of the photon collection |
| `has_spatial_correlation` | bool | false for a single-mode source |
| `gamma()`, `beta()` | — | Lorentz factor and v/c |
| `electron_wavelength_pm()` | pm | de Broglie wavelength |
| `electron_wavenumber_per_nm()` | rad/nm | its wavenumber |
| `photon_energy_ev()` | eV | photon energy |
| `electron_rate_hz()`, `pair_rate_hz()` | Hz | electrons and pairs per second |
| `recoil_angle_urad()`, `divergence_urad()` | µrad | deflection by a collected photon; the rms divergence behind the momentum correlation |
| `witness()` | dict | the entanglement witness of the stored widths, or `None` |

Its presets differ in what stands behind them. `tu_wien_2026()` and `photonic_chip_2022()` store published values; `membrane_design_point()` and `photonic_chip_design_point()` are **assumptions**. `membrane(…)` and `guided_mode(…)` build one from your own numbers.

`HeraldChannel`, the photon arm, the gate it drives and the electron path; presets `ideal()`, `tu_wien_2026()` and `design_point()`:

<!-- huv-table: fields -->
| Member | Unit | Meaning |
|---|---|---|
| `collection_efficiency`, `detector_efficiency` | — | the efficiencies of the photon arm |
| `dark_count_rate_hz` | Hz | dark counts of the detector |
| `gate_window_ps`, `timing_jitter_ps` | ps | the gate, and the rms timing jitter |
| `blanker_leakage` | — | what leaks through the closed blanker |
| `filter_leakage` | — | share of the electrons without a detected herald that reach the resist while the gate is open |
| `electron_transmission` | — | probability that a gated partner reaches the resist |
| `capture_probability()` | — | probability that the partner arrives inside its gate |
| `current_limit_pa(target_ratio)` | pA | the current at which accidentals reach 1/target_ratio of the partners |
| `budget(source, acceptance=1.0)` | dict | the counting budget |

A counting budget holds:

<!-- huv-table: fields -->
| Key | Unit | Meaning |
|---|---|---|
| `electron_rate_hz`, `pair_rate_hz`, `herald_rate_hz`, `gate_rate_hz` | Hz | electrons, pairs, heralds and gates |
| `signal_rate_hz`, `accidental_rate_hz`, `leakage_rate_hz` | Hz | what reaches the resist: partners, unrelated electrons, leakage |
| `delivered_rate_hz`, `delivered_current_pa` | Hz, pA | their sum |
| `delivery_probability`, `accidentals_per_gate`, `leakage_per_gate` | — | the same per gate |
| `acceptance`, `gate_duty`, `capture_probability` | — | the open fraction, the share of time the gate is open, the captured share |
| `background_fraction`, `coincidence_to_accidental` | — | how clean the dose is |
| `fano_factor`, `variance_reduction` | — | the counting statistics; a Poisson beam has 1 and 0 |

`GhostOptics` holds `electron_demagnification`, `photon_magnification` and `column_blur_nm`; `mask_scale()` is the size of a mask feature per wafer feature, and `tu_wien_2026()` the experiment.

`HeraldedWriter(source, channel=None, optics=None, architecture="addressed")` puts them together; ready-made are `tu_wien_2026()`, `membrane_writer(architecture="addressed")` and `chip_probe()`:

<!-- huv-table: fields -->
| Member | Returns | Meaning |
|---|---|---|
| `source`, `channel`, `optics`, `architecture` | objects | the parts |
| `address_blur_nm()` | float | rms distance between the address of an electron and where it lands |
| `budget(open_fraction=1.0)` | dict | the counting budget of a pattern |
| `image(mask, grid)` | `GhostImageResult` | the ghost image of a mask |
| `expose(mask, grid, …)` | `CountedExposureResult` | the Monte Carlo exposure |
| `write_time_s(…)` | float | seconds for a dose over an area |
| `derived_quantities(…)` | list | `(name, value, unit, note)` tuples |
| `derived_quantity(name, …)` | float or None | one of them |
| `status`, `notes` | str, list | 🧪 and the approximations |

Among the derived quantities are `fano_factor`, `pixel_fano_factor`, `delivered_current`, `noise_variance_ratio`, `ler_poisson_3sigma`, `ler_writer_3sigma`, `equivalent_poisson_dose`, `time_per_um2` and `wafer_time_years`. Two belong to one architecture each: `quota_fill_time_factor` to `"addressed"`, whose times include it, and `mask_scale` to `"mask_bucket"`.

### What the exposures return

`GhostImageResult`. The values of its images are the **delivered electron dose relative to the clear field, not an optical intensity**:

<!-- huv-table: fields -->
| Field | Returns | Meaning |
|---|---|---|
| `image`, `ideal` | `AerialImageResult` | the dose with and without the uniform background |
| `open_fraction` | float | open share of the pattern |
| `background_ratio` | float | uniform background over the clear-field signal |
| `address_blur_nm` | float | the address blur |
| `contrast`, `ideal_contrast` | float | contrast of the two images |
| `budget`, `status`, `notes` | dict, str, list | the counting budget, 🧪, the approximations |

`CountedExposureResult`. The dose maps are read-only (ny, nx) views, with the clear field at 1:

<!-- huv-table: fields -->
| Field | Returns | Meaning |
|---|---|---|
| `expected_dose` | ndarray | the noise-free dose |
| `poisson_dose`, `writer_dose` | ndarray | one realization of the Poisson reference and of the writer |
| `poisson`, `writer` | dict | `ler_3sigma_nm`, `lwr_3sigma_nm`, `cd_mean_nm`, `rows_measured`, `rows_lost` |
| `poisson_noise_variance`, `writer_noise_variance` | float | dose variance of the two on the clear field |
| `measured_noise_ratio`, `predicted_noise_ratio` | float | their ratio, as sampled and in closed form |
| `predicted_poisson_ler_3sigma_nm` | float | closed-form edge roughness of the Poisson reference |
| `electrons_per_nm2`, `electrons_per_pixel` | float | the clear-field dose in electrons |
| `pixel_nm`, `extent_nm`, `threshold` | float, tuple, float | the grid and the print threshold |
| `dose_control` | str | `"counted"`, `"counted_probe"` or `"poisson"` |
| `status`, `notes` | str, list | 🧪 and the approximations |

### Closed forms

<!-- huv-table: stack -->

| Function | What it returns |
|---|---|
| `epr_witness(…)` | the entanglement witness of two correlation widths, a dict: `uncertainty_product`, `variance_product`, `entangled`, `steering`, `schmidt_number` |
| `counted_fano(…)`, `partitioned_fano(…)` | the counting statistics of a number of gates, and of a region that holds a random share of the total |
| `noise_variance_ratio(…)`, `predicted_noise_ratio(…)` | dose-noise variance over that of a Poisson exposure |
| `energy_deposition_noise_ratio(…)` | the same ratio diluted by random energy deposits; a counted ratio is a best case |
| `shot_noise_edge_sigma_nm(…)` | the shot-noise edge roughness |
| `ghost_image(…)`, `simulate_counted_exposure(…)` | the same image and Monte Carlo for your own 2D float64 array of open fractions in [0, 1], your own per-gate statistics and a `control` of `"counted"`, `"counted_probe"` or `"poisson"` |
| `electron_wavelength_pm(…)` | the de Broglie wavelength of an electron, pm |
| `transition_radiation_yield(…)`, `transition_radiation_yield_conductor(…)` | the Ginzburg–Frank transition-radiation yield, photons per electron per unit ln ω |

The transition-radiation yield is for **one interface of a semi-infinite medium**. It is not a model of a membrane, whose two faces radiate coherently, and not an adequate estimate of the 2026 experiment, whose off-normal mirror on the entrance side detected 6–12× more than it gives into NA 0.17 about the normal. It is `inf` when a lossless medium's Cherenkov cone escapes through the exit face.

<details markdown="1">
<summary>Full signatures</summary>

```text
PairSource(electron_energy_kev, beam_current_pa, photon_wavelength_nm, pair_probability,
    position_correlation_nm=None, momentum_correlation_per_um=None,
    illuminated_radius_um=None, collection_na=None)
    # the last four together or not at all
PairSource.membrane(electron_energy_kev=200, beam_current_pa=1000,
    photon_wavelength_nm=550, collection_na=0.58, divergence_urad=0.2,
    illuminated_radius_um=100, pair_probability=7.1e-5)
PairSource.guided_mode(electron_energy_kev=120, beam_current_pa=1000,
    photon_wavelength_nm=1550, pair_probability=0.025)
HeraldChannel(collection_efficiency=1.0, detector_efficiency=0.9,
    dark_count_rate_hz=100, gate_window_ps=100, timing_jitter_ps=20,
    blanker_leakage=1e-6, filter_leakage=4.8e-3, electron_transmission=0.35)
    # = design_point()
GhostOptics(electron_demagnification=200, photon_magnification=10, column_blur_nm=1)
HeraldedWriter(source, channel=None, optics=None, architecture="addressed")
HeraldedWriter.expose(mask, grid, dose_uc_cm2=100, resist_blur_nm=3, threshold=0.5,
    realizations=8, seed=2026)
    # resist_blur_nm >= grid.pixel_nm; counted: address blur
    # >= grid.pixel_nm, >= 0.5 gates per exposed pixel
HeraldedWriter.write_time_s(dose_uc_cm2, area_um2, open_fraction=1.0,
    address_pixel_nm=1.0)
HeraldedWriter.derived_quantities(open_fraction=0.5, address_pixel_nm=1.0,
    dose_uc_cm2=100, resist_blur_nm=3)
HeraldedWriter.derived_quantity(name, open_fraction=0.5, address_pixel_nm=1.0,
    dose_uc_cm2=100, resist_blur_nm=3)
simulate_ghost_lithography(cd_nm=16, pitch_nm=32, *, preset="membrane",
    architecture=None, writer=None, dose_uc_cm2=100, resist_blur_nm=3, threshold=0.5,
    grid_size=64, pixel_nm=1.0, realizations=8, seed=2026)
epr_witness(position_correlation_nm, momentum_correlation_per_um)
counted_fano(delivery_probability, accidentals_per_gate=0, leakage_per_gate=0)
partitioned_fano(total_fano, share)
noise_variance_ratio(fano_factor, address_pixel_nm, address_blur_nm, resist_blur_nm)
energy_deposition_noise_ratio(noise_ratio, deposit_cv2)
    # (CV² + R)/(CV² + 1)
predicted_noise_ratio(control, delivery_probability, accidentals_per_gate=0,
    leakage_per_gate=0, address_pixel_nm=1.0, address_blur_nm=0, resist_blur_nm=3,
    open_fraction=1.0)
    # control: poisson | counted | counted_probe
shot_noise_edge_sigma_nm(electrons_per_nm2, image_blur_nm, resist_blur_nm)
ghost_image(design, pixel_nm, address_blur_nm, background_ratio=0)
simulate_counted_exposure(design, pixel_nm, address_blur_nm, delivery_probability=1,
    accidentals_per_gate=0, leakage_per_gate=0, control="counted", dose_uc_cm2=100,
    resist_blur_nm=3, threshold=0.5, realizations=8, seed=2026)
    # resist_blur_nm >= pixel_nm; counted:
    # address_blur_nm >= pixel_nm, >= 0.5 gates/pixel
electron_wavelength_pm(electron_energy_kev)
transition_radiation_yield(electron_energy_kev, n, k=0, na=1, exit=False)
transition_radiation_yield_conductor(electron_energy_kev)
```

</details>

### Units and what a probability means

Doses are in µC/cm² (`dose_uc_cm2`; 1 µC/cm² is 0.0624 electrons per nm²), currents in pA, the gate in ps, correlation widths in nm and rad/µm at the emitter plane.

`pair_probability` is defined per preset: *detected* photons per electron in the two published presets (pair them with channel efficiencies of 1), photons at the detector in the membrane design point, the intrinsic generation probability in the chip design point.

With the `tu_wien_2026` presets the budget returns the reported rates (about 7 coincidences per second behind the grating) because the preset's detected-photon probability, partner efficiency and filter leakage are ratios derived from those rates. They are not numbers the article states.

### How counting changes the noise

Counting replaces the Poisson statistics of an electron beam by the statistics of the herald channel. When each gate delivers its partner with probability $q$, plus on average $\mu_a$ unrelated electrons inside the gate and $\rho$ that leak through the closed blanker, the number delivered by a fixed number of gates has the Fano factor (`counted_fano`; 0 for a lossless channel, 1 for Poisson)

```math
F = \frac{q (1 - q) + \mu_a + \rho (1 + \rho)}{q + \mu_a + \rho}
```

A resist that averages the deposited energy over a Gaussian of rms $\sigma_b$ then sees the dose-noise variance of a Poisson exposure multiplied by (`noise_variance_ratio`, here in the limit of a small address pixel)

```math
R = 1 - (1 - F) \frac{\sigma_b^2}{\sigma_b^2 + \sigma_w^2}
```

where $\sigma_w$ is the address blur: the rms distance at the wafer between where a herald says its electron lands and where it lands. Counting therefore helps only on length scales longer than the address blur, and the modelled edge roughness scales as $\sqrt{R}$.

Which $F$ applies depends on where the stray electrons land:

- **A scanned probe** (`"counted_probe"`) puts them on the address with the partners, and the form above holds.
- **The broad beam of the addressed writer** (`"counted"`) spreads them as a uniform Poisson background, of which a clear pixel of a pattern with open fraction $a$ receives the share $a$. Only the partners are ordered, so $1 - F$ is replaced by $q^2/(q + a(\mu_a + \rho))$. The writer's `derived_quantity("pixel_fano_factor")` is that $F$.
- **A mask and bucket detector** gives 1.

`predicted_noise_ratio(control, …, open_fraction=a)` picks the right one.

For the assumed addressed membrane writer $R = 0.723$: 100 µC/cm² counted has the dose noise of 138 µC/cm² uncounted (`equivalent_poisson_dose`), less than a factor of two in dose. That is a best case, because $R$ counts primary electrons as if each deposited the same energy. A random deposit per primary, with squared coefficient of variation $\mathrm{CV}^2$, dilutes it to $(\mathrm{CV}^2 + R)/(\mathrm{CV}^2 + 1)$, which is 0.95 for $\mathrm{CV}^2 = 5$ (`energy_deposition_noise_ratio`).

### Rules of the Monte Carlo

`expose`, `simulate_counted_exposure` and `simulate_ghost_lithography` use the simulation pixel $a_\mathrm{px}$ as the address pixel, bin the electrons per pixel and deposit them as pixel-averaged dose. Three rules follow, and breaking one raises `ValueError`:

- **The resist blur spans at least one pixel.** The wrapper never changes your blur; choose a finer grid or a larger blur. `writer.image` and `ghost_image` have no such rule.
- **A counted dose needs an address blur of at least one pixel.** Binning erases where an electron lands inside its pixel.
- **A counted dose needs at least 0.5 gates per exposed pixel on average**; the least open one sets the limit. Far fewer gates add the noise of the integer quotas.

At the limit the sampled counted ratio lies about 4–7 % from the closed form. The sampled noise variance is $\sigma_b^2/(\sigma_b^2 + a_\mathrm{px}^2/6)$ of the continuum closed forms (0.98 at 1 nm pixels and a 3 nm blur), so compare sampled ratios with the closed forms to a tolerance, not digit by digit.

The "resist" is a threshold on the Gaussian-blurred density of counted electrons. It has no scattering or proximity effect, no secondary-electron or resist-chemistry statistics and no development. The Poisson roughness is therefore the primary shot-noise floor and the counted one a best case, not a prediction of a printed line.

**See also:** CLI [`deep`](cli.md#deep) · TOML [`[deep]`, mode `ghost`](configuration.md#mode-ghost) · physics [Heralded ghost lithography](processes/ghost-lithography.md)

## MNSL

**🧪 Theoretical** — the lattice geometry and the moiré period are exact, but the emission map is a heuristic.

```text
simulate_moire_emission(sphere_diameter_nm, array_pitch_nm, rotation_angle_deg, *,
    separation_nm=100, wavelength_nm=157, grid_size=256, pixel_nm=2, …)
```

It returns an `MnslSimResult`: the native `MnslResult` as `.result`, with its arrays as NumPy and its `status` (🧪) and `notes` forwarded.

<!-- huv-table: fields -->
| Member | Returns | Meaning |
|---|---|---|
| `emission_pattern`, `moire_pattern` | ndarray | the emission map and the moiré pattern under it |
| `enhancement_factors`, `peak_enhancement` | ndarray, float | local field enhancement and its peak |
| `moire_period_nm` | float | the moiré period |
| `peak_positions`, `num_peaks` | list, int | emission peaks `[x, y]` in nm, and how many |
| `coordinates` | tuple of arrays | the x and y positions, nm |
| `cross_section_x()`, `cross_section_y()` | tuple of arrays | position and intensity along a cut |

The other Python helpers are `create_nanosphere_array`, `sweep_rotation_angle`, `sweep_separation` and `optimize_moire_parameters`. The native classes are exported as `MnslConfig`, `MnslEngine`, `MnslResult`, `NanosphereArrayConfig`, `SpherePacking`, `SubstrateCoupling` and `py_simulate_moire_emission`.

**See also:** physics [Optimization & research](research-modules.md)

## Visualization

`highuvlith.viz` needs matplotlib and is imported separately:

```text
from highuvlith import viz
```

<!-- huv-table: stack -->

| Area | Helpers |
|---|---|
| Imaging | `plot_aerial`, `plot_cross_section`, `plot_polarization_contrast` (TE/TM two-beam contrast vs NA) |
| Sources | `plot_source` (spectrum + pupil fill), `plot_source_landscape` (log λ vs log power, EUV HVM band) |
| Process window / resist | `plot_bossung`, `plot_ed_window`, `plot_el_vs_dof`, `plot_resist_profile` |
| Deep-layer | `plot_xz_slice`, `plot_depth_dose`, `plot_height_map`, `plot_development_front` (level set vs FMM), `plot_isosurface` (plotly), `plot_liga_edge_profile`, `plot_talbot_carpet` |
| Optimization | `plot_ilt_evolution`, `plot_sraf_dof` |
| Heralded ghost lithography | `plot_ghost_lithography` (ghost image, one Poisson and one writer exposure with print contours, Fano factor and roughness) |
| MNSL | `plot_emission_pattern`, `plot_moire_analysis`, `plot_rotation_sweep`, `plot_optimization_heatmap` |

Every helper takes `theme="light"|"dark"` (default: the current theme) and `ax=`, or `fig=` for multi-panel figures. It returns the Axes or Figure without showing it.

<!-- huv-table: fields -->
| Name | Meaning |
|---|---|
| `viz.use_theme(…)`, `viz.THEMES` | set the theme; the validated palette behind it |
| `categorical`, `ordinal_colors`, `sequential_cmap`, `diverging_cmap` | the colours of that palette |
| `viz.export_light_dark(plot_fn, stem, *args, formats=("png",), dpi=200, **kwargs)` | renders a helper in both themes for documentation pages: `<stem>-light.<ext>`, `<stem>-dark.<ext>` |

<!-- verify-example -->
```python
import tempfile
import highuvlith as huv
from highuvlith import viz

r = huv.simulate_line_space(100.0, 300.0, grid_size=64, pixel_nm=4.0)
with tempfile.TemporaryDirectory() as out:
    paths = viz.export_light_dark(
        viz.plot_aerial, f"{out}/aerial", r.aerial, formats=("svg",),
    )
    print([p.name for p in paths])
ax = viz.plot_source_landscape(theme="dark")
print(ax.get_xscale(), ax.get_yscale())
```

???+ success "Output"

    ```text
    ['aerial-light.svg', 'aerial-dark.svg']
    log log
    ```

Two companions are optional:

- `highuvlith.viz.plotly_viz` (plotly) adds `plot_aerial_plotly`, `plot_cross_section_plotly` and `plot_bossung_plotly`.
- `highuvlith.interactive` (ipywidgets) adds `interactive_aerial(…)` and `interactive_focus_sweep(…)`: slider explorers for a line/space aerial image and its focus sweep, for use in your own notebooks. The notebooks in [`examples/notebooks/`](../examples/notebooks) do not use them (they run headlessly in CI); `tests/python/test_interactive.py` runs both helpers against stand-in widgets.

**Where next:** [Python API](python-api.md) — the core classes and the canonical run · [CLI](cli.md) · [GUI](gui.md) · [Optimization & research](research-modules.md) · [Reference](reference/index.md)
