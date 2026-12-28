---
description: "The process modules of highuvlith: thin-film stack optics, the 2D and volumetric resist paths, three development tiers, the four modules that bypass projection optics (LIGA, grayscale, interference, Talbot), and heralded ghost lithography, a theoretical electron–photon process outside the imaging engine."
---

# Processes

<p class="huv-lead">“Process” is everything between the light reaching the wafer and the measured pattern. Eight pages cover it; pick one by the question it answers.</p>

## Along the projection path

<!-- huv-index -->
-   **[Thin film](thin-film.md)** · ✅ Implemented

    Swing curves, BARC design and dose-to-clear against thickness: exact 2×2 transfer-matrix reflectance and the standing wave S(z) in the film, with no resist model.

-   **[Resist models](resist-models.md)** · 🔶 Simplified (✅ Gaussian bake)

    CD and Bossung curves on thin resist: Dill exposure, a Gaussian or chemically amplified bake and Mack development on the depth-averaged 2D path.

-   **[Volumetric exposure](volumetric-exposure.md)** · 🔶 Simplified (✅ bake and fast marching)

    Sidewall angle, standing-wave ripple, undercut, thick or bleaching resist, T-topping and developer loading: the z-resolved latent image, the exact bake and three development tiers up to a level-set moving boundary.

## Bypassing part of it

<!-- huv-index -->
-   **[LIGA deep X-ray](liga-deep-xray.md)** · ✅ Implemented (🔶 thin-screen absorber)

    Hundreds of µm of PMMA at aspect ratios far above 10: spectral depth dose, absolute exposure time, and Fresnel shadow printing with a straight-edge tool for sidewall shape.

-   **[Interference & two-photon](interference-volumetric.md)** · ✅ Implemented (🔶 two-photon, scalar absorption)

    Periodic 1D, 2D and 3D lattices without a mask: analytic N-beam fields on a 3D grid, with scalar absorption and a Gaussian two-photon voxel.

-   **[Talbot lithography](talbot.md)** · 🔶 Simplified

    Lens-less printing of periodic arrays from a grating at EUV or soft X-ray wavelengths: Talbot carpets, displacement and achromatic Talbot images, two-grating EUV interference fringes.

-   **[Grayscale](grayscale.md)** · 🔶 Simplified

    First-order design of blazed gratings and microlens relief: a contrast curve applied to continuous-tone masks imaged through the real diffraction engine. Use the volumetric path to check standing waves.

## Outside the imaging engine

<!-- huv-index -->
-   **[Heralded ghost lithography](ghost-lithography.md)** · 🧪 Theoretical

    A counted (sub-Poissonian) electron dose, or a pattern from a mask the electrons never touch: the ghost image, the Fano factor of the dose and the beam current it costs. A research projection: no such writer exists.

**Status:** ✅ Implemented — this page is an index of process modules that exist in code; each linked page carries its own grade · [matrix](../capability-matrix.md#resist-and-development)

To watch one exposure travel from the pupil fill through bake and development to a schematic etch, see [From photon to pattern](../pipeline.md#from-photon-to-pattern) on the pipeline page.

## One exposure, start to finish

<!-- process-pipeline-strip -> processes/index.md -->
<figure markdown="span">

![Five panels along the process pipeline for one exposure: the aerial image of 150 nm lines, the standing-wave exposing intensity through the resist, the banded latent image, the same image smoothed by the bake, and the developed profile at 30 s with fast-marching isochrones and the level-set front.](../assets/images/sim/process-pipeline-strip-light.png#gh-light-mode-only)
![Five panels along the process pipeline for one exposure: the aerial image of 150 nm lines, the standing-wave exposing intensity through the resist, the banded latent image, the same image smoothed by the bake, and the developed profile at 30 s with fast-marching isochrones and the level-set front.](../assets/images/sim/process-pipeline-strip-dark.png#gh-dark-mode-only)

<figcaption><strong>One exposure, five stages: standing waves band the latent image, the bake smooths it, development opens the spaces.</strong> 150 nm lines at 300 nm pitch are exposed at 157.63 nm (NA 0.75, σ 0.7, 24 mJ/cm²) in 150 nm of the default resist (illustrative, low contrast) on silicon. The bake is a 20/10 nm Gaussian; development includes surface inhibition (rate ratio 0.3 over 15 nm). <em>Model: Hopkins imaging ✅ · thin-film transfer matrix ✅ · volumetric exposure 🔶 · post-exposure bake ✅ · 3D development (fast marching) ✅ · 3D development (level set) ✅ (🔶 first-order front).</em></figcaption>
</figure>

<!-- levelset-development -> processes/index.md -->
<figure markdown="span">

<picture><source media="(prefers-reduced-motion: reduce)" srcset="../assets/images/sim/anim/levelset-development-still-light.png"><img class="huv-no-zoom huv-anim" src="../assets/images/sim/anim/levelset-development-anim-light.png#gh-light-mode-only" alt="Animation: a level-set development front advancing through the baked latent image of 150 nm lines in 150 nm of resist over 30 seconds, the developed region opening from the top and the remaining resist height per column shrinking beside it." data-huv-still="../assets/images/sim/anim/levelset-development-still-light.png"></picture>
<picture><source media="(prefers-reduced-motion: reduce)" srcset="../assets/images/sim/anim/levelset-development-still-dark.png"><img class="huv-no-zoom huv-anim" src="../assets/images/sim/anim/levelset-development-anim-dark.png#gh-dark-mode-only" alt="Animation: a level-set development front advancing through the baked latent image of 150 nm lines in 150 nm of resist over 30 seconds, the developed region opening from the top and the remaining resist height per column shrinking beside it." data-huv-still="../assets/images/sim/anim/levelset-development-still-dark.png"></picture>

<figcaption><strong>Development is a moving front: watch it open the spaces from the top.</strong> 150 nm lines at 300 nm pitch are exposed at 157.63 nm (NA 0.75, σ 0.7, 24 mJ/cm²) in 150 nm of the default resist (illustrative, low contrast) on silicon. The bake is a 20/10 nm Gaussian; development includes surface inhibition (rate ratio 0.3 over 15 nm). <em>Model: volumetric exposure 🔶 (separable I<sub>aer</sub>·S(z)) · anisotropic Gaussian bake ✅ · level-set development ✅ (🔶 first-order front, rate re-evaluated at the front).</em></figcaption>
</figure>

## Where each page hooks into the pipeline

The projection modules consume the aerial image as a plain intensity grid on the periodic simulation field, so every model below works the same way for the F₂ excimer, a 13.5 nm plasma source or any other `LithographySource`. Four modules bypass part of that chain *by physics*, and a fifth, heralded ghost lithography, uses none of it but the mask.

<!-- pipeline-stages -> processes/index.md -->
<figure markdown="span">

<picture><source media="(max-width: 600px)" srcset="../assets/images/diagrams/pipeline-stages-narrow-light.svg"><img class="huv-no-zoom" src="../assets/images/diagrams/pipeline-stages-light.svg#gh-light-mode-only" alt="The seven stages of a simulation in a row, Source, Optics, Mask, Image, Film, Resist and Metrics, each with a small picture and its grade; dashed routes for LIGA, interference and Talbot leave the source and join at the film or resist stage without passing the optics."></picture>
<picture><source media="(max-width: 600px)" srcset="../assets/images/diagrams/pipeline-stages-narrow-dark.svg"><img class="huv-no-zoom" src="../assets/images/diagrams/pipeline-stages-dark.svg#gh-dark-mode-only" alt="The seven stages of a simulation in a row, Source, Optics, Mask, Image, Film, Resist and Metrics, each with a small picture and its grade; dashed routes for LIGA, interference and Talbot leave the source and join at the film or resist stage without passing the optics."></picture>

<figcaption><strong>Every simulation runs the same seven stages.</strong> Each stage carries its grade from the capability matrix; three routes skip the projection optics. <em>Grades copied from the matrix.</em></figcaption>
</figure>

<!-- huv-table: stack -->
| Page | Takes | And then |
|---|---|---|
| [Thin film](thin-film.md) | the film stack | hands `S(z)`, the intensity through the depth, to volumetric exposure |
| [Resist models](resist-models.md) | the aerial image | one depth-averaged exposure, a 2D bake and development |
| [Volumetric exposure](volumetric-exposure.md) | the aerial image times `S(z)` | a bake, then one of three development tiers |
| [LIGA deep X-ray](liga-deep-xray.md) | the shadow of the mask, no projection optic | a dose threshold in place of the bake and the tiers |
| [Interference & two-photon](interference-volumetric.md) | a field of plane waves, no mask and no projection optic | exposure to a latent volume, which the bake and the tiers accept |
| [Talbot lithography](talbot.md) | the orders of a grating, propagated through free space | the exposure of the interference path, then the tiers |
| [Grayscale](grayscale.md) | the aerial image of a continuous-tone mask | an analytic contrast curve in place of the resist stack |
| [Heralded ghost lithography](ghost-lithography.md) | the mask, read as its design | the incoherent ghost image of the design and a threshold on the blurred density of counted electrons; nothing for the bake or the tiers |

Metrics are image-plane or developed-profile CD, NILS, contrast and MEEF from [`metrics.rs`](../../crates/highuvlith-core/src/metrics.rs); the mask stage is documented on [masks](../masks.md) and the image metrics on [metrics & process window](../metrics-and-process-window.md).

## What highuvlith models on these pages

Grades are copied from the [capability matrix](../capability-matrix.md) and change only [together with the code](../reference/index.md#how-a-capability-changes-grade).

<!-- huv-table: stack -->
| Page | Grade | Computes | Does not |
|---|---|---|---|
| [Thin film](thin-film.md) | ✅ Implemented | TE/TM/unpolarized R, T, complex r, t at any angle; exact in-film intensity S(z) | Rough interfaces; oblique-TM in-film intensity beyond the tangential field |
| [Resist models](resist-models.md) | 🔶 Simplified | Dill exposure, Gaussian or CAR bake, Mack or threshold development on the depth-averaged 2D path | z-resolved dose; lateral development fronts; sidewall angles |
| [Volumetric exposure](volumetric-exposure.md) | 🔶 Simplified | `(x, y, z)` latent image, split-step bleaching, anisotropic or CAR bake, three development tiers | Vector in-film imaging; developer transport; swelling |
| [LIGA deep X-ray](liga-deep-xray.md) | ✅ Implemented (🔶 thin-screen absorber) | Spectral depth dose, absolute exposure time, Fresnel proximity diffraction over gap and depth | Photoelectron transport, fluorescence, beam divergence, beamline mirrors |
| [Interference & two-photon](interference-volumetric.md) | ✅ Implemented (🔶 two-photon, scalar absorption) | Vector-component superposition of N plane waves on a 3D grid; two-photon Gaussian voxel | Fresnel transmission, substrate reflection, vector focusing |
| [Talbot lithography](talbot.md) | 🔶 Simplified | Talbot carpet, DTL and ATL stationary images, two-grating EUV-IL fringes | Mask 3D, partial coherence, resist Fresnel coefficients |
| [Grayscale](grayscale.md) | 🔶 Simplified | Contrast-curve 2.5-D height map from continuous-transmittance masks; inverse mask synthesis | Standing waves, bake and lateral development (the volumetric path) |
| [Heralded ghost lithography](ghost-lithography.md) | 🧪 Theoretical | Entanglement witness of an electron–photon pair source and its uncertainty floors; the ghost image of a design; counting budget and Fano factor of a gated herald channel; Poisson and counted exposures with their edge roughness; write time | The hardware of a writer (none exists); pair generation inside the membrane; far-field ghost patterning; electron scattering, proximity effect, resist chemistry |

Image metrics and the dose-aware process window (🔶 Simplified for the constant-threshold resist) live on [metrics & process window](../metrics-and-process-window.md).

## The 2D-vs-volumetric split

highuvlith has two resist paths that share the Dill exposure and Mack/threshold development physics but differ in dimensionality.

**Depth-averaged 2D** ([Resist models](resist-models.md)). The aerial image is scaled by the single Beer–Lambert coupling scalar $(1 - e^{-\alpha d})/(\alpha d)$ and exposed as one `(x, y)` plane; PEB is a 2D Gaussian blur (`resist::peb_diffuse`); development etches each column of the center row vertically. Fast and adequate for CD/Bossung work on thin resists, blind to standing waves and sidewalls.

**Volumetric** ([Volumetric exposure](volumetric-exposure.md)). A full `(x, y, z)` latent image built as the separable product `I_aer(x, y; d₀ + z/n_r) · S(z)` of the aerial image, refocused paraxially to each depth, and the *exact* transfer-matrix intensity `S(z)` — standing waves, absorption and interface reflections included once. Bleaching is split-step Dill with the laterally averaged PAC per sublayer. The latent volume then goes through a bake and one of the development tiers below.

### Bake models

<!-- huv-table: stack -->
| Post-exposure bake | Function | Notes |
|---|---|---|
| 2D Gaussian (acid diffusion length) | `resist::peb_diffuse` | 2D path |
| 3D isotropic Gaussian | `volumetric::peb_diffuse_3d` | Exact spectral Gaussian per axis (legacy signature; reflecting lateral edges) |
| Anisotropic Gaussian: separate lateral and vertical diffusion lengths, optional depth-dependent vertical diffusivity | `resist::peb_diffuse_anisotropic`, `volumetric::apply_peb` with `PebModel::Gaussian` | Variance exactly σ² per axis |
| Chemically amplified resist: acid/quencher reaction–diffusion (exact local reaction, Strang splitting) | `resist::car_peb`, `resist::car_peb_2d`, `PebModel::ChemicallyAmplified` | Normalized to the PAG; no acid loss |

### Development tiers

<!-- huv-table: stack -->
| Tier | Use it when | Captures | Function |
|---|---|---|---|
| 1. Threshold depth map | lateral etching, undercut and sidewall angle do not matter | Per-column clearing depth; no lateral etching or undercut | `volumetric::develop_depth_map` |
| 2. Fast marching | they matter, and the rate depends on neither time nor history | Eikonal arrival times (`‖∇T‖ = 1/R`) for a static rate field → sidewall angle, undercut | `volumetric::develop_fast_marching[_with]` |
| 3. Level set | the rate depends on time or history (ageing, loading) | Moving boundary with the rate re-evaluated at the front every step: surface inhibition (T-topping), developer ageing, global and local developer loading | `volumetric::develop_level_set` |

Surface inhibition is a static, depth-only rate factor, so the fast-marching tier accepts it too (`develop_fast_marching_with`); developer loading depends on the developed geometry's history and needs the level set.

The two resist paths are pinned to each other: the z-mean of the exact `S(z)` reproduces the 2D coupling scalar for an index-matched, non-bleaching resist (`test_z_mean_matches_effective_coupling` in [`volumetric.rs`](../../crates/highuvlith-core/src/volumetric.rs)).

## Shared data types and cross-model pins

All process modules exchange the plain grid types from [`types.rs`](../../crates/highuvlith-core/src/types.rs) (`Grid2D`, `Grid3D`) and the latent-image wrappers from [`resist.rs`](../../crates/highuvlith-core/src/resist.rs) and [`volumetric.rs`](../../crates/highuvlith-core/src/volumetric.rs):

<!-- huv-table: stack -->
| Type | Carries | Produced by | Used by |
|---|---|---|---|
| `Grid2D<f64>` | Aerial image, depth map, height map | Aerial engine, `develop_depth_map`, `height_map_from_times`, `grayscale::height_map` | Resist exposure, metrics, process window, visualization |
| `LatentImage` (2D PAC) | Depth-averaged `m(x, y)` | `resist::expose` | `resist::peb_diffuse`, `development_rate`, `develop` |
| `VolumetricLatentImage` (wraps a `Grid3D<f64>` PAC) | `m(x, y, z)` | `expose_volumetric`; `interference::expose` returns the `Grid3D` to wrap | `peb_diffuse_3d`, the development tiers, `metrics::cd_at_z` |
| `Grid3D<f64>` arrival times | Front arrival time `T(x, y, z)` in s | `develop_fast_marching`, the level set's `arrival_times` | `height_map_from_times`, sidewall metrics |

Because the interfaces are plain grids, cross-model consistency is tested directly rather than assumed.

<details markdown="1">
<summary>The tests that pin the models to each other and to closed forms</summary>

- `test_z_mean_matches_effective_coupling` (`volumetric.rs`) — the volumetric `S(z)` averages to the 2D coupling scalar.
- `test_closed_form_beer_lambert_exposure` (`volumetric.rs`) — an index-matched, non-bleaching resist under a clear mask follows the closed form `m(z) = exp(−C·D·I₀·e^(−αz))`.
- `test_intensity_profile_standing_wave_period` and `test_absorbing_film_matches_airy_formula` (`thinfilm.rs`) — the λ/(2n) standing-wave period every downstream claim relies on, and the Airy formula for an absorbing film.
- `test_knife_edge_field_matches_fft_propagation_including_phase`, `test_fresnel_2d_matches_1d_periodic_profile` and `test_bending_magnet_absolute_fixture_independent_numpy` (`deep_xray.rs`) — the analytic Fresnel straight edge equals FFT propagation (phase included), the 2D and 1D Fresnel paths agree, and the absolute depth dose and exposure time match an independent NumPy implementation.
- `test_two_beam_period_and_index_invariance` (`interference.rs`), `test_gamma_fixture` / `test_contrast_curve_round_trip` (`grayscale.rs`) and `test_synthetic_ed_window_closed_form` (`process.rs`) — closed-form anchors of the interference, grayscale and process-window paths.
- `test_noise_variance_ratio_fixtures_and_limits`, `test_ghost_image_of_line_space_matches_closed_form` and `test_counted_exposure_suppresses_noise_as_predicted` (`ghost.rs`) — the anchors of the heralded ghost lithography path, which shares only the mask and the grid types with the others: the dose-noise ratio after the resist blur against an independent quadrature, the ghost image of a line/space design against its error-function form, and the seeded Monte Carlo against the dose-noise closed form.
- `test_level_set_matches_fast_marching_for_static_rates` (`volumetric.rs`) (level set and fast marching agree within grid error for static rates), `test_car_reaction_only_matches_rk4_fixtures` and `test_car_strang_splitting_is_second_order` (CAR bake, `resist.rs`), `test_dtl_stationary_equals_brute_force_gap_average` and `test_volume_feeds_pac_and_development` (Talbot volumes through exposure and development, `talbot.rs`).

</details>

## Running the process modules

Every module runs from Python (`import highuvlith as huv`). On the command line the deep-layer modules share one command, `highuvlith deep --config …`, and the `mode` key of the file's `[deep]` table picks the module.

<!-- huv-table: stack -->
| Module | Python | CLI | GUI | Example |
|---|---|---|---|---|
| Process window | `huv.BatchSimulator(...).process_window(...)` / `.process_window_threshold(...)` → `huv.ProcessWindowResult` | `highuvlith sweep --config … --dose-range …` | Process window view | [`sim.toml`](../../examples/sim.toml) |
| Thin film | `huv.FilmStackConfig().reflectance(...)`, `.intensity_profile(...)` | built by `deep` from `[deep] resist_thickness_nm` | — | [`volumetric.toml`](../../examples/volumetric.toml) |
| Volumetric | `huv.expose_volumetric`, `huv.develop_fast_marching`, `huv.height_map_from_times`, `huv.api.simulate_volumetric`, `huv.api.develop_level_set`, `huv.api.peb_gaussian`, `huv.api.peb_car` | `mode = "volumetric"` | Volume viewer (latent image, developed resist) | [`volumetric.toml`](../../examples/volumetric.toml) |
| LIGA | `huv.simulate_liga`, `huv.api.liga_edge_profile` | `mode = "liga"` | LIGA depth dose; volume viewer (absorbed dose) | [`liga.toml`](../../examples/liga.toml) |
| Grayscale | `huv.simulate_grayscale`, `huv.grayscale_height_map` | `mode = "grayscale"` | — | [`grayscale.toml`](../../examples/grayscale.toml) |
| Interference | `huv.simulate_interference` | `mode = "interference"` | — | [`interference.toml`](../../examples/interference.toml) |
| Talbot / EUV-IL | `huv.api.simulate_talbot`, `huv.api.simulate_euv_il` | `mode = "talbot"` | Volume viewer (Talbot carpet) | [`talbot.toml`](../../examples/talbot.toml) |
| Heralded ghost | `huv.simulate_ghost_lithography`, `huv.HeraldedWriter` | `mode = "ghost"` | — | [`ghost.toml`](../../examples/ghost.toml) |

The keys of every mode are in [TOML configuration](../configuration.md#deep), the signatures in the [Python API](../python-api.md), and the views in [GUI](../gui.md#views).

**Where next:** [Thin film](thin-film.md) → · [Simulation pipeline](../pipeline.md) · [Capability matrix](../capability-matrix.md#resist-and-development)
