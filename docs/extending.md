---
description: "How to add a light source, an optical system or a process module to highuvlith: where each touches the code, the recipes as checklists, the testing bar and the documentation conventions, including how a capability changes grade."
---

# Extending highuvlith

**Status:** ✅ Implemented — every recipe below references extension seams that exist in the code today; follow them and the type system, the stub drift guard and the test suite catch most wiring mistakes · [matrix](capability-matrix.md#frontends-and-infrastructure)

<p class="huv-lead">Three extension points cover most needs: a new light source, a new optical system or a new process module. Each touches one physics crate and three thin adapters, and each lands with its honesty paperwork in the same pull request. This page is for contributors; the build, test and lint commands live in <a href="https://github.com/sonoransun/highuvlith/blob/main/CONTRIBUTING.md">CONTRIBUTING.md</a>.</p>

**Same thing elsewhere:** architecture [where each trait sits](architecture.md) · matrix [the row you add](capability-matrix.md) · roadmap [what is already planned](roadmap.md) · physics [Sources](sources/index.md), [Optical systems](optics.md), [Processes](processes/index.md)

<!-- architecture-layers -> extending.md -->
<figure markdown="span">

<picture><source media="(max-width: 600px)" srcset="assets/images/diagrams/architecture-layers-narrow-light.svg"><img class="huv-no-zoom" src="assets/images/diagrams/architecture-layers-light.svg#gh-light-mode-only" alt="Notebooks call the Python package, which reaches the physics crate through the PyO3 bindings; the command line and the desktop app link it directly. The crate lists its modules in five rows (imaging, optics and materials, sources, processes, optimization and research) and its two traits."></picture>
<picture><source media="(max-width: 600px)" srcset="assets/images/diagrams/architecture-layers-narrow-dark.svg"><img class="huv-no-zoom" src="assets/images/diagrams/architecture-layers-dark.svg#gh-dark-mode-only" alt="Notebooks call the Python package, which reaches the physics crate through the PyO3 bindings; the command line and the desktop app link it directly. The crate lists its modules in five rows (imaging, optics and materials, sources, processes, optimization and research) and its two traits."></picture>

<figcaption><strong>One physics crate, thin adapters.</strong> Python and the notebooks go through the bindings, the CLI and the GUI link the core directly; nothing in a front end computes physics. <em>Schematic of the crate layout.</em></figcaption>
</figure>

## Touch points

Every extension touches the same four places. The table is the map of the three recipes below.

<!-- huv-table: stack -->

| To add | Files | Tests | Docs |
|---|---|---|---|
| [source family](#a-adding-a-source-family) | `core/src/source_models/<family>.rs` + `mod.rs`; `core/src/source.rs` (`SourceKind` variant, macro arm, label, `From`, re-export); `py/src/py_config.rs` + `python/highuvlith/_native.pyi`; `cli/src/config.rs` (keys, `type` arm); `examples/sim_<family>.toml` | unit tests in the model file; the round trips in `source.rs`; the CLI build test; `tests/python/test_sources_physics.py`; `test_stub_drift.py` | `docs/sources/<family>.md` + nav + hub row; the matrix row; the page's Status line |
| [optical system](#b-adding-an-optical-system) | `core/src/optics/<name>.rs` + `optics/mod.rs`; `cli/src/config.rs` (`type` arm in `to_optics()`); `py/src/py_config.rs` (`PyOpticsInner` variant, factory) + `_native.pyi` | pupil, defocus and `clone_box` unit tests; `tests/imaging_optics_presets.rs`, `tests/imaging_validation.rs` | [Optical systems](optics.md) glance table; the matrix row |
| [process module](#c-adding-a-process-module) | `core/src/<name>.rs` + `lib.rs`; `crates/highuvlith-py` wrapper + `api.py` convenience + `_native.pyi`; optionally a `[deep] mode` or subcommand under `cli/src/commands/` + an example config | at least one closed-form analytical test; Python integration tests under `tests/python/` | `docs/processes/<page>.md` with its Status line; the matrix row |

*Paths abbreviate `crates/highuvlith-core` as `core`, `crates/highuvlith-py` as `py` and `crates/highuvlith-cli` as `cli`.*

The honesty rules apply in the same pull request as the code:

- the module header carries a `//! # Key equations` block and a `//! # Model status` section that names every approximation where it matters;
- the [capability matrix](./capability-matrix.md) gets the new or updated row, at one of its four grades;
- the capability's docs page carries a matching `**Status:**` line.

## (a) Adding a source family

The pipeline consumes a source only through the `LithographySource` trait, so a new family never touches imaging or resist code. A new preset of an existing family, such as another excimer line or another undulator, is only a constructor with its factory, TOML example and tests. A new family follows the steps below.

The fourteen existing families are the templates. `VuvSource` (Hg g/h/i lamp lines, KrF, ArF, F₂ and the hypothetical Ar₂ preset) and LPA-FEL are in [source.rs](../crates/highuvlith-core/src/source.rs). LPP, synchrotron, HHG, XFEL, inverse Compton, SSMB, entangled NOON, X-ray tube, DPP, soft-X-ray laser, betatron and Smith–Purcell are in [source_models/](../crates/highuvlith-core/src/source_models).

### Core crate

1. **Create the model file**, `source_models/<family>.rs`, and add `pub mod <family>;` to [source_models/mod.rs](../crates/highuvlith-core/src/source_models/mod.rs) in alphabetical order. Physics that more than one family could use (resonance conditions, flux formulas, FEL gain, Thomson yield) belongs in [source_models/physics.rs](../crates/highuvlith-core/src/source_models/physics.rs). That file also holds the CODATA constants; never retype a constant.
2. **Write the struct and its presets.**
    - Derive `Debug, Clone, Serialize, Deserialize`.
    - Include `spectral_samples: usize` and `illumination: IlluminationShape`. Both are mandatory, because `SourceKind` reads them directly.
    - Document every field as `live` (enters a computation), `stored (inert)` or `planned`. Mark a field added after the first release `#[serde(default)]`, so old TOML and JSON still parse.
    - Add a public `validate(&self) -> error::Result<()>`, built from the crate helpers `validate_positive(name, value)` and `validate_sigma(sigma)`.
    - Let preset constructors return `Result<Self>` and document where every number comes from: a reference machine, a projection or an assumption.
3. **Implement the trait**: the four required methods, and only those defaulted ones the model genuinely tracks ([the trait methods](#the-trait-methods)).
4. **Report derived quantities.** `derived_quantities()` returns a list built with `DerivedQuantity::new(name, value, unit, note)`: a snake_case name, a unit such as `"W"` or `"-"`, and one line of provenance or caveat such as `"1D FEL theory; ignores emittance"`. Report the gap to a reference requirement where it is meaningful, e.g. the ratio to 250 W at IF for EUV sources.
5. **Wire `SourceKind`** in [source.rs](../crates/highuvlith-core/src/source.rs):
    - the enum variant, whose snake_case name is the serde `type` tag;
    - one arm in the `for_each_source!` macro, through which every dispatched method picks the family up;
    - one arm in `kind_label()`, returning the same tag;
    - an `impl From<YourSource> for SourceKind`;
    - a `pub use` of the struct, so downstream code keeps the flat `source::*` namespace.

Derived quantities are informational: the imaging pipeline never reads them. `highuvlith simulate` prints them and writes them to its JSON, Python exposes `SourceConfig.derived_quantities()` and `derived_quantity(name)`, and the GUI tabulates them.

### The trait methods

Four methods are required. The helpers are in [source.rs](../crates/highuvlith-core/src/source.rs); reuse them instead of re-deriving them.

<!-- huv-table: stack -->

| Required method | How to fill it |
|---|---|
| `wavelength_nm` | derived where the physics fixes it, else a set-point (below) |
| `bandwidth_pm` | the line's width, from the struct or derived |
| `intensity_at` | `evaluate_illumination(&self.illumination, fx, fy)`: conventional, annular, dipole, quadrupole and the graded `CoherentGaussian` |
| `spectral_weights` | `evaluate_spectral_weights(λ, Δλ_pm, n, &shape)` for a single line, with weights that sum to 1 (`SpectralShape::SincSquared` is the undulator line); `evaluate_multiline_weights` for a comb |

Where the physics fixes the wavelength, derive it from machine parameters instead of storing a free set-point: the undulator resonance of a synchrotron, Compton kinematics, Smith–Purcell dispersion, a fixed atomic lasing line. Store a set-point only when the real machine is tunable, as an XFEL is by its gap.

Image a comb with `compute_multiwavelength`, which rebuilds the kernels per line; `compute_polychromatic` is only valid for Δλ/λ ≪ 1. For a high-coherence source, `sigma_from_coherence(ζ, σ_core)` gives the pupil fill, `IlluminationShape::CoherentGaussian`.

The other methods have defaults. Override only what the model genuinely tracks:

<!-- huv-table: stack -->

| Defaulted method | What it means |
|---|---|
| `pulse_energy_j`, `rep_rate_hz`, `pulse_duration_s` | the pulse, for a pulsed source |
| `average_power_w` | usable power delivered into the illuminator, in-band at intermediate focus for plasma sources; the input of `source_models::throughput` |
| `transverse_coherence` | fraction of the power in the dominant transverse coherent mode, 0 to 1; 0 means unknown or fully incoherent |
| `shot_to_shot_rms` | pulse-energy jitter; feeds the Gamma dose jitter of `StochasticParams::from_source` and `from_source_multi_pulse` |
| `photon_density_per_mj_cm2` | needed when the trait wavelength is a spectral mean; the X-ray tube uses the mean photon energy |

`SourceKind` forwards every trait method, defaulted ones included; `test_source_kind_forwards_every_trait_method` pins that. If you add a new defaulted method to the trait, add its arm to `impl LithographySource for SourceKind` as well. Python, the CLI and the GUI all go through it, and without the arm they bypass a family's override.

### Bindings, CLI and example

1. **Python factory.** Add a `#[staticmethod]` factory to `PySourceConfig` in [py_config.rs](../crates/highuvlith-py/src/py_config.rs). It parses and validates its arguments, builds the core struct, maps errors with `src_value_error` and `src_core_error`, and wraps the result in `SourceKind::<Variant>`. Then add the stub to [_native.pyi](../python/highuvlith/_native.pyi); `tests/python/test_stub_drift.py` fails CI if a native member is missing from it.
2. **CLI.** Three additions in [config.rs](../crates/highuvlith-cli/src/config.rs):
    - the family's keys in `SourceConfig`, all `Option<T>`. The struct is `#[serde(default)]` and does not reject unknown keys, so a test must prove that each key reaches the source;
    - a `type = "<tag>"` arm in `SimConfig::to_source()`. If the wavelength is derived, it rejects an explicit `wavelength_nm` that disagrees by more than 5 %, as the `"synchrotron"` arm does;
    - the tag in the `unknown source type` message.
3. **Example config.** Write `examples/sim_<family>.toml` after the model of [sim_lpp_sn.toml](../examples/sim_lpp_sn.toml) and list it in [examples/README.md](../examples/README.md). `crates/highuvlith-cli/tests/examples.rs` runs every example, and its test `every_example_is_covered` fails when one is not listed.

`SimConfig::validate()` calls `to_source()`, so family checks run before any simulation work. A family that can feed LIGA (`XraySpectrum`) is wired in [commands/deep.rs](../crates/highuvlith-cli/src/commands/deep.rs).

### Tests

Compute fixture numbers independently of the implementation, by hand or with a short NumPy, SciPy or mpmath script; never copy them from the code's own output.

- **In the new file:** every formula against its fixture, limits and scaling laws (e.g. "doubling γ quarters λ"), spectral weights that sum to 1, and `validate()` rejecting bad input.
- **In `source.rs`:** the family in the TOML round trip and the derived-quantity checks, `test_new_source_families_toml_roundtrip` and `test_every_family_reports_derived_quantities`. The compact laboratory families use `test_lab_compact_families_toml_roundtrip`.
- **In the CLI's `config.rs`:** the tag in `test_all_source_types_build_with_family_defaults`, and a test for each family-specific TOML key.
- **In Python:** a test like those of `tests/python/test_sources_physics.py`.

### Docs

Write `docs/sources/<family>.md` with the sections of its neighbours, in their order: Status line, lead, the mechanism and engine figures, Key equations, Real machines, What the model does (with its coverage table), Derived quantities, Use it in Python, TOML keys, Validation, See also and References. Then add a nav entry under Simulator → Sources in `mkdocs.yml`, a row in [Sources](./sources/index.md) and the capability-matrix row.

Cite only references you are certain of. Otherwise describe a formula's provenance generically, e.g. "standard 1D FEL theory".

### Skeleton

This is the smallest model file, for a hypothetical `example` family; it shows which pieces are shared and which are yours. Every helper, type and trait method it uses was checked against `source.rs` and `source_models/physics.rs` on 2026-10-10. CI does not compile the snippet, so re-check it when the trait changes.

<details markdown="1">
<summary>The skeleton — source_models/example.rs, 105 lines</summary>

```rust
// crates/highuvlith-core/src/source_models/example.rs
//! Example source (hypothetical): one-paragraph physics summary.
//!
//! # Key equations
//!
//! ```text
//!   P_avg = E_pulse · f_rep
//! ```
//!
//! # Model status
//!
//! 🔶 Simplified: <every approximation, stated where it matters>.

use serde::{Deserialize, Serialize};

use super::physics;
use crate::source::{
    evaluate_illumination, evaluate_spectral_weights, validate_positive, validate_sigma,
    DerivedQuantity, IlluminationShape, LithographySource, SpectralShape,
};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExampleSource {
    /// Center wavelength in nm (live: pupil scaling, photon energy).
    pub wavelength_nm: f64,
    /// Line FWHM in pm (live: spectral weights).
    pub bandwidth_pm: f64,
    /// Pulse energy in J (live: average power, throughput).
    pub pulse_energy_j: f64,
    /// Repetition rate in Hz (live: average power, throughput).
    pub rep_rate_hz: f64,
    /// Relative rms pulse-energy jitter (live: stochastic dose jitter).
    #[serde(default)]
    pub shot_to_shot_rms: f64,
    /// Spectral samples (required field: read by `SourceKind`).
    pub spectral_samples: usize,
    pub spectral_shape: SpectralShape,
    /// Pupil fill (required field: read by `SourceKind`).
    pub illumination: IlluminationShape,
}

impl ExampleSource {
    /// Reference-machine preset; document the provenance of every number.
    pub fn reference(sigma: f64) -> crate::error::Result<Self> {
        validate_sigma(sigma)?;
        let source = Self {
            wavelength_nm: 13.5,
            bandwidth_pm: 50.0,
            pulse_energy_j: 1e-3,
            rep_rate_hz: 1e4,
            shot_to_shot_rms: 0.02,
            spectral_samples: 5,
            spectral_shape: SpectralShape::Gaussian,
            illumination: IlluminationShape::Conventional { sigma },
        };
        source.validate()?;
        Ok(source)
    }

    pub fn validate(&self) -> crate::error::Result<()> {
        validate_positive("wavelength_nm", self.wavelength_nm)?;
        validate_positive("bandwidth_pm", self.bandwidth_pm)?;
        validate_positive("pulse_energy_j", self.pulse_energy_j)?;
        validate_positive("rep_rate_hz", self.rep_rate_hz)?;
        Ok(())
    }
}

impl LithographySource for ExampleSource {
    fn wavelength_nm(&self) -> f64 {
        self.wavelength_nm
    }
    fn bandwidth_pm(&self) -> f64 {
        self.bandwidth_pm
    }
    fn intensity_at(&self, fx: f64, fy: f64) -> f64 {
        evaluate_illumination(&self.illumination, fx, fy)
    }
    fn spectral_weights(&self) -> Vec<(f64, f64)> {
        evaluate_spectral_weights(
            self.wavelength_nm,
            self.bandwidth_pm,
            self.spectral_samples,
            &self.spectral_shape,
        )
    }
    // Override only what the model genuinely tracks.
    fn pulse_energy_j(&self) -> Option<f64> {
        Some(self.pulse_energy_j)
    }
    fn rep_rate_hz(&self) -> Option<f64> {
        Some(self.rep_rate_hz)
    }
    fn shot_to_shot_rms(&self) -> f64 {
        self.shot_to_shot_rms
    }
    fn derived_quantities(&self) -> Vec<DerivedQuantity> {
        vec![DerivedQuantity::new(
            "photon_energy",
            physics::HC_EV_NM / self.wavelength_nm,
            "eV",
            "hc / lambda",
        )]
    }
}
```

Then the wiring in [source.rs](../crates/highuvlith-core/src/source.rs):

- the variant `Example(ExampleSource)`;
- the macro arm `SourceKind::Example($s) => $body`;
- the label arm `SourceKind::Example(_) => "example"`;
- `impl From<ExampleSource> for SourceKind`;
- the `pub use` re-export.

</details>

## (b) Adding an optical system

### Core crate

1. **Create the file**, `optics/<name>.rs`, and declare it with `pub mod <name>;` in [optics/mod.rs](../crates/highuvlith-core/src/optics/mod.rs).
2. **Write a fallible constructor.** It returns `error::Result` and checks what the optic allows: the NA range, the obscuration ratio, zone widths.
3. **Implement `OpticalSystem`.** Required are `pupil_function`, `na`, `reduction`, `flare_fraction` and `clone_box`. The last is usually `Box::new(self.clone())`; the engine keeps its own boxed copy to rebuild kernels at new focus planes and wavelengths.

### The pupil contract

The engine relies on these conventions; [Optical systems](optics.md#the-trait-contract) states the same contract from the reader's side.

- **Coordinates** are normalized to `cutoff_frequency(λ)`, and the pupil is zero outside its support, any central obscuration included.
- **Magnitude and phase.** The magnitude is the amplitude transmission and apodization; the phase is aberrations plus defocus.
- **No chromatic focus shift** at wavelength λ. Override `chromatic_defocus(Δλ_pm)` instead; the engine adds it in `compute_polychromatic` and `compute_multiwavelength`.
- **The cutoff** is NA/λ. Override `cutoff_frequency` and `rayleigh_resolution` when it is not: the zone plate's 1/(2Δr<sub>N</sub>) does not depend on λ.
- **Another image medium** than vacuum or air means overriding `immersion_index()` and applying that index in your own defocus phase. The engine does not modify the pupil, but it rejects `na() ≥ immersion_index()` and uses the index for vector imaging.

Evaluate defocus with the shared helpers, the first for vacuum with `sin_theta` = NA·ρ, the second for an image-space medium of index `medium_index`. Carry a `#[serde(default)] pub paraxial_defocus: bool` field for the paraxial option, as the in-tree optics do.

```text
optics::defocus_phase(defocus_nm, sin_theta, wavelength_nm, paraxial)
optics::defocus_phase_in_medium(defocus_nm, na_rho, medium_index,
                                wavelength_nm, paraxial)
```

Vector imaging comes for free. The optic supplies only the scalar pupil, and with `ImagingModel::Vector` the engine calls `optics::vector::field_columns` for every non-zero value of it, with `na_eff = cutoff_frequency(λ)·λ`. The TE/TM decomposition, the radiometric factor and the film entrance live in [optics/vector.rs](../crates/highuvlith-core/src/optics/vector.rs). The engine copies `reduction()` into `VectorSettings::reduction` and requires `VectorSettings::image_index` to equal `immersion_index()` (inheriting it when left at 1), so both must be physically right ([vector imaging](./vector-imaging.md)).

### Bindings and CLI

1. **CLI.** Add a `type = "<name>"` arm to `SimConfig::to_optics()` in [config.rs](../crates/highuvlith-cli/src/config.rs), beside `refractive` (with its optional `immersion_index`), `euv_projection`, `schwarzschild` and `zone_plate`. The CLI already carries optics as `Box<dyn OpticalSystem>`.
2. **Python.** `PyOpticsConfig` wraps the enum `PyOpticsInner` ([py_config.rs](../crates/highuvlith-py/src/py_config.rs)). Add a variant, its arms in `as_dyn()` and `kind_label()`, a `#[staticmethod]` factory like `immersion()` or `zone_plate()`, and the `_native.pyi` stub.

### Tests

- The pupil is zero beyond the cutoff and inside any obscuration, and has zero phase on axis in focus.
- The defocus phase equals the shared helper's (see `test_defocus_matches_shared_formula` in the Schwarzschild module), and `paraxial_defocus` has its serde default.
- `clone_box` preserves the pupil.
- One analytical anchor is specific to the system, like the zone plate's `test_cutoff_is_wavelength_independent`.
- For checks at the level of an image, mirror [tests/imaging_optics_presets.rs](../crates/highuvlith-core/tests/imaging_optics_presets.rs) (resolution gain of immersion and High-NA optics, defocus in the medium, dark field behind an obscuration) and the defocus-symmetry and SOCS-against-Abbe tests in [tests/imaging_validation.rs](../crates/highuvlith-core/tests/imaging_validation.rs).

### Docs

Add a row to the first table of [Optical systems](optics.md) and to the capability matrix, both with the grade and the stated approximations. The [GUI's optics panel](gui.md#optics) lists kinds by hand, so add the kind there if the GUI should offer it.

## (c) Adding a process module

Each process module is a single file at the crate root: [volumetric.rs](../crates/highuvlith-core/src/volumetric.rs), [deep_xray.rs](../crates/highuvlith-core/src/deep_xray.rs), [grayscale.rs](../crates/highuvlith-core/src/grayscale.rs), [interference.rs](../crates/highuvlith-core/src/interference.rs), [talbot.rs](../crates/highuvlith-core/src/talbot.rs) and [ghost.rs](../crates/highuvlith-core/src/ghost.rs).

### Core crate

1. **Write the module header first**: a one-paragraph physics summary, `# Key equations`, and `# Model status` naming every approximation at the site where it matters. The docs pages and the capability matrix quote these headers.
2. **Create the file**, `<name>.rs`, and register `pub mod <name>;` in [lib.rs](../crates/highuvlith-core/src/lib.rs) in alphabetical order.
3. **Take the pipeline's output where the module needs it:**

<!-- huv-table: stack -->

| The module needs | It takes | And calls |
|---|---|---|
| lateral images | `&AerialImageEngine` | `compute()`, or `compute_from_transmittance()` for a continuous-transmittance mask, as grayscale does |
| several planes of one mask | `&AerialImageEngine` | `compute_through_focus()`: the spectrum is computed once and the planes run in parallel, as in `process.rs` and `volumetric.rs` |
| exact z-resolved standing waves | `&FilmStack` | `intensity_profile()`; not the older `standing_wave()`, an approximation kept because MNSL depends on its numbers |

A 3D module emits `Grid3D<f64>` photo-active-compound volumes, as `interference.rs` and `talbot.rs` do, so that its output feeds the bake and development tiers of `volumetric.rs`: `apply_peb`, `develop_depth_map`, `develop_fast_marching` and `develop_level_set`.

A process that is not projection imaging at all bypasses the engine explicitly and says so in its header. That is what `deep_xray.rs` does for LIGA shadow printing, `talbot.rs` for free-space grating self-imaging, and `ghost.rs` for the ghost image and counted electrons of its theoretical heralded writer.

### Bindings and CLI

1. **Python.** Wrap the entry points in [crates/highuvlith-py](../crates/highuvlith-py) as a free function or a result class, and release the GIL around long computations (`py.allow_threads`). Add a convenience wrapper in `python/highuvlith/api.py` if useful, and update `_native.pyi`.
2. **CLI.** If the module warrants it, add a `[deep] mode` or a subcommand under [highuvlith-cli/src/commands/](../crates/highuvlith-cli/src/commands), with TOML keys validated before any work runs and an example config in `examples/`.

### Tests

Analytical tests are mandatory: every existing process module pins at least one closed form. Match that bar.

<details markdown="1">
<summary>The bar — 14 tests that pin a closed form today</summary>

<!-- huv-table: stack -->

| Module | Closed form | Test |
|---|---|---|
| `volumetric` | Beer–Lambert exposure | `test_closed_form_beer_lambert_exposure` |
| `volumetric` | the 2D coupling scalar | `test_z_mean_matches_effective_coupling` |
| `volumetric` | an exact planar level-set front | `test_level_set_uniform_rate_planar_front_is_exact` |
| `resist` | the CAR reaction without diffusion | `test_car_no_quencher_no_diffusion_exact_exponential` |
| `deep_xray` | monochromatic exponential depth dose | `test_monochromatic_depth_dose_exponential` |
| `deep_xray` | the Fresnel knife edge | `test_knife_edge_intensity_fixtures` |
| `grayscale` | the contrast curve | `test_gamma_fixture` |
| `grayscale` | the contrast curve and its inverse | `test_contrast_curve_round_trip` |
| `interference` | the two-beam fringe period, independent of the resist index | `test_two_beam_period_and_index_invariance` |
| `talbot` | the Talbot length | `test_talbot_length_fixtures_and_limits` |
| `talbot` | the DTL half-period image | `test_dtl_image_has_half_period_and_closed_form` |
| `ghost` | the ghost image of a line/space design | `test_ghost_image_of_line_space_matches_closed_form` |
| `ghost` | the dose-noise ratio after the resist blur | `test_noise_variance_ratio_fixtures_and_limits` |
| `ghost` | the Monte Carlo that reproduces that ratio | `test_counted_exposure_suppresses_noise_as_predicted` |

</details>

### Docs

Write a page under `docs/processes/` with the sections of its neighbours: Status line, lead, the mechanism and engine figures with the table "What is modelled", How it works, Process regime, What the code provides (with its coverage table), Use it in Python (a verified example), CLI and TOML, Limits, Validation and References. Then add its nav entry, a row in [Processes](processes/index.md) and the capability-matrix row.

## Testing conventions

<!-- huv-table: stack -->

| Tier | Location | What it pins |
|------|----------|--------------|
| Unit tests | inline `#[cfg(test)]` in each module | Constructors reject bad input; invariants (weights sum to 1, bounds, symmetry); fixtures computed independently of the code |
| Analytical validation | [analytical_validation.rs](../crates/highuvlith-core/tests/analytical_validation.rs) | Fresnel reflectance, Brewster angle, quarter-wave AR, defocus symmetry, energy conservation, coherent three-beam image |
| Imaging validation | [imaging_validation.rs](../crates/highuvlith-core/tests/imaging_validation.rs) | SOCS against an independent Abbe sum, resolution limits, depth of focus, per-λ imaging, determinism |
| Vector physics | [vector_pupil.rs](../crates/highuvlith-core/tests/vector_pupil.rs), [vector_imaging.rs](../crates/highuvlith-core/tests/vector_imaging.rs) | Two-beam TE/TM closed forms, obliquity energy statement, film entrance, engine-level vector contrast |
| Property-based | [proptest_physics.rs](../crates/highuvlith-core/tests/proptest_physics.rs) | Reflectance ∈ [0, 1] over random stacks, monotonicity |
| Python integration | [tests/python/](../tests/python) | Binding round trips, API wrappers, error mapping (`conftest.py` fixtures) |
| Stub drift guard | [test_stub_drift.py](../tests/python/test_stub_drift.py) | `_native.pyi` lists every member of the compiled extension |
| Docs examples | [test_site_examples.py](../tests/docs/test_site_examples.py) | every `<!-- verify-example -->` block on the site and in the README runs and its recorded output matches |

*The Rust files are in `crates/highuvlith-core/tests/`.*

Keep tests fast: small grids, a Rust test well under ~3 s in a debug build, a Python test under ~5 s. Run these before a pull request; CI runs the same:

```bash
cargo fmt --check
cargo clippy --workspace --exclude highuvlith-gui -- -D warnings
cargo test --workspace --exclude highuvlith-gui
cargo check -p highuvlith-gui
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --exclude highuvlith-gui
maturin develop && pytest tests/python
ruff check python/
mypy python/highuvlith/ --ignore-missing-imports
```

Never weaken a regression test that encodes a past bug, such as `test_default_photon_density_matches_source_trait`, which pins a 1000× photon-density slip. If you must touch one, add a comment that explains the history.

## Documentation conventions

### Status, coverage and honesty

Every technical page starts with a Status line:

```text
**Status:** <badge> <Name> — <one sentence that says why> · [matrix](<matrix row>)
```

CI looks for it on every page except index pages, the capability matrix, the narrative sections (history, nodes, future, playground) and site plumbing.

- **Model coverage.** Source and process pages tag each struct field as `live` (enters a computation), `stored (inert)` or `planned`.
- **One pull request.** A capability change updates the module header's `# Model status`, the [capability matrix](./capability-matrix.md) row and the page's Status line together. A [roadmap](./roadmap.md) item that lands is deleted in the same pull request ([how a capability changes grade](#how-a-capability-changes-grade)).
- **Honesty.** Never describe a 🗺️ planned capability as if it runs, and never cite a reference you have not verified.

### Examples

Every ```` ```python ```` fence on a docs page or in the README carries `<!-- verify-example -->` on the line above, or `<!-- example-skip: reason -->`. `tests/docs/test_site_examples.py` runs each block in a fresh interpreter and compares the recorded output that follows it: `???+ success "Output"` on docs pages, a bare text fence in the README. Record outputs with `--update-outputs`, never by hand.

### Figures

Every image under `docs/assets/images/` is written by a script under `docs/figures/` and registered as a `FigureSpec` or `AssetSpec` with its `alt`, its caption and the pages that embed it.

- **Caption.** A bold lead sentence, at most three sentences, and a trailer `<em>Model: <capability> <glyph> …</em>` whose grades are the matrix rows'. The check fails on a glyph that differs from the row.
- **Light and dark.** A pair uses the `#gh-light-mode-only` / `#gh-dark-mode-only` idiom.
- **Animation.** Animated SVGs have two layers (`.anim` and `.still`) with a designed still and an in-file `prefers-reduced-motion` rule; raster animations are APNG with a still.

[Changing a figure](#changing-a-figure) gives the commands.

### Formulas

GitHub strips Markdown backslash escapes inside `$…$` and `$$…$$` before typesetting, so a formula must avoid them to render there and on the site:

- Write display math in a ```` ```math ```` fence.
- Keep inline `$…$` free of a backslash followed by punctuation: a space instead of `\,`, `\;` or `\!`; `\lbrace` and `\rbrace` instead of `\{` and `\}`; `\Vert` instead of `\|`. Put the percent sign outside the math, never `\%`.
- Letter macros such as `\lambda`, `\frac`, `\sqrt` and `\mathrm` are fine.

`python scripts/check_docs_math.py docs/` reports violations; `--fix` converts `$$` blocks to math fences and `--fix-inline` applies the safe inline rewrites.

### Links, blocks and the build

- **Links.** Link other docs pages relatively (`./masks.md`, `../sources/lpp.md`) and code with repository-relative paths (`../crates/highuvlith-core/src/aerial.rs`). On the site, `docs/hooks/repo_links.py` rewrites links that leave `docs/` to GitHub URLs, but only when the target exists in the checkout, so a typo fails the strict build.
- **GitHub first.** Technical pages must stay readable on github.com, so no Material-only syntax carries a rule or caveat alone. A folded block is `<details markdown="1">` with a blank line after `</summary>`; mermaid is reserved for process loops and decision trees (`scripts/mermaid_allowlist.txt`).
- **Build strictly.** A new page also needs a nav entry in `mkdocs.yml`.

```bash
pip install -r docs/requirements-docs.txt
mkdocs build --strict  # or mkdocs serve while writing
```

### Changing a figure

A figure is changed in its spec, never in the image or on the page. Four steps, with the canonical first-image figure as the example:

1. **Find the spec from the file name.** Drop the `-light` or `-dark` suffix: `start-first-image-dark.png` is the spec `start-first-image`. This prints its kind, its group and the pages that embed it:

    ```bash
    python docs/figures/check_figures.py --list | grep start-first-image
    ```

    The group, `imaging`, names the script `docs/figures/sim/fig_imaging.py`. A schematic or narrative asset names the section script's folder instead (`diagrams`, `reference`, `history` …).

2. **Re-render only that figure.** Add `--redraw` to reuse the cached simulation when only style or caption changed:

    ```bash
    PYTHONPATH=python python docs/figures/sim/make_all.py --only start-first-image
    ```

    A schematic or narrative asset is re-rendered by its own script, for example `docs/figures/diagrams/make_pipeline_diagrams.py`.

3. **Check it, then look at it.** The check covers both registries: both variants exist within their size caps, every embed carries the registered caption, and every `Model:` glyph equals its matrix row. Then open both variants at display width, dark first.

    ```bash
    python docs/figures/sim/make_all.py --check
    ```

4. **Update the embeds.** If the alt or caption changed, this rewrites the embeds on exactly the pages you name:

    ```bash
    python docs/figures/sim/make_all.py --sync-embeds --pages <page> …
    ```

    A new page pastes the block that `--catalog --pages <page>` prints. Commit the generator and its outputs together.

The rules behind these steps (palette, sizes, animation and loop policy) are in the [figure README](figures/README.md); the [contributing guide](../CONTRIBUTING.md) has the dark-mode checks.

### Adding a playground explorer

An explorer is a closed-form formula that a reader drives in the browser: controls, readouts, a
plot with a data-table alternative and a few guided scenarios, on its own page under
[Playground](playground/index.md). It is a teaching toy, never the engine, and it is graded
🔶 Simplified under the matrix's Documentation site row; a pure data chart (the tool-data
explorer) carries no grade. One explorer is five files and two one-line registrations:

<!-- huv-table: stack -->

| File | What it holds |
|---|---|
| `docs/javascripts/explore/<name>.js` | pure physics functions, `init(root, link, kit)` and `meta` (title, scenarios), with its exports and its deep-link parameters documented at the top; plain ES5-style script, ≤ 36 KB, no build step |
| `docs/javascripts/tests/explore-<name>.test.mjs` | every number the page or a scenario note quotes, pinned against a value from elsewhere (a hand formula, a quadrature, the engine) |
| `docs/playground/<page>.md` | the explorer page: Status line, a short lead, fallback figure, placeholder `<div class="huv-calc" data-huv-calc="<name>">`, the rest of the introduction, What to try, The model, Verify, In the engine, What the toy leaves out |
| `docs/figures/playground/make_<name>_figure.py` + two SVGs | the no-JavaScript and print fallback, drawn from the same formulas, with asserts on the pinned values |
| an entry in the [index](playground/index.md) | the question the explorer answers, two scenarios to begin with, and a small drawing of its plot (`docs/figures/playground/make_marks.py`) |

Register the page in the `mkdocs.yml` nav and the name in `docs/javascripts/explore-loader.js`
(the redirect table for old `?calc=` links). The loader then fetches the script only on pages
that hold its placeholder, so there is no `extra_javascript` entry.

The honesty rules are the site's, applied to a toy:

- The Status line, the introduction and the figure caption each say "a teaching toy, not the Rust engine".
- Every number in prose or a scenario note is pinned by a test or printed by a verified example.
- "In the engine" runs the simulator on the same question and shows where the two differ.
- "What the toy leaves out" copies the engine's grades from the matrix rows instead of deriving them.

`docs/javascripts/tests/deeplinks.test.mjs` fails when a `?calc=` link anywhere in the docs names
an unknown explorer, a page that does not hold it, a missing scenario or a parameter the explorer
does not read. The kit's functions, the deep-link and scenario conventions, the accessibility
checklist and the test recipe are in the [builder's guide](javascripts/explore/README.md).

### How a capability changes grade

A grade moves in one pull request, around this loop (in words under [Reference → How a capability changes grade](reference/index.md#how-a-capability-changes-grade); CONTRIBUTING repeats the diagram):

```mermaid
flowchart LR
    code["Code + tests"] --> header["Module header"]
    header --> row["Matrix row"]
    row --> status["Page Status line"]
    status --> roadmap["Roadmap item deleted"]
    roadmap -. "one pull request" .-> code
```

Four places must agree before a grade changes: the module's `# Model status` header, the matrix row, the page's `**Status:**` line and the roadmap. CI checks the mechanical half:

- every technical page carries a Status line;
- every Python example runs and its printed output is compared;
- every figure caption's `Model:` clause resolves against a matrix row;
- the legend counts are regenerated from the matrix.

**Read next:** [Architecture](./architecture.md) · related: [Capability matrix](./capability-matrix.md) · [Roadmap](./roadmap.md) · [Contributing](../CONTRIBUTING.md)
