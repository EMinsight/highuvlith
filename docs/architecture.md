---
description: "Under the hood: the four-crate workspace, the factorized-TCC data flow of the imaging engine, what each step guarantees, and the validation layering — for contributors."
---

# Architecture

**Status:** ✅ Implemented — the code layout, the imaging data flow and the validation layering as they exist in the repository; the matrix grades each capability row by row · [matrix](capability-matrix.md#frontends-and-infrastructure)

<p class="huv-lead">highuvlith is a four-crate Cargo workspace with a Python package on top; all physics lives in highuvlith-core, and everything else is a thin adapter. This page shows where a computation lives, how one aerial image is assembled and which test tier pins which claim. Use it to find code and tests; read the simulation pipeline for the physics.</p>

<div class="huv-physics" markdown>

<figure markdown="span">

<picture><source media="(max-width: 600px)" srcset="assets/images/diagrams/architecture-layers-narrow-light.svg"><img class="huv-no-zoom" src="assets/images/diagrams/architecture-layers-light.svg#gh-light-mode-only" alt="Notebooks call the Python package, which reaches the physics crate through the PyO3 bindings; the command line and the desktop app link it directly. The crate lists its modules in five rows (imaging, optics and materials, sources, processes, optimization and research) and its two traits."></picture>
<picture><source media="(max-width: 600px)" srcset="assets/images/diagrams/architecture-layers-narrow-dark.svg"><img class="huv-no-zoom" src="assets/images/diagrams/architecture-layers-dark.svg#gh-dark-mode-only" alt="Notebooks call the Python package, which reaches the physics crate through the PyO3 bindings; the command line and the desktop app link it directly. The crate lists its modules in five rows (imaging, optics and materials, sources, processes, optimization and research) and its two traits."></picture>

<figcaption><strong>One physics crate, thin adapters.</strong> Python and the notebooks go through the bindings, the CLI and the GUI link the core directly; nothing in a front end computes physics. <em>Schematic of the crate layout.</em></figcaption>
</figure>

<!-- huv-table: stack -->

| Layer | Where | Grade | Details |
|---|---|---|---|
| Python bindings and package | `crates/highuvlith-py`, `python/highuvlith` | ✅ Implemented | [Python API](python-api.md) |
| CLI (TOML, strict keys) | `crates/highuvlith-cli` | ✅ Implemented | [CLI](cli.md) · [configuration](configuration.md) |
| Desktop GUI | `crates/highuvlith-gui` | ✅ Implemented | [GUI](gui.md) |
| Jupyter notebooks | `examples/notebooks/` | ✅ Implemented | six notebooks, run headlessly in CI |
| Physics engine | `crates/highuvlith-core` | graded per capability | [capability matrix](capability-matrix.md) |
| GPU compute backend | `compute/` (`ComputeBackend` trait, CPU only) | 🗺️ Planned | [roadmap](roadmap.md) |

**Same thing elsewhere:** Python `highuvlith.api` · CLI `highuvlith simulate | sweep | deep | optimize` · TOML `examples/*.toml` · GUI `cargo run --release -p highuvlith-gui` · physics → [Simulation pipeline](pipeline.md)

</div>

The imaging pipeline is generic over two traits: `LithographySource` for light sources and `OpticalSystem` for pupil functions. A new source family or optic slots in without touching the imaging code. [The extension traits](#the-extension-traits) are described at the end of this page.

## Boundaries

Each boundary below is stated once, on the page that owns it; this table only says where.

<!-- huv-table: stack -->

| Boundary | What holds | Owning page |
|---|---|---|
| Thin mask everywhere | The mask is a Kirchhoff thin complex transmittance; no mask-3D / EMF model ([mask.rs](../crates/highuvlith-core/src/mask.rs)) | [Masks](masks.md) |
| Vector imaging is opt-in | Scalar imaging is the default and exact up to the source discretization. `ImagingModel::Vector` switches to the vector pupil of [optics/vector.rs](../crates/highuvlith-core/src/optics/vector.rs) (Python `vector=VectorSettings(...)`, CLI `[imaging.vector]`); the engine sets `reduction` from the optic and requires `image_index` to equal its immersion index | [Vector imaging](vector-imaging.md) |
| Images are relative intensity by default | Every image is divided by the exact clear-field intensity `TCC(0,0)` of the same illumination, optics, wavelength and focus (`ImageNormalization::ClearField`); `Absolute` skips it; dark-field cases stay absolute and are flagged | [Normalization](pipeline.md#image-normalization-relative-intensity) |
| One image-space medium | The defocus phase is evaluated in the medium of `OpticalSystem::immersion_index()`: 1 dry, water through `ProjectionOptics::immersion`. The engine requires `NA < n`; focus inside the resist is not modelled | [Optical systems](optics.md#defocus-phase) |
| EUV projection optics are a wafer-side model | Isotropic circular pupil with optional obscuration (the 0.55-NA preset's 0.2·NA is assumed); anamorphic magnification and mask-3D not modelled; the multilayer response enters only through the opt-in multilayer pupil | [Optical systems](optics.md#euv-scanner-projection-optics) |
| Two polychromatic paths | `compute_multiwavelength` rebuilds the kernels at every spectral sample (exact); `compute_polychromatic` reuses the centre-λ kernels and only shifts focus (Δλ/λ ≪ 1) | [Spectral imaging](pipeline.md#spectral-imaging) |
| The simulation field is periodic | Periodic masks must be commensurate with the field (`GridConfig::commensurate`, `Mask::commensurate_grid`); Python warns, the CLI adjusts the pixel | [Masks](masks.md) |
| Memory guard, not a sample-count cap | `LithographyError::PupilSamplingTooDense` fires when the factor matrix `A` would exceed 1 GiB of complex entries | [SOCS](pipeline.md#socs-eigendecomposition) |
| Some processes bypass the engine | Where the physics does not project a mask: [deep_xray.rs](../crates/highuvlith-core/src/deep_xray.rs) (LIGA) is 1:1 shadow printing with scalar Fresnel diffraction; [talbot.rs](../crates/highuvlith-core/src/talbot.rs) propagates grating orders in free space; [interference.rs](../crates/highuvlith-core/src/interference.rs) superposes explicit plane waves; [ghost.rs](../crates/highuvlith-core/src/ghost.rs) (theoretical) forms an incoherent ghost image of the mask and counts electrons, with no pupil, no TCC and no hand-off to the bake or development tiers | [Processes](processes/index.md) |
| Python boundary | Every compute call releases the GIL; large result arrays are zero-copy read-only NumPy views (`.copy()` to write), small accessors are copies | [Python API](python-api.md) |

## Workspace crates

<!-- huv-table: stack -->

| Crate | Role | Key contents |
|-------|------|--------------|
| [`highuvlith-core`](../crates/highuvlith-core) | Physics engine | **Imaging:** Hopkins imaging with a factorized TCC (scalar or vector, relative or absolute intensity), exact thin-mask spectra, 4 optical systems, 14 source families plus a throughput model.<br>**Process:** thin-film TMM, Dill/Mack and CAR resist models, volumetric exposure with fast-marching and level-set development, LIGA, grayscale, interference, Talbot, heralded ghost lithography (theoretical).<br>**Around them:** OPC, SRAF, ILT, multiple patterning, research modules, materials data (Henke/CXRO, NIST) |
| [`highuvlith-py`](../crates/highuvlith-py) | PyO3 bindings | The `highuvlith._native` extension module: config classes, `SimulationEngine`, `BatchSimulator`, result classes, and the deep-layer, heralded-ghost, X-ray, vector and optimization functions. The Python package lives in [`python/highuvlith/`](../python/highuvlith) |
| [`highuvlith-cli`](../crates/highuvlith-cli) | Command line (clap) | Five commands driven by TOML files, `simulate`, `sweep`, `deep`, `optimize` and `throughput`, plus the `sources` and `materials` queries ([CLI](cli.md), [configuration](configuration.md)) |
| [`highuvlith-gui`](../crates/highuvlith-gui) | Desktop app (egui) | All 14 source families with badges and derived quantities, optics and imaging settings, a dose-aware process window, a volume viewer and PNG export, computed on a background thread. Its automatic optics are refractive at 110 nm and above and EUV projection optics below ([GUI](gui.md)) |

The core has two Cargo features, both on by default: `parallel` (Rayon) and `image-export` (PNG and TIFF via `image`). CI also builds and tests the serial, export-free configuration:

```bash
cargo test -p highuvlith-core --no-default-features
```

<details markdown="1">
<summary>Module tree — the crates and their main modules</summary>

```text
highuvlith/
  Cargo.toml                       # workspace: 4 crates
  pyproject.toml                   # maturin build of highuvlith._native + Python
                                   # package metadata
  mkdocs.yml                       # documentation site (MkDocs Material)
  crates/
    highuvlith-core/               # Rust physics engine
      src/
        lib.rs                     # crate root: module list, conventions, doc example
        aerial.rs                  # Hopkins imaging: adaptive source sampling, TCC =
                                   # A·Aᴴ, SOCS kernels cached per (focus, λ), scalar or
                                   # vector columns, clear-field normalization, exact
                                   # per-λ imaging
        source.rs                  # LithographySource trait, DerivedQuantity, pupil and
                                   # spectral shapes, VuvSource (Hg g/h/i, KrF, ArF, F2,
                                   # Ar2 presets), LpaFelSource, SourceKind +
                                   # for_each_source!
        source_models/
          physics.rs               # shared machine-parameter physics (CODATA constants,
                                   # undulator harmonics, Kim flux, BM flux, 1D/Ming-Xie
                                   # FEL, Thomson yield, HHG ionization ...) + fixtures
          throughput.rs            # dose-limited wafers/hour from average_power_w()
          lpp.rs                   # Sn / Gd / Tb laser-produced plasma, power at IF
          synchrotron.rs           # undulator (sinc² line, flux, coherence) and bending
                                   # magnet; wavelength derived from the machine
          hhg.rs                   # high-harmonic generation: cutoff law, comb,
                                   # efficiency
          xfel.rs                  # SASE / self-seeded FEL, Pierce ρ derived from
                                   # machine
          ics.rs                   # inverse Compton: kinematics, derived photon yield
          ssmb.rs                  # steady-state microbunching, coherent power derived
          entangled.rs             # NOON-state source (theoretical), ETPA exposure time
          xray_tube.rs             # Kramers continuum + lines, Be window, absolute flux
          dpp.rs                   # discharge-produced plasma (Xe / Sn) to IF
          sxrl.rs                  # plasma soft-X-ray lasers (fixed lasing lines)
          betatron.rs              # laser-wakefield betatron X-rays
          smith_purcell.rs         # Smith–Purcell free-electron grating
        optics/
          mod.rs                   # OpticalSystem trait, defocus_phase(_in_medium),
                                   # refractive ProjectionOptics (dry or immersion;
                                   # Zernike, apodization, chromatic defocus)
          euv.rs                   # EUV projection optics: NA 0.33 / 0.55, central
                                   # obscuration (isotropic wafer-side pupil)
          multilayer_pupil.rs      # opt-in angle-dependent multilayer amplitude/phase
                                   # across a mirror pupil (user angle maps)
          vector.rs                # vector pupil: TE/TM per order, radiometric factor,
                                   # image-medium index, film-entrance Fresnel
          zone_plate.rs            # Fresnel zone plate (cutoff 1/(2Δr_N), chromatic)
          schwarzschild.rs         # two-mirror reflective objective (annular pupil,
                                   # constant reflectivity or multilayer pupil)
        mask.rs                    # thin mask: exact analytic spectrum, periodic
                                   # LineSpace / RectArray, commensurability,
                                   # antialiased raster
        types.rs                   # GridConfig (+ commensurate), Grid2D, Grid3D,
                                   # Polarization
        error.rs                   # LithographyError (incl. PupilSamplingTooDense)
        metrics.rs                 # sub-pixel CD / ILS / NILS / MEEF, tone-aware
                                   # periodic
        process.rs                 # dose-aware process window: FEM, Bossung, ED window,
                                   # EL-vs-DOF, batch_defocus
        thinfilm.rs                # transfer-matrix stack: R, T, r, t at any angle,
                                   # exact in-film intensity S(z)
        resist.rs                  # Dill exposure, Mack / threshold develop
                                   # (depth-averaged 2D); exact anisotropic PEB
                                   # diffusion, CAR bake
        volumetric.rs              # z-resolved exposure I_aer × S(z), split-step
                                   # bleaching, 3D PEB (Gaussian or CAR), development by
                                   # threshold, fast marching or level set (surface
                                   # inhibition, ageing)
        deep_xray.rs               # LIGA: spectral depth dose (μ, μ_en), absolute
                                   # exposure time, Fresnel proximity diffraction
        grayscale.rs               # contrast-curve 2.5D height maps, mask synthesis
        interference.rs            # multi-beam interference lattices, two-photon voxels
        talbot.rs                  # Talbot / DTL / ATL self-imaging, two-grating EUV-IL
        ghost.rs                   # heralded electron–photon ghost lithography:
                                   # witness, ghost image, counted dose (theoretical;
                                   # bypasses the engine)
        stochastic.rs              # Poisson shot noise, Gamma dose jitter, LER/LWR
                                   # Monte Carlo
        opc.rs                     # rule, uniform model-based and fragment model-based
                                   # OPC; exact-imaging helpers shared with ILT / SRAF
        sraf.rs                    # rule-based SRAF placement, model print check, DOF
                                   # study
        ilt.rs                     # pixel ILT with the exact adjoint gradient through
                                   # SOCS
        double_patterning.rs       # LELE through the engine, geometric SADP / SAQP
        dsa.rs                     # analytic block-copolymer morphologies (not SCFT)
        ptychography.rs            # ePIE object + probe reconstruction
        quantum.rs                 # classical N-photon absorption vs ideal NOON fringes
                                   # and the λ/N limit (theoretical)
        mnsl.rs                    # moiré nanosphere (MNSL) emission-pattern model
        materials/
          database.rs              # n + ik by name and λ: Sellmeier crystals, tabulated
                                   # VUV, Henke-derived EUV/BEUV, "henke:<formula>"
          dispersion.rs            # Sellmeier model
          henke.rs                 # CXRO f1/f2 → δ, β, n for any formula and density
          henke_data/              # 24 embedded CXRO .nff tables
          attenuation.rs           # NIST μ/ρ and μ_en/ρ + Henke below 1 keV; compounds
          multilayer.rs            # EUV/BEUV Bragg mirrors (Parratt + Névot–Croce, s/p)
          diamond.rs               # diamond substrate and X-ray window
          energy.rs                # eV ↔ nm conversions
        math/
          fft2d.rs                 # cached, batched 2D FFT; pruned inverse rows
          linalg.rs                # ColMatrix, HermitianEigen, randomized eigensolver
          zernike.rs               # Fringe Zernike polynomials
          interpolation.rs         # bilinear interpolation
        compute/
          mod.rs                   # ComputeBackend trait (GPU seam, not yet consumed)
          cpu.rs                   # CpuBackend over Fft2D
          parallel.rs              # Rayon-or-serial map_range / fold_range / chunks
        io/image_export.rs         # PNG / TIFF export (feature image-export)
      tests/
        analytical_validation.rs   # closed forms: Fresnel, Brewster, AR, 3-beam image
        imaging_validation.rs      # SOCS ≡ independent Abbe sum, resolution, DOF,
                                   # determinism
        imaging_optics_presets.rs  # immersion, EUV presets, clear-field normalization,
                                   # multilayer pupil
        vector_pupil.rs            # vector pupil closed forms (TE/TM, obliquity, film)
        vector_imaging.rs          # engine-level vector imaging
        proptest_physics.rs        # property tests on thin-film reflectance
        test_mnsl.rs               # MNSL integration tests
      benches/aerial_benchmark.rs  # Criterion: engine creation, one image, focus sweep,
                                   # comb
    highuvlith-py/src/
      lib.rs                       # registers the _native module
      py_config.rs                 # SourceConfig factories, OpticsConfig, MaskConfig,
                                   # ResistConfig, FilmStackConfig, ProcessConfig,
                                   # GridConfig
      py_simulation.rs             # SimulationEngine
      py_results.rs                # AerialImageResult, ResistProfileResult
      py_sweep.rs                  # BatchSimulator, ProcessWindowResult
      py_volumetric.rs             # volumetric (level set, PEB), LIGA (simulate_liga),
                                   # grayscale, interference, quantum, Talbot, EUV-IL
      py_xray.rs                   # liga_edge_profile, MultilayerMirror,
                                   # xray_optical_constants
      py_vector.rs                 # VectorSettings + pupil-level vector helpers
      py_optim.rs                  # ILT, fragment OPC, SRAF, SADP / SAQP
      py_ghost.rs                  # heralded ghost lithography: PairSource,
                                   # HeraldChannel, GhostOptics, HeraldedWriter, witness
                                   # and exposure
      py_mnsl.rs                   # MNSL classes
    highuvlith-cli/src/
      main.rs                      # clap: simulate / sweep / deep / optimize /
                                   # throughput / sources / materials
      config.rs                    # TOML → SourceKind, optics, mask, commensurate grid,
                                   # [imaging]
      commands/                    # deep.rs, materials.rs, optimize.rs, simulate.rs,
                                   # sources.rs, sweep.rs, throughput.rs
    highuvlith-gui/src/            # app.rs, panels.rs, views.rs, volume.rs (egui UI);
                                   # compute.rs, jobs.rs (background compute)
  python/highuvlith/               # api.py (one-call wrappers), viz/, io/, mnsl.py,
                                   # interactive.py, _validation.py, _native.pyi (type
                                   # stubs)
  tests/python/                    # pytest suite incl. test_stub_drift.py
  examples/                        # sim_*.toml per source family, liga / volumetric /
                                   # grayscale / interference / talbot / ghost.toml,
                                   # notebooks/, scripts
  docs/                            # technical pages ("Simulator" section of the site),
                                   # narrative sections (history/, nodes/, future/),
                                   # playground/, and site plumbing (hooks/, includes/,
                                   # overrides/, stylesheets/, javascripts/)
  scripts/check_docs_math.py       # GitHub-safe math linter for the docs
  .github/workflows/               # ci.yml, release.yml (wheels), pages.yml (GitHub
                                   # Pages)
```

</details>

Every image under `docs/assets/images/` is written by a registered script under `docs/figures/`. [Changing a figure](extending.md#changing-a-figure) has the steps, and the [figure README](figures/README.md) the full option table.

## Data flow: factorized TCC and SOCS imaging

### The shape of the problem

The aerial engine never builds the frequency² TCC entry by entry. It samples the source, assembles the factor `A` and decomposes the smaller of the two Gram matrices:

```math
\begin{aligned}
\mathrm{TCC} &= A A^{\dagger}, \qquad A_{f s} = \sqrt{w_s}\; P\!\left(\frac{f + s}{f_c};\, z, \lambda\right),\\[.7em]
I(x) &= \frac{1}{I_{\mathrm{clear}}} \sum_k \lambda_k \left| \mathcal{F}^{-1}\!\left[ u_k(f)\, M(f) \right](x) \right|^2,
\end{aligned}
```

with $f_c = \mathrm{NA}/\lambda$, mask frequencies kept out to $|f| \le (1 + \sigma_\mathrm{max}) f_c$, $M(f)$ the exact mask spectrum and $I_\mathrm{clear} = \mathrm{TCC}(0,0)$, omitted in absolute mode.

`A` has one row per kept mask frequency and one column per source point (three or six per point in vector mode). For the EUV benchmark scene of the pipeline page, `imaging_diagnostics()` reports 349 support frequencies, 1,176 source points and the randomized solver. On its 128² grid there are 89 frequencies, and the engine decomposes the 89 × 89 TCC rather than the 1,176 × 1,176 Gram matrix. The figure shows every piece of the product for the canonical run.

<figure markdown="span">

![Four panels: the engine's source-point lattices for a conventional and a dipole fill, the exact mask orders of a 65 nm / 180 nm grating against the pupil, the first four SOCS kernels with the energy they keep, and the aerial cross-section converging as kernels are added.](assets/images/sim/imaging-socs-anatomy-light.png#gh-light-mode-only)
![Four panels: the engine's source-point lattices for a conventional and a dipole fill, the exact mask orders of a 65 nm / 180 nm grating against the pupil, the first four SOCS kernels with the energy they keep, and the aerial cross-section converging as kernels are added.](assets/images/sim/imaging-socs-anatomy-dark.png#gh-dark-mode-only)

<figcaption><strong>How one image is built: source points, mask orders, SOCS kernels, partial sums.</strong> 65 nm lines on a 180 nm pitch, F<sub>2</sub> 157.63 nm, NA 0.75, σ 0.7 — the canonical run's scene without flare, with an x-dipole for comparison. (c) and (d) belong to the conventional fill; the circle on a kernel is the pupil, and all 64 kernels together reproduce <code>compute_aerial_image</code> to 1e-9. <em>Model: Hopkins imaging (factorized TCC/SOCS) ✅ · exact thin-mask spectrum ✅ · illumination pupil fills ✅; thin mask, no flare, no resist.</em></figcaption>
</figure>

### What each step guarantees

A Python call `SimulationEngine(source, optics, mask, grid, …)` followed by `compute_aerial_image(focus_nm)` passes through the steps below, each with a contract the tests pin. All of them live in [aerial.rs](../crates/highuvlith-core/src/aerial.rs).

#### Source sampling

`aerial::sample_source` turns the pupil fill into weighted points:

1. It probes the fill on a 129² lattice over σ ∈ [−2, 2]² and zooms until the support spans at least 24 cells per axis.
2. It integrates over the cells of a square lattice (step ≤ 0.04 σ, ≳ 200 cells in the support), rotated by atan(1/φ) so that no row of points is parallel to an axis.
3. Edge cells carry their exact area weight at their intensity centroid. Peaked (Gaussian) fills are refined until no point carries more than ~1/200 of the intensity.

The point set is exactly mirror-symmetric for symmetric boxes. `source_points_per_axis = Some(n)` uses a plain n × n midpoint grid instead; `Some(1)` or a tiny source collapses to one coherent point. `source_points()` returns the points, in Rust and in Python.

#### Decomposition choice

`KernelBuilder::build` keeps the mask frequencies inside the support, fills `A` (in vector mode through `field_columns`), guards it at 1 GiB, and picks the solver by the smaller of its two sizes, the number of frequencies n_f and of columns n_c:

| Smaller size | Method |
|---|---|
| ≤ 320, or ≤ 1536 when `max_kernels` + 16 reaches a third of it | dense eigensolution of the smaller Gram matrix |
| larger | randomized subspace iteration: `max_kernels` + 16 columns, 3 power iterations, fixed seed |

- **The dense path** decomposes the TCC itself when n_f ≤ n_c, else $A^\dagger A$ with $u_k = A v_k / \sqrt{\lambda_k}$. The solver is the in-tree `math::linalg::HermitianEigen` (Householder tridiagonalization and implicit QL). `nalgebra`'s `SymmetricEigen` returned wrong eigenvectors for some complex Hermitian inputs and is not used.
- **Truncation.** `kernel_energy_fraction` and `max_kernels` cut the SOCS sum. The captured energy $\sum_k \lambda_k / \lVert A \rVert_F^2$ is reported with every kernel set (`imaging_diagnostics()` in Python).

#### Focus and wavelength

- **Defocus.** Under the default `DefocusModel::Exact` the phase is evaluated inside the pupil at every source point, so a new focus plane means a new kernel set. `DefocusModel::KernelPhase` keeps the legacy on-axis phase per mask frequency, which is wrong for off-axis illumination through focus.
- **Cache.** Kernel sets are cached per (z, λ) in a bounded cache (`kernel_cache_capacity`, default 32). They are built outside the lock, so nested Rayon use never deadlocks.
- **`compute_through_focus`** computes the spectrum once and the planes in parallel.
- **`compute_multiwavelength`** builds one kernel set per spectral sample, at focus `z + chromatic_defocus(λ_i − λ₀)`.

#### The image

1. `AerialImageEngine::compute` evaluates `Mask::spectrum(grid)`, the closed-form Fourier coefficients, and fetches or builds the kernel set for (z, λ₀).
2. It runs `inverse_pruned_rows(u_k ⊙ M)` per kernel in fixed parallel groups and adds the group images in index order. Images are therefore bit-reproducible regardless of thread scheduling (`concurrent_use_is_deterministic`).
3. It divides by `TCC(0,0)` (ClearField) and blends the flare: $I$ becomes $(1 - \varphi) I + \varphi \langle I \rangle$.

The PyO3 `SimulationEngine` warns about an incommensurate mask and grid before construction and returns the image as read-only NumPy views.

#### Consumers

A change to the sampler or the solver reaches every module that sits on this engine:

- `process.rs`: process windows, through `compute_through_focus`;
- `volumetric.rs`: focus planes through the resist;
- `opc.rs`, `sraf.rs` and `ilt.rs`: the same kernels, through `AerialImageEngine::kernels(z)`.

<details markdown="1">
<summary>The call sequence — who calls what, from Python to the image</summary>

**Building the engine**, `SimulationEngine(source, optics, mask, grid, max_kernels, vector, …)`:

<!-- huv-table: stack -->

| Step | Caller → callee | What happens |
|---|---|---|
| 1 | Python → PyO3 `SimulationEngine` | `warn_if_incommensurate(mask, grid)` |
| 2 | PyO3 → `AerialImageEngine::with_settings` | validates the settings and the NA (below the index of the medium), copies the optics with `clone_box()` |
| 3 | Engine → `sample_source` | the list of source points, adaptive and mirror-symmetric |
| 4 | Engine → `KernelBuilder::build(z = 0, λ₀)` | keeps the mask frequencies up to (1 + σ<sub>max</sub>) NA/λ, checks that `A` stays below 1 GiB and fills it: √w<sub>s</sub> · P((f + s)/f<sub>c</sub>, z, λ), in vector mode through `field_columns` |
| 5 | Builder → `math::linalg` | dense TCC, dense Gram matrix or randomized subspace iteration; the leading eigenpairs are the SOCS kernels |
| 6 | Builder → engine | the in-focus kernel set, with its captured energy and its clear-field value TCC(0, 0) |

**Computing an image**, `compute_aerial_image(focus_nm)`:

<!-- huv-table: stack -->

| Step | Caller → callee | What happens |
|---|---|---|
| 1 | PyO3 → `AerialImageEngine::compute(mask, z)` | the focus is the plane z; Python's global lock is released meanwhile |
| 2 | Engine → `Mask::spectrum(grid)` | the closed-form Fourier coefficients of the mask |
| 3 | Engine → kernel cache | the kernel set for (z, λ₀); a missing one is built by `KernelBuilder::build(z, λ₀)` and kept |
| 4 | Engine → `Fft2D::inverse_pruned_rows` | one inverse transform of u<sub>k</sub> ⊙ M per kernel, in fixed parallel groups, summed as Σ λ<sub>k</sub> \|field<sub>k</sub>\|² |
| 5 | Engine | divides by TCC(0, 0) (`ClearField`) and blends the flare: (1 − φ) I + φ ⟨I⟩ |
| 6 | Engine → PyO3 → Python | the `Grid2D` image comes back as an `AerialImageResult` of NumPy arrays |

</details>

## Validation layering

### Input validation

Every boundary validates independently, so a bad parameter is rejected at the outermost layer that can see it, with the Rust `Result` as the last line of defense:

<!-- huv-table: stack -->

| Layer | Where | What it rejects | Error |
|---|---|---|---|
| Python | `_validation.py` (`_validate_positive`, `_validate_range`, `_validate_power_of_two`) | negative or out-of-range arguments before they reach the bindings | `ValueError` |
| PyO3 boundary | constructor and factory checks on `SourceConfig`, `OpticsConfig`, `MaskConfig`, `GridConfig`, `ResistConfig`, the MNSL classes | invalid configurations; an incommensurate mask/grid pair raises a `UserWarning` | `ValueError` or `RuntimeError` |
| Rust core | constructors that return a `Result`, and `validate()`: `ProjectionOptics::new` and `immersion`, `Mask::line_space`, `HhgSource::new` (cutoff), `with_settings` (`ImagingSettings`, NA below n), `VectorSettings::validate` | anything the outer layers missed | `LithographyError` |
| CLI | `SimConfig::validate()` ([config.rs](../crates/highuvlith-cli/src/config.rs)) builds the source and optics before any simulation work | unknown `type` tags; a configured `wavelength_nm` that disagrees with a machine-derived wavelength (undulator resonance, Compton kinematics) by more than 5 %; an immersion NA above 0.95 × the medium index; refractive optics below 50 nm (a loud warning) | `anyhow` error |

Grids are made commensurate with periodic masks unless `[grid] commensurate = false`.

### Physics validation

<!-- huv-table: stack -->

| Tier | Where | What it pins |
|------|-------|--------------|
| Unit fixtures | inline `#[cfg(test)]` in every core module | Closed-form fixtures computed independently of the implementation (NumPy/SciPy/mpmath, CXRO and NIST tables), limits and scaling laws, constructor rejection of bad input |
| Analytical validation | [tests/analytical_validation.rs](../crates/highuvlith-core/tests/analytical_validation.rs) | Fresnel reflectance, Brewster angle, quarter-wave AR, defocus symmetry, energy conservation, the coherent three-beam grating image in closed form |
| Imaging validation | [tests/imaging_validation.rs](../crates/highuvlith-core/tests/imaging_validation.rs), [tests/imaging_optics_presets.rs](../crates/highuvlith-core/tests/imaging_optics_presets.rs) | All-kernel SOCS equals an independent direct Abbe sum to ≤ 1e-8 relative (dense-TCC, Gram, aberrated and att-PSM cases, in and out of focus), partial-coherence resolution limit, dipole depth of focus, unit clear field, per-λ sum, determinism under concurrency; immersion and High-NA resolution gains, defocus in the medium, dark-field detection for obscured pupils |
| Vector physics | [tests/vector_pupil.rs](../crates/highuvlith-core/tests/vector_pupil.rs), [tests/vector_imaging.rs](../crates/highuvlith-core/tests/vector_imaging.rs) | Two-beam TE/TM/unpolarized closed forms, the radiometric-factor energy statement, Fresnel film entrance; engine-level TE vs TM contrast, the clear-field invariant with obliquity on, and the NA² approach to scalar imaging |
| Property-based | [tests/proptest_physics.rs](../crates/highuvlith-core/tests/proptest_physics.rs) | Thin-film reflectance bounds and monotonicity over random stacks |
| Python | [tests/python/](../tests/python) | Binding round trips, API wrappers, error mapping, physics fixtures from Python, and `test_stub_drift.py` (every `_native` member must appear in `_native.pyi`) |
| Examples | CI `notebooks` job | The example notebooks execute headlessly |
| Docs | CI docs jobs | `**Status:**` line on every technical page, offline link check, GitHub-safe math lint, strict MkDocs build, every Python example on the site run with its printed output checked |

## The extension traits

### LithographySource

The trait of a light source ([source.rs](../crates/highuvlith-core/src/source.rs)). The pipeline consumes a source **only** through it; everything else a source struct stores is inert metadata until a consumer exists.

<!-- huv-table: stack -->

| Method | What the pipeline reads |
|---|---|
| `wavelength_nm`, `bandwidth_pm`, `spectral_weights` | the light: centre, width and spectral samples (required) |
| `intensity_at(fx, fy)` | the pupil fill (required) |
| `photon_energy_ev`, `photon_density_per_mj_cm2` | shot-noise photon counts |
| `pulse_energy_j`, `rep_rate_hz`, `pulse_duration_s` | pulse metadata |
| `average_power_w` | usable power into the illuminator, in-band at intermediate focus for plasma sources; the input of `source_models::throughput` |
| `transverse_coherence` | the fraction of the power in the dominant coherent mode |
| `shot_to_shot_rms` | the Gamma dose jitter in `stochastic.rs` |
| `derived_quantities` | nothing: the records are informational |

`derived_quantities()` returns `DerivedQuantity { name, value, unit, note }` records derived from machine parameters, such as the flux, the Pierce parameter or the photon yield. `highuvlith simulate` prints them and writes them to its JSON, Python has `SourceConfig.derived_quantities()`, and the imaging pipeline never reads them.

The engine constructor takes an `impl LithographySource`. The front ends carry the type-erased, serde-tagged `SourceKind` enum, whose `for_each_source!` macro keeps the dispatch to one line per method. [Adding a source family](extending.md#a-adding-a-source-family) has the steps, [Sources](sources/index.md) the fourteen families.

### OpticalSystem

The trait of a lens or mirror system ([optics/mod.rs](../crates/highuvlith-core/src/optics/mod.rs)). Four optics implement it: `ProjectionOptics` (refractive, dry or immersion), `EuvProjectionOptics`, `SchwarzschildObjective` and `FresnelZonePlate` ([Optical systems](optics.md)).

<!-- huv-table: stack -->

| Method | What the engine reads |
|---|---|
| `pupil_function(fx, fy, defocus_nm, wavelength_nm)` | the complex scalar pupil in coordinates normalized to the cutoff: magnitude for transmission and apodization, phase for aberrations and defocus, zero outside the pupil (required) |
| `na`, `reduction`, `flare_fraction` | the lens constants (required) |
| `clone_box` | a boxed copy the engine keeps, to rebuild kernels at new focus planes and wavelengths (required) |
| `prepare` | called before every kernel build, to tabulate data that depend on the wavelength; nothing to do by default |
| `chromatic_defocus` | the focus shift the engine adds per wavelength; the pupil itself carries none |
| `cutoff_frequency` | NA/λ by default; the zone plate overrides it with the λ-independent 1/(2Δr<sub>N</sub>) |
| `immersion_index` | the index of the image-space medium, 1 by default; used for the defocus phase and required to exceed the NA |
| `rayleigh_resolution` | the Rayleigh limit |

The in-tree optics evaluate defocus with the shared `optics::defocus_phase_in_medium()` and `defocus_phase()`: the exact plane-wave form, or the paraxial one behind a `paraxial_defocus` flag. Vector imaging layers on top without any optic-specific code: for every non-zero scalar pupil value the engine calls `vector::field_columns`, with an effective NA of `cutoff_frequency(λ)·λ`. [The pupil contract](extending.md#the-pupil-contract) states what a new optic must keep.

### ComputeBackend

A two-method FFT trait, `fft2d_forward` and `fft2d_inverse` ([compute/mod.rs](../crates/highuvlith-core/src/compute/mod.rs)). Its one implementation, `CpuBackend`, wraps `math::fft2d::Fft2D`.

**Nothing is generic over it yet.** The imaging engine calls `Fft2D` directly and parallelizes through `compute::parallel` (`map_range`, `fold_range`, `for_each_chunk_mut`), which compiles to Rayon or to serial loops. The trait is the intended seam for a GPU backend, which is 🗺️ Planned ([roadmap](roadmap.md)).

**Read next:** [Simulator](simulator/index.md) · related: [Simulation pipeline](pipeline.md) · [Extending highuvlith](extending.md) · [Optimization & research](research-modules.md) · [Python API](python-api.md) · [Capability matrix](capability-matrix.md) · [Contributing](../CONTRIBUTING.md)
