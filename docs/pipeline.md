---
description: "The seven stages of every highuvlith simulation — source sampling, pupil, exact mask spectrum, Hopkins/SOCS imaging, film, resist, metrics — with the exactness of each stage stated."
---

# Simulation pipeline

**Status:** ✅ Implemented (🔶 EUV projection pupil, flare, resist) — exact scalar Hopkins imaging of a thin mask and the sampled source, validated against a direct Abbe sum; vector imaging ✅; the stage table below grades each stage · [matrix](capability-matrix.md#core-imaging)

<p class="huv-lead">Every highuvlith simulation runs seven stages, from source to metrics. This page says what each stage computes and where it approximates; each model has its own page. Up to the aerial image the engine is exact for a thin mask and its sampled source in the scalar model (use vector mode above NA ≈ 0.8); the EUV scanner pupil, flare and resist are simplified (🔶). Use it for image physics, not for calibrated resist profiles.</p>

<figure markdown="span">

<picture><source media="(max-width: 600px)" srcset="assets/images/diagrams/pipeline-stages-narrow-light.svg"><img class="huv-no-zoom" src="assets/images/diagrams/pipeline-stages-light.svg#gh-light-mode-only" alt="The seven stages of a simulation in a row, Source, Optics, Mask, Image, Film, Resist and Metrics, each with a small picture and its grade; dashed routes for LIGA, interference and Talbot leave the source and join at the film or resist stage without passing the optics."></picture>
<picture><source media="(max-width: 600px)" srcset="assets/images/diagrams/pipeline-stages-narrow-dark.svg"><img class="huv-no-zoom" src="assets/images/diagrams/pipeline-stages-dark.svg#gh-dark-mode-only" alt="The seven stages of a simulation in a row, Source, Optics, Mask, Image, Film, Resist and Metrics, each with a small picture and its grade; dashed routes for LIGA, interference and Talbot leave the source and join at the film or resist stage without passing the optics."></picture>

<figcaption><strong>Every simulation runs the same seven stages.</strong> Each stage carries its grade from the capability matrix; three routes skip the projection optics. <em>Grades copied from the matrix.</em></figcaption>
</figure>

The pipeline is generic over the [`LithographySource`](../crates/highuvlith-core/src/source.rs) and [`OpticalSystem`](../crates/highuvlith-core/src/optics/mod.rs) traits, so every source family and every optic goes through the identical imaging code.

<details markdown="1">
<summary>Flowchart — the same seven stages with the quantity each one hands to the next</summary>

```mermaid
flowchart TD
    A["Source<br/><i>wavelength, spectral weights,<br/>pupil fill intensity_at(fx, fy)</i>"] --> B["Optics<br/><i>pupil_function P(f; z, λ):<br/>refractive, zone plate or Schwarzschild</i>"]
    B --> C["Mask<br/><i>complex transmittance and its 2D FFT:<br/>Binary, AttPSM or GrayRect</i>"]
    C --> D["Image, decomposed<br/><i>adaptive source samples; TCC = A·Aᴴ,<br/>Hermitian eigen or randomized SOCS</i>"]
    D --> E["Image, summed<br/><i>eigenvalue-weighted coherent kernel<br/>images per focus plane, plus flare</i>"]
    E --> F["Film<br/><i>transfer matrix,<br/>exact intensity_profile(z)</i>"]
    F --> G["Resist, exposed<br/><i>Dill ABC latent image,<br/>2D depth-averaged or volumetric</i>"]
    G --> H["Resist, baked and developed<br/><i>Gaussian acid diffusion, Mack rate,<br/>vertical or FMM etch</i>"]
    H --> I["Metrics<br/><i>CD, NILS, contrast,<br/>DOF, EL, sidewall angle</i>"]
```

</details>

## From photon to pattern

One exposure, followed end to end: the engine computes every stage from the pupil fill to the developed resist, and the animation stops computing there. The etch and strip that follow are drawn as a labelled schematic, because pattern transfer is not modelled (the capability matrix lists it as 🗺️ Planned).

<!-- photon-to-pattern-anim -> pipeline.md -->
<figure markdown="span">

![Animation in nine stages for 150 nm lines at 300 nm pitch: pupil fill, mask orders, aerial image through focus, standing waves in the resist, latent image, bake, a level-set front clearing the spaces to leave 131 nm lines, then a labelled schematic etch and strip.](assets/images/sim/anim/photon-to-pattern-anim-light.svg#gh-light-mode-only)
![Animation in nine stages for 150 nm lines at 300 nm pitch: pupil fill, mask orders, aerial image through focus, standing waves in the resist, latent image, bake, a level-set front clearing the spaces to leave 131 nm lines, then a labelled schematic etch and strip.](assets/images/sim/anim/photon-to-pattern-anim-dark.svg#gh-dark-mode-only)

<figcaption><strong>From photon to pattern, one exposure in nine stages.</strong> 150 nm lines at 300 nm pitch are exposed at 157.63 nm (F<sub>2</sub>, NA 0.75, σ 0.7, 16 mJ/cm²) in 150 nm of the default, illustrative resist on silicon. Etch and strip are a schematic, an idealized vertical transfer of the developed profile, not computed. <em>Model: Illumination pupil fills ✅ · Exact thin-mask spectrum ✅ · Hopkins imaging ✅ · Defocus / through-focus imaging ✅ · Thin-film transfer matrix ✅ · volumetric exposure 🔶 (separable I<sub>aer</sub>·S(z)) · post-exposure bake ✅ · 3D development (level set) ✅ (🔶 first-order front) · Etch and pattern transfer 🗺️ (schematic only).</em></figcaption>
</figure>

## How one image is built

The figure takes the canonical run's image apart into the four things the engine computes: source points, mask orders, SOCS kernels and the partial sums that converge on the image. The table under it grades every stage and links its section; it is the map of the rest of this page.

<div class="huv-physics" markdown>

<figure markdown="span">

![Four panels: the engine's source-point lattices for a conventional and a dipole fill, the exact mask orders of a 65 nm / 180 nm grating against the pupil, the first four SOCS kernels with the energy they keep, and the aerial cross-section converging as kernels are added.](assets/images/sim/imaging-socs-anatomy-light.png#gh-light-mode-only)
![Four panels: the engine's source-point lattices for a conventional and a dipole fill, the exact mask orders of a 65 nm / 180 nm grating against the pupil, the first four SOCS kernels with the energy they keep, and the aerial cross-section converging as kernels are added.](assets/images/sim/imaging-socs-anatomy-dark.png#gh-dark-mode-only)

<figcaption><strong>How one image is built: source points, mask orders, SOCS kernels, partial sums.</strong> 65 nm lines on a 180 nm pitch, F<sub>2</sub> 157.63 nm, NA 0.75, σ 0.7 — the canonical run's scene without flare, with an x-dipole for comparison. (c) and (d) belong to the conventional fill; the circle on a kernel is the pupil, and all 64 kernels together reproduce <code>compute_aerial_image</code> to 1e-9. <em>Model: Hopkins imaging (factorized TCC/SOCS) ✅ · exact thin-mask spectrum ✅ · illumination pupil fills ✅; thin mask, no flare, no resist.</em></figcaption>
</figure>

<!-- huv-table: stack -->

| Stage | Grade | Dominant approximation | Details page |
|---|---|---|---|
| 1 · Source sampling | ✅ Implemented | adaptive rotated lattice (≤ 0.04 σ, ≳ 200 cells, area-weighted edges); contrast of dense lines within 0.01 (σ 0.5–0.9), within 0.02 for smaller sources; Gaussian–Schell coherence → σ heuristic for beam sources | [Stage 1](#stage-1--source) · [Sources](sources/index.md) |
| 2 · Optics pupil | ✅ Implemented (🔶 EUV projection optics) | scalar pupil; exact plane-wave defocus phase in the image-space medium (n = 1 dry, the immersion index otherwise); the EUV projection optics are an isotropic wafer-side pupil | [Stage 2](#stage-2--optics) · [Optical systems](optics.md) |
| 3 · Mask spectrum | ✅ Implemented (🔶 mask model) | exact closed-form thin-mask spectrum on a periodic, commensurate field; Kirchhoff, no mask 3D | [Stage 3](#stage-3--mask) · [Masks](masks.md) |
| 4 · Aerial image | ✅ Implemented (🔶 flare, narrow-band polychromatic) | exact factorized TCC with truncation reported as captured energy; defocus in the pupil per source point; per-wavelength TCCs; flare a uniform fraction of the mean intensity | [Stage 4](#stage-4--aerial-image) |
| 5 · Thin film | ✅ Implemented | 1D stratified transfer matrix; oblique-TM in-film intensity is the tangential field | [Thin film](processes/thin-film.md) |
| 6 · Resist | 🔶 Simplified (✅ 3D development) | depth-averaged dose and centre-row develop (2D path) or separable I_aer × S(z) with 3D development (volumetric path) | [Stage 6](#stage-6--resist) · [Resist models](processes/resist-models.md) |
| 7 · Metrics | ✅ Implemented | sub-pixel crossings; the process window 🔶 is a constant-threshold resist | [Metrics & process window](metrics-and-process-window.md) |

**Same thing elsewhere:** Python `SimulationEngine(source, optics, mask, grid=…)` · CLI `highuvlith simulate --config examples/sim.toml` · TOML `[source] [optics] [mask] [grid] [process]` · GUI Aerial tab · physics → [Optical systems](optics.md)

</div>

## Stage 1 — Source

**✅ Implemented** — the spectral and pupil model of every family; per-family caveats live on the [source pages](sources/index.md).

The pipeline consumes a deliberately small slice of each source:

- `wavelength_nm()`, `bandwidth_pm()` and `spectral_weights()`, the normalized (λ, w) samples;
- `intensity_at(fx, fy)`, the pupil fill;
- `photon_density_per_mj_cm2()`, the photon density used for shot noise.

Pulse and coherence metadata flow only into the stochastic module. The shot-to-shot RMS drives a live, Gamma-distributed dose-jitter term, and pulse energy × repetition rate is live arithmetic for `average_power_w`. Fields such as the electron energy of accelerator sources are stored (inert) or feed the wavelength derivation at construction time; the model-coverage table on each source page says which.

Partial coherence enters through the pupil fill. `sample_source` in [aerial.rs](../crates/highuvlith-core/src/aerial.rs) samples `intensity_at` adaptively on a square lattice rotated by $\arctan(1/\varphi) \approx 31.7°$, one point per cell, with exact area weights where a cell is cut by a source edge. A σ = 0.7 disc becomes ≈ 1,180 points, an x-dipole ≈ 270. Panel (a) of the figure above shows the sampled points; `AerialImageEngine::source_points` (in Python `SimulationEngine.source_points()`) returns them.

Coherent-beam families map transverse coherence to a Gaussian pupil σ with the Gaussian–Schell heuristic `sigma_from_coherence`, a documented approximation.

<details markdown="1">
<summary>Source sampling in depth — the lattice, the edge rule, the measured residual errors</summary>

The sampler probes σ ∈ [−2, 2]² on a 129² lattice (step 1/32 σ), zooms (129² lattices) onto the support bounding box (intensity > 10⁻⁴ of the peak, i.e. a Gaussian fill out to 4.3 σ_g) until the support spans ≥ 24 probe cells per axis, then integrates the fill over the cells of a square lattice of side $\min(0.04, \sqrt{\mathrm{area}/200})$ σ, rotated by atan(1/φ) ≈ 31.7°:

- **Uniform or smoothly graded cell** → its midpoint, weighted by the local intensity (the midpoint rule, spectrally accurate for smooth fills).
- **Cell cut by a hard source edge** (disc, annulus or pole boundary) → the intensity centroid of the lit part, weighted by its integrated intensity on 8 × 8 sub-samples, i.e. exact area weights instead of an in/out decision at the cell centre.
- **Peaked fills** (Gaussian FEL/HHG/ICS fills): a graded cell carrying more than 1/200 of the total is split (up to 8 × 8, three levels), so no point carries much more than 1/200 of the intensity.
- **Symmetry:** the lattice is laid out in the box's fundamental domain (octant for a square symmetric box) and mirrored, so symmetric fills get exactly symmetric point sets; cells cut by a mirror line are clipped, each piece a point at its own centroid.

Why rotated: with an axis-aligned grid a whole column of points crosses a straight edge at once — the pupil cutoff of a diffraction order sweeping over the source as σ or the pitch changes, or the σ boundary itself — and results move in steps. On the rotated lattice no row of points is parallel to an axis or a diagonal, so edges pass the points one mirror pair at a time. Measured against independent numpy Abbe references (`tests/imaging_source_sampling.rs`; the last two rows `tests/python/test_source_sampling.py`):

| Sweep | Largest contrast error, default sampling | Before (axis-aligned grid) |
|---|---|---|
| KrF 90/180 nm, NA 0.8, σ 0.60–0.85 (k₁ onset at σ 0.724) | 0.0031, monotone | 0.011 (blip at σ 0.74) |
| 13.5 nm, NA 0.33, Gaussian σ_g 0.05, pitch 36–42 nm | 0.019, monotone | 0.11 (stair steps) |
| 13.5 nm, NA 0.33, disc σ 0.05, pitch 36–42 nm | 0.019, monotone | 0.056 |
| 1:1 lines in five settings of KrF, ArF, F₂ and EUV scanners, σ 0.5–0.9, from the resolution limit to k₁ ≈ 0.6 | 0.009 (rms 0.004) | — |
| The same for F₂, NA 0.75, σ 0.3 | 0.018 (rms 0.008) | — |

Point counts: σ = 0.7 disc ≈ 1,180 points, σ = 1 ≈ 2,250, annulus 0.5–0.9 ≈ 1,310, x-dipole 0.7/0.15 ≈ 260, small discs ≈ 290, Gaussian σ_g ≤ 0.05 ≈ 760. The residual error is ordinary discretization error of either sign, not a bias that the rule removes everywhere: the line-end bias of a fragment-OPC run (F₂, NA 0.75, σ 0.6) is 9.9 nm at default sampling, 10.2 nm with the old grid and 10.1 nm converged. `ImagingSettings::source_points_per_axis = Some(n)` replaces the lattice with a plain n × n midpoint grid over the box (weights = sampled intensity, no edge weighting) — use a large n for convergence checks; `Some(1)` = coherent. With 151 × 151 points and every kernel the engine stays within 0.0015 of an exact source integral at σ 0.3 to 0.9 and within 0.006 at σ 0.05; the site's curves of contrast against pitch are drawn that way. A source smaller than 10⁻³ of the mask-frequency step collapses to one coherent point at its intensity centroid.

</details>

## Stage 2 — Optics

**✅ Implemented** — scalar pupils with the exact defocus phase; the EUV projection optics are 🔶 Simplified.

<!-- huv-table: stack -->

| Variant | Grade | Dominant approximation | Details |
|---|---|---|---|
| Refractive optics (dry) | ✅ Implemented | scalar pupil with Zernike aberrations and apodization; NA below 1 | [Refractive](optics.md#refractive-projection-optics) |
| Immersion optics | ✅ Implemented | scalar pupil with the medium's defocus phase; polarization via vector mode | [Immersion](optics.md#immersion) |
| EUV projection optics | 🔶 Simplified | isotropic wafer-side pupil, obscuration size assumed, no anamorphic magnification, no mask 3D | [Optical systems](optics.md#euv-scanner-projection-optics) |
| Schwarzschild objective | ✅ Implemented | annular scalar pupil; mirror reflectance a constant unless the multilayer pupil is attached | [Schwarzschild](optics.md#schwarzschild-objective) |
| Fresnel zone plate | ✅ Implemented | first-order pupil, constant efficiency, strongly chromatic | [Zone plate](optics.md#fresnel-zone-plate) |

The optic contributes a complex pupil $P(f_x, f_y; z, \lambda)$. Its magnitude is transmission: apodization, obscuration, mirror reflectivity. Its phase carries Zernike aberrations plus defocus. In every optic the defocus phase is the exact plane-wave (angular-spectrum) form in the image-space medium of index $n$:

```math
\Phi_z(\rho) = \frac{2\pi n}{\lambda} z \left( 1 - \sqrt{1 - (\mathrm{NA} \rho / n)^2} \right)
```

The index is 1 for dry optics and 1.437 for the water of the 193i immersion preset, which allows NA 1.35. The paraxial form $\pi z \mathrm{NA}^2 \rho^2/(n\lambda)$ remains available as `paraxial_defocus = true`.

The EUV scanner projection optics come at NA 0.33, and at NA 0.55 with a central obscuration. Reflective optics can carry an angle-dependent multilayer pupil; under clear-field normalization it appears as pupil apodization and phase rather than as a dose change.

The engine keeps its own copy of the optics (`OpticalSystem::clone_box`) because it re-evaluates the pupil at every new focus plane and wavelength. The four implementations, the defocus-phase plot and the warning about refractive optics below 110 nm are on the [optics page](optics.md).

## Stage 3 — Mask

**✅ Implemented** — exact thin-mask spectra on a periodic field; the mask model itself (Kirchhoff, no mask 3D) is 🔶 Simplified.

[`Mask::rasterize`](../crates/highuvlith-core/src/mask.rs) paints geometric features onto the grid as a complex-amplitude transmittance map, in wafer-scale (post-reduction) coordinates. `Binary` chrome is opaque, `AttenuatedPSM` carries $\sqrt{T} e^{i\varphi}$, alternating PSM is treated as opaque, and `GrayRect` features carry a continuous $\sqrt{T}$ amplitude for grayscale work. This is the thin-mask (Kirchhoff) approximation, without 3D mask electromagnetics.

The engine consumes a mask only through its spectrum. `AerialImageEngine` has three ways in:

- `compute(mask, z)` calls `Mask::spectrum(grid, fft)`, closed-form Fourier coefficients for the primitives, so the off-harmonic orders of a grating are exactly zero (panel (b) above).
- `compute_from_transmittance(&Array2<Complex64>, z)` Fourier-transforms any raw complex transmittance map on the engine grid: grayscale masks, ILT-optimized maps, external patterns.
- `compute_from_spectrum` takes a spectrum directly.

The simulation field is periodic: a mask is imaged as one period of an infinite array, so a periodic pattern must tile the field exactly (field = a whole number of pitches). The [masks page](masks.md) explains commensurate grids.

## Stage 4 — Aerial image

**✅ Implemented** — Hopkins imaging with an exactly factorized TCC, scalar and vector.

<!-- huv-table: stack -->

| Variant | Grade | Dominant approximation | Details |
|---|---|---|---|
| TCC / SOCS image | ✅ Implemented | exact factorized TCC; truncation reported as captured energy; randomized eigensolver above the dense limits | [Abbe / Hopkins](#abbe--hopkins-imaging-with-a-factorized-tcc) |
| Defocus | ✅ Implemented | in the pupil per source point (`Exact`); the legacy `KernelPhase` 🔶 kept for comparison | [Defocus](#defocus--inside-the-pupil-per-source-point) |
| Per-wavelength imaging | ✅ Implemented | `compute_multiwavelength` rebuilds the TCC at every spectral sample | [Spectral imaging](#spectral-imaging) |
| Narrow-band polychromatic | 🔶 Simplified | `compute_polychromatic`: focus shift per sample, TCC at the centre λ | [Spectral imaging](#spectral-imaging) |
| Vector imaging | ✅ Implemented | engine plumbing over `optics::vector` (thin mask, ideal lens, no multiple film reflections) | [Vector imaging](vector-imaging.md) |
| Image normalization | ✅ Implemented | relative intensity (÷ exact clear field); absolute available; dark field stays absolute | [Normalization](#image-normalization-relative-intensity) |
| Flare | 🔶 Simplified | uniform zeroth-order fraction of the mean intensity | [Flare](#flare) |

### Abbe / Hopkins imaging with a factorized TCC

For the sampled source (points $\mathbf s$ in units of $f_c = \mathrm{NA}/\lambda$, weights $w_s$, $\sum w_s = 1$) the image is the incoherent sum of coherent images (Abbe),

```math
\begin{aligned}
I(\mathbf x) &= \sum_{s} w_s\, |E_s(\mathbf x)|^2 , \\[.6em]
E_s(\mathbf x) &= \mathcal{F}^{-1}\!\left[ P\!\left(\tfrac{\mathbf f}{f_c} {+} \mathbf s; z, \lambda\right) M(\mathbf f) \right](\mathbf x) ,
\end{aligned}
```

or, equivalently, Hopkins' form with the transmission cross-coefficient,

```math
\begin{aligned}
\mathrm{TCC}(\mathbf f_1, \mathbf f_2) &= \sum_{s} w_s P(\mathbf f_1{+}\mathbf s) P^{*}(\mathbf f_2{+}\mathbf s) \\[.6em]
&= (A A^{H})_{\mathbf f_1 \mathbf f_2}, \\[.6em]
A[\mathbf f, s] &= \sqrt{w_s}\, P(\mathbf f + \mathbf s;\, z, \lambda).
\end{aligned}
```

The engine never forms the TCC entry by entry. It assembles the factor $A$ in parallel, one column per source point (in vector mode, `columns_per_source_point` columns per point, filled by `optics::vector::field_columns`), so $\mathrm{TCC} = A A^{H}$ holds exactly. The figure under [How one image is built](#how-one-image-is-built) shows every ingredient for the canonical run: the sampled source points, the exact mask orders, the first four kernels and the partial sums converging on the image.

**Mask-frequency support.** The rows of $A$ are all mask orders with $|\mathbf f| \le (1 + \sigma_{\max}) \mathrm{NA}/\lambda$, because an off-axis source point at σ steers orders up to $(1+\sigma)\mathrm{NA}/\lambda$ into the pupil; rows that no source point steers inside are left out. This is what lets partially coherent light image pitches between λ/(NA(1+σ)) and λ/NA. A 160 nm pitch at λ = 100 nm, NA 0.5, σ 0.7 images with contrast ≈ 0.48.

Pointwise intensities are exact only when the grid's Nyquist frequency covers the support, a pixel of at most $\lambda / (2\mathrm{NA}(1+\sigma_\mathrm{max}))$; `kernel_diagnostics(z, λ).support_exceeds_nyquist` flags violations. The three-pupil drawing on the [lithography-arithmetic page](nodes/litho-math.md) is the geometry of the same rule.

<figure markdown="span">

![Aerial-image contrast versus pitch for coherent, sigma 0.4 and sigma 0.8 illumination at 157.63 nm and NA 0.75; each curve drops to zero at its cutoff pitch lambda/(NA(1+sigma)).](assets/images/sim/imaging-resolution-vs-pitch-light.png#gh-light-mode-only)
![Aerial-image contrast versus pitch for coherent, sigma 0.4 and sigma 0.8 illumination at 157.63 nm and NA 0.75; each curve drops to zero at its cutoff pitch lambda/(NA(1+sigma)).](assets/images/sim/imaging-resolution-vs-pitch-dark.png#gh-dark-mode-only)

<figcaption><strong>Partial coherence moves the resolution limit from λ/NA to λ/(NA(1+σ)).</strong> Simulated contrast of 1:1 line/space gratings versus pitch (F<sub>2</sub> 157.63 nm, NA 0.75, conventional illumination, no flare): a coherent point source stops imaging at λ/NA = 210 nm, a partially coherent fill of radius σ keeps imaging down to λ/(NA(1+σ)) (triangles). <em>Model: Hopkins imaging (factorized TCC/SOCS) ✅; thin mask, no flare.</em></figcaption>
</figure>

Where the light sits inside the pupil matters as much as how much of it there is: moving it to the pupil edge in the direction of the grating puts more of it into two-beam (0, ±1) imaging.

<figure markdown="span">

![Three pupil fills (a filled disc, a ring and two poles on the x axis), the aerial-image cross-sections they give for 65 nm lines on a 130 nm pitch, below the coherent limit lambda/NA of 210 nm, with the dipole giving the deepest modulation, and contrast versus pitch for the three fills.](assets/images/sim/imaging-illumination-shapes-light.png#gh-light-mode-only)
![Three pupil fills (a filled disc, a ring and two poles on the x axis), the aerial-image cross-sections they give for 65 nm lines on a 130 nm pitch, below the coherent limit lambda/NA of 210 nm, with the dipole giving the deepest modulation, and contrast versus pitch for the three fills.](assets/images/sim/imaging-illumination-shapes-dark.png#gh-dark-mode-only)

<figcaption><strong>Light at the pupil edge restores contrast below λ/NA.</strong> All three fills reach out to σ = 0.8 and share the cutoff λ/(NA·1.8) ≈ 117 nm, but the ring and, most of all, the x-dipole put more light into two-beam (0, ±1) imaging. The dipole wins only for lines of this orientation, not for lines rotated by 90°. F<sub>2</sub> 157.63 nm, NA 0.75. <em>Model: Hopkins imaging (factorized TCC/SOCS) ✅ · illumination pupil fills ✅; no flare, thin mask, no resist.</em></figcaption>
</figure>

### SOCS eigendecomposition

The sum of coherent systems (SOCS) writes the TCC through its eigenvectors, and the image as a sum of coherent images:

```math
\begin{aligned}
\mathrm{TCC} &= \sum_k \lambda_k u_k u_k^{H}, \\[.6em]
I(\mathbf x) &= \sum_k \lambda_k \left| \mathcal F^{-1}[u_k M](\mathbf x) \right|^2 .
\end{aligned}
```

The size of the problem picks the solver (`DecompositionMethod`). With $n_f$ support frequencies, $n_c$ columns and $n = \min(n_f, n_c)$:

| Problem | Method |
|---|---|
| $n \le 320$, or $n \le 1536$ when `max_kernels + 16` is at least $n/3$ | **Dense.** Hermitian eigendecomposition of the smaller Gram matrix: the TCC itself, as the Gram of the rows of $A$, when $n_f \le n_c$ (`DenseTcc`); else $G = A^H A$ ($n_c \times n_c$) with $u_k = A v_k/\sqrt{\lambda_k}$ (`DenseGram`) |
| larger | **Randomized.** Subspace iteration on $A$ (`Randomized`): a Gaussian range finder with `max_kernels + 16` columns, 3 power iterations re-orthonormalized after every product, then Rayleigh–Ritz, with a deterministic seed. The relative error of kernel $k$ is $\approx(\lambda_{l+1}/\lambda_k)^{7}$ |

The dense Hermitian eigensolver ([math/linalg.rs](../crates/highuvlith-core/src/math/linalg.rs)) is Householder tridiagonalization, a diagonal phase transform to a real tridiagonal, and the implicit QL iteration; it reconstructs the TCC to ~1e-14.

Kernels are kept up to `max_kernels` (the `new(…, max_kernels)` argument; `ImagingSettings` default 48), or until they capture `kernel_energy_fraction` of $\mathrm{tr}(\mathrm{TCC}) = \lVert A \rVert_F^2$ (default 1.0, no energy cut). A cut never splits a (near-)degenerate eigenspace, which would break the symmetry of symmetric sources, and eigenvalues below $10^{-12}\lambda_{\max}$ count as zero.

Every kernel set reports its **captured energy fraction** $\sum_{k<K}\lambda_k / \mathrm{tr}(\mathrm{TCC})$, a conservative proxy for the error of the image. At σ 0.9, with two periods of dense lines in the field, the 30 kernels that `SimulationEngine` keeps by default capture 97 to 98 % at pitches of 1.0 to 1.2 λ/NA and about 95 % from 2 λ/NA on, and raise the contrast by up to 0.01. On a 1.28 µm field (λ = 100 nm, NA 0.5, σ 0.7, ≈ 370 support frequencies):

<!-- huv-table: compact -->

| Kernels kept | Captured trace | Largest image error (clear field = 1) |
|---|---|---|
| 16 | 94 % | 5e-3 |
| 48 | 97 % | 2e-3 |
| 128 | 98.8 % | 1.2e-3 |

The clear-field error is bounded by $\mathrm{tr}(\mathrm{TCC})\cdot(1 - \text{captured})$. Keeping all kernels reproduces the direct Abbe sum to ~1e-12.

**Memory guard.** $A$ holds $n_f \times n_c$ complex entries; above 1 GiB the constructor returns `LithographyError::PupilSamplingTooDense` (its `max` field is the largest support that fits for this source sampling). Coarsen the grid, shrink the field, or reduce `source_points_per_axis`.

### Defocus — inside the pupil, per source point

With `DefocusModel::Exact`, the default, the focus plane enters $A$ through $P(\mathbf f + \mathbf s; z)$: the defocus phase depends on $|\mathbf f + \mathbf s|$, as it physically does. Kernel sets are therefore rebuilt for every focus plane and wavelength, and kept in a bounded, thread-safe LRU cache keyed by (z, λ) (`kernel_cache_capacity`, default 32). Builds run outside the lock, so nested Rayon use never deadlocks, and results are bit-reproducible.

`compute_through_focus(mask, &[z])` images many planes with one mask spectrum, planes in parallel. The animation below shows the kernels themselves changing with focus.

<figure markdown="span">

<picture><source media="(prefers-reduced-motion: reduce)" srcset="assets/images/sim/anim/socs-focus-still-light.png"><img class="huv-no-zoom huv-anim" src="assets/images/sim/anim/socs-focus-anim-light.png#gh-light-mode-only" alt="Animation through focus from -400 to +400 nm: the exact model's SOCS kernels change shape at every plane and the dipole image keeps its contrast, while the legacy kernel-phase model keeps its in-focus kernels and its contrast collapses and revives; a marker tracks contrast versus focus for both." data-huv-still="assets/images/sim/anim/socs-focus-still-light.png"></picture>
<picture><source media="(prefers-reduced-motion: reduce)" srcset="assets/images/sim/anim/socs-focus-still-dark.png"><img class="huv-no-zoom huv-anim" src="assets/images/sim/anim/socs-focus-anim-dark.png#gh-dark-mode-only" alt="Animation through focus from -400 to +400 nm: the exact model's SOCS kernels change shape at every plane and the dipole image keeps its contrast, while the legacy kernel-phase model keeps its in-focus kernels and its contrast collapses and revives; a marker tracks contrast versus focus for both." data-huv-still="assets/images/sim/anim/socs-focus-still-dark.png"></picture>

<figcaption><strong>Focus changes the kernels, not just the image.</strong> 65 nm lines on a 180 nm pitch, F<sub>2</sub> 157.63 nm, NA 0.75, x-dipole (σ<sub>c</sub> ≈ 0.58), −400 to +400 nm: the exact model rebuilds the kernels at every plane and the dipole keeps most of its contrast; the legacy KernelPhase model applies one on-axis phase per mask frequency and its contrast collapses and revives (thin grey: conventional σ 0.7). <em>Model: defocus / through-focus imaging ✅ (exact phase in the pupil per source point; 🔶 legacy KernelPhase, kept for comparison).</em></figcaption>
</figure>

`DefocusModel::KernelPhase` keeps the fast approximation of the first engine: in-focus kernels times the on-axis paraxial phase $e^{i\pi z \lambda |\mathbf f|^2}$ of each mask frequency. It is exact only for coherent on-axis light; with off-axis illumination it cannot represent two-beam imaging. For p = 150 nm, λ = 100 nm, NA 0.5:

- **Exact model.** A symmetric dipole at $\sigma_c = \lambda/(2p \mathrm{NA})$ keeps its contrast through focus almost unchanged, 0.89 → 0.88 at 300 nm (exactly unchanged for vanishing pole size), while conventional σ = 0.7 drops from 0.37 to 0.15.
- **`KernelPhase`.** The same dipole's contrast collapses to 0.15 already at 100 nm.

Use the legacy model only for on-axis, near-coherent illumination.

<figure markdown="span">

![Contrast versus focus for 90 nm lines at 180 nm pitch: the exact defocus model decays smoothly, the legacy kernel-phase model shows false contrast revivals; two intensity maps versus focus show the same difference.](assets/images/sim/imaging-defocus-model-light.png#gh-light-mode-only)
![Contrast versus focus for 90 nm lines at 180 nm pitch: the exact defocus model decays smoothly, the legacy kernel-phase model shows false contrast revivals; two intensity maps versus focus show the same difference.](assets/images/sim/imaging-defocus-model-dark.png#gh-dark-mode-only)

<figcaption><strong>Through ±400 nm of focus the exact model's contrast decays smoothly; the legacy model's revivals are false.</strong> Simulated 90 nm lines on a 180 nm pitch (F<sub>2</sub> 157.63 nm, NA 0.75, σ 0.7, no flare): the exact model applies the defocus phase inside the pupil for every source point; the legacy <code>kernel_phase</code> option multiplies each mask frequency by one on-axis phase and predicts Talbot-like revivals that partially coherent illumination washes out. <em>Model: defocus / through-focus imaging ✅ (exact, the default; 🔶 legacy KernelPhase, kept for comparison only).</em></figcaption>
</figure>

The same through-focus sweep, run for a conventional fill and a matched dipole on 90 nm lines, is the animation on the [getting-started page](getting-started.md); its resting frame is below.

<figure markdown="span">

![Best focus of 90 nm lines at 180 nm pitch, F2 157.63 nm, NA 0.75: the aerial image and its cut under conventional sigma 0.7 (contrast 0.59) and under an x-dipole (0.90), with the contrast-against-focus curves of both beside them.](assets/images/sim/anim/through-focus-rest-light.png#gh-light-mode-only)
![Best focus of 90 nm lines at 180 nm pitch, F2 157.63 nm, NA 0.75: the aerial image and its cut under conventional sigma 0.7 (contrast 0.59) and under an x-dipole (0.90), with the contrast-against-focus curves of both beside them.](assets/images/sim/anim/through-focus-rest-dark.png#gh-dark-mode-only)

<figcaption><strong>At best focus the dipole already images with more contrast than conventional σ 0.7.</strong> 90 nm lines on a 180 nm pitch at 157.63 nm, NA 0.75: conventional σ 0.7 on the left, an x-dipole at σ<sub>c</sub> ≈ 0.58 in the middle; the curves at right show how each loses contrast with defocus (the animation plays on the getting-started page). <em>Model: defocus / through-focus imaging ✅ · scalar, thin mask, no flare, no resist.</em></figcaption>
</figure>

### Spectral imaging

`compute_multiwavelength(mask, z)` is the exact incoherent sum over wavelengths, $I = \sum_i w_i I_i$, then flare. At every spectral sample $\lambda_i$ it rebuilds the kernels with the cutoff $\mathrm{NA}/\lambda_i$ (the optics' `cutoff_frequency(λ_i)`), the source points at $\sigma \mathrm{NA}/\lambda_i$, the pupil at $\lambda_i$ and the focus $z$ shifted by `optics.chromatic_defocus(λ_i − λ₀)`. Use it for broad or multi-line spectra such as HHG harmonic combs and un-monochromatized beamlines. Two widely separated lines reproduce the weighted sum of two single-line engines to 1e-12.

`compute_polychromatic(mask, z, source, optics)` is the narrow-band approximation 🔶, kept for compatibility: kernels at the centre wavelength, and the focus shifted by `chromatic_defocus` per sample. It is valid for Δλ/λ ≪ 1 (excimer, FEL, monochromatized sources); for the F₂ laser it agrees with the exact per-λ sum to < 1e-4.

<figure markdown="span">

![Contrast versus pitch near the resolution limit for a three-harmonic HHG comb: the exact per-wavelength curve lies between the single-harmonic curves, while the narrow-band approximation is identical to the centre harmonic alone.](assets/images/sim/imaging-hhg-comb-light.png#gh-light-mode-only)
![Contrast versus pitch near the resolution limit for a three-harmonic HHG comb: the exact per-wavelength curve lies between the single-harmonic curves, while the narrow-band approximation is identical to the centre harmonic alone.](assets/images/sim/imaging-hhg-comb-dark.png#gh-dark-mode-only)

<figcaption><strong>The exact path images every harmonic; the narrow-band path only the centre one.</strong> Neon HHG (800 nm driver) filtered to 12.8–14.4 nm keeps harmonics 57, 59 and 61 (grey: each alone). Through reflective EUV optics (NA 0.33, unobscured, σ ≈ 0.05, no flare) the narrow-band path equals q 59 alone; the exact comb lies between the single-harmonic curves. <em>Model: broadband imaging (<code>compute_multiwavelength</code>) ✅ · narrow-band polychromatic (<code>compute_polychromatic</code>) 🔶 (valid for Δλ/λ ≪ 1) · high-harmonic generation ✅ (🔶 power: comb and cutoff exact, driver power assumed).</em></figcaption>
</figure>

### Image normalization (relative intensity)

Aerial images are reported as **relative intensity** by default (`ImageNormalization::ClearField`): the SOCS sum is divided by the exact clear-field intensity of the same illumination, optics, wavelength and focus plane,

```math
\begin{aligned}
I_{\text{rel}}(\mathbf x) &= \frac{I(\mathbf x)}{I_{\text{clear}}}, \\[.6em]
I_{\text{clear}} &= \mathrm{TCC}(0,0) \\[.6em]
&= \sum_s \sum_{\text{cols}} |A(\mathbf f = 0; s)|^2 ,
\end{aligned}
```

computed from the DC row of $A$, so it is exact even when the SOCS sum is truncated. A clear mask therefore images to 1 before flare for every pupil: apodized, obscured (Schwarzschild, High-NA EUV), with a zone plate's efficiency $\eta$, or vector with the radiometric factor on, where the raw clear field is ≈ 1.29 for a dipole at NA 0.9. For unapodized, unobscured scalar pupils with every source point inside the pupil, $I_{\text{clear}} = 1$ and nothing changes.

- **Absolute radiometry** stays available: `clear_field_intensity(z)` returns $I_{\text{clear}}$, and `ImageNormalization::Absolute` skips the division.
- **Spectral sums** normalize by $\sum_i w_i I_{\text{clear},i}$, so wavelengths that transmit more weigh more.
- **Dark field** has no meaningful relative intensity: the pupil blocks the zero order for essentially the whole source ($I_{\text{clear}} < 1$ % of the pupil's peak $|P|^2$, e.g. near-coherent on-axis light through an obscured pupil). These images stay absolute, `kernel_diagnostics(…).normalized` is `false`, and the CLI prints a warning.

The [playground's aerial toy](playground/aerial-image.md) uses the same clear-field convention.

### Flare

Flare is uniform stray light 🔶: the image is blended as $I \leftarrow (1-\phi) I + \phi \bar I$, where $\phi$ is the optic's `flare_fraction()` and $\bar I$ the mean intensity. This is a zeroth-order model, without a point-spread flare kernel.

### Kernel access

`AerialImageEngine::kernels(z)` returns an `Arc<KernelSet>`: the dense n × n frequency-domain kernels (`Fft2D::forward` layout, unit norm), their eigenvalues (already divided by $I_{\text{clear}}$ in the default normalization), the focus plane, the wavelength and the captured energy.

In either normalization mode, `compute(mask, z)` before flare equals $\sum_k \lambda_k |\mathrm{IFFT}(K_k \odot M)|^2$ with those kernels; two tests pin it, `kernels_reproduce_compute` and `absolute_mode_is_relative_times_clear_field`. Python exposes the same set as `SimulationEngine.kernels(focus_nm)` and `kernel_eigenvalues()`. Panel (c) of the figure under [How one image is built](#how-one-image-is-built) is drawn from them.

<details markdown="1">
<summary>Performance — release-build timings of the imaging engine</summary>

`cargo bench -p highuvlith-core` (`benches/aerial_benchmark.rs`), 20 kernels, F₂ 157.63 nm / σ 0.7 / NA 0.75 on 2 nm pixels ("VUV") or 13.5 nm / σ 0.7 through the NA 0.33 Schwarzschild on 1 nm pixels ("EUV"); measured on a shared multi-core workstation, so treat as ±20 %:

| Operation | 128² | 256² | 512² |
|---|---|---|---|
| Engine creation, VUV (source sampling + in-focus kernels) | 0.60 ms | 1.9 ms | — |
| Engine creation, EUV (349 support frequencies × 1,176 source points at 256²) | 3.6 ms | 24 ms | — |
| One image, cached kernels, VUV | 0.56 ms | 2.7 ms | 21 ms |
| One image, cached kernels, EUV | — | 3.0 ms | — |
| 21-plane focus sweep, exact defocus, kernels rebuilt per plane (VUV / EUV) | — | 34 ms / 307 ms | — |
| 21-plane focus sweep, legacy `KernelPhase` (VUV) | — | 28 ms | — |
| Exact per-λ imaging, 5-line comb, kernels rebuilt per line (EUV) | 11 ms | 97 ms | — |

The adaptive sampler costs ≈ 0.3 ms per engine; images from cached kernels are unaffected by the source-point count.

</details>

### Vector imaging

`ImagingModel::Vector(settings)` fills the columns of $A$ with the image-side field components of every mutually incoherent polarization state from [`optics::vector`](../crates/highuvlith-core/src/optics/vector.rs), so $A A^H$ sums $|E_x|^2 + |E_y|^2 + |E_z|^2$ over states. Columns that are identically zero (the second TE/TM state at off-axis source points) are dropped before the decomposition.

The engine copies `optics.reduction()` into `VectorSettings::reduction`, requires `image_index` to equal the optics' immersion index (inherited when left at 1.0; one medium for the defocus phase and the fields), and calls `VectorSettings::validate(NA)`. This side is plumbing, and it is tested: unpolarized light equals the mean of the X and Y states, the image goes to the scalar one at NA 0.1, and the clear field is 1 with the radiometric factor on.

The physics is that module's, graded ✅ Implemented in the matrix with its approximations stated on the [vector imaging page](vector-imaging.md): thin mask, ideal lens without a Jones pupil, no multiple film reflections.

## Stage 5 — Thin film

**✅ Implemented** — the Macleod transfer-matrix stack; details on the [thin-film page](processes/thin-film.md).

[`FilmStack`](../crates/highuvlith-core/src/thinfilm.rs) implements the 2×2 characteristic-matrix method for absorbing multilayers between superstrate and semi-infinite substrate. It gives the reflectance at arbitrary incidence for TE, TM and unpolarized light, and the exact in-film intensity: `intensity_profile()` propagates the tangential fields layer by layer and so includes standing waves, absorption and every interface reflection. For oblique TM it returns the tangential-field intensity |U|², a documented approximation. Standing-wave minima are spaced λ/(2n).

The legacy `standing_wave()` combines only the stack-top reflection with single-layer propagation; it is kept because the MNSL module depends on its numbers.

The figure below follows one exposure from the aerial image through the film into the resist and out of the developer.

<figure markdown="span">

![Five panels along the process pipeline for one exposure: the aerial image of 150 nm lines, the standing-wave exposing intensity through the resist, the banded latent image, the same image smoothed by the bake, and the developed profile at 30 s with fast-marching isochrones and the level-set front.](assets/images/sim/process-pipeline-strip-light.png#gh-light-mode-only)
![Five panels along the process pipeline for one exposure: the aerial image of 150 nm lines, the standing-wave exposing intensity through the resist, the banded latent image, the same image smoothed by the bake, and the developed profile at 30 s with fast-marching isochrones and the level-set front.](assets/images/sim/process-pipeline-strip-dark.png#gh-dark-mode-only)

<figcaption><strong>One exposure, five stages: standing waves band the latent image, the bake smooths it, development opens the spaces.</strong> 150 nm lines at 300 nm pitch are exposed at 157.63 nm (NA 0.75, σ 0.7, 24 mJ/cm²) in 150 nm of the default resist (illustrative, low contrast) on silicon. The bake is a 20/10 nm Gaussian; development includes surface inhibition (rate ratio 0.3 over 15 nm). <em>Model: Hopkins imaging ✅ · thin-film transfer matrix ✅ · volumetric exposure 🔶 · post-exposure bake ✅ · 3D development (fast marching) ✅ · 3D development (level set) ✅ (🔶 first-order front).</em></figcaption>
</figure>

## Stage 6 — Resist

**🔶 Simplified** — two exposure paths, depth-averaged and volumetric; the 3D development solvers are ✅ Implemented.

<!-- huv-table: stack -->

| Variant | Grade | Dominant approximation | Details |
|---|---|---|---|
| Resist (2D) | 🔶 Simplified | depth-averaged dose; centre-row vertical develop | [Resist models](processes/resist-models.md) |
| Resist (volumetric) | 🔶 Simplified | separable I_aer × S(z); lateral-mean bleaching; 3D development ✅ | [Volumetric exposure](processes/volumetric-exposure.md) |

The **depth-averaged 2D path** ([resist models](processes/resist-models.md)) applies Dill exposure with a single Beer–Lambert coupling scalar (no z-resolved dose), separable-Gaussian PEB acid diffusion, and Mack or threshold development. It etches only the centre row, vertically: no lateral front, no sidewall profile.

```math
\begin{aligned}
m(x,y) &= e^{-C \cdot \mathrm{dose} \cdot I_{\mathrm{eff}}}, \\[.6em]
R(m) &= R_{\max}\frac{(a{+}1)(1{-}m)^n}{a + (1{-}m)^n} + R_{\min}, \\[.6em]
a &= \frac{n+1}{n-1}(1-m_{th})^n
\end{aligned}
```

At the singularity n → 1 an explicit guard falls back to linear interpolation.

The **volumetric path** ([volumetric exposure](processes/volumetric-exposure.md)) builds the full (x, y, z) latent image under a separable approximation, $I(x,y,z) = I_{\mathrm{aer}}(x,y; d_0 + z/n_r) \times S(z)$. The lateral aerial image is refocused paraxially into the resist, and $S(z)$ is the exact transfer-matrix `intensity_profile`, so standing waves are counted once, exactly. Bleaching is split-step Dill with the laterally averaged PAC.

Development is a per-column threshold, a 3D fast-marching etch front (both with a frozen rate field during development), or a level-set moving boundary, which re-evaluates the rate at the front at every step (phenomenological developer ageing and loading).

## Stage 7 — Metrics

**✅ Implemented** — sub-pixel CD, ILS, NILS and MEEF; the dose-aware process window is 🔶 Simplified.

- [metrics.rs](../crates/highuvlith-core/src/metrics.rs) measures the threshold-crossing CD with sub-pixel interpolation (`measure_cd`, `measure_cd_2d`), the normalized image log-slope (`nils`), `image_contrast` and `mtf_from_image`; on volumetric results, `cd_at_z`, `sidewall_angle_deg` and `aspect_ratio`.
- [process.rs](../crates/highuvlith-core/src/process.rs) sweeps dose × focus for Bossung curves, DOF and exposure latitude with a constant-threshold resist.

Both are documented on the [metrics and process-window page](metrics-and-process-window.md).

## Model coverage

The imaging engine's own settings are `ImagingSettings` in Rust and keyword arguments of `SimulationEngine` in Python:

<!-- huv-table: fields -->

| Field | Unit | Default | Used by | Status |
|---|---|---|---|---|
| `max_kernels` | count | 48 (Rust) | SOCS truncation; Python's `SimulationEngine` takes 30, the `simulate_*` functions and the CLI 20 | live |
| `kernel_energy_fraction` | 0–1 | 1.0 | energy cut on the eigenvalue sum; 1.0 = none | live |
| `source_points_per_axis` | count | adaptive | a number sets a plain n × n midpoint grid instead of the adaptive lattice; `1` = coherent | live |
| `defocus_model` | enum | `Exact` | the other choice is the legacy `KernelPhase` 🔶 | live |
| `imaging_model` | enum | `Scalar` | the other choice is `Vector(VectorSettings)` | live |
| `kernel_cache_capacity` | count | 32 | LRU cache of kernel sets per (focus, λ) | live |
| `normalization` | enum | `ClearField` | the other choice is `Absolute` | live |

## Usage

### Python

The engine precomputes the kernels once; every focus plane, dose or mask afterwards reuses them.

<!-- verify-example -->
```python
import highuvlith as huv

source = huv.SourceConfig.f2_laser(0.7)
optics = huv.OpticsConfig(numerical_aperture=0.75)
mask = huv.MaskConfig.line_space(65.0, 180.0)
engine = huv.SimulationEngine(source, optics, mask, grid=mask.commensurate_grid(256))
d = engine.imaging_diagnostics()
image = engine.compute_aerial_image(focus_nm=0.0)
print(
    f"{d['num_kernels']} kernels capture {d['captured_energy_fraction']:.4f} "
    f"of the TCC trace from {d['num_source_points']} source points; "
    f"contrast {image.image_contrast():.3f}"
)
```

???+ success "Output"

    ```text
    9 kernels capture 1.0000 of the TCC trace from 1176 source points; contrast 0.454
    ```

### CLI and TOML

`highuvlith simulate --config examples/sim.toml` runs the same stages from a TOML file. The tables `[source]`, `[optics]`, `[mask]`, `[grid]` and `[process]` map one-to-one onto the stages above. `[imaging]` carries the engine settings of the coverage table: `max_kernels`, `kernel_energy_fraction`, `defocus_model` and the `[imaging.vector]` sub-table.

Keys are documented on the [configuration page](configuration.md); the transcript of the canonical run is on the [CLI page](cli.md).

## Limits

- **Thin mask everywhere.** No mask 3D / EMF: every order leaves the mask with the illumination's amplitude and phase.
- **Flare is a constant fraction** of the mean intensity, not a point-spread kernel.
- **Scalar imaging is 🔶 at NA ≳ 0.8.** Switch to [vector mode](vector-imaging.md), which is exact for the thin mask and an ideal lens.
- **The field is periodic.** A mask is imaged as one period of an infinite array; incommensurate pitches alias.
- **Focus inside the resist** uses the volumetric path's paraxial z/n mapping, not the pupil's medium index.
- **Resist chemistry is simplified** on both paths: no z-resolved dose on the 2D path, a separable latent image on the volumetric one, a frozen rate field during development except for the level set's phenomenological ageing and loading factors.

<details markdown="1">
<summary>Validation — 32 tests pin the claims on this page</summary>

<!-- huv-table: stack -->

| Claim | Test | Tolerance |
|---|---|---|
| With every kernel kept, the SOCS image equals an independent direct Abbe summation (no support truncation, no eigendecomposition), in focus and defocused, for conventional (dense-TCC path), dipole (Gram path) and annular illumination with coma + spherical on an attenuated PSM | `socs_equals_abbe_*` ([imaging_validation.rs](../crates/highuvlith-core/tests/imaging_validation.rs)) | ≤ 1e-8 relative (measured 2e-16 – 7e-15) |
| Dense-TCC, Gram and randomized paths agree | `test_all_decomposition_paths_agree`, `test_truncated_randomized_matches_dense_leading_pairs` | randomized within its theoretical bound |
| σ = 0.7 resolves a pitch between λ/(NA(1+σ)) and λ/NA; coherent light and pitches below λ/(NA(1+σ)) give a uniform image | `partial_coherence_resolves_beyond_coherent_cutoff` | contrast ≈ 0.48 / < 1e-9 |
| Off-axis depth of focus: a matched dipole is focus-invariant, the legacy KernelPhase misstates it | `dipole_two_beam_imaging_is_focus_invariant`, `legacy_kernel_phase_misstates_off_axis_depth_of_focus` | — |
| Coherent grating image equals $\lvert c_0 + (c_1 e^{i2\pi x/p} + c_{-1} e^{-i2\pi x/p}) e^{i\Phi_z}\rvert^2$ with the exact defocus phase | `test_coherent_three_beam_image_closed_form` ([analytical_validation.rs](../crates/highuvlith-core/tests/analytical_validation.rs)) | 1e-12 pixel by pixel |
| Clear field is unity at any defocus; images are non-negative; symmetric mask and source give a symmetric image; defocus is symmetric for aberration-free optics; the non-paraxial phase reduces to the paraxial one at low NA | `clear_field_is_unity_at_any_defocus`, `images_are_non_negative`, `symmetric_mask_and_source_give_symmetric_image`, `defocus_is_symmetric_for_aberration_free_optics`, `nonparaxial_defocus_reduces_to_paraxial_at_low_na` | ≤ 3e-3 at NA 0.1 |
| Immersion resolves a 90 nm pitch at 193 nm that dry NA 0.93 cannot; the water defocus phase reproduces the closed-form coherent image; NA ≥ n is rejected; vector mode inherits the immersion index | `immersion_resolves_a_pitch_dry_optics_cannot`, `immersion_defocus_uses_the_medium_index`, `engine_rejects_na_above_the_medium_index`, `vector_imaging_inherits_the_immersion_index` ([imaging_optics_presets.rs](../crates/highuvlith-core/tests/imaging_optics_presets.rs)) | 1e-12 |
| NA 0.55 (obscured) resolves an 18 nm pitch NA 0.33 cannot; obscured pupil + on-axis light is dark field (absolute); clear field = 1 for apodized / Schwarzschild / obscured High-NA / zone-plate pupils with $I_{\text{clear}}$ matching an independent $\sum_s w_s\lvert P(s)\rvert^2$ | `high_na_resolves_a_pitch_below_the_nxe_limit`, `obscured_pupil_with_on_axis_light_is_dark_field`, `lossy_pupils_image_a_clear_field_to_exactly_one` | 1e-12 |
| The per-λ sum equals the weighted sum of single-line engines; narrow-band per-λ matches `compute_polychromatic` | `multiwavelength_equals_weighted_sum_of_single_line_engines`, `narrow_band_multiwavelength_matches_polychromatic` | 1e-12 / < 1e-4 |
| `compute` equals the kernel sum in both normalization modes | `kernels_reproduce_compute`, `absolute_mode_is_relative_times_clear_field` | 1e-12 |
| Through-focus batches equal single calls; concurrent use is deterministic; the 1 GiB memory guard fires | `through_focus_batch_matches_single_calls`, `concurrent_use_is_deterministic`, the `PupilSamplingTooDense` test | bit-identical |
| Source sampling error against fine-quadrature Abbe references over σ and pitch sweeps | [tests/imaging_source_sampling.rs](../crates/highuvlith-core/tests/imaging_source_sampling.rs) | ≤ 0.0031 (KrF σ sweep), ≤ 0.019 (σ ≈ 0.05 pitch sweeps), monotone |
| Contrast of 1:1 lines over six pitch sweeps against an exact source integral | [test_source_sampling.py](../tests/python/test_source_sampling.py) | ≤ 0.010 (σ 0.5–0.9), ≤ 0.020 (σ 0.3); ≤ 0.0015 with 151 × 151 points and every kernel |
| Gram/products vs naive; eigen-reconstruction on random, degenerate, diagonal, block-coupled and rank-deficient-with-noise matrices; randomized eigenpairs on a known decaying spectrum | [math/linalg.rs](../crates/highuvlith-core/src/math/linalg.rs) unit tests | ~1e-14 reconstruction |
| Standing-wave node spacing λ/(2n); Fresnel reflectance, Brewster angle, quarter-wave AR | `test_intensity_profile_standing_wave_period`, the analytical validation suite, property-based tests | analytic |

</details>

<details markdown="1">
<summary>Changes — behaviour that differs from the first engine, with the audit-log entries</summary>

Every item is recorded in the [capability matrix's change log](capability-matrix.md#audit-log).

- **Mask-frequency support.** Up to v1 the support stopped at NA/λ, which made the whole $k_1 < 0.5$ partial-coherence regime impossible: a 160 nm pitch at λ = 100 nm, NA 0.5, σ 0.7 imaged with contrast 0 and now images at ≈ 0.48.
- **Defocus.** The first engine applied one on-axis paraxial phase per mask frequency; it survives as the opt-in `DefocusModel::KernelPhase` (see the defocus figures above).
- **Eigensolver.** nalgebra 0.33's complex `SymmetricEigen` returned an orthonormal but wrong eigenbasis on defocused TCCs (reproducing the TCC only to ~1e-5) and is not used; the in-tree Hermitian solver reconstructs it to ~1e-14.
- **Source sampling.** The axis-aligned source grid produced a spurious +0.013 contrast blip at σ = 0.74 in a KrF σ sweep (reference 0.0035) and stair steps in near-coherent pitch sweeps; the rotated lattice removes them (table in "Source sampling in depth"). The rotated lattice costs ≈ 20 % more source points, so kernel builds are ≈ 20–25 % slower than before it; engine creation was 0.28 / 1.49 ms (VUV) and 2.9 / 20.0 ms (EUV) at 128² / 256² before the change.
- **Dipole.** `IlluminationShape::Dipole` rendered a single pole before 2026-09-30; dipole results computed before the fix used one pole.
- **The v1 engine** (31 × 31 source grid, in-pupil support only, deflated power iteration) took 0.06 / 1.7 ms to create and 0.61 / 6.2 ms per image at 128² / 256² (VUV) — faster to build at 128² only because it kept 5 mask frequencies where the physics needs 13; the per-image speed-up of the current engine comes from the batched, row-pruned FFT.

</details>

## References

- H. H. Hopkins, "On the diffraction theory of optical images," *Proc. R. Soc. Lond. A* **217**, 408–432 (1953).
- N. Cobb, "Fast optical and process proximity correction algorithms for integrated circuit manufacturing," PhD thesis, UC Berkeley (1998) — SOCS decomposition.
- N. Halko, P.-G. Martinsson, J. A. Tropp, "Finding structure with randomness: probabilistic algorithms for constructing approximate matrix decompositions," *SIAM Review* **53**(2), 217–288 (2011) — randomized range finder.
- F. H. Dill et al., "Characterization of positive photoresist," *IEEE Trans. Electron Devices* **22** (1975).
- C. A. Mack, "Development of positive photoresists," *J. Electrochem. Soc.* **134** (1987).
- H. A. Macleod, *Thin-Film Optical Filters*, 4th ed. — characteristic matrices.

**Read next:** [Optical systems](optics.md) · related: [Vector imaging](vector-imaging.md) · [Masks](masks.md) · [Processes](processes/index.md) · [matrix rows](capability-matrix.md#core-imaging)
