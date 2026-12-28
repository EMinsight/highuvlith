---
description: "Multi-beam interference and two-photon voxel writing in highuvlith: the vector-component superposition of N plane waves on a 3D grid, refraction-invariant periods, one- and two-photon Dill kinetics, the Gaussian two-photon focus, and the approximations stated at each step."
---

# Interference & two-photon

**Status:** ✅ Implemented (🔶 two-photon, scalar absorption) — analytic vector N-beam superposition; scalar absorption, no interface Fresnel coefficients or vector focusing · [matrix](../capability-matrix.md#deep-layer-and-non-projection-processes)

<p class="huv-lead">Interference lithography superposes a few coherent plane waves whose stationary lattice exposes a whole periodic structure in one shot. Two-photon writing scans a femtosecond focus whose I² absorption confines a sub-diffraction voxel. <code>interference.rs</code> evaluates both on a <code>Grid3D</code> for the z-resolved bake and development tiers. Use it for lattice geometry and fill fractions, not for interface or focusing effects.</p>

<div class="huv-physics" markdown>

<!-- interference-beam-geometry -> processes/interference-volumetric.md -->
<figure markdown="span">

![Three panels of interference beams entering a resist of index 1.6: two beams at ±30°, whose transverse wavevector is equal on both sides of the interface, write lines; three at azimuths 0°, 120° and 240° write a hexagonal lattice; a central beam and three at 60° write a 3D lattice.](../assets/images/diagrams/interference-beam-geometry-light.svg#gh-light-mode-only)
![Three panels of interference beams entering a resist of index 1.6: two beams at ±30°, whose transverse wavevector is equal on both sides of the interface, write lines; three at azimuths 0°, 120° and 240° write a hexagonal lattice; a central beam and three at 60° write a 3D lattice.](../assets/images/diagrams/interference-beam-geometry-dark.svg#gh-dark-mode-only)

<figcaption><strong>Two, three or four beams write a 1D, 2D or 3D lattice.</strong> The differences between the beams' wavevectors set the lattice. Beams at one common angle do not differ along z, so (a) and (b) are the same at every depth; the centre beam makes (c) repeat in depth too. The beams are ideal plane waves at the engine figure's angles and index. <em>Schematic, not to scale.</em></figcaption>
</figure>

<!-- huv-table: stack -->
| What is modelled | Grade | Dominant approximation | Details |
|---|---|---|---|
| Multi-beam interference / two-photon | ✅ Implemented (🔶 two-photon, scalar absorption) | ideal infinite plane waves; scalar per-beam decay | [The field](#the-field-and-its-period) |
| Post-exposure bake (anisotropic Gaussian) | ✅ Implemented | constant lateral D (optional on these volumes) | [Volumetric exposure](volumetric-exposure.md#post-exposure-bake) |
| 3D development (fast marching) | ✅ Implemented | static rate field | [Volumetric exposure](volumetric-exposure.md#development-tier-2-fast-marching) |
| Two-grating EUV interference lithography | 🔶 Simplified | ideal TE beams from thin-mask ±m orders | [Talbot](talbot.md#two-grating-euv-interference) |
| Not modelled | — | interface Fresnel transmission, substrate reflection, vector focusing, polymerization dynamics | [Limits](#limits) |

**Same thing elsewhere:** Python `huv.simulate_interference(...)` · CLI `highuvlith deep --config examples/interference.toml` · TOML `[deep] preset = "four_beam_umbrella"` · GUI not exposed · physics → [Volumetric exposure](volumetric-exposure.md)

</div>

## How it works

Both processes give volumetric latent images. The field of the beams, or the trail of the scanned focus, is evaluated on a `Grid3D` and returned as a volume of photo-active compound (PAC) for the z-resolved bake and development tiers.

<details markdown="1">
<summary>Flowchart — from the beams, or the focus, to the developed lattice</summary>

```mermaid
flowchart TD
    A["Coherent laser, split<br/>into N plane waves"] --> B["Refraction (Snell): air-side<br/>to in-resist angle"]
    B --> C["Field per component E_c(r),<br/>absorption a_i(z) per beam"]
    C --> D["I(r) = Σ_c |E_c|²<br/>on a Grid3D"]
    D --> E["Kinetics: m = exp(−C·D·I)<br/>or exp(−C·D·I²)"]
    A2["Femtosecond laser and<br/>objective: GaussianFocus"] --> B2["Scan along a path"]
    B2 --> C2["Accumulate I² per voxel<br/>(write_voxels)"]
    C2 --> E2["voxels_to_pac<br/>m = exp(−c₂ E)"]
    E --> F["Volumetric bake and development:<br/>depth map, fast marching<br/>or level set"]
    E2 --> F
```

</details>

<!-- interference-lattice -> processes/interference-volumetric.md -->
<figure markdown="span">

![Three exposure maps from multi-beam interference: parallel lines from two beams, a hexagonal dot lattice from three beams, and a vertical slice through the three-dimensional lattice written by four beams.](../assets/images/sim/interference-lattice-light.png#gh-light-mode-only)
![Three exposure maps from multi-beam interference: parallel lines from two beams, a hexagonal dot lattice from three beams, and a vertical slice through the three-dimensional lattice written by four beams.](../assets/images/sim/interference-lattice-dark.png#gh-dark-mode-only)

<figcaption><strong>Two beams write lines, three a hexagonal lattice, four a 3D lattice.</strong> Coherent 200 nm beams recorded in a resist of index 1.6 as a Dill latent image (exposed fraction 1 − m): lines and the hexagonal lattice at a 30° air-side half-angle (top slice), and the four-beam umbrella (60°) cut in x–z. <em>Model: multi-beam interference ✅ (🔶 per-beam scalar absorption; single-exposure Dill kinetics).</em></figcaption>
</figure>

### The field and its period

Each beam is an ideal infinite plane wave with a real unit polarization $\hat\varepsilon_i \perp \hat{\mathbf{k}}_i$. The field is summed per Cartesian component $c \in \lbrace x,y,z\rbrace$, which captures the contrast that beams outside a common plane lose because their polarizations do not match:

```math
\begin{aligned}
E_c(\mathbf{r}) &= \sum_i A_i\, a_i(z)\, \hat\varepsilon_{i,c}\, \exp\!\Big(i\big(\tfrac{2\pi n}{\lambda_\mathrm{vac}}\, \hat{\mathbf{k}}_i \cdot \mathbf{r} + \phi_i\big)\Big) \\[.6em]
I(\mathbf{r}) &= \sum_c |E_c(\mathbf{r})|^2
\end{aligned}
```

**Absorption.** The amplitude of each beam decays along its own slanted path, $a_i(z) = e^{-\alpha z / (2\hat k_{z,i})}$, so its intensity falls as $e^{-\alpha z/\hat k_{z,i}}$. The depth $z$ runs down into the resist, and a beam with $\hat k_{z,i} \le 0$ is not attenuated.

**The period of two beams does not depend on the resist.** The presets take the *air-side* half-angle $\theta_\mathrm{air}$ and refract it into the resist by Snell's law, $n \sin\theta_\mathrm{med} = \sin\theta_\mathrm{air}$. The transverse wavevector inside the medium sets the fringe period:

```math
\Lambda = \frac{\lambda_\mathrm{vac}/n}{2\sin\theta_\mathrm{med}} = \frac{\lambda_\mathrm{vac}}{2\,n\sin\theta_\mathrm{med}} = \frac{\lambda_\mathrm{vac}}{2\sin\theta_\mathrm{air}}
```

Refraction bends the beams toward the normal exactly as much as the wavelength shrinks in the medium. The index drops out, and the printed pitch follows from the air-side geometry alone; Figure 1 (a) marks the conserved transverse wavevector. The *depth* structure of a 3D lattice does depend on $n$.

### Exposure kinetics

The kinetics map intensity to normalized PAC, from $m = 1$ (unexposed) to $m \to 0$ (consumed):

```math
m = e^{-C\,D\,I} \ \text{(one-photon)}, \qquad m = e^{-C\,D\,I^2} \ \text{(two-photon)}
```

The quadratic dependence is what confines two-photon polymerization below the diffraction limit.

**The fill fraction** is the share of voxels with $m$ below a threshold, `iso_surface_fill_fraction(pac, threshold)`: the written part of the lattice, and the quantity that photonic-crystal design tunes. Figure 3 (a) sweeps it against the dose for both kinetics. At low dose two photons fill more, not less: one beam of the umbrella alone has $I = 1$, the four together exceed that over 94 % of the volume, and there $I^2 > I$. The curves cross at $D = \ln 2 / C \approx 1.4$, the dose that puts the threshold $m = 0.5$ at $I = 1$.

### The two-photon voxel

The serial writer models the focus as a Gaussian beam [5] of waist $w_0$ and Rayleigh length $z_R$:

```math
\begin{aligned}
z_R &= \frac{\pi w_0^2\, n}{\lambda_\mathrm{vac}}, \qquad w(z) = w_0\sqrt{1 + (z/z_R)^2} \\[.6em]
I(r,z) &= \Big(\frac{w_0}{w(z)}\Big)^2 e^{-2r^2/w(z)^2}
\end{aligned}
```

Each point of the scan path adds a dose $\propto I^2$ to every voxel. **The focus is scalar and paraxial**, without the vector effects of high-NA focusing, and the voxel writer (`write_voxels`) exists in Rust only. The focus of Figure 3 (b, c) has $w_0 = 200$ nm at 800 nm in $n = 1.5$, so $z_R$ is 0.24 µm; with $w_0 = 800$ nm it would be 3.77 µm. On the axis $I^2$ falls to half its peak at $\sqrt{\sqrt2 - 1} \approx 0.64$ of the distance at which $I$ does.

<!-- interference-fill-voxel -> processes/interference-volumetric.md -->
<figure markdown="span">

![Three panels: the fill fraction of a four-beam interference lattice rising with dose for one- and two-photon kinetics; the squared intensity of a 200 nm Gaussian focus in the r-z plane with its beam envelope; on-axis intensity and intensity squared against z, the latter narrower.](../assets/images/sim/interference-fill-voxel-light.png#gh-light-mode-only)
![Three panels: the fill fraction of a four-beam interference lattice rising with dose for one- and two-photon kinetics; the squared intensity of a 200 nm Gaussian focus in the r-z plane with its beam envelope; on-axis intensity and intensity squared against z, the latter narrower.](../assets/images/sim/interference-fill-voxel-dark.png#gh-dark-mode-only)

<figcaption><strong>Dose sets the fill; I² kinetics shrink the voxel.</strong> (a) In the engine's umbrella lattice (C = 0.5) two photons fill more below dose 1.4: I² exceeds I over 94 % of it. (b, c) The scalar Gaussian focus, w₀ = 200 nm at 800 nm in n = 1.5, is drawn from closed-form formulas, not by the engine, whose voxel writer is Rust-only. <em>Model: multi-beam interference ✅ (🔶 two-photon kinetics, per-beam scalar absorption).</em></figcaption>
</figure>

## Process regime

| Parameter | Typical value | References |
|---|---|---|
| Resists | SU-8 and thick negative epoxies (interference); acrylates and IP-series photopolymers (two-photon) | [1, 2] |
| Thickness | films of 0.5–100 µm; mm-scale two-photon volumes | [1, 2] |
| Wavelengths | 325–532 nm, continuous or pulsed (interference); 780–800 nm femtosecond pulses (two-photon) | [1, 3] |
| Period | Λ = λ/(2 sin θ_air), down to ~λ/2 | [4] |
| Two-photon voxel | ~100–200 nm lateral, elongated ~3× along the axis | [3] |
| Dose control | dose and threshold tune the fill fraction, which sets the band structure of a photonic crystal | [1] |
| Post-process | development of the unexposed regions (negative tone); optional inversion (Si double templating) | [1] |

## What the code provides

The module is [`interference.rs`](../../crates/highuvlith-core/src/interference.rs), and [`api.py`](../../python/highuvlith/api.py) wraps its three presets. They take the **air-side** half-angle and apply Snell's law themselves; the absorption is 0 unless you set it.

<!-- huv-table: fields -->

| Item | What it gives |
|---|---|
| `PlaneWave` | one beam: direction `k_hat` (normalized; a zero vector is an error), amplitude, phase, and a polarization that must be a unit vector orthogonal to `k_hat` within 1e-6 |
| `InterferenceSetup` | the beams, the vacuum wavelength, the index and the absorption; `intensity()` evaluates I(r) at every voxel of a `Grid3D` |
| `two_beam` | two TE beams at ±θ_med in the x–z plane: lines of period λ/(2 sin θ_air) |
| `three_beam_hex` | azimuths 0°, 120° and 240° with azimuthal TE polarization: a C₃-symmetric hexagonal lattice |
| `four_beam_umbrella` | a central beam along +z, polarized along x, and the umbrella around it: an FCC-like 3D lattice [1] |
| `ExposureKinetics`, `expose` | the one- or two-photon PAC map of an intensity volume |
| `iso_surface_fill_fraction` | the written fraction |
| `GaussianFocus`, `write_voxels`, `voxels_to_pac` | the scanned two-photon writer (Rust only): every voxel accumulates `exposure_per_point` × I(r, Δz)² per point of the path, then m = e^(−c₂E) |

**Bake and development.** The PAC volume feeds the tiers of [Volumetric exposure](volumetric-exposure.md): an optional bake, then a depth map, fast marching or the level set. The lattice is not periodic over an arbitrary grid span. Develop it with reflecting lateral edges, the default of `develop_fast_marching`, unless the grid covers a whole number of lattice periods.

**Two-grating EUV interference.** `TwoGratingInterference::to_interference_setup` in [`talbot.rs`](../../crates/highuvlith-core/src/talbot.rs) returns an `InterferenceSetup` of two TE beams at ±θ_med, with sin θ = mλ/p and amplitudes from the m-th-order efficiencies of the gratings. This module then evaluates the fringes of period p/(2m); see [Talbot lithography](talbot.md#two-grating-euv-interference).

What consumes each stored field:

<!-- huv-table: fields -->

| Field | Used by | Status |
|---|---|---|
| `PlaneWave.k_hat` | the phase, and the length of the absorption path | live |
| `PlaneWave.amplitude` | the field sum | live |
| `PlaneWave.phase_rad` | the phase of the carrier, which shifts the lattice | live |
| `PlaneWave.polarization` | its projection on each component of the field | live |
| `InterferenceSetup.wavelength_vacuum_nm` | the spatial frequency 2πn/λ | live |
| `InterferenceSetup.medium_index` | the spatial frequency 2πn/λ, and Snell's law when a preset is built | live |
| `InterferenceSetup.absorption_per_nm` | the decay a_i(z) of each beam | live |
| `GaussianFocus.waist_nm`, `GaussianFocus.wavelength_nm`, `GaussianFocus.medium_index` | w(z), z_R and `intensity_at` | live |
| Fresnel coefficients of the interface, substrate reflection | — | planned |
| threshold and diffusion kinetics of polymerization | — | planned |

## Use it in Python

**Default scene:** four-beam umbrella, 355 nm in n = 1.67, 40° air-side, 2 µm cube.

`simulate_interference` runs the three presets and returns a `VolumetricResult` for the bake and development functions of [Volumetric exposure](volumetric-exposure.md#use-it-in-python). The example prints the written fraction of the umbrella lattice and the earliest fast-marching arrival:

<!-- verify-example -->
```python
import highuvlith as huv

pac = huv.simulate_interference(
    "four_beam_umbrella", wavelength_nm=355.0, n_medium=1.67, half_angle_deg=40.0,
    nx=64, ny=64, nz=32, x_span_nm=2000.0, y_span_nm=2000.0, z_span_nm=2000.0,
    dose_scale=1.0, dill_c=0.5, two_photon=False,
)
fill = (pac.values < 0.5).mean()  # written fraction at threshold 0.5
times = huv.develop_fast_marching(pac, huv.ResistConfig(model="threshold"),
                                  pixel_xy_nm=2000.0 / 64, pixel_z_nm=2000.0 / 32)
print(f"written fraction {fill:.3f} at m < 0.5")
print(f"earliest developer arrival {times.values.min():.3f} s")
```

???+ success "Output"

    ```text
    written fraction 0.892 at m < 0.5
    earliest developer arrival 0.031 s
    ```

## CLI and TOML

[`highuvlith deep`](../cli.md#deep) with `[deep] mode = "interference"` runs one preset; [`examples/interference.toml`](../../examples/interference.toml) writes the lines of two beams, and [Configuration](../configuration.md#mode-interference) lists every key.

<!-- huv-table: fields -->

| Keys | Meaning |
|---|---|
| `preset` | `"two_beam"`, `"three_beam_hex"` or `"four_beam_umbrella"` |
| `half_angle_deg`, `n_medium` | the air-side half-angle, and the resist index that Snell's law uses |
| `two_photon`, `dose_scale`, `dill_c`, `fill_threshold` | kinetics, dose and the threshold of the fill fraction |
| `nz`, `z_span_nm` | the vertical grid; the wavelength comes from `[source]`, the lateral grid from `[grid]` |

**What it reports.** The fringe period λ/(2 sin θ_air), which for the hexagonal and umbrella presets is the reference scale of one pair of beams, the PAC range and the fill fraction. `--output foo.png` writes the PAC slice at mid-depth.

<details markdown="1">
<summary>Rust</summary>

The full API includes custom sets of `PlaneWave` and the two-photon voxel writer, which have no Python or CLI surface:

```rust
use highuvlith_core::interference::{
    expose, iso_surface_fill_fraction, ExposureKinetics, InterferenceSetup,
};
use highuvlith_core::types::Grid3D;

// Campbell-style FCC-like lattice: 355 nm in SU-8 (n = 1.67), 40 deg air-side.
let mut setup = InterferenceSetup::four_beam_umbrella(355.0, 1.67, 40.0)?;
setup.absorption_per_nm = 1e-5;

let mut grid = Grid3D::<f64>::new(
    128, 128, 64,
    (0.0, 2_000.0), (0.0, 2_000.0), (0.0, 5_000.0), // nm
)?;
setup.intensity(&mut grid);

let pac = expose(&grid, 1.0, 0.5, ExposureKinetics::OnePhoton);
let fill = iso_surface_fill_fraction(&pac, 0.5);
// `pac` feeds volumetric::develop_fast_marching or develop_level_set.
```

```rust
use highuvlith_core::interference::{voxels_to_pac, write_voxels, GaussianFocus};

// Two-photon writer: 800 nm fs focus, 200 nm waist, scanning a line of voxels.
let focus = GaussianFocus { waist_nm: 200.0, wavelength_nm: 800.0, medium_index: 1.5 };
let path: Vec<_> = (0..10).map(|i| (i as f64 * 300.0, 0.0, 0.0)).collect();
write_voxels(&mut grid, &focus, &path, 10.0); // accumulates I^2
let pac = voxels_to_pac(&grid, 5.0);
```

</details>

## Limits

- **Beams:** ideal infinite plane waves. There is no envelope and no pointing or phase jitter; every beam fills the whole grid.
- **Interfaces:** no Fresnel transmission coefficients between air and resist, and no substrate reflection, which in a real film adds a standing-wave term.
- **Absorption:** a scalar decay per beam, not a self-consistent solution in an absorbing medium.
- **Two-photon focus:** scalar and paraxial. The simulated voxel lacks the polarization-dependent asymmetry of real 1.4-NA writing.
- **Kinetics:** dose-integrated Dill forms, without the threshold dynamics of polymerization, diffusion or oxygen inhibition.

<details markdown="1">
<summary>Validation — 14 core tests, 2 Python tests, 1 CLI test</summary>

The closed forms (period, visibility, absorption decay, the voxel of a Gaussian beam) are pinned in [`interference.rs`](../../crates/highuvlith-core/src/interference.rs).

<!-- huv-table: fields -->

| Test | What it pins | Tolerance |
|---|---|---|
| `test_two_beam_period_and_index_invariance` | the fringe period is λ/(2 sin θ_air) = 200 nm, and identical for n = 1.0 and n = 1.7 | one pixel; 1e-9 |
| `test_two_beam_visibility_unity` | equal TE beams give visibility 1 with a near-zero null | 1e-6 |
| `test_two_beam_absorption_decays_exponentially` | the ratio of x-averaged intensities is e^(−αΔz/cos θ) | 1e-9 |
| `test_three_beam_hex_c3_symmetry` | equal magnitudes of the pairwise fringe wavevectors | 1e-9 |
| `test_four_beam_umbrella_shape`, `test_intensity_non_negative` | the set of beams; positivity | 1e-12 |
| `test_expose_two_photon_sharper_than_one_photon` | m is e^(−CDI) or e^(−CDI²) | 1e-12 |
| `test_gaussian_focus_waist_and_two_photon_falloff` | w(z_R) = w₀√2, I(z_R) = 1/2 on the axis; the two-photon exposure falls 4× at z_R | 1e-9 |
| `test_write_voxels_peak_at_focus_and_fill_fraction` | the exposure peaks in the voxel of the focus; a small, positive fill fraction | 1e-12 |
| `test_planewave_zero_k_rejected`, `test_planewave_normalizes_non_unit_k`, `test_planewave_non_unit_polarization_rejected`, `test_planewave_non_orthogonal_polarization_rejected`, `test_invalid_preset_parameters` | the guards of the constructors | — |

- **Python:** in `tests/python/test_volumetric.py`, `test_interference_two_beam_period` measures a period of 200 nm by FFT, and `test_interference_two_photon_less_consumed` checks that two-photon kinetics consume the brightest voxels more completely.
- **CLI:** `test_parse_interference_config` in `commands/deep.rs`.

</details>

## References

1. M. Campbell, D. N. Sharp, M. T. Harrison, R. G. Denning and A. J. Turberfield, "Fabrication of photonic crystals for the visible spectrum by holographic lithography," *Nature* **404**, 53–56 (2000).
2. S. Maruo and J. T. Fourkas, "Recent progress in multiphoton microfabrication," *Laser Photonics Rev.* **2**, 100–111 (2008).
3. S. Kawata, H.-B. Sun, T. Tanaka and K. Takada, "Finer features for functional microdevices," *Nature* **412**, 697–698 (2001).
4. S. R. J. Brueck, "Optical and interferometric lithography — nanotechnology enablers," *Proc. IEEE* **93**, 1704–1721 (2005).
5. B. E. A. Saleh and M. C. Teich, *Fundamentals of Photonics* (Wiley): the Gaussian beam.

**Where next:** ← [Grayscale](grayscale.md) · [Talbot lithography](talbot.md) → · Related: [Volumetric exposure](volumetric-exposure.md) · [LIGA deep X-ray](liga-deep-xray.md) · [Alternatives to projection](../future/alternative-patterning.md) · [Configuration](../configuration.md#mode-interference)
