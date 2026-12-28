---
description: "Grayscale lithography in highuvlith: the log-linear contrast curve and its exact inverse, continuous-transmittance mask synthesis imaged through the real diffraction engine, and the fast 2.5D height map — with the standing-wave and development physics it leaves to the volumetric path."
---

# Grayscale

**Status:** 🔶 Simplified — the fast 2.5D height map is a closed-form per-pixel contrast curve with no standing waves, bake or lateral development; the volumetric path captures those · [matrix](../capability-matrix.md#resist-and-development)

<p class="huv-lead">Binary lithography prints edges; grayscale prints surfaces: a continuous-tone mask varies the dose, and the resist clears to a depth that follows it. <code>grayscale.rs</code> provides the contrast curve with its exact inverse, mask synthesis through the real diffraction engine and a fast 2.5D height map. Use it for first-order relief design; verify standing waves and bake on the volumetric path.</p>

<div class="huv-physics" markdown>

<!-- grayscale-mechanism -> processes/grayscale.md -->
<figure markdown="span">

![Four panels in a row: a continuous-tone mask transmittance T(x), the band-limited local dose D(x) it images to, the log-linear contrast curve rising from D_th to D_clear with slope γ, and the resulting blazed resist relief h = T_r·(1 − f(D)) on its substrate.](../assets/images/diagrams/grayscale-mechanism-light.svg#gh-light-mode-only)
![Four panels in a row: a continuous-tone mask transmittance T(x), the band-limited local dose D(x) it images to, the log-linear contrast curve rising from D_th to D_clear with slope γ, and the resulting blazed resist relief h = T_r·(1 − f(D)) on its substrate.](../assets/images/diagrams/grayscale-mechanism-dark.svg#gh-dark-mode-only)

<figcaption><strong>Transmittance sets the dose; the contrast curve turns dose into height.</strong> The mask goes through the same diffraction engine as a binary one. The curve is clamped: below D<sub>th</sub> nothing dissolves, above D<sub>clear</sub> the film is gone. The 2.5-D path is per pixel: standing waves, bake and lateral development belong to the volumetric path. <em>Schematic, not to scale.</em></figcaption>
</figure>

<!-- huv-table: stack -->
| What is modelled | Grade | Dominant approximation | Details |
|---|---|---|---|
| Grayscale lithography | 🔶 Simplified | depth-independent contrast curve, per pixel | [The contrast curve](#the-contrast-curve-and-its-inverse) |
| Hopkins imaging (factorized TCC/SOCS) | ✅ Implemented | scalar, thin mask (the engine the mask goes through) | [Mask synthesis](#mask-synthesis) |
| Mask model and types | 🔶 Simplified | `GrayRect` is amplitude √T with zero phase | [Masks](../masks.md#mask-model) |
| Volumetric (z-resolved) exposure | 🔶 Simplified | the standing-wave-aware route for `GrayRect` masks | [Volumetric exposure](volumetric-exposure.md) |
| Not modelled | — | standing waves, bake, lateral development, sidewalls; grayscale phase | [Limits](#limits) |

**Same thing elsewhere:** Python `huv.simulate_grayscale(target, ...)` · CLI `highuvlith deep --config examples/grayscale.toml` · TOML `[deep] target = "blazed"` · GUI not exposed · physics → [Masks](../masks.md)

</div>

## How it works

A mask of graded transmittance prints a surface relief in one exposure [1, 4]. The design runs backwards through the model: the target relief gives the dose through the inverse contrast curve, and the dose gives the transmittance of the mask. The print runs forwards: the engine images the mask, and the local dose maps back to height.

<details markdown="1">
<summary>Flowchart — from the target relief to the printed one</summary>

```mermaid
flowchart TD
    A["Target relief<br/>h*(x, y)"] --> B["Inverse contrast curve<br/>D = D_th · 10^(f/γ)"]
    B --> C["GrayscaleMap<br/>T = D_req / D_exp"]
    C --> D["Amplitude √T<br/>to_complex()"]
    D --> E["Aerial engine<br/>compute_from_transmittance"]
    E --> F["Local dose<br/>D = dose · I(x, y)"]
    F --> G["2.5D height map<br/>h = T_r (1 − f(D))"]
    C -.->|"GrayRect masks"| H["Volumetric path: standing<br/>waves, bake, fast-marching or<br/>level-set development"]
```

</details>

<!-- grayscale-contrast-curve -> processes/grayscale.md -->
<figure markdown="span">

![Three grayscale panels: remaining height against log dose for contrast exponents 1, 2 and 3 with the threshold and clearing doses; a sawtooth target with the continuous mask transmittance that prints it; and the relief printed through i-line optics at NA 0.4 and 0.75, rounded at the sawtooth edges.](../assets/images/sim/grayscale-contrast-curve-light.png#gh-light-mode-only)
![Three grayscale panels: remaining height against log dose for contrast exponents 1, 2 and 3 with the threshold and clearing doses; a sawtooth target with the continuous mask transmittance that prints it; and the relief printed through i-line optics at NA 0.4 and 0.75, rounded at the sawtooth edges.](../assets/images/sim/grayscale-contrast-curve-dark.png#gh-dark-mode-only)

<figcaption><strong>The contrast curve is the whole resist model.</strong> The curves are clamped and log-linear, without development dynamics. The blazed grating of (b) has a 3.2 µm period in a 500 nm film, and its mask prints it in one 100 mJ/cm² exposure. (c) is imaged by 365 nm optics (σ 0.7, 100 nm pixels), whose band limit rounds the edges. <em>Model: grayscale lithography 🔶 (log-linear contrast curve, 2.5-D height map, no standing waves or bake).</em></figcaption>
</figure>

### The contrast curve and its inverse

The contrast curve is log-linear between two doses [5]. The threshold $D_\mathrm{th}$ and the clearing dose $D_\mathrm{clear}$ fix its slope, the forward map to the removed-depth fraction $f$ and the height $h$ in a film of thickness $T_r$, and the inverse:

```math
\begin{aligned}
\gamma &= \frac{1}{\log_{10}(D_\mathrm{clear}/D_\mathrm{th})} \\[.7em]
f(D) &= \mathrm{clamp}\!\big(\gamma \log_{10}(D/D_\mathrm{th}),\ 0,\ 1\big), \qquad h(D) = T_r\,\big(1 - f(D)\big) \\[.6em]
D(f) &= D_\mathrm{th}\, 10^{f/\gamma}
\end{aligned}
```

**The curve is the whole resist model of the fast path**, and it does not depend on depth. Figure 2 (a) draws it for γ = 1, 2 and 3.

**The inverse is exact.** `ContrastCurve::dose_for_depth` inverts `depth_nm` over the open interval $(D_\mathrm{th}, D_\mathrm{clear})$, which a round-trip test pins. At the clamp boundaries $f = 0$ maps to $D_\mathrm{th}$ and $f = 1$ to $D_\mathrm{clear}$.

### Mask synthesis

**Backwards.** For a target height $h^*(x,y)$ the depth to remove is $T_r - h^*$, the dose follows from $D(f)$, and the transmittance is $T = D_\mathrm{req}/D_\mathrm{exp}$ for a chosen exposure dose $D_\mathrm{exp}$; Figure 2 (b) shows target and mask. If any pixel would need $T > 1$, the exposure dose is infeasible: the synthesis returns an error that names the largest dose required, so that you can raise $D_\mathrm{exp}$.

**Forwards.** The diffraction engine propagates amplitude, so the intensity transmittance enters as $\sqrt{T}$ with zero phase. The optics band-limit the relief and round the cusps between features: the edges of the sawtooth in Figure 2 (c), and the valleys between the microlenses below.

<!-- grayscale-relief -> processes/grayscale.md -->
<figure markdown="span">

![Grayscale lithography of a microlens array: the designed continuous-tone mask, the printed resist height map with domed lenses, and a cut comparing the printed profile with the target, which it follows except for the rounding of sharp transitions by the optics.](../assets/images/sim/grayscale-relief-light.png#gh-light-mode-only)
![Grayscale lithography of a microlens array: the designed continuous-tone mask, the printed resist height map with domed lenses, and a cut comparing the printed profile with the target, which it follows except for the rounding of sharp transitions by the optics.](../assets/images/sim/grayscale-relief-dark.png#gh-dark-mode-only)

<figcaption><strong>The optics round the relief: the cusps between the microlenses soften.</strong> A 2 × 2 microlens array (300 nm sag in 500 nm resist) designed through the log-linear contrast curve (threshold 20, clearing 80, exposure 100 mJ/cm²), imaged with F<sub>2</sub> 157.63 nm, NA 0.75, σ 0.7 and mapped back to remaining height: the optics band-limit the relief. <em>Model: grayscale lithography 🔶 (thin-film contrast-curve resist; no standing waves, bake or development dynamics).</em></figcaption>
</figure>

### Two paths to a relief

Both paths image the grayscale mask through the same diffraction engine. Take the height map for a first-order relief, and the volumetric path for a physical topography with sidewalls.

<!-- huv-table: stack -->

| Path | What it captures | What it ignores |
|---|---|---|
| 2.5D `height_map` | dose to height per pixel in closed form; instant, and exact for the design of a contrast curve | standing waves, bake diffusion, lateral development and sidewall angle, because the contrast curve does not depend on depth |
| [Volumetric exposure](volumetric-exposure.md) | the exact standing waves of the film stack, split-step Dill bleaching, an exact anisotropic Gaussian or a chemically amplified bake, and fast-marching or level-set development (lateral etching, sidewall angle, surface inhibition, developer ageing and loading) | vector in-film imaging; the focus mapping is paraxial (z/n); it takes a geometric `Mask`, such as `GrayRect` steps, not an arbitrary per-pixel `GrayscaleMap` |

## Process regime

| Parameter | Typical value | References |
|---|---|---|
| Resists | thick positive DNQ-novolak (AZ 4562, AZ 9260, ma-P 1275); PMMA for e-beam grayscale | [1, 2] |
| Thickness | 2–50 µm (micro-optics); 100 nm–2 µm (diffractive optics) | [1, 2] |
| Contrast γ | ~1–3; a low contrast is preferred for its wider gray window | [1] |
| Doses | D_th tens of mJ/cm², D_clear hundreds of mJ/cm² (i-line or broadband) | [1, 3] |
| Gray levels | 8–256 | [2] |
| Structures | blazed gratings (µm-scale sawtooth), microlens arrays (10–500 µm pitch, 1–50 µm sag), staircase diffractive elements | [1, 2] |
| Post-process | optional transfer of the resist relief into Si or SiO₂ by reactive-ion etching | [2] |

## What the code provides

The module is [`grayscale.rs`](../../crates/highuvlith-core/src/grayscale.rs), and [`api.py`](../../python/highuvlith/api.py) holds its Python front end.

<!-- huv-table: fields -->

| Item | What it gives |
|---|---|
| `ContrastCurve` | the curve from `d_th` and `d_clear` (0 < D_th < D_clear; γ is derived), with `removed_depth_fraction`, `depth_nm` and `dose_for_depth` |
| `GrayscaleMap` | an `Array2<f64>` of intensity transmittance in [0, 1]; `from_target_height()` synthesizes it and fails when the exposure dose is infeasible, `to_complex()` yields the amplitude √T |
| `compute_from_transmittance` | the image of that map, in [`aerial.rs`](../../crates/highuvlith-core/src/aerial.rs): the same Hopkins TCC/SOCS engine as for geometric masks |
| `height_map` | the fast 2.5D path: h = T_r − depth(D·I(x, y)) per pixel |
| `MaskFeature::GrayRect` | the geometric counterpart ([Masks](../masks.md#mask-model)): a rectangle with its own intensity transmittance, rasterized as amplitude √T with zero phase whatever the mask type and the dark-field flag |
| `staircase_mask` | `GrayRect` steps side by side, a test mask with discrete levels |
| `blazed_grating`, `microlens_array` | target reliefs |

What consumes each stored field:

<!-- huv-table: fields -->

| Field | Used by | Status |
|---|---|---|
| `ContrastCurve.gamma` | `removed_depth_fraction`, `dose_for_depth`; derived at construction | live |
| `ContrastCurve.dose_threshold_mj_cm2` | the forward and the inverse map | live |
| `ContrastCurve.dose_clear_mj_cm2` | fixes γ at construction and is not read again | live (constructor only) |
| `GrayscaleMap.transmittance` | `to_complex` and the aerial engine; the feasibility check | live |
| `GrayRect.transmittance` | `Mask::rasterize`, as amplitude √T | live |
| sub-pixel edges of gray features | exact area coverage in `Mask::rasterize`, a closed form in `Mask::spectrum`, both shared with binary rectangles | live |
| grayscale phase, gray features with a phase | — | planned |

## Use it in Python

**Default scene:** i-line 365 nm, NA 0.4, σ 0.7; D_th 10, D_clear 100, exposure 150 mJ/cm².

The example designs a microlens array, images it through i-line optics and prints the height range of the relief:

<!-- verify-example -->
```python
import highuvlith as huv

target = huv.microlens_array(128, 32, 80.0, 200.0)   # n, pitch_px, sag_nm, thickness_nm
res = huv.simulate_grayscale(
    target, 200.0, d_th=10.0, d_clear=100.0, exposure_dose_mj_cm2=150.0,
    wavelength_nm=365.0, na=0.4, sigma=0.7, pixel_nm=100.0,
)
res.transmittance            # synthesized intensity-transmittance mask
res.height_map.values        # printed 2.5D relief (imaged through the aerial engine)

# Building blocks:
huv.blazed_grating(128, 32, 120.0, 200.0)  # n, period_px, depth_nm, thickness_nm
t = huv.grayscale_transmittance_for_target(target, 200.0, 10.0, 100.0, 150.0)
source = huv.SourceConfig.hg_i_line(sigma=0.7)
optics = huv.OpticsConfig(numerical_aperture=0.4)
grid = huv.GridConfig(size=128, pixel_nm=100.0)      # must match the target's shape
hm = huv.grayscale_height_map(source, optics, grid, t, 150.0, 10.0, 100.0, 200.0)
h, t = res.height_map.values, res.transmittance
print(f"printed relief {h.min():.1f}–{h.max():.1f} nm for an 80 nm target sag")
print(f"mask transmittance {t.min():.2f}–{t.max():.2f}")
```

???+ success "Output"

    ```text
    printed relief 118.6–200.0 nm for an 80 nm target sag
    mask transmittance 0.07–0.17
    ```

## CLI and TOML

[`highuvlith deep`](../cli.md#deep) with `[deep] mode = "grayscale"` runs the inversion for one target; [`examples/grayscale.toml`](../../examples/grayscale.toml) is a blazed grating, and [Configuration](../configuration.md#mode-grayscale) lists every key.

<!-- huv-table: fields -->

| Keys | Meaning |
|---|---|
| `target` | the relief: `"blazed"`, `"microlens"` or `"staircase"` |
| `period_px`, `pitch_px`, `n_levels`, `depth_nm`, `sag_nm`, `thickness_nm` | its geometry |
| `dose_mj_cm2`, `d_th`, `d_clear` | the exposure dose and the contrast curve |

> **The CLI mode does not image through the optics.** It synthesizes the transmittance for the target and prints it again in the ideal 2.5D model (local dose = exposure dose × transmittance), with no diffraction. That is a check of the contrast-curve inversion; it reports γ, the target and achieved height ranges and the RMS error. Imaging through the optics is available from Python (`simulate_grayscale`, `grayscale_height_map`) and Rust.

<details markdown="1">
<summary>Rust</summary>

```rust
use highuvlith_core::aerial::AerialImageEngine;
use highuvlith_core::grayscale::{
    height_map, microlens_array, ContrastCurve, GrayscaleMap,
};

// AZ-thick-resist-like curve: D_th = 10, D_clear = 100 mJ/cm^2 -> gamma = 1.
let curve = ContrastCurve::new(10.0, 100.0)?;
let thickness_nm = 5_000.0;

// Target: parabolic microlens array, 2 um sag.
let target = microlens_array(256, 64, 2_000.0, thickness_nm);

// Synthesize the mask; errors if 100 mJ/cm^2 cannot reach the deepest pixel.
let gray = GrayscaleMap::from_target_height(&target, thickness_nm, &curve, 100.0)?;

// Diffract it through the real imaging engine, then map dose to height.
let engine: AerialImageEngine = /* built from source, optics and grid as usual */;
let aerial = engine.compute_from_transmittance(&gray.to_complex(), 0.0);
let relief = height_map(&aerial, 100.0, &curve, thickness_nm); // 2.5D
```

For a topography with standing waves, build the mask from `MaskFeature::GrayRect` steps, for example with `staircase_mask`, and run it through `volumetric::expose_volumetric` and the bake and development tiers like any other `Mask`. An arbitrary per-pixel `GrayscaleMap` has no volumetric entry point today; from Python, a latent volume computed elsewhere can be wrapped with `VolumetricResult.from_array` and developed.

</details>

## Limits

- **Height map:** a closed form per pixel. It has no standing waves, no bake, no lateral development and no sidewall angle, and the contrast curve does not depend on depth.
- **Development:** rate laws and developer depletion are not part of the contrast-curve model.
- **Gray phase:** gray features are amplitude $\sqrt{T}$ with zero phase. Grayscale phase is a planned row, and no figure on this page shows phase effects.
- **Volumetric path:** it takes a geometric `Mask` (`GrayRect` steps), not an arbitrary `GrayscaleMap`.
- **CLI:** the mode skips the optics. It checks the inversion, not the print.

<details markdown="1">
<summary>Validation — 14 core tests, 2 Python tests, 1 CLI test</summary>

The numbers of this module (γ, the round trip of the inverse, the envelopes of the generators) are closed forms. The tests are in [`grayscale.rs`](../../crates/highuvlith-core/src/grayscale.rs) unless noted.

<!-- huv-table: fields -->

| Test | What it pins | Tolerance |
|---|---|---|
| `test_gamma_fixture` | D_th = 10 and D_clear = 100 give γ = 1 | 1e-12 |
| `test_contrast_curve_round_trip` | dose → depth → dose returns the dose strictly inside (D_th, D_clear) | 1e-9 |
| `test_removed_fraction_bounds` | 0 at and below the threshold, 1 at and above clearing; f = 0 inverts to D_th | 1e-12 |
| `test_invalid_contrast_curve` | rejects D_th ≤ 0 and D_clear ≤ D_th | — |
| `test_blazed_grating_min_max`, `test_microlens_sag_bounds` | the envelopes of the generators | 1e-12 |
| `test_staircase_through_height_map` | heights of four intensity levels, end to end | 1e-9 |
| `test_from_target_height_errors_when_dose_insufficient` | the feasibility error fires; a sufficient dose yields T in [0, 1] | — |
| `test_to_complex_amplitude_is_sqrt_t`, `test_staircase_mask_builds_gray_rects` | amplitude √T; the tiling of the steps | 1e-12 |
| `test_gray_rect_rasterizes_to_sqrt_transmittance`, `test_painter_order_gray_over_absorber` | in `mask.rs`: amplitude √T with zero phase, T clamped to [0, 1]; a later gray feature wins over an absorber | 1e-12 |
| `test_compute_uses_mask_spectrum` | in `aerial.rs`: `compute_from_transmittance` of the inverse transform of the exact mask spectrum reproduces `compute` | 1e-12 |
| `test_compute_from_transmittance_close_to_raster` | in `aerial.rs`: the rasterized transmittance images the same geometry up to edge sampling | 0.05 |

- **Python:** in `tests/python/test_volumetric.py`, `test_grayscale_blazed_round_trip` (the printed relief follows the target, with a slope correlation below −0.7 per period) and `test_grayscale_transmittance_helpers`.
- **CLI:** `test_parse_grayscale_config` in `commands/deep.rs`.

</details>

## References

1. C. M. Waits, A. Modafe and R. Ghodssi, "Investigation of gray-scale technology for large area 3D silicon MEMS structures," *J. Micromech. Microeng.* **13**, 170–177 (2003).
2. M. T. Gale, M. Rossi, J. Pedersen and H. Schütz, "Fabrication of continuous-relief micro-optical elements by direct laser writing in photoresists," *Opt. Eng.* **33**, 3556–3566 (1994).
3. F. H. Dill, W. P. Hornberger, P. S. Hauge and J. M. Shaw, "Characterization of positive photoresist," *IEEE Trans. Electron Devices* **22**, 445–452 (1975).
4. B. Wagner, H. J. Quenzer, W. Henke, W. Hoppe and W. Pilz, "Microfabrication of complex surface topographies using grey-tone lithography," *Sens. Actuators A* **46**, 89–94 (1995).
5. C. A. Mack, *Fundamental Principles of Optical Lithography* (Wiley, 2007): the contrast curve.

**Where next:** ← [LIGA deep X-ray](liga-deep-xray.md) · [Interference & two-photon](interference-volumetric.md) → · Related: [Masks](../masks.md#mask-model) · [Volumetric exposure](volumetric-exposure.md) · [Configuration](../configuration.md#mode-grayscale)
