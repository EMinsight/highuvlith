---
hide:
  - toc
description: "A browser explorer for a 1-D partially coherent aerial image: which diffraction orders a lens admits, how the source shape rescues them, and what defocus and the resist threshold do to the printed line."
---

# Partially coherent aerial image (1-D)

**Status:** 🔶 Simplified — a 1-D scalar Abbe image of a line/space grating through a circular pupil, computed in your browser; a teaching toy, not the Rust engine · [matrix](../capability-matrix.md#frontends-and-infrastructure)

<p class="huv-lead">Why does a grating still image when its first diffraction orders miss the lens, and why does it stop at k₁ = 0.25? The image is rebuilt from the orders the pupil admits, and tilting the illumination lets more of them in. Start by walking k₁ down from 0.6 and watch the pupil beside the plot. A teaching toy in one dimension; the <a href="../pipeline.md">engine</a> images with a 2-D source.</p>

<figure markdown="span">

![The aerial toy's opening state, ArF 193 nm, NA 0.93, σ 0.7, 94 nm lines on a 187 nm pitch: left the pupil with the ±1 orders at ±1.11 pupil units, outside the pupil on axis but inside the (1+σ) support; right the 1-D partially coherent image over two periods, contrast 0.792, with the 0.3 threshold.](../assets/images/playground/playground-aerial-light.svg#gh-light-mode-only)
![The aerial toy's opening state, ArF 193 nm, NA 0.93, σ 0.7, 94 nm lines on a 187 nm pitch: left the pupil with the ±1 orders at ±1.11 pupil units, outside the pupil on axis but inside the (1+σ) support; right the 1-D partially coherent image over two periods, contrast 0.792, with the 0.3 threshold.](../assets/images/playground/playground-aerial-dark.svg#gh-dark-mode-only)

<figcaption><strong>The aerial toy's opening state.</strong> ArF 193 nm, NA 0.93, σ 0.7, 94 nm lines on a 187 nm pitch: the pupil with the orders at m·λ/(p·NA) = ±1.11 — outside the pupil for the on-axis source point, inside the (1+σ) support, so they pass for part of the source — and the 1-D scalar Abbe image over two periods, contrast 0.792, with the 0.3 resist threshold. <em>Closed-form toy, same formulas as the calculator; not the engine. No model badge.</em></figcaption>
</figure>

<div class="huv-calc" data-huv-calc="aerial">
<noscript>This calculator needs JavaScript. The figure above shows its opening state and the formulas below describe what it computes.</noscript>
</div>

## What to try

The buttons above the explorer start each experiment below under the same name; Reset returns
to the opening state (ArF dry, NA 0.93, σ 0.7, 94 nm lines on a 187 nm pitch, in focus,
threshold 0.3).

1. **Walk k₁ down.** Press *Walk k₁ down*: k₁ 0.6. Both the dashed coherent curve and the solid
   partially coherent one image (contrast 0.929, coherent 1.000), and the orders tile reads
   −1, 0, +1. Drag k₁ down. Just below 0.5 the coherent curve goes flat and the tile drops to
   "0th only": for the on-axis source point the ±1 orders, at 1/(2k₁) pupil units, have left the
   rim. The solid image survives, because source points near the edge of the σ 0.7 source tilt
   one first order back in. At k₁ 0.40 its contrast is 0.642, at 0.30 only 0.061, and below
   1/(2(1 + 0.7)) = 0.294 it is flat and a message names the cutoff.
2. **Match a dipole.** Press *Match a dipole*: k₁ 0.30 with σ outer and σ inner both at 0.83,
   which is 1/(4k₁), so the source is two poles. The contrast is 0.909, where the conventional
   source gave 0.061. Each pole sends the zeroth and one first order through the pupil at equal
   distances from its centre. Drag the defocus slider: the image does not change, because the two
   orders pick up the same defocus phase.
3. **Defocus a conventional source.** Press *Defocus a conventional source*: the opening state
   100 nm out of focus. The contrast has fallen from 0.792 to 0.519; drag on to 200 nm (0.132) and
   to 300 nm, either way, where the line no longer prints. The orders are spread over the pupil,
   so defocus gives them different phases and they stop adding up. Press Reset to compare with
   the in-focus image.
4. **The dipole floor.** Press *The dipole floor*: k₁ 0.25 with both σ values at 1, so pole and
   first order sit on opposite rims of the pupil, and the image still forms (contrast 0.906).
   Set k₁ to 0.24 and it goes flat. One exposure of dense lines cannot go below k₁ = 0.25
   whatever the source.
5. **Move the threshold.** Press *Move the threshold*: the opening image read at 0.2, a 62.3 nm
   line. Drag the threshold: the printed line widens as it rises (109.2 nm at 0.4) and narrows as
   it falls, while contrast and NILS stay put, because only the level the resist reads the image
   at moves. At 0.05 the line "does not print"; at 0.6 the "space closes".

## The model

A line/space mask diffracts light into orders at spatial frequencies m/p. The projection
lens passes only the orders inside its pupil, |f| ≤ NA/λ, and the image is what those
orders rebuild. Each point of the illumination source tilts the orders by s·NA/λ, and
partially coherent imaging adds up the intensity images of all source points, which is
Abbe's method. The live pupil beside the plot shows which orders pass for the on-axis source
point and for the edges of the source; the k₁ slider walks the pitch through the three limits.

For opaque lines of width w on a clear background with period p, the mask's Fourier
coefficients, the image and the defocus phase are

```math
\begin{aligned}
c_0 &= 1 - \frac{w}{p}, \\
c_m &= -\frac{\sin(\pi m w/p)}{\pi m}\ \ (m \neq 0),
\end{aligned}
```

```math
\begin{aligned}
I(x) &= \frac{1}{J}\sum_{j=1}^{J} |E_j(x)|^2, \\
E_j(x) &= \sum_{m: |f_{mj}| \le \mathrm{NA}/\lambda} c_m e^{i\phi_{mj}} e^{2\pi i m x/p}, \\
f_{mj} &= \frac{m}{p} + s_j \frac{\mathrm{NA}}{\lambda},
\end{aligned}
```

```math
\phi_{mj} = 2\pi z\left(\frac{n}{\lambda} - \sqrt{\left(\frac{n}{\lambda}\right)^2 - f_{mj}^2}\right),
```

with J source points s<sub>j</sub> spread evenly over σ<sub>in</sub> ≤ |s| ≤ σ<sub>out</sub>
and z the defocus, with the sign of the engine's defocus phase Φ<sub>z</sub>
([pipeline](../pipeline.md#stage-2--optics)). Intensities are in units of the clear-field intensity. The readouts
are the image contrast (I<sub>max</sub> − I<sub>min</sub>)/(I<sub>max</sub> + I<sub>min</sub>),
the normalized image log-slope NILS = w·|d ln I/dx| at the nominal line edge, and the
printed line width where the image stays below a constant resist threshold. Each symbol
maps to one control:

<!-- huv-table: stack -->
| Symbol | Control | What it sets |
|---|---|---|
| λ, n | Wavelength · index | the photon and the image-space medium (n = 1.437 for the 193i preset) |
| NA, k₁ | NA · k₁ of the half-pitch | the pupil radius NA/λ; the k₁ slider sets the pitch to 2·k₁·λ/NA |
| σ<sub>out</sub>, σ<sub>in</sub> | σ outer · σ inner | the source extent on one diameter of the pupil; equal values make a dipole |
| p, w | Pitch · line width | the grating and its Fourier coefficients c<sub>m</sub> |
| z, threshold | Defocus · threshold | the defocus phase φ<sub>mj</sub>; the constant resist threshold the printed width is read at |

## Verify

<!-- huv-table: stack -->
| Setting | What the calculator shows |
|---|---|
| A clear mask (w → 0) | I = 1 everywhere |
| A pitch below λ / ((1 + σ<sub>out</sub>)·NA) | no first order passes for any source point: the image is flat and the contrast is zero |
| σ = 0 with only the orders −1, 0 and +1 inside the pupil | I(x) = [c₀ + 2c₁ cos(2πx/p)]², a single cosine fringe |
| σ<sub>in</sub> = σ<sub>out</sub> = λ/(2p·NA) for a pitch between λ/(2NA) and 3λ/(2NA) | two-beam dipole illumination: each pole passes two orders symmetric about the pupil centre, their defocus phases are equal, and the image no longer changes with focus |

The three limits the k₁ slider names are the same geometry drawn once: a 1:1 grating's orders
sit at m/(2k₁) in pupil units, so the ±1 orders leave a conventional fill's support at
k₁ = 1/(2(1 + σ)) and a matched dipole keeps two-beam imaging down to k₁ = 0.25.

<figure markdown="span">

![Three pupil diagrams: a sigma 0.7 fill at k1 0.40 with the first orders inside the support circle, a matched dipole at k1 0.30 with its zeroth and first order placed symmetrically, and the k1 = 0.25 limit with pole and order on opposite rims; the toy's image cut and contrast sit under each.](../assets/images/diagrams/pupil-orders-still-light.svg#gh-light-mode-only)
![Three pupil diagrams: a sigma 0.7 fill at k1 0.40 with the first orders inside the support circle, a matched dipole at k1 0.30 with its zeroth and first order placed symmetrically, and the k1 = 0.25 limit with pole and order on opposite rims; the toy's image cut and contrast sit under each.](../assets/images/diagrams/pupil-orders-still-dark.svg#gh-dark-mode-only)

<figcaption><strong>Three pupils, one rule.</strong> A conventional σ 0.7 fill still images at k₁ = 0.40 (the ±1 orders are inside the (1+σ)·NA/λ support circle); a dipole matched to the pitch images at k₁ = 0.30 with two beams; at k₁ = 0.25 pole and order sit on opposite rims and nothing below it prints in one exposure. The resting frame of the animation on the lithography-arithmetic page. <em>Closed form and geometry; not the engine. No model badge.</em></figcaption>
</figure>

## In the engine

The same kind of calculation in the engine, with a 2-D source and Hopkins TCC/SOCS
imaging, for the toy's opening state: 94 nm lines at 187 nm pitch (k₁ = 0.45), a 193 nm
source, NA 0.93 and σ = 0.7. The numbers differ somewhat from the toy's, because the
engine's source is a filled disc and it adds 2 % flare.

<!-- verify-example -->
```python
import highuvlith as huv

for focus_nm in (0.0, 100.0, 200.0):
    r = huv.simulate_line_space(
        94.0, 187.0, wavelength_nm=193.0, na=0.93, sigma=0.7, focus_nm=focus_nm
    )
    nils = "n/a" if r.nils is None else f"{r.nils:.2f}"  # None: no line prints
    print(f"focus {focus_nm:5.0f} nm: contrast {r.contrast:.3f}, NILS {nils}")
```

???+ success "Output"

    ```text
    focus     0 nm: contrast 0.650, NILS 2.04
    focus   100 nm: contrast 0.417, NILS 1.27
    focus   200 nm: contrast 0.069, NILS 0.10
    ```

<!-- huv-table: stack -->
| Opening state (193 nm, NA 0.93, σ 0.7, 94/187 nm) | Toy (1-D, this page) | Engine (recorded above) |
|---|---|---|
| Contrast at best focus | 0.792 | 0.650 |
| Source | 41 points on one diameter of the pupil | a filled 2-D disc of radius σ, Hopkins TCC/SOCS |
| Flare, mask, polarization | none · thin mask · scalar | 2 % uniform flare · thin mask · scalar here (a vector mode exists) |

The engine's pupil fills are two-dimensional, which is where the toy's line of source points
stops being enough: an x-dipole raises the contrast of a dense grating only in its own
orientation, which the engine shows and the toy cannot.

<figure markdown="span">

![Three pupil fills (a filled disk, a ring and two poles on the x axis), the aerial-image cross-sections they give for 65 nm lines on a 130 nm pitch, below the coherent limit lambda/NA of 210 nm, with the dipole giving the deepest modulation, and contrast versus pitch for the three fills.](../assets/images/sim/imaging-illumination-shapes-light.png#gh-light-mode-only)
![Three pupil fills (a filled disk, a ring and two poles on the x axis), the aerial-image cross-sections they give for 65 nm lines on a 130 nm pitch, below the coherent limit lambda/NA of 210 nm, with the dipole giving the deepest modulation, and contrast versus pitch for the three fills.](../assets/images/sim/imaging-illumination-shapes-dark.png#gh-dark-mode-only)

<figcaption><strong>Light at the pupil edge restores contrast below λ/NA.</strong> F<sub>2</sub> 157.63 nm, NA 0.75, 1:1 lines on a 130 nm pitch (k<sub>1</sub> ≈ 0.31; λ/NA = 210 nm): (a–c) fills with outer σ ≤ 0.8 share the λ/(NA·1.8) ≈ 117 nm cutoff; (d) annular and, most of all, the x-dipole put more light into two-beam (0, ±1) imaging. (e) Across pitch the dipole wins only for this orientation, not rotated by 90°. <em>Model: Hopkins imaging (factorized TCC/SOCS) ✅ · illumination pupil fills ✅; no flare, thin mask, no resist.</em></figcaption>
</figure>

## What the toy leaves out

What the toy leaves out, all of which matter in practice: the source is a line through the
pupil rather than a disk or a freeform shape; the light is scalar (no polarization, so no
high-NA TM contrast loss); the mask is infinitely thin (no mask 3-D effects); there are no
aberrations besides defocus, no flare, no thin-film stack and no resist blur. The Rust engine
models each of these, graded as the matrix grades it, and the [pipeline](../pipeline.md)
page states them stage by stage; it shares the toy's thin-mask assumption.

| What the toy leaves out | In the engine | Grade |
|---|---|---|
| A 2-D source | conventional, annular, dipole and quadrupole fills | ✅ Implemented |
| Polarization at high NA | the vector TE/TM mode ([vector imaging](../vector-imaging.md)) | ✅ Implemented |
| Aberrations beyond defocus | Fringe-indexed Zernike aberrations | ✅ Implemented |
| Flare | a uniform zeroth-order fraction | 🔶 Simplified |
| The film stack | the thin-film transfer matrix | ✅ Implemented |
| Mask thickness | a Kirchhoff thin mask, like the toy | 🔶 Simplified |

**Where next:** [Resolution and depth of focus](resolution.md) · [Lithography arithmetic](../nodes/litho-math.md) · [Pipeline — Hopkins imaging](../pipeline.md#stage-4--aerial-image) · [Masks](../masks.md) · [Vector imaging](../vector-imaging.md) · [Playground](index.md) · [Capability matrix](../capability-matrix.md#core-imaging)

## References

- M. Born and E. Wolf, *Principles of Optics*, 7th ed., Cambridge University Press (1999)
  — Abbe and Hopkins theories of partially coherent imaging.
- C. A. Mack, *Fundamental Principles of Optical Lithography*, Wiley (2007) — Rayleigh
  scaling, depth of focus and image metrics such as NILS.
