---
hide:
  - toc
description: "A browser explorer for phase-shift masks: how binary, attenuated and alternating masks change the diffraction orders a lens receives, what that does to the 1D aerial image, and the k₁ at which each one stops resolving."
---

# Phase-shift masks

**Status:** 🔶 Simplified — a 1D scalar, thin-mask Abbe image of a line/space grating for a binary mask, an attenuated PSM and an alternating PSM, computed in your browser; a teaching toy, not the Rust engine, which images an alternating PSM as binary · [matrix](../capability-matrix.md#frontends-and-infrastructure)

<p class="huv-lead">What does shifting the phase of the light through a mask buy? The answer is in the diffraction orders: the phase decides how strong the zeroth order is beside the first ones.</p>

<figure markdown="span">

![The phase-shift-mask explorer's opening state, ArF 193 nm, NA 0.93, σ 0.5, k₁ 0.40: left the images of a binary mask (contrast 0.52), a 6 % attenuated PSM (0.67) and an alternating PSM (0.86); right their contrast against k₁, the first two vanishing below 0.333, the alternating one below 0.25.](../assets/images/playground/playground-psm-light.svg#gh-light-mode-only)
![The phase-shift-mask explorer's opening state, ArF 193 nm, NA 0.93, σ 0.5, k₁ 0.40: left the images of a binary mask (contrast 0.52), a 6 % attenuated PSM (0.67) and an alternating PSM (0.86); right their contrast against k₁, the first two vanishing below 0.333, the alternating one below 0.25.](../assets/images/playground/playground-psm-dark.svg#gh-dark-mode-only)

<figcaption><strong>The phase-shift-mask explorer's opening state.</strong> ArF 193 nm, NA 0.93, σ 0.5, lines of half the pitch at k₁ 0.40 (166 nm). Left: the images of a binary mask (contrast 0.519), a 6 % attenuated PSM (0.666) and an alternating PSM (0.861). Right: contrast against k₁; the first two vanish below 1/(2(1 + σ)) = 0.333, the alternating image, which has no zeroth order, only below 0.25. <em>Closed-form toy, same formulas as the explorer; not the engine.</em></figcaption>
</figure>

<div class="huv-calc" data-huv-calc="psm">
<noscript>This explorer needs JavaScript. The figure above shows its opening state and the formulas below describe what it computes.</noscript>
</div>

An attenuated absorber that lets a little light through in antiphase makes the zeroth order weaker and
the first orders stronger. Alternating the phase of neighbouring spaces removes the zeroth order
altogether, which halves the smallest k₁ that coherent light can print. Start by walking k₁ down and
watch which image goes flat first. This is a teaching toy in one dimension; the
[engine's mask model](../masks.md) has the attenuated mask but not the alternating one.

## What to try

All three masks are always drawn; the **Selected mask** menu chooses which one the readouts
describe and which curve is drawn heavier.

1. **Walk k₁ down.** From the opening state (k₁ 0.40, σ 0.5) drag k₁ towards 0.15 and watch the
   contrast plot. The binary and attenuated images go flat together near k₁ = 0.333: their
   zeroth and first orders must share the pupil for some source point, and below
   1/(2(1 + σ)) none can (the toy's 41 source points reach only 40/41 of σ, so its images vanish
   at 0.336). The alternating image keeps going down to 0.25. In the pupil plot its
   orders sit at half the binary spacing, and there is no zeroth order to fit in.
2. **Below the binary limit** (scenario). With nearly coherent light, σ 0.1, at k₁ 0.35 the binary
   and attenuated masks lose their first orders for every source point and print nothing, while
   the alternating mask's ±1 orders, at ±0.71 of the pupil radius, both pass and the image has
   full contrast. This is the halving: for coherent light the binary limit is k₁ = 0.5, the
   alternating one 0.25.
3. **6 % attenuated, σ 0.7** (scenario). At k₁ 0.45 every source point passes the zeroth order and
   at most one first order, so the image is a sum of two-beam fringes, and a two-beam fringe is
   deepest when both beams are equally strong. The binary mask's zeroth order (0.500) outweighs its
   first (0.318); the attenuated absorber brings them to 0.378 and 0.396, and the contrast rises
   from 0.790 to 0.910. Raise **Attenuated: transmittance T** to 20 % and the contrast falls back
   to 0.84: now the zeroth order is the much weaker beam. The gain belongs near the limit: well
   above it, at k₁ 0.60 and σ 0.5, the attenuated contrast (0.88) is below the binary one (0.94).
4. **Alternating, defocused** (scenario). With a point source (σ 0) at k₁ 0.55 the alternating mask
   sends two beams, symmetric about the axis, which pick up the same defocus phase: at 100 nm
   defocus its image is the in-focus one. The binary mask's three beams dephase and its contrast
   drops from 1.00 to 0.47. Drag the defocus slider further and the binary contrast is back to 1.00
   at 207 nm, but with the image shifted by half a pitch, bright where the line should be dark; the
   in-focus image itself returns at 414 nm. A coherent three-beam image repeats through focus, the
   self-imaging the [Talbot carpet](talbot-carpet.md) explorer shows behind a grating. Open σ and
   the alternating image starts to depend on focus too.
5. **Phase error, 150°** (scenario). An attenuated absorber that shifts by 150° instead of 180°
   leaves the zeroth order out of antiphase with the first orders, and focus stops being symmetric:
   at −100 nm the contrast is 0.23, at +100 nm 0.56. With 180° the two sides are equal.

## The model

A line/space mask of pitch p carries lines of width w centred at x = 0. The three masks differ
only in the complex amplitude t(x) of the light leaving each region:

<!-- huv-table: stack -->
| Mask | Line | Space | Period of t(x) |
|---|---|---|---|
| Binary | 0 (chrome) | 1 | p |
| Attenuated PSM | a = √T·e<sup>iφ</sup> (6 % and 180° by default) | 1 | p |
| Alternating PSM | 0 | +1 and −1 in turn | 2p |

Their Fourier coefficients over one period of t(x), with s = 1 − w/p for the alternating mask, are

```math
\begin{aligned}
\text{binary:}\quad & c_0 = 1 - \frac{w}{p}, & c_m &= -\frac{w}{p}\,\mathrm{sinc}\frac{\pi m w}{p}, \\
\text{attenuated:}\quad & c_0 = 1 + (a - 1)\frac{w}{p}, & c_m &= (a - 1)\frac{w}{p}\,\mathrm{sinc}\frac{\pi m w}{p}, \\
\text{alternating:}\quad & c_n = s\,\mathrm{sinc}\frac{\pi n s}{2}\,(-i)^n \ \ (n\ \text{odd}), & c_n &= 0 \ \ (n\ \text{even}),
\end{aligned}
```

with sinc(u) = sin u / u. For φ = 180° the attenuated line term is the binary one scaled by
1 + √T, and c₀ = 1 − (1 + √T)·w/p. The alternating mask's even coefficients, the zeroth among
them, vanish because t(x + p) = −t(x): a shift by one pitch flips the sign, which only the odd
harmonics of 1/(2p) do. Its orders sit at n/(2p), half the binary spacing. The image is the same Abbe sum as the
[aerial-image explorer](aerial-image.md), with the order frequencies f = n/P + s<sub>j</sub>·NA/λ
on the mask period P (p, or 2p for the alternating mask):

```math
\begin{aligned}
I(x) &= \frac{1}{J}\sum_{j=1}^{J} \Big|\sum_{n:\ |f_{nj}| \le \mathrm{NA}/\lambda} c_n\, e^{i\phi_{nj}}\, e^{2\pi i n x/P}\Big|^2, \\
\phi_{nj} &= 2\pi z\left(\frac{n_\mathrm{m}}{\lambda} - \sqrt{\left(\frac{n_\mathrm{m}}{\lambda}\right)^2 - f_{nj}^2}\right),
\end{aligned}
```

with J = 41 source points spread evenly over |s| ≤ σ, n<sub>m</sub> the image-space index and z the
defocus. The plot of contrast against k₁ treats the source as continuous instead: each point stands
for its stretch of the source, and two orders count together for the part of it from which both
pass. Its curves can lie a few hundredths from the readouts. The defocus phase has the engine's sign ([pipeline](../pipeline.md#stage-2--optics)), as
in the aerial-image explorer. The sign is invisible for a mask with real coefficients and decides,
for an absorber phase other than 0° or 180°, which side of focus is worse. The explorer
evaluates the sum as an intensity Fourier series, and the figure script evaluates it field by
field from the segment integrals; the two agree on every number on this page.

**Why each mask stops where it does.** An image needs two orders inside the pupil together, and two
orders of this grating are at least 1/p apart. The binary and attenuated masks image with the
zeroth order and one first order; for a source of radius σ the pair still fits when
1/p ≤ (1 + σ)·NA/λ, that is k₁ = (p/2)·NA/λ ≥ 1/(2(1 + σ)), 0.5 for coherent light. The
alternating mask's ±1 orders sit symmetrically at ±1/(2p) and fit a pupil 2NA/λ wide down to
k₁ = 0.25 whatever σ is. With coherent light and only those two orders inside (0.25 ≤ k₁ < 0.75)
the image is a pure two-beam fringe:

```math
I(x) = \frac{16}{\pi^2}\,\sin^2\frac{\pi s}{2}\,\sin^2\frac{\pi x}{p},
```

dark at the centre of every line, whatever its width, with contrast 1. The 0.25 floor is the same
one a binary mask reaches only with a dipole matched to the pitch (see the
[aerial-image explorer](aerial-image.md)); what the alternating mask adds is that it gets there
with on-axis light and with two beams of equal strength.

<!-- huv-table: stack -->
| Symbol | Control | What it sets |
|---|---|---|
| mask | Selected mask | which mask the readouts describe (all three are always drawn) |
| w/p | Line width w/p | the opaque (or attenuating) fraction of the pitch |
| T, φ | Attenuated: transmittance T · absorber phase φ | a = √T·e<sup>iφ</sup> |
| λ, NA, n<sub>m</sub> | Wavelength and NA | the presets of the [resolution explorer](resolution.md) |
| k₁ | k₁ of the half-pitch | the pitch p = 2k₁λ/NA |
| σ | Source σ | the 1D source extent in pupil units (0 = coherent) |
| z | Defocus z | the defocus phase φ<sub>nj</sub> |

The readouts are for the selected mask: contrast (I<sub>max</sub> − I<sub>min</sub>)/(I<sub>max</sub>
+ I<sub>min</sub>) over a pitch, NILS = w·|d ln I/dx| at the nominal line edge x = w/2, the minimum
intensity, |c₀| and the k₁ limit above.

## Verify

<!-- huv-table: stack -->
| Setting | Calculator gives | By hand |
|---|---|---|
| Binary, w/p 0.5, k₁ 0.6, σ 0 (orders 0, ±1) | I(0) = 0.0187, peak 1.292, NILS 8.00 | E = ½ − (2/π)cos(2πx/p): (½ − 2/π)², (½ + 2/π)²; at x = p/4, NILS = (p/2)·2E′/E with E = ½, E′ = 4/p, which is 8 |
| Attenuated 6 %, 180°, same | c₀ = 0.378, NILS 13.19 | c₀ = 1 − (1 + √0.06)/2; NILS = 4π\|c₁\|/c₀ with \|c₁\| = (1 + √0.06)/π |
| Alternating, w/p 0.5, σ 0, any k₁ from 0.25 to 0.75 | contrast 1.000, peak 0.811, NILS 3.14 | the two-beam fringe above: peak 8/π², NILS = π |
| Alternating below k₁ 0.25, binary below 0.5, σ 0 | contrast 0 | at most one order passes |
| k₁ 0.45, σ 0.7 | binary 0.790, attenuated 0.910 | 34 of the 41 source points pass the zeroth and one first order (the rest only the zeroth): contrast = 2f\|c₀c₁\|/(c₀² + f c₁²) with f = 34/41 |
| Binary mask, any setting | the [aerial-image explorer's](aerial-image.md) image | the test suite compares the two at 41 points per case to 10<sup>−12</sup> |

## In the engine

The engine builds all three mask types (`MaskConfig.from_features(..., mask_type=...)`), but its
[Kirchhoff mask](../masks.md#mask-model) gives the alternating PSM no phase regions: it is imaged as
binary. The attenuated absorber is √T·e<sup>iφ</sup>, the same as the toy's, with T = 6 % and 180° as
the defaults ([TOML configuration](../configuration.md)). Here are the opening state, a
near-coherent case and the phase error, with flare off and one wavelength:

<!-- verify-example -->
```python
import highuvlith as huv


def engine(mask_type, pitch, sigma, phase_deg=180.0):
    mask = huv.MaskConfig.from_features(
        [{"type": "line_space", "cd": pitch / 2, "pitch": pitch}],
        mask_type=mask_type, transmission=0.06, phase_deg=phase_deg)
    source = huv.SourceConfig(wavelength_nm=193.0, sigma_outer=sigma, bandwidth_pm=0.0, spectral_samples=1)
    optics = huv.OpticsConfig(numerical_aperture=0.93, flare_fraction=0.0)
    return huv.SimulationEngine(source, optics, mask, grid=mask.commensurate_grid(size=256, target_pixel_nm=1.0))


for mt in ("binary", "att_psm", "alt_psm"):
    print(f"{mt:8s} p 166 nm, sigma 0.5:  contrast {engine(mt, 166.0, 0.5).image_contrast():.3f}")
for mt in ("binary", "att_psm"):
    x, i = engine(mt, 249.0, 0.02).compute_aerial_image().cross_section(0.0)
    print(f"{mt:8s} p 249 nm, sigma 0.02: line centre {i[abs(x).argmin()]:.3f}, peak {i.max():.3f}")
e = engine("att_psm", 187.0, 0.5, phase_deg=150.0)
print("att_psm 150 deg, p 187 nm, sigma 0.5: contrast at -100 / 0 / +100 nm "
      + " / ".join(f"{e.image_contrast(z):.3f}" for z in (-100.0, 0.0, 100.0)))
```

???+ success "Output"

    ```text
    binary   p 166 nm, sigma 0.5:  contrast 0.373
    att_psm  p 166 nm, sigma 0.5:  contrast 0.511
    alt_psm  p 166 nm, sigma 0.5:  contrast 0.373
    binary   p 249 nm, sigma 0.02: line centre 0.019, peak 1.292
    att_psm  p 249 nm, sigma 0.02: line centre 0.172, peak 1.369
    att_psm 150 deg, p 187 nm, sigma 0.5: contrast at -100 / 0 / +100 nm 0.151 / 0.741 / 0.460
    ```

<!-- huv-table: stack -->
| 193 nm, NA 0.93, lines of half the pitch | Toy (1D, this page) | Engine (recorded above) | Why |
|---|---|---|---|
| p 166 nm (k₁ 0.40), σ 0.5: binary · attenuated · alternating contrast | 0.519 · 0.666 · 0.861 | 0.373 · 0.511 · 0.373 | the engine's source is a filled disc: more of its points sit near the axis, where only the zeroth order passes, and points off the x axis see a narrower pupil; the same scalar sum over a disc of points gives 0.37 and 0.51 (a check in the explorer's tests). The engine's alternating mask is binary |
| p 249 nm (k₁ 0.60), σ 0.02: binary line centre · peak | 0.0187 · 1.2919 | 0.019 · 1.292 | nearly coherent, so the source shape no longer matters; both give the closed form (½ ∓ 2/π)² |
| same, attenuated 6 % | 0.1723 · 1.3691 | 0.172 · 1.369 | (c₀ ∓ 2\|c₁\|)² |
| p 187 nm, σ 0.5, 150° absorber at z = −100 · 0 · +100 nm | 0.234 · 0.845 · 0.559 | 0.151 · 0.741 · 0.460 | the same direction of the asymmetry (worse at −100 nm), different levels (the 2D source again) |

The engine reads the line centre at the pixel nearest x = 0, half a pixel (0.49 nm) away, which does
not change the third decimal here. The ordering of the masks, the attenuated mask's gain over the
binary one and the sign of the phase-error asymmetry carry over to the engine; the toy's contrast
levels at σ 0.5 do not. The alternating mask's advantage is something only the toy shows, because
the engine has no alternating phase regions.

## What the toy leaves out

All of these matter in practice. The source is a line through the pupil rather than a disc or a
freeform shape; the light is scalar; the mask is infinitely thin, so the etched topography of a real
phase-shift mask and the height of its absorber (mask 3D) are absent, as they are from the engine;
there is one line orientation, so the phase conflicts that made alternating masks hard to apply to
random logic (the [history of resolution enhancement](../history/excimer-duv.md#resolution-enhancement-k₁-below-05-19922004)
tells that story) cannot arise; and there are no aberrations besides defocus, no flare, no film stack
and no resist.

| What the toy leaves out | In the engine | Grade |
|---|---|---|
| Alternating-PSM phase regions | accepted but imaged as binary | 🔶 Simplified |
| Mask 3D | not modelled: a Kirchhoff thin mask, like the toy | 🔶 Simplified |
| A 2D source | conventional, annular, dipole and quadrupole fills | ✅ Implemented |
| Polarization at high NA | the vector TE/TM mode ([vector imaging](../vector-imaging.md)) | ✅ Implemented |
| Aberrations beyond defocus | Fringe-indexed Zernike aberrations | ✅ Implemented |
| Flare | a uniform zeroth-order fraction | 🔶 Simplified |

**Where next:** [Aerial image (1D)](aerial-image.md) · [Masks](../masks.md) · [Excimer lasers & deep UV — resolution enhancement](../history/excimer-duv.md#resolution-enhancement-k₁-below-05-19922004) · [Resolution and depth of focus](resolution.md) · [Talbot carpet](talbot-carpet.md) · [Playground](index.md) · [Capability matrix](../capability-matrix.md#masks-metrics-and-process-window)

## References

- M. D. Levenson, N. S. Viswanathan, R. A. Simpson, "Improving resolution in photolithography
  with a phase-shifting mask," *IEEE Trans. Electron Devices* **29**, 1828–1836 (1982),
  [doi:10.1109/T-ED.1982.21037](https://doi.org/10.1109/T-ED.1982.21037) — the alternating mask.
- M. Born and E. Wolf, *Principles of Optics*, 7th ed., Cambridge University Press (1999)
  — Abbe theory of partially coherent imaging.
- C. A. Mack, *Fundamental Principles of Optical Lithography*, Wiley (2007) — Rayleigh
  scaling and image metrics such as NILS.
