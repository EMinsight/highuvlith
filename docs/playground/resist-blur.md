---
hide:
  - toc
description: "A browser explorer for resist blur and contrast: a Gaussian blur smooths the aerial image before the resist records it, the resist contrast shapes the developed profile, and at small pitch the blur, not the lens, can set the resolution."
---

# Resist blur and contrast

**Status:** 🔶 Simplified — the 1D aerial toy's image, blurred by a Gaussian and developed through a contrast curve, computed in your browser; a teaching toy, not the Rust engine · [matrix](../capability-matrix.md#frontends-and-infrastructure)

<p class="huv-lead">Why does a 5 nm blur barely matter at 193 nm and matter a lot at EUV? The resist does not record the aerial image itself: acid diffusion in the bake, and at EUV freed electrons, smear it first.</p>

<!-- playground-resistblur -> playground/resist-blur.md -->
<figure markdown="span">

![Resist-blur explorer opening state, EUV 13.5 nm, NA 0.33, 32 nm pitch, 5 nm blur: left, the aerial image (contrast 0.602) and the blurred one (0.372) with the threshold, above the developed resist, 15.2 nm wide at half thickness; right, contrast against pitch for no blur, 5 and 10 nm.](../assets/images/playground/playground-resistblur-light.svg#gh-light-mode-only)
![Resist-blur explorer opening state, EUV 13.5 nm, NA 0.33, 32 nm pitch, 5 nm blur: left, the aerial image (contrast 0.602) and the blurred one (0.372) with the threshold, above the developed resist, 15.2 nm wide at half thickness; right, contrast against pitch for no blur, 5 and 10 nm.](../assets/images/playground/playground-resistblur-dark.svg#gh-dark-mode-only)

<figcaption><strong>The resist-blur explorer's opening state.</strong> EUV 13.5 nm, NA 0.33, σ 0.7, 16 nm lines on a 32 nm pitch. A 5 nm Gaussian blur cuts the contrast from 0.602 to 0.372; a resist of contrast γ 5 then keeps 98 % of the film on the line and 4.7 % in the space. Right: the same blur halves the contrast at 26.7 nm pitch, just above the lens cutoff of 24.1 nm. <em>Closed-form toy, same formulas as the explorer; not the engine.</em></figcaption>
</figure>

<div class="huv-calc" data-huv-calc="resistblur">
<noscript>This explorer needs JavaScript. The figure above shows its opening state and the formulas below describe what it computes.</noscript>
</div>

A Gaussian blur keeps the mean and damps each harmonic of the image by a factor that depends on
blur ÷ pitch, so it costs most where the pitch is smallest, and there the resist, not the lens, can set
the resolution. Start at the EUV opening state, then switch the wavelength. This is a teaching toy in
one dimension; the [engine's resist chain](../processes/resist-models.md) is much richer.

## What to try

1. **Read the opening state.** EUV 13.5 nm, NA 0.33, σ 0.7, 16 nm lines on a 32 nm pitch
   (k₁ 0.39) and a 5 nm blur. The solid blurred image is the dashed aerial one squeezed
   towards its mean: the contrast falls from 0.602 to 0.372, a factor of 0.618, and NILS from
   1.89 to 1.17. The printed line hardly moves (15.5 nm before blur, 15.2 nm after) because
   the 0.3 threshold sits close to the mean, where the two curves cross. The last tile names the
   pitch at which this blur halves a two-beam image's contrast, 26.7 nm, just above the lens
   cutoff of 24.1 nm: at this pitch the blur and the lens are comparable limits. The 5 nm is
   inside the 4.5–5.5 nm deprotection blur that the
   [resist-models page](../processes/resist-models.md#car-bake-defaults-and-a-literature-reference-point)
   quotes for a chemically amplified EUV resist baked at 110 °C. The source [2] reads it as the
   standard deviation σ of a Gaussian point-spread function, the toy's σ<sub>b</sub>, and calls it
   a rough estimate: it was fitted, without acid–quencher reactions, to the thickness a film lost
   after open-frame exposures with low-energy electrons, so it is a blur through the depth of the
   film, not one measured across a printed line.
2. **No blur.** The scenario sets σ<sub>b</sub> to 0: the solid curve lies on the dashed
   one and both contrast numbers agree. This is what every aerial-image-only calculation,
   including the engine's constant-threshold process window, assumes.
3. **Immersion, same blur.** Switch the wavelength to ArF in water (NA 1.35). The pitch moves to
   112 nm so that k₁ stays put, and the aerial contrast stays 0.602, but the same 5 nm blur now
   keeps 96 % of it instead of 62 %. Blur is a length in the resist; it does not shrink with the
   wavelength, so each step to a shorter wavelength makes it a larger fraction of the pitch.
4. **A low-contrast resist.** Back at the opening state, set γ to 1.5. The developed line keeps
   only 76 % of the film at its centre and the space keeps 29 %, yet the printed CD, read at half
   thickness, stays at 15.2 nm: γ shapes the profile, not the width where the resist is half
   gone. Raise γ to 20 and the edges stand up, but no γ restores the contrast the blur took.
5. **A 30 nm bake.** The engine's default diffusion length is 30 nm (on the
   [resist-models page](../processes/resist-models.md#process-regime), for a 157 nm resist). At
   the immersion pitch of 112 nm it keeps 24 % of the contrast, and it halves a two-beam image's
   contrast already at a 160 nm pitch, well above the lens cutoff of 84 nm: in the lower plot the
   solid curve falls far below the dashed one at every pitch the lens only just resolves. Now
   switch to EUV: at 32 nm nothing is left, and the message says the line no longer prints.

## The model

The aerial image is the [aerial-image toy's](aerial-image.md) 1D partially coherent image of a
line/space grating (scalar, thin mask, 41 source points on one diameter of the pupil, in focus). The
plot of contrast against pitch treats the source as continuous instead, so its curves run without a
step for every point; the readouts lie within 0.03 of them.
A periodic image is a sum of harmonics of the pitch p, and a Gaussian blur of standard deviation
σ<sub>b</sub> multiplies each one by the Fourier transform of the Gaussian:

```math
\begin{aligned}
I(x) &= \sum_{q \ge 0} \left[a_q \cos\frac{2\pi q x}{p} + b_q \sin\frac{2\pi q x}{p}\right], \\
\tilde I(x) &= \sum_{q \ge 0} G_q \left[a_q \cos\frac{2\pi q x}{p} + b_q \sin\frac{2\pi q x}{p}\right],
\qquad G_q = \exp\left(-\frac{2\pi^2 \sigma_b^2 q^2}{p^2}\right).
\end{aligned}
```

G<sub>0</sub> = 1, so the mean dose is conserved, and σ<sub>b</sub> → 0 returns the aerial image.
σ<sub>b</sub> is the engine's diffusion length L<sub>D</sub>, the standard deviation of its
Gaussian bake (σ = √(2Dt) for a diffusivity D and bake time t) [1], with the same transfer function
exp(−2π²σ²f²) as the engine's exact spectral helper. For a pitch below λ/NA no source point passes
both first orders and no second order passes, so the image is a pure first harmonic,
I = a<sub>0</sub> + a<sub>1</sub>cos(2πx/p), and the contrast after blur is the aerial contrast
times G<sub>1</sub>. Setting G<sub>1</sub> = ½ gives the pitch at which the blur halves it, to set
against the lens cutoff below which no first order passes at all:

```math
p_{1/2} = \pi \sigma_b \sqrt{\frac{2}{\ln 2}} \approx 5.34\,\sigma_b,
\qquad
p_\mathrm{cut} = \frac{\lambda}{(1 + \sigma_\mathrm{out})\,\mathrm{NA}}.
```

p<sub>1/2</sub> does not depend on λ, p<sub>cut</sub> does: that is the whole story of the lead.
A 5 nm blur halves the contrast at 26.7 nm; the 2 nm acid-generation blur the
[future section](../future/index.md#electron-blur) quotes for EUV would halve it at 10.7 nm.

**Development.** The resist reads Ĩ(x) as a relative dose, and each column keeps the thickness a
positive resist's contrast curve gives for that dose, as if it were an open-frame exposure:

```math
T(x) = \frac{1}{1 + \left(\tilde I(x)/t\right)^{n}},
\qquad n = \frac{4\gamma}{\ln 10}.
```

T = ½ exactly where Ĩ = t, so the printed CD (the line width at half thickness, the same as the
constant-threshold width of the aerial-image toy) does not depend on γ. The exponent is chosen so
that γ is the steepest slope −dT/d(log₁₀ dose) of the curve, reached at Ĩ = t, which is how a
contrast γ is read off a measured curve: by hand, dT/d(ln Ĩ) = −n/4 at Ĩ = t, and one decade is
ln 10. At the edge the profile slope is then dT/dx = −(γ/ln 10)·d ln Ĩ/dx: the resist's γ
multiplies the image log-slope the blur has already reduced. The curve's shape, a logistic in
log dose, is the toy's own choice of a smooth curve with that steepest slope, not a fitted resist
model, and applying it column by column ignores development sideways: read γ and t, not the
exact shape of the profile.

The readouts are the contrast (I<sub>max</sub> − I<sub>min</sub>)/(I<sub>max</sub> + I<sub>min</sub>)
before and after blur, NILS = w·|d ln I/dx| at the mask edge x = w/2 (the aerial-image toy's
definition), the printed CD, the 10–90 % width of the developed edge and p<sub>1/2</sub>. Each
symbol maps to one control:

<!-- huv-table: stack -->
| Symbol | Control | What it sets |
|---|---|---|
| λ, NA | Wavelength and NA | the presets of the aerial-image toy; changing it keeps k₁ = p·NA/(2λ) |
| σ<sub>out</sub>, σ<sub>in</sub> | σ outer · σ inner | the 1D source; σ inner above 0 makes two poles |
| p, w | Pitch · line width | the grating; the line width is a fraction of the pitch |
| σ<sub>b</sub> | Blur length | the Gaussian's standard deviation (the engine's PEB diffusion length) |
| γ, t | Resist contrast γ · threshold | the contrast curve's steepness (illustrative) and the dose that leaves half the film, in units of the clear-field intensity |

## Verify

<!-- huv-table: stack -->
| Setting | What the explorer shows | By hand |
|---|---|---|
| Opening state, aerial image | contrast 0.602 | 24 of the 41 source points pass one first order (f = 24/41), each giving c₀² + c₁² + 2c₀c₁cos(2πx/p) with c₀ = ½, c₁ = −1/π, so the contrast is (f/π)/(¼ + f/π²) = 0.602 |
| Opening state, 5 nm blur | contrast 0.372 | 0.602 × exp(−2π²·5²/32²) = 0.602 × 0.618 |
| NILS before and after | 1.89 → 1.17 | π × contrast for a 1:1 cosine image, whose mask edge sits at p/4 |
| Printed CD after blur | 15.2 nm | (p/π)·arccos((I₀ − t)/(0.618·f/π)) with I₀ = ¼ + f/π² = 0.309 and t = 0.3 |
| σ<sub>b</sub> = 0 | the two curves coincide | G<sub>q</sub> = 1 for every q |
| Any σ<sub>b</sub> | the image keeps its mean | G<sub>0</sub> = 1 |
| γ from 0.5 to 20 | the printed CD does not move | T = ½ where Ĩ = t, for any n |
| 5 nm and 30 nm blur | halves contrast at 26.7 and 160.1 nm | πσ<sub>b</sub>√(2/ln 2) |

The explorer computes the harmonics by a discrete Fourier transform of the aerial toy's samples, and
for the curves against pitch from the share of the source from which each pair of orders passes;
its tests check the result against the closed forms above, and the fallback figure's script
rebuilds the same numbers a second way, from the products of the diffraction orders.

## In the engine

The engine's Gaussian bake acts on an image's harmonics exactly as the toy's does. Below, its own
2D aerial images at the toy's two pitches are baked with `peb_gaussian`, the exact spectral
Gaussian, and the contrast ratio matches exp(−2π²σ²/p²) to the four digits printed. The contrasts
themselves are lower than the toy's 0.602, because the engine's source is a filled disc rather than
a line, and the immersion preset adds 2 % flare (the EUV preset none); its ArF line is 193.4 nm rather than 193.

<!-- verify-example -->
```python
import math
import highuvlith as huv
from highuvlith.api import peb_gaussian


def contrast(row):
    return (row.max() - row.min()) / (row.max() + row.min())


euv = (huv.SourceConfig.lpp_sn_13nm5(sigma=0.7), huv.OpticsConfig.euv_nxe())
arfi = (huv.SourceConfig.arf_laser(sigma=0.7), huv.OpticsConfig.immersion_193i())
for (source, optics), pitch, blur in ((euv, 32.0, 5.0), (arfi, 112.0, 5.0), (arfi, 112.0, 30.0)):
    field = 2 * pitch  # two periods on a 256-pixel grid
    engine = huv.SimulationEngine(source, optics, huv.MaskConfig.line_space(cd_nm=pitch / 2, pitch_nm=pitch),
                                  grid=huv.GridConfig(size=256, pixel_nm=field / 256))
    image = engine.compute_aerial_image(focus_nm=0.0).intensity  # (y, x)
    volume = huv.VolumetricResult.from_array(image[None], (0.0, field), (0.0, field), (0.0, 1.0))
    baked = peb_gaussian(volume, blur).values[0]
    before, after = contrast(image[128]), contrast(baked[128])
    print(f"{source.wavelength_nm:5.1f} nm, NA {optics.numerical_aperture:.2f}, {pitch:3.0f} nm pitch, {blur:2.0f} nm bake: "
          f"contrast {before:.3f} -> {after:.3f}, ratio {after / before:.4f}, "
          f"exp(-2 pi^2 s^2/p^2) {math.exp(-2 * math.pi**2 * blur**2 / pitch**2):.4f}")
```

???+ success "Output"

    ```text
     13.5 nm, NA 0.33,  32 nm pitch,  5 nm bake: contrast 0.455 -> 0.281, ratio 0.6176, exp(-2 pi^2 s^2/p^2) 0.6176
    193.4 nm, NA 1.35, 112 nm pitch,  5 nm bake: contrast 0.446 -> 0.429, ratio 0.9614, exp(-2 pi^2 s^2/p^2) 0.9614
    193.4 nm, NA 1.35, 112 nm pitch, 30 nm bake: contrast 0.446 -> 0.108, ratio 0.2426, exp(-2 pi^2 s^2/p^2) 0.2426
    ```

The engine's full 2D resist chain, `SimulationEngine.compute_resist_profile`, exposes with Dill
kinetics, bakes the latent image with the Gaussian of length `peb_diffusion_nm` and develops the
centre row with the Mack rate. At the immersion pitch it shows the same trend as the toy's
30 nm-bake scenario, the line losing height and the space no longer clearing to the bottom, but not
the same numbers: its resist (the default VUV fluoropolymer, constants illustrative) and its
development are different models.

<!-- verify-example -->
```python
import highuvlith as huv

pitch = 112.0
for blur in (0.0, 15.0, 30.0):
    engine = huv.SimulationEngine(
        huv.SourceConfig.arf_laser(sigma=0.7), huv.OpticsConfig.immersion_193i(),
        huv.MaskConfig.line_space(cd_nm=pitch / 2, pitch_nm=pitch),
        resist=huv.ResistConfig(peb_diffusion_nm=blur),  # Dill A/B/C and Mack defaults of the VUV resist
        grid=huv.GridConfig(size=256, pixel_nm=2 * pitch / 256),
    )
    profile = engine.compute_resist_profile(dose_mj_cm2=30.0, focus_nm=0.0, dev_time_s=60.0)
    h = profile.height_nm
    print(f"PEB {blur:2.0f} nm: line top {h.max():5.1f} nm, space floor {h.min():4.1f} nm of {profile.thickness_nm:.0f} nm")
```

???+ success "Output"

    ```text
    PEB  0 nm: line top 123.3 nm, space floor  0.0 nm of 150 nm
    PEB 15 nm: line top 115.3 nm, space floor  0.0 nm of 150 nm
    PEB 30 nm: line top 100.5 nm, space floor  5.6 nm of 150 nm
    ```

<!-- huv-table: stack -->
| Compared | Toy (this page) | Engine (recorded above) |
|---|---|---|
| First-harmonic ratio of a Gaussian blur | exp(−2π²σ<sub>b</sub>²/p²): 0.618, 0.961, 0.243 | the same to four digits through `peb_gaussian` (Post-exposure bake ✅ Implemented) |
| What is blurred | the dose image, as if acid were made in proportion to dose | the Dill latent image m = exp(−C·D·I<sub>eff</sub>), nonlinear in dose, so the two agree only while C·D·I<sub>eff</sub> ≪ 1; `compute_resist_profile` uses a separable kernel truncated at 3σ |
| Aerial image | 1D, 41 source points on a line, no flare | 2D filled-disc source, Hopkins TCC/SOCS, 2 % flare at 193 nm, none at 13.5 nm |
| Development | a contrast curve, each column on its own | the Mack rate for 60 s, a vertical etch of the centre row (2D development 🔶 Simplified) |

## What the toy leaves out

What the toy leaves out, all of which matter in practice: exposure is linear in dose (no Dill
kinetics, no bleaching, no saturation), the bake is a pure blur with no acid–quencher chemistry, the
film has no depth (no absorption, no standing waves), development is a static contrast curve with no
rate or time, and everything is deterministic. In a real resist the same diffusion that blurs the
image also averages the chemical noise; Gallatin formalized the consequence, that for a
conventional chemically amplified resist resolution, roughness and sensitivity cannot all be
improved together [3]. The toy shows only the resolution side.

| What the toy leaves out | In the engine | Grade |
|---|---|---|
| Nonlinear exposure (Dill A, B, C) | 2D resist exposure (Dill ABC), depth-averaged | 🔶 Simplified |
| A bake of the latent image along x, y and z | Post-exposure bake (anisotropic Gaussian) | ✅ Implemented |
| Acid and quencher reaction–diffusion | Chemically amplified bake, illustrative constants | 🔶 Simplified |
| A development rate and time | 2D development (Mack / threshold), centre row | 🔶 Simplified |
| Depth: absorption and standing waves | Volumetric (z-resolved) exposure | 🔶 Simplified |
| Photoelectron and secondary-electron blur at EUV | not modelled | — |
| Shot noise and edge roughness | LER/LWR Monte Carlo, with no resist blur in the loop | 🔶 Simplified |

**Where next:** [Resist models](../processes/resist-models.md) · [Aerial image](aerial-image.md) · [Process window](process-window.md) · [Stochastic failures](stochastic-failures.md) · [The stochastic frontier](../future/stochastic-frontier.md) · [Pipeline — resist](../pipeline.md#stage-6--resist) · [Playground](index.md) · [Capability matrix](../capability-matrix.md#resist-and-development)

## References

1. C. A. Mack, *Fundamental Principles of Optical Lithography*, Wiley (2007) — the PEB diffusion
   length and image metrics such as NILS.
2. S. Bhattarai, *Study of Line Edge Roughness and Interactions of Secondary Electrons in
   Photoresists for EUV Lithography*, PhD thesis, University of California at Berkeley, Technical
   Report UCB/EECS-2017-125 (2017),
   [www2.eecs.berkeley.edu/Pubs/TechRpts/2017/EECS-2017-125.html](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2017/EECS-2017-125.html)
   — section 4.7 and Fig. 4.14: the deprotection blur, "around 4.5 to 5.5 nm for 110 °C bake",
   read off the standard deviation σ of a Gaussian deprotection point-spread function. The
   resist-models page cites it together with S. Bhattarai, A. R. Neureuther and P. P. Naulleau,
   *J. Vac. Sci. Technol. B* **35**(6), 061602 (2017),
   [doi:10.1116/1.4991054](https://doi.org/10.1116/1.4991054).
3. G. M. Gallatin, "Resist blur and line edge roughness," *Proc. SPIE* **5754**, Optical
   Microlithography XVIII (2005), [doi:10.1117/12.607233](https://doi.org/10.1117/12.607233).
