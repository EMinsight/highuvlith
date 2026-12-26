---
hide:
  - toc
description: "A browser explorer for Rayleigh's two scaling laws: the half-pitch k₁λ/NA and the depth of focus k₂λ/NA², paraxial and exact, for every wavelength from g-line to beyond-EUV."
---

# Resolution and depth of focus

**Status:** 🔶 Simplified — Rayleigh's half-pitch k₁λ/NA and depth of focus k₂λ/NA² (with the exact non-paraxial form), computed in your browser; a teaching toy, not the Rust engine · [matrix](../capability-matrix.md#frontends-and-infrastructure)

<p class="huv-lead">How small can one exposure print, and how much focus is left when it does? Rayleigh's two scaling laws answer both: the half-pitch shrinks as λ/NA, the depth of focus as λ/NA², so it shrinks faster. Start by switching the wavelength preset from ArF to EUV, then raise NA and watch the two curves part. A teaching toy on the closed form; the <a href="../pipeline.md">engine</a> images real gratings.</p>

<figure markdown="span">

![Two charts against numerical aperture from 0.2 to 1.45: the half-pitch k₁λ/NA at k₁ = 0.3 and the depth of focus k₂λ/NA² at k₂ = 1 (paraxial dashed, exact solid) for KrF 248 nm, ArF 193 nm dry and in water and EUV 13.5 nm, the calculator's presets as dots; EUV at NA 0.33 gives 12.3 nm and 120 nm.](../assets/images/playground/playground-rayleigh-light.svg#gh-light-mode-only)
![Two charts against numerical aperture from 0.2 to 1.45: the half-pitch k₁λ/NA at k₁ = 0.3 and the depth of focus k₂λ/NA² at k₂ = 1 (paraxial dashed, exact solid) for KrF 248 nm, ArF 193 nm dry and in water and EUV 13.5 nm, the calculator's presets as dots; EUV at NA 0.33 gives 12.3 nm and 120 nm.](../assets/images/playground/playground-rayleigh-dark.svg#gh-dark-mode-only)

<figcaption><strong>Resolution and depth of focus against NA.</strong> Half-pitch k₁λ/NA at k₁ = 0.3 (left) and depth of focus at k₂ = 1 (right: paraxial k₂λ/NA² dashed, the exact quarter-wave form solid, ending where NA reaches the index n) for KrF 248 nm, ArF 193 nm dry and in water (n 1.437) and EUV 13.5 nm; dots are the calculator's presets, hollow where the NA is illustrative. <em>Closed-form toy, same formulas as the calculator; not the engine. No model badge.</em></figcaption>
</figure>

<div class="huv-calc" data-huv-calc="rayleigh">
<noscript>This calculator needs JavaScript. The figure above and the formulas below give the same numbers by hand.</noscript>
</div>

## What to try

Pick a wavelength preset (it also sets an example NA), then vary NA and the process factors;
the plot traces R and DOF against NA with every preset as a dot, and the table compares the
presets at your current k₁ and k₂.

The buttons above the explorer start each experiment below under the same name; Reset returns
to the opening state (ArF dry, 193 nm, NA 0.93, k₁ = 0.3, k₂ = 1).

1. **Shorter wavelength.** Press *Shorter wavelength*: the EUV preset. The half-pitch falls from
   0.3 × 193 / 0.93 = 62.3 nm to 12.3 nm, and the paraxial depth of focus from 193 / 0.93² =
   223 nm to 124 nm (120 nm exact). The wavelength fell by 193 / 13.5 = 14.3 times but R only by
   about five, because the EUV preset's NA is 0.33, not 0.93: both levers enter as λ/NA.
2. **Open the aperture.** Press *Open the aperture*: ArF at NA 0.6. The solid exact curve lies
   below the dashed paraxial one, and the tiles read 483 nm exact against 536 nm paraxial, a ratio
   of 0.90. Drag NA to 0.8: 241 nm against 302 nm, 0.80. These are the 10 % and 20 % overestimates
   Lin reported. Along the way R falls as 1/NA but the paraxial depth of focus as 1/NA², so the
   two curves part as the aperture opens.
3. **The index wall.** Press *The index wall*: NA 1.1 in air. A message says NA cannot reach n
   and the exact depth-of-focus tile shows a dash, because NA = n·sin θ and sin θ cannot exceed 1.
   Raise the medium index above 1.1, or choose the ArF immersion preset, and the value returns.
4. **Immersion's depth of focus.** Press *Immersion's depth of focus*: ArF dry at NA 0.93 in
   water (n = 1.437). R (62.3 nm) and the paraxial depth of focus (223 nm) do not move, since
   neither formula contains n, but the exact depth of focus grows from 153 nm to 283 nm, towards
   k₂·n·λ/NA²: at the same NA, a liquid gains focus, which is what made immersion attractive.
5. **Below the floor.** Press *Below the floor*: ArF immersion at k₁ 0.27 prints R = 38.6 nm,
   the value in [Verify](#verify) below. Push k₁ under 0.25 and a message explains that dense
   lines cannot be printed in one exposure there, because the first diffraction orders no longer
   fit through the pupil with the zeroth; multiple patterning is the way round.

## The model

```math
R = k_1 \frac{\lambda}{\mathrm{NA}}, \qquad p_{\min} = 2R
```

```math
\begin{aligned}
\mathrm{DOF}_{\text{paraxial}} &= k_2 \frac{\lambda}{\mathrm{NA}^2}, \\
\mathrm{DOF}_{\text{exact}} &= \frac{k_2 \lambda}{2n (1-\cos\theta)}, \\
\sin\theta &= \frac{\mathrm{NA}}{n}
\end{aligned}
```

- **R** is the half-pitch of the densest printable lines and p<sub>min</sub> the matching
  pitch. For a single exposure of dense lines k₁ cannot go below 0.25: at smaller pitches
  no first diffraction order fits through the pupil together with the zeroth.
- **DOF** is the total focus range. With k₂ = 1 the paraxial formula is Rayleigh's
  quarter-wave criterion: defocusing by ±λ/(2NA²) adds a quarter-wave path difference at
  the pupil edge.
- **The exact form** applies the same quarter-wave criterion to the non-paraxial defocus
  path difference n·z·(1 − cos θ) in a medium of index n (n ≈ 1.437 for water at 193 nm,
  the value of the simulator's immersion preset).
  Since 1 − cos θ = 2 sin²(θ/2), it scales with the inverse square of the numerical *half*
  aperture, as in B. J. Lin's non-paraxial scaling law (his k₃ corresponds to k₂/4 here).
  It matches the paraxial formula when NA is small and n = 1; at fixed NA an immersion
  medium raises the paraxial limit to k₂·n·λ/NA², the depth-of-focus gain that made
  immersion attractive.

<!-- huv-table: stack -->
| Symbol | Control | What it sets |
|---|---|---|
| λ | Wavelength preset · Wavelength λ | the photon; a preset also sets an example NA and medium index |
| NA | Numerical aperture NA | the half-angle of the light cone the lens accepts, NA = n·sin θ |
| n | Medium index n | the image-space medium: 1 for air or vacuum, 1.437 for water at 193 nm |
| k₁ | Process factor k₁ | everything about the process lumped into one number; 0.25 is the single-exposure floor for dense lines |
| k₂ | DOF factor k₂ | the depth-of-focus criterion; 1 is Rayleigh's quarter wave |

## Verify

<!-- huv-table: stack -->
| Calculator gives | Published value |
|---|---|
| ArF immersion, NA 1.35, k₁ = 0.27: R = 0.27 × 193 / 1.35 = 38.6 nm | 38 nm, ASML NXT:2000i with dipole illumination |
| EUV, NA 0.33, k₁ = 0.32: R = 13.1 nm | 13 nm, ASML NXE systems |
| High-NA EUV, NA 0.55, k₁ = 0.32: R = 7.9 nm | 8 nm, ASML EXE systems |
| DOF at 13.5 nm, NA 0.33, k₂ = 1: 124 nm paraxial, 13.5 / (2 × (1 − cos 19.27°)) = 120 nm exact | Lin: the paraxial formula overestimates DOF by 10 % at NA 0.6 and 20 % at NA 0.8; here 2(1 − cos θ)/NA² = 0.90 and 0.80 |

The example NAs for 436, 365, 157 and 6.7 nm are illustrative round numbers, not a
particular tool's specification.

## In the engine

The engine has no k₁; it images a grating and reports the contrast. Through the
[immersion preset](../optics.md) (NA 1.35, water n = 1.437) with conventional σ 0.9
illumination, the smallest pitch that images is λ/(NA(1 + σ)) = 75.4 nm — the cutoff the
[aerial-image explorer](aerial-image.md)'s limit k₁ = 1/(2(1 + σ)) = 0.263 encodes, while this toy's floor is 0.25 whatever σ — and 2R at k₁ = 0.27 sits just above it:

<!-- verify-example -->
```python
import highuvlith as huv

for pitch_nm in (70.0, 78.0, 100.0):
    r = huv.simulate_line_space(pitch_nm / 2, pitch_nm, wavelength_nm=193.368, na=1.35, sigma=0.9, immersion=True)
    print(f"pitch {pitch_nm:5.1f} nm: contrast {r.contrast:.3f}")
```

???+ success "Output"

    ```text
    pitch  70.0 nm: contrast 0.000
    pitch  78.0 nm: contrast 0.017
    pitch 100.0 nm: contrast 0.353
    ```

<!-- huv-table: stack -->
| Case (193 nm, NA 1.35, σ 0.9) | Toy (this page) | Engine (recorded above) |
|---|---|---|
| 70 nm pitch, k₁ = 0.24 | k₁ 0.24: below the 0.25 floor, the warning shows | contrast 0.000 |
| 78 nm pitch, k₁ = 0.27 (2R at the ASML k₁) | above the floor (the toy draws no image) | contrast 0.017 — resolvable in principle, far too faint to print |
| 100 nm pitch, k₁ = 0.35 | above the floor (the toy draws no image) | contrast 0.353 |

## What the toy leaves out

The toy computes two scaling laws, not an image: k₁ lumps the illumination, the mask, the resist
and the process into one number, and the depth of focus is an optical criterion, not a dose and
line-width tolerance. The engine replaces each of these with a model, graded as the matrix grades
it:

| What the toy leaves out | In the engine | Grade |
|---|---|---|
| An image of the pattern | Hopkins imaging of a thin mask (factorized TCC/SOCS) | ✅ Implemented |
| The illumination behind k₁ | conventional, annular, dipole and quadrupole fills | ✅ Implemented |
| Focus and dose tolerance | process window and exposure-latitude analysis on a constant-threshold resist | 🔶 Simplified |
| Aberrations | Fringe-indexed Zernike aberrations | ✅ Implemented |
| Polarization at high NA | the vector TE/TM mode ([vector imaging](../vector-imaging.md)) | ✅ Implemented |

**Where next:** [Aerial image (1-D)](aerial-image.md), the image behind k₁ · [Photon shot noise](shot-noise.md) · [Lithography arithmetic](../nodes/litho-math.md) · [Optics](../optics.md) · [Metrics and process window](../metrics-and-process-window.md) · [Playground](index.md) · [Capability matrix](../capability-matrix.md)

## References

- C. A. Mack, *Fundamental Principles of Optical Lithography*, Wiley (2007) — Rayleigh
  scaling, depth of focus and image metrics such as NILS.
- B. J. Lin, "The k₃ coefficient in nonparaxial λ/NA scaling equations for resolution,
  depth of focus, and immersion lithography", *J. Microlithography, Microfabrication, and
  Microsystems* (JM3, today *J. Micro/Nanopatterning, Materials, and Metrology*) **1**(1),
  7–12 (2002), [doi:10.1117/1.1445798](https://doi.org/10.1117/1.1445798)
  — the non-paraxial depth of focus and its 10–20 % correction at NA 0.6–0.8.
- ASML product pages for the example NAs:
  [NXT:870](https://www.asml.com/en/products/duv-lithography-systems/twinscan-nxt870) (KrF, NA up to 0.80),
  [NXT:1470](https://www.asml.com/en/products/duv-lithography-systems/twinscan-nxt1470) (ArF, NA up to 0.93),
  [NXT:2000i](https://www.asml.com/en/products/duv-lithography-systems/twinscan-nxt2000i) (ArF immersion, NA 1.35),
  [EUV systems](https://www.asml.com/en/products/euv-lithography-systems) (NA 0.33 and 0.55).

