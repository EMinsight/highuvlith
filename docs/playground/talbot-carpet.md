---
hide:
  - toc
description: "A browser explorer for the Talbot carpet: the field behind a grating re-forms itself at the Talbot length, shifts and halves its period in between, and averaging the exposure over a gap scan prints half the mask period without a lens."
---

# Talbot carpet

**Status:** 🔶 Simplified — the scalar field behind a thin 1-D amplitude grating under a coherent plane wave, computed in your browser from its diffraction orders; a teaching toy, not the Rust engine · [matrix](../capability-matrix.md#frontends-and-infrastructure)

<p class="huv-lead">Light a grating with a plane wave and, with no lens anywhere, a sharp copy of it appears a fixed distance behind it, then again at twice that distance. In between, the copy shifts by half a period and breaks into finer patterns, and averaging the exposure over that distance prints lines at half the mask period. Move the plane through the carpet and watch the profile, then switch on a gap scan. A teaching toy: the <a href="../processes/talbot.md">engine's Talbot model</a> uses the same equations and adds 2-D gratings, phase gratings, a source bandwidth and the resist.</p>

<figure markdown="span">

![The Talbot toy's opening state: the intensity behind a 100 nm grating, 25 % open, at 13.5 nm over two periods and two Talbot lengths, self-imaging at z_T = 1481 nm; right, the profile at z_T (contrast 0.979) and the average over a one-z_T gap scan, period 50 nm.](../assets/images/playground/playground-talbot-light.svg#gh-light-mode-only)
![The Talbot toy's opening state: the intensity behind a 100 nm grating, 25 % open, at 13.5 nm over two periods and two Talbot lengths, self-imaging at z_T = 1481 nm; right, the profile at z_T (contrast 0.979) and the average over a one-z_T gap scan, period 50 nm.](../assets/images/playground/playground-talbot-dark.svg#gh-dark-mode-only)

<figcaption><strong>The Talbot toy's opening state.</strong> A 100 nm binary amplitude grating, 25 % open, lit at 13.5 nm, orders up to ±10 with exact angular-spectrum phases: (left) the carpet over two periods and two Talbot lengths z<sub>T</sub> = 2p²/λ = 1481 nm, each cell the mean over its area, the quarter, half and full Talbot planes marked; (right) the profile at z<sub>T</sub>, bright under the open slits again (contrast 0.979), and the exposure averaged over a one-z<sub>T</sub> gap scan from there: period 50 nm, half the mask period, contrast 0.414, with a 2.3 % period-p residue. <em>Closed-form toy, same formulas as the explorer; not the engine. No model badge.</em></figcaption>
</figure>

<div class="huv-calc" data-huv-calc="talbot">
<noscript>This explorer needs JavaScript. The figure above shows its opening state and the formulas below describe what it computes.</noscript>
</div>

## What to try

1. **Find the self-image.** Choose *Self-image*: the plane sits one Talbot length z<sub>T</sub> behind the
   mask and the bright lines sit under the open slits (shaded) again. The copy is softer than the mask:
   at this pitch only the orders up to ±7 propagate (the higher ones die out within nanometres of the mask),
   and the phases of the higher propagating orders are not exactly where the paraxial rule puts them (see the
   model below).
2. **Go half way.** Choose *Half plane*: at z<sub>T</sub>/2 the same image returns shifted by half a period,
   bright under the opaque bars. A fixed mask-to-wafer gap therefore prints the pattern, its negative
   or something in between, depending on where in the carpet the wafer sits.
3. **A quarter of the way.** Choose *Quarter plane*: a 25 % open grating shows two bright lines per period,
   and the period in the plane tile reads p/2. The two lines are unequal; tick *Paraxial phases* and they become equal,
   which shows that the inequality comes from the non-paraxial phases of the higher orders. At 50 % open the
   paraxial theory with infinitely many orders predicts a flat profile here; with ±10 orders it ripples
   between 0.25 and 0.60, and with exact phases the contrast is 0.61, so this plane is uniform only in that
   ideal limit.
4. **Three beams.** Choose *Three beams*: at p = 20 nm, below 2λ, only the orders 0 and ±1 propagate.
   The carpet repeats exactly, but every 0.869 z<sub>T</sub> (the exact length in the Talbot-length tile),
   not every 2p²/λ: compare the plane at 0.869 with the plane at 1.
5. **Scan the gap.** Choose *Endless scan*: the dashed curve is the exposure averaged over every gap from
   the plane onward. Only pairs of orders +m and −m survive the average, so its period is p/2 with no
   period-p residue, wherever the plane is. Then set the scan to 1 z<sub>T</sub>: with exact phases a
   residue of 2.3 % remains, and longer scans reduce it, to 0.7 % at 20 z<sub>T</sub>; tick *Paraxial
   phases* and one z<sub>T</sub> is already enough.

## The model

A thin binary amplitude grating of period p, open over a slit of width f·p centred at x = 0, has the
Fourier coefficients of [Talbot lithography](../processes/talbot.md#grating-orders). Each order m is a
plane wave of transverse frequency m/p; behind the mask it advances with its own longitudinal wavenumber,
and dropping the common carrier e<sup>ikz</sup> the field and the intensity are

```math
c_0 = f, \qquad c_m = f\,\mathrm{sinc}(m f) = \frac{\sin \pi m f}{\pi m}, \qquad
U(x, z) = \sum_{m=-M}^{M} c_m\, e^{2\pi i m x/p}\, e^{i\gamma_m z}, \qquad I = |U|^2,
```

```math
\gamma_m = -\frac{2\pi\, (m/p)^2}{1/\lambda + \sqrt{1/\lambda^2 - (m/p)^2}}
\quad\text{(exact)}, \qquad
\gamma_m \approx -\frac{\pi \lambda m^2}{p^2} \quad\text{(paraxial)}.
```

Orders with m/p > 1/λ are evanescent: the square root becomes imaginary and they die out within a few
nanometres. Paraxially every order is back in phase after the **Talbot length**, and half way the image is
shifted by p/2; the exact rephasing length of the orders 0 and ±1 is shorter:

```math
z_T = \frac{2p^2}{\lambda}, \qquad
z_T^{\text{exact}} = \frac{p^2}{\lambda}\left(1 + \sqrt{1 - \lambda^2/p^2}\right).
```

The higher orders drift: at z<sub>T</sub> the exact phase of order m lags the paraxial one by about
πλ²m⁴/(2p²), the first term of the expansion of the square root. At λ/p = 0.135 that is 0.029 rad for
m = 1, 0.46 rad for m = 2 and 2.3 rad for m = 3 (the full square root gives 0.029, 0.48 and 2.5 rad), so
beyond the first two orders the revival is only approximate, and the field is exactly periodic in z only
when three orders propagate (p < 2λ). For a given order the lag falls as 1/p², so a coarser grating
revives more of its orders well, about √(p/λ) of them, even though more orders propagate.

**Gap scan (displacement Talbot).** Averaging I over the gaps z to z + L averages each pair of orders over
its beat; the toy does it in closed form, and an endless scan keeps only pairs with equal phase rates,
m and −m:

```math
\bar I(x) = \sum_{m,n} c_m c_n\, \big\langle e^{i(\gamma_m - \gamma_n^*) z'} \big\rangle_{z' \in [z,\, z+L]}\, e^{2\pi i (m-n) x/p}
\;\xrightarrow{\ L\to\infty\ }\; \sum_{m} |c_m|^2 + 2 \sum_{m>0} c_m c_{-m} \cos\frac{4\pi m x}{p},
```

with the sums over the propagating orders in the limit. Only even harmonics are left, so the period is
p/2. The carpet's cells are the same average taken over each cell's own height and width, so the fine
structure is averaged rather than aliased. The readouts are the contrast
(I<sub>max</sub> − I<sub>min</sub>)/(I<sub>max</sub> + I<sub>min</sub>), the period p/k of the strongest
harmonic k, and the period-p residue: the largest odd harmonic as a fraction of the strongest. Intensities
are in units of the incident plane wave.

<!-- huv-table: stack -->
| Symbol | Control | What it sets |
|---|---|---|
| p, f | Grating period · open fraction | the orders' frequencies m/p and coefficients c<sub>m</sub> |
| M | Highest order kept | the orders −M…M in the sums (the engine's default is also 10) |
| λ | Wavelength · paraxial phases | the phase rates γ<sub>m</sub>, exact or paraxial, and which orders propagate |
| z | Plane z, in units of z<sub>T</sub> = 2p²/λ | the plane whose profile is drawn; a solid line marks it on the carpet, dashed lines the Talbot planes and the end of the scan |
| L | Gap scan from the plane | the averaging range [z, z + L]; "endless" is the stationary image |

## Verify

<!-- huv-table: stack -->
| Setting | The calculator shows | By hand, or from the engine |
|---|---|---|
| Opening state (p 100 nm, λ 13.5 nm) | z<sub>T</sub> 1,481 nm, exact 1,475 nm | 2p²/λ = 20 000/13.5 = 1481.5 nm; (p²/λ)(1 + √(1 − 0.135²)) = 740.74 × 1.9908 = 1474.7 nm; the engine prints 1481.48 and 1474.70 below |
| *Three beams* (p 20 nm) | the exact length is 0.869 z<sub>T</sub>; the profile at 0.869 repeats at 1.738 | (1 + √(1 − 0.675²))/2 = (1 + 0.7378)/2 = 0.869 |
| Paraxial phases, plane 0.5 | the plane-0 profile shifted by p/2 | e<sup>−iπm²</sup> = (−1)<sup>m</sup> shifts every order by half a period |
| Paraxial phases, plane 0.25, open fraction 0.5 | a ripple from 0.25 to 0.60 | U = t<sub>even</sub> − i·t<sub>odd</sub> gives I = 1/4 + (t<sub>M</sub>(x) − 1/2)², flat only as M → ∞ |
| *Endless scan* | period 50 nm, residue 0 %, mean intensity 0.237 | only ±m pairs survive; the mean is Σ\|c<sub>m</sub>\|² over \|m\| ≤ 7, 0.2375, against f = 0.25 for all orders (Parseval) |
| Opening state, 1 z<sub>T</sub> scan | contrast 0.414, period 50 nm, residue 2.3 % | the figure script's independent Simpson quadrature over z gives the same three numbers |

## In the engine

The engine's [`simulate_talbot`](../processes/talbot.md#python) computes the same field for the toy's
opening state: a 100 nm grating, 25 % open, at 13.5 nm, orders up to ±10, exact propagation, with the gap
and the scan length both defaulting to z<sub>T</sub>.

<!-- verify-example -->
```python
from highuvlith.api import simulate_talbot

r = simulate_talbot(13.5, 100.0, duty_cycle=0.25, max_order=10, nx=8)  # gap and scan default to z_T
print(f"z_T = {r.talbot_length_nm:.2f} nm, exact 0/±1 = {r.talbot_length_exact_nm:.2f} nm, status {r.status}")
for name, img in (("coherent at z_T", r.coherent_image), ("DTL, 1 z_T scan", r.dtl_image),
                  ("stationary", r.stationary_image)):
    print(f"{name:16s} x = 12.5 nm: {img[0][0]:.7f}   x = 37.5 nm: {img[0][1]:.7f}")
```

???+ success "Output"

    ```text
    z_T = 1481.48 nm, exact 0/±1 = 1474.70 nm, status 🔶
    coherent at z_T  x = 12.5 nm: 0.4127427   x = 37.5 nm: 0.0249713
    DTL, 1 z_T scan  x = 12.5 nm: 0.1857561   x = 37.5 nm: 0.1813183
    stationary       x = 12.5 nm: 0.1811997   x = 37.5 nm: 0.1811997
    ```

<!-- huv-table: stack -->
| Opening state, intensity at x = 12.5 nm / 37.5 nm | Toy (this page) | Engine (recorded above) |
|---|---|---|
| Coherent, plane z<sub>T</sub> | 0.4127427 / 0.0249713 | 0.4127427 / 0.0249713 |
| Gap scan of 1 z<sub>T</sub> from z<sub>T</sub> | 0.1857561 / 0.1813183 | 0.1857561 / 0.1813183 |
| Endless scan (stationary image) | 0.1811997 / 0.1811997 | 0.1811997 / 0.1811997 |
| What differs | carpet cells are area means; the scan average treats evanescent orders exactly | carpet rows are point samples; a finite scan evaluates evanescent orders at mid-gap, which matters only within a few nanometres of the mask |

The two agree to the seven printed digits because they are the same model: thin Kirchhoff orders,
exact angular-spectrum phases, the same ±10 orders. The engine goes further, with phase gratings,
2-D hole arrays, achromatic (broadband) exposure and the resist volume.

## What the toy leaves out

The toy is monochromatic and one-dimensional, and its mask is an ideal thin screen: a real grating has
thickness and its own diffraction (mask 3-D effects), and a real source is neither perfectly coherent nor
monochromatic. It has no resist, and its gap is vacuum (a medium of index n would replace λ by λ/n).

| What the toy leaves out | In the engine | Grade |
|---|---|---|
| Phase gratings, 2-D hole arrays | `grating="phase"`, `"holes_square"`, `"holes_hex"` | 🔶 Simplified |
| A source bandwidth (achromatic Talbot) | the ATL spectral average beyond z<sub>A</sub> = 2p²/Δλ | 🔶 Simplified |
| The resist | the Talbot resist volume (in-resist k<sub>z</sub>, absorption), which feeds the volumetric development tiers | 🔶 Simplified |
| Two-grating EUV interference | `simulate_euv_il`, fringes of period p/(2m) | 🔶 Simplified |
| Mask thickness, partial coherence | not modelled in the engine either ([limits](../processes/talbot.md#limits)) | — |

**Where next:** [Talbot lithography](../processes/talbot.md) · [Interference and two-photon](../processes/interference-volumetric.md) · [Alternatives to projection](../future/alternative-patterning.md) · [Partially coherent aerial image](aerial-image.md) · [Playground](index.md) · [Capability matrix](../capability-matrix.md#deep-layer-and-non-projection-processes)

## References

- H. F. Talbot, "Facts relating to optical science. No. IV," *Philos. Mag.* **9**, 401–407 (1836) —
  discovery of self-imaging.
- Lord Rayleigh, "On copying diffraction-gratings, and on some phenomena connected therewith,"
  *Philos. Mag.* **11**, 196–205 (1881) — the self-imaging distance 2p²/λ.
- J. W. Goodman, *Introduction to Fourier Optics*, McGraw-Hill / Roberts & Co. — angular-spectrum and
  Fresnel transfer functions.
- H. H. Solak, C. Dais, F. Clube, "Displacement Talbot lithography: a new method for high-resolution
  patterning of large areas," *Opt. Express* **19**, 10686–10691 (2011), doi:10.1364/OE.19.010686.
