---
hide:
  - toc
description: "A browser explorer for thin-film optics in lithography: the standing wave in a resist film, the swing curve of reflectance and absorbed dose against resist thickness, and the bottom anti-reflective coating that removes them."
---

# Standing waves and swing curves

**Status:** 🔶 Simplified — normal-incidence characteristic-matrix optics of air, resist, an optional BARC and the substrate, computed in your browser; a teaching toy, not the Rust engine · [matrix](../capability-matrix.md#frontends-and-infrastructure)

<p class="huv-lead">Why does the dose a resist needs change when its thickness changes by a few tens of nanometres? Light reflected from the wafer runs back up through the resist and interferes with the light coming down. The intensity stands in layers half a wavelength (in the resist) apart, and how much light the film keeps swings with its thickness. Drag the resist thickness first, then the BARC thickness. A teaching toy at normal incidence; the engine's <a href="../processes/thin-film.md">thin-film module</a> solves the same stack at any angle.</p>

<!-- playground-thinfilm -> playground/thin-film.md -->
<figure markdown="span">

![Three panels for 150 nm of resist on silicon at 157.63 nm: the standing wave |E|² through the resist, minima 47.8 nm apart; the swing curve, reflectance 27.5 % at 150 nm; and the reflectance into the resist against BARC thickness, lowest at 86.9 nm.](../assets/images/playground/playground-thinfilm-light.svg#gh-light-mode-only)
![Three panels for 150 nm of resist on silicon at 157.63 nm: the standing wave |E|² through the resist, minima 47.8 nm apart; the swing curve, reflectance 27.5 % at 150 nm; and the reflectance into the resist against BARC thickness, lowest at 86.9 nm.](../assets/images/playground/playground-thinfilm-dark.svg#gh-dark-mode-only)

<figcaption><strong>The explorer's opening state.</strong> 150 nm of resist on silicon at 157.63 nm with the engine database's constants: (a) |E(z)|² through the resist, solid, against the light with nothing coming back from below, dashed; (b) the swing curve, reflectance 27.5 % at 150 nm, and the fraction absorbed in the resist; (c) the reflectance into the resist against the thickness of a BARC (1.5 + 0.25i), first minimum 3.9 % at 37.0 nm, deepest 0.02 % at 86.9 nm. <em>Closed-form toy, same formulas as the explorer; not the engine. No model badge.</em></figcaption>
</figure>

<div class="huv-calc" data-huv-calc="thinfilm">
<noscript>This explorer needs JavaScript. The figure above shows its opening state and the formulas below describe what it computes.</noscript>
</div>

## What to try

The explorer opens on the F₂ stack of the engine's [materials database](../materials.md), whose VUV
tables are approximate: 150 nm of resist (1.65 + 0.015i) on silicon (0.8842 + 2.1042i) at 157.63 nm,
with air above and no BARC.
The silicon sends 45.4 % of the light back up into the resist, the stack reflects 27.5 % and the
resist absorbs 24.4 %, against 15.4 % if nothing came back from below.

1. **Watch the layers.** In the top plot the intensity |E|² swings between 0.07 and 1.57 of the
   incident value, with minima 47.8 nm apart, which is λ/2n. The dashed curve is the same light
   with nothing coming back from below. Drag the resist thickness: the minima keep their distance
   from the substrate, because the reflection there sets their phase, so seen from the top they slide.
2. **Walk along the swing curve.** Drag the resist thickness from 150 nm and watch the second
   plot's marker. Over one swing period the reflectance runs between 13.1 % and 51.6 %; the
   absorbed fraction peaks where R dips and stays above the dashed reflection-free curve. A process
   that coats a few nanometres thicker or thinner needs a different dose: the *dose swing* tile
   measures that change, 53.5 % from maximum to minimum. Its note gives the small-reflection
   estimate (derived below), 54.2 %.
3. **Add a BARC** (the first scenario). The third plot shows how much light comes back into the
   resist for every BARC thickness. Its first minimum, 37.0 nm, still returns 3.87 %; the deepest,
   86.9 nm, returns 0.0227 %: in the thicker absorbing layer the wave coming back from the silicon
   is weakened to about the strength of the reflection at the resist–BARC interface, and the two
   cancel. At
   86.9 nm the standing wave flattens into an almost smooth decay and the dose swing falls to 1.26 %. The
   stack still reflects 6.61 %: that is the top surface, which a BARC cannot fix.
4. **Make the resist absorb** (second scenario, k = 0.1). The light dies away on its way down and
   again on its way back up. The mean intensity falls with depth, but the ripple keeps its size,
   because it is the product of the downward wave, weaker with depth, and the upward one, stronger
   with depth; so the minima dig deepest near the substrate. The swing curve flattens as the film
   gets thicker: less of the returning light reaches the top surface.
5. **Change the wavelength** (the KrF and ArF scenarios). The constants there are illustrative:
   the engine's database has no resist, BARC or silicon entry at 248 or 193 nm, and the widget
   says so. At 248 nm the layers stand 70.9 nm apart, this silicon returns 53.2 % into the resist
   and the dose swing grows to 70.8 %. At 193 nm the period is 56.8 nm; set the BARC to its
   deepest minimum, 81.4 nm, and the dose swing drops below 0.1 %. That near-perfect null is a
   coincidence of the round numbers, not what a BARC typically achieves: a reflection is cancelled
   only when the BARC's n, k and thickness all match the stack. Lower the BARC k from 0.35 to 0.30
   and no thickness on the plot returns less than 0.142 % (at 134.0 nm), where the dose swing is
   3.41 %; and a real BARC must also work across the angles of the pupil, which this
   normal-incidence toy does not look at.

## The model

Light arrives at normal incidence from air (n₀ = 1). Every layer j has a complex index
N<sub>j</sub> = n + ik with k ≥ 0 meaning loss, as on the [thin-film page](../processes/thin-film.md),
and the fields go as e<sup>i(kz − ωt)</sup>. Each layer contributes one characteristic matrix, and
their product, top to bottom, gives the amplitude reflection coefficient:

```math
\begin{aligned}
M_j &= \begin{pmatrix} \cos\delta_j & -i\sin\delta_j/N_j \\ -i N_j\sin\delta_j & \cos\delta_j \end{pmatrix},
\qquad \delta_j = \frac{2\pi N_j d_j}{\lambda}, \\
\begin{pmatrix} B \\ C \end{pmatrix} &= M_\mathrm{resist}\,M_\mathrm{BARC}\begin{pmatrix} 1 \\ N_s \end{pmatrix},
\qquad r = \frac{n_0 B - C}{n_0 B + C}, \qquad R = |r|^2 .
\end{aligned}
```

The fields at the top of the stack, U = 1 + r and V = n₀(1 − r), carried down through the inverse
matrices, give the intensity at every depth, |E(z)|² = |U(z)|², for a unit incident field (the
convention of the thin-film page). The resist absorbs

```math
A = \frac{4\pi k_r}{\lambda}\, n_r \int_0^d |E(z)|^2\,dz
  = \operatorname{Re}\!\left(U V^{*}\right)_{z=0} - \operatorname{Re}\!\left(U V^{*}\right)_{z=d},
```

the energy that enters it minus the energy that leaves its bottom; the explorer computes the
integral in closed form and the tests check it against the flux difference. Thickness changes of
half a wavelength in the resist return the same phase, so the swing curve repeats with

```math
\Lambda = \frac{\lambda}{2 n_r} .
```

The *dose swing* compares the light the resist holds with the light it would hold if nothing came
back from below, the travelling wave |t₀₁|² e<sup>−αz</sup> with α = 4πk<sub>r</sub>/λ and
t₀₁ = 2/(1 + N<sub>r</sub>):

```math
g(d) = \frac{\int_0^d |E|^2\,dz}{\int_0^d |t_{01}|^2 e^{-\alpha z}\,dz},
\qquad S = \frac{g_\mathrm{max} - g_\mathrm{min}}{(g_\mathrm{max} + g_\mathrm{min})/2}
\ \text{over one period around}\ d .
```

Dividing by the reflection-free light removes the slow rise of absorption with thickness, so S is
the interference alone. It is called a dose swing because, if the dose a film needs is inversely
proportional to the light it holds, that dose swings by (1/g<sub>min</sub> − 1/g<sub>max</sub>)
over the mean of the two, which is the same number; this is the toy's definition, a simple one, not
a resist model. For a hand estimate, the light bouncing between the resist's top surface
(amplitude r<sub>top</sub> = (N<sub>r</sub> − 1)/(N<sub>r</sub> + 1) seen from inside) and its
bottom (r<sub>bottom</sub>, the reflection of the BARC and substrate seen from the resist) builds up
by 1/|1 − r<sub>top</sub> r<sub>bottom</sub> e<sup>2iδ</sup>|². As the thickness changes, that factor
runs between 1/(1 + ρ)² and 1/(1 − ρ)², so

```math
S \approx \frac{4\rho}{1 + \rho^2},\qquad \rho = |r_\mathrm{top}|\,|r_\mathrm{bottom}|\,e^{-\alpha d} .
```

The estimate ignores how the standing wave itself changes with thickness, so it is close for weak
absorption and drifts for strong absorption. The BARC plot is |r<sub>bottom</sub>|² against BARC
thickness: the same matrix with the resist as the incident medium. Each symbol maps to a control:

<!-- huv-table: stack -->
| Symbol | Control | What it sets |
|---|---|---|
| λ | Wavelength λ | the light; the constants do not follow it (no dispersion in the toy) |
| d | Resist thickness d | the film the swing curve sweeps, 20 to 500 nm |
| d<sub>B</sub> | BARC thickness | 0 means no BARC; the BARC plot sweeps 0 to 200 nm |
| N<sub>r</sub>, N<sub>B</sub>, N<sub>s</sub> | n and k of the resist, BARC and substrate | the three complex indices; the presets set all of them and λ |
| n₀ | none | air above the resist, fixed at 1 |

## Verify

<!-- huv-table: stack -->
| Setting | What the explorer shows | By hand or published |
|---|---|---|
| Substrate n and k equal to the resist's (1.65, 0.015) | R 6.02 %, dose swing 0 %, nothing reflected at the resist bottom | only the top surface reflects: ((n − 1)² + k²)/((n + 1)² + k²) = 0.0602 |
| Opening state | R 27.5 % | the engine's 0.2748 ([In the engine](#in-the-engine), below) |
| Custom: substrate 0.88 + 2.10i, BARC 60 nm of 1.8 + 0.3i | R 4.23 % | 0.0423, the ARC stack of the [thin-film page](../processes/thin-film.md#python) |
| Custom: λ 157 nm, d 50 nm, resist k 0.3, substrate 0.88 + 2.10i | R 13.5 % | the Airy value 0.135 in the behaviour changes under the [thin-film page's Limits](../processes/thin-film.md#limits) |
| Resist k = 0 | swing-curve minima 47.8 nm apart | λ/2n = 157.63/(2 × 1.65) = 47.8 nm |
| Lossless quarter-wave BARC: resist 1.5, BARC 1.90, substrate 2.4, all k = 0 | first BARC minimum 20.7 nm, 0.000192 % | λ/(4n<sub>B</sub>) = 20.7 nm; ((1.5 × 2.4 − 1.90²)/(1.5 × 2.4 + 1.90²))² = 1.92 × 10⁻⁶ (1.90 is √(1.5 × 2.4) rounded) |
| Opening state; then resist k = 0 | dose swing 53.5 %; 64.9 % | the estimate 4ρ/(1 + ρ²): 54.2 %; 64.9 % (the tile note shows it live) |

## In the engine

The engine's thin-film module solves the same stack with the same characteristic matrix (at
normal incidence its q-formulation reduces to the matrix above), so the toy and the engine should
agree to rounding. The block prints the database constants the explorer's F₂ preset uses, then the
reflectance and |E|² at three depths without and with the 86.9 nm BARC, and the reflectance into
the resist at that BARC thickness.

<!-- verify-example -->
```python
import highuvlith as huv

lam = 157.63
resist, barc, si = (huv.refractive_index(m, lam) for m in ("VUV_resist", "VUV_BARC", "Si"))
print(f"resist {resist:.4f}, BARC {barc:.4f}, Si {si:.4f}")

for barc_nm in (0.0, 86.9):
    stack = huv.FilmStackConfig(layers=[("resist", 150.0, resist.real, resist.imag)],
                                substrate_n=si.real, substrate_k=si.imag)
    if barc_nm:
        stack.add_layer("barc", barc_nm, barc.real, barc.imag)
    e2 = stack.intensity_profile(lam, [0.0, 75.0, 150.0])
    print(f"BARC {barc_nm:4.1f} nm: R = {stack.reflectance(lam):.4f}, "
          f"|E|^2 at 0 / 75 / 150 nm = {e2[0]:.4f} / {e2[1]:.4f} / {e2[2]:.4f}")

below = huv.FilmStackConfig(layers=[("barc", 86.9, barc.real, barc.imag)],
                            substrate_n=si.real, substrate_k=si.imag)
below.set_superstrate(resist.real)  # the engine's superstrate index is real
print(f"into a lossless n = {resist.real} resist over 86.9 nm of BARC: R = {below.reflectance(lam):.2e}")
```

???+ success "Output"

    ```text
    resist 1.6500+0.0150j, BARC 1.5000+0.2500j, Si 0.8842+2.1042j
    BARC  0.0 nm: R = 0.2748, |E|^2 at 0 / 75 / 150 nm = 1.2333 / 0.7518 / 0.5437
    BARC 86.9 nm: R = 0.0661, |E|^2 at 0 / 75 / 150 nm = 0.5519 / 0.5302 / 0.4647
    into a lossless n = 1.65 resist over 86.9 nm of BARC: R = 1.39e-04
    ```

<!-- huv-table: stack -->
| 150 nm resist on Si, 157.63 nm | Toy (this page) | Engine (recorded above) |
|---|---|---|
| R, no BARC | 0.2748 | 0.2748 |
| \|E\|² at 0 / 75 / 150 nm, no BARC | 1.2333 / 0.7518 / 0.5437 | 1.2333 / 0.7518 / 0.5437 |
| R, 86.9 nm BARC | 0.0661 | 0.0661 |
| \|E\|² at 0 / 75 / 150 nm, 86.9 nm BARC | 0.5519 / 0.5302 / 0.4647 | 0.5519 / 0.5302 / 0.4647 |
| R into the resist, 86.9 nm BARC | 2.28 × 10⁻⁴ with the resist's k = 0.015; 1.39 × 10⁻⁴ with k = 0 | 1.39 × 10⁻⁴ (superstrate index real, 1.65) |

The full stacks agree to every printed digit. The one difference is the last row: the engine's
superstrate index is real, so it cannot put the resist's small absorption into the incident
medium; with k = 0 the toy gives the engine's number. Near a deep minimum the residual
reflectance is small enough that k = 0.015 changes it by more than half.

## What the toy leaves out

The toy keeps only what the swing curve needs. The engine models more of the stack, and the
[volumetric exposure](../processes/volumetric-exposure.md) path turns its standing wave into a
banded latent image, graded as the matrix grades each part.

| What the toy leaves out | In the engine | Grade |
|---|---|---|
| Light from every angle of the pupil, TE and TM | the thin-film transfer matrix at any angle and polarization | ✅ Implemented |
| More layers; a top coat or immersion water above | any number of layers and a real superstrate index | ✅ Implemented |
| Bleaching: the resist's k falls as it is exposed | volumetric exposure, split-step Dill bleaching | 🔶 Simplified |
| The bake that smooths the standing wave | post-exposure bake (anisotropic Gaussian) | ✅ Implemented |
| Constants that follow the wavelength | the materials database at the requested λ, inside stated ranges | 🔶 Simplified |
| Rough or graded interfaces | not modelled: flat, abrupt interfaces, like the toy | — |

**Where next:** [Thin film](../processes/thin-film.md) · [Volumetric exposure](../processes/volumetric-exposure.md) · [Materials](../materials.md) · [Resist models](../processes/resist-models.md) · [Playground](index.md) · [Capability matrix](../capability-matrix.md#materials-and-film-optics)

## References

- H. A. Macleod, *Thin-Film Optical Filters*, 4th ed., CRC Press (2010) — characteristic matrices,
  tilted admittances, sign conventions.
- M. Born, E. Wolf, *Principles of Optics*, 7th ed., §1.6 — stratified media.
- T. A. Brunner, "Optimization of optical properties of resist processes," *Proc. SPIE* **1466**,
  297 (1991) — swing curves and swing ratio.
- C. A. Mack, *Fundamental Principles of Optical Lithography*, Wiley (2007) — standing waves, PEB,
  chemically amplified resists, surface inhibition, development.
