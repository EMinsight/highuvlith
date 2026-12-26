---
hide:
  - toc
description: "A browser explorer for photon statistics: how many photons a dose puts into a small feature at each wavelength, and the Poisson fluctuation 1/√N that follows."
---

# Photon shot noise

**Status:** 🔶 Simplified — the photon count of a dose in a small feature and its Poisson fluctuation 1/√N, computed in your browser; a teaching toy, not the Rust engine · [matrix](../capability-matrix.md#frontends-and-infrastructure)

<p class="huv-lead">How many photons land in a 20 nm feature, and how much does that number scatter from one feature to the next? A dose is a count of photons, and a shorter wavelength packs more energy into each, so the same dose brings fewer of them and a larger relative fluctuation. Start at EUV, then switch to ArF at the same dose. A teaching toy on the closed form; the engine's <a href="../research-modules.md">stochastic module</a> starts from the same count.</p>

<figure markdown="span">

![Two log–log charts against feature size from 5 to 100 nm at 30 mJ/cm²: incident photons in a square feature and the Poisson 1σ fluctuation 1/√N in percent for g-line 436, KrF 248, ArF 193, EUV 13.5 and 6.7 nm; a 20 nm square at 13.5 nm holds 8155 photons, a 1σ of 1.11 %.](../assets/images/playground/playground-shotnoise-light.svg#gh-light-mode-only)
![Two log–log charts against feature size from 5 to 100 nm at 30 mJ/cm²: incident photons in a square feature and the Poisson 1σ fluctuation 1/√N in percent for g-line 436, KrF 248, ArF 193, EUV 13.5 and 6.7 nm; a 20 nm square at 13.5 nm holds 8155 photons, a 1σ of 1.11 %.](../assets/images/playground/playground-shotnoise-dark.svg#gh-dark-mode-only)

<figcaption><strong>Photons per feature and shot noise.</strong> Incident photons × f<sub>abs</sub> (here 1) in a square feature at 30 mJ/cm² (left) and the Poisson 1σ fluctuation 1/√N (right) against feature size: the count falls with λ at fixed dose, so a 20 nm square holds 8155 photons at 13.5 nm, a 1σ of 1.11 %. <em>Closed-form toy, same formulas as the calculator; not the engine. No model badge.</em></figcaption>
</figure>

<div class="huv-calc" data-huv-calc="shotnoise">
<noscript>This calculator needs JavaScript. The figure above and the formulas below give the same numbers by hand.</noscript>
</div>

## What to try

A dose is a count of photons. Shorter wavelengths carry more energy per photon, so the
same dose delivers fewer of them, and the Poisson fluctuation in a small area grows; the
plot traces the photon count and its 1σ against feature size for every preset wavelength.

The buttons above the explorer start each experiment below under the same name; Reset returns
to the opening state (EUV 13.5 nm, 30 mJ/cm², a 20 nm square, every photon absorbed, a 2 %
target).

1. **Same dose, longer wavelength.** The opening state puts 8,155 photons into the feature, a
   1σ of 1.1 %. Press *Same dose, longer wavelength*: ArF at the same dose, 116,590 photons and
   0.29 %. Each 193 nm photon carries 193 / 13.5 = 14.3 times less energy, so the same dose
   delivers 14.3 times more of them.
2. **Halve the feature.** Press *Halve the feature*: a 10 nm square at EUV. The area falls to a
   quarter, so does the photon count (2,039), and the 1σ doubles to 2.2 %, because it goes as
   1/√N. Shrinking a feature costs photons twice: in area and in relative noise.
3. **A real contact.** Press *A real contact*: a round 20 nm contact in a resist that absorbs
   30 % of the light. The count falls to 1,922 photons and the 1σ rises to 2.3 %: only absorbed
   photons expose the resist, so the statistics get worse.
4. **Buy it back with dose.** Press *Buy it back with dose*: a 1 % target. The last tile shows
   the dose, 36.8 mJ/cm², that delivers N = 1/0.01² = 10,000 photons to the feature. Raise the dose
   to 120 mJ/cm² and the 1σ falls to 0.55 %: noise falls only as 1/√dose, so halving it takes four
   times the dose, which is time on the scanner (see [In the engine](#in-the-engine) for what the
   engine adds on top).
5. **Beyond EUV.** Press *Beyond EUV*: the 6.7 nm preset at the same dose. The photon energy
   doubles to 185.1 eV and the count halves to 4,047: a shorter wavelength makes the photon budget
   harder, not easier.

## The model

```math
\begin{aligned}
E_{\text{ph}} &= \frac{hc}{\lambda}, \qquad n = \frac{D}{E_{\text{ph}}}, \\
N &= n A f_{\text{abs}}, \qquad \frac{\sigma_N}{N} = \frac{1}{\sqrt{N}}
\end{aligned}
```

- hc = 1239.84193 eV·nm and 1 eV = 1.602176634 × 10⁻¹⁹ J (CODATA); a dose of
  1 mJ/cm² is 10⁻¹⁷ J/nm², because 1 cm² = 10¹⁴ nm².
- Photon arrivals are Poisson distributed, so a mean count N fluctuates by √N; the
  relative fluctuation 1/√N is what varies the printed size of small features.
- f<sub>abs</sub> is the fraction of incident photons absorbed in the resist. Leave it at
  1 to count incident photons; a real resist film absorbs only part of the light, which
  makes the statistics worse.

<!-- huv-table: stack -->
| Symbol | Control | What it sets |
|---|---|---|
| λ | Wavelength preset · Wavelength λ | the photon energy hc/λ |
| D | Dose | the energy delivered per area, in mJ/cm² |
| A | Feature shape · Feature size | a square of that side or a round contact of that diameter |
| f<sub>abs</sub> | Fraction absorbed in the resist | the share of incident photons that count; 1 counts them all |
| σ<sub>N</sub>/N target | Target 1σ fluctuation | the noise level the "dose for the target" tile solves for |

## Verify

<!-- huv-table: stack -->
| Calculator gives | By hand |
|---|---|
| Photon energy at 13.5 nm: 91.84 eV = 1.471 × 10⁻¹⁷ J | 1239.84193 / 13.5 eV, × 1.602 × 10⁻¹⁹ J/eV |
| 30 mJ/cm² at 13.5 nm: 20.4 photons/nm² | 3 × 10⁻¹⁶ J/nm² ÷ 1.471 × 10⁻¹⁷ J |
| 20 nm × 20 nm square: about 8,160 photons, 1σ = 1.1 % | 20.4 × 400; 1/√8155 |
| 193 nm (6.42 eV): 291 photons/nm², 14.3 times more | 1239.84193 / 193 = 6.42 eV; 13.5 / 193 energy ratio |

## In the engine

The engine's stochastic module starts from the same photon count — `photons_per_square` and
`relative_shot_noise` are the closed forms above, exposed from the Rust core — and then goes
further: Poisson photon counts per pixel and shot-to-shot dose jitter feed its line-edge and
line-width roughness estimates (see [research modules](../research-modules.md) and the
[stochastics rows](../capability-matrix.md#stochastics) of the matrix).

<!-- verify-example -->
```python
import highuvlith as huv

for wavelength_nm in (13.5, 193.0):
    n = huv.photons_per_square(30.0, wavelength_nm, 20.0)
    print(f"{wavelength_nm:5.1f} nm: {n:8.0f} photons in a 20 nm square at 30 mJ/cm2, 1-sigma {100 * huv.relative_shot_noise(30.0, wavelength_nm, 20.0):.2f} %")
```

???+ success "Output"

    ```text
     13.5 nm:     8155 photons in a 20 nm square at 30 mJ/cm2, 1-sigma 1.11 %
    193.0 nm:   116590 photons in a 20 nm square at 30 mJ/cm2, 1-sigma 0.29 %
    ```

<!-- huv-table: stack -->
| 20 nm square at 30 mJ/cm² | Toy (this page) | Engine (recorded above) |
|---|---|---|
| Photons at 13.5 nm · 1σ | 8155 · 1.11 % | 8155 · 1.11 % |
| Photons at 193 nm · 1σ | 116,590 · 0.29 % | 116,590 · 0.29 % |
| Beyond the count | nothing: incident photons only | Poisson counts per pixel ✅, dose jitter ✅, LER/LWR Monte Carlo 🔶 |

## What the toy leaves out

The toy counts photons and stops. Everything that turns a photon count into a rough line edge is
missing: absorption in a real resist film (f<sub>abs</sub> is a constant you choose), the spread of
photons over an aerial image rather than a uniform dose, and the resist chemistry that follows.
The engine models part of that chain, graded as the matrix grades it:

| What the toy leaves out | In the engine | Grade |
|---|---|---|
| Random counts per pixel of an image | Poisson counts per pixel, Gaussian above 1000 photons | ✅ Implemented |
| Dose varying from shot to shot | a gamma-distributed per-exposure dose factor from the source | ✅ Implemented |
| Line-edge and line-width roughness | edge statistics of threshold crossings on noisy aerial images; no resist chemistry in the loop | 🔶 Simplified |
| Absorbed rather than incident photons | an absorbed photon density (`with_resist_absorption`) instead of the incident one | ✅ Implemented |

**Where next:** [Resolution and depth of focus](resolution.md) · [The stochastic frontier](../future/stochastic-frontier.md) · [Lithography arithmetic](../nodes/litho-math.md) · [The road to EUV](../history/euv.md) · [Research modules](../research-modules.md) · [Playground](index.md) · [Capability matrix](../capability-matrix.md#stochastics)

## References

- NIST, [CODATA values of the fundamental constants](https://physics.nist.gov/cuu/Constants/) —
  h, c and the elementary charge used in the photon-energy calculation.
