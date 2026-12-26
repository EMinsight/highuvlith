---
hide:
  - toc
description: "A browser explorer for stochastic printing failures: the exact Poisson probability that a small feature absorbs too few photons under a failure rule you set, and why billions of features per chip keep the dose from falling as features shrink."
---

# Stochastic failures

**Status:** 🔶 Simplified — the exact Poisson probability that one feature absorbs too few photons, under a failure rule that is an assumption you set, computed in your browser; photon shot noise only; a teaching toy, not the Rust engine · [matrix](../capability-matrix.md#frontends-and-infrastructure)

<p class="huv-lead">Why can't the dose fall as features shrink? A contact is exposed by a countable number of absorbed photons, and that number scatters from contact to contact by Poisson statistics. With something like 10¹⁰ vias on a chip, the rare one that receives too few decides the yield, so each may fail only about once in 10¹², deep in the tail of the count. Start at the opening state, then shrink the contact. A teaching toy for photon shot noise alone, with a failure rule that is an assumption, not resist physics; the engine has no failure model, as the <a href="../future/stochastic-frontier.md">stochastic frontier</a> page explains.</p>

<figure markdown="span">

![Two charts for round contacts at 13.5 nm. Left: log10 failure probability against dose for 14, 20 and 28 nm, near-straight falling lines, the 20 nm one at 1.9 × 10⁻¹¹ at 30 mJ/cm². Right: the dose for 10⁻¹² against diameter, 33.9 mJ/cm² at 20 nm, rising as one over the area.](../assets/images/playground/playground-stochastics-light.svg#gh-light-mode-only)
![Two charts for round contacts at 13.5 nm. Left: log10 failure probability against dose for 14, 20 and 28 nm, near-straight falling lines, the 20 nm one at 1.9 × 10⁻¹¹ at 30 mJ/cm². Right: the dose for 10⁻¹² against diameter, 33.9 mJ/cm² at 20 nm, rising as one over the area.](../assets/images/playground/playground-stochastics-dark.svg#gh-dark-mode-only)

<figcaption><strong>The explorer's opening state.</strong> Round contacts at 13.5 nm with f<sub>abs</sub> 0.16 and the assumed rule that a contact fails when it absorbs at least 20 % fewer photons than its mean (m 0.2). Left: the exact Poisson failure probability against dose for 14, 20 and 28 nm contacts, the normal approximation Φ(−m√N̄) dashed for 20 nm, the 10⁻¹² target dotted; at 30 mJ/cm² the 20 nm contact absorbs 1025 photons on average and fails with probability 1.9 × 10⁻¹¹. Right: the dose that brings each diameter to the target, 33.9 mJ/cm² at 20 nm, for f<sub>abs</sub> 0.16 and 0.41; it scales as 1/d². Photon shot noise only. <em>Closed-form toy, same formulas as the explorer; not the engine. No model badge.</em></figcaption>
</figure>

<div class="huv-calc" data-huv-calc="stochastics">
<noscript>This explorer needs JavaScript. The figure above shows its opening state and the formulas below describe what it computes.</noscript>
</div>

## What to try

The opening state is a 20 nm round contact at 13.5 nm and 30 mJ/cm², with 16 % of the light
absorbed in the resist (the organic resist of the stochastic-frontier page) and the assumed rule
that a contact fails when it absorbs at least 20 % fewer photons than its mean (m = 0.2). It absorbs
1,025 photons on average, the rule sits 6.40σ below the mean, and the failure probability is
1.9 × 10⁻¹¹: about 0.2 failing contacts on a chip of 10¹⁰. Reaching 10⁻¹² needs 33.9 mJ/cm².

1. **Shrink the contact.** Choose *Shrink to 14 nm*, a 0.7× shrink. The area, and with it the
   photon count, falls to 0.49 of its value at the same dose, and the failure probability rises
   to 2.0 × 10⁻⁶: about 20,000 failing contacts per chip. The margin in σ shrank only from 6.40
   to 4.48, but the tail of the count falls faster than exponentially in σ.
2. **Pay with dose.** Choose *Pay with dose*: the 14 nm contact at 61 mJ/cm² absorbs about as
   many photons as the 20 nm one did at 30, and fails about as rarely (2.0 × 10⁻¹¹). The dose for
   the target is now 69.2 mJ/cm², 1/0.49 times the 20 nm value. The contour of the map below the
   curves is the same statement for every size: the dose a target needs rises as one over the
   area. If the resist film were thinned with the feature it would also absorb less, about 0.72
   times as much at 0.7 times the thickness, and the dose would have to rise nearly three times,
   the CD³ rule of the [stochastic frontier](../future/stochastic-frontier.md#the-resolutionlersensitivity-trade-off).
3. **Same contact at 193 nm.** Choose *Same contact at 193 nm*. Each photon carries 14 times less
   energy, so the same dose brings 14,651 absorbed photons, and the failure probability falls to
   3.6 × 10⁻¹³⁹, far below the plots; 2.37 mJ/cm² would reach the target. At the same dose and
   contact, ArF's photon count puts this failure mechanism out of reach.
4. **A resist that absorbs more.** Choose *A resist absorbing more*: 41 % absorbed, the tin-based
   resist of the stochastic-frontier page. The same dose now gives 2,626 photons and a failure
   probability of 1.4 × 10⁻²⁶; the target needs 13.2 mJ/cm². Absorbing more buys photons without
   more dose, the route the metal-containing resists take.
5. **Fail at half the mean.** Choose *Fail at half the mean*: the stochastic-frontier page's toy
   rule (m = 0.5) on an 8 nm contact with 164 photons. The rule again sits 6.40σ below the mean,
   yet the exact failure probability is 1.0 × 10⁻¹², while the dashed normal approximation says
   7.6 × 10⁻¹¹, more than 70 times too high. At the opening state the same 6.40σ gives 1.9 × 10⁻¹¹
   against 7.6 × 10⁻¹¹, about 4 times. The Poisson count is skewed: its lower tail is thinner
   than a bell curve's, and the farther the rule reaches into the tail, the more the
   approximation overstates it.
6. **Move the rule.** Back at the opening state, drag the dose margin. At m = 0.1 the failure
   probability is 6.1 × 10⁻⁴ and the target needs 140 mJ/cm²; at m = 0.3 it is 2.0 × 10⁻²⁴ and
   14.5 mJ/cm² would do. The answer depends on the rule as strongly as on the dose, which is why
   the rule is a control and not a hidden constant: nobody can read it off this toy.

## The model

A dose D is a count of photons of energy hc/λ; a feature of area A whose resist absorbs a
fraction f<sub>abs</sub> receives on average

```math
\bar N = \frac{D\,A\,f_{\text{abs}}}{hc/\lambda}
```

absorbed photons, the same count as the [photon shot noise](shot-noise.md) explorer. The count N
in one feature is Poisson distributed, P(N = k) = e<sup>−N̄</sup> N̄<sup>k</sup>/k!, with standard
deviation √N̄. The **failure rule is an assumption**, the simplest one: a feature fails when

```math
N \le (1 - m)\,\bar N ,
```

with m a fractional dose margin you set. Its probability is the lower tail of the Poisson count,
which for a whole-number threshold k is a regularized incomplete gamma function Q:

```math
\begin{aligned}
P(N \le k) &= \sum_{j=0}^{k} \frac{e^{-\bar N}\,\bar N^{\,j}}{j!} = Q(k+1, \bar N), \\
Q(a, x) &= \frac{1}{\Gamma(a)} \int_x^{\infty} t^{\,a-1} e^{-t}\, dt .
\end{aligned}
```

By hand: the sum's derivative with respect to N̄ telescopes to −e<sup>−N̄</sup>N̄<sup>k</sup>/k!, and
the sum vanishes as N̄ → ∞, so it equals the integral of e<sup>−t</sup>t<sup>k</sup>/k! from N̄ to
infinity, which is Q(k + 1, N̄). The explorer evaluates

```math
P_{\text{fail}} = Q\big((1 - m)\bar N + 1,\ \bar N\big),
```

which is exactly that Poisson probability whenever (1 − m)N̄ is a whole number. Between whole
numbers the rule as written changes in steps: each time the threshold passes a whole number the
probability jumps up by a factor of about 1/(1 − m), 1.25 at m = 0.2, so it does not fall steadily
with dose. The smooth form passes through every whole-number value, lies between the two
neighbouring stepwise values (never below the rule as written), and falls steadily with dose,
which the dose-for-target readout needs. It is computed in log space, by a series or a continued
fraction, and agrees with exact 50-digit sums to better than one part in 10¹¹ from N̄ = 10 to
10⁶ and probabilities down to 10⁻²²⁶ (the explorer's tests). The dashed comparison is the normal
approximation Φ(−m√N̄), and a chip with M such features has M·P<sub>fail</sub> failures on
average and prints all of them with probability (1 − P<sub>fail</sub>)<sup>M</sup>.

<!-- huv-table: stack -->
| Symbol | Control | What it sets |
|---|---|---|
| λ | Wavelength | the photon energy hc/λ: EUV 13.5 nm, a hypothetical 6.7 nm, ArF 193 nm, KrF 248 nm |
| D | Dose | the energy delivered per area, in mJ/cm² |
| A | Feature shape · Feature size | a round contact of that diameter or a square of that side |
| f<sub>abs</sub> | Fraction absorbed in the resist | the share of incident photons that count (illustrative; the hint gives the stochastic-frontier page's two resists) |
| m | Dose margin | the assumed failure rule N ≤ (1 − m)N̄ |
| P<sub>target</sub> | Target failure probability per feature | the contour of the map and the "dose for the target" tile |
| M | Features of this kind per chip | the expected failures per chip and the chance that all print |

## Verify

<!-- huv-table: stack -->
| The explorer's physics gives | By hand or published |
|---|---|
| m = 0.5 at N̄ = 100, 144, 200: 2.4 × 10⁻⁸, 2.4 × 10⁻¹¹, 3.7 × 10⁻¹⁵ | the exact Poisson P(X ≤ μ/2) of the [stochastic frontier](../future/stochastic-frontier.md#when-roughness-becomes-failure) |
| m = 0.5, targets 10⁻⁹ and 10⁻¹²: N̄ ≥ 120.1 and 164.2 | the same page: μ ≳ 122 and 166, the first even means (where μ/2 is whole); the smooth crossing lies just below |
| N̄ = 10, threshold 1 (m = 0.9): 4.99 × 10⁻⁴ | e<sup>−10</sup>(1 + 10) = 11 e<sup>−10</sup> = 4.99 × 10⁻⁴ |
| Opening state: 1,025 absorbed photons | 20.39 photons/nm² at 30 mJ/cm² ([shot-noise explorer](shot-noise.md#verify)) × π(10 nm)² × 0.16 |
| N̄ = 10⁵, m = 0.003 (0.95σ): exact and normal within 3 % | near the centre the Poisson count is close to a normal distribution |
| 20 nm square, opening dose and rule: 4.1 × 10⁻¹⁴ | between the exact sums 3.33 × 10⁻¹⁴ (N ≤ 1043) and 4.18 × 10⁻¹⁴ (N ≤ 1044), recorded below |

## In the engine

The engine computes the photon count — `photons_per_square` is the count above for a square and
`resist_absorbed_fraction` the Beer–Lambert fraction 1 − e<sup>−αd</sup> behind the hint's two
resists, both exposed from the Rust core — but it has no failure-probability model: the
[stochastic frontier](../future/stochastic-frontier.md#what-highuvlith-models-and-what-it-does-not)
lists stochastic failure probabilities as not modelled. Below, the engine supplies the mean count
for a square at the opening dose and absorbed fraction, and plain Python sums the exact Poisson
tail at the two whole-number thresholds around the rule.

<!-- verify-example -->
```python
import math
import highuvlith as huv

f_abs = round(huv.resist_absorbed_fraction(35.0, 5.0), 2)   # 35 nm at 5 per um -> 0.16
for side_nm in (20.0, 14.0):
    n_mean = huv.photons_per_square(30.0, 13.5, side_nm) * f_abs  # engine: mean absorbed count
    k = math.floor(0.8 * n_mean)                                  # rule N <= (1 - m) N, m = 0.2
    # exact Poisson P(N <= k) and P(N <= k + 1), summed in plain Python, not the engine
    logs = [j * math.log(n_mean) - n_mean - math.lgamma(j + 1) for j in range(k + 2)]
    p_k = sum(math.exp(t) for t in logs[:-1])
    p_next = p_k + math.exp(logs[-1])
    print(f"{side_nm:2.0f} nm square: N {n_mean:6.1f}, P(N <= {k}) {p_k:.2e}, P(N <= {k + 1}) {p_next:.2e}")
```

???+ success "Output"

    ```text
    20 nm square: N 1304.8, P(N <= 1043) 3.33e-14, P(N <= 1044) 4.18e-14
    14 nm square: N  639.4, P(N <= 511) 8.26e-08, P(N <= 512) 1.04e-07
    ```

<!-- huv-table: stack -->
| Square at 30 mJ/cm², 13.5 nm, f<sub>abs</sub> 0.16, m = 0.2 | Toy (shape: square) | Engine count, exact sums in Python |
|---|---|---|
| 20 nm: mean absorbed photons · failure probability | 1,305 · 4.1 × 10⁻¹⁴ | 1304.8 · 3.33 × 10⁻¹⁴ to 4.18 × 10⁻¹⁴ |
| 14 nm: mean absorbed photons · failure probability | 639.4 · 9.3 × 10⁻⁸ | 639.4 · 8.26 × 10⁻⁸ to 1.04 × 10⁻⁷ |
| Failure model | the assumed margin rule, smooth between whole thresholds | none in the engine; the sums are the rule as written |

The counts agree because they are the same closed form; the toy's probability lies between the
two exact sums because it interpolates between whole-number thresholds.

## What the toy leaves out

The toy counts photons in a whole feature at a uniform dose and applies a rule. It shows the
photon-statistics part only, never a predicted defect rate. At a given rule, a smaller critical
volume, a weaker image at the edge, extra chemical noise and dose jitter would each raise the
failure probability; correlation between features would change how failures cluster on a chip,
not their average number:

- **The critical volume.** Failures start where the image is weakest, often a small region at an
  edge with fewer photons than the whole feature; the stochastic-frontier page makes this point
  for its own toy. Setting a smaller feature size mimics a smaller critical area.
- **A real resist response.** The rule scales with the mean count; a resist has a dose to clear,
  an aerial image that is not uniform across the feature, and development.
- **Secondary electrons and chemistry.** Each absorbed photon releases a few electrons, and acid
  and quencher molecules are countable too; one calibration attributed less than half of the
  modelled line-edge roughness to photon shot noise
  ([stochastic frontier](../future/stochastic-frontier.md#chemical-stochastics)).
- **Correlated features and dose jitter.** Features are independent here, and the dose is the
  same for every exposure.

| What the toy leaves out | In the engine | Grade |
|---|---|---|
| Random counts per pixel of an image | Poisson counts per pixel, Gaussian above 1000 photons | ✅ Implemented |
| Dose varying from shot to shot | a gamma-distributed per-exposure dose factor from the source | ✅ Implemented |
| Edge roughness from the counts | edge statistics of threshold crossings on noisy aerial images | 🔶 Simplified |
| Secondary electrons, acid and quencher statistics | not modelled | — |
| Failure probabilities | not modelled | — |

**Where next:** [Photon shot noise](shot-noise.md) · [The stochastic frontier](../future/stochastic-frontier.md) · [Dose, power and throughput](throughput.md) · [Lithography arithmetic](../nodes/litho-math.md) · [Research modules](../research-modules.md#stochastic-shot-noise-dose-jitter-lerlwr) · [Playground](index.md) · [Capability matrix](../capability-matrix.md#stochastics)

## References

- T. A. Brunner, X. Chen, A. Gabor, C. Higgins, L. Sun and C. A. Mack, "Line-edge roughness
  performance targets for EUV lithography," *Proc. SPIE* **10143**, 101430E (2017),
  [doi:10.1117/12.2258660](https://doi.org/10.1117/12.2258660) — with something like 10¹⁰ vias
  on a chip, per-via failure probabilities of order 10⁻¹² (as summarized on the stochastic-frontier page).
- P. De Bisschop, "Stochastic effects in EUV lithography: random, local CD variability, and
  printing failures," *J. Micro/Nanolith. MEMS MOEMS* **16**(4), 041013 (2017),
  [doi:10.1117/1.JMM.16.4.041013](https://doi.org/10.1117/1.JMM.16.4.041013) — printing failures
  counted separately from roughness.
- C. A. Mack, "Shot noise: a 100-year history, with applications to lithography,"
  *J. Micro/Nanolith. MEMS MOEMS* **17**(4), 041002 (2018),
  [doi:10.1117/1.JMM.17.4.041002](https://doi.org/10.1117/1.JMM.17.4.041002).
- NIST, [CODATA values of the fundamental constants](https://physics.nist.gov/cuu/Constants/) —
  h, c and the elementary charge used in the photon-energy calculation.
