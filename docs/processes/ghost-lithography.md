---
description: "Heralded ghost lithography in highuvlith: entangled electron–photon pairs from an electron microscope as a photon-gated, counted electron writer — the published correlation widths and count rates, the ghost image of a design, the Fano factor of a quota of gates and the beam current it costs. A theoretical projection: every writer is an assumed design point."
---

# Heralded ghost lithography

**Status:** 🧪 Theoretical — a measured pair source and closed-form counting statistics whose dose gain is a best case; no writer exists: every writer preset is an assumed design point, and nothing has been written with heralded electrons · [matrix](../capability-matrix.md#deep-layer-and-non-projection-processes)

<p class="huv-lead">An electron crossing a thin membrane sometimes emits one photon; detecting it heralds the electron, correlated in number, position and momentum. Such pairs have imaged a mask, but writing with them is this project's extrapolation: no writer exists. At assumed design points, counting would be worth at best 1.4–1.6 times the dose (about 1.05 once each electron's deposited energy scatters) and would cost 1.5 × 10² to 9 × 10⁴ times the beam current (3.8 × 10⁴ to 4.5 × 10⁶ with the sources as published).</p>

<div class="huv-physics" markdown>

<figure markdown="span">

![Three electron columns: a beam crosses an emitter; the photon born there reaches a detector whose click opens a gate for the partner electron, which passes an energy filter and a lens to the resist. Photon arms: mask and bucket detector; camera and quota; chip and fibre. Gate, filter, lens: assumed.](../assets/images/diagrams/ghost-writer-schemes-light.svg#gh-light-mode-only)
![Three electron columns: a beam crosses an emitter; the photon born there reaches a detector whose click opens a gate for the partner electron, which passes an energy filter and a lens to the resist. Photon arms: mask and bucket detector; camera and quota; chip and fibre. Gate, filter, lens: assumed.](../assets/images/diagrams/ghost-writer-schemes-dark.svg#gh-dark-mode-only)

<figcaption><strong>Three photon arms, three ways a heralded electron could write.</strong> Each detected photon, the herald, would open a gate for its partner electron. Behind a mask (a) only the field's total would be counted, leaving each pixel its Poisson noise; a camera (b) or scanned probe (c) would count pixel by pixel. The experiments only detected such pairs in coincidence and imaged with them. <em>Schematic, not to scale; dashed parts are assumed and no such writer exists.</em></figcaption>
</figure>

<!-- huv-table: stack -->
| What is modelled | Grade | Dominant approximation | Details |
|---|---|---|---|
| Heralded ghost lithography (electron–photon pairs) | 🧪 Theoretical | a measured pair source and an assumed writer; electrons as counted quanta in a Gaussian blur | [How it works](#how-it-works) |
| Machine-parameter physics layer | ✅ Implemented | transition radiation of one face of a semi-infinite medium, not of a membrane | [The pair source](#the-pair-source) |
| Dose gain of counting | 🧪 Theoretical | best case (primary counting only): 1.4–1.6 times the dose at the assumed design points; about 1.05 times if deposited energy scatters (CV² = 5) | [Counting statistics](#counting-statistics) |
| Beam-current cost of heralding | 🧪 Theoretical | 1.5 × 10² to 9 × 10⁴ times at the assumed design points; 3.8 × 10⁴ to 4.5 × 10⁶ times with the sources as published | [The current problem](#the-current-problem) |
| Not modelled | — | writer hardware (gate, filter, column); pair generation in the membrane; far-field patterning; scattering, proximity, resist chemistry | [Limits](#limits) |

**Same thing elsewhere:** Python `huv.simulate_ghost_lithography(16, 32)` · CLI `highuvlith deep --config examples/ghost.toml` · TOML `[deep] mode = "ghost"` · GUI not exposed · physics → [Quantum and exotic lithography](../future/quantum-and-exotic.md#heralded-electrons-and-ghost-images)

</div>

## How it works

A beam of rate R_e = I/e crosses the emitter, and a fraction P of the electrons makes a collected photon. The photon is detected, optionally after a mask, and opens a gate of width τ for its partner electron. An energy filter in front of the wafer rejects most electrons that made no photon.

What reaches the resist is a stream of heralded partners plus a background of accidentals, and the module follows both.

<details markdown="1">
<summary>Flowchart — from the pair source to the edge statistics</summary>

```mermaid
flowchart TD
    S["Pair source<br/>R_e, P, Δx₋, Δk₊"] --> W["Witness<br/>Δx₋²·Δk₊² vs 1"]
    S --> C["Herald channel<br/>η, dark counts, τ, jitter,<br/>filter, blanker"]
    C --> B["Budget<br/>q, μ_a, ρ, Fano factor F"]
    S --> O["Ghost optics<br/>demagnification D"]
    O --> G["Ghost image<br/>T ⊛ g(σ_w) + background"]
    B --> G
    G --> P["Poisson exposure"]
    B --> Q["Counted exposure<br/>quota of gates per pixel"]
    G --> Q
    P --> R["Resist blur σ_b → threshold"]
    Q --> R
    R --> E["Edge roughness,<br/>dose noise, write time"]
```

</details>

<!-- ghost-exposure-poisson-vs-counted -> processes/ghost-lithography.md -->
<figure markdown="span">

![Four panels for 16 nm lines on a 32 nm pitch at 20 µC/cm²: the expected dose; the dose noise of a Poisson and of a counted exposure on one colour scale, the counted one slightly calmer; one edge traced along the line for both, 3-sigma roughness 1.49 and 1.27 nm in closed form, at best.](../assets/images/sim/ghost-exposure-poisson-vs-counted-light.png#gh-light-mode-only)
![Four panels for 16 nm lines on a 32 nm pitch at 20 µC/cm²: the expected dose; the dose noise of a Poisson and of a counted exposure on one colour scale, the counted one slightly calmer; one edge traced along the line for both, 3-sigma roughness 1.49 and 1.27 nm in closed form, at best.](../assets/images/sim/ghost-exposure-poisson-vs-counted-dark.png#gh-dark-mode-only)

<figcaption><strong>At best, counting the electrons cuts the dose-noise variance by about a quarter.</strong> 16 nm lines and spaces at 20 µC/cm² from the assumed addressed membrane writer, after 3 nm of resist blur. Each map is one seeded realization; the table's sampled values come from 16. This is a best case: the count fixes the number of primary electrons, not the energy each deposits. <em>Model: Heralded ghost lithography (electron–photon pairs) 🧪 (assumed design point; electrons as counted quanta in a Gaussian blur, no scattering or resist chemistry).</em></figcaption>
</figure>

### The pair source

An electron of kinetic energy T has

```math
\gamma = 1 + \frac{T}{m_e c^2}, \quad \beta = \sqrt{1 - \gamma^{-2}}, \quad
\lambda_e = \frac{hc}{\sqrt{T\,(T + 2 m_e c^2)}}, \quad k_e = \frac{2\pi}{\lambda_e}
```

At 200 keV that is β = 0.695 and λ_e = 2.508 pm. When the electron emits a photon of wavelength λ at a planar emitter, energy conservation takes hc/λ from it: 2.25 eV at 550 nm, which is what an energy filter selects. Conservation of transverse momentum deflects it by at most k_γ·NA/k_e, 0.78 µrad for a collection aperture of NA 0.17; the recoil of single photons on 200 keV electrons has been measured in coincidence [15].

Three correlations follow:

- **Number:** one detected photon announces one electron that lost its energy.
- **Position:** the photon is born where the electron crossed, so the difference x_e − x_γ is narrow, with an rms width Δx₋.
- **Momentum:** the sum k_e + k_γ equals what the beam brought in, with an rms width Δk₊ set by the divergence of the beam.

**The pair probability is an input.** `PairSource` stores the beam (energy, current), the photon wavelength, the pair probability P and, for an extended emitter, the two widths with the illuminated radius and the collection aperture.

**For orientation** `transition_radiation_yield` evaluates the Ginzburg–Frank formula for one face of a semi-infinite medium [13, 14]:

```math
\begin{aligned}
\frac{d^2N}{d\ln\omega\,d\Omega} &= \frac{\alpha\beta^2}{\pi^2}\,
\frac{\sin^2\theta\cos^2\theta}{(1-\beta^2\cos^2\theta)^2}\,
\left|\frac{(\varepsilon-1)\,(1-\beta^2\pm\beta s)}{(\varepsilon\cos\theta+s)\,(1\pm\beta s)}\right|^2 \\[.6em]
s &= \sqrt{\varepsilon-\sin^2\theta}
\end{aligned}
```

The upper signs are for an electron that enters the medium (radiation back into the vacuum), the lower for one that leaves it. **It is not a model of a membrane, whose two faces radiate coherently** [22], and it does not reproduce the one measured yield.

For a silicon-like index (n = 3.94, k = 0.02, representative of crystalline silicon near 600 nm) at 200 keV the formula gives these photons per electron:

<!-- huv-table: stack -->
| Face | Into its hemisphere, per unit ln ω | Into NA 0.17 about the normal, 530–570 nm | The experiment detected | Divided by a detector efficiency of 0.45 |
|---|---|---|---|---|
| Entry, radiating backward | 4.6 × 10⁻⁴ | 5.2 × 10⁻⁸ | 12 times that | 27 times that |
| Exit | 1.0 × 10⁻³ | 1.1 × 10⁻⁷ | 6 times that | 13 times that |

The experiment of [1] detected about 6.4 × 10⁻⁷ photons per electron without a mask. This is a ratio derived from its stated rates, reading its about 20 counts per second above the dark counts as the rate behind the half-open grating; the detector efficiency of 0.45 is an assumption.

**The formula is therefore not an adequate estimate of that experiment**, whose collection geometry it also does not model. The experiment's mirror sits on the entrance side of the membrane [2], so it collects the backward radiation of the entry face. Its NA 0.17 aperture, in the image plane of the parabolic mirror, selects a region of the mirror, not a cone about the normal [1, 2].

**The design point scales the experiment**, not the formula. Three factors, × 111 in all, turn 6.4 × 10⁻⁷ into its pair probability of 7.1 × 10⁻⁵:

- **Aperture, × 10:** the full aperture of the mirror; the article reports that stopping it down cost about an order of magnitude in flux [1].
- **Band, × 5:** five times wider, assuming a flat spectrum.
- **Detector, ÷ 0.45:** a datasheet assumption made here; the article names its detector but states no efficiency.

### The entanglement witness

With positions in the emitter plane and wavenumbers transverse, every separable state of the pair obeys the criterion of Mancini et al. [7]:

```math
\Delta x_-^2\,\Delta k_+^2 \;\ge\; 1, \qquad
\Delta x_- = \Delta(x_e - x_\gamma), \quad \Delta k_+ = \Delta(k_e + k_\gamma)
```

Each particle alone obeys Δx·Δk ≥ ½. `epr_witness` evaluates the product. It flags `entangled` below 1, and `steering` where the widths alone would also meet Reid's stricter criterion, Δ(x_e|x_γ)·Δ(k_e|k_γ) < ½ [8].

**The number of modes.** For a pure double-Gaussian state the product u = Δx₋·Δk₊ fixes the Schmidt number, K = ½(u + 1/u) per transverse axis [11] and its square for both axes [12]. A measured product belongs to a mixed state, whose mode count this does not determine. A state-agnostic certification for the same kind of pairs, in mutually unbiased bases of position and momentum with a lower bound on the entanglement of formation, has been proposed [16]; it is not implemented here.

**Two uncertainty relations** bound what a source can claim, and `PairSource::validate` enforces them:

```math
\Delta x_- \;\ge\; \frac{1}{2k_\mathrm{max} + \Delta k_+}, \quad k_\mathrm{max} = \frac{2\pi\,\mathrm{NA}}{\lambda}, \qquad \Delta k_+ \;\ge\; \frac{1}{R}
```

- **Position:** the collected photon has |k_γ| ≤ k_max, and the momentum conjugate to x₋ is (k_e − k_γ)/2, whose spread also contains Δk₊/2. For the experiment's NA 0.17 at 550 nm and Δk₊ = 0.487 µm⁻¹ the floor is 229 nm; in the limit Δk₊ → 0 it would be λ/(4π·NA), 257 nm.
- **Momentum:** pairs born in a uniformly illuminated disc of radius R have a centre known to R/2.

**The scalar-Airy reference.** `PairSource.membrane` builds a source from Δx₋ = 0.2185·λ/NA, the Gaussian with the full width at half maximum of the Airy pattern of an aberration-free aperture, and Δk₊ = k_e·α for an rms beam divergence α. That width is a convention, not a limit. The Airy pattern puts 16 percent of its energy outside its first dark ring, a halo the Gaussian omits, and transition radiation, radially polarized and dark on axis, does not image as an Airy pattern.

<!-- huv-table: stack -->
| Source | Δx₋ | Δk₊ | Δx₋²·Δk₊² | What it is |
|---|---|---|---|---|
| `tu_wien_2026` | ≤ 1164 nm | ≤ 0.487 µm⁻¹ | ≤ 0.321 | measured [1]; both widths are upper bounds |
| the same arms, scalar-Airy reference | 707 nm | 0.487 µm⁻¹ | 0.119 | the Airy-matched Gaussian for NA 0.17 at 550 nm: a convention, not a limit |
| `membrane_design_point` | 207 nm | 0.501 µm⁻¹ | 0.0108 | assumed: NA 0.58 without aberrations (optimistic), 0.2 µrad divergence (about the experiment's) |

**The design point's Δx₋ is optimistic.** It assumes aberration-free imaging at NA 0.58 over a 200 nm band, which the experiment avoided: it closed an aperture to NA 0.17 to reduce spherical aberration and used a 40 nm band to reduce chromatic aberration [1]. The dose benefit depends on it. With Δx₋ = 1 µm the address blur of the addressed writer grows from 1.44 nm to 5.1 nm, and its dose-noise ratio ℛ (below) from 0.72 to 0.91.

<!-- ghost-epr-witness -> processes/ghost-lithography.md -->
<figure markdown="span">

![Log-log plane of position against momentum correlation: the measured electron-photon pair (1164 nm, 0.487 rad/µm, product 0.321) lies below the separable boundary, as do the superseded preprint value, a scalar-Airy reference of the same optics and an assumed design point; shaded: the floors.](../assets/images/sim/ghost-epr-witness-light.png#gh-light-mode-only)
![Log-log plane of position against momentum correlation: the measured electron-photon pair (1164 nm, 0.487 rad/µm, product 0.321) lies below the separable boundary, as do the superseded preprint value, a scalar-Airy reference of the same optics and an assumed design point; shaded: the floors.](../assets/images/sim/ghost-epr-witness-dark.png#gh-dark-mode-only)

<figcaption><strong>The measured pairs sit below the separable boundary: they are entangled.</strong> Separable states lie on or above Δx₋·Δk₊ = 1; the journal widths of Preimesberger et al. (2026) give Δx₋²·Δk₊² = 0.321 (hollow: the superseded preprint), while the scalar-Airy reference (707 nm) and the assumed design point (207 nm) are computed, not measured. Shaded: the experiment's uncertainty floors; dashed: Reid's steering criterion, which the measured widths alone do not meet. <em>Model: Heralded ghost lithography (electron–photon pairs) 🧪 (published widths as reported; the witness and the floors are closed forms).</em></figcaption>
</figure>

#### What entanglement adds

The Vienna pairs, published in December 2026, give Δx₋²·Δk₊² ≤ 0.321: they are entangled [1], and they imaged a mask with electrons that never met it. A pair below the bound knows the *difference* of its positions and the *sum* of its momenta better than any separable (classically correlated) pair could.

**A ghost image alone is not evidence of that.** Ghost imaging began with entangled photon pairs [24], but in 2002 Bennink, Bentley and Boyd formed coincidence images with a classical source [10], and the Vienna authors say the same of their own images: a ghost image can come from purely classical correlations [1]. What a classical source cannot do is give sharp images in the near field *and* in the far field without being changed, because classically correlated beams obey Δx₋·Δk₊ ≥ 1 [9]. That simultaneous sharpness is what the product 0.321 certifies.

**The witness is computed, not consumed.** For patterning, a near-field ghost image needs only the position correlation, which classically correlated sources also provide [9, 10], so entanglement is not what would write. The writer below uses Δx₋ alone. Far-field patterning, the one place where both correlations would matter, is not modelled.

### The ghost image

Let the electron arm image the emitter onto the wafer with demagnification D, and let T(x) be the design at wafer scale: the open fraction of an optical mask in the photon arm, or the quota map of an addressed writer. A heralded electron lands where its photon was born, blurred by the position correlation and by the column:

```math
G(x) = \frac{(T \circledast g_{\sigma_w})(x) + \beta}{1 + \beta}, \qquad
\sigma_w = \sqrt{\left(\frac{\Delta x_-}{D}\right)^2 + \sigma_\mathrm{col}^2}
```

Here g is a Gaussian of rms width σ_w, the *address blur*. β is the uniform background of electrons that are not heralded partners, relative to the clear-field signal (a ratio, not the electron speed β of the kinematics). A scanned probe has no such background: an unheralded electron that passes a gate lands at the probe, on the pattern.

**The image is incoherent** whatever the coherence of the beam or the light, because different photons announce different points of the design. `ghost_image` evaluates it exactly for electrons admitted uniformly over each address pixel, which is the simulation pixel. The field is the illuminated disc demagnified, of radius R/D, and it holds (R/D)²/(4σ_w²) resolvable spots.

**The experiment's own geometry** checks the model against arithmetic. A 38.5 µm grating, demagnified 9.5 times onto the sample, has a period of 4.05 µm there, and a Gaussian correlation of 1.164 µm leaves it a first-harmonic visibility of (4/π)·exp(−2π²σ²/p²) = 0.25. The article reports the fitted widths, not a visibility. The figure shows the steps as `ghost_image` computes them: the design, its image blurred by σ_w, and the same image on its background β.

<!-- ghost-image -> processes/ghost-lithography.md -->
<figure markdown="span">

![Three panels and a profile: the published experiment's half-open grating at the sample, 4.05 micrometre period; its ghost image blurred by the 1.164 micrometre address blur, visibility 0.25; the same image lifted by a uniform background of 0.16, visibility 0.19.](../assets/images/sim/ghost-image-light.png#gh-light-mode-only)
![Three panels and a profile: the published experiment's half-open grating at the sample, 4.05 micrometre period; its ghost image blurred by the 1.164 micrometre address blur, visibility 0.25; the same image lifted by a uniform background of 0.16, visibility 0.19.](../assets/images/sim/ghost-image-dark.png#gh-dark-mode-only)

<figcaption><strong>The ghost image is the mask blurred by the address blur, then lifted by the background.</strong> The published experiment's grating, 38.5 µm demagnified 9.5 times onto the sample (4.05 µm), blurred by its 1.164 µm position correlation, keeps a first-harmonic visibility of 0.25, the closed form (4/π)·exp(−2π²σ²/p²); the unheralded electrons add a uniform background β = 0.16 of the clear-field signal, which lowers it to 0.19. <em>Model: Heralded ghost lithography (electron–photon pairs) 🧪 (the experiment's geometry read as a ghost imager; an incoherent image, nothing was written).</em></figcaption>
</figure>

### The gate and its budget

`HeraldChannel` describes the photon arm, the gate and the electron path; `budget` turns it into rates for a pattern of open fraction a:

```math
\begin{aligned}
R_h &= R_e\,P\,\eta_c\,\eta_d\,a, \qquad R_g = R_h + R_\mathrm{dark}, \qquad
p_c = \operatorname{erf}\!\left(\frac{\tau}{2\sqrt2\,\sigma_t}\right) \\[.6em]
q &= \frac{R_h}{R_g}\,p_c\,\eta_e, \qquad \mu_a = R_e\,\tau\,f, \qquad
\rho = \frac{R_e\,\epsilon\,f\,(1 - R_g\tau)}{R_g} \\[.6em]
\beta &= a\,\frac{\mu_a + \rho}{q}
\end{aligned}
```

**What a gate delivers:** its partner with probability q, a Poisson number of unrelated electrons of mean μ_a, and a leakage ρ through the closed blanker.

<!-- huv-table: key -->
| Symbol | Meaning | Field |
|---|---|---|
| R_h, R_g | the rate of accepted heralds, and the gate rate with dark counts | `herald_rate_hz`, `gate_rate_hz` |
| p_c | the chance that a partner arrives inside its gate | `capture_probability` |
| η_c, η_d | the collection and detection efficiencies of the photon arm | `collection_efficiency`, `detector_efficiency` |
| τ, σ_t | the width of the gate and the timing jitter | `gate_window_ps`, `timing_jitter_ps` |
| η_e | the transmission of the partner to the resist | `electron_transmission` |
| f | the share of electrons without a detected herald that pass the energy filter | `filter_leakage` |
| ε | the leakage of the blanker | `blanker_leakage` |

Read as currents, these rates show where the beam goes at the two assumed design points:

<!-- ghost-current-ladder -> processes/ghost-lithography.md -->
<figure markdown="span">

![Steps on a log axis from a 1 nA beam down to the electrons delivered: 11 fA for the assumed membrane writer, 6.5 pA for the assumed chip-fed probe, with hollow references at 1 nA and 1 µA; below, the time a 300 mm wafer's charge takes at 100 µC/cm²: 260,000 years, 347 years, 2.2 years, 20 hours.](../assets/images/sim/ghost-current-ladder-light.png#gh-light-mode-only)
![Steps on a log axis from a 1 nA beam down to the electrons delivered: 11 fA for the assumed membrane writer, 6.5 pA for the assumed chip-fed probe, with hollow references at 1 nA and 1 µA; below, the time a 300 mm wafer's charge takes at 100 µC/cm²: 260,000 years, 347 years, 2.2 years, 20 hours.](../assets/images/sim/ghost-current-ladder-dark.png#gh-dark-mode-only)

<figcaption><strong>Heralding spends the beam current: 1 nA becomes femtoamperes or picoamperes.</strong> The dots are the rates of the counting budget for two assumed design points; no such writer exists. The wafer times are charge over current, D·A/I, and the addressed writer also waits for its slowest pixel. The two references, an ungated probe and a mask writer's published total, are not model output. <em>Model: Heralded ghost lithography (electron–photon pairs) 🧪 (assumed design points; charge over current, no other overheads).</em></figcaption>
</figure>

### Counting statistics

Electron-beam lithography does not need help with resolution: a 200 keV beam has written 2 nm features and 5 nm half-pitch in hydrogen silsesquioxane [17]. Its limits are throughput (see [electron beams](../future/alternative-patterning.md#electron-beams-indispensable-for-masks-too-slow-for-wafers)) and, at low doses, the shot noise of the electrons themselves [18]. A photon that announces its electron offers something for the second.

A writer that stops after a fixed number of gates delivers a number of electrons whose variance, relative to its mean, is the Fano factor

```math
F = \frac{q(1 - q) + \mu_a + \rho\,(1 + \rho)}{q + \mu_a + \rho}.
```

It is 0 for a lossless channel, 1 − q for a clean lossy one and 1 for Poisson. The leakage term carries the extra factor because the waiting time for the gates is itself random.

**The published figure of merit.** The complement is $1 - F = (q^2 - \rho^2)/(q + \mu_a + \rho)$. Without leakage (ρ = 0) it is what Koppell et al. derive for an ungated heralded source, the fractional reduction in variance κ_e·κ_γ [5]. `GateStatistics::variance_reduction` returns $q^2/(q + \mu_a + \rho)$, which maps onto their product with $\kappa_e = q$ and $\kappa_\gamma = q/(q + \mu_a + \rho)$. The mapping is formal: in their ungated source κ_γ is taken over every electron that passes the filter, here only over those that arrive inside a gate.

Two results decide what the count is worth.

**A total is not a dose.** A region that receives a random share s of a counted total has F = 1 − s(1 − F_total). A bucket detector knows only that a photon passed the mask somewhere, so it fixes the field total, and a pixel that holds 10⁻⁴ of the field keeps F = 0.9999. The mask-and-bucket architecture would print a ghost image with Poisson noise.

**Counting helps only beyond the address blur.** When every electron is located, the dose noise after a Gaussian resist blur σ_b, relative to a Poisson exposure of the same mean dose, is

```math
\begin{aligned}
\mathcal R &= 1 - (1 - F)\,4\pi\sigma_b^2\left[\frac{p_0(r)}{a_\mathrm{px}}\right]^2, \qquad r = \frac{a_\mathrm{px}}{\sqrt{2(\sigma_b^2+\sigma_w^2)}} \\[.6em]
&\xrightarrow{\;a_\mathrm{px}\to 0\;}\; 1 - (1 - F)\,\frac{\sigma_b^2}{\sigma_b^2 + \sigma_w^2}
\end{aligned}
```

with a_px the address pixel and p₀(r) = 2Φ(r) − 1 − (2/r)(φ(0) − φ(r)). A resist that averages over less than the address blur sees Poisson noise again.

**Under a broad beam** the unheralded electrons spread over the whole field as a uniform Poisson background. A clear pixel of a pattern with open fraction a receives the share a of it, and only the partners are ordered, so $1 - F$ is replaced by $q^2/(q + a(\mu_a + \rho))$; at a = 1 the two differ only through the leakage. For the same reason a broad beam puts $q + a(\mu_a + \rho)$ electrons per gate on the exposed resist, which sets its write time.

**Edge roughness.** The shot-noise roughness [18] of an isolated edge printed at half the clear dose by a Poisson exposure of n̄ electrons per nm² (0.0624 per µC/cm²) is

```math
\sigma_\mathrm{edge} = \frac{\sqrt{\sigma_w^2 + \sigma_b^2}}{2\,\sigma_b\,\sqrt{\bar n}},
```

and a counted exposure multiplies it by √ℛ. `simulate_counted_exposure` samples both exposures for the same design and mean dose, deposits them with the resist blur and measures the edges of every row against the noise-free ones, so the closed forms are checked rather than assumed.

The animation builds both exposures up in successive passes and tracks the dose and the edge roughness of each. A pass is a Poisson or a counted exposure at a fraction of the dose, seeded independently, so every frame has the statistics of one exposure at the dose so far:

<!-- ghost-counted-buildup -> processes/ghost-lithography.md -->
<figure markdown="span">

<picture><source media="(prefers-reduced-motion: reduce)" srcset="../assets/images/sim/anim/ghost-counted-buildup-still-light.png"><img class="huv-no-zoom huv-anim" src="../assets/images/sim/anim/ghost-counted-buildup-anim-light.png#gh-light-mode-only" alt="Animation: the dose of 16 nm lines builds up over 18 passes to 100 microcoulombs per square centimetre, Poisson left, counted right, the printed edges settling as the noise falls; beside them the 3-sigma edge roughness falls with dose, the counted curve below the Poisson one." data-huv-still="../assets/images/sim/anim/ghost-counted-buildup-still-light.png"></picture>
<picture><source media="(prefers-reduced-motion: reduce)" srcset="../assets/images/sim/anim/ghost-counted-buildup-still-dark.png"><img class="huv-no-zoom huv-anim" src="../assets/images/sim/anim/ghost-counted-buildup-anim-dark.png#gh-dark-mode-only" alt="Animation: the dose of 16 nm lines builds up over 18 passes to 100 microcoulombs per square centimetre, Poisson left, counted right, the printed edges settling as the noise falls; beside them the 3-sigma edge roughness falls with dose, the counted curve below the Poisson one." data-huv-still="../assets/images/sim/anim/ghost-counted-buildup-still-dark.png"></picture>

<figcaption><strong>Watch the noise settle: in closed form, the counted roughness is below the Poisson one at every dose.</strong> 16 nm lines from the assumed addressed membrane writer (no such writer exists), in 18 independently seeded passes. The closed forms, the smooth curves, are a best case: the count fixes the number of primary electrons, not the energy each deposits. <em>Model: Heralded ghost lithography (electron–photon pairs) 🧪 (assumed design point; one seeded realization per pass).</em></figcaption>
</figure>

**ℛ is a best case.** Heralding fixes how many primary electrons arrive, but the resist is exposed by the energy they lose. If the energy one primary deposits has a squared coefficient of variation CV², the variance of the deposited dose is N̄·Var ε + ⟨ε⟩²·Var N, and the ratio to a Poisson exposure becomes (CV² + ℛ)/(CV² + 1).

CV² is small for an electron that stops in the resist and deposits nearly all its energy. It is large for a 200 keV electron crossing a resist much thinner than its inelastic mean free path, which the parameterization of Malis et al. [23] puts at 100–160 nm for light elements (atomic number 6–10, collection semi-angles 10–100 mrad; for a polymer resist this is an estimate). In 20–40 nm of resist it makes ν ≈ 0.12–0.41 collisions on average, so CV² ≥ 1/ν, about 2.4–8, before straggling and substrate secondaries add more.

With CV² = 5, the design point's ℛ = 0.723 becomes 0.954, a gain of 1.05 in dose instead of 1.38. The Monte Carlo and the closed forms above model primary-counting noise only, with one unit of energy per primary.

<!-- ghost-noise-vs-address-blur -> processes/ghost-lithography.md -->
<figure markdown="span">

![Left: dose-noise variance over Poisson against address blur over resist blur for Fano factors 0, 0.45 and 0.66, rising to 1 once the address blur exceeds the resist blur, Monte Carlo markers on the lines, a dotted diluted curve near 1. Right: 3-sigma edge roughness against dose, Poisson and counted.](../assets/images/sim/ghost-noise-vs-address-blur-light.png#gh-light-mode-only)
![Left: dose-noise variance over Poisson against address blur over resist blur for Fano factors 0, 0.45 and 0.66, rising to 1 once the address blur exceeds the resist blur, Monte Carlo markers on the lines, a dotted diluted curve near 1. Right: 3-sigma edge roughness against dose, Poisson and counted.](../assets/images/sim/ghost-noise-vs-address-blur-dark.png#gh-dark-mode-only)

<figcaption><strong>A count is worth something only on scales longer than the address blur, and only at best.</strong> The lines are closed forms for two assumed design points and a lossless channel (3 nm resist blur, 1 nm address pixels); markers stand where the sampler is valid. Counting fixes primaries, not deposited energy: a deposit CV² of 5 takes most of the gain away. <em>Model: Heralded ghost lithography (electron–photon pairs) 🧪 (closed forms with seeded Monte Carlo markers; primary-counting noise only).</em></figcaption>
</figure>

### Three architectures

<!-- huv-table: stack -->

| Architecture | The pattern comes from | Dose control | Needs |
|---|---|---|---|
| `mask_bucket` | an optical mask in the photon arm, in front of a bucket detector | Poisson (the field total is counted) | position correlation, a gate |
| `addressed` | a position-resolving herald detector and a quota of gates per address pixel | counted | position correlation, a gate, a fast camera |
| `scanned_probe` | the scan of a probe from a heralded source | counted, with every electron of a gate on the address | a heralded source, a gate; no spatial correlation |

**No published proposal.** The mask-and-bucket and addressed writers are this project's extrapolation of the imaging experiment. Neither the Vienna article [1] nor the ghost-imaging paper [2] proposes lithography, and we found no proposal to write with electron–photon pairs. Nothing has been written with any of the three.

The nearest published idea is an outlook of the Vienna article: keeping only electrons whose photons pass a tailored spatial filter "could further allow the selective heralding of shaped electron states" [1], offered for heralding and analysis, not for writing. Ghost *projection* with classical random masks has been proposed as a universal lithographic mask [26]; it shares the name, not the mechanism.

**Published analysis.** Koppell et al. analysed the statistics of a heralded electron source for lithography [5]: an energy filter passes the electrons that made a photon, a photon counter says how many passed, and a multi-pass exposure sets the dose of each later pass from the count so far, without a gate. They found advantages that are "situational, but potentially significant in electron lithography"; the scanned probe is the closest of the three to that analysis.

**Counted electrons and ions.** Haindl et al., who prepared electron number states through the Coulomb interaction, name "shot-noise-free imaging and lithography with a precisely counted number of electrons" as an outlook [6]. Heralded *ions* already steer themselves: the electron of a photoionized atom has been used to correct the trajectory of its ion in real time [25].

**The addressed writer swaps the roles** of the experiment's two arms. There the mask sat in the photon arm and a camera recorded the electrons. A writer must locate each electron before it lands, so its position-resolving detector sits in the photon arm and reads the address from the herald.

**A quota also sets its time.** A pixel that has met its quota rejects later heralds, so strict completion waits for the slowest pixel. At the design point (100 µC/cm², about 18 gates per 1 nm pixel, 3.9 × 10⁵ open pixels in a half-open 1 µm field) that takes about 2.5 times longer than the mean pixel needs. The addressed write times below include that wait: a factor of 2.51 in the time per µm² of this half-open pattern, and 2.58 in the time for a full wafer, whose fully exposed field has more pixels and fewer gates per pixel. A writer that tolerates a few unfilled gates stops earlier.

### The current problem

Quantum lithography with photons fails on flux ([the flux problem](../future/quantum-and-exotic.md#the-flux-problem)). Heralded electrons fail on current, for the same reason: the pairs are rare. In the Vienna experiment about 6 × 10⁻⁷ of the incident electrons produced a detected photon when no mask was in the way, and about a third of those photons found their electron on the camera; both are ratios derived here from the stated rates ([Limits](#limits)).

**The membrane design point** is deliberately generous. It assumes the full aperture of the same mirror, a band five times wider, a 100 ps gate with the energy filter of the experiment, and a detector twice as efficient (0.9 against an assumed 0.45 for the experiment's, a datasheet assumption; the article states no efficiency). It still turns a 1 nA beam into 11 fA of counted electrons for a half-open pattern, a factor of 90,000. With every herald accepted, the clear-field convention of the published-source factors below, it is 22 fA, a factor of 45,000. The addressed writer also waits about 2.5 times longer for its slowest pixel.

**The chip design point** turns 1 nA into 6.5 pA, a factor of 1.5 × 10². It assumes that 45 percent of the generated photons are detected (half collected, 90 percent of those counted), where Feist et al. detected about 0.2 percent [4].

**With the sources as published** the cost is higher: about 4.5 × 10⁶ for the Vienna experiment's clear field, and about 3.8 × 10⁴ for Feist et al., with that experiment's photon-coupling, photon-detection and electron-detection losses included [4].

**The parts of the gate** exist separately [19–21], but nobody has reported them as a gate that a photon opens for one electron, and the gate must also decide in time ([Limits](#limits)).

**What the lost current buys** is a Fano factor (the variance of the number of electrons, relative to Poisson) of 0.66, set by the partner electrons that are lost between the membrane and the resist: two in three, at the experiment's efficiency. After a 3 nm resist blur the dose noise is 72 percent of its Poisson value, and the shot-noise roughness of an edge exposed at 100 µC/cm² falls from 0.67 nm to 0.57 nm (3σ). A Poisson beam reaches the same roughness with 1.4 times the dose (1.6 for the scanned probe): a best case for the noise of the primary count, at assumed design points.

<!-- huv-table: stack -->
| Writer, 1 nA at the emitter | Current at the resist | Fano factor | Edge roughness (3σ) at 100 µC/cm² | Time per exposed µm² | Charge for a full 300 mm wafer takes |
|---|---|---|---|---|---|
| Ungated 1 nm probe, for scale | 1 nA | 1 (Poisson) | 0.63 nm | 1 ms | 2.2 years |
| Scanned probe, microresonator source (assumed design point) | 6.5 pA | 0.45 | 0.72 → 0.57 nm | 0.15 s | 347 years |
| Membrane, addressed (assumed design point) | 11 fA | 0.66 | 0.67 → 0.57 nm | 226 s | 2.6 × 10⁵ years |
| Membrane, mask and bucket detector (assumed design point) | 11 fA | 0.66 for the field, 1 for a pixel | 0.67 nm | 90 s | 1 × 10⁵ years |

*The three writer rows are the simulator's closed forms for a 3 nm resist blur and a half-open pattern. The first row is the same arithmetic for an ungated 1 nA beam with a 1 nm probe, a reference rather than model output. The first number of each roughness pair is a Poisson exposure with the same blur. The last column divides the charge of a fully exposed wafer by the current the writer delivers when every herald is accepted (22 fA for the membrane), with the addressed writer's wait for its slowest pixel.*

**The last row is the instructive one.** A bucket detector fixes only the field total, so every pixel worth the name keeps a Fano factor of 1 ([Counting statistics](#counting-statistics)). For scale, a multi-beam mask writer delivers a total of up to 1 µA [27]; at that current the same charge takes about 20 hours.

Three assumptions set the dose side of the trade; the sections linked give what each is worth:

- **Transmission:** the membrane writer inherits η_e = 0.35 from the experiment, whose 1 eV energy slit was centred 0.55 eV above the partners' energy loss; the chip uses the 0.57 measured for its source [4] ([Limits](#limits)).
- **Address blur:** the membrane design point assumes aberration-free imaging of the photon arm at NA 0.58 over a 200 nm band ([The entanglement witness](#the-entanglement-witness)).
- **Energy:** one unit per primary. The count fixes the number of primaries, not the energy they deposit ([Counting statistics](#counting-statistics)).

## Process regime

The module returns these numbers for its three presets at 100 µC/cm², a 3 nm resist blur and 1 nm address pixels: the experiment read as a ghost imager, the addressed membrane writer and the scanned chip probe. **The two writers are assumed design points, not machines; nothing on this page is calibrated against a writer.** The dose-noise ratios count primary electrons only, so they are best cases ([Counting statistics](#counting-statistics)).

<!-- huv-table: stack -->
| Quantity | `tu_wien_2026` (experiment) | `membrane` (assumed) | `chip_probe` (assumed) |
|---|---|---|---|
| Electrons, beam current | 200 keV, 10 pA | 200 keV, 1 nA | 120 keV, 1 nA |
| Photons per electron | 6.4 × 10⁻⁷ detected (derived) | 7.1 × 10⁻⁵ at the detector | 2.5 × 10⁻² generated |
| Gate | ±25 ns coincidence window | 100 ps, 20 ps jitter | 100 ps, 20 ps jitter |
| Address blur at the wafer | 1164 nm (sample plane) | 1.44 nm at 200× demagnification | 2 nm probe |
| Field diameter, resolvable spots | 23 µm, 24 | 1 µm, 3.0 × 10⁴ | — |
| Partner electrons per detected photon | 0.35 (derived) | 0.35, as the experiment | 0.57, as measured for that source [4] |
| Heralded partners delivered | 7.0 s⁻¹ behind a half-open mask | 6.9 × 10⁴ s⁻¹ | 4.0 × 10⁷ s⁻¹ |
| Current at the resist | — | 11 fA | 6.5 pA |
| Fano factor of a quota | 0.96 | 0.66 | 0.45 |
| Dose-noise variance / Poisson (best case) | 1 (bucket detector) | 0.72 | 0.62 |
| Edge roughness, 3σ | — | 0.67 → 0.57 nm | 0.72 → 0.57 nm |
| Time per exposed µm² | — | 226 s | 0.15 s |

<details markdown="1">
<summary>Reported experiments — for orientation only</summary>

<!-- huv-table: stack -->

| Topic | Reported | References |
|---|---|---|
| Pair source | 200 keV, about 10 pA, parallel beam about 23 µm wide, 50 nm silicon membrane; transition radiation at 550 ± 20 nm within NA 0.17 | [1] |
| Correlations | Δx₋ ≤ 1.164 ± 0.044 µm, Δk₊ ≤ 0.487 ± 0.009 µm⁻¹, product ≤ 0.321 ± 0.027, more than 24 standard deviations below 1; ≤ 0.529 ± 0.029 without background subtraction | [1] |
| Count rates | about 3 × 10⁵ electrons per second on the camera behind a 1 eV energy slit; about 150 photon counts per second, of which about 130 dark; about 7 coincidences per second in a ±25 ns window; 2.5–3.5 false coincidences per second | [1] |
| Two-dimensional ghost images | a cat-shaped mask; resolution 2.03 ± 0.06 µm full width at half maximum, measured with a grating target; 23 pA | [2] |
| Path–polarization entanglement | Bell-state fidelity 0.543(0.008) at 80 keV; about 1.5 × 10⁻⁶ guided photons per electron | [3] |
| Photonic-chip pairs | a detected photon for 4.6 × 10⁻⁵ of the 120 keV electrons, intrinsic generation about 2.5 %, the partner electron detected for about 57 % of the photons | [4] |
| Heralded source for lithography (model) | fractional reduction in variance κ_e·κ_γ and a multi-pass exposure; advantages "situational, but potentially significant" | [5] |
| Counted electrons (outlook) | "shot-noise-free imaging and lithography with a precisely counted number of electrons" | [6] |
| Electron-beam resolution at 200 keV | 2 nm isolated features and 5 nm half-pitch in hydrogen silsesquioxane | [17] |
| Parts of a gate, separately | single-photon detection above 92 % efficiency, or with 15 ps jitter at above 75 % efficiency; 80–90 ps electron pulses from a beam blanker; about 1 ps from a microwave cavity | [19–21] |

</details>

## What the code provides

The module is [`ghost.rs`](../../crates/highuvlith-core/src/ghost.rs), with the free-electron formulas in [`physics.rs`](../../crates/highuvlith-core/src/source_models/physics.rs). The [Python page](../python-api-modules.md#heralded-ghost-lithography) lists every class, function and result field of the bindings.

<!-- huv-table: fields -->

| Item | What it gives |
|---|---|
| `PairSource` | the beam, the photon wavelength, the pair probability and an optional `SpatialCorrelation` (Δx₋, Δk₊, illuminated radius, collection NA); `validate` enforces the two floors, and the kinematics, the rates and `witness` are methods |
| `membrane`, `guided_mode` | its constructors: scalar-Airy reference widths from the NA and the divergence, or a single-mode emitter, which heralds but carries no image |
| `tu_wien_2026`, `membrane_design_point`, `photonic_chip_2022`, `photonic_chip_design_point` | its presets: the two experiments, each followed by the writer source assumed from it |
| `epr_witness` | the products, the flags `entangled` and `steering`, the Schmidt number |
| `diffraction_limited_correlation_nm`, `position_correlation_floor_nm`, `position_correlation_bound_nm`, `momentum_correlation_floor_per_um` | the scalar-Airy width 0.2185·λ/NA, and the floors λ/(4π·NA), 1/(2k_max + Δk₊) and 1/R |
| `HeraldChannel` | the efficiencies, dark counts, gate window, jitter, blanker and filter leakage and partner transmission; presets `ideal`, `tu_wien_2026` and `design_point` |
| `budget` | a `HeraldingBudget` for a source and an open fraction: every rate, the `GateStatistics` of one gate, the background fraction, the Fano factor and the delivered current |
| `current_limit_pa` | the beam current at which accidentals reach a chosen share |
| `counted_fano`, `partitioned_fano`, `address_stay_probability`, `noise_variance_ratio`, `predicted_noise_ratio`, `shot_noise_edge_sigma_nm`, `quota_fill_time_factor` | the closed forms above; `predicted_noise_ratio` is ℛ for a dose control and its gate statistics |
| `energy_deposition_noise_ratio` | (CV² + ℛ)/(CV² + 1); the Monte Carlo does not sample deposits |
| `GhostOptics` | the electron demagnification, photon magnification and column blur, with `address_blur_nm`, `field_radius_nm`, `resolvable_spots` and `mask_scale`; preset `tu_wien_2026` |
| `design_from_mask`, `address_kernel`, `ghost_image` | the open fraction of every pixel, the blur kernel and the ghost image |
| `simulate_counted_exposure` | the seeded Monte Carlo: a Poisson reference and a writer exposure of the same design and mean dose, with `EdgeStatistics` for both, the plateau dose noise and the closed-form predictions |
| `DoseControl` | `Poisson`; `Counted`, a broad beam whose stray electrons land anywhere; `CountedProbe`, a scanned probe that puts them on the address |
| `HeraldedWriter` | the source, channel, optics and `WriterArchitecture` together; presets `tu_wien_2026`, `membrane_writer` and `chip_probe`; methods `image`, `expose`, `budget`, `write_time_s` and `derived_quantities` |
| `electron_wavelength_nm`, `transition_radiation_density`, `transition_radiation_yield`, `transition_radiation_yield_conductor` | the formulas in `physics.rs` |

**No projection imaging.** The process takes the design from a [`Mask`](../masks.md) on the simulation grid (wafer scale, as everywhere) and returns plain grids, so the image metrics apply to the ghost image. It does not feed the bake or development tiers.

What consumes each stored field:

<!-- huv-table: fields -->

| Field | Used by | Status |
|---|---|---|
| `PairSource.electron_energy_kev` | the kinematics: λ_e, k_e, the recoil, Δk₊ from a divergence | live |
| `PairSource.beam_current_pa` | every rate | live |
| `PairSource.photon_wavelength_nm` | the photon energy, the recoil, the floor on Δx₋ | live |
| `PairSource.pair_probability` | the pair rate | live |
| `SpatialCorrelation.position_correlation_nm` | the address blur, the witness | live |
| `SpatialCorrelation.momentum_correlation_per_um` | the witness only | live (witness) |
| `SpatialCorrelation.illuminated_radius_um` | the field size, the resolvable spots, the floor on Δk₊ | live |
| `SpatialCorrelation.collection_na` | the floor on Δx₋, the recoil | live |
| `HeraldChannel.collection_efficiency`, `HeraldChannel.detector_efficiency` | the herald rate | live |
| `HeraldChannel.dark_count_rate_hz` | false gates | live |
| `HeraldChannel.gate_window_ps`, `HeraldChannel.timing_jitter_ps` | the accidentals, the capture probability | live |
| `HeraldChannel.blanker_leakage`, `HeraldChannel.filter_leakage` | the leakage, the accidentals | live |
| `HeraldChannel.electron_transmission` | the delivery probability | live |
| `GhostOptics.electron_demagnification` | the address blur, the field | live |
| `GhostOptics.photon_magnification` | the reported mask scale of the mask architecture | live (derived quantity) |
| `GhostOptics.column_blur_nm` | the address blur; the probe size of a scanned probe | live |
| every field of `CountedExposure`: `dose_uc_cm2`, `resist_blur_nm`, `threshold`, `realizations`, `seed` | the Monte Carlo and the closed forms | live |
| pair generation in a membrane (two coherent faces, guided and Cherenkov light) | — | planned |
| far-field (momentum-plane) ghost patterning | — | planned |
| electron scattering in resist and substrate (proximity), secondary electrons | — | planned |
| detector dead time, afterpulsing, the position resolution of a herald camera | — | planned |
| the herald latency (detect, locate and decide before the partner arrives), the timing and count rate of the herald camera | — | not modelled |
| the ungated multi-pass exposure of [5] | — | planned (its figure of merit is live) |

## Use it in Python

**Default scene:** 16 nm lines on a 32 nm pitch, the assumed addressed writer, 100 µC/cm².

The example reads the published experiment as a ghost imager, then exposes 16 nm lines with the assumed addressed writer:

<!-- verify-example -->
```python
import highuvlith as huv

# The published experiment, read as a ghost imager.
experiment = huv.HeraldedWriter.tu_wien_2026()
product = experiment.source.witness()["variance_product"]
budget = experiment.budget(open_fraction=0.5)
print(f"experiment: variance product {product:.3f} (separable states >= 1)")
print(f"  {budget['signal_rate_hz']:.1f} coincidences/s, "
      f"{budget['accidental_rate_hz']:.1f} false/s")

# An assumed writer: every electron located and counted.
r = huv.simulate_ghost_lithography(
    16.0, 32.0, preset="membrane", architecture="addressed",
    dose_uc_cm2=100.0, resist_blur_nm=3.0, realizations=128, seed=2026,
)
current_fa = r.budget["delivered_current_pa"] * 1e3
print(f"writer: 1 nA -> {current_fa:.1f} fA, Fano factor {r.fano_factor:.2f}")
print(f"  address blur {r.image.address_blur_nm:.2f} nm, "
      f"image contrast {r.image.contrast:.3f}")

closed, sampled = r.exposure.predicted_noise_ratio, r.exposure.measured_noise_ratio
print(f"dose noise / Poisson: {closed:.3f} (closed form)")
print(f"  sampled within 20 %: {abs(sampled / closed - 1.0) < 0.2}")

d = r.derived
print(f"edge roughness, 3 sigma: Poisson {d['ler_poisson_3sigma']:.2f} nm, "
      f"counted {d['ler_writer_3sigma']:.2f} nm (closed forms)")
print(f"time per exposed um^2: {d['time_per_um2']:.0f} s; "
      f"a full 300 mm wafer: {d['wafer_time_years']:.1e} years")
```

???+ success "Output"

    ```text
    experiment: variance product 0.321 (separable states >= 1)
      7.0 coincidences/s, 2.2 false/s
    writer: 1 nA -> 11.1 fA, Fano factor 0.66
      address blur 1.44 nm, image contrast 0.991
    dose noise / Poisson: 0.723 (closed form)
      sampled within 20 %: True
    edge roughness, 3 sigma: Poisson 0.67 nm, counted 0.57 nm (closed forms)
    time per exposed um^2: 226 s; a full 300 mm wafer: 2.6e+05 years
    ```

[Quantum and exotic lithography](../future/quantum-and-exotic.md#counting-the-electrons) runs the three assumed writers side by side, each fed 1 nA, as a closed-form example; its numbers are the writer table under [The current problem](#the-current-problem).

## CLI and TOML

[`highuvlith deep`](../cli.md#deep) with `[deep] mode = "ghost"` runs one writer; [`examples/ghost.toml`](../../examples/ghost.toml) is the assumed addressed one, and [Configuration](../configuration.md#mode-ghost) lists every key with its default per preset and its rule.

The mode reads `[mask]` and `[grid]`: the design at wafer scale, with the grid pixel as the address pixel of the writer. It ignores `[source]`, `[optics]`, `[illumination]`, `[process]` and `[imaging]`, because the source of this process is an electron column, not one of the fourteen light-source families.

<!-- huv-table: fields -->

| Keys | Meaning |
|---|---|
| `preset` | the baseline writer: `"membrane"`, `"tu_wien_2026"` or `"chip_probe"` |
| `architecture` | how the pattern reaches the electrons: `"addressed"`, `"mask_bucket"` or `"scanned_probe"`, in this order the defaults of the three presets |
| `electron_energy_kev`, `beam_current_pa`, `photon_wavelength_nm`, `pair_probability` | the pair source |
| `collection_na`, `divergence_urad`, `illuminated_radius_um`, `position_correlation_nm`, `momentum_correlation_per_um` | its spatial correlation |
| `collection_efficiency`, `detector_efficiency`, `dark_count_rate_hz`, `gate_window_ps`, `timing_jitter_ps`, `blanker_leakage`, `filter_leakage`, `electron_transmission` | the herald channel |
| `electron_demagnification`, `photon_magnification`, `column_blur_nm` | the two arms |
| `dose_uc_cm2`, `resist_blur_nm`, `print_threshold`, `realizations`, `seed` | the exposure and its Monte Carlo; `resist_blur_nm` below one grid pixel is an error |

A key that a preset or an architecture does not read is an error:

- `membrane` derives both widths from the NA, the wavelength, the energy and the divergence unless a width is given; `divergence_urad` together with `momentum_correlation_per_um` is an error.
- `tu_wien_2026` stores measured widths and rejects `divergence_urad`.
- `chip_probe` has no spatial correlation: it rejects all five of those keys, and accepts only the architecture `scanned_probe`.
- `photon_magnification` is read by `mask_bucket` only. A scanned probe reads only `column_blur_nm`, its probe radius, and rejects both magnifications.

**What it reports.** The witness, the address blur and the field, the counting budget, the contrast of the ghost image, the sampled and the closed-form edge roughness of the Poisson and the counted exposure, the measured and the predicted noise-variance ratio, the dose equivalent (the Poisson dose with the same dose noise) and the write time. `--output foo.png` draws one dose realization of the writer.

<details markdown="1">
<summary>Rust</summary>

```rust
use highuvlith_core::ghost::{CountedExposure, HeraldedWriter, WriterArchitecture};
use highuvlith_core::mask::Mask;
use highuvlith_core::types::GridConfig;

// The published experiment: the witness of its measured correlation widths.
let experiment = HeraldedWriter::tu_wien_2026();
let witness = experiment.source.witness().expect("a membrane source has one");
assert!(witness.entangled); // 0.321 < 1

// An assumed addressed writer exposing 16 nm lines on a 32 nm pitch.
let writer = HeraldedWriter::membrane_writer(WriterArchitecture::Addressed);
let mask = Mask::line_space(16.0, 32.0)?;
let grid = GridConfig::new(64, 1.0)?;
let image = writer.image(&mask, &grid)?; // ghost image and counting budget

// The Poisson reference and the counted exposure of the same mean dose.
let exposure = CountedExposure { dose_uc_cm2: 100.0, ..CountedExposure::default() };
let result = writer.expose(&mask, &grid, &exposure)?;
println!(
    "F = {:.2}, dose noise / Poisson = {:.2}, edge roughness {:.2} -> {:.2} nm",
    image.budget.fano_factor,
    result.predicted_noise_ratio,
    result.poisson.ler_3sigma_nm,
    result.writer.ler_3sigma_nm,
);
```

</details>

## Limits

- **No writer:** a gate that a single-photon detector opens for one electron, an energy filter that passes its partner and a demagnifying column behind a membrane have not been built as a writer. The experiment post-selected coincidences in software and imaged; it did not gate and did not expose a resist. The two ghost-writing architectures are this project's extrapolation, and no published proposal to write with such pairs was found.
- **Derived ratios:** the detected-photon probability (6.4 × 10⁻⁷ without a mask), the partner efficiency (0.35) and the filter leakage (4.8 × 10⁻³) of the `tu_wien_2026` preset are derived here from the article's stated rates, reading its "about 20 counts per second above the dark counts" as the rate behind the half-open grating; the article gives no emission probability. It does not say whether its about 7 coincidences per second include the 2.5–3.5 false ones; if they do, the partner efficiency is about 0.2 rather than 0.35.
- **Partner efficiency:** the assumed membrane writer inherits it, with the leakage, and the dose benefit hangs on it. η_e sets the delivery probability q. With η_e = 0.9 instead of 0.35 the membrane writer would reach q = 0.89 and ℛ = 0.28 (worth 3.5 times the dose instead of 1.4), still a best case for primary counting.
- **Current:** the design points turn 1 nA into 11 fA (membrane, half-open pattern; 22 fA with every herald accepted) or 6.5 pA (chip probe), factors of 9 × 10⁴ and 1.5 × 10². With the sources as published the factor is larger: the Vienna experiment's 10 pA gave about 14 heralded partners per second with a clear field (≈ 4.5 × 10⁶), and Feist et al. detected a partner for 4.6 × 10⁻⁵ × 0.57 ≈ 2.6 × 10⁻⁵ of their electrons (≈ 3.8 × 10⁴, detection losses included) [4].
- **Entanglement:** certified, not exploited. The near-field ghost image uses the position correlation only. Far-field patterning and imaging in an arbitrary plane, which need both correlations, are not modelled.
- **Image:** a Gaussian correlation, uniform illumination and an incoherent image on a periodic field. The real transition-radiation pattern is a radially polarized cone, not a Gaussian.
- **Pair probability:** an input. The single-face transition-radiation yield is not an adequate estimate: it falls 6 to 27 times short of the experiment's detected yield, and it models neither a membrane's two coherently radiating faces nor the experiment's collection geometry. The design point scales the experiment's yield instead.
- **Counted quanta:** each primary electron deposits one unit of energy in a Gaussian blur, without forward or backscattering, proximity effect, secondary-electron or resist-chemistry statistics, or development. The roughness is measured against the noise-free edge of the same row.
- **Best case:** the Poisson roughness is a floor, and the counted-to-Poisson ratio is a best case, because the energy each primary deposits also fluctuates. With CV² = 5, an estimate for 200 keV electrons in 20–40 nm of resist, the design point's 0.723 becomes 0.954 ([Counting statistics](#counting-statistics)).
- **Herald latency:** the herald must be detected, located, checked against the quota and must drive the blanker before its partner arrives. At 200 keV (v = 0.695 c) the electron covers 0.21 m per ns, so a decision of 20–50 ns needs 4–10 m of flight path between the membrane and the blanker, or an electron delay line. This is not modelled.
- **Camera:** the addressed writer needs a position-resolving single-photon camera with about 20 ps timing at about 4 × 10⁵ counts per second, which is not modelled either.
- **Not modelled:** scattering and energy loss in the emitter beyond `electron_transmission`, Coulomb interactions, blanker dynamics, detector dead time and afterpulsing, multi-photon events, field stitching and stage motion.

<details markdown="1">
<summary>Sampling limits — what the Monte Carlo accepts</summary>

The address pixel is the simulation pixel, and the electrons are binned per pixel. An exposure outside these limits is rejected; refine the grid, or use the closed form `noise_variance_ratio`.

- **Resist blur:** at least one address pixel. The sampled noise variance of a Poisson exposure is $\sigma_b^2/(\sigma_b^2 + a_\mathrm{px}^2/6)$ of the continuum closed forms: 0.98 for 1 nm pixels and a 3 nm blur, 0.86 when the blur equals the pixel.
- **Address blur:** at least one pixel for a counted exposure, because binning erases where an electron lands inside its pixel; without address blur the binned count is the quota itself. At the limit σ_w = a_px the sampled counted noise ratio is within 5 percent of the closed form (lossless gates: 5 percent above it for a 3-pixel resist blur, 4 percent below for a 1-pixel one).
- **Gates per pixel:** at least 0.5 on average for a counted exposure, in the least open exposed pixel. Far fewer gates add the noise of the integer quotas, an excess that grows quickly below 0.2 gates per pixel (measured with the guard disabled when the threshold was chosen).
- **Edges:** the statistics are meaningful for designs with a feature through the field centre (lines along y). The closed-form roughness assumes a full-contrast edge printed at its half-dose point, that is an image background β ≪ 1. β is below 5 × 10⁻³ at the writer design points; at β = 0.875 the sampled roughness is 6.0 nm against 0.72 nm.

</details>

<details markdown="1">
<summary>Validation — 44 core tests (and 3 more run in release), 44 Python tests, 21 CLI tests</summary>

The fixture numbers were computed independently of the module, with NumPy and the Python standard library: closed forms re-derived, Gauss–Legendre and brute-force quadrature, a separate Monte Carlo.

**Core**, in [`ghost.rs`](../../crates/highuvlith-core/src/ghost.rs) and [`physics.rs`](../../crates/highuvlith-core/src/source_models/physics.rs):

<!-- huv-table: fields -->

| Test | What it pins | Tolerance |
|---|---|---|
| `test_witness_reproduces_published_products` | 1164 nm × 0.487 µm⁻¹ gives 0.3213 (published: ≤ 0.321 ± 0.027); the preprint widths give 0.5014, within their rounding of the reported 0.502 ± 0.047; the Schmidt number 1.1655 per axis agrees with the eigenvalues of the reduced state on a grid | 1e-11 |
| `test_witness_limits_and_validation`, `test_diffraction_limit_and_uncertainty_floors`, `test_source_validation_enforces_the_floors` | the product-state bound and the steering flag; the position floor of 228.8 nm (257 nm for Δk₊ → 0) and the momentum floor 1/R; a source below a floor is rejected, a width between 229 and 257 nm is not | 1e-10 |
| `test_membrane_constructor_derives_the_correlations` | Δk₊ = k_e·α (0.1944 µrad gives 0.487 µm⁻¹), Δx₋ = 0.2185·λ/NA, λ_e = 2.5079 pm, a recoil of 0.775 µrad | 1e-8 |
| `test_capture_probability_fixtures`, `test_budget_fixtures`, `test_budget_scaling_and_validation` | every rate of the budget against an independent re-derivation; the gate-overlap guard; the current limit | 1e-9 |
| `test_tu_wien_preset_returns_the_reported_rates` | 150 photon counts per second, 7.0 coincidences per second behind the grating and 14.0 without it, 1.5 × 10⁻² electrons per window, 2.2 false coincidences per second; the reported values are checked as ranges | 1e-9 |
| `test_ghost_image_of_the_experiment_grating` | a visibility of 0.2499 for the 4.05 µm grating under a 1.164 µm correlation | 3e-3 |
| `test_counted_fano_fixtures_and_limits`, `test_partitioned_fano` | the Fano factor of a quota (cross-checked by a separate Monte Carlo of 2 × 10⁵ trials) and of a random share | 1e-11 |
| `test_variance_reduction_maps_onto_the_published_figure_of_merit` | q²/(q + μ_a + ρ) maps formally onto κ_e·κ_γ of [5] (0.81 in Koppell et al.'s notation for g = 0.01, η = f₁ = 0.9); 1 − F = (q² − ρ²)/(q + μ_a + ρ) | 1e-12 |
| `test_energy_deposition_dilutes_the_counting_benefit` | (CV² + ℛ)/(CV² + 1) = 0.9538 for the design point at CV² = 5, and against a compound Monte Carlo (binomial or Poisson counts, Gamma-distributed deposits; 2 × 10⁵ trials) | 1e-11; 2 % sampled |
| `test_quota_fill_time_factor`, `test_ln_gamma_and_incomplete_gamma` | E[max of M Gamma(N)]/N is 1 for M = 1, exactly 163/128 for N = 4 and M = 2, and 2.5093 for N = 18 and M = 3.93 × 10⁵ against NumPy quadrature (a Monte Carlo of 200 fields gives 2.52 ± 0.01); ln Γ and the incomplete gamma function against `math.lgamma` and the exact finite sum | 1e-8 |
| `test_broad_beam_fano_and_exposed_electrons_per_gate` | under a broad beam, the Fano factor of a clear pixel, 1 − q²/(q + a(μ_a + ρ)) = 0.3756 for q = 0.8, μ_a + ρ = 0.3 and a = ¾, and q + a(μ_a + ρ) electrons per gate on the pattern | 1e-11 |
| `test_address_kernel_matches_quadrature`, `test_wide_blur_wraps_around_the_field` | the pixel-to-pixel transfer probabilities against quadrature; a blur wider than the field against brute-force wrapping | 2e-9; 1e-12 |
| `test_noise_variance_ratio_fixtures_and_limits` | six values of ℛ against a brute-force two-dimensional quadrature of the noise spectrum | 2e-9 |
| `test_shot_noise_edge_sigma_fixtures` | σ_edge at 100 and 1000 µC/cm² | 1e-12 |
| `test_ghost_image_of_line_space_matches_closed_form` | the pixel averages of the error-function image of 16 nm lines, the conservation of dose, the contrast with a background | 1e-10 |
| `test_counted_sampler_meets_its_quotas` | integer quotas met exactly, fractional quotas within one gate per row; stray electrons on the address or over the field | — |
| `test_poisson_exposure_matches_the_shot_noise_closed_forms` | a plateau noise of 1/(4πσ_b²n̄), an edge roughness of 0.633 nm (3σ) and a width roughness √2 times that | 15–25 % sampled |
| `test_counted_exposure_suppresses_noise_as_predicted`, `test_address_blur_restores_the_noise`, `test_probe_and_broad_beam_place_their_stray_electrons_differently` | sampled dose-noise ratios against ℛ = 0.107, 0.464, 0.502, 0.489 and 0.443 (a broad beam over a ¾-open design); the background floor of a probe (0) and of a broad beam | 8–20 % sampled |
| `test_broad_beam_noise_follows_the_open_fraction`, `test_counted_noise_against_the_address_blur`, `test_counted_sampler_at_the_gate_threshold` | run with `--ignored` in release: 200–240 fields each against the exact noise ratio of the pixel-binned lattice (NumPy), for a broad beam at a = 1, ½ and ¼ with strong strays, a probe at a = ½, an address blur from one to three pixels, and 0.5 gates per pixel | 2–3 % sampled |
| `test_counted_exposure_guards`, `test_rare_delivery_is_sampled_per_pixel`, `test_exposure_of_an_odd_non_square_field` | a counted exposure rejects an address blur below the pixel, fewer than 0.5 gates in its least open exposed pixel (a uniformly 0.2-open design included) and more than 10¹¹ gates; a delivery probability of 10⁻⁶ is sampled in seconds; a 37 × 81 field with half-open pixels | — |
| `test_exposure_is_reproducible_and_conserves_the_dose`, `test_exposure_validation` | the same seed gives the same field; the mean dose; the input guards, among them a resist blur below one address pixel and blurs wider than 10⁴ pixels | — |
| `test_membrane_writer_design_point`, `test_architectures_and_their_requirements`, `test_writer_image_and_exposure_of_a_mask`, `test_write_time_scaling`, `test_derived_quantities_omit_what_does_not_exist`, `test_serde_round_trip` | the design-point numbers against a re-derivation (noise ratio 0.7226; 226.3 s per µm², which is 90.14 s of charge over the exposed rate × 2.510 for the wait for the slowest pixel); the chip probe's filter leakage of 0.01745 from its own measurement; which source drives which architecture; the mask-level entry points; a wafer time that does not exist is left out | 1e-9 |
| `test_error_function_fixtures`, `test_dose_conversion_constant` | the error function to 2 × 10⁻¹⁵; 0.0624 electrons per nm² per µC/cm² | — |
| `test_electron_wavelength_fixtures`, `test_transition_radiation_conductor_closed_form`, `test_transition_radiation_dielectric_fixtures`, `test_transition_radiation_limits_and_cherenkov_escape` | in `physics.rs`: λ_e; the closed form of a conductor against quadrature; silicon-like fixtures for both faces; ε → 1, a perfect conductor, and the guard for Cherenkov light that escapes a lossless medium | 1e-12 to 1e-8 |

**Python.** 41 functions in [`test_ghost.py`](../../tests/python/test_ghost.py) check the bindings against closed forms re-derived in Python as well as against the core's fixtures; three figure tests are in [`test_viz.py`](../../tests/python/test_viz.py).

<!-- huv-table: fields -->

| Test | What it pins | Tolerance |
|---|---|---|
| `test_witness_reproduces_the_published_product`, `test_witness_limits_and_validation`, `test_membrane_source_derives_correlations_and_kinematics`, `test_source_presets_and_properties`, `test_source_validation` | the core's fixtures through the bindings (0.3213, 0.5014, Schmidt number 1.1655), with γ, β, λ_e, the recoil and Δx₋ = 0.2185·λ/NA re-derived from CODATA constants; the four source presets; the two floors; the four spatial arguments, given together or not at all | 1e-14 to 1e-8 |
| `test_channel_defaults_presets_and_capture_probability`, `test_channel_budget_fixture_without_an_energy_filter`, `test_membrane_writer_design_point_budget`, `test_tu_wien_preset_returns_the_reported_rates`, `test_chip_probe_is_a_scanned_probe` | the capture probability erf(τ/(2√2·σ_t)) and the current limit; every key of the budget dictionary against the core's re-derivation; the design point (Fano factor 0.6576, 11.1 fA delivered); 7.0 coincidences and 2.2 false coincidences per second, the reported values as ranges; the chip-fed probe (Fano factor 0.4478, 6.455 pA) | 1e-9 |
| `test_counted_and_partitioned_fano`, `test_noise_variance_ratio_matches_quadrature`, `test_shot_noise_edge_sigma`, `test_energy_deposition_noise_ratio` | the closed forms against their formulas written out in Python, ℛ against a one-dimensional quadrature of the noise spectrum, and their limits; (CV² + ℛ)/(CV² + 1) = 0.9538 for the design point at CV² = 5, and against a NumPy compound Monte Carlo (binomial against Poisson counts, Gamma deposits) | 1e-14 to 1e-11; 2e-9 for ℛ |
| `test_ghost_image_of_line_space_matches_closed_form`, `test_ghost_image_of_the_experiment_grating`, `test_writer_image_of_a_mask` | the pixel averages of the error-function image, the conservation of dose and the background (T ⊛ g + β)/(1 + β); a visibility of 0.2499 for the 4.05 µm grating; the mask entry point (background ratio 4.55 × 10⁻³, a 16 nm dark line, the warning for a field that cuts a period) | 1e-10; 3e-3 for the grating |
| `test_exposure_is_reproducible_and_counting_beats_poisson`, `test_bucket_detector_gives_poisson_statistics`, `test_simulate_counted_exposure_on_a_design`, `test_probe_and_broad_beam_place_their_stray_electrons_differently` | the same seed gives the same field; the predicted ℛ = 0.7226 equals the closed forms; sampled noise ratios and edge roughness follow ℛ = 0.107, 0.464, 0.489, 0.443 and 1 (bucket detector); the Poisson plateau noise; the background floor of a probe and of a broad beam | 1e-14 to 1e-9; 15–30 % sampled |
| `test_exposure_arrays_are_read_only_views`, `test_resist_blur_below_the_address_pixel_is_rejected`, `test_counted_exposure_needs_an_address_blur_and_gates_per_pixel`, `test_counted_guard_uses_the_least_open_pixel`, `test_exposure_validation`, `test_error_mapping`, `test_value_semantics` | read-only NumPy views that keep their result alive; the blur-per-pixel rule with its exact message through every entry point; a counted exposure refused below one pixel of address blur or 0.5 gates in its least open exposed pixel (a Poisson one is not); bad values raise `ValueError`, wrong types `TypeError`; equality, hashing and `repr` | — |
| `test_derived_quantities_and_write_time`, `test_status_and_notes` | the 30 derived quantities against fixtures, among them the slowest-pixel factor 2.510, 226 s per exposed µm² (90.1 s for the mask and bucket detector), 2.59 × 10⁵ years per wafer, and 100 µC/cm² counted = 138.4 µC/cm² Poisson; the keywords reach the core; the 🧪 status and the notes ("no such writer exists"; the position correlation only where there is a ghost image) | 1e-9 |
| `test_simulate_ghost_lithography_defaults`, `test_simulate_ghost_lithography_presets_and_architectures`, `test_simulate_ghost_lithography_reports_lost_edges`, `test_simulate_ghost_lithography_rejects_bad_parameters`, `test_simulate_ghost_lithography_names_an_enlarged_pixel`, `test_no_warnings_from_the_default_run` | the wrapper returns the native results for the same mask, grid and seed; presets, architectures, a ready writer, a commensurate grid; washed-out and lost edges reported in the notes; 12 cases of bad parameters; an error caused by a pixel that the commensurate grid enlarged says so | exact; 1e-9 |
| `test_electron_wavelength`, `test_transition_radiation_fixtures`, `test_transition_radiation_cherenkov_escape_and_validation` | the `physics.rs` fixtures through the bindings, re-derived: λ_e from CODATA constants, the closed form of a conductor, a Gauss–Legendre quadrature of the Ginzburg–Frank density; the guard for Cherenkov light that escapes | 1e-13 to 1e-8 |
| `test_stall_detector_sees_a_held_gil`, `test_compute_calls_release_the_gil` | `ghost_image`, `simulate_counted_exposure`, `HeraldedWriter.image` and `HeraldedWriter.expose` release the GIL: a Python thread stalls for less than half of the call | timing |
| `test_ghost_lithography_figure`, `test_ghost_lithography_figure_of_a_scanned_probe`, `test_ghost_lithography_figure_without_edges_or_counting` | in `test_viz.py`, `plot_ghost_lithography` in two themes: panel titles, contours, the Fano-factor and roughness annotations, the honesty line; a bucket detector and a washed-out image | — |

**CLI.** 19 tests in [`deep.rs`](../../crates/highuvlith-cli/src/commands/deep.rs) and the two example tests in [`examples.rs`](../../crates/highuvlith-cli/tests/examples.rs).

<!-- huv-table: fields -->

| Test | What it pins | Tolerance |
|---|---|---|
| `test_ghost_mode_parses_and_is_listed`, `test_ghost_key_groups_make_up_the_mode_keys`, `test_ghost_presets_are_the_core_writers`, `test_ghost_every_override_reaches_the_writer` | `[deep] mode = "ghost"` parses and is listed in every "expected one of" message; the mode reads `[mask]` and `[grid]` only; the key groups are exactly the mode's keys; each preset is the core's writer bit for bit; every override reaches the field it names and nothing else moves | exact |
| `test_ghost_membrane_overrides_rederive_the_correlations`, `test_ghost_measured_preset_keeps_its_widths`, `test_ghost_uncertainty_floors_are_enforced`, `test_ghost_architecture_needs_a_source_that_can_drive_it` | `membrane` re-derives Δx₋ = 0.2185·λ/NA and Δk₊ from the NA, the wavelength, the energy and the divergence, and an explicit width wins; `tu_wien_2026` keeps its widths (0.3213); the two floors and a single-mode source driving a ghost architecture surface the core's errors | 1e-12 |
| `test_ghost_key_rules_reject_unread_keys_with_reasons`, `test_ghost_resist_blur_below_the_pixel_is_rejected`, `test_ghost_address_blur_below_the_pixel_is_rejected` | every key that an architecture or a preset does not read is rejected with its reason; a resist blur below the configured or the commensurate pixel is an error naming both keys, and so is a counted architecture's address blur below the pixel (naming the keys it comes from) | — |
| `test_ghost_end_to_end_json`, `test_ghost_architectures_end_to_end` | the JSON fields and the core's design-point numbers on the example's mask (address blur, background ratio, budget, derived quantities, ℛ = 0.7226); a noise ratio of exactly 1 for a bucket detector and below 1 for the counted architectures; the sampled counted variance is below the Poisson one | 1e-9 |
| `test_ghost_non_finite_numbers_are_json_null`, `test_ghost_run_errors_name_the_mode`, `test_ghost_warnings`, `test_ghost_summary_number_format`, `test_ghost_wafer_time_absent_when_full_acceptance_overlaps` | NaN and ∞ are written as `null`; a derived quantity that does not exist is left out (the wafer time, when fully open gates would overlap); run errors, warnings for lost edges, the number format of the summary | — |
| `test_ghost_example_and_its_commented_lines`, `ghost`, `ghost_example_states_its_grade_and_its_header_numbers` | `examples/ghost.toml` runs; its header states the grade and "No such machine exists" and quotes the run's closed-form numbers to the digits shown (11 fA, 0.902 %, 138.4, …); every alternative and commented override line it lists is valid and holds the preset's value | digits shown |

</details>

<details markdown="1">
<summary>Changes</summary>

**Journal values.** The module was added on 2026-12-13 with its row of the capability matrix. The preprint of [1] reported Δx₋²·Δk₊² = 0.502 ± 0.047; the module stores the journal values (0.321 ± 0.027).

</details>

## References

1. A. Preimesberger, S. Bogdanov, I. C. Bicket, P. Rembold and P. Haslinger, "Experimental demonstration of electron–photon entanglement," *Nat. Phys.* (2026), published online 9 December 2026, doi:10.1038/s41567-026-03506-x; preprint "Experimental verification of electron-photon entanglement," arXiv:2504.13163 (2025) (earlier numbers).
2. S. Bogdanov et al., "Ghost imaging with free electron-photon pairs," *Phys. Rev. Research* **8**, 033120 (2026), doi:10.1103/hqdr-795h.
3. J.-W. Henke, H. Jeng, M. Sivis and C. Ropers, "Observation of quantum entanglement between free electrons and photons," *Nat. Phys.* (2026), published online 9 December 2026, doi:10.1038/s41567-026-03508-9.
4. A. Feist et al., "Cavity-mediated electron-photon pairs," *Science* **377**, 777–780 (2022), doi:10.1126/science.abo5037.
5. S. A. Koppell, J. W. Simonaitis, M. A. R. Krielaart, W. P. Putnam, K. K. Berggren and P. D. Keathley, "Analysis and applications of a heralded electron source," *New J. Phys.* **27**, 023012 (2025), doi:10.1088/1367-2630/ada8d0.
6. R. Haindl, A. Feist, T. Domröse, M. Möller, J. H. Gaida, S. V. Yalunin and C. Ropers, "Coulomb-correlated electron number states in a transmission electron microscope beam," *Nat. Phys.* **19**, 1410–1417 (2023), doi:10.1038/s41567-023-02067-7.
7. S. Mancini, V. Giovannetti, D. Vitali and P. Tombesi, "Entangling macroscopic oscillators exploiting radiation pressure," *Phys. Rev. Lett.* **88**, 120401 (2002), doi:10.1103/PhysRevLett.88.120401.
8. M. D. Reid et al., "Colloquium: The Einstein-Podolsky-Rosen paradox: From concepts to applications," *Rev. Mod. Phys.* **81**, 1727–1751 (2009), doi:10.1103/RevModPhys.81.1727.
9. R. S. Bennink, S. J. Bentley, R. W. Boyd and J. C. Howell, "Quantum and classical coincidence imaging," *Phys. Rev. Lett.* **92**, 033601 (2004), doi:10.1103/PhysRevLett.92.033601.
10. R. S. Bennink, S. J. Bentley and R. W. Boyd, "'Two-photon' coincidence imaging with a classical source," *Phys. Rev. Lett.* **89**, 113601 (2002), doi:10.1103/PhysRevLett.89.113601.
11. J. Schneeloch and J. C. Howell, "Introduction to the transverse spatial correlations in spontaneous parametric down-conversion through the biphoton birth zone," *J. Opt.* **18**, 053501 (2016), doi:10.1088/2040-8978/18/5/053501.
12. C. K. Law and J. H. Eberly, "Analysis and interpretation of high transverse entanglement in optical parametric down conversion," *Phys. Rev. Lett.* **92**, 127903 (2004), doi:10.1103/PhysRevLett.92.127903.
13. D. V. Karlovets and A. P. Potylitsyn, "Diffraction radiation from a finite-conductivity screen," *JETP Lett.* **90**, 326–331 (2009), doi:10.1134/S0021364009170032: Eq. (14), the Ginzburg–Frank formula; forward radiation by β → −β.
14. V. L. Ginzburg, "Radiation by uniformly moving sources (Vavilov–Cherenkov effect, transition radiation, and other phenomena)," *Phys. Usp.* **39**, 973–982 (1996), doi:10.1070/PU1996v039n10ABEH000171: Eq. (19), the ideal mirror.
15. A. Preimesberger, D. Hornof, T. Dorfner, T. Schachinger, M. Hrtoň, A. Konečná and P. Haslinger, "Exploring single-photon recoil on free electrons," *Phys. Rev. Lett.* **134**, 096901 (2025), doi:10.1103/PhysRevLett.134.096901.
16. P. Rembold et al., "State-agnostic approach to certifying electron–photon entanglement in electron microscopy," *Quantum Sci. Technol.* **10**, 045003 (2025), doi:10.1088/2058-9565/adf004.
17. V. R. Manfrinato, L. Zhang, D. Su, H. Duan, R. G. Hobbs, E. A. Stach and K. K. Berggren, "Resolution limits of electron-beam lithography toward the atomic scale," *Nano Lett.* **13**, 1555–1558 (2013), doi:10.1021/nl304715p.
18. P. Kruit and S. Steenbrink, "Local critical dimension variation from shot-noise related line edge roughness," *J. Vac. Sci. Technol. B* **23**, 3033–3036 (2005), doi:10.1116/1.2127941.
19. I. Esmaeil Zadeh et al., "Single-photon detectors combining high efficiency, high detection rates, and ultra-high timing resolution," *APL Photonics* **2**, 111301 (2017), doi:10.1063/1.5000001.
20. R. J. Moerland, I. G. C. Weppelman, M. W. H. Garming, P. Kruit and J. P. Hoogenboom, "Time-resolved cathodoluminescence microscopy with sub-nanosecond beam blanking for direct evaluation of the local density of states," *Opt. Express* **24**, 24760 (2016), doi:10.1364/OE.24.024760.
21. W. Verhoeven, J. F. M. van Rens, E. R. Kieft, P. H. A. Mutsaers and O. J. Luiten, "High quality ultrafast transmission electron microscopy using resonant microwave cavities," *Ultramicroscopy* **188**, 85–89 (2018), doi:10.1016/j.ultramic.2018.03.012.
22. I. M. Frank, "Transition radiation and optical properties of matter," *Sov. Phys. Usp.* **8**, 729–742 (1966), doi:10.1070/PU1966v008n05ABEH003034: the photon-number form, and the coherence of the two faces of a thin film.
23. T. Malis, S. C. Cheng and R. F. Egerton, "EELS log-ratio technique for specimen-thickness measurement in the TEM," *J. Electron Microsc. Tech.* **8**, 193–200 (1988), doi:10.1002/jemt.1060080206: the parameterization λ = 106·F·(E₀/E_m)/ln(2βE₀/E_m) of the total inelastic mean free path (E₀ in keV, β in mrad, E_m = 7.6·Z^0.36 eV), measured in 11 materials and stated to ±20 % for most inorganic specimens.
24. T. B. Pittman, Y. H. Shih, D. V. Strekalov and A. V. Sergienko, "Optical imaging by means of two-photon quantum entanglement," *Phys. Rev. A* **52**, R3429 (1995), doi:10.1103/PhysRevA.52.R3429.
25. C. Lopez, A. Trimeche, D. Comparat and Y. J. Picard, "Real-time trajectory control of deterministically produced ions," *Phys. Rev. Applied* **11**, 064049 (2019), doi:10.1103/PhysRevApplied.11.064049.
26. D. Ceddia and D. M. Paganin, "Ghost projection," *Phys. Rev. A* **105**, 013512 (2022), doi:10.1103/PhysRevA.105.013512.
27. C. Klein and E. Platzgummer, "MBMW-101: world's 1st high-throughput multi-beam mask writer," *Proc. SPIE* **9985**, 998505 (2016), doi:10.1117/12.2243638.

**Where next:** ← [Talbot lithography](talbot.md) · [Optimization & research](../research-modules.md) → · Related: [Quantum and exotic lithography](../future/quantum-and-exotic.md#heralded-electrons-and-ghost-images) · [Entangled photons](../sources/entangled-photon.md) · [The stochastic frontier](../future/stochastic-frontier.md) · [Alternatives to projection](../future/alternative-patterning.md) · [Configuration](../configuration.md#mode-ghost)
