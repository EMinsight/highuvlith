---
description: "Quantum (NOON-state) lithography, the entangled two-photon absorption controversy, entangled electron–photon pairs and exotic compact EUV/X-ray sources: what has actually been demonstrated, the flux and current arithmetic that rules them out for manufacturing, and exactly what highuvlith's theoretical models compute."
---

# Quantum and exotic lithography

<p class="huv-lead">Four proposals would change the physics of exposure itself: entangled photons that write finer than the diffraction limit, entangled two-photon absorption that works at low flux, photons that announce each electron of an electron-beam writer, and EUV or X-ray light from free electrons or table-top lasers. All are real physics; none has written a pattern into a resist or come within a factor of ten thousand of a production source, and the simulator's models put numbers on those gaps.</p>

**Verdict (September 2026; electron–photon rows December 2026, marked †):** nothing has been written into a resist, by entangled light or by the entangled electron–photon pairs that have so far only imaged a mask in an electron microscope; the entangled two-photon cross-section is disputed by four orders of magnitude or more; and every exotic compact source sits 10⁴ to 10¹¹ below production power.

<figure markdown="span">

<picture><source media="(max-width: 600px)" srcset="../assets/images/diagrams/spectrum-strip-ribbon-future-narrow-light.svg"><img class="huv-no-zoom" src="../assets/images/diagrams/spectrum-strip-ribbon-future-light.svg#gh-light-mode-only" alt="The spectrum strip from 500 to 0.05 nm with the EUV → X-ray span highlighted and labelled 'You are here'; the other lines, optics and era pills are faded."></picture>
<picture><source media="(max-width: 600px)" srcset="../assets/images/diagrams/spectrum-strip-ribbon-future-narrow-dark.svg"><img class="huv-no-zoom" src="../assets/images/diagrams/spectrum-strip-ribbon-future-dark.svg#gh-dark-mode-only" alt="The spectrum strip from 500 to 0.05 nm with the EUV → X-ray span highlighted and labelled 'You are here'; the other lines, optics and era pills are faded."></picture>

<figcaption><strong>You are here on the axis of light.</strong> The chapter's wavelengths and eras at full strength, the rest faded; years are first tool models in litho_tools.csv; the log axis is expanded above 100 nm. <em>Data chart from litho_tools.csv; no model badge.</em></figcaption>
</figure>

**Five limits:** [k₁ ≥ 0.25](index.md#diffraction-and-the-resolution-floor) · [photons ∝ λ³/NA²](index.md#photons-and-shot-noise) · [Z-factor](index.md#resolution-roughness-and-dose) · [electron blur](index.md#electron-blur) · [throughput](index.md#throughput-and-cost)

**Everything on this page is at least one of: not demonstrated as lithography, disputed in the literature, or many orders of magnitude short of production needs — the readiness labels and the 🧪 Theoretical grades are deliberate. Where a number is a simulator preset rather than a measurement, the text says so.**

!!! note "Presets are not measurements"
    highuvlith's models of these ideas carry the 🧪 Theoretical grade unless a section
    says otherwise. Where a number is a simulator preset rather than a measurement, the
    text says so.

## Readiness at a glance

<!-- huv-table: stack -->
| Technology | Readiness (Sep 2026; † Dec 2026) | highuvlith model |
|---|---|---|
| NOON-state (entangled-photon) interferometric lithography | **Speculative** (λ/N fringes seen only in coincidence counts, never in a resist) | 🧪 [quantum module](../research-modules.md) and [entangled-photon source](../sources/entangled-photon.md): classical Iᴺ sharpening plus the ideal NOON (λ/N) model |
| Classical multiphoton sub-Rayleigh recording (phase-shifted gratings) | **Demonstrated** (2× beyond the Rayleigh limit in PMMA, 2006) | partly: 🧪 `n_photon_absorption_image` applies the same Iᴺ nonlinearity; the multi-exposure scheme is not modelled |
| Entangled two-photon absorption (ETPA) as an exposure mechanism | **Speculative** (cross-section disputed by four orders of magnitude or more) | 🧪 [entangled-photon source](../sources/entangled-photon.md): exposure time for the claimed and the bounded cross-sections |
| Entangled electron–photon pairs and ghost imaging in an electron microscope † | **Demonstrated** (as imaging: ghost images since 2025, entanglement published December 2026; nothing written) | 🧪 [heralded ghost lithography](../processes/ghost-lithography.md): the published correlations and count rates |
| Heralded (counted) electron-beam writing † | **Proposed** (model analysis, 2025; no experiment) | 🧪 [heralded ghost lithography](../processes/ghost-lithography.md): the counting statistics of a gated quota |
| Ghost writing with electron–photon pairs † | **Speculative** (this project's extrapolation; no published proposal found) | 🧪 [heralded ghost lithography](../processes/ghost-lithography.md): the ghost image and the current it costs |
| Free-electron nanophotonic sources (Smith–Purcell, van der Waals X-rays) | **Demonstrated** as emitters (Smith–Purcell down to 230 nm; keV X-rays); nothing at 13.5 nm with useful power | 🧪 [Smith–Purcell source](../sources/smith-purcell.md) |
| Table-top soft-X-ray lasers (46.9 nm down to 6.85 nm) | **Demonstrated**, including interference and Talbot printing | ✅ [soft-X-ray laser source](../sources/soft-xray-laser.md) (🔶 assumed splits, no gain) |
| High-harmonic generation (HHG) at 13.5 nm | **Demonstrated** as an interference-exposure source in the laboratory; table-top systems in actinic metrology | ✅ [HHG source](../sources/hhg.md) (🔶 harmonic intensities) |

Rung words follow the [readiness ladder](index.md#readiness-ladder); chips are the simulator's grades from the [capability matrix](../capability-matrix.md). They grade the *simulator's model*, not the technology.

<details markdown="1">
<summary>Why these rungs</summary>

| Technology | Evidence for the rung |
|---|---|
| NOON-state lithography | two-, four- and five-photon fringes detected by coincidence or centroid measurement [2–6]; no sub-Rayleigh pattern written by entangled photons found [11, 12] |
| Classical multiphoton recording | a two-fold gain over the Rayleigh limit in PMMA with classical light and an N-photon absorber [9] |
| ETPA as exposure | early claims of σ<sub>E</sub> ≈ 10⁻¹⁷ cm² [17]; independent bounds four to five orders lower and several signals traced to artifacts [24–31]; positive reports continue [23] |
| Electron–photon pairs and ghost imaging | position–momentum entanglement and ghost images of a grating at 200 keV [51]; path–polarization entanglement at 80 keV [52]; a two-dimensional ghost image [53] |
| Heralded electron-beam writing | a model of a heralded source with a multi-pass exposure [61]; counted electrons named as an outlook for lithography [62]; no exposure reported |
| Ghost writing with pairs | no proposal found in the literature searched (arXiv abstracts, December 2026); the nearest ideas are the heralding of shaped electron states through a spatial filter in the photon arm, named as an outlook in [51], classical ghost projection [64] and heralded ion beams [63] |
| Free-electron nanophotonic sources | Smith–Purcell emission down to 230 nm [37]; water-window X-rays from van der Waals crystals [38, 39] |
| Table-top soft-X-ray lasers | discharge-pumped lasing since 1994 [41]; 6.85 nm gain-saturated [45]; Talbot printing with a 18.9 nm laser [44] |
| HHG at 13.5 nm | 0.4–1 µW measured at 92 eV [46, 47]; sub-22 nm pitches printed by interference at imec's AttoLab [35 on the alternatives page] |

</details>

## Quantum lithography: the NOON-state proposal

### The idea

Classical interferometric lithography writes fringes by overlapping two coherent beams.
Two plane waves meeting at half-angle θ produce an intensity pattern

```math
I(x) \propto 1 + \cos\varphi(x), \qquad \varphi(x) = 2kx\sin\theta, \qquad
\Lambda = \frac{\lambda}{2\sin\theta} \;\ge\; \frac{\lambda}{2}.
```

In 2000, Boto and co-workers showed that this limit is not absolute. They considered
N photons shared between the two arms in a *NOON state*:

```math
\lvert\psi\rangle = \frac{\lvert N,0\rangle + \lvert 0,N\rangle}{\sqrt 2}.
```

All N photons are in arm *a* or all are in arm *b*. The N-photon amplitude then picks up
the phase Nφ where one photon picks up φ. The rate at which an **N-photon absorber**
records the pattern is

```math
P_N(x) \propto 1 + \cos\big(N\varphi(x)\big), \qquad \Lambda_N = \frac{\Lambda}{N}.
```

The fringe period shrinks by N without shortening the wavelength. Boto et al. put it in
lithographic terms: features of size λ/(2N) instead of λ/2, and N² more elements per chip
area. They also suggested that N = 2 "can be achieved easily" with photon pairs from
spontaneous parametric down-conversion (SPDC) [1]. For a 157.63 nm F₂ system this would
mean printing as if at ~79 nm, through the same optics.

### Sharper is not finer

Any N-photon absorber sharpens a classical fringe. Its response goes as Iᴺ, which makes
the bright lines narrower and the dark gaps wider. **But Iᴺ keeps the classical period.**
Raising 1 + cos φ to the N-th power adds harmonics up to Nφ, but the fundamental at φ
always remains, so the pattern still repeats every Λ. Only the NOON state removes the
lower harmonics and leaves 1 + cos Nφ. Agarwal, Chan, Boyd, Cable and Dowling made the
same point for bright light from a high-gain optical parametric amplifier recorded by an
N-photon absorber. Contrast and the sharpness of the fringe maxima grow with N, but "the
density of fringes and thus the limiting resolution does not increase with N" [10].

<figure markdown="span">

![Three curves over two classical fringe periods: the one-photon classical fringe (raised cosine, period one), the classical two-photon exposure I squared with the same period but narrower peaks, and the ideal N = 2 NOON pattern whose period is halved.](../assets/images/future/noon-fringes-light.svg#gh-light-mode-only)
![Three curves over two classical fringe periods: the one-photon classical fringe (raised cosine, period one), the classical two-photon exposure I squared with the same period but narrower peaks, and the ideal N = 2 NOON pattern whose period is halved.](../assets/images/future/noon-fringes-dark.svg#gh-dark-mode-only)

<figcaption><strong>Sharper is not finer.</strong> Classical one-photon exposure I = (1 + cos φ)/2, classical two-photon exposure I² (exactly what quantum_aerial_image returns for N = 2 and fidelity 1: narrower lines at the classical period) and the ideal N = 2 NOON pattern (1 + cos 2φ)/2, which alone halves the period; all three are closed forms. <em>Model: Quantum lithography (N-photon / N00N) 🧪 (closed forms drawn here, not the engine).</em></figcaption>
</figure>

<details markdown="1">
<summary>Data behind the figure</summary>

Values at five positions across half a classical period (x in units of Λ):

| x / Λ | I = (1 + cos φ)/2 | I² | NOON, N = 2: (1 + cos 2φ)/2 |
|---|---|---|---|
| 0 | 1.000 | 1.000 | 1.000 |
| 0.125 | 0.854 | 0.729 | 0.500 |
| 0.25 | 0.500 | 0.250 | 0.000 |
| 0.375 | 0.146 | 0.021 | 0.500 |
| 0.5 | 0.000 | 0.000 | 1.000 |

</details>

<details markdown="1">
<summary>What highuvlith actually computes</summary>

The [quantum module](../research-modules.md) (`quantum.rs`, 🧪) keeps the two curves
apart.

- **Classical N-photon absorption**, $E = I^N$ of a *classical* aerial image
  (`n_photon_absorption_image`). This is the orange curve above: sharper, at the
  classical period. The older `quantum_aerial_image` call returns exactly this for
  any fidelity F.
- **The ideal NOON pattern.** `TwoBeamNPhoton` gives the green curve in closed form,
  period Λ/N. For general masks, `noon_ideal_image` images the same system at λ/N
  with the same NA and pupil fill. This is Boto et al.'s ideal limit, and it presumes
  that the entangled states can be prepared for the pattern.

The fidelity F is the share of the exposure from the ideal NOON component. The rest is
classical N-photon absorption of the same light, not linear absorption:

```math
E = F\,I_{\lambda/N} + (1 - F)\,I_\lambda^{\,N} \quad \text{(general masks)}
```

The flux budget comes from the entangled-photon source's constants. These are the
entangled-regime ceiling of about 10¹³ photons/s and the ETPA cross-section bounds.
For N = 2, exposure takes at least 4.5 × 10¹⁰ times longer than a classical
30 mJ/cm² exposure at production wafer power. The
[entangled-photon source](../sources/entangled-photon.md) feeds the imaging pipeline
its *physical* wavelength, and nothing quantum happens unless you call the quantum
module explicitly. Read the λ/N images as the theoretical NOON claim, not a
prediction of what any resist would record.

</details>

### What has actually been demonstrated

The quantum-optics experiments are real, careful and elegant. Every one of them detected
the fringes with photon counters:

- **2001, two-photon diffraction.** D'Angelo, Chekhova and Shih sent entangled SPDC pairs
  through a double slit. The two-photon diffraction pattern beat the classical diffraction
  limit by a factor of two, recorded by joint (coincidence) detection [2].
- **2007, four-photon phase super-resolution.** Nagata et al. used four-photon entangled
  states to beat the standard quantum limit in interferometric phase measurement. This is
  metrology, not patterning [3].
- **2007, sub-diffraction fringes.** Kawabe et al. produced a two-photon NOON fringe at
  λ = 702.2 nm. Measured with a near-field optical probe and two-photon detection, its
  period was 328.2 nm, below the 351 nm (λ/2) diffraction limit [4].
- **2010, N = 5.** Afek, Ambar and Silberberg made "high-NOON" states with up to five
  photons by mixing quantum and classical light [5].
- **2014, scalable detection.** Rozema et al. recorded spatial super-resolution fringes with
  N = 2, 3 and 4 NOON states. They used an "optical centroid measurement" that avoids the
  loss of detection efficiency that grows exponentially with N in earlier methods. They
  also showed that classical super-resolution fringes lose visibility exponentially with
  N, while the NOON fringes keep theirs [6].

The only sub-Rayleigh fringes *written into a material* used **classical** light.
Bentley and Boyd proposed recording several phase-shifted exposures in an N-photon
absorber [7], and Hemmer et al. proposed another classical-light route [8]. In 2006,
Chang, Shin, O'Sullivan-Hale and Boyd implemented the phase-shifted-grating method in
PMMA, which absorbs multiphotonically when exposed with visible light. They achieved a
two-fold resolution gain over the λ/2 Rayleigh limit [9]. We found no report of a
sub-Rayleigh pattern written into a material by entangled photons, and the field's own
status reviews make instructive reading [11, 12].

## The flux problem

### What a scanner puts on the wafer

A production EUV scanner is a photon firehose. ASML specifies the NXE:3400C at
≥ 170 wafers per hour at 20 mJ/cm² [13]. Treating the whole 300 mm wafer
(π × 15² ≈ 707 cm²) as exposed gives an upper-end estimate (derived, not a vendor figure):

```math
P_{\text{wafer}} \approx \frac{170 \times 707\ \text{cm}^2 \times 20\ \text{mJ/cm}^2}{3600\ \text{s}}
\approx 0.67\ \text{W}.
```

At 13.5 nm, where a photon carries 91.84 eV, that is about 4.5 × 10¹⁶ photons per second.
At 157.63 nm (7.87 eV) the same power is 5.3 × 10¹⁷ photons per second. The photon
arithmetic behind these numbers is worked through in
[lithography arithmetic](../nodes/litho-math.md).

### How much entangled light can exist

The quantum advantage belongs to **isolated** photon pairs. Once pairs overlap in time
within the same optical mode, down-converted light behaves like a bright, classical-like
squeezed field. N-photon absorption then scales with the square of the flux, as it does for
ordinary light. Agarwal et al. found the two-photon excitation rate is linear in intensity
"only for output beams so weak that they contain fewer than one photon per mode" [10].
Engineering broadband sources pushes this ceiling up, because a wider bandwidth means more
modes per second. Dayan et al. generated an "ultrahigh flux" of broadband entangled pairs
that drove visible sum-frequency generation while keeping the linear intensity dependence
[15]. Szoke et al. designed octave-spanning sources that reach near-µW flux while
respecting the single-photon-per-mode limit [16]. A 2026 paper sums up the state of the
art: ETPA enhancement "has thus far been realized only at low photon rates, typically
ranging from 10⁷ (on the pW level) to 10¹³ (on the µW level) photons/s" [23].

Against the ~10¹³ photons/s ceiling, the scanner's photon rate is about 4,500 times
higher at 13.5 nm and about 50,000 times higher at 157 nm. In optical power the gap is
five to six orders of magnitude, because those µW beams are made of visible or
near-infrared photons. And all of this assumes the entangled light exists at a
lithographic wavelength. SPDC splits a pump photon of wavelength λ/2
into two photons at λ, so 157 nm pairs need a 79 nm pump and a nonlinear crystal that is
transparent there. Lithium fluoride, the standard vacuum-ultraviolet window material, is
specified to transmit only from about 120 nm [14].

<!-- huv-table: stack -->
| Step | What it needs | What stands in the way |
|---|---|---|
| Pump at λ/2 | 79 nm for 157 nm pairs | no suitable crystal known; LiF windows are specified only from ~120 nm |
| Down-conversion | entangled pairs at λ | pairs stay "entangled" only below ~1 photon per mode: ≲ µW, against ~0.7 W needed on the wafer |
| NOON-state preparation | all N photons in one arm or the other | detection efficiency fell exponentially with N in most schemes |
| Interferometric exposure | the N-photon phase Nφ | — |
| N-photon resist | records 1 + cos Nφ | no such resist; the ETPA cross-section is disputed |

**Quantum lithography swaps a diffraction limit for a flux limit, and each exposure event consumes N photons, so stochastic effects get worse, not better.**

!!! warning "Myth: quantum lithography beats the diffraction limit for free"
    It swaps a diffraction limit for a flux limit. The resolution gain N arrives only if
    every photon arrives in an N-photon bundle, and bundles are exactly what cannot be
    made bright. Each exposure event would also consume N photons, so a given photon dose
    yields N times fewer events to average over. Stochastic effects get *worse*, not better
    (see [the stochastic frontier](stochastic-frontier.md)).

## Entangled two-photon absorption: the cross-section controversy

Even with the flux ceiling, one version of the idea would matter: a resist that absorbed
**entangled pairs** efficiently at low flux would combine two-photon confinement with a
dose that scales linearly with exposure time. The absorption rate per molecule is usually
written as

```math
R = \sigma_E\,\phi \;+\; \delta\,\phi^2 ,
```

where φ is the photon-pair flux density (cm⁻² s⁻¹), δ the classical two-photon
cross-section (cm⁴ s; 1 GM = 10⁻⁵⁰ cm⁴ s), and σ_E the *entangled* two-photon absorption
(ETPA) cross-section (cm²). The linear term wins below a crossover flux σ_E/δ. The value of
σ_E decides everything, and it is disputed.

Early experiments reported large values. Lee and Goodson measured σ_E ≈ 10⁻¹⁷ cm² at
800 nm in a porphyrin dendrimer and contrasted it with a classical δ of about
10⁻⁴⁸ cm⁴ s [17]. Later work reported entangled two-photon fluorescence microscopy at
excitation levels six orders of magnitude below classical two-photon imaging [18], and
linear ETPA signals in Rhodamine 6G [19, 20]. Since 2020 several independent groups have
tried to reproduce such signals under controlled conditions:

| Year | Study | System / method | Reported result | Reading |
|---|---|---|---|---|
| 2006 | Lee & Goodson [17] | Porphyrin dendrimer, 800 nm | σ_E ≈ 10⁻¹⁷ cm² | Claim |
| 2020 | Varnavski & Goodson [18] | Entangled two-photon fluorescence microscopy | Images at excitation six orders of magnitude below classical two-photon imaging | Claim |
| 2021 | Tabakaev et al. [19] | Rhodamine 6G, fluorescence | Linear rate against pair flux; first concentration-dependent σ_E estimates | Claim |
| 2022 | Tabakaev et al. [20] | Rhodamine 6G, beam-waist (Z-scan) dependence | ETPA shares the beam-waist dependence of classical two-photon absorption | Claim |
| 2021 | Landes et al. [24] | Rhodamine 6G against sum-frequency generation, isolated pairs | Upper bound on the enhancement "well below previously reported values" | Bound |
| 2021 | Parzuchowski et al. [25] | Six fluorophores, fluorescence | Upper bounds up to four orders of magnitude below the smallest published σ_E; four and five orders below prior values for Rhodamine 6G and 9R-S | Bound |
| 2022 | Mikhaylov et al. [26] | Rhodamine 6G, LDS798 at 1060 nm | Hot-band (one-photon) absorption gives a linear signal that mimics ETPA and can overestimate the advantage by orders of magnitude | Artifact |
| 2022 | Corona-Aquino et al. [27] | Rhodamine B, ZnTPP, transmission | Reproduced earlier signals, but they persist at delays far beyond the pair correlation time: linear losses, not ETPA | Artifact |
| 2022 | Hickam et al. [28] | Rhodamine 6G, full state characterization | Any entangled interaction is no larger than classical single-photon scattering, which can explain the spread of reported values | Artifact |
| 2024 | He et al. [29] | Indocyanine green (resonance-enhanced) | No signal; upper bound 6 × 10⁻²³ cm² per molecule | Bound |
| 2024 | Triana-Arango et al. [30] | Rhodamine B, transmission with Hong–Ou–Mandel analysis | Linear optical losses corrupt or emulate transmission-based ETPA signals | Artifact |
| 2024 | Landes, Smith & Raymer [31] | Close replication of the 2022 experiment [20] | In the low-gain (isolated-pair) regime, fluorescence was below the detection threshold | Null |
| 2025 | Parzuchowski et al. [32] | Liquid-core fibre waveguide | No evidence of ETPA; bound consistent with the recent reports | Null |
| 2026 | Kasamatsu, Hisamatsu & Toida [23] | Fluorescence at µW and mW pump power, high-gain down-conversion | Increased absorption rate with a linear rate–power relation in both ranges | Claim |
| 2026 | Pollmann et al. [33] | Method paper | A single sensitivity figure (in GM) that says whether a given setup could detect ETPA at all | Method |
| 2026 | Hedse et al. [34] (preprint) | Rhodamine 6G, Franson interferometry | Model-derived effective σ_E ≈ 2.1 × 10⁻²¹ cm², but systematics prevent a definitive assignment; presented as a bound | Open |

On the theory side, Raymer and co-workers argue that the enhancement is "tightly bounded by
the physics of photonic entanglement and nonlinear response" [21], and their tutorial
lays out the regimes [22]. Parzuchowski et al. summarize the consequence: with the smaller
cross-sections, "the linear scaling dominates at photon fluxes so low that it is extremely
difficult or impossible to measure" with conventional free-space techniques [32]. As of
September 2026 the dispute was still open, because positive reports continue [23]. But for
the same dyes the independent bounds sit four to five orders of magnitude below the early
claims [25]. The controlled replications and bound-setting studies in the table either
found no ETPA signal at isolated-pair fluxes or traced the signal to linear losses,
scattering or hot-band absorption.

### Exposure time

For lithography the arithmetic is decisive either way. The entangled-photon source in
highuvlith turns its pair rate into the time needed to clear a resist,
t = p_clear / (σ_E φ), with an *assumed* 10 % of molecules that must react. It reports the
result for the disputed range of σ_E (defaults: N = 2, 10⁶ pairs per second, 1 cm²):

| σ_E scenario (simulator constant) | Clearing fluence | Time to clear 1 cm² at 10⁶ pairs/s |
|---|---|---|
| Largest early claim, 10⁻¹⁷ cm² | 10¹⁶ pairs/cm² | 10¹⁰ s, about 320 years |
| Smallest early claim, 10⁻²¹ cm² | 10²⁰ pairs/cm² | 10¹⁴ s, about 3 million years |
| Loosest independent bound, 10⁻²³ cm² (default) | ≥ 10²² pairs/cm² | ≥ 10¹⁶ s, about 300 million years |
| Tightest independent bound, 10⁻²⁵ cm² | ≥ 10²⁴ pairs/cm² | ≥ 10¹⁸ s, longer than the age of the Universe (≈ 4.4 × 10¹⁷ s [35]) |

The times scale inversely with pair rate. Even at the entangled-regime ceiling of about
5 × 10¹² pairs per second, the default bound scenario needs roughly 2 × 10⁹ s (about
60 years) per square centimetre (derived). A 300 mm wafer is about 700 cm².

<figure markdown="span">

![Log-time bars for clearing 1 cm² with entangled pairs under four cross-section scenarios at 10⁶ and 10⁹ pairs/s: 320 years for the largest disputed claim, at least 10¹⁶ s for the independent bound and beyond the age of the Universe for the tightest, against 45 ms classically.](../assets/images/sim/sources-noon-exposure-ladder-light.png#gh-light-mode-only)
![Log-time bars for clearing 1 cm² with entangled pairs under four cross-section scenarios at 10⁶ and 10⁹ pairs/s: 320 years for the largest disputed claim, at least 10¹⁶ s for the independent bound and beyond the age of the Universe for the tightest, against 45 ms classically.](../assets/images/sim/sources-noon-exposure-ladder-dark.png#gh-dark-mode-only)

<figcaption><strong>Exposure time from the pair rate: years at best, longer than the Universe at the bounds.</strong> <code>entangled_noon(pair_rate_hz=…).derived_quantities()</code> gives the time to clear 1 cm² with an assumed 10 % of molecules reacting; bound scenarios use independent <i>upper</i> bounds on the cross-section, so their bars are lower bounds on time, and hollow bars rest on disputed claims. Dashed: 30 mJ/cm² at the derived 0.67 W wafer power. <em>Model: Entangled-photon (NOON) source 🧪.</em></figcaption>
</figure>

## Heralded electrons and ghost images

### What was demonstrated in December 2026

A fast electron that crosses a thin membrane sometimes leaves one photon behind, and the
two are correlated. On 9 December 2026 two groups reported in *Nature Physics* that such
pairs are entangled: in Vienna in position and momentum, shown through ghost images of a
mask, and in Göttingen in path and polarization. **Neither proposes lithography, and neither
wrote anything: in Vienna the photon met the mask and the electron was imaged.**

<details markdown="1">
<summary>The two experiments, and what came before them</summary>

The photon is transition radiation, emitted when a charge passes from one medium into
another. Energy and
transverse momentum are conserved, so the photon and the electron that made it are
correlated. Electron microscopists had already counted such pairs. In 2022 Feist et al.
detected them at a silicon-nitride microresonator, with a detected photon for
4.6 × 10⁻⁵ of the 120 keV electrons that passed the structure and an intrinsic generation
probability of about 2.5 % [55]; in a photonic waveguide, electrons have since heralded
non-classical light [56]. In 2025 Preimesberger et al. resolved the recoil of single photons
on 200 keV electrons [54].

- **Vienna: position and momentum** [51]. Preimesberger and co-workers sent a 200 keV beam
  of about 10 pA, about 23 µm wide, through a 50 nm silicon membrane. They collected the
  transition radiation at 550 ± 20 nm within a numerical aperture of 0.17 and passed it
  through a grating mask to a detector with no spatial resolution; a camera recorded the
  electrons. Among the electrons that arrived within ±25 ns of a photon they found the
  image of the mask — a *ghost image*, formed by particles that never met it — first with
  both arms imaging the membrane (positions) and then with both in the far field
  (momenta). The widths of the two images bound the pair correlations: the rms spread of
  the difference of the two positions, Δx₋ = Δ(x_e − x_γ) ≤ 1.164 ± 0.044 µm, and of the
  sum of the two transverse wavenumbers, Δk₊ = Δ(k_e + k_γ) ≤ 0.487 ± 0.009 µm⁻¹. Their product,
  Δx₋²·Δk₊² ≤ 0.321 ± 0.027, lies below the value 1 that every separable state must
  reach, by more than 24 standard deviations. Each image holds about 10⁵ coincidences,
  collected at about 7 per second for more than four hours. (The April 2025 preprint
  reported 0.502 ± 0.047; the numbers here are those of the journal article.)
- **Göttingen: path and polarization** [52]. Henke and co-workers split an 80 keV beam
  into two probes about 510 nm apart and let them strike a metal-coated glass prism at
  the tip of an optical fibre, where each probe's transition radiation has its own
  polarization. State tomography of the path–polarization pair gave a Bell-state
  fidelity of 0.543(0.008) and violated the Peres–Horodecki separability criterion by
  more than seven standard deviations, at about 1.5 × 10⁻⁶ guided photons per electron.

Both papers name the imaging and metrology of dose-sensitive specimens among the prospects.
The Vienna group's ghost-imaging paper shows a two-dimensional image of a cat-shaped mask
and, with a grating target, a resolution of 2.03 ± 0.06 µm full width at half maximum [53]. A 2025 roadmap of the field lists heralded
single-electron sources and electron–photon ghost imaging among its prospects, for imaging and
spectroscopy [66].

</details>

<figure markdown="span">

![Three electron columns: a beam crosses an emitter; the photon born there reaches a detector whose click opens a gate for the partner electron, which passes an energy filter and a lens to the resist. Photon arms: mask and bucket detector; camera and quota; chip and fibre. Gate, filter, lens: assumed.](../assets/images/diagrams/ghost-writer-schemes-light.svg#gh-light-mode-only)
![Three electron columns: a beam crosses an emitter; the photon born there reaches a detector whose click opens a gate for the partner electron, which passes an energy filter and a lens to the resist. Photon arms: mask and bucket detector; camera and quota; chip and fibre. Gate, filter, lens: assumed.](../assets/images/diagrams/ghost-writer-schemes-dark.svg#gh-dark-mode-only)

<figcaption><strong>Three photon arms, three ways a heralded electron could write.</strong> A fast electron that crosses a thin membrane sometimes leaves one photon behind; the experiments only detected such pairs in coincidence and imaged with them, but here the detected photon (the herald) opens a gate for its partner electron on its way to the resist. (a) Behind an optical mask and a detector without spatial resolution, the gated electrons would print a demagnified image of a mask they never touch, at a Poisson dose; (b) a camera in the photon arm (the experiment's camera recorded the electrons) locates each electron, and a quota per address pixel counts the dose, without a mask; (c) a photonic-chip source heralds through a fibre and a scanned, counted probe writes the pattern. <em>Schematic, not to scale; dashed parts are assumed and no such writer exists.</em></figcaption>
</figure>

### Why writing with them is an extrapolation

Electron-beam lithography does not need help with resolution; its limits are throughput and,
at low doses, the shot noise of the electrons themselves. A photon that announces its electron
offers a count: a writer could open a gate for each heralded electron and stop each address
after a quota. A heralded electron source for lithography has been analysed and counted
electrons named as an outlook [61, 62], but we found no published proposal to write with
electron–photon pairs, and nothing has been written with them. The three writers of
highuvlith's [heralded ghost lithography](../processes/ghost-lithography.md) module (a mask in
the photon arm, a camera with a quota per pixel, or a scanned probe from a single-mode source)
are this project's extrapolation, at assumed design points. Entanglement is certified, not
exploited: a near-field ghost image needs only the position correlation. The module treats each
electron as one counted quantum in a Gaussian blur, with no scattering, secondary electrons or
resist chemistry, and does not model far-field ghost patterning; its Poisson roughness is a floor
and its counted-to-Poisson ratio a best case.

The pairs are rare, so the count is paid for in current. At the assumed design points a
1 nA beam delivers 6.5 pA to 11 fA to the resist, a factor of 1.5 × 10² to 9 × 10⁴; with the
pair sources as published the factor is 3.8 × 10⁴ to 4.5 × 10⁶. What it buys is a best case
for primary counting, worth 1.4 to 1.6 times the dose, and about 1.05 times once the energy
each electron deposits scatters (CV² = 5). The [process page](../processes/ghost-lithography.md) works through the source,
the gate, the counting statistics, the current and the write times.

**Entangled electrons do not write finer lines; what a heralded electron offers is its count.**

!!! warning "Myth: entangled electrons write finer lines"
    They do not. An electron beam is not limited by its wavelength, 2.5 pm at 200 keV,
    and a ghost image is no sharper than the optics of its photon arm, demagnified. The
    entanglement that was demonstrated is not even needed for a near-field ghost image.
    What a heralded electron offers is its count, which at best reduces the Poisson noise
    of the primaries (to 0.72 of its variance at the membrane design point), not the
    scatter of the energy they deposit.

## Exotic compact sources

These sources are real, coherent or tunable, and genuinely useful in the laboratory. None
of them is anywhere near exposure-class power.

<figure markdown="span">

![Average power versus wavelength for 51 sourced light-source rows from 5 to 250 nm: tin plasma in production at 13.5 nm near the shaded 250 W to 1 kW need, accelerator designs above it, synchrotron, FEL, HHG and soft-X-ray lasers far below, ArF and KrF lasers at 30–120 W.](../assets/images/future/source-landscape-light.svg#gh-light-mode-only)
![Average power versus wavelength for 51 sourced light-source rows from 5 to 250 nm: tin plasma in production at 13.5 nm near the shaded 250 W to 1 kW need, accelerator designs above it, synchrotron, FEL, HHG and soft-X-ray lasers far below, ArF and KrF lasers at 30–120 W.](../assets/images/future/source-landscape-dark.svg#gh-dark-mode-only)

<figcaption><strong>Reported and projected average power of lithography-relevant light sources.</strong> Every point is a sourced row of source_power_vs_wavelength.csv (51 rows); EUV values are in-band power at intermediate focus unless marked into 2π at the source, DUV values are laser output; the band is the 250 W → 1 kW need at 13.5 nm. <em>Data chart from source_power_vs_wavelength.csv; no model badge.</em></figcaption>
</figure>

### Free electrons and nanostructures: Smith–Purcell and van der Waals X-rays

An electron passing a periodic structure radiates at every period. The contributions add in
phase only at the **Smith–Purcell** wavelength [36]:

```math
\lambda = \frac{a}{m}\left(\frac{1}{\beta} - \cos\theta\right),
```

where a is the period, m the diffraction order, β = v/c and θ the observation angle. A
single device is tunable by angle, beam energy or period, with no resonator and no
population inversion. The catch is how far the electron's field reaches. The evanescent
interaction height is about h ≈ βγλ/4π, which is only 0.37 nm at 13.5 nm for a 30 keV
beam. A 13.5 nm Smith–Purcell source at 90° needs a period of a = βλ ≈ 4.4 nm, and the
electrons must pass within a fraction of a nanometre of it. The shortest Smith–Purcell
emission we found reported is 230 nm, from electrons threaded through 30 nm slots in an
aluminium grating (Ye et al., 2019) [37].

A different route uses the atomic planes of crystals as the "grating". Free electrons
crossing **van der Waals** crystals generate X-rays whose photon energy can be tuned [38].
Later work reached the biologically important "water window" between the carbon and
oxygen absorption edges (roughly 2.3–4.4 nm), with a predictive model and a projected
path to "over 10⁸ photons per second on sample" [39]. At ~400 eV that is about 6 nW. A
broad review covers the whole field of free-electron nanophotonics [40]. highuvlith's
[Smith–Purcell source](../sources/smith-purcell.md) (🧪) computes the kinematics exactly
and labels its power an order-of-magnitude estimate. The default 13.5 nm preset (30 keV,
10 nA, assumed coupling ε = 10⁻³) gives about 0.7 nW, some 10¹¹ times below 250 W.

### Table-top soft-X-ray lasers

Plasma-based soft-X-ray lasers amplify a fixed atomic transition. Their wavelength is set
by the ion, not by a machine parameter. Rocca and co-workers demonstrated the first
discharge-pumped table-top soft-X-ray laser in 1994: Ne-like argon at 46.9 nm [41]. By 1999
their capillary amplifier delivered 0.88 mJ pulses at 4 Hz [42], about 3.5 mW average
(derived). A 2005 desk-top version produced ~13 µJ pulses at up to 12 Hz [43], about
0.16 mW. At shorter wavelengths, a diode-pumped system ran a Ni-like molybdenum laser at
18.9 nm and 100 Hz for an hour at "about 0.1 mW" average. The authors used it to
lithographically print nanoscale arrays by coherent Talbot self-imaging [44]. Gain-saturated
table-top lasers now reach 6.85 nm [45]. Their narrow lines and partial coherence make them
natural tools for interference and Talbot lithography (see
[alternatives to projection lithography](alternative-patterning.md)). highuvlith's
[soft-X-ray laser source](../sources/soft-xray-laser.md) (✅, with simplified pulse and linewidth parameters) uses the exact atomic
lines, with order-of-magnitude output presets: 10 µJ × 10 Hz at 46.9 nm, 2 µJ × 10 Hz at
13.9 nm.

### High-harmonic generation at 13.5 nm

HHG converts a femtosecond driver laser into a comb of odd harmonics. It is the only
table-top route to laser-like light at exactly 13.5 nm. The measured power there is
tiny. A KMLabs/JILA system reported about 2.9 × 10¹⁰ photons per second at 92 eV
(≈ 0.43 µW) [46], and a University of Hyogo/RIKEN source about 1 µW at the 59th harmonic
[47]. The milliwatt-class HHG results we found are all at longer wavelengths:
(832 ± 204) µW at 21.7 eV (57 nm) [48] and (12.9 ± 3.9) mW in a single line at 26.5 eV
(47 nm) [49]. At 13.5 nm, HHG's
lithographic role is actinic metrology and coherent imaging, such as subwavelength
coherent diffractive imaging of periodic samples [50]. highuvlith's
[HHG source](../sources/hhg.md) (✅ Implemented (🔶 harmonic intensities)) computes the cutoff law and comb exactly. Its
neon 13.5 nm preset derives 0.90 µW from an assumed driver power, against about 1 µW measured.

| Source (best reported) | λ (nm) | Average power | Below 250 W by | Reference |
|---|---|---|---|---|
| Capillary-discharge Ar laser (1999) | 46.9 | ≈ 3.5 mW | ~7 × 10⁴ | [42] |
| HHG, single harmonic (2021) | 46.8 | 12.9 mW | ~2 × 10⁴ | [49] |
| Ni-like Mo laser (2013) | 18.9 | ≈ 0.1 mW | ~2.5 × 10⁶ | [44] |
| HHG at 13.5 nm (2012, 2017) | 13.5 | 0.4–1 µW | ~2.5–6 × 10⁸ | [46, 47] |
| Entangled pairs, isolated-pair regime | visible / near-IR | ≲ µW | not an EUV source | [23] |

The comparison is deliberately crude: 250 W is the in-band power at the intermediate focus
of a 13.5 nm scanner, and most rows are at other wavelengths. It shows the scale. The
[accelerator light sources](accelerator-light-sources.md) page plots these and many more
sources against the production requirement.

## Try it in highuvlith

### Sharpening without a finer period

Image 120 nm lines on a 240 nm pitch at 157.63 nm (NA 0.75), then apply classical
N = 2 photon absorption, I². Contrast rises, but the strongest spatial frequency, and so the
period, is unchanged. The field is 128 × 3.75 nm = 480 nm, exactly two pitches. (With
the current engine this prints contrast 0.881 → 0.992 and a 240 nm period for both
images; exact contrasts can shift slightly between engine versions.)

<!-- verify-example -->
```python
import numpy as np
import highuvlith as huv

PIXEL = 3.75  # nm; 128 px x 3.75 nm = 480 nm = two 240 nm periods
r = huv.simulate_quantum_line_space(120.0, 240.0, n=2, fidelity=1.0,
                                    grid_size=128, pixel_nm=PIXEL)

def period_nm(img):
    row = img[img.shape[0] // 2] - img[img.shape[0] // 2].mean()
    k = int(np.argmax(np.abs(np.fft.rfft(row))[1:])) + 1  # strongest non-DC order
    return row.size * PIXEL / k

print(f"contrast: classical {r.classical_contrast:.3f}, I^2 model {r.quantum_contrast:.3f}")
print(f"period:   classical {period_nm(r.classical):.0f} nm, I^2 model {period_nm(r.quantum):.0f} nm")
```

???+ success "Output"

    ```text
    contrast: classical 0.881, I^2 model 0.992
    period:   classical 240 nm, I^2 model 240 nm
    ```

<figure markdown="span">

![Classical and two-photon (I squared) exposure profiles of a 240 nm pitch grating: the I squared profile is sharper, but its Fourier spectrum still peaks at the 240 nm period; no finer period appears.](../assets/images/sim/site/site-quantum-i2-period-light.png#gh-light-mode-only)
![Classical and two-photon (I squared) exposure profiles of a 240 nm pitch grating: the I squared profile is sharper, but its Fourier spectrum still peaks at the 240 nm period; no finer period appears.](../assets/images/sim/site/site-quantum-i2-period-dark.png#gh-dark-mode-only)

<figcaption><strong>Sharpening without a finer period.</strong> The classical aerial image (F<sub>2</sub> 157.63 nm, NA 0.75, σ 0.7) and the N = 2 post-step I² at fidelity 1 — the quantum page's example: contrast rises, but the dominant Fourier component of both images is the 240 nm mask period, so the I² model is a sharpening proxy, not λ/N resolution. <em>Model: quantum lithography 🧪 (classical N-photon absorption; the ideal N00N limit is a separate model).</em></figcaption>
</figure>

### The entangled-photon budget

The entangled-photon source reports its effective wavelength, beam power and the ETPA
exposure times for the disputed cross-section range, plus the comparison with a
production scanner.

<!-- verify-example -->
```python
import highuvlith as huv

# N = 2 NOON source at the F2 wavelength; the default pair rate is 1e6 pairs/s
src = huv.SourceConfig.entangled_noon(wavelength_nm=157.63, n=2, fidelity=1.0)
for name, value, unit, _note in src.derived_quantities():
    print(f"{name:34s} {value:11.3g} {unit}")
print("one year = 3.16e7 s")
```

??? success "Output"

    ```text
    effective_wavelength                      78.8 nm
    photon_power                          2.52e-12 W
    clearing_fluence_bound                   1e+22 pairs/cm^2
    exposure_time_bound                      1e+16 s
    exposure_time_bound_tight                1e+18 s
    clearing_fluence_claims_optimistic       1e+16 pairs/cm^2
    exposure_time_claims_optimistic          1e+10 s
    exposure_time_claims_pessimistic         1e+14 s
    pair_rate_for_1s_bound                   1e+22 pairs/s
    entangled_flux_ceiling                   1e+13 photons/s
    hvm_wafer_photon_rate                 5.32e+17 photons/s
    hvm_rate_over_flux_ceiling            5.32e+04 -
    classical_photons_30mj                2.38e+16 photons/cm^2
    classical_rate_gap                    2.38e+10 -
    one year = 3.16e7 s
    ```

### Exotic sources against 250 W

Average power of three compact sources, from the simulator's presets (the Smith–Purcell
number is an order-of-magnitude estimate with an assumed coupling), compared with
250 W in band at intermediate focus.

<!-- verify-example -->
```python
import highuvlith as huv

sources = {
    "Smith-Purcell, 30 keV / 10 nA": huv.SourceConfig.smith_purcell(),
    "Ni-like Ag soft-X-ray laser": huv.SourceConfig.sxrl_ag_13nm9(),
    "Ne-like Ar capillary laser": huv.SourceConfig.sxrl_ar_46nm9(),
    "HHG in neon, harmonic 59": huv.SourceConfig.hhg_ne_13nm5(),
}
for name, src in sources.items():
    p = src.average_power_w
    print(f"{name:32s} {src.wavelength_nm:6.2f} nm {p:9.2e} W  x{250.0 / p:8.1e} short")
```

???+ success "Output"

    ```text
    Smith-Purcell, 30 keV / 10 nA     13.50 nm  6.70e-10 W  x 3.7e+11 short
    Ni-like Ag soft-X-ray laser       13.90 nm  1.00e-04 W  x 2.5e+06 short
    Ne-like Ar capillary laser        46.90 nm  1.56e-04 W  x 1.6e+06 short
    HHG in neon, harmonic 59          13.56 nm  9.00e-07 W  x 2.8e+08 short
    ```

### Counting the electrons

The three assumed writers of the [heralded ghost lithography](../processes/ghost-lithography.md)
module, each fed 1 nA: what reaches the resist, the Fano factor of a counted dose, the
shot-noise roughness of an edge at 100 µC/cm² with and without the count, and what it costs
in time. All of it is closed-form; the Monte Carlo that checks the closed forms is on the
process page.

<!-- verify-example -->
```python
import highuvlith as huv

writers = {
    "membrane, addressed": huv.HeraldedWriter.membrane_writer("addressed"),
    "membrane, mask and bucket": huv.HeraldedWriter.membrane_writer("mask_bucket"),
    "chip-fed scanned probe": huv.HeraldedWriter.chip_probe(),
}
print(f"{'writer, 1 nA at the emitter':27s} {'at resist':>10s} {'Fano':>5s} {'edge 3 sigma, nm':>17s} "
      f"{'s/um^2':>7s} {'wafer, yr':>10s}")
for name, writer in writers.items():
    d = {n: v for n, v, _unit, _note in
         writer.derived_quantities(open_fraction=0.5, dose_uc_cm2=100.0, resist_blur_nm=3.0)}
    print(f"{name:27s} {d['delivered_current']:7.3g} pA {d['fano_factor']:5.2f} "
          f"{d['ler_poisson_3sigma']:8.2f} -> {d['ler_writer_3sigma']:4.2f} "
          f"{d['time_per_um2']:7.3g} {d['wafer_time_years']:10.3g}")
```

??? success "Output"

    ```text
    writer, 1 nA at the emitter  at resist  Fano  edge 3 sigma, nm  s/um^2  wafer, yr
    membrane, addressed          0.0111 pA  0.66     0.67 -> 0.57     226   2.59e+05
    membrane, mask and bucket    0.0111 pA  0.66     0.67 -> 0.67    90.1   1.01e+05
    chip-fed scanned probe         6.46 pA  0.45     0.72 -> 0.57   0.155        347
    ```

## Key takeaways

- **The verdict:** nothing on this page has written a pattern into a resist, with entangled light or with heralded electrons, and no exotic source is within a factor of ten thousand of a scanner.
- **NOON-state lithography is real physics without a lithography demonstration.** Fringes
  at λ/(2N) have been observed only by counting photon coincidences. The only
  sub-Rayleigh patterns written into a material used classical light and an N-photon
  absorber, which sharpens lines but does not shrink the period.
- **highuvlith keeps sharpening and the NOON claim apart.** It separates Iᴺ sharpening
  (classical period) from an ideal NOON model (λ/(2N sin θ) fringes, λ/N ideal-limit
  images), mixes decoherence as classical N-photon absorption, and derives the flux
  penalty from the ETPA bounds. It is 🧪 Theoretical by design.
- **Flux, not optics, is the wall.** Entangled pairs keep their advantage only below about
  one photon per mode, which means µW-class beams at best. A production EUV scanner puts
  roughly 0.7 W, about 5 × 10¹⁶ photons per second, on the wafer.
- **The ETPA cross-section is disputed.** Early claims reached ~10⁻¹⁷ cm². Independent
  bounds are four to five orders of magnitude lower, several signals were traced to
  artifacts, and positive reports continue. At the bounds, clearing a square centimetre
  would take geological time.
- **Electron–photon pairs are entangled, and have imaged, not written.** In December 2026
  two groups certified entanglement between free electrons and the photons they emit; one
  measured it by imaging with the pairs (ghost imaging) in an electron microscope, an image
  that position correlations alone would give. No pattern has been written with
  such pairs, and the ghost-writing schemes modelled here are this project's extrapolation.
- **Heralding swaps shot noise for current.** A photon that announces its electron lets a
  writer count its dose. At the simulator's design points that is worth at most 1.4 to 1.6
  times the dose: a best case for primary-counting noise, set by the assumed partner
  transmission and diluted by the scatter of the deposited energy (to about 1.05 for a
  200 keV beam in a thin resist, an estimate). It costs 10² to 10⁵ times the beam current
  at those design points, and 3.8 × 10⁴ to 4.5 × 10⁶ with the pair sources as published.
  Entanglement itself is not what would write.
- **Exotic compact sources are laboratory tools.** Smith–Purcell and van der Waals
  emitters, soft-X-ray lasers and HHG are tunable, coherent or both, and sit 10⁴ to 10¹¹
  below production power. They are valuable for metrology and for interference or Talbot
  printing, not for high-volume exposure.

**Where next:** ← [Alternatives to projection](alternative-patterning.md) · [The future of lithography](index.md) · Related: [entangled-photon source](../sources/entangled-photon.md) · [heralded ghost lithography](../processes/ghost-lithography.md) · [quantum module](../research-modules.md) · [Smith–Purcell](../sources/smith-purcell.md) · [soft-X-ray laser](../sources/soft-xray-laser.md) · [HHG](../sources/hhg.md) · [capability matrix](../capability-matrix.md)

## References and further reading

**Quantum (NOON-state) lithography**

1. A. N. Boto, P. Kok, D. S. Abrams, S. L. Braunstein, C. P. Williams, J. P. Dowling, "Quantum interferometric optical lithography: exploiting entanglement to beat the diffraction limit," *Phys. Rev. Lett.* **85**, 2733 (2000), [doi:10.1103/PhysRevLett.85.2733](https://doi.org/10.1103/PhysRevLett.85.2733).
2. M. D'Angelo, M. V. Chekhova, Y. Shih, "Two-photon diffraction and quantum lithography," *Phys. Rev. Lett.* **87**, 013602 (2001), [doi:10.1103/PhysRevLett.87.013602](https://doi.org/10.1103/PhysRevLett.87.013602).
3. T. Nagata, R. Okamoto, J. L. O'Brien, K. Sasaki, S. Takeuchi, "Beating the standard quantum limit with four-entangled photons," *Science* **316**, 726 (2007), [doi:10.1126/science.1138007](https://doi.org/10.1126/science.1138007).
4. Y. Kawabe, H. Fujiwara, R. Okamoto, K. Sasaki, S. Takeuchi, "Quantum interference fringes beating the diffraction limit," *Opt. Express* **15**, 14244 (2007), [doi:10.1364/OE.15.014244](https://doi.org/10.1364/OE.15.014244).
5. I. Afek, O. Ambar, Y. Silberberg, "High-NOON states by mixing quantum and classical light," *Science* **328**, 879 (2010), [doi:10.1126/science.1188172](https://doi.org/10.1126/science.1188172).
6. L. A. Rozema, J. D. Bateman, D. H. Mahler, R. Okamoto, A. Feizpour, A. Hayat, A. M. Steinberg, "Scalable spatial super-resolution using entangled photons," *Phys. Rev. Lett.* **112**, 223602 (2014), [doi:10.1103/PhysRevLett.112.223602](https://doi.org/10.1103/PhysRevLett.112.223602).
7. S. J. Bentley, R. W. Boyd, "Nonlinear optical lithography with ultra-high sub-Rayleigh resolution," *Opt. Express* **12**, 5735 (2004), [doi:10.1364/OPEX.12.005735](https://doi.org/10.1364/OPEX.12.005735).
8. P. R. Hemmer, A. Muthukrishnan, M. O. Scully, M. S. Zubairy, "Quantum lithography with classical light," *Phys. Rev. Lett.* **96**, 163603 (2006), [doi:10.1103/PhysRevLett.96.163603](https://doi.org/10.1103/PhysRevLett.96.163603).
9. H. J. Chang, H. Shin, M. N. O'Sullivan-Hale, R. W. Boyd, "Implementation of sub-Rayleigh-resolution lithography using an N-photon absorber," *J. Mod. Opt.* **53**, 2271 (2006), [doi:10.1080/09500340600895656](https://doi.org/10.1080/09500340600895656).
10. G. S. Agarwal, K. W. Chan, R. W. Boyd, H. Cable, J. P. Dowling, "Quantum states of light produced by a high-gain optical parametric amplifier for use in quantum lithography," *J. Opt. Soc. Am. B* **24**, 270 (2007), [doi:10.1364/JOSAB.24.000270](https://doi.org/10.1364/JOSAB.24.000270).
11. R. W. Boyd, J. P. Dowling, "Quantum lithography: status of the field," *Quantum Inf. Process.* **11**, 891 (2012), [doi:10.1007/s11128-011-0253-y](https://doi.org/10.1007/s11128-011-0253-y).
12. J. P. Dowling, "Quantum optical metrology — the lowdown on high-N00N states," *Contemp. Phys.* **49**, 125 (2008), [doi:10.1080/00107510802091298](https://doi.org/10.1080/00107510802091298).

**Flux, materials and the production reference**

13. ASML, "TWINSCAN NXE:3400C" product page (throughput ≥ 170 wph at 20 mJ/cm², NA 0.33), [asml.com](https://www.asml.com/en/products/euv-lithography-systems/twinscan-nxe3400c), retrieved 2026-09-30.
14. Crystran, "Lithium Fluoride (LiF)" optical material data (transmission range 0.12–6 µm), [crystran.com](https://www.crystran.com/optical-materials/lithium-fluoride-lif), retrieved 2026-09-30.
15. B. Dayan, A. Pe'er, A. A. Friesem, Y. Silberberg, "Nonlinear interactions with an ultrahigh flux of broadband entangled photons," *Phys. Rev. Lett.* **94**, 043602 (2005), [doi:10.1103/PhysRevLett.94.043602](https://doi.org/10.1103/PhysRevLett.94.043602). See also the same authors' "Two photon absorption and coherent control with broadband down-converted light," *Phys. Rev. Lett.* **93**, 023005 (2004), [doi:10.1103/PhysRevLett.93.023005](https://doi.org/10.1103/PhysRevLett.93.023005).
16. S. Szoke, M. He, B. P. Hickam, S. K. Cushing, "Designing high-power, octave spanning entangled photon sources for quantum spectroscopy," *J. Chem. Phys.* **154**, 244201 (2021), [doi:10.1063/5.0053688](https://doi.org/10.1063/5.0053688).

**Entangled two-photon absorption**

17. D.-I. Lee, T. Goodson III, "Entangled photon absorption in an organic porphyrin dendrimer," *J. Phys. Chem. B* **110**, 25582 (2006), [doi:10.1021/jp066767g](https://doi.org/10.1021/jp066767g).
18. O. Varnavski, T. Goodson III, "Two-photon fluorescence microscopy at extremely low excitation intensity: the power of quantum correlations," *J. Am. Chem. Soc.* **142**, 12966 (2020), [doi:10.1021/jacs.0c01153](https://doi.org/10.1021/jacs.0c01153).
19. D. Tabakaev et al., "Energy-time-entangled two-photon molecular absorption," *Phys. Rev. A* **103**, 033701 (2021), [doi:10.1103/PhysRevA.103.033701](https://doi.org/10.1103/PhysRevA.103.033701).
20. D. Tabakaev et al., "Spatial properties of entangled two-photon absorption," *Phys. Rev. Lett.* **129**, 183601 (2022), [doi:10.1103/PhysRevLett.129.183601](https://doi.org/10.1103/PhysRevLett.129.183601).
21. M. G. Raymer, T. Landes, M. Allgaier, S. Merkouche, B. J. Smith, A. H. Marcus, "How large is the quantum enhancement of two-photon absorption by time-frequency entanglement of photon pairs?" *Optica* **8**, 757 (2021), [doi:10.1364/OPTICA.426674](https://doi.org/10.1364/OPTICA.426674).
22. M. G. Raymer, T. Landes, A. H. Marcus, "Entangled two-photon absorption by atoms and molecules: a quantum optics tutorial," *J. Chem. Phys.* **155**, 081501 (2021), [doi:10.1063/5.0049338](https://doi.org/10.1063/5.0049338).
23. T. Kasamatsu, K. Hisamatsu, M. Toida, "Experimental observation of enhanced quantum-entangled two-photon absorption fluorescence at milliwatt pump power levels," *Appl. Phys. Lett.* **128**, 104001 (2026), [doi:10.1063/5.0316664](https://doi.org/10.1063/5.0316664).
24. T. Landes, M. Allgaier, S. Merkouche, B. J. Smith, A. H. Marcus, M. G. Raymer, "Experimental feasibility of molecular two-photon absorption with isolated time-frequency-entangled photon pairs," *Phys. Rev. Research* **3**, 033154 (2021), [doi:10.1103/PhysRevResearch.3.033154](https://doi.org/10.1103/PhysRevResearch.3.033154).
25. K. M. Parzuchowski et al., "Setting bounds on entangled two-photon absorption cross sections in common fluorophores," *Phys. Rev. Applied* **15**, 044012 (2021), [doi:10.1103/PhysRevApplied.15.044012](https://doi.org/10.1103/PhysRevApplied.15.044012).
26. A. Mikhaylov et al., "Hot-band absorption can mimic entangled two-photon absorption," *J. Phys. Chem. Lett.* **13**, 1489 (2022), [doi:10.1021/acs.jpclett.1c03751](https://doi.org/10.1021/acs.jpclett.1c03751).
27. S. Corona-Aquino et al., "Experimental study of the validity of entangled two-photon absorption measurements in organic compounds," *J. Phys. Chem. A* **126**, 2185 (2022), [doi:10.1021/acs.jpca.2c00720](https://doi.org/10.1021/acs.jpca.2c00720).
28. B. P. Hickam, M. He, N. Harper, S. Szoke, S. K. Cushing, "Single-photon scattering can account for the discrepancies among entangled two-photon measurement techniques," *J. Phys. Chem. Lett.* **13**, 4934 (2022), [doi:10.1021/acs.jpclett.2c00865](https://doi.org/10.1021/acs.jpclett.2c00865).
29. M. He, B. P. Hickam, N. Harper, S. K. Cushing, "Experimental upper bounds for resonance-enhanced entangled two-photon absorption cross section of indocyanine green," *J. Chem. Phys.* **160**, 094305 (2024), [doi:10.1063/5.0193311](https://doi.org/10.1063/5.0193311).
30. F. Triana-Arango, R. Ramírez-Alarcón, G. Ramos-Ortiz, "Entangled two-photon absorption in transmission-based experiments: deleterious effects from linear optical losses," *J. Phys. Chem. A* **128**, 2210 (2024), [doi:10.1021/acs.jpca.3c06863](https://doi.org/10.1021/acs.jpca.3c06863).
31. T. Landes, B. J. Smith, M. G. Raymer, "Limitations in fluorescence-detected entangled two-photon-absorption experiments: exploring the low- to high-gain squeezing regimes," *Phys. Rev. A* **110**, 033708 (2024), [doi:10.1103/PhysRevA.110.033708](https://doi.org/10.1103/PhysRevA.110.033708).
32. K. M. Parzuchowski, M. D. Mazurek, C. H. Camp Jr., M. J. Stevens, R. Jimenez, "A liquid-core fiber platform for classical and entangled two-photon absorption measurements," *ACS Photonics* **12**, 1470 (2025), [doi:10.1021/acsphotonics.4c02076](https://doi.org/10.1021/acsphotonics.4c02076).
33. R. Pollmann, F. Roeder, C. Silberhorn, B. Brecht, "Limitations of entangled two-photon absorption detection," *Phys. Rev. A* **114**, 013718 (2026), [doi:10.1103/qpb1-hk5l](https://doi.org/10.1103/qpb1-hk5l).
34. A. Hedse et al., "Franson-interferometric bounds on entangled two-photon absorption," arXiv:2608.27157 (2026, preprint, not peer reviewed), [arxiv.org/abs/2608.27157](https://arxiv.org/abs/2608.27157).
35. Planck Collaboration, "Planck 2018 results. VI. Cosmological parameters," *Astron. Astrophys.* **641**, A6 (2020), [doi:10.1051/0004-6361/201833910](https://doi.org/10.1051/0004-6361/201833910) (age of the Universe ≈ 13.8 Gyr).

**Exotic compact sources**

36. S. J. Smith, E. M. Purcell, "Visible light from localized surface charges moving across a grating," *Phys. Rev.* **92**, 1069 (1953), [doi:10.1103/PhysRev.92.1069](https://doi.org/10.1103/PhysRev.92.1069).
37. Y. Ye et al., "Deep-ultraviolet Smith–Purcell radiation," *Optica* **6**, 592 (2019), [doi:10.1364/OPTICA.6.000592](https://doi.org/10.1364/OPTICA.6.000592).
38. M. Shentcis et al., "Tunable free-electron X-ray radiation from van der Waals materials," *Nat. Photon.* **14**, 686 (2020), [doi:10.1038/s41566-020-0689-7](https://doi.org/10.1038/s41566-020-0689-7).
39. N. Pramanik et al., "Fundamental scaling laws of water-window X-rays from free-electron-driven van der Waals structures," *Nat. Photon.* **18**, 1203 (2024), [doi:10.1038/s41566-024-01547-3](https://doi.org/10.1038/s41566-024-01547-3).
40. C. Roques-Carmes et al., "Free-electron–light interactions in nanophotonics," *Appl. Phys. Rev.* **10**, 011303 (2023), [doi:10.1063/5.0118096](https://doi.org/10.1063/5.0118096).
41. J. J. Rocca, V. Shlyaptsev, F. G. Tomasel, O. D. Cortázar, D. Hartshorn, J. L. A. Chilla, "Demonstration of a discharge pumped table-top soft-x-ray laser," *Phys. Rev. Lett.* **73**, 2192 (1994), [doi:10.1103/PhysRevLett.73.2192](https://doi.org/10.1103/PhysRevLett.73.2192).
42. C. D. Macchietto, B. R. Benware, J. J. Rocca, "Generation of millijoule-level soft-x-ray laser pulses at a 4-Hz repetition rate in a highly saturated tabletop capillary discharge amplifier," *Opt. Lett.* **24**, 1115 (1999), [doi:10.1364/OL.24.001115](https://doi.org/10.1364/OL.24.001115).
43. S. Heinbuch, M. Grisham, D. Martz, J. J. Rocca, "Demonstration of a desk-top size high repetition rate soft x-ray laser," *Opt. Express* **13**, 4050 (2005), [doi:10.1364/OPEX.13.004050](https://doi.org/10.1364/OPEX.13.004050).
44. B. A. Reagan et al., "Hour-long continuous operation of a tabletop soft x-ray laser at 50–100 Hz repetition rate," *Opt. Express* **21**, 28380 (2013), [doi:10.1364/OE.21.028380](https://doi.org/10.1364/OE.21.028380).
45. A. Rockwood, Y. Wang, S. Wang, M. Berrill, V. N. Shlyaptsev, J. J. Rocca, "Compact gain-saturated x-ray lasers down to 6.85 nm and amplification down to 5.85 nm," *Optica* **5**, 257 (2018), [doi:10.1364/OPTICA.5.000257](https://doi.org/10.1364/OPTICA.5.000257).
46. KMLabs / JILA (H. Kapteyn, M. Murnane et al.), presentation at the 2017 International Workshop on EUV Lithography (2.9 × 10¹⁰ photons/s at 92 eV), [euvlitho.com/2017/P4.pdf](https://euvlitho.com/2017/P4.pdf).
47. H. Kinoshita, T. Harada, Y. Nagata, M. Toyoda and T. Watanabe (University of Hyogo / RIKEN / Tohoku University), "Development of Actinic Mask Inspection," presentation at the 2012 International Workshop on EUV Lithography, 7 June 2012 ("Output EUV (59th) 1 uW"), [euvlitho.com/2012/P33.pdf](https://euvlitho.com/2012/P33.pdf).
48. R. Klas et al., "Table-top milliwatt-class extreme ultraviolet high harmonic light source," *Optica* **3**, 1167 (2016), [doi:10.1364/OPTICA.3.001167](https://doi.org/10.1364/OPTICA.3.001167).
49. R. Klas et al., "Ultra-short-pulse high-average-power megahertz-repetition-rate coherent extreme-ultraviolet light source," *PhotoniX* **2**, 4 (2021), [doi:10.1186/s43074-021-00028-y](https://doi.org/10.1186/s43074-021-00028-y).
50. D. F. Gardner et al., "Subwavelength coherent imaging of periodic samples using a 13.5 nm tabletop high-harmonic light source," *Nat. Photon.* **11**, 259 (2017), [doi:10.1038/nphoton.2017.33](https://doi.org/10.1038/nphoton.2017.33).

**Free-electron–photon pairs, ghost imaging and heralded electrons**

51. A. Preimesberger, S. Bogdanov, I. C. Bicket, P. Rembold, P. Haslinger, "Experimental demonstration of electron–photon entanglement," *Nat. Phys.* (2026), published online 9 December 2026, [doi:10.1038/s41567-026-03506-x](https://doi.org/10.1038/s41567-026-03506-x). The preprint, "Experimental verification of electron-photon entanglement," [arXiv:2504.13163](https://arxiv.org/abs/2504.13163), reported Δx₋²·Δk₊² = 0.502 ± 0.047; the numbers on this page are from the journal article.
52. J.-W. Henke, H. Jeng, M. Sivis, C. Ropers, "Observation of quantum entanglement between free electrons and photons," *Nat. Phys.* (2026), published online 9 December 2026, [doi:10.1038/s41567-026-03508-9](https://doi.org/10.1038/s41567-026-03508-9).
53. S. Bogdanov et al., "Ghost imaging with free electron-photon pairs," *Phys. Rev. Research* **8**, 033120 (2026), [doi:10.1103/hqdr-795h](https://doi.org/10.1103/hqdr-795h).
54. A. Preimesberger, D. Hornof, T. Dorfner, T. Schachinger, M. Hrtoň, A. Konečná, P. Haslinger, "Exploring single-photon recoil on free electrons," *Phys. Rev. Lett.* **134**, 096901 (2025), [doi:10.1103/PhysRevLett.134.096901](https://doi.org/10.1103/PhysRevLett.134.096901).
55. A. Feist et al., "Cavity-mediated electron-photon pairs," *Science* **377**, 777 (2022), [doi:10.1126/science.abo5037](https://doi.org/10.1126/science.abo5037).
56. G. Arend et al., "Electrons herald non-classical light," *Nat. Phys.* **21**, 1855 (2025), [doi:10.1038/s41567-025-03033-1](https://doi.org/10.1038/s41567-025-03033-1).
57. S. Mancini, V. Giovannetti, D. Vitali, P. Tombesi, "Entangling macroscopic oscillators exploiting radiation pressure," *Phys. Rev. Lett.* **88**, 120401 (2002), [doi:10.1103/PhysRevLett.88.120401](https://doi.org/10.1103/PhysRevLett.88.120401).
58. R. S. Bennink, S. J. Bentley, R. W. Boyd, J. C. Howell, "Quantum and classical coincidence imaging," *Phys. Rev. Lett.* **92**, 033601 (2004), [doi:10.1103/PhysRevLett.92.033601](https://doi.org/10.1103/PhysRevLett.92.033601).
59. T. B. Pittman, Y. H. Shih, D. V. Strekalov, A. V. Sergienko, "Optical imaging by means of two-photon quantum entanglement," *Phys. Rev. A* **52**, R3429 (1995), [doi:10.1103/PhysRevA.52.R3429](https://doi.org/10.1103/PhysRevA.52.R3429).
60. R. S. Bennink, S. J. Bentley, R. W. Boyd, "'Two-photon' coincidence imaging with a classical source," *Phys. Rev. Lett.* **89**, 113601 (2002), [doi:10.1103/PhysRevLett.89.113601](https://doi.org/10.1103/PhysRevLett.89.113601).
61. S. A. Koppell, J. W. Simonaitis, M. A. R. Krielaart, W. P. Putnam, K. K. Berggren, P. D. Keathley, "Analysis and applications of a heralded electron source," *New J. Phys.* **27**, 023012 (2025), [doi:10.1088/1367-2630/ada8d0](https://doi.org/10.1088/1367-2630/ada8d0).
62. R. Haindl, A. Feist, T. Domröse, M. Möller, J. H. Gaida, S. V. Yalunin, C. Ropers, "Coulomb-correlated electron number states in a transmission electron microscope beam," *Nat. Phys.* **19**, 1410 (2023), [doi:10.1038/s41567-023-02067-7](https://doi.org/10.1038/s41567-023-02067-7).
63. C. Lopez, A. Trimeche, D. Comparat, Y. J. Picard, "Real-time trajectory control of deterministically produced ions," *Phys. Rev. Applied* **11**, 064049 (2019), [doi:10.1103/PhysRevApplied.11.064049](https://doi.org/10.1103/PhysRevApplied.11.064049).
64. D. Ceddia, D. M. Paganin, "Ghost projection," *Phys. Rev. A* **105**, 013512 (2022), [doi:10.1103/PhysRevA.105.013512](https://doi.org/10.1103/PhysRevA.105.013512).
65. V. R. Manfrinato, L. Zhang, D. Su, H. Duan, R. G. Hobbs, E. A. Stach, K. K. Berggren, "Resolution limits of electron-beam lithography toward the atomic scale," *Nano Lett.* **13**, 1555 (2013), [doi:10.1021/nl304715p](https://doi.org/10.1021/nl304715p).
66. F. J. García de Abajo et al., "Roadmap for quantum nanophotonics with free electrons," *ACS Photonics* **12**, 4760 (2025), [doi:10.1021/acsphotonics.5c00585](https://doi.org/10.1021/acsphotonics.5c00585).
67. P. Kruit, S. Steenbrink, "Local critical dimension variation from shot-noise related line edge roughness," *J. Vac. Sci. Technol. B* **23**, 3033 (2005), [doi:10.1116/1.2127941](https://doi.org/10.1116/1.2127941).
68. I. Esmaeil Zadeh et al., "Single-photon detectors combining high efficiency, high detection rates, and ultra-high timing resolution," *APL Photonics* **2**, 111301 (2017), [doi:10.1063/1.5000001](https://doi.org/10.1063/1.5000001).
69. R. J. Moerland, I. G. C. Weppelman, M. W. H. Garming, P. Kruit, J. P. Hoogenboom, "Time-resolved cathodoluminescence microscopy with sub-nanosecond beam blanking for direct evaluation of the local density of states," *Opt. Express* **24**, 24760 (2016), [doi:10.1364/OE.24.024760](https://doi.org/10.1364/OE.24.024760).
70. W. Verhoeven, J. F. M. van Rens, E. R. Kieft, P. H. A. Mutsaers, O. J. Luiten, "High quality ultrafast transmission electron microscopy using resonant microwave cavities," *Ultramicroscopy* **188**, 85 (2018), [doi:10.1016/j.ultramic.2018.03.012](https://doi.org/10.1016/j.ultramic.2018.03.012).
71. C. Klein, E. Platzgummer, "MBMW-101: world's 1st high-throughput multi-beam mask writer," *Proc. SPIE* **9985**, 998505 (2016), [doi:10.1117/12.2243638](https://doi.org/10.1117/12.2243638).
72. T. Malis, S. C. Cheng, R. F. Egerton, "EELS log-ratio technique for specimen-thickness measurement in the TEM," *J. Electron Microsc. Tech.* **8**, 193 (1988), [doi:10.1002/jemt.1060080206](https://doi.org/10.1002/jemt.1060080206).

References 57–60, 65 and 67–72 are cited where their material now lives, on the [heralded ghost lithography](../processes/ghost-lithography.md) page; they stay listed here as sources for the summary in "Why writing with them is an extrapolation".
