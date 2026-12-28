---
hide:
  - toc
description: "Browser explorers for lithography concepts — resolution, aerial images, phase-shift masks, photon statistics, thin films, resist blur and multiple patterning — each a closed-form teaching toy, checked against published values and set beside the engine."
---

# Playground

**Status:** 🔶 Simplified — explorers on closed-form textbook physics, one per page, computed in your browser as you move a control; teaching toys, not the Rust engine · [matrix](../capability-matrix.md#frontends-and-infrastructure)

<p class="huv-lead">Each explorer answers one question with a textbook formula you can drive: move a slider, and the plot, the readouts and a table follow. The links start guided scenarios.</p>

## Imaging

<!-- huv-index -->
-   <span id="resolution-and-depth-of-focus"></span>**[Resolution and depth of focus](resolution.md)**

    <img class="huv-no-zoom" src="../assets/images/playground/mark-rayleigh-light.svg#gh-light-mode-only" alt="Two curves fall as the numerical aperture grows: the depth of focus above, the printed half-pitch below, with one aperture marked on both."><img class="huv-no-zoom" src="../assets/images/playground/mark-rayleigh-dark.svg#gh-dark-mode-only" alt="Two curves fall as the numerical aperture grows: the depth of focus above, the printed half-pitch below, with one aperture marked on both.">

    How small can one exposure print at a given wavelength and NA, and how much focus is left?

    [Open the aperture](resolution.md?calc=rayleigh&scenario=aperture): why a larger NA costs depth of focus<br>
    [Below the floor](resolution.md?calc=rayleigh&scenario=floor): why one exposure stops at k₁ 0.25

-   <span id="partially-coherent-aerial-image-1-d-toy"></span>**[Aerial image (1D)](aerial-image.md)**

    <img class="huv-no-zoom" src="../assets/images/playground/mark-aerial-light.svg#gh-light-mode-only" alt="Left, a lens pupil with three diffraction orders, the outer two just outside its rim; right, the image of a grating over two periods."><img class="huv-no-zoom" src="../assets/images/playground/mark-aerial-dark.svg#gh-dark-mode-only" alt="Left, a lens pupil with three diffraction orders, the outer two just outside its rim; right, the image of a grating over two periods.">

    Which diffraction orders does the lens admit, and how does the shape of the source rescue a grating the on-axis light cannot resolve?

    [Walk k₁ down](aerial-image.md?calc=aerial&scenario=k1-walk): why a grating below λ/NA still images, and where that stops<br>
    [Match a dipole](aerial-image.md?calc=aerial&scenario=dipole): what two poles buy over a filled source

-   **[Phase-shift masks](phase-shift-masks.md)**

    <img class="huv-no-zoom" src="../assets/images/playground/mark-psm-light.svg#gh-light-mode-only" alt="Three images of one grating, the tallest from an alternating phase-shift mask, whose stepped profile is drawn below them."><img class="huv-no-zoom" src="../assets/images/playground/mark-psm-dark.svg#gh-dark-mode-only" alt="Three images of one grating, the tallest from an alternating phase-shift mask, whose stepped profile is drawn below them.">

    What does an attenuated or an alternating phase-shift mask do to the diffraction orders, and when does that print what a binary mask cannot?

    [Below the binary limit](phase-shift-masks.md?calc=psm&scenario=below): how an alternating mask prints where a binary one is flat<br>
    [6 % attenuated, σ 0.7](phase-shift-masks.md?calc=psm&scenario=attenuated): how much an attenuated mask adds near the limit

-   **[Process window](process-window.md)**

    <img class="huv-no-zoom" src="../assets/images/playground/mark-window-light.svg#gh-light-mode-only" alt="The region of focus and dose that prints in specification, widest at best focus, with the largest usable rectangle drawn inside it."><img class="huv-no-zoom" src="../assets/images/playground/mark-window-dark.svg#gh-dark-mode-only" alt="The region of focus and dose that prints in specification, widest at best focus, with the largest usable rectangle drawn inside it.">

    How far can focus and dose drift before a line prints off size, and how fast does that window shrink with k₁?

    [Tight k₁](process-window.md?calc=window&scenario=tight): how much focus and dose error is left<br>
    [Matched dipole](process-window.md?calc=window&scenario=dipole): how two poles flatten the Bossung curves

-   **[Talbot carpet](talbot-carpet.md)**

    <img class="huv-no-zoom" src="../assets/images/playground/mark-talbot-light.svg#gh-light-mode-only" alt="A woven pattern of light behind a grating, drawn in dots; at the upper line the grating's own image has returned."><img class="huv-no-zoom" src="../assets/images/playground/mark-talbot-dark.svg#gh-dark-mode-only" alt="A woven pattern of light behind a grating, drawn in dots; at the upper line the grating's own image has returned.">

    How does a grating image itself behind the mask with no lens, and why does scanning the gap print lines at half the mask period?

    [Self-image](talbot-carpet.md?calc=talbot&scenario=self-image): how the grating returns with no lens<br>
    [Endless scan](talbot-carpet.md?calc=talbot&scenario=dtl): why a gap scan halves the period

## Light and dose

<!-- huv-index -->
-   <span id="photon-shot-noise"></span>**[Photon shot noise](shot-noise.md)**

    <img class="huv-no-zoom" src="../assets/images/playground/mark-shotnoise-light.svg#gh-light-mode-only" alt="Left, photon counts rise with feature size in five parallel lines; right, their relative noise falls. The EUV line is marked."><img class="huv-no-zoom" src="../assets/images/playground/mark-shotnoise-dark.svg#gh-dark-mode-only" alt="Left, photon counts rise with feature size in five parallel lines; right, their relative noise falls. The EUV line is marked.">

    How many photons does a dose put into a small feature, and how much does that count fluctuate?

    [Same dose, longer wavelength](shot-noise.md?calc=shotnoise&scenario=wavelength): why EUV needs more dose than ArF for the same noise<br>
    [Buy it back with dose](shot-noise.md?calc=shotnoise&scenario=dose): what a 1 % fluctuation costs

-   **[Stochastic failures](stochastic-failures.md)**

    <img class="huv-no-zoom" src="../assets/images/playground/mark-stochastics-light.svg#gh-light-mode-only" alt="Three lines fan out and fall: failure probability against dose for three contact sizes, crossing a dotted target."><img class="huv-no-zoom" src="../assets/images/playground/mark-stochastics-dark.svg#gh-dark-mode-only" alt="Three lines fan out and fall: failure probability against dose for three contact sizes, crossing a dotted target.">

    How often does a contact collect too few photons, and why must the dose rise as contacts shrink to keep that rare on a whole chip?

    [Shrink to 14 nm](stochastic-failures.md?calc=stochastics&scenario=shrink): how fast failures rise at a fixed dose<br>
    [Pay with dose](stochastic-failures.md?calc=stochastics&scenario=pay): what dose brings the rate back down

-   **[Dose and throughput](throughput.md)**

    <img class="huv-no-zoom" src="../assets/images/playground/mark-throughput-light.svg#gh-light-mode-only" alt="Wafers per hour rise with source power, then bend at a knee and run flat along a dashed ceiling."><img class="huv-no-zoom" src="../assets/images/playground/mark-throughput-dark.svg#gh-dark-mode-only" alt="Wafers per hour rise with source power, then bend at a knee and run flat along a dashed ceiling.">

    How do source power, dose and fixed overheads set wafers per hour, and why does more power buy less than you would expect?

    [1 kW source](throughput.md?calc=throughput&scenario=kilowatt): why four times the power adds so few wafers<br>
    [Double the dose](throughput.md?calc=throughput&scenario=double-dose): why that does not halve the output

-   **[EUV mirrors](euv-mirrors.md)**

    <img class="huv-no-zoom" src="../assets/images/playground/mark-multilayer-light.svg#gh-light-mode-only" alt="The broad reflectance peak of one mirror, and inside it the much narrower peak left after eleven, each drawn to its own height."><img class="huv-no-zoom" src="../assets/images/playground/mark-multilayer-dark.svg#gh-dark-mode-only" alt="The broad reflectance peak of one mirror, and inside it the much narrower peak left after eleven, each drawn to its own height.">

    How do stacked Mo/Si bilayers add tiny reflections up to a useful EUV mirror, and how much light does a train of them pass?

    [Tilted 15°](euv-mirrors.md?calc=multilayer&scenario=tilted): what tilting costs a train of mirrors<br>
    [60 bilayers](euv-mirrors.md?calc=multilayer&scenario=sixty): why more layers stop helping

## Films and resist

<!-- huv-index -->
-   **[Standing waves](thin-film.md)**

    <img class="huv-no-zoom" src="../assets/images/playground/mark-thinfilm-light.svg#gh-light-mode-only" alt="Reflectance swings up and down as the resist gets thicker; with an anti-reflective coating the same curve is nearly flat."><img class="huv-no-zoom" src="../assets/images/playground/mark-thinfilm-dark.svg#gh-dark-mode-only" alt="Reflectance swings up and down as the resist gets thicker; with an anti-reflective coating the same curve is nearly flat.">

    Why does the dose a resist needs swing with its thickness, and how does an anti-reflective coating under it flatten the swing?

    [Add a BARC](thin-film.md?calc=thinfilm&scenario=barc): what an anti-reflective coating does to the swing curve<br>
    [Absorbing resist](thin-film.md?calc=thinfilm&scenario=absorbing): what a more absorbing film changes

-   **[Resist blur](resist-blur.md)**

    <img class="huv-no-zoom" src="../assets/images/playground/mark-resistblur-light.svg#gh-light-mode-only" alt="An image before blur, dashed, and flatter after it; below, the rounded resist lines it leaves, one line's width marked."><img class="huv-no-zoom" src="../assets/images/playground/mark-resistblur-dark.svg#gh-dark-mode-only" alt="An image before blur, dashed, and flatter after it; below, the rounded resist lines it leaves, one line's width marked.">

    Why does the same few nanometres of resist blur barely matter at 193 nm but cost much of the contrast at EUV pitches?

    [Immersion, same blur](resist-blur.md?calc=resistblur&scenario=immersion): why blur matters more at EUV than at 193 nm<br>
    [30 nm bake](resist-blur.md?calc=resistblur&scenario=long-bake): when the resist, not the lens, sets the limit

## Patterning

<!-- huv-index -->
-   **[Multipatterning](multipatterning.md)**

    <img class="huv-no-zoom" src="../assets/images/playground/mark-multipatterning-light.svg#gh-light-mode-only" alt="Three rows of bars: two wide printed mandrels, four spacers on their sides, and eight fine lines at a quarter of the pitch."><img class="huv-no-zoom" src="../assets/images/playground/mark-multipatterning-dark.svg#gh-dark-mode-only" alt="Three rows of bars: two wide printed mandrels, four spacers on their sides, and eight fine lines at a quarter of the pitch.">

    Which litho-etch or spacer scheme reaches a target pitch on a given scanner, how many masks does it cost, and how do spacer errors make the pitch walk?

    [36 nm on immersion](multipatterning.md?calc=multipatterning&scenario=immersion-36): which schemes reach the pitch, and with how many masks<br>
    [SAQP errors](multipatterning.md?calc=multipatterning&scenario=saqp-errors): how small errors make the pitch walk

## How to read an explorer

The explorers are deliberately simple and they are not the simulator: no explorer runs the Rust engine.
Every page checks its toy against published values or a hand calculation, and runs the
[engine](../pipeline.md) on the same question so you can see where, and why, the two differ.
The parts come in the same order on every page:

<!-- huv-table: key -->
| Part | What it holds |
|---|---|
| **Status line and lead** | The closed form the explorer computes. Each is graded 🔶 Simplified: a teaching toy that runs in your browser, not the Rust engine. The engine's own grades are in the [capability matrix](../capability-matrix.md). |
| **The explorer** | Guided scenarios along the top, named like the experiments in "What to try"; Reset, which returns to the opening state; Copy link; then the readouts, the plots, their data as tables, and the controls. With JavaScript off, a figure drawn by a Python script from the same formulas stands in for it. On paper that figure comes first, then the explorer as you left it. |
| **What to try** | A short list of guided experiments: what to set, what to notice and why. |
| **The model** | The formulas, and a table that maps each symbol to its control. |
| **Verify** | The toy checked against published values or a calculation by hand. |
| **In the engine** | The simulator on the same question, in a Python example that the documentation build executes, checking the printed output on every build; toy and engine side by side. Where they differ, rely on the engine. |
| **What the toy leaves out** | The physics the formula ignores, and the engine's grade for each piece. |

Every change you make is written into the address bar (`?calc=<name>&…`, or `&scenario=<id>` for a
scenario as chosen), so the link in your browser reopens the explorer as you left it.

## More to explore

- The [tool data page](../history/tool-data.md) in the history section holds the sourced year,
  wavelength, numerical aperture and resolution of every exposure tool the history charts use, with
  an explorer that plots any of them, or λ/NA and the implied k₁, against the year; start with
  [k₁ over time](../history/tool-data.md?calc=tools&scenario=k1). It is a data chart, not a model, and
  carries no grade.
- The [glossary](../reference/glossary.md) explains the terms the explorers use.
- [Lithography arithmetic](../nodes/litho-math.md) works the resolution and photon formulas for
  every process node, with the same calculators embedded.

**Where next:** [Lithography arithmetic](../nodes/litho-math.md) · [Simulation pipeline](../pipeline.md) · [Getting started](../getting-started.md) · [Capability matrix](../capability-matrix.md)
