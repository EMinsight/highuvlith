---
hide:
  - toc
description: "Browser explorers for lithography concepts — resolution, aerial images, phase-shift masks, photon statistics, thin films, resist blur and multiple patterning — each a closed-form teaching toy, checked against published values and set beside the engine."
---

# Playground

**Status:** 🔶 Simplified — explorers on closed-form textbook physics, one per page, computed in your browser as you move a control; teaching toys, not the Rust engine · [matrix](../capability-matrix.md#frontends-and-infrastructure)

<p class="huv-lead">Each explorer answers one question about lithography with a textbook formula you can drive: move a slider and the plot, the readouts and a table follow. They are deliberately simple and they are not the simulator: no explorer runs the Rust engine. Every page checks its toy against published values or a hand calculation, and runs the <a href="../pipeline.md">engine</a> on the same question so you can see where, and why, the two differ.</p>

## Imaging

<div class="grid cards huv-cards" markdown>

-   <span id="resolution-and-depth-of-focus"></span>**[Resolution and depth of focus](resolution.md)**

    ---

    How small can one exposure print at a given wavelength and NA, and how much focus is left?

-   <span id="partially-coherent-aerial-image-1-d-toy"></span>**[Aerial image (1-D)](aerial-image.md)**

    ---

    Which diffraction orders does the lens admit, and how does the shape of the source rescue a grating the on-axis light cannot resolve?

-   **[Phase-shift masks](phase-shift-masks.md)**

    ---

    What does an attenuated or an alternating phase-shift mask do to the diffraction orders, and when does that print what a binary mask cannot?

-   **[Process window](process-window.md)**

    ---

    How far can focus and dose drift before a line prints off size, and how fast does that window shrink with k₁?

-   **[Talbot carpet](talbot-carpet.md)**

    ---

    How does a grating image itself behind the mask with no lens, and why does scanning the gap print lines at half the mask period?

</div>

## Light and dose

<div class="grid cards huv-cards" markdown>

-   <span id="photon-shot-noise"></span>**[Photon shot noise](shot-noise.md)**

    ---

    How many photons does a dose put into a small feature, and how much does that count fluctuate?

-   **[Stochastic failures](stochastic-failures.md)**

    ---

    How often does a contact collect too few photons, and why must the dose rise as contacts shrink to keep that rare on a whole chip?

-   **[Dose and throughput](throughput.md)**

    ---

    How do source power, dose and fixed overheads set wafers per hour, and why does more power buy less than you would expect?

-   **[EUV mirrors](euv-mirrors.md)**

    ---

    How do stacked Mo/Si bilayers add tiny reflections up to a useful EUV mirror, and how much light does a train of them pass?

</div>

## Films and resist

<div class="grid cards huv-cards" markdown>

-   **[Standing waves](thin-film.md)**

    ---

    Why does the dose a resist needs swing with its thickness, and how does an anti-reflective coating under it flatten the swing?

-   **[Resist blur](resist-blur.md)**

    ---

    Why does the same few nanometres of resist blur barely matter at 193 nm but cost much of the contrast at EUV pitches?

</div>

## Patterning

<div class="grid cards huv-cards" markdown>

-   **[Multipatterning](multipatterning.md)**

    ---

    Which litho-etch or spacer scheme reaches a target pitch on a given scanner, how many masks does it cost, and how do spacer errors make the pitch walk?

</div>

## Pick by question

<!-- huv-table: stack -->
| If you want to know … | Open |
|---|---|
| the smallest pitch one exposure prints at my wavelength and NA | [Resolution and depth of focus](resolution.md) |
| why a larger NA costs depth of focus | [Resolution and depth of focus](resolution.md?calc=rayleigh&scenario=aperture) |
| why a grating below λ/NA still images, and where that stops | [Aerial image (1-D)](aerial-image.md?calc=aerial&scenario=k1-walk) |
| what dipole illumination buys over a filled source | [Aerial image (1-D)](aerial-image.md?calc=aerial&scenario=dipole) |
| how an alternating phase-shift mask prints below the binary limit | [Phase-shift masks](phase-shift-masks.md?calc=psm&scenario=below) |
| how much an attenuated phase-shift mask adds near the resolution limit | [Phase-shift masks](phase-shift-masks.md?calc=psm&scenario=attenuated) |
| how much focus and dose error a line tolerates, and how that shrinks with k₁ | [Process window](process-window.md?calc=window&scenario=tight) |
| how a grating re-images itself with no lens | [Talbot carpet](talbot-carpet.md?calc=talbot&scenario=self-image) |
| why a gap scan prints lines at half the mask period | [Talbot carpet](talbot-carpet.md?calc=talbot&scenario=dtl) |
| why EUV needs more dose than ArF for the same photon noise | [Photon shot noise](shot-noise.md?calc=shotnoise&scenario=wavelength) |
| why the dose must rise as contacts shrink | [Stochastic failures](stochastic-failures.md?calc=stochastics&scenario=shrink) |
| why a more powerful source adds fewer wafers per hour than expected | [Dose and throughput](throughput.md?calc=throughput&scenario=kilowatt) |
| how much light a train of EUV mirrors passes, and what tilting a mirror costs | [EUV mirrors](euv-mirrors.md?calc=multilayer&scenario=tilted) |
| what an anti-reflective coating does to the swing curve | [Standing waves](thin-film.md?calc=thinfilm&scenario=barc) |
| why resist blur matters more at EUV than at 193 nm | [Resist blur](resist-blur.md?calc=resistblur&scenario=immersion) |
| which patterning scheme reaches a pitch, and how many masks it takes | [Multipatterning](multipatterning.md?calc=multipatterning&scenario=immersion-36) |
| how wavelength, NA, resolution and k₁ of real tools moved over the years | [Tool data explorer](../history/tool-data.md?calc=tools&scenario=k1) |

## How to read an explorer

Every explorer page has the same parts, in the same order:

- **The Status line and the lead** say what closed form the explorer computes. Each is graded
  🔶 Simplified: a teaching toy that runs in your browser, not the Rust engine. The engine's own
  grades are in the [capability matrix](../capability-matrix.md).
- **The figure** under the lead is drawn by a Python script from the same formulas. It stands in
  for the explorer when JavaScript is off and on paper, and it is hidden once the explorer starts.
- **What to try** is a short list of guided experiments: what to set, what to notice and why.
- **The model** gives the formulas and a table that maps each symbol to its control.
- **Verify** checks the toy against published values or a calculation by hand.
- **In the engine** runs the simulator on the same question in a Python example that the
  documentation build executes, checking the printed output on every build, and sets toy and
  engine side by side. Where they differ, rely on the engine.
- **What the toy leaves out** lists the physics the formula ignores, and the engine's grade for
  each piece.

Above each explorer a toolbar offers its guided scenarios as buttons named like the experiments in
"What to try", a Reset button that returns to the opening state, and Copy link. Every change you
make is written into the address bar (`?calc=<name>&…`, or `&scenario=<id>` for a scenario as
chosen), so the link in your browser reopens the explorer as you left it.

## More to explore

- The [tool data page](../history/tool-data.md) in the history section holds the sourced year,
  wavelength, numerical aperture and resolution of every exposure tool the history charts use, with
  an explorer that plots any of them, or λ/NA and the implied k₁, against the year. It is a data
  chart, not a model, and carries no grade.
- The [glossary](../reference/glossary.md) explains the terms the explorers use.
- [Lithography arithmetic](../nodes/litho-math.md) works the resolution and photon formulas for
  every process node, with the same calculators embedded.

**Where next:** [Lithography arithmetic](../nodes/litho-math.md) · [Simulation pipeline](../pipeline.md) · [Getting started](../getting-started.md) · [Capability matrix](../capability-matrix.md)
