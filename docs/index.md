---
hide:
  - navigation
  - toc
description: "highuvlith is a lithography simulator that tells you exactly what it computes, from 436 nm to 13.5 nm to X-rays, and a guided tour of how chips have been printed; every capability is graded in one capability matrix."
---

<div class="huv-hero" markdown>
<div class="huv-hero__text" markdown>

<p class="huv-kicker">highuvlith · lithography, computed and explained</p>

# How small can light print?

<p class="huv-lead">Every chip starts as light through a lens, and every generation of machines found a way to draw it finer. highuvlith computes that light, from 436 nm lamps to 13.5 nm EUV and X-rays, and tells you exactly what it computes.</p>

The engine is written in Rust, with Python, CLI, GUI and notebook front ends. Around it: a tour of lithography from the printing stone to High-NA EUV, explorers that run in your browser, and one table that grades every model.

<div class="huv-actions" markdown>

[Start the tour](history/index.md) · [Open the playground](playground/index.md) · [Run the engine](getting-started.md)

</div>

</div>
<div class="huv-hero__bench" markdown>

<p class="huv-kicker">One micrometre of wafer</p>

<!-- huv-table: bench -->
| Light | λ (nm) | NA | Half-pitch at k₁ = 0.35 |
|---|---:|---:|---:|
| g-line lamp, 1978 | 436 | 0.28 | 545 nm |
| i-line lamp | 365 | 0.63 | 203 nm |
| KrF laser | 248 | 0.80 | 109 nm |
| ArF laser | 193 | 0.93 | 73 nm |
| ArF through water | 193 | 1.35 | 50 nm |
| EUV | 13.5 | 0.33 | 14 nm |
| High-NA EUV | 13.5 | 0.55 | 8.6 nm |

Lines and spaces at the smallest half-pitch k₁·λ/NA; each NA is a real tool's ([tool data](history/tool-data.md)). Textbook formula, not the engine: [take it apart in the resolution explorer](playground/resolution.md).

</div>
</div>

<figure markdown="span">

<picture><source media="(max-width: 600px)" srcset="assets/images/diagrams/spectrum-strip-hero-narrow-light.svg"><img class="huv-no-zoom" src="assets/images/diagrams/spectrum-strip-hero-anim-light.svg#gh-light-mode-only" alt="A spectrum from 500 to 0.05 nm on a log axis, the exposure lines glowing at their wavelengths: mercury g, h and i, KrF, ArF, F₂, Ar₂, EUV, beyond-EUV and the X-rays of LIGA. Rows beneath give the year each line's first tool model appears and the optic each band needs, from lenses to mirrors to none."></picture>
<picture><source media="(max-width: 600px)" srcset="assets/images/diagrams/spectrum-strip-hero-narrow-dark.svg"><img class="huv-no-zoom" src="assets/images/diagrams/spectrum-strip-hero-anim-dark.svg#gh-dark-mode-only" alt="A spectrum from 500 to 0.05 nm on a log axis, the exposure lines glowing at their wavelengths: mercury g, h and i, KrF, ArF, F₂, Ar₂, EUV, beyond-EUV and the X-rays of LIGA. Rows beneath give the year each line's first tool model appears and the optic each band needs, from lenses to mirrors to none."></picture>

<figcaption><strong>One axis of light.</strong> The exposure wavelengths of lithography, used and proposed, the optic each one needs and the year of its first tool model, where the data set has one (86 tools; first models, not first use; the 157 nm lens is dashed because no production tool shipped; the log axis is expanded above 100 nm, where the break is marked). <em>Reported values from litho_tools.csv, not simulated.</em></figcaption>
</figure>

## Five generations, one pattern

highuvlith computes the aerial image of a mask through dry, immersion and EUV optics, lit by any of fourteen source families, and carries it into resist, development, deep-layer processes and mask optimization.

Forty years of lithography reduce to one scaling law: the smallest half-pitch a projection tool prints is k₁·λ/NA. Hold k₁ fixed, let the published wavelength and numerical aperture of each generation set the pitch, and the engine draws five images that look alike while the pitch shrinks 12.6×, from 217 nm under a KrF laser to 17.2 nm under High-NA EUV. [Lithography arithmetic](nodes/litho-math.md) takes the law apart.

<figure markdown="span">

<picture><source media="(max-width: 600px)" srcset="assets/images/sim/home-generations-narrow-light.svg"><img class="huv-no-zoom" src="assets/images/sim/home-generations-light.svg#gh-light-mode-only" alt="Five computed aerial images of equal lines and spaces that look alike: KrF 248 nm at NA 0.80 printing a 217 nm pitch, ArF 193 nm at NA 0.93 (146 nm), ArF immersion NA 1.35 (100 nm), EUV 13.5 nm at NA 0.33 (28.6 nm) and High-NA EUV at NA 0.55 (17.2 nm), all at k1 = 0.35 with contrast about 0.9."></picture>
<picture><source media="(max-width: 600px)" srcset="assets/images/sim/home-generations-narrow-dark.svg"><img class="huv-no-zoom" src="assets/images/sim/home-generations-dark.svg#gh-dark-mode-only" alt="Five computed aerial images of equal lines and spaces that look alike: KrF 248 nm at NA 0.80 printing a 217 nm pitch, ArF 193 nm at NA 0.93 (146 nm), ArF immersion NA 1.35 (100 nm), EUV 13.5 nm at NA 0.33 (28.6 nm) and High-NA EUV at NA 0.55 (17.2 nm), all at k1 = 0.35 with contrast about 0.9."></picture>

<figcaption><strong>Five generations, one pattern at k<sub>1</sub> = 0.35: the pitch shrinks 12.6×, the image barely changes.</strong> Each tile is a computed aerial image of equal lines and spaces (two periods, contrast 0.90) under an x-dipole (σ<sub>c</sub> ≈ 0.71, pole radius 0.15) at the half-pitch the published λ and NA allow; no tool is modelled. Thin mask, no flare, no resist. <em>Model: Hopkins imaging ✅ · illumination pupil fills ✅ · refractive and immersion optics ✅ (water n = 1.437) · EUV projection optics 🔶 (isotropic pupil, assumed 0.2·NA obscuration at NA 0.55, no mask 3D).</em></figcaption>
</figure>

## Every number says how far to trust it

Every capability carries one of four grades. The ✅ Implemented models are validated against closed forms and independent numerical references; nothing is calibrated to wafers: resist parameters are illustrative, the mask is thin, and the engine stops at the developed resist (etch is 🗺️ Planned).

<!-- huv-legend:start -->
<!-- huv-table: stack -->
| ✅ Implemented · 44 | 🔶 Simplified · 23 | 🧪 Theoretical · 8 | 🗺️ Planned · 2 |
|---|---|---|---|
| Computed by code, covered by tests, physics validated against analytical results | Runs end-to-end but with documented approximations or reduced dimensionality; the assumption is stated inline wherever the capability is described | Parameterized and runnable, but models speculative physics; outputs are research projections, not validated engineering | Not in code; roadmap only. Never described in prose as if it runs |
<!-- huv-legend:end -->

The [capability matrix](capability-matrix.md#status-taxonomy) holds every grade, and no page claims more than it. A grade describes the model, not the hardware: a ✅ model of a source that does not exist is still a model of a source that does not exist.

## Run it

highuvlith is not on PyPI yet: you build it from source, with Python 3.10 to 3.14 and a Rust toolchain. After that a first image is one call, and the command line and the GUI run the same case. [Getting started](getting-started.md) walks through every front end.

<div class="huv-beside" markdown>
<div markdown>

```bash
git clone https://github.com/sonoransun/highuvlith
cd highuvlith
python -m venv .venv && source .venv/bin/activate
pip install maturin numpy
maturin develop --release
```

<!-- verify-example -->
```python
import highuvlith as huv

# 65 nm lines, 180 nm pitch, F₂ laser at 157.63 nm
image = huv.simulate_line_space(65.0, 180.0, na=0.75)
print(f"contrast {image.contrast:.3f}")
print(f"NILS {image.nils:.2f}")
print(f"printed line {image.cd_nm:.1f} nm")
```

???+ success "Output"

    ```text
    contrast 0.454
    NILS 0.65
    printed line 41.2 nm
    ```

</div>

<figure markdown="span">

<picture><source media="(max-width: 600px)" srcset="assets/images/sim/home-first-run-narrow-light.svg"><img class="huv-no-zoom" src="assets/images/sim/home-first-run-light.svg#gh-light-mode-only" alt="The code example's result drawn on one x axis: a mask with 65 nm lines on a 180 nm pitch, the aerial image it forms at the wafer, and the intensity along x, which falls below the 0.3 threshold over 41.2 nm; contrast 0.454, NILS 0.65."></picture>
<picture><source media="(max-width: 600px)" srcset="assets/images/sim/home-first-run-narrow-dark.svg"><img class="huv-no-zoom" src="assets/images/sim/home-first-run-dark.svg#gh-dark-mode-only" alt="The code example's result drawn on one x axis: a mask with 65 nm lines on a 180 nm pitch, the aerial image it forms at the wafer, and the intensity along x, which falls below the 0.3 threshold over 41.2 nm; contrast 0.454, NILS 0.65."></picture>

<figcaption><strong>What that call returns, drawn.</strong> The mask, its image at the wafer and the intensity along one cut, on one x axis: the 65 nm line of the mask prints 41.2 nm wide, where the light stays under the 0.3 threshold. F<sub>2</sub> laser at 157.63 nm, NA 0.75, σ 0.7. <em>Model: Hopkins imaging (factorized TCC/SOCS) ✅; thin mask, 2 % uniform flare, no resist.</em></figcaption>
</figure>

</div>

## Ask it a process question

Each row names a question a process engineer brings, the page that answers it and the grade of the model behind the answer, copied from the [capability matrix](capability-matrix.md) rows it uses. An explorer computes a closed-form model in your browser, not the engine.

<!-- huv-table: stack -->
| Question | Answered on | Model grade |
|---|---|---|
| What is the smallest pitch one exposure prints at my wavelength and NA? | [Lithography arithmetic](nodes/litho-math.md#why-single-exposure-193i-stops-near-7680-nm-pitch) · [resolution explorer](playground/resolution.md) | Closed form; not the engine |
| What does water immersion buy over dry optics at 193 nm? | [Optical systems: immersion](optics.md#immersion) · [The 157 nm detour](history/157nm-detour.md#how-it-ended-20032004) | ✅ Implemented (immersion lithography) |
| How much image contrast survives defocus? | [Getting started, example 4](getting-started.md#4-through-focus) · [Process window](metrics-and-process-window.md#process-window-and-ed-analysis) · explorers: [aerial image](playground/aerial-image.md?calc=aerial&scenario=defocus), [process window](playground/process-window.md?calc=window&scenario=tight) | ✅ Implemented (🔶 process window) |
| SAQP or EUV for a 36 nm metal pitch? | [7 nm and 5 nm: the trade in numbers](nodes/7-and-5nm.md#immersion-multipatterning-versus-euv-in-numbers) · [multipatterning explorer](playground/multipatterning.md?calc=multipatterning&scenario=immersion-36) | Arithmetic on vendor data; the engine's SAQP is 🔶 Simplified (geometric spacers) |
| What dose, and how many wafers per hour? | [Sources: dose-limited throughput](sources/index.md#dose-limited-throughput) · [throughput explorer](playground/throughput.md?calc=throughput&scenario=double-dose) | 🔶 Simplified (lumped scanner model) |
| How rough is an edge at this dose? | [The stochastic frontier](future/stochastic-frontier.md#counting-photons) · [Stochastics](research-modules.md#stochastic-shot-noise-dose-jitter-lerlwr) | 🔶 Simplified (✅ photon shot noise) |
| ILT or OPC for a contact array? | [ILT](research-modules.md#ilt-inverse-lithography) · [OPC](research-modules.md#opc-optical-proximity-correction) | ✅ Implemented — both judge the aerial image with a constant-threshold resist |

## What there is to read

Four ways in: read how it was done, move a slider, run the engine, or check the claims.

### Learn

<!-- huv-index -->
1.  **[History](history/index.md)** · 1796–2025

    From a Munich printing stone to High-NA EUV scanners: contact printing, projection steppers, excimer lasers, the 157 nm detour, immersion and [the road to EUV](history/euv.md), told with sourced tool data.

2.  **[Process Nodes](nodes/index.md)** · 2003–2033

    From the 90 nm generation to the Ångström era: what changed in the transistor, which layers became hard to print, how they were printed anyway, and why node names are labels.

3.  **[The Future](future/index.md)** · 2026 and beyond

    High-NA and Hyper-NA EUV, beyond-EUV wavelengths, accelerator light sources, the stochastic frontier, alternatives to projection and quantum schemes, each rated for readiness.

### Try

<!-- huv-index -->
4.  **[Playground](playground/index.md)** · 12 explorers in your browser

    One textbook formula at a time under your controls: [resolution](playground/resolution.md), [aerial image](playground/aerial-image.md), [process window](playground/process-window.md), [shot noise](playground/shot-noise.md), [throughput](playground/throughput.md), [standing waves](playground/thin-film.md), [multipatterning](playground/multipatterning.md) and more. Teaching toys, not the engine; each page checks its toy against published values and runs the engine on the same question.

### Run

<!-- huv-index -->
5.  **[Getting started](getting-started.md)** · Python, CLI, GUI, notebooks

    From a clone to a first aerial image on every front end; the [notebooks](../examples/notebooks/01_quickstart_aerial.ipynb) run the same engine with plots.

6.  **[Simulator](simulator/index.md)** · the engine, stage by stage

    The [pipeline](pipeline.md), [optics](optics.md) and [masks](masks.md), fourteen [source families](sources/index.md) and eight [process pages](processes/index.md), with the exactness of every stage stated.

7.  **[Reference](reference/index.md)** · to look things up

    The [CLI](cli.md), the [TOML configuration](configuration.md), the [GUI](gui.md), the [Python API](python-api.md) and a [glossary](reference/glossary.md) of 150 terms.

### Check

<!-- huv-index -->
8.  **[Capability matrix](capability-matrix.md)** · every grade

    Every capability graded in one table; nothing on the site claims more than it.

9.  **[Roadmap](roadmap.md)** · 🗺️ Planned

    What is missing, what it would unblock, and what bounds it today. To add a piece of it, start with [Contributing](https://github.com/sonoransun/highuvlith/blob/main/CONTRIBUTING.md).
