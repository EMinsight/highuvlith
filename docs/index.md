---
hide:
  - navigation
description: "highuvlith is a lithography simulator that tells you exactly what it computes, from 436 nm to 13.5 nm to X-rays, and a guided tour of how chips have been printed; every capability is graded in one capability matrix."
---

# highuvlith

<p class="huv-lead">A lithography simulator that tells you exactly what it computes — 436 nm to 13.5 nm to X-rays — and a guided tour of how chips have been printed.</p>

<div class="huv-actions" markdown>

[Get started](getting-started.md) · [What does it compute?](capability-matrix.md) · [Start the tour](history/index.md)

</div>

<figure markdown="span">

<picture><source media="(max-width: 600px)" srcset="assets/images/diagrams/spectrum-strip-hero-narrow-light.svg"><img class="huv-no-zoom" src="assets/images/diagrams/spectrum-strip-hero-anim-light.svg#gh-light-mode-only" alt="A horizontal log-wavelength strip from 500 to 0.05 nm coloured by wavelength, with the exposure lines as ticks, the optic each band needs beneath it and the exposure eras pinned at their wavelength with the year their first tool model appears in the data set."></picture>
<picture><source media="(max-width: 600px)" srcset="assets/images/diagrams/spectrum-strip-hero-narrow-dark.svg"><img class="huv-no-zoom" src="assets/images/diagrams/spectrum-strip-hero-anim-dark.svg#gh-dark-mode-only" alt="A horizontal log-wavelength strip from 500 to 0.05 nm coloured by wavelength, with the exposure lines as ticks, the optic each band needs beneath it and the exposure eras pinned at their wavelength with the year their first tool model appears in the data set."></picture>

<figcaption><strong>One axis of light.</strong> Every exposure wavelength lithography has used, the optic each one needed and the year its first tool model appears in the data set (86 tools; years are first tool models, not first use; the 157 nm lens is dashed because no production tool shipped; the log axis is expanded above 100 nm, where the break is marked). <em>Data chart from litho_tools.csv; no model badge.</em></figcaption>
</figure>

highuvlith is a Rust physics engine with Python, CLI, GUI and notebook front ends. It computes
the aerial image of a mask through dry, immersion and EUV optics, lit by any of fourteen source
families, and carries it into resist, development, deep-layer processes and mask optimization.
Its ✅ Implemented models are validated against closed forms and independent numerical references;
nothing is calibrated to wafers: resist parameters are illustrative, the mask is thin, and the engine stops
at the developed resist (etch is 🗺️ Planned).

Every capability carries one of four grades:

<!-- huv-legend:start -->
<!-- huv-table: stack -->
| ✅ Implemented · 44 | 🔶 Simplified · 23 | 🧪 Theoretical · 8 | 🗺️ Planned · 2 |
|---|---|---|---|
| Computed by code, covered by tests, physics validated against analytical results | Runs end-to-end but with documented approximations or reduced dimensionality; the assumption is stated inline wherever the capability is described | Parameterized and runnable, but models speculative physics; outputs are research projections, not validated engineering | Not in code; roadmap only. Never described in prose as if it runs |
<!-- huv-legend:end -->

The [capability matrix](capability-matrix.md#status-taxonomy) holds every grade, and no page
claims more than it. A grade describes the model, not the hardware: a ✅ model of a source
that does not exist is still a model of a source that does not exist.

## Five generations, one pattern

Forty years of lithography reduce to one scaling law: the smallest half-pitch a projection tool
prints is k₁·λ/NA. Hold k₁ fixed and let the published wavelength and numerical aperture of each
generation set the pitch, and the engine draws five images that look alike while the pitch bar
shrinks 12.6× — from a 217 nm pitch under a KrF laser to 17.2 nm under High-NA EUV.

<figure markdown="span">

![Five computed aerial images of equal lines and spaces that look alike: KrF 248 nm at NA 0.80 printing a 217 nm pitch, ArF 193 nm at NA 0.93 (145 nm), ArF immersion NA 1.35 (100 nm), EUV 13.5 nm at NA 0.33 (28.6 nm) and High-NA EUV at NA 0.55 (17.2 nm), all at k1 = 0.35 with contrast about 0.9.](assets/images/sim/home-generations-light.png#gh-light-mode-only)
![Five computed aerial images of equal lines and spaces that look alike: KrF 248 nm at NA 0.80 printing a 217 nm pitch, ArF 193 nm at NA 0.93 (145 nm), ArF immersion NA 1.35 (100 nm), EUV 13.5 nm at NA 0.33 (28.6 nm) and High-NA EUV at NA 0.55 (17.2 nm), all at k1 = 0.35 with contrast about 0.9.](assets/images/sim/home-generations-dark.png#gh-dark-mode-only)

<figcaption><strong>Five generations, one pattern at k<sub>1</sub> = 0.35: the pitch bar shrinks 12.6×, the image barely changes.</strong> Each tile is a computed aerial image of equal lines and spaces (two periods) under an x-dipole (σ<sub>c</sub> ≈ 0.71, pole radius 0.15) at the half-pitch the published λ and NA allow; no tool is modelled. Thin mask, no flare, no resist. <em>Model: Hopkins imaging ✅ · illumination pupil fills ✅ · refractive and immersion optics ✅ · EUV projection optics 🔶 (isotropic pupil, assumed 0.2·NA obscuration at NA 0.55, no mask 3-D).</em></figcaption>
</figure>

## Ask it a process question

Each row names a question a process engineer brings, the page that answers it and the grade of
the model behind the answer, copied from the [capability matrix](capability-matrix.md) rows it uses.

<!-- huv-table: stack -->
| Question | Where it is answered | Grade of the model used |
|---|---|---|
| What is the smallest pitch one exposure prints at my wavelength and NA? | [Lithography arithmetic](nodes/litho-math.md#why-single-exposure-193i-stops-near-7680-nm-pitch) · [resolution explorer](playground/resolution.md) | Closed form; not the engine |
| What does water immersion buy over dry optics at 193 nm? | [Optical systems: immersion](optics.md#immersion) · [The 157 nm detour](history/157nm-detour.md#how-it-ended-20032004) | ✅ Implemented (immersion lithography) |
| How much image contrast survives defocus? | [Getting started, example 4](getting-started.md#4-through-focus) · [Process window](metrics-and-process-window.md#process-window-and-ed-analysis) · explorers: [aerial image](playground/aerial-image.md?calc=aerial&scenario=defocus), [process window](playground/process-window.md?calc=window&scenario=tight) | ✅ Implemented (🔶 process window); the explorers are closed form, not the engine |
| SAQP or EUV for a 36 nm metal pitch? | [7 nm and 5 nm: the trade in numbers](nodes/7-and-5nm.md#immersion-multipatterning-versus-euv-in-numbers) · [multipatterning explorer](playground/multipatterning.md?calc=multipatterning&scenario=immersion-36) | Arithmetic on vendor data; the engine's SAQP is 🔶 Simplified (geometric spacers); the explorer is closed form, not the engine |
| What dose, and how many wafers per hour? | [Sources: dose-limited throughput](sources/index.md#dose-limited-throughput) · [throughput explorer](playground/throughput.md?calc=throughput&scenario=double-dose) | 🔶 Simplified (lumped scanner model); the explorer runs the same model in the browser, not the engine |
| How rough is an edge at this dose? | [The stochastic frontier](future/stochastic-frontier.md#counting-photons) · [Stochastics](research-modules.md#stochastic-shot-noise-dose-jitter-lerlwr) | 🔶 Simplified (✅ photon shot noise) |
| ILT or OPC for a contact array? | [ILT](research-modules.md#ilt-inverse-lithography) · [OPC](research-modules.md#opc-optical-proximity-correction) | ✅ Implemented — both judge the aerial image with a constant-threshold resist |

For a first run, start with [getting started](getting-started.md). The
[simulator index](simulator/index.md) maps every page of the engine, from the
[pipeline](pipeline.md) to [masks](masks.md), [sources](sources/index.md) and
[processes](processes/index.md); the [reference](reference/index.md) holds the [CLI](cli.md),
[TOML configuration](configuration.md), [GUI](gui.md), [Python API](python-api.md) and the
[glossary](reference/glossary.md), and the
[notebooks](../examples/notebooks/01_quickstart_aerial.ipynb) run the same engine with plots.

## Choose your path

<div class="grid cards huv-cards" markdown>

-   **Learn**

    ---

    <span class="huv-swatch huv-swatch--history"></span>How chips have been printed, from the printing stone to High-NA EUV, with sourced tool data and the physics of every step.

    [Start the tour →](history/index.md)

-   **Try**

    ---

    <span class="huv-swatch huv-swatch--euv"></span>Explorers in your browser, one textbook formula each: imaging, photons and dose, films and resist, multiple patterning. Teaching toys, each set beside the engine.

    [Open the playground →](playground/index.md)

-   **Run**

    ---

    <span class="huv-swatch huv-swatch--f2"></span>The engine, stage by stage, with the exactness of every stage stated; install it and run a first image.

    [Simulator →](simulator/index.md)

-   **Check**

    ---

    <span class="huv-swatch huv-swatch--xray"></span>Every capability graded in one table; nothing on the site claims more than it.

    [Capability matrix →](capability-matrix.md)

</div>

## Try it in your browser

The [playground](playground/index.md) puts one textbook formula at a time under your controls:
move a slider and the plot, the readouts and a table follow, and named scenarios walk you
through what to notice. Each explorer is a 🔶 teaching toy, not the engine; its page checks it
against published values and runs the engine on the same question.

<div class="grid cards huv-cards" markdown>

-   **Imaging**

    ---

    What a lens can print, and what focus does to it.

    [Resolution and depth of focus](playground/resolution.md) · [Aerial image](playground/aerial-image.md) · [Process window](playground/process-window.md)

-   **Light and dose**

    ---

    How many photons a dose delivers, how often too few arrive, and what dose costs in wafers.

    [Photon shot noise](playground/shot-noise.md) · [Stochastic failures](playground/stochastic-failures.md) · [Dose and throughput](playground/throughput.md)

-   **Films and resist**

    ---

    What the film stack and the resist do to the image the optics delivered.

    [Standing waves](playground/thin-film.md) · [Resist blur](playground/resist-blur.md)

-   **Patterning**

    ---

    Which scheme reaches a pitch, at how many masks.

    [Multipatterning](playground/multipatterning.md) · [All explorers →](playground/index.md)

</div>

## Explore lithography

<div class="grid cards huv-cards" markdown>

-   **History** · 1796–2026

    ---

    <span class="huv-swatch huv-swatch--history"></span>From a Munich printing stone to High-NA EUV scanners: contact printing, projection steppers, excimer lasers, the 157 nm detour, immersion, multiple patterning and the road to EUV, told with sourced tool data.

    [Read the history →](history/index.md) · [The road to EUV →](history/euv.md)

-   **Process nodes** · 2003–2030s

    ---

    <span class="huv-swatch huv-swatch--nodes"></span>From the 90 nm generation to the Ångström era: what changed in the transistor, which layers became hard to print, how they were printed anyway, and why node names are labels.

    [Tour the nodes →](nodes/index.md) · [Lithography arithmetic →](nodes/litho-math.md)

-   **The future** · 2026 and beyond

    ---

    <span class="huv-swatch huv-swatch--future"></span>High-NA and Hyper-NA EUV, beyond-EUV wavelengths, accelerator light sources, the stochastic frontier, alternatives to projection and quantum schemes, each rated for readiness.

    [Look ahead →](future/index.md) · [High-NA and Hyper-NA →](future/high-na-and-hyper-na.md)

</div>

## How resolution scales

The smallest half-pitch a projection scanner can print, and the focus range it can hold,
follow the Rayleigh scaling laws

```math
R = k_1 \frac{\lambda}{\mathrm{NA}}, \qquad \mathrm{DOF} = k_2 \frac{\lambda}{\mathrm{NA}^2}
```

where λ is the exposure wavelength, NA the numerical aperture of the projection lens,
and k₁, k₂ process factors. There are three levers: a shorter wavelength, a larger NA,
and a smaller k₁, which resolution-enhancement techniques push down towards its
single-exposure floor of k₁ = 0.25 for dense lines. The floor is geometry: a grating's
diffraction orders sit at m/(2k₁) in pupil units, and an image needs at least two of them
inside the lens.

<figure markdown="span">

![Animated pupil diagram: the orders of a 1:1 grating slide outward as k1 falls from 1.0 to 0.28 under a sigma 0.7 fill and the image contrast beneath drops to zero at k1 = 0.29; a matched dipole then keeps two-beam contrast down to the 0.25 limit, where pole and order sit on opposite rims.](assets/images/diagrams/pupil-orders-anim-light.svg#gh-light-mode-only)
![Animated pupil diagram: the orders of a 1:1 grating slide outward as k1 falls from 1.0 to 0.28 under a sigma 0.7 fill and the image contrast beneath drops to zero at k1 = 0.29; a matched dipole then keeps two-beam contrast down to the 0.25 limit, where pole and order sit on opposite rims.](assets/images/diagrams/pupil-orders-anim-dark.svg#gh-dark-mode-only)

<figcaption><strong>Where the k₁ limits come from.</strong> Orders of a 1:1 grating sit at m/(2k₁) in pupil units; a conventional fill of radius σ keeps imaging until the ±1 orders leave the support circle at k₁ = 1/(2(1+σ)); a dipole at σ_c = λ/(2pNA) keeps two-beam imaging down to k₁ = 0.25, where pole and order sit on opposite rims. The contrast strip is the closed-form 1-D toy; the support circle is the engine's (1+σ)·NA/λ rule. <em>Closed form and geometry; not the engine. No model badge.</em></figcaption>
</figure>

Each lever has its price — the depth of focus shrinks with NA², which is one reason every new
generation is harder than the last. The scanners that carried each generation sit at nearly
the same k₁:

<!-- huv-table: stack -->
| Scanner class (example) | λ (nm) | NA | λ / NA (nm) | Quoted resolution (nm) | Implied k₁ |
|---|---:|---:|---:|---:|---:|
| [KrF dry](history/excimer-duv.md) (ASML NXT:870) | 248 | 0.80 | 310 | 110 | 0.35 |
| [ArF dry](history/excimer-duv.md) (ASML NXT:1470) | 193 | 0.93 | 208 | 57 | 0.27 |
| [ArF immersion](history/immersion-multipatterning.md) (ASML NXT:2000i) | 193 | 1.35 | 143 | 38 | 0.27 |
| [EUV](history/euv.md) (ASML NXE) | 13.5 | 0.33 | 41 | 13 | 0.32 |
| [High-NA EUV](future/high-na-and-hyper-na.md) (ASML EXE) | 13.5 | 0.55 | 25 | 8 | 0.33 |

NA and resolution are the manufacturer's published figures ([references](#references)); the
implied k₁ = R · NA / λ treats the quoted resolution as a half-pitch, as
[lithography arithmetic](nodes/litho-math.md) explains. Recompute any row, or try your own
numbers, in the [resolution explorer](playground/resolution.md).

The engine's [optics presets](optics.md) take the same two NA steps; the charts below sweep
pitch with conventional σ 0.9 illumination, while the single-pitch results in the
[capability matrix](capability-matrix.md#optical-systems) use other fills, so their numbers
differ.

<div class="huv-compare" markdown>

<figure markdown="span">

![Contrast versus half-pitch for a dry 157 nm lens at NA 0.85, a dry 193 nm lens at NA 0.93 and 193 nm water immersion at NA 1.35: immersion keeps imaging down to about 38 nm half-pitch, the dry 157 nm lens only to about 49 nm and dry 193 nm to about 55 nm.](assets/images/sim/site/site-why-immersion-light.png#gh-light-mode-only)
![Contrast versus half-pitch for a dry 157 nm lens at NA 0.85, a dry 193 nm lens at NA 0.93 and 193 nm water immersion at NA 1.35: immersion keeps imaging down to about 38 nm half-pitch, the dry 157 nm lens only to about 49 nm and dry 193 nm to about 55 nm.](assets/images/sim/site/site-why-immersion-dark.png#gh-dark-mode-only)

<figcaption><strong>The comparison that ended the 157 nm programme.</strong> Contrast of 1:1 lines against half-pitch for dry 157 nm at NA 0.85, dry 193 nm at NA 0.93 and 193 nm water immersion at NA 1.35 (σ 0.9, 2 % flare, scalar). Dotted: each tool's k<sub>1</sub> = 0.25 half-pitch (the image vanishes just above it, at λ/(2NA·1.9)); dashed: the 45 nm example. <em>Model: Hopkins imaging ✅ · immersion lithography ✅ (water n = 1.437; no polarization in this chart).</em></figcaption>
</figure>

<figure markdown="span">

![Contrast versus pitch from 12 to 40 nm for 0.33 and 0.55 NA EUV optics with a tin plasma source: the 0.33 NA curve reaches zero near 22 nm pitch, the 0.55 NA curve near 13 nm.](assets/images/sim/site/site-euv-nxe-vs-high-na-light.png#gh-light-mode-only)
![Contrast versus pitch from 12 to 40 nm for 0.33 and 0.55 NA EUV optics with a tin plasma source: the 0.33 NA curve reaches zero near 22 nm pitch, the 0.55 NA curve near 13 nm.](assets/images/sim/site/site-euv-nxe-vs-high-na-dark.png#gh-dark-mode-only)

<figcaption><strong>Resolution at NA 0.33 against NA 0.55.</strong> Contrast of 1:1 lines against pitch through the simulator's EUV presets (Sn LPP, conventional σ 0.9, two-period commensurate fields): isotropic pupil — the anamorphic 4×/8× magnification is not modelled — with a 0.2·NA central obscuration assumed for High-NA; thin mask (no mask-3D shadowing), no flare. <em>Model: Hopkins imaging ✅ · EUV projection optics 🔶 (obscuration assumed).</em></figcaption>
</figure>

</div>

**Where next:** [Getting started](getting-started.md) · [Capability matrix](capability-matrix.md) · [History](history/index.md) · [Contributing](https://github.com/sonoransun/highuvlith/blob/main/CONTRIBUTING.md)

## References

- ASML, [TWINSCAN NXT:870](https://www.asml.com/en/products/duv-lithography-systems/twinscan-nxt870) &mdash; KrF (248 nm), variable NA 0.55–0.80, resolution at and below 110 nm.
- ASML, [TWINSCAN NXT:1470](https://www.asml.com/en/products/duv-lithography-systems/twinscan-nxt1470) &mdash; ArF dry, variable NA 0.70–0.93, production resolution down to 57 nm.
- ASML, [TWINSCAN NXT:2000i](https://www.asml.com/en/products/duv-lithography-systems/twinscan-nxt2000i) &mdash; ArF immersion, NA 1.35, resolution down to 38 nm (dipole illumination).
- ASML, [EUV lithography systems](https://www.asml.com/en/products/euv-lithography-systems) &mdash; NXE systems NA 0.33 with 13 nm resolution; EXE (High-NA) systems NA 0.55 with 8 nm resolution.
