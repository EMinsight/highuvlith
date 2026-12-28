---
description: "What a process node is and isn't, the pitches that actually set density, how the transistor went from planar to FinFET to nanosheet to CFET, and which lithography tool prints which layer."
---

# Process Nodes

<p class="huv-lead">A node name is a label, a pitch is a dimension, and the tool follows the pitch.</p>

Five eras of leading-edge logic, from the "90 nm" generation of 2003–2004 to the Ångström-class nodes planned for the 2030s. Every page asks the same three questions: what changed in the transistor, which layers became hard to print, and how the industry printed them anyway.

<!-- huv-index: 2003-2033 -->
1.  **[90 nm to 28 nm](90-to-28nm.md)** · 2003–2014 · 193 nm, dry then immersion

    Strained silicon, high-k/metal gates, and the end of the planar transistor.

2.  **[22 nm to 10 nm](22-to-10nm.md)** · 2011–2019 · 193 nm immersion

    FinFETs and the multipatterning era: LELE, SADP, SAQP, cut masks, pitch walk and overlay budgets.

3.  **[7 nm and 5 nm](7-and-5nm.md)** · 2018–2020 · 193 and 13.5 nm

    Immersion multipatterning versus EUV insertion, EUV single exposure at 30–40 nm pitch, stochastic defects and pellicles.

4.  **[3 nm and 2 nm](3nm-and-2nm.md)** · 2022–2026 · 13.5 nm

    Tight EUV pitches, EUV double patterning, gate-all-around nanosheets and backside power delivery.

5.  **[The Ångström era](angstrom-era.md)** · 2025–2033 · 13.5 nm

    High-NA EUV, CFETs and the roadmap to the 2030s, with production facts, company plans, roadmaps and speculation kept apart.

6.  **[Lithography arithmetic](litho-math.md)** · every generation

    k₁, depth of focus, photons per contact and overlay budgets, worked for each tool, with two calculators.

The wavelength beside each era is the one that printed its tightest layers; dates are as of September 2026. Read the eras in order, or start with the page every one of them cites, [lithography arithmetic](litho-math.md). For how lithography got to 2003, see the [history section](../history/index.md); for what might come after the roadmap, [the future](../future/index.md).

<figure markdown="span">

<picture><source media="(max-width: 600px)" srcset="../assets/images/nodes/node-ladder-narrow-light.svg"><img class="huv-no-zoom" src="../assets/images/nodes/node-ladder-light.svg#gh-light-mode-only" alt="Four lanes against the years 2003 to 2033: transistor type (planar, FinFET 2011, nanosheet 2022, CFET projected 2031), tightest metal pitch per generation from 160 nm (2007) to 23 nm (2022) and IRDS projections to 16 nm, node names 90 to A14, and the critical-layer tool from dry ArF to High-NA EUV."></picture>
<picture><source media="(max-width: 600px)" srcset="../assets/images/nodes/node-ladder-narrow-dark.svg"><img class="huv-no-zoom" src="../assets/images/nodes/node-ladder-dark.svg#gh-dark-mode-only" alt="Four lanes against the years 2003 to 2033: transistor type (planar, FinFET 2011, nanosheet 2022, CFET projected 2031), tightest metal pitch per generation from 160 nm (2007) to 23 nm (2022) and IRDS projections to 16 nm, node names 90 to A14, and the critical-layer tool from dry ArF to High-NA EUV."></picture>

<figcaption><strong>Twenty years of nodes on one ruler.</strong> A node name is a label, the pitch is the dimension, and the tool follows the pitch; rounded reported values for the tightest layers, company-specific where sources differ; hollow marks are projections, and the hatched band covers selected layers only. <em>Reported values, not simulated.</em></figcaption>
</figure>

## What a "node" is, and what it isn't

For decades a node name was a real dimension. Gate length and metal half-pitch were roughly
the same number, and that number became the name of the generation. The two drifted apart as
gate lengths shrank faster than wiring and then stopped shrinking, and the names followed
neither. Since at least the late 1990s a node label has been a generation marker chosen by
the manufacturer, not a measurement: no gate length, gate pitch or metal pitch on a "3 nm"
chip is 3 nm. Companies even rename nodes: at its July 2021 "Intel Accelerated" event Intel
relabelled its 10 nm Enhanced SuperFin process as "Intel 7" and its former 7 nm process as
"Intel 4" [1, 9].

> **Myth: the node name is the feature size.** TSMC's N3E ("3 nm") process is reported with a
> contacted gate pitch of 48 nm and has a tightest metal pitch of 23 nm (the latter from TSMC's
> IEDM 2022 paper [2]). That metal pitch is roughly eight times the node name, and even its
> half-pitch is almost four times larger. Different companies' "same" node can also differ
> substantially: compare the Intel and TSMC rows in the generations table below.

<figure markdown="span">

<picture><source media="(max-width: 600px)" srcset="../assets/images/nodes/pitch-scaling-narrow-light.svg"><img class="huv-no-zoom" src="../assets/images/nodes/pitch-scaling-light.svg#gh-light-mode-only" alt="Log-scale chart, 2003 to 2033: contacted gate pitch falls from 220 nm (Intel 65 nm) to about 45–50 nm and flattens; minimum metal pitch falls from 160 nm (2007) to 23 nm (2022), IRDS points reach 16 nm by 2033; the node name falls from 90 to 1.4 (A14), at 3 nm about 8 times below the metal pitch."></picture>
<picture><source media="(max-width: 600px)" srcset="../assets/images/nodes/pitch-scaling-narrow-dark.svg"><img class="huv-no-zoom" src="../assets/images/nodes/pitch-scaling-dark.svg#gh-dark-mode-only" alt="Log-scale chart, 2003 to 2033: contacted gate pitch falls from 220 nm (Intel 65 nm) to about 45–50 nm and flattens; minimum metal pitch falls from 160 nm (2007) to 23 nm (2022), IRDS points reach 16 nm by 2033; the node name falls from 90 to 1.4 (A14), at 3 nm about 8 times below the metal pitch."></picture>

<figcaption><strong>The metal pitch was 3.6 times the node name at 45 nm; at 3 nm it is 7.7 times.</strong> Before 2014 the points are Intel's published pitches; afterwards bars span the values reported for different companies (Intel 4 and 18A labelled separately), and hollow points are IRDS 2024 projections or announced names. <em>Reported values, not simulated.</em></figcaption>
</figure>

The International Roadmap for Devices and Systems (IRDS) states it plainly: "there is not
yet a consensus on the node naming across different foundries and integrated device
manufacturers" [3]. Its tables therefore carry a physical label next to the marketing one,
**GxxMxx**: G followed by the contacted gate pitch and M followed by the tightest metal pitch,
both in nm (plus /Tn for the number of stacked device tiers). The IRDS 2024 roadmap, for
example, labels its 2025 generation G48M22. Researchers have proposed going further and
replacing node names with measured densities of logic, memory and memory-to-logic connections
(the "LMC" metric of Wong et al., 2020 [4, 5]).

<details markdown="1">
<summary>The generations table: node label, year, transistor, pitches and the critical-layer tool</summary>

Numbers are rounded reported values and vary by company and by source; a dash means we found
no value we could verify (for older nodes, mostly only Intel published its pitches). Each
generation page names its sources. Years are first volume production of the leading
company's process. "Critical-layer tool" is the tool set for the tightest layers only; every
chip also uses KrF and i-line for relaxed layers.

<!-- huv-table: stack -->

| Node label | Year (approx.) | Transistor | CPP / MMP (nm) | Critical-layer tool |
|---|---|---|---|---|
| 90 nm | 2003–2004 | planar; strained Si (Intel) | — / — | ArF (193 nm) introduced for critical layers |
| 65 nm | 2005–2006 | planar, strained Si | 220 (Intel) / — | dry ArF |
| 45 / 40 nm | 2007–2008 | planar; high-k/metal gate at Intel | 160 / 160 (Intel) | dry ArF with line cuts (Intel); immersion in IBM's 45 nm SOI process |
| 32 / 28 nm | 2009–2011 | planar, high-k/metal gate | 112.5 / 112.5 (Intel) | ArF immersion, single exposure |
| 22 / 20 nm | 2011–2014 | FinFET (Intel), planar (TSMC) | 90 / 80 (Intel) | ArF immersion; double patterning at TSMC 20 nm |
| 16 / 14 nm | 2014–2015 | FinFET | 70–90 / 52–67 | SADP (Intel); double patterning (foundries) |
| 10 nm | 2016–2019 | FinFET | 54–68 / 36–51 | SAQP (Intel); triple patterning (Samsung) |
| 7 nm | 2018–2019 | FinFET | 54–57 / 36–40 | immersion multipatterning (TSMC N7); first EUV processes (Samsung 7LPP, TSMC N7+) |
| 5 nm | 2020 | FinFET | 50–57 / 28–36 | EUV on more than ten layers (TSMC N5) |
| 3 nm | 2022–2023 | FinFET (TSMC) / GAA nanosheet (Samsung) | 45–48 (TSMC) / 23 (TSMC N3E) | EUV; some critical layers double patterned on TSMC's first N3 |
| 2 nm class | 2025 | GAA nanosheet; backside power at Intel | ≈ 50 / ≈ 32 (Intel 18A) | EUV; High-NA on selected Intel 18A layers (reported, 2026) |
| Announced | 2026–2029 (plans) | nanosheet; with backside power on TSMC A16 and A12 and on Intel 14A | — / — | EUV; High-NA for Intel 14A, TSMC from 2030 (plans) |
| IRDS 2024 roadmap | 2027–2033 (projection) | nanosheet, then CFET from 2031 | 48 → 44 / 22 → 16 | High-NA EUV (IRDS) |

</details>

## The pitches that set density

<figure markdown="span">

<picture><source media="(max-width: 600px)" srcset="../assets/images/nodes/standard-cell-narrow-light.svg"><img class="huv-no-zoom" src="../assets/images/nodes/standard-cell-light.svg#gh-light-mode-only" alt="Top view of a schematic standard cell: vertical gate lines at the contacted poly pitch, horizontal routing tracks at the minimum metal pitch, power rails top and bottom, pFET and nFET fins; dimension arrows mark CPP, MMP, a six-track cell height and a four-CPP cell width."></picture>
<picture><source media="(max-width: 600px)" srcset="../assets/images/nodes/standard-cell-narrow-dark.svg"><img class="huv-no-zoom" src="../assets/images/nodes/standard-cell-dark.svg#gh-dark-mode-only" alt="Top view of a schematic standard cell: vertical gate lines at the contacted poly pitch, horizontal routing tracks at the minimum metal pitch, power rails top and bottom, pFET and nFET fins; dimension arrows mark CPP, MMP, a six-track cell height and a four-CPP cell width."></picture>

<figcaption><strong>A standard cell is a whole number of gate pitches wide and routing tracks tall.</strong> CPP and MMP set logic density; the cell height is the track count times the metal pitch. <em>Schematic, not to scale.</em></figcaption>
</figure>

Logic density comes from a few repeated distances:

- **Contacted poly pitch (CPP), or contacted gate pitch:** the distance from one transistor gate
  to the next with a source/drain contact between them. A cell is an integer number of CPPs wide.
- **Minimum metal pitch (MMP):** the tightest line-plus-space of the lowest wiring levels (called
  M0, M1 or M2 depending on the company). Cell height is a number of routing *tracks* times a
  metal pitch; a "6-track" cell is six metal pitches tall.
- **Fin pitch and sheet width:** FinFETs place fins on a regular grid, and a transistor's drive
  current comes from its number of fins. Nanosheet transistors replace the fin count with a sheet
  width that can vary.

To first order, cell area scales as CPP × (tracks × MMP). Once pitch scaling slowed, the
industry turned to design-technology co-optimization (DTCO) "scaling boosters" that shrink
cells without shrinking pitches: fewer fins per device, fewer tracks per cell, contacts placed
over the active gate, power rails moved to the back of the wafer, and eventually nFETs stacked
on pFETs. The IRDS 2024 roadmap puts the high-density cell height at 160 nm in 2024, 120 nm in
2025 and 63 nm by 2031, a faster shrink than any pitch in the same table [3].

These pitches are also what lithography has to print. CPP and fin pitch are regular gratings,
which spacer patterning handles well; metal layers mix dense gratings with irregular line ends
and vias, which is where EUV earned its place. The [lithography arithmetic](litho-math.md)
page turns each generation's pitches into the k₁ value each tool would need.

## From planar to CFET

The gate has to switch the channel off hard, and a short channel controlled from one side
leaks. Each architectural step wraps the gate around more of the channel:

<figure markdown="span">

<picture><source media="(max-width: 600px)" srcset="../assets/images/nodes/transistor-evolution-narrow-light.svg"><img class="huv-no-zoom" src="../assets/images/nodes/transistor-evolution-light.svg#gh-light-mode-only" alt="Four schematic transistor cross-sections cut across the channel: planar MOSFET with the gate on top; FinFET with the gate over three sides of two fins; gate-all-around nanosheet with three stacked sheets fully surrounded by gate; CFET with nFET sheets stacked under pFET sheets inside one gate."></picture>
<picture><source media="(max-width: 600px)" srcset="../assets/images/nodes/transistor-evolution-narrow-dark.svg"><img class="huv-no-zoom" src="../assets/images/nodes/transistor-evolution-dark.svg#gh-dark-mode-only" alt="Four schematic transistor cross-sections cut across the channel: planar MOSFET with the gate on top; FinFET with the gate over three sides of two fins; gate-all-around nanosheet with three stacked sheets fully surrounded by gate; CFET with nFET sheets stacked under pFET sheets inside one gate."></picture>

<figcaption><strong>Each architecture gives the gate more control over the channel.</strong> Planar → FinFET → nanosheet, then CFET stacks the two transistor types to save area. highuvlith does not model transistors. <em>Schematic, not to scale.</em></figcaption>
</figure>

<!-- huv-table: stack -->

| Architecture | Gate control | First in volume production | Status |
|---|---|---|---|
| Planar MOSFET (with strain, high-k/metal gate) | one side | decades of production | ended at the leading edge with TSMC's 20 nm (2014) |
| FinFET / tri-gate | three sides of a fin | Intel 22 nm: manufacturing from late 2011, products April 2012 | still used at TSMC's 3 nm |
| Gate-all-around nanosheet (MBCFET, RibbonFET) | all four sides | Samsung 3 nm, 2022; TSMC N2 and Intel 18A, 2025 | leading edge today |
| Complementary FET (CFET), n and p stacked | all sides, two tiers | research demonstrations | IRDS 2024 projects about 2031 [3]; imec about 2033 [6] |

The research lineage is older than the production dates suggest: a fully depleted vertical
"DELTA" transistor was presented by Hitachi researchers at IEDM 1989 [7], and the name *FinFET*
comes from the Berkeley group's 2000 paper on self-aligned double-gate MOSFETs [8].

## Which layers need which tool

A modern chip has dozens of mask layers, and only a handful of them are hard. Simplified, two
questions decide how a layer is printed: how tight its pitch is, and whether the process has EUV.

| Tightest pitch | Printed with | Told in |
|---|---|---|
| above about 80 nm | one exposure: KrF or i-line for relaxed layers, ArF or ArF immersion for critical ones | [90 nm to 28 nm](90-to-28nm.md) |
| below that, no EUV in the process | ArF-immersion multipatterning: SADP or SAQP plus cuts for 1D gratings, LELE or LELELE for contacts, vias and cuts | [22 nm to 10 nm](22-to-10nm.md) |
| down to about 30–36 nm, with EUV | one EUV exposure at NA 0.33 | [7 nm and 5 nm](7-and-5nm.md) |
| below that, with EUV | EUV double patterning, or High-NA EUV at NA 0.55 | [3 nm and 2 nm](3nm-and-2nm.md), [the Ångström era](angstrom-era.md) |

The first limit is optical: [single-exposure immersion stops near 76–80 nm](litho-math.md#why-single-exposure-193i-stops-near-7680-nm-pitch).
The EUV one is what volume production has achieved, set by stochastics rather than optics.

Real process flows are more tangled than this: a company may keep a layer on immersion
multipatterning even when EUV could print it (because the immersion flow is mature and
cheaper), and it may use EUV for a layer immersion could handle if that removes several masks.
The generation pages show how those trade-offs actually played out.

## What highuvlith models on this tour

highuvlith is a lithography *imaging* simulator, so it reproduces the optical part of the
story; it does not model transistors, etch or deposition physics, or 3D mask effects. The
grades below are copied from the [capability matrix](../capability-matrix.md), which is the
authoritative list.

<!-- huv-table: stack -->

| Issue on the tour | In highuvlith | Grade | Matrix row |
|---|---|---|---|
| Contrast versus pitch for each tool generation | partially coherent Hopkins/SOCS aerial image of a thin mask | ✅ Implemented | [Hopkins imaging (factorized TCC/SOCS)](../capability-matrix.md#core-imaging) |
| Water immersion at NA 1.35 | `OpticsConfig.immersion_193i()`, defocus phase in the medium | ✅ Implemented | [Immersion lithography (193i)](../capability-matrix.md#optical-systems) |
| EUV at NA 0.33 and High-NA 0.55 | isotropic wafer-side pupil; 0.2·NA obscuration assumed for High-NA; no anamorphic optics, no mask 3D | 🔶 Simplified | [EUV scanner projection optics](../capability-matrix.md#optical-systems) |
| LELE, SADP and SAQP | LELE as two engine exposures with sub-pixel overlay; SADP/SAQP as spacer geometry | 🔶 Simplified | [Multiple patterning (LELE, SADP, SAQP)](../capability-matrix.md#optimization-and-patterning) |
| Photon shot noise | Poisson counts per pixel from the source wavelength (0.68 photons/nm² per mJ/cm² at 13.5 nm) | ✅ Implemented | [Photon shot noise](../capability-matrix.md#stochastics) |
| Line-edge and line-width roughness | threshold-crossing statistics on noisy images; no resist chemistry | 🔶 Simplified | [LER/LWR Monte Carlo](../capability-matrix.md#stochastics) |
| Transistors, etch, deposition, mask 3D effects | not modelled | — | — |

## Try it in highuvlith

Can a literal 7 nm pitch print? Image equal lines and spaces on an EUV (NA 0.33) system at
the metal pitches of the "7 nm" and "5 nm" generations, then at a pitch equal to the node
name. The first two give a usable image; the literal 7 nm pitch gives none. Its first
diffraction orders land $\lambda/(p \mathrm{NA}) = 13.5/(7 \times 0.33) \approx 5.8$ pupil radii
from the zeroth order, far beyond the $1 + \sigma = 1.9$ that any source point can bridge.

<!-- verify-example -->
```python
import highuvlith as huv

src = huv.SourceConfig.lpp_sn_13nm5(0.9)
opt = huv.OpticsConfig.euv_nxe()          # NA 0.33, unobscured EUV projection pupil
cases = {
    "7 nm-class metal pitch": 40.0,
    "5 nm-class metal pitch": 28.0,
    "a literal 7 nm pitch": 7.0,
}
for label, pitch in cases.items():
    mask = huv.MaskConfig.line_space(pitch / 2, pitch)
    eng = huv.SimulationEngine(src, opt, mask, grid=huv.GridConfig(128, pitch / 16))
    contrast = eng.compute_aerial_image(focus_nm=0.0).image_contrast()
    print(f"{label:24s} pitch {pitch:4.0f} nm  contrast {contrast:.2f}")
```

???+ success "Output"

    ```text
    7 nm-class metal pitch   pitch   40 nm  contrast 0.75
    5 nm-class metal pitch   pitch   28 nm  contrast 0.32
    a literal 7 nm pitch     pitch    7 nm  contrast 0.00
    ```

The 40 nm and 28 nm rows are the two EUV generations of the [7 nm and 5 nm page](7-and-5nm.md),
whose example images the same tool at 36 and 28 nm pitch; thin mask, no resist, EUV projection optics 🔶.

## Key takeaways

- A node name is a generation label, not a dimension. The physically meaningful labels are
  pitches: contacted gate pitch and minimum metal pitch (the IRDS "GxxMxx" notation).
- Cell area scales as CPP × tracks × MMP; since the mid-2010s much of the density gain has
  come from DTCO tricks (fewer tracks, fewer fins, backside power), not only from pitches.
- The transistor evolved to keep the gate in control of ever shorter channels: planar →
  FinFET (2011) → gate-all-around nanosheet (2022–2025) → CFET (projected for the early
  2030s).
- Only a few layers are lithographically hard; for those, the choice between immersion
  multipatterning, EUV and High-NA EUV follows from pitch, pattern type and cost.

**Where next:** [90 nm to 28 nm](90-to-28nm.md) → · [Lithography arithmetic](litho-math.md) · [History](../history/index.md) · [The Future](../future/index.md) · [Capability matrix](../capability-matrix.md)

## References and further reading

1. Intel, "[Intel Accelerates Process and Packaging Innovations](https://www.intc.com/news-events/press-releases/detail/1486/intel-accelerates-process-and-packaging-innovations)",
   26 July 2021 (the new names).
2. S.-Y. Wu et al., "A 3nm CMOS FinFlex™ Platform Technology with Enhanced Power Efficiency and
   Performance for Mobile SoC and High Performance Computing Applications," *IEDM* 2022,
   [doi:10.1109/IEDM45625.2022.10019498](https://doi.org/10.1109/IEDM45625.2022.10019498).
3. IEEE IRDS, *International Roadmap for Devices and Systems, 2024 Edition: More Moore*
   ([pdf](https://irds.ieee.org/images/files/pdf/2024/2024IRDS_MM.pdf),
   [tables](https://irds.ieee.org/images/files/pdf/2024/2024IRDS_MM_Tables.xlsx)): node-naming
   statement, GxxMxx ground rules, cell-height roadmap, CFET timing.
4. H.-S. P. Wong, K. Akarvardar, D. Antoniadis, J. Bokor, C. Hu, T.-J. King-Liu et al.,
   "A Density Metric for Semiconductor Technology," *Proc. IEEE* **108**(4), 478–482 (2020),
   [doi:10.1109/JPROC.2020.2981715](https://doi.org/10.1109/JPROC.2020.2981715).
5. S. K. Moore, "A Better Way to Measure Progress in Semiconductors," *IEEE Spectrum*, 21 July
   2020 ([link](https://spectrum.ieee.org/a-better-way-to-measure-progress-in-semiconductors)).
6. S. K. Moore, "The Next 15 Years of Moore's Law, According to Imec," *IEEE Spectrum*,
   19 May 2026 ([link](https://spectrum.ieee.org/semiconductor-technology-roadmap)): imec's
   roadmap with CFETs from about 2033.
7. D. Hisamoto, T. Kaga, Y. Kawamoto, E. Takeda, "A fully depleted lean-channel transistor
   (DELTA) — a novel vertical ultra thin SOI MOSFET," *IEDM Tech. Dig.* 1989, 833–836,
   [doi:10.1109/IEDM.1989.74182](https://doi.org/10.1109/IEDM.1989.74182).
8. D. Hisamoto et al., "FinFET — a self-aligned double-gate MOSFET scalable to 20 nm,"
   *IEEE Trans. Electron Devices* **47**(12), 2320–2325 (2000),
   [doi:10.1109/16.887014](https://doi.org/10.1109/16.887014).
9. *Semiconductor Digest* on Intel's VLSI 2022 papers
   ([link](https://www.semiconductor-digest.com/intel-has-13-talks-at-the-vlsi-symposia-in-june-including-intel-4/)),
   which gives the former names of Intel 7 and Intel 4.

The generation pages list the company papers, press releases and teardown analyses behind
every row of the table above.
