---
description: "2018–2020: immersion multipatterning versus EUV insertion, EUV single exposure at 30–40 nm pitch, photon shot noise and stochastic defects, pellicles and reflective masks."
---

# 7 nm and 5 nm

<p class="huv-lead">Chapter 3 of 5 — After decades of development, EUV entered volume production between 2018 and 2020. The tightest metal pitches had reached about 40 nm by 2018 and about 28–30 nm by 2020. On an ArF-immersion scanner those pitches mean spacer quadruple patterning plus cut masks, or four litho-etch passes; on an EUV scanner (13.5 nm, NA 0.33) the optics could print them in one exposure, at k₁ = 0.49 and 0.34–0.37. The industry also learned what EUV costs: a tin-plasma light source, all-reflective optics and masks, vacuum, and a new enemy, photon shot noise.</p>

<figure markdown="span">

<picture><source media="(max-width: 600px)" srcset="../assets/images/nodes/node-ladder-7-and-5nm-narrow-light.svg"><img class="huv-no-zoom" src="../assets/images/nodes/node-ladder-7-and-5nm-light.svg#gh-light-mode-only" alt="The node ruler of the section index with the years 2018–2020 highlighted and the rest dimmed: transistor type, tightest metal pitch, node name and critical-layer tool against the year."></picture>
<picture><source media="(max-width: 600px)" srcset="../assets/images/nodes/node-ladder-7-and-5nm-narrow-dark.svg"><img class="huv-no-zoom" src="../assets/images/nodes/node-ladder-7-and-5nm-dark.svg#gh-dark-mode-only" alt="The node ruler of the section index with the years 2018–2020 highlighted and the rest dimmed: transistor type, tightest metal pitch, node name and critical-layer tool against the year."></picture>

<figcaption><strong>You are here: 2018–2020.</strong> This chapter's years on the node ruler of the section index. <em>Reported values, not simulated.</em></figcaption>
</figure>

## At a glance

<!-- huv-table: stack -->

| Process | Volume production | Transistor | CPP | MMP | Critical-layer patterning |
|---|---|---|---|---|---|
| TSMC N7 | 2018 | FinFET | 57 or 64 nm | 40 nm | ArF immersion only: SAQP for fins, SADP for gates and M0 (reported) |
| Samsung 7LPP | Wafer production from October 2018; first product 2019 | FinFET | ≈ 54 nm | ≈ 36 nm EUV metal (reported) | EUV on metal layers; 44 nm-pitch layers still quadruple-patterned (reported) |
| TSMC N7+ | Q2 2019 | FinFET | — | — | EUV on up to 4 layers (reported) |
| TSMC N6 | 2020 | FinFET | — | — | More EUV than N7+; 18 % higher logic density than N7 |
| TSMC N5 | 2020 | FinFET | ≈ 50–51 nm (reported) | ≈ 28–30 nm (reported) | EUV on more than ten layers; 30 nm M0 double patterned (ASML, 2020) |
| Intel 4 | 2023 | FinFET | 50 nm | 30 nm | Intel's first EUV process; EUV on selected lower metal and via layers, 30 nm M0 by immersion multipatterning (reported) |

*Pitches are rounded reported values (company papers, teardowns and press reports [1, 2]); a dash means no value we could verify. N7's 64 nm gate pitch is that of its high-performance cells. The [arithmetic page](litho-math.md) gives the k₁ each tool needed at these pitches.*

## Two roads to 7 nm

The 7 nm generation was built both ways. TSMC says it was the first foundry to start 7 nm
volume production, in 2018 [3], and it did so without EUV.

On 18 October 2018 Samsung announced
that it had "started wafer production" of its EUV-based 7LPP process, arguing that where ArF
"can require up to 4 masks" for a layer, EUV needs one, so that 7LPP "can reduce the total
number of masks by about 20%" [4]; its first EUV product was the Galaxy Note10 in 2019. TSMC's N7+
entered volume production in the second quarter of 2019, and TSMC calls it "the industry's
first commercially available Extreme Ultraviolet (EUV) lithography technology" [5]. Both companies
shipped their first EUV-made products in 2019.

Intel reached EUV with Intel 4, whose VLSI 2022
paper reports a 50 nm gate pitch, 30 nm fin pitch and 30 nm minimum metal pitch [6, 7], with EUV
"used extensively to simplify the process flow" [6].

## Immersion multipatterning versus EUV, in numbers

For a 36–40 nm metal pitch the trade looks like this ([arithmetic](litho-math.md)):

<!-- huv-table: stack -->

| Aspect | ArF immersion (NA 1.35) | EUV (NA 0.33) |
|---|---|---|
| k₁ for one exposure | 0.13–0.14: impossible | 0.44–0.49: comfortable |
| How the layer is made | SAQP (mandrel at 4× pitch, k₁ ≈ 0.5) + cut and via masks, or LE³ (LELELE) | Single exposure (plus cuts or vias as needed) |
| Two-dimensional shapes | Only through extra cut/block masks | Printed directly, within limits |
| Scanner throughput (vendor spec) [8] | ≥ 275–330 wafers/h (NXT:2000i, NXT:1980Fi) | ≥ 125 wafers/h at 20 mJ/cm² (NXE:3400B); ≥ 135 at 30 mJ/cm² (NXE:3400C) |
| Main risks | Cost and cycle time of many steps, overlay of cuts, pitch walk | Source power and uptime, stochastic defects, masks and pellicles |

**Explore it:** the playground's [multipatterning explorer](../playground/multipatterning.md?calc=multipatterning&scenario=immersion-36),
a browser teaching toy, works this table for any pitch: which schemes reach 36 nm on immersion,
and [on EUV](../playground/multipatterning.md?calc=multipatterning&scenario=euv-36), and how many
masks each takes.

Neither column wins everywhere. EUV replaces several immersion exposures, depositions and
etches with one exposure, and the IRDS describes it as "a remedy to pattern tight ground rules
in fewer process steps" [9]. But each EUV exposure is slower (see the throughput row, and the
[dose–throughput chart](../future/stochastic-frontier.md#dose-throughput-and-money) of the stochastic frontier), so a
layer moves to EUV only when it removes enough steps to pay for that. That is why EUV entered
layer by layer (up to 4 layers on N7+, more on N6 [1], more than ten on N5 [2]) rather than all at
once, and why fins stayed on immersion SAQP even at 5 nm.

## Single exposure at 30–40 nm pitch

TSMC's N5 entered risk production in April 2019 [10] and volume production in 2020 [3]. Its IEDM 2019
paper describes a platform "featuring full-fledged EUV" [11]: according to reports of the paper and
its presentation [12], more than ten EUV layers, each replacing more than three immersion layers
(the paper says more than four) at the cut, contact, via and metal masking steps, with a total
mask count several masks lower than 7 nm. Its gate pitch is reported at about 50–51 nm and its
tightest metal pitch at about 28–30 nm [2], and ASML reported in 2020 that a 5 nm M0 layer at 30 nm
pitch needed double patterning [13].

That is the practical edge of 0.33-NA EUV. Optically, ASML specifies 13 nm half-pitch (26 nm
pitch, k₁ = 0.32) [8]. In production the limit is set earlier by stochastics: an industry white paper
by Fractilia puts the stochastic limit of high-volume processes at 16–18 nm half-pitch (32–36 nm
pitch) [14], imec and Synopsys anticipated double patterning from about 34 nm pitch [13], and, according to
Lam Research, 28 nm pitch direct printing was qualified at imec only in 2025, with a new dry
resist [15].

A reasonable summary: about 30–36 nm pitch in single exposure in volume production; below
roughly 28–30 nm, double patterning or High-NA.

### Try it in highuvlith

EUV single exposure at 36 nm and 28 nm pitch: both print on a 0.33-NA EUV system; the
contrast drop from 36 to 28 nm pitch is the optical part of the story (the stochastic part
comes next). With σ = 0.9 the optical cut-off is $\lambda / (\mathrm{NA} (1+\sigma)) \approx 21.5$ nm.

<!-- verify-example -->
```python
import highuvlith as huv

src = huv.SourceConfig.lpp_sn_13nm5(0.9)
opt = huv.OpticsConfig.euv_nxe()                      # NA 0.33, unobscured
for pitch in (36.0, 28.0):
    mask = huv.MaskConfig.line_space(pitch / 2, pitch)
    eng = huv.SimulationEngine(src, opt, mask, grid=huv.GridConfig(128, pitch / 16))
    k1 = pitch / 2 * 0.33 / 13.5
    contrast = eng.compute_aerial_image().image_contrast()
    print(f"{pitch:.0f} nm pitch  k1 = {k1:.2f}  contrast = {contrast:.2f}")
```

???+ success "Output"

    ```text
    36 nm pitch  k1 = 0.44  contrast = 0.64
    28 nm pitch  k1 = 0.34  contrast = 0.32
    ```

Thin mask, no resist, isotropic pupil: the EUV projection optics are a 🔶 Simplified model
([matrix](../capability-matrix.md#optical-systems)); the numbers say what the optics allow,
not what a resist prints.

## Stochastics: when photons run out

An EUV photon carries 92 eV, fourteen times the energy of an ArF photon, so the same dose
delivers fourteen times fewer photons. A (20 nm)² contact exposed at 30 mJ/cm² receives about
8,000 incident photons, and a thin resist absorbs only a fraction of them: an organic
chemically amplified resist absorbs roughly 5 µm⁻¹ at 13.5 nm [16], so a 35 nm film takes up about
16 % (worked numbers on the [arithmetic page](litho-math.md#counting-photons)). The absorbed
photons then release secondary electrons, which generate acid, which diffuses and deprotects the
resist, and every one of those steps is random too.

<figure markdown="span">

![Illustrative sketch of stochastic printing failures: a contact-hole array with varying hole sizes, a missing contact and two merged contacts; dense lines with rough edges, a microbridge between two lines and a break in one line.](../assets/images/nodes/stochastic-defects-light.svg#gh-light-mode-only)
![Illustrative sketch of stochastic printing failures: a contact-hole array with varying hole sizes, a missing contact and two merged contacts; dense lines with rough edges, a microbridge between two lines and a break in one line.](../assets/images/nodes/stochastic-defects-dark.svg#gh-dark-mode-only)

<figcaption><strong>Stochastic failure modes.</strong> Size variation, missing and merged contacts, rough edges, microbridges and breaks. Sizes and positions are illustrative, not simulated. <em>Schematic, not to scale.</em></figcaption>
</figure>

Besides roughness, "stochastic effects can also give rise to local, random printing failures,
such as missing contacts or microbridges in spaces" (P. De Bisschop, imec, 2017 [17]), at failure
rates that must be pushed extremely low because a chip contains billions of contacts. The IRDS
lithography roadmap says stochastic variations "can result in poor pattern quality, such as line
width roughness or poor CD uniformity, and they can result in actual pattern defects, such as
missing or bridged features", and that they "get worse as feature sizes shrink" [18]. The defects
rise steeply: Fractilia reports a tenfold increase in stochastic defects going from 18 nm to
16 nm half-pitch [14].

The answer has been more dose. In 2018 chemically amplified resists for 7 nm were expected to
run at 30 to 40 mJ/cm² [19], and resists for the most aggressive pitches were reported to need
twice or more the targeted dose to reach production defect levels [20]. The IRDS 2022 roadmap
projected that dose-to-print would rise about threefold over four nodes, and its 2023 edition
reports that this projection is on track [18]. The scaling is harsh: for the same number of
photons absorbed in a feature's volume, "if the feature size is reduced by a factor of 0.7, the
dose required to print it must rise by a factor of 3" (C. A. Mack, 2018 [21]). Dose costs throughput directly: ASML specifies the NXE:3400C at ≥ 170 wafers per hour at
20 mJ/cm² but ≥ 135 at 30 mJ/cm² [8].

The other lever is the resist. Organic materials all absorb EUV about equally, whatever their
chemistry, so the remedy has been to add strongly absorbing metals: tin-based *metal-oxide
resists* absorb roughly 10–20 µm⁻¹, two to four times more than organic resists [16], and have
entered production (Inpria, a pioneer of tin-oxide resists, became part of JSR in 2021 [22]; Lam
Research announced a vapour-deposited, dry-developed resist in February 2020 [23]). The IRDS expects
chemically amplified resists to remain the workhorse to at least the 1 nm node, with
metal-oxide resists becoming important from about the 1.5 nm node, especially with High-NA [18].

> **Why dose alone is not a free fix.** Doubling the dose halves the relative variance of the
> photon count, so the 3σ noise drops only by √2 (3.3 % → 2.3 % for the (20 nm)² example at
> 30 → 60 mJ/cm²), while the exposure time roughly doubles. Fractilia puts it the same way:
> doubling the dose "only reduces the stochastics level by about 1.4" while throughput falls by
> almost a factor of two [14]. That is why source power has been one of the defining EUV engineering
> races, and why resist absorption and chemistry matter as much as the scanner.

The calculator below is a 🔶 teaching toy on the closed form (Poisson statistics of incident
photons, the same formulas as the playground's [shot-noise explorer](../playground/shot-noise.md)); the engine example
further down counts the photons of a real aerial image. Pick a wavelength and a feature size
and read off the count and its 1σ spread.

<figure markdown="span">

![Two log–log charts against feature size from 5 to 100 nm at 30 mJ/cm²: incident photons in a square feature and the Poisson 1σ fluctuation 1/√N in percent for g-line 436, KrF 248, ArF 193, EUV 13.5 and 6.7 nm; a 20 nm square at 13.5 nm holds 8155 photons, a 1σ of 1.11 %.](../assets/images/playground/playground-shotnoise-light.svg#gh-light-mode-only)
![Two log–log charts against feature size from 5 to 100 nm at 30 mJ/cm²: incident photons in a square feature and the Poisson 1σ fluctuation 1/√N in percent for g-line 436, KrF 248, ArF 193, EUV 13.5 and 6.7 nm; a 20 nm square at 13.5 nm holds 8155 photons, a 1σ of 1.11 %.](../assets/images/playground/playground-shotnoise-dark.svg#gh-dark-mode-only)

<figcaption><strong>Photons per feature and shot noise.</strong> Incident photons × f<sub>abs</sub> (here 1) in a square feature at 30 mJ/cm² (left) and the Poisson 1σ fluctuation 1/√N (right) against feature size: the count falls with λ at fixed dose, so a 20 nm square holds 8155 photons at 13.5 nm, a 1σ of 1.11 %. <em>Closed-form toy, same formulas as the calculator; not the engine.</em></figcaption>
</figure>

<div class="huv-calc" data-huv-calc="shotnoise">
<noscript>This calculator needs JavaScript. The formulas on the arithmetic page give the same numbers by hand.</noscript>
</div>

What happens as the half-pitch keeps shrinking, and what the proposed remedies cost, is the
subject of [the stochastic frontier](../future/stochastic-frontier.md) in the future section.

### Try it in highuvlith: photon shot noise in a contact

Take the aerial image of a 20 nm contact array at 30 and 60 mJ/cm² (intensities are relative
to the clear field), convert intensity to photons with the source wavelength, and sample
Poisson counts for many contacts. highuvlith's stochastic module runs the full version of
this, per pixel and with Gamma-distributed dose jitter, and turns it into LER/LWR
(`huv.compute_ler_lwr`); the grades are in the ledger below.

<!-- verify-example -->
```python
import numpy as np
import highuvlith as huv

src = huv.SourceConfig.lpp_sn_13nm5(0.9)
opt = huv.OpticsConfig.euv_nxe()
mask = huv.MaskConfig.contact_hole(20.0, 40.0, 40.0)         # 20 nm holes on a 40 nm grid
eng = huv.SimulationEngine(src, opt, mask, grid=huv.GridConfig(64, 1.25))
img = eng.compute_aerial_image().intensity
per_nm2 = 1e-17 / (1239.84193 / src.wavelength_nm * 1.602176634e-19)  # ≈ 0.68 per mJ/cm²
hole = img > 0.5 * img.max()                                 # pixels inside the 4 holes
for dose in (30.0, 60.0):
    mean = dose * per_nm2 * img[hole].sum() * 1.25**2 / 4    # photons per hole
    n = np.random.default_rng(0).poisson(mean, 20_000)
    spread = 300 * n.std() / n.mean()                        # 3σ in per cent
    print(f"{dose:.0f} mJ/cm²: {mean:,.0f} photons/hole, 3σ = {spread:.1f} %")
```

???+ success "Output"

    ```text
    30 mJ/cm²: 1,894 photons/hole, 3σ = 6.9 %
    60 mJ/cm²: 3,787 photons/hole, 3σ = 4.9 %
    ```

<figure markdown="span">

![Four panels for 20 nm contacts on a 40 nm grid at 13.5 nm, NA 0.33: the noiseless aerial image of 16 contacts, grainy Poisson photon maps at 30 and 60 mJ/cm², and histograms of photons per contact for both doses, whose 3-sigma spread doubling the dose narrows only by root two.](../assets/images/sim/site/site-contact-shot-noise-light.png#gh-light-mode-only)
![Four panels for 20 nm contacts on a 40 nm grid at 13.5 nm, NA 0.33: the noiseless aerial image of 16 contacts, grainy Poisson photon maps at 30 and 60 mJ/cm², and histograms of photons per contact for both doses, whose 3-sigma spread doubling the dose narrows only by root two.](../assets/images/sim/site/site-contact-shot-noise-dark.png#gh-dark-mode-only)

<figcaption><strong>Why EUV counts photons: doubling the dose narrows the spread by only √2.</strong> 20 nm contacts on a 40 nm grid at NA 0.33 (Sn LPP σ 0.9): Poisson incident-photon maps at 30 and 60 mJ/cm² in 1.25 nm pixels from the source's <code>photon_density_per_mj_cm2</code> (0.68 photons/nm² per mJ/cm²), and the 3σ spread of photons per contact. Incident photons only (thin mask, no resist absorption, secondary electrons or acid diffusion): counts, not printed contacts. <em>Model: Hopkins imaging ✅ · EUV projection optics 🔶 · photon shot noise ✅ (Poisson) · LER/LWR 🔶 (not shown).</em></figcaption>
</figure>

**What highuvlith models here.** Imaging and photon counting are computed; resist chemistry, secondary electrons, mask 3D effects and pellicles are not.

<!-- huv-table: stack -->

| Issue | In highuvlith | Grade | Matrix row |
|---|---|---|---|
| EUV single exposure at 36 and 28 nm pitch | Hopkins/SOCS aerial image through `OpticsConfig.euv_nxe()` | ✅ Implemented | [Hopkins imaging (factorized TCC/SOCS)](../capability-matrix.md#core-imaging) |
| The NA 0.33 optics | Isotropic wafer-side pupil; no anamorphic optics, no mask 3D, no multilayer apodization | 🔶 Simplified | [EUV scanner projection optics](../capability-matrix.md#optical-systems) |
| Photons per contact | Poisson counts per pixel from the source wavelength (0.68 photons/nm² per mJ/cm²) | ✅ Implemented | [Photon shot noise](../capability-matrix.md#stochastics) |
| Shot-to-shot dose variation | Gamma-distributed per-exposure dose factor | ✅ Implemented | [Shot-to-shot dose jitter](../capability-matrix.md#stochastics) |
| Roughness from the noise | Threshold-crossing statistics; no resist chemistry, secondary electrons or acid diffusion | 🔶 Simplified | [LER/LWR Monte Carlo](../capability-matrix.md#stochastics) |
| The tin-plasma source | Spectral and power model of the Sn LPP chain | ✅ Implemented (🔶 CE defaults, étendue; 🧪 Gd/Tb power) | [Laser-produced plasma](../capability-matrix.md#light-sources) |
| Mask 3D effects, pellicles, resist chemistry | Not modelled | — | — |

## Reflective masks and pellicles

Nothing transmits 13.5 nm light well, so the EUV mask is a mirror: 40 to 50 alternating layers
of molybdenum and silicon form a Bragg reflector, capped with ruthenium and topped with a
patterned tantalum-based absorber. "In EUV, light hits the mask at an angle of 6°" so that the
reflected light can clear the incoming beam [24].

<figure markdown="span">

![Cross-section of an EUV mask: a low-expansion substrate, 40 to 50 Mo/Si bilayers under a Ru cap, a tantalum-based absorber on top, the 6-degree chief ray with the absorber's shadow hatched beside it, and a pellicle membrane above that the light crosses twice.](../assets/images/nodes/euv-mask-stack-light.svg#gh-light-mode-only)
![Cross-section of an EUV mask: a low-expansion substrate, 40 to 50 Mo/Si bilayers under a Ru cap, a tantalum-based absorber on top, the 6-degree chief ray with the absorber's shadow hatched beside it, and a pellicle membrane above that the light crosses twice.](../assets/images/nodes/euv-mask-stack-dark.svg#gh-dark-mode-only)

<figcaption><strong>An EUV mask is a mirror with a patterned absorber on top.</strong> 40–50 Mo/Si bilayers under a Ru cap reflect about 70 % at 13.5 nm; the 6° chief ray makes the tens-of-nanometre absorber cast a shadow, and a pellicle's transmission counts twice. The engine's mask is a thin transmittance map: no mask 3D, pellicles not modelled. <em>Schematic, not to scale.</em></figcaption>
</figure>

Each multilayer mirror reflects only about 70 %, so a dozen reflections in the illuminator and
projection optics leave about 1.4 % of the light for the wafer
([the road to EUV](../history/euv.md#why-135-nm-means-mirrors-19721985) counts them one by one).
The absorber is tens of nanometres thick, comparable to the features, so the mask acts as a
three-dimensional object: shadowing and phase effects shift and distort the image depending on
feature orientation, pitch and focus (imec measured best-focus shifts through pitch at NA
0.33 [25]). The IRDS calls for new absorber materials "to reduce mask 3D effects" [18]. highuvlith treats
masks as thin (Kirchhoff) transmittance maps and does not model these effects.

A pellicle is a thin membrane stretched above the mask so that particles land out of focus
instead of printing. For EUV it must be only tens of nanometres thick, transmit as much as
possible, and survive the heat, and because the light crosses it twice, its losses count
twice (85 % transmission is really 85 % squared) [26]. In 2018 ASML's polysilicon-based pellicle
transmitted 83 % (target 90 %), survived a 250 W source but had to be replaced after about
3,000 wafers, and a 250 W source was estimated to heat it to roughly 686 °C [20]. ASML licensed its
pellicle business to Mitsui Chemicals in 2019 [27], which started commercial production in 2021 [28];
carbon-nanotube membranes with vendor-claimed transmission of 92–97 % are the next step. The IRDS
still lists a pellicle "with sufficient transmittance and long life" as an open issue in 2023 [18].

The light itself comes from droplets of tin hit by a CO₂ laser (laser-produced plasma, the
[LPP source](../sources/lpp.md) in highuvlith, ✅ Implemented as a spectral/power model). ASML
demonstrated 250 W in 2017 [29], the power level behind the NXE:3400B's specified 125 wafers per
hour [8], and the IRDS reports 600 W at intermediate focus achieved under dose-controlled conditions,
with efforts toward 1 kW [18]; what source power buys in wafers per hour is charted on the
[stochastic frontier](../future/stochastic-frontier.md#dose-throughput-and-money).

## Key takeaways

- TSMC reached 7 nm (2018) with immersion multipatterning only; Samsung's 7LPP (wafer
  production from October 2018) and TSMC's N7+ (volume production 2019) were the first EUV
  processes; EUV then spread layer by layer, to more than ten layers on TSMC's N5.
- At 30–40 nm pitch EUV runs at k₁ ≈ 0.37–0.49 in one exposure, where immersion would need SAQP
  plus cuts. In volume production, stochastics limit EUV single exposure to about 30–36 nm
  pitch; tighter pitches need double patterning or High-NA.
- The new limit is stochastic: fourteen times fewer photons per unit dose, missing and bridged
  features, and a dose-to-print that the IRDS projects to triple over four nodes.
- Reflective masks bring mask 3D effects and a difficult pellicle (83 % transmission in 2018).
  highuvlith models imaging and shot noise, not mask 3D effects.

**Where next:** ← [22 nm to 10 nm](22-to-10nm.md) · [3 nm and 2 nm](3nm-and-2nm.md) → · Related: [The road to EUV](../history/euv.md) · [The stochastic frontier](../future/stochastic-frontier.md) · [Laser-produced plasma](../sources/lpp.md) · [Capability matrix](../capability-matrix.md#stochastics)

## References and further reading

1. Wikipedia, "[7 nm process](https://en.wikipedia.org/wiki/7_nm_process)" (chronology,
   tabulated pitches, EUV layers).
2. Wikipedia, "[5 nm process](https://en.wikipedia.org/wiki/5_nm_process)" (chronology,
   tabulated pitches, EUV layers).
3. TSMC technology pages for
   [7nm](https://www.tsmc.com/english/dedicatedFoundry/technology/logic/l_7nm) and
   [5nm](https://www.tsmc.com/english/dedicatedFoundry/technology/logic/l_5nm).
4. Samsung, "[Samsung Electronics Starts Production of EUV-based 7nm LPP Process](https://news.samsung.com/global/samsung-electronics-starts-production-of-euv-based-7nm-lpp-process)"
   (18 October 2018).
5. TSMC, "[TSMC's N7+ Technology is First EUV Process Delivering Customer Products to Market in High Volume](https://pr.tsmc.com/english/news/2010)"
   (7 October 2019).
6. *Semiconductor Digest* on Intel's VLSI 2022 papers, including Intel 4
   ([link](https://www.semiconductor-digest.com/intel-has-13-talks-at-the-vlsi-symposia-in-june-including-intel-4/)).
7. S. Jones on Intel 4 at VLSI 2022, SemiWiki
   ([link](https://semiwiki.com/semiconductor-manufacturers/intel/314047-intel-4-presented-at-vlsi/)).
8. ASML product pages: [NXE:3400B](https://www.asml.com/en/products/euv-lithography-systems/twinscan-nxe3400b),
   [NXE:3400C](https://www.asml.com/en/products/euv-lithography-systems/twinscan-nxe3400c),
   [NXT:2000i](https://www.asml.com/en/products/duv-lithography-systems/twinscan-nxt2000i),
   [NXT:1980Fi](https://www.asml.com/en/products/duv-lithography-systems/twinscan-nxt1980fi)
   (retrieved 2026-09-30).
9. IEEE IRDS, *2024 Edition: More Moore*
   ([pdf](https://irds.ieee.org/images/files/pdf/2024/2024IRDS_MM.pdf)).
10. TSMC, "[TSMC and OIP Ecosystem Partners Deliver Industry's First Complete Design Infrastructure for 5nm Process Technology](https://pr.tsmc.com/english/news/1987)"
    (3 April 2019, N5 risk production).
11. G. Yeap et al., "5nm CMOS Production Technology Platform featuring full-fledged EUV, and High
    Mobility Channel FinFETs with densest 0.021µm² SRAM cells for Mobile SoC and High Performance
    Computing Applications," *IEDM* 2019,
    [doi:10.1109/IEDM19573.2019.8993577](https://doi.org/10.1109/IEDM19573.2019.8993577).
12. S. Jones on the IEDM 2019 N5 paper, SemiWiki, 16 December 2019
    ([link](https://semiwiki.com/semiconductor-manufacturers/intel/280519-iedm-2019-tsmc-5nm-process/)).
13. Wikipedia, "[EUV lithography](https://en.wikipedia.org/wiki/EUV_lithography)" (EUV
    double-patterning onset).
14. Fractilia, "Closing the Stochastics Resolution Gap" (white paper, July 2025,
    [pdf](https://www.fractilia.com/s/Closing-the-Stochastics-Resolution-Gap-White-Paper_Final.pdf)).
15. Lam Research, press release on 28 nm pitch direct print with dry resist, 14 January 2025
    ([link](https://newsroom.lamresearch.com/2025-01-14-Lam-Research-Establishes-28nm-Pitch-in-High-Resolution-Patterning-Through-Dry-Photoresist-Technology)).
16. R. Fallica et al., "Absorption coefficient of metal-containing photoresists in the extreme
    ultraviolet," *J. Micro/Nanolith. MEMS MOEMS* **17**(2), 023505 (2018),
    [doi:10.1117/1.JMM.17.2.023505](https://doi.org/10.1117/1.JMM.17.2.023505).
17. P. De Bisschop, "Stochastic effects in EUV lithography: random, local CD variability, and
    printing failures," *J. Micro/Nanolith. MEMS MOEMS* **16**(4), 041013 (2017),
    [doi:10.1117/1.JMM.16.4.041013](https://doi.org/10.1117/1.JMM.16.4.041013).
18. IEEE IRDS, *2023 Edition: Lithography*
    ([pdf](https://irds.ieee.org/images/files/pdf/2023/2023IRDS_Litho.pdf)): stochastics,
    dose-to-print trend, EUV sources, masks and pellicles, metal-oxide resists.
19. M. LaPedus, "EUV's New Problem Areas," *Semiconductor Engineering*, 19 March 2018
    ([link](https://semiengineering.com/euvs-new-problem-areas/)).
20. M. LaPedus, "EUV Pellicle, Uptime And Resist Issues Continue," *Semiconductor Engineering*,
    26 September 2018 ([link](https://semiengineering.com/euv-pellicle-uptime-and-resist-issues-continue/)).
21. C. A. Mack, "Shot noise: a 100-year history, with applications to lithography,"
    *J. Micro/Nanolith. MEMS MOEMS* **17**(4), 041002 (2018),
    [doi:10.1117/1.JMM.17.4.041002](https://doi.org/10.1117/1.JMM.17.4.041002).
22. JSR, "[JSR Closes Deal to Acquire EUV Pioneer Inpria Corporation](https://www.jsrmicro.be/news/jsr-closes-deal-to-acquire-euv-pioneer-inpria-corporation)"
    (8 November 2021; acquisition completed 29 October 2021).
23. Lam Research, "[Lam Research Unveils Technology Breakthrough for EUV Lithography](https://newsroom.lamresearch.com/2020-02-26-Lam-Research-Unveils-Technology-Breakthrough-for-EUV-Lithography)"
    (dry resist, 26 February 2020).
24. M. LaPedus on EUV mask making, *Semiconductor Engineering*, 17 October 2019
    ([link](https://semiengineering.com/mask-making-issues-with-euv/)).
25. V. Wiaux, V. Philipsen, E. Hendrickx (imec), presentation on EUV mask 3D effects, EUVL
    Workshop 2018 ([pdf](https://www.euvlitho.com/2018/P62.pdf)).
26. M. LaPedus on mask protection, *Semiconductor Engineering*, 27 November 2019
    ([link](https://semiengineering.com/making-and-protecting-advanced-masks/)).
27. Mitsui Chemicals, pellicle licence (31 May 2019,
    [link](https://jp.mitsuichemicals.com/en/release/2019/2019_0531_01/index.htm)).
28. Mitsui Chemicals, start of commercial pellicle production (26 May 2021,
    [link](https://jp.mitsuichemicals.com/en/release/2021/2021_0526/index.htm)).
29. I. Fomenkov (ASML), presentation at the 2017 EUV Source Workshop
    ([pdf](https://www.euvlitho.com/2017/S1.pdf)), 250 W source.

**Further reading**

- S.-Y. Wu et al., "A 7nm CMOS platform technology featuring 4th generation FinFET transistors
  with a 0.027um² high density 6-T SRAM cell for mobile SoC applications," *IEDM* 2016,
  [doi:10.1109/IEDM.2016.7838333](https://doi.org/10.1109/IEDM.2016.7838333).
- H. J. Levinson, *Extreme Ultraviolet Lithography* (SPIE Press, 2020),
  [doi:10.1117/3.2581446](https://doi.org/10.1117/3.2581446).
