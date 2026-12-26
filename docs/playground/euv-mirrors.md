---
hide:
  - toc
description: "A browser explorer for EUV multilayer mirrors: why forty Mo/Si bilayers reflect about 73 % of 13.5 nm light in a band 0.63 nm wide, how tilting, roughness and the number of bilayers change that, and what a train of eleven such mirrors passes."
---

# EUV multilayer mirrors

**Status:** 🔶 Simplified — the Parratt recursion for an ideal periodic Mo/Si stack, with optical constants exported from the engine, computed in your browser; a teaching toy, not the Rust engine · [matrix](../capability-matrix.md#frontends-and-infrastructure)

<p class="huv-lead">Nothing reflects 13.5 nm light at normal incidence by itself: one Mo/Si interface returns about 0.15 % of it. Stack forty bilayers whose period is about half the wavelength and the weak reflections add up in phase to about 73 %, but only in a band 0.63 nm wide. A scanner bounces the light off many such mirrors, so a train of eleven passes about 3 % of it. Start by dragging the number of bilayers, then tilt the mirror. A teaching toy; the engine's <a href="../materials.md#multilayer-mirrors">multilayer model</a> computes the same thing, and this page checks the toy against it.</p>

<figure markdown="span">

![The EUV mirror explorer's opening state: a Mo/Si mirror of 40 bilayers, period 6.9 nm, reflects 73.0 % at 13.48 nm in a band 0.63 nm wide; a train of 11 such mirrors passes 3.1 % at the peak and 2.6 % of a flat 2 % band; peak reflectance against bilayers rises and levels off near 74 %.](../assets/images/playground/playground-multilayer-light.svg#gh-light-mode-only)
![The EUV mirror explorer's opening state: a Mo/Si mirror of 40 bilayers, period 6.9 nm, reflects 73.0 % at 13.48 nm in a band 0.63 nm wide; a train of 11 such mirrors passes 3.1 % at the peak and 2.6 % of a flat 2 % band; peak reflectance against bilayers rises and levels off near 74 %.](../assets/images/playground/playground-multilayer-dark.svg#gh-dark-mode-only)

<figcaption><strong>The EUV mirror explorer's opening state.</strong> Mo/Si, 40 bilayers of 6.9 nm with a Mo fraction of 0.4 on SiO<sub>2</sub>, ideal interfaces, normal incidence, unpolarized: one mirror peaks at 73.0 % at 13.48 nm with a 0.63 nm bandwidth (dashed: the refraction-corrected Bragg estimate, 13.38 nm); a train of 11 identical mirrors passes 3.1 % at the peak and 2.6 % averaged over the 2 % band at 13.5 nm; peak reflectance saturates with the number of bilayers. Optical constants exported from the engine's CXRO tables; the toy's reflectance stays within 6 × 10⁻⁴ of the engine's multilayer model. <em>Closed-form toy, same formulas as the explorer; not the engine. No model badge.</em></figcaption>
</figure>

<div class="huv-calc" data-huv-calc="multilayer">
<noscript>This explorer needs JavaScript. The figure above shows its opening state and the formulas below describe what it computes.</noscript>
</div>

## What to try

1. **Add bilayers.** Drag *Bilayers N* up from 1 and watch the lower plot. A few bilayers reflect
   a few percent over a band wider than the window; ten reach 30.9 %, forty 73.0 %, sixty 73.9 %
   and a hundred 74.0 %. The curve levels off because molybdenum absorbs: each bilayer passes less
   light down to the next, so past about forty the deepest layers see too little light to add
   anything. While the reflectance grows, the band narrows, because more reflections have to
   agree in phase.
2. **Count the mirrors.** The opening state uses 11 mirrors, the count the site's throughput model
   and the [Beyond-EUV](../future/beyond-euv.md#the-mirror-problem-lab-and-the-64--record)
   reflectance chart use (ten mirrors and the mask; here all eleven are the same ideal mirror). The
   train passes R<sup>11</sup>: 3.1 % at the peak, and 2.6 % averaged over the 2 % band at
   13.5 nm, because raising R to the 11th power also narrows the band. Set *Mirrors* to 12 for the
   [EUV chapter's](../history/euv.md#why-135-nm-means-mirrors-19721985) dozen reflections, which
   leave 1.4 % at a measured-like 70 % per mirror; the ideal mirror here passes more.
3. **Roughen the interfaces.** Real mirrors reach about 70 %, not 73 %
   ([ideal versus measured](../materials.md#ideal-versus-measured)). With *Interface roughness σ*
   at 0.3 nm the peak drops to 71.9 %, at 0.5 nm to 69.9 %; the train at 0.5 nm passes 1.9 % at
   the peak instead of 3.1 %, because each mirror's loss is multiplied eleven times.
4. **Tilt the mirror, then re-tune it.** Set *Angle from the normal θ* to 15°. The peak moves from
   13.48 to 13.03 nm, off the 2 % band, and the train passes almost none of the band: the extra
   path between bilayer reflections shrinks with cos θ, so the same period now selects a shorter
   wavelength. Press **Tune d to put the peak at 13.5 nm**: the period grows to 7.18 nm and the
   peak returns. The band transmission comes back, to 2.0 % instead of 2.6 % at normal incidence,
   because off normal incidence p-polarized light reflects less than s (for n ≈ 1 its reflection vanishes near
   Brewster's angle, 45°); switch *Polarization* to s and to p to see the two. The 2.0 % assumes every
   mirror shares one plane of incidence, the most favourable case ([the model](#the-model) gives the range).
5. **Change the Mo fraction.** *Mo fraction Γ* sets how much of each period is molybdenum. The
   peak is highest close to Γ = 0.4 and lower on either side: more Mo strengthens each reflection
   but absorbs more, less Mo absorbs less but reflects less.

## The model

Each layer has a complex refractive index n = 1 − δ + iβ. At 13.5 nm the decrement δ is 0.0762
for Mo and 0.0010 for Si (the table printed under [In the engine](#in-the-engine)), so every Mo/Si
interface is a weak mirror; Mo also absorbs about three and a half times as much as Si (β 0.0064
against 0.0018). The explorer stacks N bilayers of Si (thickness (1 − Γ)·d, on top) over Mo
(Γ·d) on an SiO<sub>2</sub> substrate, exactly as the engine's `MultilayerMirror.mo_si(N, d, Γ)`
does, and adds up every partial reflection with the Parratt recursion. With θ the angle from the
surface normal and k₀ = 2π/λ, each medium j has

```math
q_j = \sqrt{n_j^2 - \sin^2\theta}, \qquad \eta_j = q_j\ \ (\text{s}) \ \text{ or } \ \frac{n_j^2}{q_j}\ \ (\text{p}),
```

each interface the Fresnel coefficient with the Névot–Croce roughness factor for an rms
roughness σ,

```math
\tilde r_{jk} = \frac{\eta_j - \eta_k}{\eta_j + \eta_k}\, e^{-2 k_0^2 q_j q_k \sigma^2},
```

and the reflection amplitude R<sub>j−1</sub> just above layer j follows from the one below it,
starting at the substrate:

```math
R_{j-1} = \frac{\tilde r_{j-1,j} + R_j\, e^{2 i k_0 q_j d_j}}{1 + \tilde r_{j-1,j}\, R_j\, e^{2 i k_0 q_j d_j}}, \qquad R = |R_0|^2 .
```

Unpolarized light takes the mean of s and p. Because adding a bilayer on top only needs the
amplitude under it, one pass upward gives R for every N from 1 to 100 at once; that is the
lower plot. The optical constants are a 41-row table of δ and β for Mo, Si and SiO<sub>2</sub>
from 12.5 to 14.5 nm, exported from the engine's CXRO/Henke tables and interpolated linearly
between rows, so the explorer covers that window only.

The reflections add in phase where twice the period matches the wavelength inside the stack,
which gives the first-order Bragg condition with the refraction correction, δ̄ being the
thickness-weighted mean of δ:

```math
\lambda_\text{B} = 2d\,\sqrt{\cos^2\theta - 2\bar\delta}, \qquad \bar\delta = \Gamma\,\delta_\text{Mo} + (1 - \Gamma)\,\delta_\text{Si} .
```

It is the dashed line on the upper plot. A train of M identical mirrors at the same angle, sharing
one plane of incidence, transmits the product of their reflectances; s-polarized light stays s
and p stays p, so unpolarized light, half of each, leaves the train as the mean of the two
products (at normal incidence R<sub>s</sub> = R<sub>p</sub> and all the forms below agree). The band
figure averages the train over the 2 % band around 13.5 nm (13.365–13.635 nm), which is what a
source flat across that band would deliver:

```math
T_M(\lambda) = R(\lambda)^M\ \ (\text{s or p}), \qquad T_M(\lambda) = \tfrac{1}{2}\left(R_\text{s}^M + R_\text{p}^M\right)\ \ (\text{unpolarized}),
```

```math
\bar T_M = \frac{1}{\Delta\lambda}\int_{13.365\ \text{nm}}^{13.635\ \text{nm}} T_M(\lambda)\,\mathrm{d}\lambda .
```

A shared plane of incidence is the most favourable arrangement, not the general one. In a folded
scanner the planes of incidence turn from mirror to mirror, so light that was s at one mirror is
partly p at the next; whatever the turns, the unpolarized transmission of the train lies between
(R<sub>s</sub>R<sub>p</sub>)<sup>M/2</sup> and the shared-plane value above, and the often-used
((R<sub>s</sub> + R<sub>p</sub>)/2)<sup>M</sup> falls in that range. For the re-tuned 15° mirror
and eleven mirrors the band figure is 2.03 % with a shared plane and no lower than 1.85 % for any
turns (the engine's numbers, printed below), so the assumption matters little there. The engine's
optional [multilayer pupil](../optics.md#multilayer-pupil) makes the same assumption: it multiplies
the s amplitudes and the p amplitudes of all mirrors separately, in one s/p basis, and takes the
mean of the two products' intensities.

<!-- huv-table: stack -->
| Symbol | Control | What it sets |
|---|---|---|
| N | Bilayers N | the number of Si-on-Mo periods (1–100) |
| d, Γ | Period d · Mo fraction Γ | the period and the Mo share of it; *Tune d* finds the period that puts the peak at 13.5 nm |
| σ | Interface roughness σ | the same rms roughness on every interface (Névot–Croce factor) |
| θ, s/p | Angle from the normal θ · Polarization | the incidence angle (0–20°) and s, p or their mean |
| M | Mirrors in the train M | the power each polarization's reflectance is raised to |

## Verify

<!-- huv-table: stack -->
| Setting | What the explorer gives | By hand, or from the engine |
|---|---|---|
| One interface at 13.5 nm | used inside the recursion | Fresnel \|(n₁ − n₂)/(n₁ + n₂)\|² from the table: 0.15 % for Si on Mo, 0.16 % for vacuum on Mo, 0.015 % for the bare SiO<sub>2</sub> substrate (the recursion with no bilayers gives the same) |
| 40 × 6.9 nm, Γ 0.4, normal incidence | peak 73.0 % at 13.48 nm, FWHM 0.63 nm | the engine: 73.00 % at 13.4796 nm, FWHM 0.6287 nm (below); the CXRO calculator gives 73.0 % ([materials](../materials.md#multilayer-mirrors)) |
| The same mirror, Bragg estimate | dashed line at 13.38 nm, 0.7 % short of the peak | by hand: δ̄ = 0.4 × 0.0743 + 0.6 × 0.0003 = 0.0299 at 13.38 nm, so λ<sub>B</sub> = 2 × 6.9 × √(1 − 2 × 0.0299) = 13.38 nm; the engine's own test requires the peak within 2 % on the long side |
| Normal incidence, s against p | identical | symmetry: at θ = 0 the two polarizations are the same wave |
| A lossless stack (β set to 0) | — (in the figure script) | R + T = 1 to 10⁻¹⁰ with characteristic matrices, a second formalism the figure script uses for every pin |

## In the engine

The engine's [EUV/BEUV multilayer mirrors](../materials.md#multilayer-mirrors) are graded ✅
Implemented in the [capability matrix](../capability-matrix.md#materials-and-film-optics):
the same Parratt recursion with Névot–Croce roughness, matched to the CXRO multilayer calculator
within 3 × 10⁻³, plus capping layers, period tuning and the La/B₄C and La/B families for 6.x nm.
The explorer's optical constants are the engine's; these are five of the 41 rows it embeds:

<!-- verify-example -->
```python
import highuvlith as huv

lams = [12.5, 13.0, 13.5, 14.0, 14.5]
cols = []
for formula, rho in (("Mo", 10.22), ("Si", 2.33), ("SiO2", 2.2)):  # MultilayerMirror.mo_si's densities
    cols += huv.xray_optical_constants(formula, lams, rho)  # (delta, beta)
print("lambda   Mo delta   Mo beta    Si delta   Si beta    SiO2 delta SiO2 beta")
for i, lam in enumerate(lams):
    print(f"{lam:5.2f} " + " ".join(f"{c[i]:10.7f}" for c in cols))
```

???+ success "Output"

    ```text
    lambda   Mo delta   Mo beta    Si delta   Si beta    SiO2 delta SiO2 beta
    12.50  0.0614981  0.0050698 -0.0101004  0.0018124  0.0145151  0.0088565
    13.00  0.0685564  0.0055518 -0.0023889  0.0017994  0.0191550  0.0097823
    13.50  0.0762003  0.0064350  0.0009994  0.0018265  0.0219689  0.0107736
    14.00  0.0843894  0.0075860  0.0035450  0.0018844  0.0244520  0.0118437
    14.50  0.0934803  0.0090086  0.0057430  0.0019517  0.0268132  0.0129850
    ```

The engine's mirror, for the settings the explorer and its scenarios use; the train figures
raise the engine's own R(λ) to the 11th power, as the explorer does:

<!-- verify-example -->
```python
import numpy as np
import highuvlith as huv

m = huv.MultilayerMirror.mo_si(40, 6.9, 0.4)  # 40 x (Si on Mo), d 6.9 nm, Mo fraction 0.4, on SiO2
lam, r = m.peak(12.5, 14.5)
print(f"40 bilayers: peak {r:.4f} at {lam:.4f} nm, FWHM {m.bandwidth_fwhm_nm(12.5, 14.5):.4f} nm")
for n in (10, 60, 100):
    print(f"{n} bilayers: peak {huv.MultilayerMirror.mo_si(n, 6.9, 0.4).peak(12.5, 14.5)[1]:.4f}")
for deg in (5.0, 10.0, 15.0, 20.0):
    s, p = (m.reflectance(13.5, deg, pol) for pol in ("te", "tm"))
    print(f"R(13.5 nm) at {deg:4.1f} deg: s {s:.4f}, p {p:.4f}")
for sigma in (0.3, 0.5):
    print(f"roughness {sigma} nm: peak {m.with_roughness(sigma).peak(12.5, 14.5)[1]:.4f}")
print(f"tilted to 15 deg: peak at {m.peak(12.5, 14.5, 15.0)[0]:.4f} nm")
d15 = huv.tune_multilayer_period("mo_si", 13.5, 40, 0.4, 15.0, "unpolarized")
print(f"period for a 13.5 nm peak at 15 deg: {d15:.4f} nm")
band = np.linspace(13.365, 13.635, 541)  # the 2 % band around 13.5 nm
t11 = np.trapezoid(m.reflectance_curve(band) ** 11, band) / (band[-1] - band[0])
print(f"11 mirrors: {r ** 11:.4f} at the peak, {t11:.4f} averaged over the band")
rs, rp = (huv.MultilayerMirror.mo_si(40, 7.178, 0.4).reflectance_curve(band, 15.0, pol) for pol in ("te", "tm"))
t15 = np.trapezoid((rs**11 + rp**11) / 2, band) / (band[-1] - band[0])  # s stays s, p stays p
print(f"re-tuned to 7.178 nm at 15 deg, 11 mirrors: {t15:.4f} averaged over the band")
t15x = np.trapezoid((rs * rp) ** 5.5, band) / (band[-1] - band[0])  # lower bound for any turns of the planes
print(f"  lower bound (Rs Rp)^(11/2) for planes of incidence turned between mirrors: {t15x:.4f}")
```

???+ success "Output"

    ```text
    40 bilayers: peak 0.7300 at 13.4796 nm, FWHM 0.6287 nm
    10 bilayers: peak 0.3088
    60 bilayers: peak 0.7389
    100 bilayers: peak 0.7396
    R(13.5 nm) at  5.0 deg: s 0.7215, p 0.7148
    R(13.5 nm) at 10.0 deg: s 0.5315, p 0.4405
    R(13.5 nm) at 15.0 deg: s 0.1582, p 0.1022
    R(13.5 nm) at 20.0 deg: s 0.0418, p 0.0146
    roughness 0.3 nm: peak 0.7192
    roughness 0.5 nm: peak 0.6991
    tilted to 15 deg: peak at 13.0335 nm
    period for a 13.5 nm peak at 15 deg: 7.1786 nm
    11 mirrors: 0.0314 at the peak, 0.0260 averaged over the band
    re-tuned to 7.178 nm at 15 deg, 11 mirrors: 0.0203 averaged over the band
      lower bound (Rs Rp)^(11/2) for planes of incidence turned between mirrors: 0.0185
    ```

<!-- huv-table: stack -->
| 40 × 6.9 nm, Γ 0.4, on SiO<sub>2</sub> | Toy (this page) | Engine (recorded above) |
|---|---|---|
| Peak, normal incidence | 73.0 % at 13.48 nm, FWHM 0.63 nm | 73.00 % at 13.4796 nm, FWHM 0.6287 nm |
| Peak at 10 · 60 · 100 bilayers | 30.9 % · 73.9 % · 74.0 % | 30.88 % · 73.89 % · 73.96 % |
| R(13.5 nm) at 15°, s · p | 15.8 % · 10.2 % | 15.82 % · 10.22 % |
| Roughness 0.3 · 0.5 nm | 71.9 % · 69.9 % | 71.92 % · 69.91 % |
| Period for 13.5 nm at 15° | 7.178 nm (the *Tune* button) | 7.1786 nm |
| 11 mirrors: peak · 2 % band | 3.1 % · 2.6 % | 3.14 % · 2.60 % |
| Re-tuned to 7.178 nm at 15°, 11 mirrors, 2 % band | 2.0 % (one plane of incidence) | 2.03 %; at least 1.85 % for any turns |
| Optical constants between table rows | linear in λ over 0.05 nm rows | log-log interpolation of the Henke scattering factors between their energy nodes |

The two agree to the fourth decimal of R for every pinned value and, along whole curves, within
6 × 10⁻⁴ (`make_multilayer_figure.py --check-engine` compares five settings). The residue comes
from the optical constants between table rows: the toy interpolates δ and β linearly over
0.05 nm, the engine interpolates the Henke scattering factors between their own energy nodes,
which puts small kinks into the top of the peak; the peak wavelength is therefore only meaningful
to a few picometres in either.

## What the toy leaves out

What the toy leaves out, all of which matter for a real scanner: every mirror in the train is the
same coating at the same angle, while real mirrors see a spread of angles across the pupil and
are coated for it; the interfaces are abrupt at bulk densities, with no MoSi₂ interdiffusion
layers and no oxidized or Ru-capped top; the source is flat across the 2 % band, while a tin
plasma has its own in-band spectrum; and the mask, itself a multilayer under an absorber, is
counted as one more identical mirror.

| What the toy leaves out | In the engine | Grade |
|---|---|---|
| A capping layer (Ru) and the La/B₄C and La/B families for 6.x nm | `with_capping`, `MultilayerMirror.la_b4c`, `la_b` ([materials](../materials.md#multilayer-mirrors)) | ✅ Implemented |
| Interdiffusion layers | not modelled by default: the engine's layers are abrupt at bulk densities too | — |
| Each mirror's angles across the pupil | the opt-in multilayer pupil, from user-supplied angle maps ([optics](../optics.md#multilayer-pupil)) | 🔶 Simplified |
| The source spectrum in band | the laser-produced-plasma in-band spectrum and power chain ([LPP](../sources/lpp.md)) | ✅ Implemented (🔶 CE defaults, étendue; 🧪 Gd/Tb power) |
| The mask's own reflectance and the dose budget | a single optics-train transmission in the throughput model ([dose-limited throughput](../sources/index.md#dose-limited-throughput)) | 🔶 Simplified |

**Where next:** [Materials — multilayer mirrors](../materials.md#multilayer-mirrors) · [EUV lithography (history)](../history/euv.md) · [Laser-produced plasma sources](../sources/lpp.md) · [Beyond EUV](../future/beyond-euv.md) · [Dose, power and throughput](throughput.md) · [Standing waves and swing curves](thin-film.md) · [Playground](index.md) · [Capability matrix](../capability-matrix.md#materials-and-film-optics)

## References

- L. G. Parratt, "Surface studies of solids by total reflection of X-rays," *Phys. Rev.* **95**,
  359 (1954) — the recursion.
- L. Névot & P. Croce, "Caractérisation des surfaces par réflexion rasante de rayons X,"
  *Rev. Phys. Appl.* **15**, 761 (1980) — the roughness factor.
- B. L. Henke, E. M. Gullikson & J. C. Davis, "X-ray interactions: photoabsorption, scattering,
  transmission, and reflection at E = 50–30,000 eV, Z = 1–92," *At. Data Nucl. Data Tables*
  **54**, 181 (1993) — the CXRO tables, [henke.lbl.gov](https://henke.lbl.gov/optical_constants/).
- Measured Mo/Si and La/B reflectance records and their sources: [Materials — ideal versus
  measured](../materials.md#ideal-versus-measured).
