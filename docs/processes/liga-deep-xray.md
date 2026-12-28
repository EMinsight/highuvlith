---
description: "LIGA deep X-ray lithography in highuvlith: the bending-magnet or tube spectrum, spectral depth dose with NIST μ and μ_en, absolute exposure time, and scalar Fresnel proximity diffraction over the gap and the resist depth — and what is not modelled."
---

# LIGA deep X-ray

**Status:** ✅ Implemented (🔶 thin-screen absorber) — spectral depth dose, exposure time and Fresnel shadow printing; no electron transport, divergence or beamline mirrors · [matrix](../capability-matrix.md#deep-layer-and-non-projection-processes)

<p class="huv-lead">LIGA (lithography, electroplating, moulding) exposes 10–1000 µm of acrylic resist through a 1:1 mask with synchrotron X-rays, which barely diffract: aspect ratios beyond 100:1 are routine. <code>deep_xray.rs</code> computes the hardened spectrum, the depth dose, the absolute exposure time and the Fresnel diffraction at the edges, and stops at the developed resist. Use it for filters, dose and exposure time, not for photoelectrons or electroforming.</p>

<div class="huv-physics" markdown>

<!-- liga-geometry -> processes/liga-deep-xray.md -->
<figure markdown="span">

![Beam path of LIGA shadow printing: a storage-ring bending magnet, a Be window and filters, a Ti-membrane mask with 20 µm Au absorbers, a gap g and a 10–1000 µm PMMA resist that scans with the mask; below them the spectrum hardening at each station and the dose falling with depth.](../assets/images/diagrams/liga-geometry-light.svg#gh-light-mode-only)
![Beam path of LIGA shadow printing: a storage-ring bending magnet, a Be window and filters, a Ti-membrane mask with 20 µm Au absorbers, a gap g and a 10–1000 µm PMMA resist that scans with the mask; below them the spectrum hardening at each station and the dose falling with depth.](../assets/images/diagrams/liga-geometry-dark.svg#gh-dark-mode-only)

<figcaption><strong>No optic: a 1:1 shadow cast deep into PMMA.</strong> The shadow's edge blurs by diffraction over the distance d from the mask, least at the top of the resist. Dashed curves: the spectrum at the ring, and the dose without the filters; both doses are scaled to the same top value. Simulation ends at the developed resist: electroforming and moulding are not modelled. <em>Schematic, not to scale.</em></figcaption>
</figure>

<!-- huv-table: stack -->
| What is modelled | Grade | Dominant approximation | Details |
|---|---|---|---|
| LIGA / deep X-ray depth dose and exposure time | ✅ Implemented | scan-averaged collimated beam, no mirrors | [Depth dose](#depth-dose-and-exposure-time) |
| LIGA proximity diffraction | ✅ Implemented (🔶 thin-screen absorber, no electron transport) | scalar angular spectrum per energy bin | [Proximity diffraction](#proximity-diffraction) |
| Hard X-ray tube (W / Mo / Cu / Rh, 5–300 kV) | 🔶 Simplified | Kramers continuum, empirical line yields | [Spectrum](#spectrum-and-absolute-flux) |
| Laser-wakefield betatron X-rays | 🧪 Theoretical | relative synchrotron-like spectrum only | [Betatron](../sources/betatron.md) |
| Not modelled | — | electron or fluorescence transport; divergence; beamline mirrors; electroforming | [Limits](#limits) |

**Same thing elsewhere:** Python `api.simulate_liga(...)` · CLI `highuvlith deep --config examples/liga.toml` · TOML `[[deep.filters]]` · GUI [LIGA depth dose](../gui.md#liga-depth-dose) · physics → [Pipeline](../pipeline.md)

</div>

## How it works

This is shadow printing, not projection. The window and the filters harden the white beam of a bending magnet, the gold absorbers of the mask cast its shadow, and the resist attenuates it with depth; the resist is PMMA by default (poly(methyl methacrylate), acrylic glass). The dose at every edge is a diffracted field, propagated over the gap and the depth.

<details markdown="1">
<summary>Flowchart — from the ring to the sidewall</summary>

```mermaid
flowchart TD
    A["Storage ring: E, B, I<br/>photons per ln E ∝ G₁(E/E_c)"] --> C
    T["Or an absolute table<br/>Φ(E) at the mask"] --> C
    C["Filters and membrane: T(E),<br/>the beam hardens"] --> D["Au absorber, complex<br/>a = e^(−μt/2) · e^(−i2πδt/λ)"]
    C --> H["Depth dose, dose rate<br/>and exposure time"]
    D --> F["Angular-spectrum propagation<br/>over g + z, per energy bin"]
    F --> G["D(x, y, z) =<br/>Σ N E T μ_en e^(−μz) |U|²"]
    G --> I["Threshold development,<br/>edge profile, sidewall angle"]
```

</details>

The filter is the main choice of an exposure: it trades beam time for an even dose.

<!-- liga-depth-dose -> processes/liga-deep-xray.md -->
<figure markdown="span">

![Log-scale depth-dose curves through 500 micrometres of PMMA for no filter and Be, Kapton and Al filters, over a table of their numbers; unfiltered the top dose is about 62 kJ/cm3, far above the 20 kJ/cm3 damage ceiling, while the aluminium filter keeps it near 9 kJ/cm3 for a longer exposure.](../assets/images/sim/liga-depth-dose-light.png#gh-light-mode-only)
![Log-scale depth-dose curves through 500 micrometres of PMMA for no filter and Be, Kapton and Al filters, over a table of their numbers; unfiltered the top dose is about 62 kJ/cm3, far above the 20 kJ/cm3 damage ceiling, while the aluminium filter keeps it near 9 kJ/cm3 for a longer exposure.](../assets/images/sim/liga-depth-dose-dark.png#gh-dark-mode-only)

<figcaption><strong>A harder beam flattens the depth dose.</strong> Only Kapton and aluminium keep the top below the damage ceiling, and each filter costs exposure time. The mask is 20 µm Au on 2 µm Ti, and every curve is scaled to 3 kJ/cm³ at the bottom. The times are absolute (2.5 GeV / 1.5 T bending magnet at 200 mA, 15 m, 50 mm scan). <em>Model: LIGA / deep X-ray depth dose and exposure time ✅ (NIST μ and μ<sub>en</sub>, bending-magnet photons per ln E; scan-averaged collimated beam, no beamline mirrors).</em></figcaption>
</figure>

### Spectrum and absolute flux

The critical energy $E_c = 0.665 E^2[\mathrm{GeV}] B[\mathrm{T}]$ keV sets the spectrum of a bending magnet. Integrated over the vertical angle, the photon flux per unit of horizontal angle is the standard synchrotron-radiation result [4]:

```math
\begin{aligned}
\frac{\mathrm{d}\dot N}{\mathrm{d}\theta} &= 2.457\times10^{13}\,E[\mathrm{GeV}]\,I[\mathrm{A}]\,G_1(y)\ \ \mathrm{photons\,s^{-1}\,mrad^{-1}\,(0.1\%\,BW)^{-1}} \\[.7em]
G_1(y) &= y\int_y^\infty K_{5/3}(x)\,\mathrm{d}x, \qquad y = E/E_c
\end{aligned}
```

The constant is rebuilt from CODATA values (`bm_flux_constant`), and the flux comes from `physics::bm_flux_per_mrad`, the function behind the [synchrotron source](../sources/synchrotron.md).

**Sampling.** A bandwidth of 0.1 % is a fixed interval of $\ln E$, so the photons per **log-spaced** energy bin are proportional to $G_1$. The spectrum is therefore sampled on bins equally spaced in $\ln E$ over $[0.1, 8] E_c$.

**The scan.** A scanner sweeps mask and substrate uniformly through the fan over a height $H$. At the source distance $L$ one mrad covers $L$[m] mm, so the scan-averaged flux density at the mask is

```math
\Phi(E) = \frac{\mathrm{d}\dot N/(\mathrm{d}\theta\,\mathrm{d}E)}{L\,H}\ \ \mathrm{photons\,s^{-1}\,mm^{-2}\,keV^{-1}} .
```

**Other sources** supply $\Phi(E)$ directly as a table of energies and values (`XraySpectrum::from_flux_density`). The `spectral_flux_density()` of the [X-ray tube](../sources/xray-tube.md) is absolute and stands in the next figure; the synchrotron-like spectrum of the [betatron](../sources/betatron.md) is relative.

<!-- sources-xray-tube-spectra -> processes/liga-deep-xray.md -->
<figure markdown="span">

![Log-scale tube spectra for W 60 kV, Mo 50 kV, Cu 40 kV and Rh 50 kV anodes: bremsstrahlung continua ending at each tube voltage, K lines for Mo, Cu and Rh and L lines for W; below, the Be window transmission for 100, 250 and 500 µm, reaching one half near 3.4 keV for 250 µm.](../assets/images/sim/sources-xray-tube-spectra-light.png#gh-light-mode-only)
![Log-scale tube spectra for W 60 kV, Mo 50 kV, Cu 40 kV and Rh 50 kV anodes: bremsstrahlung continua ending at each tube voltage, K lines for Mo, Cu and Rh and L lines for W; below, the Be window transmission for 100, 250 and 500 µm, reaching one half near 3.4 keV for 250 µm.](../assets/images/sim/sources-xray-tube-spectra-dark.png#gh-dark-mode-only)

<figcaption><strong>What a laboratory tube offers LIGA.</strong> (a) <code>spectral_flux_density(100 mm)</code> of the four anodes: Kramers bremsstrahlung to each Duane–Hunt limit, K lines above the K edge (Mo, Cu, Rh), only L lines for tungsten at 60 kV (K edge 69.5 keV). (b) The 250 µm Be window's transmission, the engine's filtered over unfiltered spectrum. <em>Model: Hard X-ray tube (W / Mo / Cu / Rh, 5–300 kV) 🔶 (✅ line energies, edges, Duane–Hunt limit and Be filtration; the Kramers continuum, line yields and absolute flux are simplified: no anode self-absorption, heel effect or backscatter).</em></figcaption>
</figure>

### Depth dose and exposure time

Every layer the beam crosses transmits $e^{-\mu(E)t}$ with the total attenuation $\mu$, while the energy deposited locally uses the **energy-absorption** coefficient $\mu_{en}$ (NIST tables, [Materials](../materials.md)). With $N_j$ photons s⁻¹ mm⁻² in bin $j$ the dose rate, in W mm⁻³ = kJ cm⁻³ s⁻¹, is

```math
\dot D(z) = \sum_j N_j\,E_j\,T_{\mathrm{beam}}(E_j)\,\mu_{en,j}\,e^{-\mu_j z},\qquad T_{\mathrm{beam}} = e^{-\mu_{\mathrm{mem}}t_{\mathrm{mem}}}\prod_f e^{-\mu_f t_f},
```

and the exposure time to reach the clearing dose is $t = D_{\mathrm{target}}/\dot D(T)$. Relative spectra use the same expression with normalized weights and are scaled so that $D(T) = D_{\mathrm{target}}$.

**The beam hardens.** Soft photons are absorbed near the surface, so the local decay rate $-\mathrm{d}\ln D/\mathrm{d}z$ falls with depth. Filters harden the beam before it arrives, which lowers the ratio of top to bottom dose.

**The two coefficients are not interchangeable.** In PMMA $\mu_{en}/\mu$ is 0.94 at 8 keV but 0.58 at 20 keV, because Compton photons leave.

<!-- liga-hardening -> processes/liga-deep-xray.md -->
<figure markdown="span">

![Depth-dose curves through 500 micrometres of PMMA for 0, 20 and 50 micrometres of aluminium filter, each scaled to 3 kJ/cm3 at the bottom, over a table: thicker filters flatten the curve below the 20 kJ/cm3 ceiling while the exposure time and the mean photon energy rise.](../assets/images/sim/liga-hardening-light.png#gh-light-mode-only)
![Depth-dose curves through 500 micrometres of PMMA for 0, 20 and 50 micrometres of aluminium filter, each scaled to 3 kJ/cm3 at the bottom, over a table: thicker filters flatten the curve below the 20 kJ/cm3 ceiling while the exposure time and the mean photon energy rise.](../assets/images/sim/liga-hardening-dark.png#gh-dark-mode-only)

<figcaption><strong>Harder beam, flatter dose, longer exposure.</strong> The soft photons are absorbed first, so the mean photon energy rises with depth and with filtering. Every curve is scaled to 3 kJ/cm³ at the bottom, behind 20 µm Au on 2 µm Ti; the times are absolute (bending magnet at 200 mA, 15 m, 50 mm scan). <em>Model: LIGA depth dose and exposure time ✅ (NIST μ/μ<sub>en</sub>, scan-averaged collimated beam, no beamline mirrors).</em></figcaption>
</figure>

The tests pin the first two rows of this figure, for 2.5 GeV, 1.5 T and 200 mA at $L = 15$ m and $H = 50$ mm. Without a filter the top receives 62 kJ/cm³, **20.8** times the bottom, in **605 s**: the resist is damaged. Behind 20 µm of aluminium it receives 8.6 kJ/cm³, **2.86** times the bottom, in **996 s** (55 mA·h), and the mean photon energy absorbed there rises from 2.9 to 6.0 keV.

The next figure is the filtered exposure in time. The absorbed dose grows linearly over the scan, the clearing-dose contour descends until it reaches the substrate at 996 s, and the engine's threshold development opens the columns. The electroforming and strip that close the sequence are a schematic; the engine stops at the developed resist.

<!-- liga-exposure-sequence -> processes/liga-deep-xray.md -->
<figure markdown="span">

![Animation of a LIGA exposure of 500 micrometre PMMA through 100 micrometre lines: the filtered depth dose, the dose building up over the 996 s scan as the clearing-dose contour descends to the substrate, the developed openings, then a labelled schematic electroforming and strip.](../assets/images/sim/anim/liga-exposure-sequence-anim-light.svg#gh-light-mode-only)
![Animation of a LIGA exposure of 500 micrometre PMMA through 100 micrometre lines: the filtered depth dose, the dose building up over the 996 s scan as the clearing-dose contour descends to the substrate, the developed openings, then a labelled schematic electroforming and strip.](../assets/images/sim/anim/liga-exposure-sequence-anim-dark.svg#gh-dark-mode-only)

<figcaption><strong>LIGA from exposure to developed PMMA: the clearing-dose contour descends to the substrate.</strong> A 2.5 GeV / 1.5 T bending magnet at 15 m exposes the PMMA in a 50 mm scan, through a 20 µm Al filter and a mask with 20 µm Au absorbers. Development is a threshold, without kinetics. Electroforming and strip are a schematic, not computed. <em>Model: LIGA / deep X-ray depth dose and exposure time ✅ · LIGA proximity diffraction ✅ (🔶 thin-screen absorber; pixel-averaged here) · Etch and pattern transfer 🗺️ (electroforming and strip schematic).</em></figcaption>
</figure>

### Proximity diffraction

Per energy bin the mask is a thin complex screen, $t_j(x,y) = m + (1-m) a_j$, with the open fraction $m$ and the transmission of the Au absorber

```math
a_j = e^{-\mu_{\mathrm{Au}} t/2}\,e^{-i\,2\pi\delta_{\mathrm{Au}} t/\lambda_j} .
```

Here $\mu$ comes from NIST and $\delta$ from the Henke/CXRO $f_1$ tables: $\delta = r_e\lambda^2 n_a f_1/2\pi$, where $f_1$ keeps its 30 keV value above 30 keV. The field propagates by the exact scalar angular spectrum, without the common phase $e^{ikd}$:

```math
U_j(x,y;d) = \mathcal F^{-1}\!\left[\mathcal F[t_j]\;e^{\,i2\pi d\left(\sqrt{\lambda_j^{-2}-f^2}-\lambda_j^{-1}\right)}\right] = a_j + (1-a_j)\,\mathcal F^{-1}\!\left[\mathcal F[m]\,H_j\right]
```

**Into the resist.** The resist index differs from 1 by only ~10⁻⁶, so the field keeps diffracting inside it, and depth $z$ sees $d = g + z$. The dose is $D(x,y,z) = s\sum_j W_j(z) |U_j(x,y;g+z)|^2$ with $W_j = N_jE_jT_j \mu_{en,j} e^{-\mu_j z}$.

**One straight edge** has an analytic paraxial solution,

```math
U = a + (1-a)\,\tfrac{1-i}{2}\Big[\big(\tfrac12 + C(v)\big) + i\big(\tfrac12 + S(v)\big)\Big],\qquad v = x\sqrt{2/(\lambda d)},
```

with the Fresnel integrals $C$ and $S$. For an opaque edge $|U|^2$ is 1/4 at the geometric edge, its first maximum is 1.3704 at $v = 1.2172$ [5], and it rises from 10 to 90 % over $0.829\sqrt{\lambda d}$.

<!-- liga-fresnel-edge -> processes/liga-deep-xray.md -->
<figure markdown="span">

![Left: dose across an absorber edge at 8 keV, where Fresnel diffraction gives the knife-edge 0.25 at the edge and ringing up to 1.37, unlike the smooth legacy Gaussian blur; right: dose across the edge at five depths of the polychromatic beam, the developed edge moving about 300 nm over 500 µm.](../assets/images/sim/liga-fresnel-edge-light.png#gh-light-mode-only)
![Left: dose across an absorber edge at 8 keV, where Fresnel diffraction gives the knife-edge 0.25 at the edge and ringing up to 1.37, unlike the smooth legacy Gaussian blur; right: dose across the edge at five depths of the polychromatic beam, the developed edge moving about 300 nm over 500 µm.](../assets/images/sim/liga-fresnel-edge-dark.png#gh-dark-mode-only)

<figcaption><strong>At a LIGA absorber edge the dose rings: Fresnel diffraction, not a Gaussian blur.</strong> (a) In monochromatic X-rays the default Fresnel model gives the knife-edge pattern, the legacy <code>gaussian</code> option a smoothed step. (b) In an unfiltered bending-magnet beam the developed edge (dots, 2.5 kJ/cm³ threshold) moves 310 nm over 500 µm; a straight line fitted through the five depths stands 0.033° from vertical. <em>Model: LIGA proximity diffraction ✅ (🔶 thin-screen absorber; no photo- or secondary-electron transport).</em></figcaption>
</figure>

**The legacy Gaussian option** blurs the partial-absorber intensity $T_{\mathrm{abs}} + (1-T_{\mathrm{abs}}) m$ with $\sigma = \tfrac12\sqrt{\lambda g}$, for the gap only. Its 10–90 % width is $1.28\sqrt{\lambda g}$, ~1.5× wider; it has no overshoot and does not grow with depth.

**Photoelectrons** are not transported. An optional Gaussian of the Grün range, $R_G[\mu\mathrm{m}] = 0.046 E^{1.75}[\mathrm{keV}]/\rho$ [6], stands in for them: off by default, and a deliberately crude upper bound.

**Development.** PMMA develops without a post-exposure bake, at the empirical rate $R = R_0(D/D_0)^q$ [3].

## Process regime

<!-- huv-table: stack -->

| Parameter | Typical value | Notes and references |
|---|---|---|
| Resist | PMMA (positive, scission); SU-8 (negative, crosslinking) | [2, 3] |
| Thickness | 10–1000 µm (PMMA); up to mm-scale SU-8 | [2, 3] |
| Aspect ratio | > 100:1, such as 500 µm / 5 µm | [2] |
| Bottom (clearing) dose, PMMA | 2–4 kJ/cm³ | window of the GG developer [3, 7] |
| Damage ceiling (top dose) | ~20 kJ/cm³ (foaming, T-topping) | [3, 7] |
| Spectrum | white beam of a bending magnet, E_c = 2–10 keV | 2.5 GeV and 1.5 T give E_c = 6.23 keV |
| Real beamlines (KIT/KARA) | 2.2–3.3 keV for X-ray masks, 2.5–12.4 keV for deep and 2.2–20 keV for ultra-deep lithography | [10] |
| Mask absorber | 10–25 µm of electroplated Au | [2, 7] |
| Mask membrane | 1–3 µm Ti or 100–500 µm Be | [7] |
| Proximity gap | ~10–500 µm; semiconductor proximity lithography used "tens of µm, shrinking with feature size" (10–15 µm for 100 nm features, 40–50 µm in IBM's early stepper) | [9]; Fresnel scale √(λg) ≈ 0.1–0.4 µm at 100 µm |
| Downstream | Ni/NiFe electroforming, injection moulding | not simulated |

LIGA was developed at Kernforschungszentrum Karlsruhe in the early 1980s to mass-produce separation nozzles for uranium enrichment, was first published by Becker et al. in 1982 [1], and became the canonical route to metal and polymer microstructures with extreme aspect ratios [2]. KIT's Institute of Microstructure Technology runs three LIGA beamlines at the KARA storage ring and makes structures from a few µm to several mm tall [10]. A sidewall runout below 0.1 µm over 500 µm of depth is routine [2, 3].

## What the code provides

The model is in [`deep_xray.rs`](../../crates/highuvlith-core/src/deep_xray.rs). Its attenuation data are in [`attenuation.rs`](../../crates/highuvlith-core/src/materials/attenuation.rs): μ/ρ and μ_en/ρ of NIST (Hubbell–Seltzer, 1 keV–20 MeV, edges resolved), and the photoabsorption of Henke below 1 keV [8].

<!-- huv-table: fields -->

| Item | What it gives |
|---|---|
| `XraySpectrum` | the spectrum: `Tabulated` (discrete lines), `BendingMagnet` (relative), `FluxDensity` (an absolute table with Voronoi cells) or `BendingMagnetBeamline` (absolute); `sample()` returns normalized weights, `sample_absolute()` photons s⁻¹ mm⁻² |
| `BendingMagnetBeamline` | ring energy, field, current, source distance, horizontal acceptance and vertical scan; from them the flux density, the power per mrad and incident, the field width and warnings |
| `BeamFilter` | a `Compound` and its thickness, with its transmission and complex amplitude transmission |
| `DeepXrayConfig` | all of the exposure; `pmma_default()` fills it |
| `depth_dose`, `expose_depth` | a `LigaExposure`: a profile of 128 samples scaled to the target, the exposure time, the dose rates and mean photon energies at top and bottom, the power density, the beam charge, `window_power_fraction` (a warning below 0.99) and warnings |
| `shadow_image`, `expose_volumetric` | the shadow normalized to the surface dose, and the dose as a `Grid3D` in kJ/cm³: Fresnel per bin and slice, periodic over the field, or the legacy blur |
| `fresnel_sampling` | the dose-weighted √(λg) at the top and √(λ(g+T)) at the bottom, whether the grid resolves them, a wrap-around check and `require_resolved()`; a grid that is too coarse converges to the pixel-averaged geometric shadow |
| `fresnel_edge_profile_1d`, `fresnel_profile_1d` | the straight edge as an `EdgeProfile` (edge positions, sidewall angle, largest gradient), and periodic 1D masks |
| `fresnel_integrals`, `knife_edge_field`, `knife_edge_intensity` | the analytic reference |
| `develop_depth`, `pmma_development_rate`, `dose_ratio`, `max_aspect_ratio`, `sidewall_dose_gradient` | development and metrics |

What consumes each stored field of `DeepXrayConfig`:

<!-- huv-table: fields -->

| Field | Used by | Status |
|---|---|---|
| `spectrum` | the energy bins of every dose path | live |
| `filters` | beam transmission (hardening) | live |
| `absorber` | complex transmission a_j (Fresnel), T_abs (Gaussian) | live |
| `membrane` | beam transmission | live |
| `resist` | μ (attenuation) and μ_en (deposition) | live |
| `resist_thickness_um` | depth grid, propagation distance, aspect ratio | live |
| `proximity_gap_um` | Fresnel distance g + z, or the Gaussian σ | live |
| `target_bottom_dose_kj_cm3` | dose scaling, exposure time | live |
| `damage_dose_kj_cm3` | `exceeds_damage_ceiling` | live |
| `photoelectron_blur` | the Grün Gaussian, in both models | live |
| `energy_bins` | log bins of the bending magnet, 100 by default | live |
| `proximity_model` | the lateral model: `Fresnel` (default) or `Gaussian` | live |
| `energy_range_kev` | another sampling window; `window_power_fraction` reports what it clips | live |
| `BendingMagnetBeamline`, every field | absolute flux, power, charge, warnings | live |
| multislice absorber, electron transport, mirrors, divergence | — | planned |

**How many bins.** Absorption edges make the bin sum first-order in the bin width. The dose ratio of the betatron example is 4.589 with 100 bins, 4.559 with 1,000, and 4.566 from the absolute table of 200 bins.

## Use it in Python

**Default scene:** 500 µm PMMA, 20 µm Au on 2 µm Ti, 100 µm gap, 2.5 GeV bending magnet.

<!-- verify-example -->
```python
import highuvlith as huv
from highuvlith import api

src = huv.SourceConfig.synchrotron_liga_bending_magnet()  # 2.5 GeV, 1.5 T, 200 mA
r = api.simulate_liga(source=src, source_distance_m=15.0, vertical_scan_mm=50.0,
                      filters=[("Al", 20.0)], grid_size=128, pixel_nm=200.0)
print(f"top/bottom {r.dose_ratio:.2f}, {r.exposure_time_s:.0f} s, "
      f"{r.exposure_charge_ma_h:.1f} mA h")
print(r.warnings[0].split(" (")[0])  # this grid is too coarse for the edge itself

# The sidewall at 10 nm sampling: the exact Fresnel solution of a straight edge
p = api.liga_edge_profile(filters=[("Al", 20.0)], dx_nm=10.0)
edges = [round(x, 1) for x in p.edge_positions_nm(2.5)]
print(edges, f"{p.sidewall_angle_deg(2.5):.4f} deg")

# An absolute flux density at the mask, such as that of an X-ray tube
r2 = api.simulate_liga(flux_density=[(7.999, 2.5e14), (8.001, 2.5e14)],
                       resist_thickness_um=200.0, membrane_thickness_um=0.0)
```

???+ success "Output"

    ```text
    top/bottom 2.86, 996 s, 55.3 mA h
    pixel 200.0 nm under-resolves the Fresnel scale sqrt(lambda d) = 162.0 nm
    [7.8, 42.4, 73.1, 104.2, 136.2] 0.0146 deg
    ```

The full warning adds that the lateral dose tends to the pixel-averaged geometric shadow on such a grid, and which pixel would resolve the edge (81 nm here).

## CLI and TOML

[`highuvlith deep`](../cli.md#deep) with `[deep] mode = "liga"` runs the exposure; [`examples/liga.toml`](../../examples/liga.toml) is the filtered scene above, and [Configuration](../configuration.md#mode-liga) lists every key with its default.

```bash
highuvlith deep --config examples/liga.toml --output /tmp/liga.json
```

<!-- huv-table: fields -->

| Keys | Meaning |
|---|---|
| `source_distance_m`, `vertical_scan_mm`, `horizontal_acceptance_mrad` | make the bending magnet of `[source]` absolute |
| `flux_density` | an absolute table at the mask, pairs of energy and flux density |
| `[[deep.filters]]`, `absorber`, `membrane` and their thicknesses | the hardening stack and the mask |
| `target_bottom_dose_kj_cm3`, `damage_dose_kj_cm3` | the clearing dose and the damage ceiling |
| `diffraction`, `energy_bins`, `photoelectron_blur` | `"fresnel"` or `"gaussian"`; log-energy bins; the optional Grün Gaussian |
| `strict_sampling` | refuse a grid that does not resolve the edge |
| `edge_profile`, `edge_dx_nm`, `edge_half_width_nm` | the straight-edge profile |

<details markdown="1">
<summary>Rust</summary>

```rust
use highuvlith_core::deep_xray::*;
use highuvlith_core::source_models::synchrotron::SynchrotronSource;

let spectrum = XraySpectrum::from_synchrotron_beamline(
    &SynchrotronSource::liga_bending_magnet(), 15.0, 5.0, 50.0).unwrap();
let config = DeepXrayConfig::pmma_default(spectrum);
let exposure = expose_depth(&config);  // exposure_time_estimate = Some(605.3 s)
let edge = fresnel_edge_profile_1d(
    &config, -2000.0, 2000.0, 10.0, &[0.0, 250.0, 500.0])?;
```

</details>

## Limits

- **Absorber:** the 20 µm Au is a thin screen for phase and amplitude. That holds while its own Fresnel scale $\sqrt{\lambda t_{\mathrm{abs}}}$ (≈ 55 nm at 8 keV) is small against $\sqrt{\lambda g}$ (≈ 125 nm at 100 µm); without a multislice through the absorber a ~10 % effect on the edge width is missing.
- **Beam:** a collimated, spatially coherent plane wave at normal incidence. There is no horizontal-fan runout, no source-size penumbra ($\sigma_s(g+z)/L$ is nm-scale for bending magnets) and no beamline mirror; emulate the high-energy cut-off of one with filters or a measured `FluxDensity` table.
- **Scan:** uniform and taller than the beam (≈ L/γ). The vertical angular profile is not modelled, and a scan shorter than 2L/γ is flagged.
- **Electrons:** no photoelectron or Auger transport beyond the optional Grün Gaussian. Secondary electrons and fluorescence from the absorber, membrane or substrate, which blur the mask edge and dose the resist bottom [11], are missing, and so is mask heating.
- **Resist:** no post-exposure bake (correct for PMMA), threshold development and a power-law rate only. The developed geometry can also go to the [depth map](volumetric-exposure.md#development-tier-1-threshold-depth-map) of the volumetric model.
- **Data:** $\mu_{en}$ of compounds follows the mixture rule, and $\delta$ above 30 keV uses $f_1$ at 30 keV.

<details markdown="1">
<summary>Validation — 36 core tests, 10 Python tests, 6 CLI tests</summary>

The core tests are in [`deep_xray.rs`](../../crates/highuvlith-core/src/deep_xray.rs).

Spectrum, dose and exposure time:

<!-- huv-table: fields -->

| Test | What it pins | Tolerance |
|---|---|---|
| `test_monochromatic_depth_dose_exponential` | one photon energy gives an exact exponential with 3 kJ/cm³ at the bottom | 1e-9 |
| `test_spectral_hardening_decay_slows_with_depth`, `test_filter_hardens_beam_lowers_ratio` | the decay rate falls with depth; a filter lowers the ratio | — |
| `test_sample_weights_sum_to_one` | normalized weights | 1e-12 |
| `test_bm_flux_constant_fixture` | 2.457e13 | 5e-4 |
| `test_bm_power_matches_radiated_power_formula` | 14.08 E⁴I/ρ W/mrad | 2e-3 |
| `test_bm_log_bins_are_photon_numbers` | photon normalization 5π/3, power normalization 8π/(9√3), mean photon energy 8/(15√3) E_c = 0.30792 E_c | 1e-3 |
| `test_flux_density_scaling_and_geometry` | an independent formula, and identity with `SynchrotronSource::bm_flux_per_mrad` | 1e-12 |
| `test_flux_density_table_voronoi_weights` | the weights of a table | 1e-12 |
| `test_from_synchrotron_bending_magnet` | E_c = 6.234 keV from the machine parameters | 1e-3 |
| `test_window_power_fraction_reports_clipping`, `test_energy_window_outside_data_range` | the clipping diagnostic; a window beyond the data is rejected, or truncated with a warning | 1e-12 |
| `test_absolute_dose_rate_and_exposure_time_fixture` | a hand calculation with NIST PMMA: 3755.7 s | 2e-4 |
| `test_bending_magnet_absolute_fixture_independent_numpy` | ratio 20.777 in 605.265 s without a filter, with mean photon energies of 2.852 keV at the top and 7.570 keV at the bottom; 2.85671 in 995.933 s behind the Al filter | 1e-5; 1e-4 for the energies |
| `test_bending_magnet_exposure_time_scaling` | scaling with current and scan | 1e-9 |

Proximity diffraction:

<!-- huv-table: fields -->

| Test | What it pins | Tolerance |
|---|---|---|
| `test_fresnel_integrals_fixture` | C and S against quadrature and tables | 1e-11 |
| `test_knife_edge_intensity_fixtures` | 0.25 at the edge, maximum 1.370443 at v = 1.2172, minimum 0.778251 at 1.8725 | 1e-5 |
| `test_knife_edge_field_matches_fft_propagation_including_phase` | FFT propagation of a wide slit reproduces the complex analytic edge field, which pins the phase sign of the absorber | 5e-3 |
| `test_edge_profile_opaque_monochromatic_matches_analytic` | the profile behind an opaque absorber is the analytic edge | 1e-9 |
| `test_fresnel_edge_width_vs_gaussian_blur_scale` | 10–90 % widths: 0.82878 √(λd) against 1.28155 √(λg) | 2e-3 |
| `test_edge_blur_grows_with_depth_in_fresnel_volume` | blur ∝ √(g + z) | 2 % |
| `test_fresnel_2d_matches_1d_periodic_profile` | 2D FFT = 1D FFT | 1e-9 |
| `test_fresnel_propagation_conserves_mean_intensity` | Parseval | 1e-9 |
| `test_fresnel_open_field_is_unity_and_absorber_floor_exact` | open field 1, and the floor behind the absorber | 1e-9 |
| `test_volumetric_fresnel_slices_match_shadow_image` | the slices of the volume are shadow images | 1e-9 |
| `test_photoelectron_blur_smooths_but_preserves_open_field` | the Grün blur | 1e-9 |
| `test_absorber_amplitude_uses_henke_delta` | the NIST transmission in \|a\|² and the Henke δ in the phase of the absorber | 1e-9; 2e-3 for the phase |
| `test_fresnel_sampling_check` | the sampling diagnostic | — |

Shadow, development and metrics:

<!-- huv-table: fields -->

| Test | What it pins | Tolerance |
|---|---|---|
| `test_shadow_image_open_brighter_than_absorber`, `test_volumetric_open_column_hits_target` | the shadow; the target dose at the bottom of an open column | 1e-6 |
| `test_edge_profile_sidewall_metrics`, `test_sidewall_gradient_detects_edge` | sidewall angle and dose gradient | — |
| `test_develop_depth_full_and_zero`, `test_pmma_development_rate_power_law`, `test_max_aspect_ratio_sanity`, `test_grun_range_fixture` | developed depth, development rate, aspect ratio, Grün range | 1e-12 |

- **Python:** `tests/python/test_liga.py` covers both lateral models, strict sampling, filters, the choice of spectrum, clipping, the absolute exposure times of a bending magnet and of a flux-density table, and the straight-edge profile; four more tests there check the materials bindings.
- **CLI:** in `commands/deep.rs`, `test_parse_liga_config`, `test_parse_liga_extended_options`, `test_liga_absolute_bending_magnet_exposure_time`, `test_liga_end_to_end_dose_ratio`, `test_liga_from_xray_tube_and_betatron_sources` and `test_liga_xray_tube_absolute_exposure_time_scaling`.

</details>

<details markdown="1">
<summary>Changes</summary>

**Three corrections, 2026-09-30.** Together they moved every LIGA number: the default 500 µm unfiltered stack went from a top/bottom ratio of ~7.4 (top ~22 kJ/cm³) to **20.8** (top 62 kJ/cm³).

- **Spectrum:** the bending magnet weighted **equal-width** energy bins with $G_1$, which is the photon number per *relative* bandwidth, so hard photons were over-weighted by a factor E. The bins are now log-spaced with weight $G_1$, pinned by the closed-form moments $\int G_1 dy = 8\pi/(9\sqrt3)$ and $\int G_1/y dy = 5\pi/3$ and the mean photon energy $8/(15\sqrt3) E_c$.
- **Absorber:** the hand-transcribed attenuation table of Au was ~1.9× too transparent at 4–20 keV. The NIST Hubbell–Seltzer data replaced it.
- **Dose:** it used μ instead of μ_en.

The attenuation data now reach 20 MeV, so the spectra of tubes and hard bending magnets are no longer clipped at 20 keV. The entry is in the [audit log](../capability-matrix.md#audit-log) of the capability matrix.

</details>

## References

1. E. W. Becker et al., *Naturwissenschaften* **69**, 520–523 (1982), doi:10.1007/BF00463495. The first LIGA paper: separation nozzles for uranium enrichment.
2. E. W. Becker, W. Ehrfeld, P. Hagmann, A. Maner and D. Münchmeyer, "Fabrication of microstructures with high aspect ratios and great structural heights by synchrotron radiation lithography, galvanoforming, and plastic moulding (LIGA process)," *Microelectron. Eng.* **4**(1), 35–56 (1986), doi:10.1016/0167-9317(86)90004-3.
3. W. Ehrfeld and H. Lehr, "Deep X-ray lithography for the production of three-dimensional microstructures from metals, polymers and ceramics," *Radiat. Phys. Chem.* **45**, 349–365 (1995).
4. K.-J. Kim, "Characteristics of synchrotron radiation," in *X-Ray Data Booklet*, Lawrence Berkeley National Laboratory, section 2.1: bending-magnet flux and G₁.
5. M. Born and E. Wolf, *Principles of Optics*: Fresnel diffraction at a straight edge. J. W. Goodman, *Introduction to Fourier Optics*: angular-spectrum propagation.
6. A. E. Grün, "Lumineszenz-photometrische Messungen der Energieabsorption im Strahlungsfeld von Elektronenquellen," *Z. Naturforsch.* **12a**, 89 (1957).
7. J. Mohr, W. Ehrfeld and D. Münchmeyer, "Requirements on resist layers in deep-etch synchrotron radiation lithography," *J. Vac. Sci. Technol. B* **6**, 2264 (1988).
8. J. H. Hubbell and S. M. Seltzer, *X-Ray Mass Attenuation Coefficients* (NIST, physics.nist.gov/PhysRefData/XrayMassCoef). B. L. Henke, E. M. Gullikson and J. C. Davis, *At. Data Nucl. Data Tables* **54**, 181 (1993) (CXRO, henke.lbl.gov).
9. H. I. Smith and M. L. Schattenburg, "X-ray lithography, from 500 to 30 nm: X-ray nanolithography," *IBM J. Res. Dev.* **37**(3), 319 (1993), doi:10.1147/rd.373.0319.
10. KIT Institute of Microstructure Technology, [LIGA beamlines at KARA](https://www.imt.kit.edu/2330.php) and [structure heights](https://www.imt.kit.edu/2332.php).
11. F. J. Pantenburg and J. Mohr, "Influence of secondary effects on the structure quality in deep X-ray lithography," *Nucl. Instrum. Methods B* **97**, 551–556 (1995).

**Where next:** ← [Volumetric exposure](volumetric-exposure.md) · [Grayscale](grayscale.md) → · Related: [Synchrotron](../sources/synchrotron.md) · [X-ray tube](../sources/xray-tube.md) · [Betatron](../sources/betatron.md) · [Materials](../materials.md) · [Configuration](../configuration.md#mode-liga)
