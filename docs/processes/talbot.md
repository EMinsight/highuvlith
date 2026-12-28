---
description: "Talbot and EUV interference lithography in highuvlith: the scalar angular-spectrum Talbot carpet, displacement (DTL) and achromatic (ATL) stationary images with half the mask period, and two-grating EUV-IL fringes of period p/2m — with the thin-mask and coherence approximations stated."
---

# Talbot lithography

**Status:** 🔶 Simplified — scalar Talbot carpets, DTL/ATL stationary images and two-grating EUV-IL fringes; thin Kirchhoff grating, perfect coherence, wavelength-independent coefficients · [matrix](../capability-matrix.md#deep-layer-and-non-projection-processes)

<p class="huv-lead">A grating lit by a coherent plane wave re-images itself every Talbot length, a printer without a lens for periodic arrays at EUV wavelengths. <code>talbot.rs</code> computes the resulting carpets, the stationary half-period images of displacement (DTL) and achromatic (ATL) Talbot lithography, and two-grating EUV interference (EUV-IL). Use it for periods, gaps and contrast, not for mask 3D effects: the grating is a thin screen.</p>

<div class="huv-physics" markdown>

<!-- talbot-schemes -> processes/talbot.md -->
<figure markdown="span">

![Four schemes behind a transmission grating and the lines each prints: a fixed gap inside the Talbot carpet (period p); the gap scanned over one Talbot length (p/2); a broad band beyond z_A = 2p²/Δλ (p/2); two gratings whose +m and −m orders cross at ±θ (p/2m).](../assets/images/diagrams/talbot-schemes-light.svg#gh-light-mode-only)
![Four schemes behind a transmission grating and the lines each prints: a fixed gap inside the Talbot carpet (period p); the gap scanned over one Talbot length (p/2); a broad band beyond z_A = 2p²/Δλ (p/2); two gratings whose +m and −m orders cross at ±θ (p/2m).](../assets/images/diagrams/talbot-schemes-dark.svg#gh-dark-mode-only)

<figcaption><strong>Four ways to copy a grating without a lens; three escape the fragile fixed gap.</strong> In (b) and (c) the carpet averages out to half the mask's period; in (d) only two beams cross, and their fringes do not change with height. The carpets use the paraxial orders 0 to ±4 of a grating 25 % open, with Δλ = λ/4 in (c). <em>Schematic, not to scale.</em></figcaption>
</figure>

<!-- huv-table: stack -->
| What is modelled | Grade | Dominant approximation | Details |
|---|---|---|---|
| Talbot / DTL / ATL proximity lithography | 🔶 Simplified | thin Kirchhoff grating, coherent normal illumination | [Propagation](#propagation-and-the-talbot-length) |
| Two-grating EUV interference lithography | 🔶 Simplified | ideal TE beams, no zero-order background | [EUV-IL](#two-grating-euv-interference) |
| Multi-beam interference / two-photon | ✅ Implemented (🔶 two-photon, scalar absorption) | the module that records the EUV-IL fringes | [Interference](interference-volumetric.md) |
| 3D development (fast marching) | ✅ Implemented | static rate field (downstream) | [Volumetric exposure](volumetric-exposure.md#development-tier-2-fast-marching) |
| Not modelled | — | mask 3D effects; grating coefficients that vary with λ; partial coherence; Fresnel coefficients at the resist | [Limits](#limits) |

**Same thing elsewhere:** Python `api.simulate_talbot(13.5, 100.0, exposure="atl", bandwidth_nm=0.3)` · CLI `highuvlith deep --config examples/talbot.toml` · TOML `[deep] talbot_mode = "atl"` · GUI [Volume viewer](../gui.md#volume-viewer) · physics → [Interference & two-photon](interference-volumetric.md)

</div>

## How it works

A wafer at one fixed gap prints a fragile image: halfway between two self-images [1] the grating appears shifted by half a period. Displacement Talbot lithography [4] scans the gap during the exposure, and achromatic Talbot lithography [5] exposes with a band of wavelengths. Both leave a stationary image with half the period of the mask.

The engine groups the Fourier orders of the grating into shells of equal $|\mathbf f|$ and propagates each shell with the exact or the paraxial angular-spectrum transfer function [3]. It then sums the shells coherently (a carpet), over a scanned gap (DTL) or over a spectrum (ATL). In the resist each order goes on with its own $k_z$ and absorption.

<details markdown="1">
<summary>Flowchart — from the orders of the grating to development</summary>

```mermaid
flowchart TD
    G["Grating t(x,y)<br/>Fourier orders c_nm"] --> S["Group orders into<br/>shells of equal |f|"]
    S --> P["Angular-spectrum transfer<br/>exp(i(k_z − k)z)"]
    P --> C["Coherent image / carpet<br/>|Σ P_s U_s|²"]
    P --> D["DTL: gap average<br/>sinc(δL/2π) shell weights"]
    P --> A["ATL: spectral average<br/>sinc / Gaussian envelopes"]
    C --> R["Resist volume<br/>(in-resist k_z, absorption)"]
    D --> R
    A --> R
    G2["Two gratings,<br/>+m / −m orders"] --> IL["InterferenceSetup<br/>Λ = p/(2m)"]
    R --> E["interference::expose<br/>→ PAC"]
    IL --> E
    E --> V["Volumetric development"]
```

</details>

<!-- talbot-carpet -> processes/talbot.md -->
<figure markdown="span">

![A Talbot carpet: the intensity behind a 100 nm grating, 25 percent open, lit at 13.5 nm repeats itself at the Talbot length and shows shifted and frequency-doubled images in between; beside it, the displacement Talbot image averaged over the gap has half the grating period.](../assets/images/sim/talbot-carpet-light.png#gh-light-mode-only)
![A Talbot carpet: the intensity behind a 100 nm grating, 25 percent open, lit at 13.5 nm repeats itself at the Talbot length and shows shifted and frequency-doubled images in between; beside it, the displacement Talbot image averaged over the gap has half the grating period.](../assets/images/sim/talbot-carpet-dark.png#gh-dark-mode-only)

<figcaption><strong>The grating re-images itself at the Talbot length, and averaging over the gap halves the period.</strong> (a) The ±10 orders of a binary amplitude grating are propagated exactly. The ±1 orders rephase after 1475 nm (2p²/λ, the paraxial length, is 1481 nm); the fine herringbone is the high orders beating. (b) Displacement Talbot lithography (DTL) prints this image by scanning the gap. <em>Model: Talbot / DTL / ATL 🔶 (scalar thin mask, coherent normal illumination, wavelength-independent grating coefficients).</em></figcaption>
</figure>

### Grating orders

The mask is a thin (Kirchhoff) screen, described by its Fourier orders:

```math
t(x, y) = \sum_{nm} c_{nm}\, e^{2\pi i (n x/p_x + m y/p_y)}
```

For a binary 1D grating, a "line" of width $f p$ and transmission $t_l$ is centred at $x = 0$ in a space of transmission $t_s$:

```math
c_0 = t_s + (t_l - t_s)\,f, \qquad c_n = (t_l - t_s)\, f\, \mathrm{sinc}(n f), \qquad \mathrm{sinc}(u) = \frac{\sin \pi u}{\pi u}.
```

**An amplitude grating** has $t_l = 1$ and $t_s = 0$, with the open fraction $f$.

**A phase grating** has $t_l = e^{i\varphi}$ and $t_s = 1$. A π step at 50 percent duty cycle suppresses the zeroth order and leaves $|c_{\pm1}|^2 = 4/\pi^2 \approx 0.405$.

**Arrays of round holes** use the exact Airy form factor, with $A$ the area of the unit cell and $S_{nm}$ the structure factor of its holes:

```math
c_{nm} = \frac{\pi r^2}{A}\, S_{nm}\, \frac{2 J_1(2\pi r |\mathbf f|)}{2\pi r |\mathbf f|}
```

The hexagonal lattice uses the rectangular supercell $a \times \sqrt3 a$ with $S = 1 + (-1)^{n+m}$.

**Any other unit cell** is sampled, and transformed exactly as a cell of piecewise-constant pixels.

### Propagation and the Talbot length

Each order is a plane wave of transverse frequency $\mathbf f = (n/p_x, m/p_y)$. With the common carrier $e^{ikz}$ dropped, the exact scalar (angular-spectrum) transfer through a medium of index $n_g$ is

```math
\begin{aligned}
U(\mathbf r, z) &= \sum_{nm} c_{nm}\, e^{2\pi i \mathbf f\cdot\mathbf r}\, e^{i(k_z - k)z} \\[.6em]
k_z - k &= -\frac{2\pi |\mathbf f|^2}{n_g/\lambda + \sqrt{(n_g/\lambda)^2 - |\mathbf f|^2}}
\end{aligned}
```

Orders with $|\mathbf f| > n_g/\lambda$ are evanescent and decay. The paraxial (Fresnel) approximation is $k_z - k = -\pi\lambda|\mathbf f|^2/n_g$. In it every order rephases after the **Talbot length** [2], and halfway there the image is shifted by $p/2$:

```math
z_T = \frac{2p^2}{\lambda}, \qquad U(x, z_T/2) = U(x + p/2, 0).
```

The exact rephasing length of the 0 and ±1 orders is a little shorter when $\lambda \ll p$:

```math
z_T^{\text{exact}} = \frac{\lambda}{1 - \sqrt{1 - \lambda^2/p^2}} = \frac{p^2}{\lambda}\left(1 + \sqrt{1 - \lambda^2/p^2}\right) = \frac{2p^2}{\lambda}\left(1 - \frac{\lambda^2}{4p^2} + \dots\right).
```

**It is an exact period of the field in two cases only:** when no higher order propagates ($p < 2\lambda$), or for a sinusoidal grating. With more propagating orders the non-paraxial field is quasi-periodic, so the revivals of a ±10-order carpet at 13.5 nm and a 100 nm period are approximate.

The fly-through pauses where the *paraxial* carpet halves its period, shifts and re-images. Its grating is 25 percent open: a 50 percent grating has no period-halved image at $z_T/4$. It is uniform there in the paraxial limit with all orders, and with the ±10 exact orders it still has a contrast of more than 0.5. This carpet and the one above are computed eight times finer in z than they are drawn, then averaged, so that the beats of the high orders do not alias.

<!-- talbot-flythrough-anim -> processes/talbot.md -->
<figure markdown="span">

![Animation: a cursor sweeps the Talbot carpet of a 100 nm grating, 25 percent open, at 13.5 nm, its profile drawn at right, pausing where the period halves, shifts by half and re-images; then a gap scanned from the Talbot length grows and its running average becomes the half-period DTL image.](../assets/images/sim/anim/talbot-flythrough-anim-light.svg#gh-light-mode-only)
![Animation: a cursor sweeps the Talbot carpet of a 100 nm grating, 25 percent open, at 13.5 nm, its profile drawn at right, pausing where the period halves, shifts by half and re-images; then a gap scanned from the Talbot length grows and its running average becomes the half-period DTL image.](../assets/images/sim/anim/talbot-flythrough-anim-dark.svg#gh-dark-mode-only)

<figcaption><strong>Fly through the carpet, then scan the gap: the running average converges to the half-period image of displacement Talbot lithography (DTL).</strong> The ±10 orders of a binary amplitude grating are propagated exactly. The cursor pauses where the paraxial carpet halves its period, shifts by p/2 and re-images; the exact one does so only approximately, because its high orders are non-paraxial. <em>Model: Talbot / DTL / ATL 🔶 (scalar thin mask, coherent normal illumination, wavelength-independent grating coefficients); computed, not measured.</em></figcaption>
</figure>

The difference between the exact and the paraxial carpet shows how much the higher orders matter:

<!-- site-talbot-exact-vs-paraxial -> processes/talbot.md -->
<figure markdown="span">

![The Talbot carpet behind a 100 nm grating at 13.5 nm from exact propagation and its difference from the paraxial carpet, which is large in the fine structure carried by the higher orders; below them the DTL image with half the period and the coherent row.](../assets/images/sim/site/site-talbot-exact-vs-paraxial-light.png#gh-light-mode-only)
![The Talbot carpet behind a 100 nm grating at 13.5 nm from exact propagation and its difference from the paraxial carpet, which is large in the fine structure carried by the higher orders; below them the DTL image with half the period and the coherent row.](../assets/images/sim/site/site-talbot-exact-vs-paraxial-dark.png#gh-dark-mode-only)

<figcaption><strong>Exact propagation changes the carpet's fine structure, but the self-image moves only to ≈ 1475 nm.</strong> A 100 nm binary amplitude grating, 50 % open, at 13.5 nm, ±10 orders. The paraxial self-image lies at 2p²/λ ≈ 1481 nm (dashed); at p/λ ≈ 7 the higher orders dephase. (c) The image at the dashed gap, 1481 nm, and the DTL average, at half the period. <em>Model: Talbot / DTL 🔶 (scalar thin mask, coherent normal illumination).</em></figcaption>
</figure>

**Explore it:** the playground's [Talbot carpet explorer](../playground/talbot-carpet.md?calc=talbot&scenario=self-image)
is a one-dimensional browser teaching toy on the same equations: move the plane through the
carpet to the self-image and the half-period shift, then switch on the gap scan.

### Shell formulation of incoherent averages

The transfer function depends on $|\mathbf f|$ only, so the orders are grouped into *shells* $s$ of equal $|\mathbf f|$ with the shell fields $U_s(\mathbf r) = \sum_{a \in s} c_a e^{2\pi i \mathbf f_a\cdot\mathbf r}$. Every exposure mode is then one sum with a Hermitian weight matrix:

```math
I(\mathbf r) = \sum_{st} W_{st}\, U_s\, U_t^*, \qquad W_{st} = \langle P_s P_t^*\rangle
```

**Coherent.** $W = P P^\dagger$ at the gap $g$.

**DTL.** The gap is scanned uniformly over $[g, g + L]$, which has a closed form:

```math
W_{st} = P_s P_t^*\big|_{g + L/2}\ \mathrm{sinc}\!\left(\frac{\delta_{st} L}{2\pi}\right), \qquad \delta_{st} = \partial_g(\phi_s - \phi_t)
```

In the paraxial model $\delta_{st} L/2\pi = -(n_s^2 - n_t^2)$ for $L = z_T$, so every cross term between different shells vanishes. The limit $L \to \infty$ is the **stationary image**, whose period is $p/2$:

```math
I_\text{DTL}(\mathbf r) = \sum_s |U_s(\mathbf r)|^2 \;\xrightarrow{\ \text{1D}\ }\; \sum_n |c_n|^2 + 2\,\mathrm{Re}\sum_{n>0} c_n c_{-n}^* e^{4\pi i n x/p}
```

**ATL.** The image is averaged over the spectrum at the gap $g$. Paraxially the phase of a cross term is linear in λ, $\phi_s - \phi_t = -\pi\lambda z (f_s^2 - f_t^2)$. For a flat-top band of full width $\Delta\lambda$, and with $f^2 = n^2/p^2$, the average is

```math
\left\langle e^{-i\pi\lambda z D/p^2}\right\rangle = e^{-i\pi\lambda_0 z D/p^2}\,\mathrm{sinc}\!\left(\frac{D\,\Delta\lambda\, z}{2p^2}\right), \qquad D = n^2 - n'^2.
```

The first zero of its slowest term ($D = 1$, orders 0 and ±1) defines the **achromatic distance**:

```math
z_A = \frac{2p^2}{\Delta\lambda}
```

For a Gaussian band of rms width $\sigma_\lambda$ the envelope is $\exp[-(\pi\sigma_\lambda z D/p^2)^2/2]$, about 0.03 at $z = z_A$ when the FWHM is $\Delta\lambda$. Beyond a few $z_A$ the ATL image equals the stationary DTL image, as panel (a) of the figure under [Two-grating EUV interference](#two-grating-euv-interference) shows.

With exact propagation the phase is not linear in λ. The spectrum is then split into bins, each with a linear phase across it: a sinc-weighted midpoint rule, which damps the rapidly varying high-order terms instead of aliasing them.

### Recording in the resist

Inside a resist of real index $n_r$, which may be below 1 at EUV, each order continues with its own $k_z$ at $\lambda/n_r$. It decays as $\exp(-\alpha z/(2\cos\theta))$ along its slanted path, the convention of [Interference & two-photon](interference-volumetric.md#the-field-and-its-period). **No Fresnel transmission coefficients or back-reflections are applied.**

The stationary DTL image contains only pairs of equal $|\mathbf f|$, which share the in-resist $k_z$. Apart from absorption it is the same at every depth, so DTL and ATL prints have essentially unlimited depth of field.

### Two-grating EUV interference

The +m order of one grating and the −m order of a second grating of the same period overlap [6] at $\pm\theta$ with $\sin\theta = m\lambda/p$, which requires $m\lambda < p$:

```math
\Lambda = \frac{\lambda}{2\sin\theta} = \frac{p}{2m}, \qquad V = \frac{2\sqrt{I_1 I_2}}{I_1 + I_2}, \qquad I_{1,2} = |c_{\pm m}|^2.
```

**The grating alone sets the fringe period.** The wavelength and the index of the resist drop out, by the same refraction invariance as in [two-beam interference](interference-volumetric.md#the-field-and-its-period). For $m = 1$ the printed half-pitch is $p/4$, the relation used at the PSI EUV-IL beamline [7].

`TwoGratingInterference::to_interference_setup` turns the geometry into a two-beam, TE-polarized `InterferenceSetup`, so the [interference module](interference-volumetric.md) handles the vector contrast and the absorption.

<!-- talbot-atl-euvil -> processes/talbot.md -->
<figure markdown="span">

![Left: image contrast against the mask–wafer gap for a 0.3 nm band, settling on the DTL value beyond the achromatic distance. Right: two-grating EUV fringes at 13.5 nm, 50 nm apart from the first orders and, half as bright, 25 nm from the second; the 6.7 nm first-order fringes lie on the 50 nm ones.](../assets/images/sim/talbot-atl-euvil-light.png#gh-light-mode-only)
![Left: image contrast against the mask–wafer gap for a 0.3 nm band, settling on the DTL value beyond the achromatic distance. Right: two-grating EUV fringes at 13.5 nm, 50 nm apart from the first orders and, half as bright, 25 nm from the second; the 6.7 nm first-order fringes lie on the 50 nm ones.](../assets/images/sim/talbot-atl-euvil-dark.png#gh-dark-mode-only)

<figcaption><strong>A bandwidth washes out the revivals; two gratings give fringes that ignore the wavelength.</strong> (a) Each dot is one gap behind a 100 nm grating, 25 % open. With a Gaussian band of 0.3 nm FWHM the contrast settles beyond z<sub>A</sub> on the value that a scanned gap (DTL) averages to. (b) The ±1 orders give p/2 at both wavelengths, the ±2 orders p/4. <em>Model: Talbot / DTL / ATL 🔶 · two-grating EUV-IL 🔶 (ideal gratings, no zero-order background); computed, not measured.</em></figcaption>
</figure>

## Process regime

The numbers follow from the formulas above at λ = 13.5 nm. [`examples/talbot.toml`](../../examples/talbot.toml) prints 1480.8 and 1474.0 nm for the two lengths, because its undulator model derives 13.506 nm.

| Quantity | Example | Notes |
|---|---|---|
| Wavelength | 13.5 nm (EUV undulator / HHG / SXRL); UV lasers for DTL | ATL and EUV-IL need spatially coherent sources |
| Mask period p | 100 nm (EUV); µm-scale for UV DTL | printed period p/2 (DTL/ATL, 1D) or p/(2m) (EUV-IL) |
| Talbot length | 2p²/λ = 1.48 µm (p = 100 nm, 13.5 nm) | exact 0/±1 value 1.475 µm |
| Achromatic distance | 2p²/Δλ = 66.7 µm (Δλ = 0.3 nm) | proximity gaps of 10²-µm scale |
| First-order efficiency | 1/π² ≈ 10 % (50 % slits), 4/π² ≈ 41 % (π phase) | sets the EUV-IL dose |
| EUV-IL angle | θ = 7.76° for m = 1, p = 100 nm, 13.5 nm | sin θ = mλ/p |

**Nothing on this page reproduces an experiment or is calibrated against one.** The reported values below are for orientation only.

<details markdown="1">
<summary>Reported experiments — for orientation only</summary>

| Topic | Reported | References |
|---|---|---|
| Achromatic Talbot lithography | 1D and 2D patterns with 50 nm features at EUV; depth of field described as "practically unlimited" | [5] |
| Displacement Talbot lithography | gap-integrated image independent of the mask–wafer gap | [4] |
| Coherent (single-plane) Talbot printing | table-top 46.9 nm laser, up to the 6th Talbot plane (not achromatic) | [8] |
| EUV-IL half-pitch records (PSI) | 7 nm [9], 6 nm [10]; 5 nm reported in 2024 with mirror interference lithography, two mirrors and a central stop [11] | [9–11] |
| EUV-IL resist screening | down to 18 nm half-pitch across resist families | [7] |
| PSI XIL-II beamline | ≈ 3 × 10¹⁵ photons s⁻¹ cm⁻² per 4 % bandwidth at 92 eV, 5 × 5 mm² field (user operation at SLS 2.0 was expected from mid-2026) | [12] |

</details>

## What the code provides

The module is [`talbot.rs`](../../crates/highuvlith-core/src/talbot.rs), and [`api.py`](../../python/highuvlith/api.py) wraps it as `simulate_talbot` and `simulate_euv_il`. Intensities are normalized to the incident plane wave, so a clear mask gives 1 everywhere.

<!-- huv-table: fields -->

| Item | What it gives |
|---|---|
| `Grating` | the periods (`period_y_nm` is `None` for a 1D grating) and the retained `orders`, each with `n`, `m` and a complex `amplitude` |
| `binary`, `binary_amplitude`, `binary_phase`, `sinusoidal_amplitude` | line gratings |
| `from_coefficients`, `from_profile`, `separable`, `from_unit_cell` | gratings from Fourier coefficients, from one sampled period, from two line gratings, or from a sampled 2D cell |
| `hole_array_square`, `hole_array_hexagonal` | arrays of round holes; the orders are cut off on a circle, so that the retained set keeps the symmetry of the lattice |
| `coefficient`, `efficiency`, `total_efficiency`, `transmission` | what a `Grating` answers: c_nm, \|c_nm\|², their sum, and t(x, y) |
| `TalbotSetup` | a grating with its `wavelength_nm`, `gap_index` and `propagation` (`AngularSpectrum` by default, or `Paraxial`) |
| `talbot_length_nm`, `talbot_length_exact_nm`, `propagating_efficiency` | its two Talbot lengths, and the summed efficiency of the orders that propagate |
| `field`, `intensity_plane`, `carpet` | the coherent field, one plane, and the carpet, averaged over a spectrum if one is given |
| `exposure_image`, `resist_volume` | the image at the wafer and the volume in the resist, for one `ExposureMode` |
| `ExposureMode` | `Coherent`, `Displacement`, `DisplacementStationary` or `Achromatic` |
| `Spectrum` | `FlatTop`, `Gaussian` or discrete `Lines`, summed incoherently, such as the harmonics of an HHG source |
| `ResistMedium` | the `index` and `absorption_per_nm` of the resist |
| `TwoGratingInterference` | EUV-IL from the ±m orders of a grating (`new`) or from two efficiencies (`from_efficiencies`): angle, fringe period, visibility, intensity, and `to_interference_setup` |

**Free functions.** `talbot_length_paraxial_nm`, `talbot_length_exact_nm`, `achromatic_distance_nm`, `two_grating_fringe_period_nm`, `dominant_period_nm`, `sinc` and `bessel_j1`.

**From intensity to development.** The volume of `resist_volume` feeds `interference::expose`, the one-photon Dill map to PAC, and then the bake and development tiers of [Volumetric exposure](volumetric-exposure.md).

What consumes each stored field:

<!-- huv-table: fields -->

| Field | Used by | Status |
|---|---|---|
| `Grating.period_x_nm`, `Grating.period_y_nm` | the frequencies of the orders, the Talbot lengths | live |
| `Grating.orders[].amplitude` | the shell fields U_s | live |
| `TalbotSetup.wavelength_nm` | the transfer function, the centre of the spectra | live |
| `TalbotSetup.gap_index` | k_z in the gap, z_T at λ/n_g | live |
| `TalbotSetup.propagation` | the exact or the Fresnel transfer | live |
| `bins` of `Spectrum::FlatTop` and `Spectrum::Gaussian` | the ATL quadrature with exact propagation; the paraxial closed forms ignore it | live |
| `ResistMedium.index`, `ResistMedium.absorption_per_nm` | k_z in the resist, the decay along the slanted path | live |
| `beam_intensity_1`, `beam_intensity_2` of `TwoGratingInterference` | the visibility of the fringes | live |
| `relative_phase_rad` of `TwoGratingInterference` | the position of the fringes | live |
| spatial coherence and angular spread of the source | — | planned |
| grating coefficients that vary with wavelength (a phase step ∝ 1/λ, n and k of an EUV absorber) | — | planned |
| rigorous diffraction at the grating (mask 3D, EMF) | — | not modelled, a [non-goal for now](../roadmap.md#explicit-non-goals-for-now) |
| Fresnel coefficients and substrate reflection at the resist | — | planned |
| a finite illuminated field (walk-off of high orders at large gaps) | — | planned |

## Use it in Python

**Default scene:** 100 nm amplitude grating, half open, at 13.5 nm; ±10 orders; 0.3 nm band.

`simulate_talbot` returns the carpet and the images of every mode, `simulate_euv_il` the fringes of two gratings. The example prints the Talbot length, the achromatic distance and the EUV-IL fringes:

<!-- verify-example -->
```python
from highuvlith.api import simulate_euv_il, simulate_talbot

res = simulate_talbot(13.5, 100.0, bandwidth_nm=0.3, max_order=10, nx=128,
                      resist_thickness_nm=50.0, resist_index=0.97,
                      absorption_per_nm=0.004, exposure="stationary",
                      dose_scale=15.0, dill_c=0.1)
res.carpet                      # (nz, nx) coherent Talbot carpet, rows = z
res.stationary_image            # DTL limit, period p/2
res.atl_image                   # spectral average at res.gap_nm (= 2 z_A)
res.pac_volume.depth_map(0.5)   # a VolumetricResult, ready for development
z_a_um = res.achromatic_distance_nm / 1000
print(f"z_T = {res.talbot_length_nm:.1f} nm, z_A = {z_a_um:.1f} µm")

il = simulate_euv_il(100.0, 13.5, order=1, intensity_ratio=0.8)
il.intensity.values             # the fringes in the resist
print(f"fringe period {il.fringe_period_nm:.1f} nm, visibility {il.visibility:.3f}")
```

???+ success "Output"

    ```text
    z_T = 1481.5 nm, z_A = 66.7 µm
    fringe period 50.0 nm, visibility 0.994
    ```

## CLI and TOML

[`highuvlith deep`](../cli.md#deep) with `[deep] mode = "talbot"` runs one of four modes; [`examples/talbot.toml`](../../examples/talbot.toml) is the achromatic one, and [Configuration](../configuration.md#mode-talbot) lists every key.

<!-- huv-table: fields -->

| Keys | Meaning |
|---|---|
| `talbot_mode` | `"carpet"`, `"dtl"`, `"atl"` or `"euv_il"` |
| `grating_period_nm`, `grating_type`, `duty_cycle`, `phase_rad`, `max_order` | the grating, `amplitude` or `phase`; the period defaults to `[mask] pitch_nm` |
| `propagation`, `gap_um` | the exact or the paraxial transfer; the gap |
| `carpet_z_max_um`, `carpet_nz` | the extent and the rows of the carpet |
| `scan_talbot_lengths` | the DTL scan |
| `bandwidth_nm`, `spectrum_shape` | the ATL band; the width defaults to the `bandwidth_pm` of the `[source]` model, divided by 1000 |
| `il_order` | the order m of EUV-IL |
| `n_medium`, `absorption_per_nm`, `z_span_nm`, `nz`, `dose_scale`, `dill_c`, `fill_threshold` | the resist volume, its dose and the threshold of the fill fraction |

Each mode rejects the keys it does not read, and names them: delete them when you change `talbot_mode` in the example.

```bash
highuvlith deep --config examples/talbot.toml --output /tmp/talbot.json  # summary
highuvlith deep --config examples/talbot.toml --output /tmp/talbot.png  # image or carpet
```

**What it reports.** The Talbot lengths, the achromatic distance, the printed period (from the DFT of the centre row), the image contrast and the PAC fill fraction. The GUI's [Volume viewer](../gui.md#volume-viewer) renders the same carpet.

<details markdown="1">
<summary>Rust</summary>

```rust
use highuvlith_core::talbot::{
    achromatic_distance_nm, ExposureMode, Grating, ResistMedium, Spectrum, TalbotSetup,
    TwoGratingInterference,
};
use highuvlith_core::types::{Grid2D, Grid3D};

// 100 nm binary amplitude grating (50 % open), orders |n| <= 10, at 13.5 nm.
let setup = TalbotSetup::new(Grating::binary_amplitude(100.0, 0.5, 10)?, 13.5)?;
let z_t = setup.talbot_length_nm(); // 2p²/λ ≈ 1481 nm

// Talbot carpet over two periods and two Talbot lengths.
let carpet = setup.carpet((0.0, 200.0), 128, (0.0, 2.0 * z_t), 256, None)?;

// ATL image beyond the achromatic distance (Gaussian band, 0.3 nm FWHM).
let spectrum = Spectrum::Gaussian { fwhm_nm: 0.3, bins: 256 };
let gap = 2.0 * achromatic_distance_nm(100.0, 0.3);
let mut image = Grid2D::<f64>::new(128, 1, (0.0, 200.0), (-0.5, 0.5))?;
setup.exposure_image(&mut image, gap, &ExposureMode::Achromatic(spectrum))?; // period 50 nm

// DTL volume in a 50 nm EUV resist → PAC → development tiers.
let mut vol = Grid3D::<f64>::new(128, 1, 16, (0.0, 200.0), (-0.5, 0.5), (0.0, 50.0))?;
let resist = ResistMedium { index: 0.97, absorption_per_nm: 0.004 };
setup.resist_volume(&mut vol, 1e5, &resist, &ExposureMode::DisplacementStationary)?;

// Two-grating EUV-IL: ±1 orders of 100 nm gratings → 50 nm fringes at any λ.
let il = TwoGratingInterference::new(&setup.grating, 13.5, 1)?;
let beams = il.to_interference_setup(0.97, 0.004)?; // an InterferenceSetup
```

</details>

## Limits

- **Thin, scalar mask:** the coefficients are Kirchhoff thin-mask transmissions. Absorber thickness, shadowing and the polarization effects of real EUV gratings (mask 3D) are not modelled. The coefficients do not change with wavelength across an ATL band, although a real phase step scales as 1/λ.
- **Perfect coherence:** normal plane-wave illumination. The angular spread of a real source blurs DTL and ATL images, a lateral smear that grows with the gap, and is not included.
- **Infinite mask:** every order is assumed to overlap everywhere. At large gaps a finite illuminated field loses the high orders near its edges.
- **Interfaces:** no Fresnel coefficients, no back-reflection and no standing waves at the resist. Absorption is a scalar decay per order.
- **EUV-IL:** the ideal overlap of two TE beams, with no background from the zeroth or higher orders and no walk-off of the beams over a band. The contrast loss of TM beams needs an `InterferenceSetup` built by hand.
- **Revivals:** with many propagating orders the exact field is only quasi-periodic in z. The self-image at the Talbot length is exact for the 0 and ±1 orders and approximate for the rest.

<details markdown="1">
<summary>Validation — 29 core tests, 7 Python tests, 2 CLI tests</summary>

The closed forms are pinned in [`talbot.rs`](../../crates/highuvlith-core/src/talbot.rs) against fixtures computed independently, with numpy and with 60-digit decimal series.

<!-- huv-table: fields -->

| Test | What it pins | Tolerance |
|---|---|---|
| `test_sinc_and_bessel_fixtures` | J₁ at 1, 5, 10 and 30 against a 60-digit power series; its first zero at 3.8317 | 1e-13 |
| `test_binary_amplitude_coefficients_fixture`, `test_binary_phase_coefficients_fixture` | c_n for f = 0.5 and 0.3 and for φ = π, π/2 and π/3; a π step at 50 % kills the zeroth order and puts 4/π² into each first order | 1e-15 |
| `test_parseval_total_efficiency` | Σ\|c_n\|² tends to the mean of \|t\|² | 1e-3 |
| `test_from_profile_is_exact_for_pixelated_profile` | the coefficients of a pixelated profile are exact | 1e-14 |
| `test_hole_array_coefficients_fixture` | square and hexagonal arrays; every other order of the hexagonal cell vanishes | 1e-13 |
| `test_unit_cell_sampler_converges_to_analytic_holes` | a 128² cell, supersampled 8 × 8, against the Airy coefficients | 2e-4 |
| `test_talbot_length_fixtures_and_limits` | 1481.48 and 1474.70 nm at p = 100 nm and λ = 13.5 nm; 2 + √3 against 4 at λ/p = 1/2; the ratio 1 − ε²/4 as λ/p → 0; scaling with p²; z_A and p/(2m) | 1e-8 |
| `test_paraxial_self_image_and_half_talbot_shift` | the revival at z_T and the shift by p/2 at z_T/2 | 1e-10 |
| `test_exact_first_order_pair_rephases_at_exact_length` | at λ/p = 0.6 the exact field revives at three exact z_T, and not at three times 2p²/λ | 1e-10 |
| `test_energy_conservation_with_evanescent_orders` | the mean intensity is Σ\|c_n\|² over \|n\| ≤ 7 at 5 µm, and over all orders at z = 0 | 1e-12 |
| `test_clear_mask_is_unity_everywhere`, `test_carpet_rows_and_revival`, `test_dominant_period_helper` | the normalization, the rows of the carpet, the period helper | 1e-9 |
| `test_dtl_stationary_equals_brute_force_gap_average` | paraxially, the closed-form scan over z_T, the stationary image and a brute-force average over 128 gaps agree | 1e-12 |
| `test_dtl_image_has_half_period_and_closed_form` | the period p/2, the 1D closed form, no dependence on the gap | 1e-12 |
| `test_pi_phase_grating_dtl_and_zero_order` | a π-phase grating has no zeroth order and prints p/2 | 1e-9 |
| `test_exact_finite_scan_converges_to_stationary` | with exact propagation a longer scan comes closer to the stationary image (residual 1.5e-2 over one z_T, 9.6e-6 over 100) | 0.02 at 20 z_T |
| `test_atl_flat_top_is_stationary_exactly_at_z_a` | a flat-top band is stationary at z_A and follows the closed form at z_A/2 | 1e-12; 5e-3 exact |
| `test_atl_gaussian_converges_beyond_z_a_only` | with exact propagation a Gaussian band (0.5 nm FWHM) is stationary at 2 z_A and unchanged at 2.5 z_A, but more than 0.05 away at 0.05 z_A | 2e-3 |
| `test_atl_carpet_washes_out` | the rows of an ATL carpet at 3 and 3.2 z_A are equal | 1e-3 |
| `test_hex_lattice_images_are_six_fold_symmetric` | the images of a hexagonal array are unchanged by a 60° rotation and by a lattice translation | 1e-12 |
| `test_index_matched_volume_equals_free_space_propagation` | a resist of index 1 without absorption is free space | 1e-10 |
| `test_dtl_volume_is_depth_invariant_up_to_absorption` | the stationary image is the same at every depth; absorption scales it by e^(−αz) | 1e-12 |
| `test_volume_feeds_pac_and_development` | the hand-off to exposure and development gives a modulated depth map | — |
| `test_euv_il_fringe_period_is_wavelength_independent` | 50 nm at 13.5 and 6.7 nm, 25 nm for m = 2, measured on the intensities of the `InterferenceSetup` | 1e-9 |
| `test_euv_il_visibility_formula` | V = 0.8 for beams of 4:1; the `InterferenceSetup` reproduces the analytic fringes | 1e-9 |
| `test_euv_il_beam_intensities_from_grating` | efficiencies of 1/π² (slits) and 4/π² (π phase) | 1e-15 |
| `test_invalid_inputs_rejected` | the guards | — |

- **Python:** in `tests/python/test_volumetric.py`, `test_talbot_lengths_and_paraxial_revival`, `test_talbot_dtl_prints_half_period`, `test_talbot_atl_converges_beyond_achromatic_distance`, `test_talbot_resist_volume_feeds_development`, `test_talbot_hex_hole_array_is_2d`, `test_euv_il_fringe_period_independent_of_wavelength` and `test_euv_il_visibility_and_beam_intensities`.
- **CLI:** `test_parse_talbot_config` and `test_talbot_end_to_end_modes` in `commands/deep.rs`.

</details>

## References

1. H. F. Talbot, "Facts relating to optical science. No. IV," *Philos. Mag.* **9**, 401–407 (1836): the discovery of self-imaging.
2. Lord Rayleigh, "On copying diffraction-gratings, and on some phenomena connected therewith," *Philos. Mag.* **11**, 196–205 (1881): the self-imaging distance $2p^2/\lambda$.
3. J. W. Goodman, *Introduction to Fourier Optics* (McGraw-Hill / Roberts & Co.): angular-spectrum and Fresnel transfer functions.
4. H. H. Solak, C. Dais and F. Clube, "Displacement Talbot lithography: a new method for high-resolution patterning of large areas," *Opt. Express* **19**, 10686–10691 (2011), doi:10.1364/OE.19.010686.
5. H. H. Solak and Y. Ekinci, "Achromatic spatial frequency multiplication: a method for production of nanometer-scale periodic structures," *J. Vac. Sci. Technol. B* **23**, 2705 (2005), doi:10.1116/1.2121735.
6. H. H. Solak, "Nanolithography with coherent extreme ultraviolet light," *J. Phys. D: Appl. Phys.* (2006): a review of EUV interference lithography with transmission gratings.
7. Mojarad, Gobrecht and Ekinci, *Sci. Rep.* **5**, 9235 (2015), doi:10.1038/srep09235: two-grating EUV-IL (half-pitch $p/4$), resist screening down to 18 nm half-pitch.
8. Isoyan et al., *J. Vac. Sci. Technol. B* **27**, 2931 (2009), doi:10.1116/1.3258144: generalized (coherent) Talbot imaging with a table-top 46.9 nm laser.
9. Mojarad et al., *Nanoscale* **7**, 4031 (2015), doi:10.1039/c4nr07420c: 7 nm half-pitch EUV-IL.
10. Fan and Ekinci, *J. Micro/Nanolithogr. MEMS MOEMS* **15**(3), 033505 (2016), doi:10.1117/1.JMM.15.3.033505: 6 nm half-pitch.
11. Giannopoulos et al., *Proc. SPIE* (2024), doi:10.1117/12.3010388: 5 nm half-pitch by mirror interference lithography (reported).
12. Paul Scherrer Institut, [XIL-II beamline](https://www.psi.ch/en/sls/xil) (X09LB): flux and field size.

**Where next:** ← [Interference & two-photon](interference-volumetric.md) · [Heralded ghost lithography](ghost-lithography.md) → · Related: [Volumetric exposure](volumetric-exposure.md) · [Alternatives to projection](../future/alternative-patterning.md) · [Configuration](../configuration.md#mode-talbot)
