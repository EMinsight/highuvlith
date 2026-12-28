---
description: "The depth-averaged 2D resist path: Dill ABC exposure, the Gaussian and chemically amplified post-exposure bakes, the Mack development rate and the centre-row vertical develop — with what each one does not model."
---

# Resist models

**Status:** 🔶 Simplified (✅ Gaussian bake) — depth-averaged 2D Dill exposure and centre-row Mack development; the chemically amplified bake is standard but uncalibrated · [matrix](../capability-matrix.md#resist-and-development)

<p class="huv-lead">The resist model turns an aerial image into a developed profile. On the 2D path, <code>resist.rs</code> exposes with one depth-averaged coupling scalar, bakes (Gaussian or chemically amplified) and etches the centre row straight down; the volumetric path reuses its bakes. Use it for dose trends and bake effects, not for predicting critical dimensions (CD): the chemistry is uncalibrated.</p>

<div class="huv-physics" markdown>

<!-- resist-chain-schematic -> processes/resist-models.md -->
<figure markdown="span">

![Six-step resist chain from photon to dissolution rate (photon, PAC or PAG decomposition, acid, bake diffusion, deprotection, Mack or threshold rate) with the depth-averaged 2D path above it and the z-resolved volumetric path below it, entering at exposure and leaving at development.](../assets/images/diagrams/resist-chain-schematic-light.svg#gh-light-mode-only)
![Six-step resist chain from photon to dissolution rate (photon, PAC or PAG decomposition, acid, bake diffusion, deprotection, Mack or threshold rate) with the depth-averaged 2D path above it and the z-resolved volumetric path below it, entering at exposure and leaving at development.](../assets/images/diagrams/resist-chain-schematic-dark.svg#gh-dark-mode-only)

<figcaption><strong>One chemistry, fed in 2D from above or in 3D from below.</strong> The two paths differ in the light that enters and in how the resist dissolves; sidewalls and standing waves need the volumetric one. PAC is the photo-active compound of a DNQ resist, PAG the photo-acid generator of a chemically amplified one (CAR), with acid h and quencher q; FMM is fast marching. <em>Schematic, not to scale.</em></figcaption>
</figure>

<!-- huv-table: stack -->
| What is modelled | Grade | Dominant approximation | Details |
|---|---|---|---|
| 2D resist exposure (Dill ABC) | 🔶 Simplified | one Beer–Lambert coupling scalar, no z-resolved dose | [Dill exposure kinetics](#dill-exposure-kinetics) |
| Post-exposure bake (anisotropic Gaussian) | ✅ Implemented | Fickian diffusion of m itself | [Post-exposure bake](#post-exposure-bake-2d-gaussian) |
| Chemically amplified bake (acid/quencher reaction–diffusion) | 🔶 Simplified | no acid loss, constant diffusivities, illustrative constants | [CAR bake](#chemically-amplified-resist-car-bake) |
| 2D development (Mack / threshold) | 🔶 Simplified | centre-row vertical etch, no lateral front | [Development](#development-on-the-centre-row) |
| Not modelled | — | z-resolved dose, bleaching, lateral fronts, sidewalls, T-topping, stochastics | [Limits](#limits) |

**Same thing elsewhere:** Python `ResistConfig.vuv_fluoropolymer()` · CLI `highuvlith deep --config examples/volumetric.toml` · TOML `[deep] peb = "car"` · GUI [Volume viewer](../gui.md#volume-viewer) · physics → [Pipeline](../pipeline.md)

</div>

## How it works

The 2D path is one chain: the aerial image is scaled by a coupling scalar, exposed by Dill kinetics, blurred (or reacted) by the bake, converted to a rate and etched vertically on the centre row.

<details markdown="1">
<summary>Flowchart — from the aerial image to the developed height</summary>

```mermaid
flowchart TD
    AER["Aerial image I(x, y)"] --> CPL["× effective coupling<br/>(depth-averaged Beer–Lambert)"]
    CPL --> DILL["Dill exposure<br/>m = exp(−C·D·I_eff)"]
    DILL --> PEB["Gaussian bake (peb_diffuse)<br/>separable blur, σ = L_D"]
    DILL --> CAR["CAR bake (car_peb_2d)<br/>h₀ = 1 − m → protected m"]
    PEB --> RATE["Mack or threshold<br/>rate R(m)"]
    CAR --> RATE
    RATE --> DEV["develop(): vertical etch<br/>h = max(d − R·t, 0)"]
```

</details>

<!-- resist-2d-chain -> processes/resist-models.md -->
<figure markdown="span">

![The depth-averaged resist chain for 150 nm lines on a 300 nm pitch: the aerial image and the Dill latent image at three doses, the same after a 30 nm Gaussian bake, the Mack rate law for three exponents with the threshold step, and the developed profile at 20, 40 and 60 s.](../assets/images/sim/resist-2d-chain-light.png#gh-light-mode-only)
![The depth-averaged resist chain for 150 nm lines on a 300 nm pitch: the aerial image and the Dill latent image at three doses, the same after a 30 nm Gaussian bake, the Mack rate law for three exponents with the threshold step, and the developed profile at 20, 40 and 60 s.](../assets/images/sim/resist-2d-chain-dark.png#gh-dark-mode-only)

<figcaption><strong>Depth collapses to one number: the 2D chain exposes and bakes a depth-averaged image and develops only the centre row.</strong> 150 nm lines at 300 nm pitch are exposed at 157.63 nm (NA 0.75, σ 0.7) in the default VUV resist, 150 nm thick. The constants of both rate laws in (c) are illustrative, not a calibration. <em>Model: 2D exposure 🔶 (depth-averaged) · 2D development 🔶 (centre row) · Gaussian PEB ✅.</em></figcaption>
</figure>

### Dill exposure kinetics

The normalized concentration $m$ of the photo-active compound (PAC) is 1 when unexposed and 0 when fully exposed. It follows first-order Dill kinetics [1] under the dose $D$ (mJ/cm²):

```math
m(x,y) = \exp\left(-C \, D \, I_\mathrm{eff}(x,y)\right),
\qquad
I_\mathrm{eff} = I_\mathrm{aer} \cdot \frac{1 - e^{-\alpha d}}{\alpha d}
```

Here $C$ (cm²/mJ) is the exposure rate constant, and the second factor averages the Beer–Lambert decay over the resist thickness $d$ [3]. The absorption coefficient has a bleachable part $A$ and a non-bleachable part $B$:

```math
\alpha(m) = A\,m + B \quad [\mu\mathrm{m}^{-1}]
```

The coupling factor is evaluated once, at $m = 1$, so **bleaching does not evolve during 2D exposure**: $A$ enters only through the initial $\alpha$. For an optically thin film ($\alpha d < 0.01$) the coupling is set to 1. The split-step model that consumes $A$ dynamically belongs to the [volumetric path](volumetric-exposure.md#split-step-dill-bleaching).

For a chemically amplified resist the same Dill map describes the decomposition of the photo-acid generator (PAG): $m$ is the remaining PAG fraction and $1 - m$ the photogenerated acid. Panel (a) above shows $m(x)$ at 10, 30 and 50 mJ/cm² for the default resist, whose $C$ is 0.02 cm²/mJ and whose coupling factor is 0.953.

### Post-exposure bake (2D Gaussian)

`peb_diffuse` blurs the latent image with a separable Gaussian whose standard deviation is the diffusion length $L_D$ (`peb_diffusion_nm`), or $\sigma = L_D / \mathrm{pixel_{nm}}$ in pixels. The kernel is truncated at $3\sigma$, normalized to unit sum and applied along x, then y, with clamped (replicate) boundaries; a length of 0 changes nothing. This is isotropic Fickian diffusion of $m$ itself, panel (b) above, and it is what `SimulationEngine.compute_resist_profile` uses in Python.

The exact spectral helpers and the reaction–diffusion bake below are separate entry points. On the 2D path the reaction–diffusion bake is `car_peb_2d` in Rust or, from Python, `peb_car` on a volume of one slice.

**Explore it:** the playground's [resist blur explorer](../playground/resist-blur.md?calc=resistblur&scenario=long-bake) is a one-dimensional browser teaching toy, not this resist chain; its *30 nm bake* scenario blurs a 112 nm immersion grating by the default 30 nm diffusion length, which keeps only about a quarter of the contrast the lens delivered.

### Exact spectral diffusion helpers

Diffusion for a time $t$ is a Gaussian of standard deviation $\sigma = \sqrt{2Dt}$ per axis. Two helpers apply it exactly in Fourier space, one axis at a time, on `(z, y, x)` arrays. For $N$ samples of spacing $h$ along the axis they multiply the spectrum:

```math
\begin{aligned}
\text{Gaussian:}\quad & \hat c(f) \leftarrow \hat c(f)\; e^{-2\pi^2\sigma^2 f^2} \\[.6em]
\text{lattice:}\quad & \hat c_k \leftarrow \hat c_k\, \exp\left[-\frac{\sigma^2}{h^2}\left(1 - \cos\frac{2\pi k}{N}\right)\right]
\end{aligned}
```

**The Gaussian**, `gaussian_diffuse_axis`, solves the heat equation exactly for the band-limited (trigonometric) interpolant of the samples and conserves mass. On sharp data it has small negative side lobes when σ is below ~1.5 samples.

**The lattice kernel**, `lattice_diffuse_axis`, solves the three-point semi-discrete diffusion equation exactly: the kernel is $e^{-t} I_n(t)$ with $t = (\sigma/h)^2$. It is strictly positive, its variance is exactly $\sigma^2$ for any $\sigma$, and it has an $O(h^2)$ dispersion error on barely resolved frequencies. The chemically amplified bake uses it because it preserves positivity.

**Boundaries.** `DiffusionBoundary::Periodic` uses the plain FFT, which matches the periodic field of the aerial engine. `DiffusionBoundary::Reflecting` means zero flux, through the half-sample-symmetric even extension of length $2N$ (the DCT-II eigenbasis of the Neumann problem).

**A bake resolved in depth**, `peb_diffuse_anisotropic`, combines them with independent lateral and vertical lengths; z always has zero flux, at the air and at the substrate. With `vertical_diffusivity_scale` the vertical diffusivity varies with depth, $D_z(z_k) = D_\mathrm{ref} s_k$ with $\sigma_z^2 = 2 D_\mathrm{ref} t$, and the z axis gets a propagator of the finite-volume operator $\partial_z s(z) \partial_z$ that is exact in time. `PebDiffusion::with_exponential_depth_profile` builds $s(z) = 1 + (r - 1)e^{-z/\delta}$, with $r > 1$ for acid that is more mobile near the top and $r < 1$ for a denser skin. It is a convenience, not a fitted law.

<details markdown="1">
<summary>Solver details — side lobes, the depth-dependent propagator, the CAR time integration</summary>

**Side lobes of the band-limited Gaussian.** A unit impulse undershoots by −1.8·10⁻² at σ = 0.5 sample, −1.6·10⁻⁴ at σ = 1, −2.3·10⁻⁷ at σ = 1.5 and −2.6·10⁻¹¹ at σ = 2. Smooth, well-sampled fields are unaffected.

**Depth-dependent vertical diffusivity.** The z axis gets the propagator $\exp\big((\sigma_z^2/2) L_s\big)$, exact in time, of the cell-centred finite-volume operator $L_s = \partial_z s(z) \partial_z$, with harmonic-mean face diffusivities and zero flux at both ends. It is computed by uniformization plus scaling and squaring. Every term is entrywise non-negative, so the propagator preserves positivity and conserves mass to roundoff. The lateral operator (constant $D$) commutes with the vertical one, so the axis-by-axis split is exact.

**CAR time integration.** Strang operator splitting: a half step of diffusion of $h$ and $q$ with the exact lattice kernel (lateral per `lateral_boundary`, z reflecting), a full step of **exact** local reaction, and another half step of diffusion. Consecutive half steps are merged into one full step, which is exact because the diffusion propagators compose.

```mermaid
flowchart TD
    H0["h₀ = 1 − m_exp<br/>q₀ uniform, m₀ = 1"] --> D1["½Δt lattice-exact<br/>diffusion of h, q"]
    D1 --> R["Δt exact local reaction<br/>h, q closed form<br/>m ×= exp(−k_amp ∫h dt)"]
    R --> D2["½Δt diffusion<br/>(merged with the next ½Δt)"]
    D2 -->|"repeat to t_PEB"| R
    D2 --> OUT["protected m, h, q,<br/>neutralized total"]
```

The local pair $\dot h = \dot q = -k_q h q$ conserves $c = h - q$ and has a closed form. With $a = |c|$, $F = 1 - e^{-k_q a \Delta t}$ and $\phi = F/(k_q a \Delta t)$:

```math
\begin{aligned}
c \ge 0:\quad & h' = \frac{h}{1 + q\,k_q\Delta t\,\phi}, \qquad q' = \frac{q\,e^{-k_q a\Delta t}}{1 + q\,k_q\Delta t\,\phi} \\[.6em]
& \int h\,dt = a\,\Delta t + \frac{\ln(1 + q\,k_q\Delta t\,\phi)}{k_q} \\[1.2em]
c < 0:\quad & h' = \frac{h\,e^{-k_q a\Delta t}}{1 + h\,k_q\Delta t\,\phi}, \qquad q' = \frac{q}{1 + h\,k_q\Delta t\,\phi} \\[.6em]
& \int h\,dt = \frac{\ln(1 + h\,k_q\Delta t\,\phi)}{k_q}
\end{aligned}
```

The deprotection over the same substep is exact, $m' = m \exp(-k_\mathrm{amp}\int h \mathrm{d}t)$. These forms stay finite as $a \to 0$, $q_0 \to 0$, $h_0 \to 0$ or $k_q \to 0$.

**The step.** Both substeps are unconditionally stable, so the step limit is an **accuracy** limit on the $O(\Delta t^2)$ splitting error. The automatic step keeps the diffusion length per step at or below one sample on every diffused axis ($\Delta t \le h^2 / 2D_\mathrm{max}$), capped by `max_time_step_s`, with an integer number of steps that ends exactly at `peb_time_s`. Without diffusion a single exact step is taken, and a bake that would need more than 10⁶ steps is rejected.

**The result.** `CarPebResult` returns `protected`, `acid`, `quencher`, `steps`, `time_step_s` and `neutralized_total`, the difference between $\sum h_0$ and $\sum h$.

</details>

### Chemically amplified resist (CAR) bake

`car_peb` solves the standard Mack/PROLITH-class post-exposure bake [3]. All concentrations are normalized to the initial PAG concentration, so the rate constants are in 1/s:

```math
\begin{aligned}
\frac{\partial m}{\partial t} &= -k_\mathrm{amp}\, m\, h \\[.6em]
\frac{\partial h}{\partial t} &= D_h \nabla^2 h - k_q\, h\, q \\[.6em]
\frac{\partial q}{\partial t} &= D_q \nabla^2 q - k_q\, h\, q
\end{aligned}
```

Here $h$ is the acid, $q$ the base quencher and $m$ the fraction of protected (blocked) sites. The bake starts from $h_0 = 1 - m_\mathrm{exposure}$, the decomposed PAG of the Dill latent image, from a uniform $q_0$ (`quencher_initial`) and from $m = 1$. The lateral diffusivities are $D_h$ and $D_q$; `vertical_diffusivity_ratio`, $D_z/D_{xy}$, scales the vertical ones. After the bake the Mack rate consumes $m$: 1 is protected and slow, 0 deprotected and fast. The time integration is the Strang splitting of the solver details above.

**On the 2D path** `car_peb_2d` treats the depth-averaged `LatentImage` as a single slice without vertical diffusion and writes the protected fraction back into `latent.pac`. `development_rate` and `develop` consume it unchanged; after the call `pac` holds the protected-site fraction, not the PAG.

**The CAR constants are illustrative, not a calibration of this code.** Deprotection is first order in acid, no acid is lost by evaporation or trapping, and the diffusivities are constant, whatever the deprotection or the free volume. The [default values](#car-bake-defaults-and-a-literature-reference-point) are not a fit to a specific resist.

<!-- resist-car-deprotection -> processes/resist-models.md -->
<figure markdown="span">

![Left: deprotection profiles across a 128 nm period for quencher loadings 0 to 0.3, sharper and narrower with more quencher. Right: cross-sections through a 150 nm resist showing standing-wave bands in the photo-acid after exposure and their smoothing into a deprotected trench after the bake.](../assets/images/sim/resist-car-deprotection-light.png#gh-light-mode-only)
![Left: deprotection profiles across a 128 nm period for quencher loadings 0 to 0.3, sharper and narrower with more quencher. Right: cross-sections through a 150 nm resist showing standing-wave bands in the photo-acid after exposure and their smoothing into a deprotected trench after the bake.](../assets/images/sim/resist-car-deprotection-dark.png#gh-dark-mode-only)

<figcaption><strong>More quencher, less deprotection and a steeper edge.</strong> The acid/quencher reaction–diffusion runs at the default rates (60 s, k<sub>amp</sub> 0.1 s⁻¹, D<sub>acid</sub> 2 nm²/s). (a) starts from one fixed acid profile, (b, c) from a volumetric latent image of 150 nm lines at 300 nm pitch (157.63 nm, NA 0.75) in 150 nm of resist on silicon, so standing waves band the acid. <em>Model: volumetric exposure 🔶 · chemically amplified bake 🔶 (standard Mack/PROLITH-class equations; illustrative constants, no acid loss).</em></figcaption>
</figure>

### Mack development rate

`DevelopmentModel::Mack` implements the Mack "kinetic" rate [2], in nm/s:

```math
R(m) = R_\mathrm{max}\,\frac{(a+1)(1-m)^n}{a + (1-m)^n} + R_\mathrm{min},
\qquad
a = \frac{n+1}{n-1}\,(1 - m_\mathrm{th})^n
```

$m$ is clamped to $[0, 1]$ first; panel (c) above shows the rate for $n = 1$, 3 and 10. The prefactor $a$ is singular at $n = 1$, so for $|n - 1| < 10^{-12}$ the code falls back to the linear interpolation $R = R_\mathrm{max}(1 - m) + R_\mathrm{min}$.

`DevelopmentModel::Threshold` is the fast alternative: 1000 nm/s where $m < m_\mathrm{threshold}$, 0.01 nm/s otherwise. For a chemically amplified resist, $m$ is the protected fraction after the bake.

### Development on the centre row

`develop()` reads the rate on the **centre row only** (`ny / 2`) of the 2D rate image and etches each column straight down:

```math
h(x) = \max\big(d - R(m(x, y_c))\cdot t_\mathrm{dev},\; 0\big)
```

There is no lateral development front, no rate that varies with depth and no profile resolved in y: the result is a 1D cross-section, panel (d) above. That is adequate for symmetric line/space cuts at best focus. For sidewall angle, undercut, surface inhibition or developer depletion use the fast-marching or level-set tier of [volumetric exposure](volumetric-exposure.md#dissolution-rate-law).

## Process regime

The defaults, `ResistParams::vuv_fluoropolymer`, model a VUV (157 nm) fluoropolymer resist; every parameter can be set.

| Quantity | Default | Typical range modelled |
|---|---|---|
| Thickness | 150 nm | 50–400 nm (one thin layer; thick resists are volumetric or LIGA) |
| Dill A (bleachable) | 0.2 µm⁻¹ | 0.1–0.3 µm⁻¹ for VUV fluoropolymers (≪ DUV novolacs) |
| Dill B (non-bleachable) | 0.45 µm⁻¹ | 0.3–0.6 µm⁻¹ |
| Dill C | 0.02 cm²/mJ | resist-dependent |
| PEB diffusion length | 30 nm | 0–50 nm |
| Mack rate | R_max 100 nm/s, R_min 0.1 nm/s, m_th 0.5, n 3 | — |
| Dose | 30 mJ/cm² (pipeline default) | 10–50 mJ/cm² |
| Aspect ratio | ≲ 3 (thin film, vertical etch only) | — |

### CAR bake defaults and a literature reference point

The values of `CarParams::default()` are illustrative:

| Quantity | Default | Typical range modelled |
|---|---|---|
| Bake time | 60 s | 30–120 s |
| k_amp (deprotection) | 0.1 s⁻¹ | resist- and temperature-dependent |
| k_q (neutralization) | 10 s⁻¹ | fast relative to the bake |
| Quencher loading q₀ | 0.15 of the PAG | 0.05–0.3 |
| Acid diffusivity D_h | 2 nm²/s, or √(2D_h t) ≈ 15.5 nm at 60 s | diffusion lengths 5–30 nm |
| Quencher diffusivity D_q | 0.5 nm²/s | usually ≤ D_h |
| Vertical ratio D_z/D_xy | 1 | < 1 for interface-hindered vertical diffusion |

<details markdown="1">
<summary>Reported values — a calibrated EUV CAR model and an estimated deprotection blur; not used as defaults, not a calibration of this code</summary>

Representative values from the literature for a calibrated EUV CAR model [4]:

<!-- huv-table: stack -->

| Quantity | Reported value | Mapping onto `CarParams` |
|---|---|---|
| PAG / quencher loading | 0.4 nm⁻³ / 0.04 nm⁻³ | `quencher_initial` ≈ 0.1 (quencher / PAG) |
| Acids per absorbed EUV photon | 2 (≈ 3 nm electron range) | sets the scale of h₀; the electron blur is outside this model |
| Estimated deprotection blur¹ | ≈ 2–3.5 nm at 90 °C PEB, 4.5–5.5 nm at 110 °C | a first guess is D_h ≈ σ²/(2t_PEB): σ = 3 nm over 60 s gives 0.075 nm²/s |
| Organic CAR absorption at 13.5 nm | ≈ 4.8 µm⁻¹ (a 35 nm film absorbs ≈ 15 %) [5] | the Dill absorption Am + B in µm⁻¹ (exposure, not the bake) |

*¹ σ of a Gaussian point-spread function: a rough fit, without acid–quencher reactions, to the thickness a film lost after low-energy-electron exposures, so a blur through the depth.*

The default diffusion length of `CarParams` (≈ 15.5 nm) is therefore long for an EUV CAR; set the diffusivities from the estimated blur when modelling EUV.

The model is a deterministic continuum. Photon shot noise and the counting statistics of acid and quencher, to which the same calibrated model attributes 46 %, 22 % and 32 % of the LER budget [4], are outside it. So is the trade-off between resolution, LER and sensitivity that the Z-factor $Z = \mathrm{HP}^3 \cdot \mathrm{LER}^2 \cdot \mathrm{dose}$ summarizes [6]; see [The stochastic frontier](../future/stochastic-frontier.md).

</details>

## What the code provides

Everything lives in [`resist.rs`](../../crates/highuvlith-core/src/resist.rs).

<!-- huv-table: fields -->

| Item | What it gives |
|---|---|
| `ResistParams` | thickness, Dill A, B and C, bake length and development model, with the defaults of `vuv_fluoropolymer()`; `absorption(m)`, in nm⁻¹, and `effective_coupling()` |
| `expose(aerial, dose, &params)` | a `LatentImage`: the 2D PAC field m |
| `peb_diffuse` | the 2D Gaussian bake with a truncated kernel |
| `gaussian_diffuse_axis`, `lattice_diffuse_axis`, `peb_diffuse_anisotropic` | the exact spectral bakes, per axis |
| `car_peb`, `car_peb_2d` | the chemically amplified bake, from `CarParams` to `CarPebResult` |
| `development_rate`, `develop` | the rate image, and a `ResistProfile` (`x_nm`, `height_nm`) |

The stored fields of `ResistParams`, and what consumes each one:

<!-- huv-table: fields -->

| Field | Used by | Status |
|---|---|---|
| `thickness_nm` | `effective_coupling`; the height clamp of `develop` | live |
| `dill_a` (µm⁻¹) | `absorption(m)` → coupling, at m = 1 here and dynamically in volumetric bleaching | live |
| `dill_b` (µm⁻¹) | `absorption(m)` → coupling | live |
| `dill_c` (cm²/mJ) | the exponent in `expose` | live |
| `peb_diffusion_nm` | σ of `peb_diffuse`, passed by `SimulationEngine.compute_resist_profile` | live |
| `development` | `development_rate` → `develop`, fast marching, level set; `Mack { r_max, r_min, m_th, n }` or `Threshold` | live |

The fields of `CarParams`, for `car_peb`, `car_peb_2d` and `PebModel::ChemicallyAmplified`:

<!-- huv-table: fields -->

| Field | Used by | Status |
|---|---|---|
| `peb_time_s` | the bake duration (step count) | live |
| `k_amp_per_s` | deprotection, m′ = m·exp(−k_amp ∫h dt) | live |
| `k_quench_per_s` | exact local neutralization | live |
| `quencher_initial` | uniform q₀, as a fraction of the PAG | live |
| `acid_diffusivity_nm2_s` | lattice diffusion of h | live |
| `quencher_diffusivity_nm2_s` | lattice diffusion of q | live |
| `vertical_diffusivity_ratio` | D_z = ratio · D_xy for both species | live |
| `lateral_boundary` | periodic or reflecting x and y (z always has zero flux) | live |
| `max_time_step_s` | an optional cap on the splitting step | live |
| acid evaporation and trapping loss, deprotection-dependent diffusivity, higher reaction orders | — | planned |

The fields of `PebDiffusion`, for `peb_diffuse_anisotropic` and `PebModel::Gaussian`:

<!-- huv-table: fields -->

| Field | Used by | Status |
|---|---|---|
| `lateral_nm` | σ of the x and y passes | live |
| `vertical_nm` | σ of the z pass (the reference σ with a depth profile) | live |
| `vertical_diffusivity_scale` | the propagator for a depth-dependent D_z; one value per slice | live |
| `lateral_boundary` | periodic or reflecting x and y | live |
| depth-dependent lateral diffusivity | — | planned |

## Use it in Python

The 2D chain, end to end; the factories are in [`py_config.rs`](../../crates/highuvlith-py/src/py_config.rs). The example prints the range of the remaining height along the developed centre row:

<!-- verify-example -->
```python
import highuvlith as huv

resist = huv.ResistConfig(
    thickness_nm=150.0,
    dill_a=0.2, dill_b=0.45, dill_c=0.02,
    peb_diffusion_nm=30.0,
    model="mack",  # or "threshold"
)
# or: resist = huv.ResistConfig.vuv_fluoropolymer()

engine = huv.SimulationEngine(
    source=huv.SourceConfig.f2_laser(sigma=0.7),
    optics=huv.OpticsConfig(numerical_aperture=0.75),
    mask=huv.MaskConfig.line_space(cd_nm=65.0, pitch_nm=180.0),
    resist=resist,
)
profile = engine.compute_resist_profile(dose_mj_cm2=30.0, focus_nm=0.0, dev_time_s=60.0)
print(f"{len(profile.x_nm)} columns, remaining height {profile.height_nm.min():.1f}–"
      f"{profile.height_nm.max():.1f} nm of {profile.thickness_nm:.0f}")
```

???+ success "Output"

    ```text
    512 columns, remaining height 0.0–13.8 nm of 150
    ```

The chemically amplified bake and the anisotropic Gaussian bake act on volumes, in `highuvlith.api`; a 2D latent image is a volume of one slice. The example prints the protected fraction left after the bake and the neutralized acid:

<!-- verify-example -->
```python
import numpy as np
import highuvlith as huv
from highuvlith.api import peb_car, peb_gaussian

engine = huv.SimulationEngine(huv.SourceConfig.f2_laser(sigma=0.7),
                              huv.OpticsConfig(numerical_aperture=0.85),
                              huv.MaskConfig.line_space(cd_nm=64.0, pitch_nm=128.0),
                              grid=huv.GridConfig(size=256, pixel_nm=1.0))
intensity = engine.compute_aerial_image(focus_nm=0.0).intensity
m_exp = np.exp(-0.05 * 30.0 * intensity)  # Dill exp(-C D I): C 0.05 cm²/mJ, 30 mJ/cm²
extent = (0.0, 256.0)
vol = huv.VolumetricResult.from_array(m_exp[None, :, :], extent, extent, (0.0, 1.0))
car = peb_car(vol, peb_time_s=60.0, k_amp=0.1, k_quench=10.0, quencher=0.15,
              acid_diffusivity_nm2_s=2.0, quencher_diffusivity_nm2_s=0.5)
protected = car.protected.values[0]          # feed to the development rate
acid_left, neutralized = car.acid.values, car.neutralized_total
blurred = peb_gaussian(vol, 20.0)            # exact Gaussian (lateral only for nz = 1)
print(f"protected fraction {protected.min():.3f}–{protected.max():.3f}")
print(f"neutralized acid {neutralized:.0f}, summed over the 256² pixels (PAG units)")
```

???+ success "Output"

    ```text
    protected fraction 0.245–0.461
    neutralized acid 9830, summed over the 256² pixels (PAG units)
    ```

## CLI and TOML

[`highuvlith simulate`](../cli.md#simulate) computes aerial images and metrics only and never runs this 2D resist path. The 2D chemistry (Dill A, B and C, the bake, the Mack rate) cannot be set in TOML today: use the Python or the Rust API. The z-resolved path has a command, [`highuvlith deep`](../cli.md#deep) with `[deep] mode = "volumetric"`, which runs the same bake solvers.

<!-- huv-table: fields -->

| Keys | Meaning |
|---|---|
| `[process] dose_mj_cm2`, `focus_nm` | dose and focus of the aerial-image run (`simulate`, `sweep`) |
| `[deep] peb` | `"gaussian"` or `"car"`: the bake on the volumetric path |
| `[deep] car_*` | the parameters of the chemically amplified bake ([all keys](../configuration.md#deep)) |

```toml
[process]
dose_mj_cm2 = 30.0
focus_nm = 0.0
```

<details markdown="1">
<summary>Rust</summary>

```rust
use highuvlith_core::resist::{car_peb_2d, develop, expose, CarParams, ResistParams};

let params = ResistParams::default();
let mut latent = expose(&aerial.data, 30.0, &params);  // remaining PAG
let state = car_peb_2d(&mut latent, &CarParams::default(), pixel_nm)?;
// latent.pac now holds the protected fraction the Mack rate consumes.
let profile = develop(&latent, &params, 60.0, pixel_nm);
```

</details>

## Limits

- **Exposure:** depth-averaged through $(1 - e^{-\alpha d})/(\alpha d)$ at $m = 1$: no z-resolved dose, no standing waves, no bleaching during the exposure.
- **Development:** `develop()` reads the centre row only and etches straight down. No lateral front, sidewall angle, undercut, surface inhibition or developer depletion; those are the [volumetric tiers](volumetric-exposure.md#dissolution-rate-law).
- **CAR bake:** no acid loss, constant diffusivities, first-order deprotection, $O(\Delta t^2)$ splitting. The default constants are illustrative.
- **Statistics:** none. The model is a deterministic continuum, without photon shot noise or acid counting statistics; LER is outside this page ([The stochastic frontier](../future/stochastic-frontier.md)).
- **Planned:** acid loss, deprotection-dependent diffusivity and depth-dependent lateral diffusivity, the planned rows of the tables above, are not implemented.

<details markdown="1">
<summary>Validation — 32 tests</summary>

The 2D path, in [`resist.rs`](../../crates/highuvlith-core/src/resist.rs) like the next two groups:

<!-- huv-table: fields -->

| Test | What it pins | Tolerance |
|---|---|---|
| `test_unexposed_pac_is_one`, `test_expose_zero_dose_pac_one` | the Dill boundary conditions: m = 1 for I = 0 or D = 0 | 1e-10 |
| `test_high_dose_pac_near_zero`, `test_higher_dose_lower_pac` | m falls with the dose | m < 0.01 |
| `test_beer_lambert_coupling` | coupling → 1 at zero absorption | 0.01 |
| `test_mack_development_rate` | R(0) → R_max, R(1) → R_min | — |
| `test_mack_n_near_one_no_panic` | the guard of the n → 1 singularity | — |
| `test_threshold_model_exposed` | the switch of the threshold rate | — |
| `test_peb_diffusion_broadens` | the Gaussian bake lowers the peak of a delta latent image | — |
| `test_development_profile`, `test_develop_zero_time_full_thickness` | the vertical develop; full thickness at zero time | 1e-10 |

Spectral diffusion, against fixtures from independent numpy and power-series evaluations:

<!-- huv-table: fields -->

| Test | What it pins | Tolerance |
|---|---|---|
| `test_gaussian_diffuse_axis_fixture_periodic_and_reflecting` | periodic and reflecting kernels on every axis, with the −5.2·10⁻⁴ side lobe at σ = 1 sample | 1e-14 |
| `test_lattice_kernel_matches_modified_bessel` | the lattice kernel equals e^(−t)·I_n(t) at t = 1 and 2.25 and is non-negative | 1e-14 |
| `test_gaussian_variance_exact_per_axis` | anisotropic variances (16, 16, 36 nm²), periodic and reflecting | 1e-9 |
| `test_lattice_variance_exact_even_for_small_sigma` | variance exactly σ² at σ = 0.3 sample | 1e-12 |
| `test_peb_axes_independent_and_commuting` | lateral-only and vertical-only bakes leave the projections of the other axis unchanged; the passes commute | 1e-11 |
| `test_depth_profile_uniform_scale_matches_lattice_and_gaussian` | a uniform depth profile reproduces the reflecting lattice kernel and converges to the continuous Gaussian at second order (2.46·10⁻³ → 6.3·10⁻⁴ from dz = 4 to 2 nm) | 1e-12 |
| `test_depth_profile_conserves_mass_and_slows_low_d_region` | variance 36 nm² where D = D_ref and 3.6 nm² where D is 10× lower; mass conserved; non-negative | 1e-4 |
| `test_peb_zero_sigma_identity_and_invalid_params` | identity at σ = 0; invalid parameters rejected | — |

The chemically amplified bake:

<!-- huv-table: fields -->

| Test | What it pins | Tolerance |
|---|---|---|
| `test_car_no_quencher_no_diffusion_exact_exponential` | m = exp(−k_amp·h₀·t) = e^(−1.2), e^(−3) and e^(−5.4), in one exact step or many | 1e-12 |
| `test_car_reaction_only_matches_rk4_fixtures` | four reaction-only cases, a stiff one (k_q = 50 s⁻¹) included, against an independent RK4 integration | 1e-10 |
| `test_car_pure_diffusion_variance_is_2dt` | variance 2Dt per axis (6, 6, 3 nm² with D_z/D_xy = 0.5), periodic and reflecting | 1e-8 |
| `test_car_mass_balance` | Σ(h − q) conserved and Σh + neutralized = Σh₀ | 1e-12 |
| `test_car_quencher_reduces_deprotection_and_sharpens_edge` | raising q₀ from 0 to 0.3 lowers the mean deprotection (0.654 → 0.366) and raises the edge slope (0.042 → 0.077 nm⁻¹) monotonically; the unexposed line stays protected (m > 0.999) | — |
| `test_car_strang_splitting_is_second_order` | halving Δt reduces the error ≈ 4× for m and h | — |
| `test_car_default_step_is_accuracy_limited` | the automatic step | 1e-15 |
| `test_car_2d_writes_protected_fraction` | the 2D call equals the single-slice 3D call; the Mack rate then develops the exposed centre > 100× faster than the edges | 1e-15 |
| `test_car_zero_time_identity_and_invalid_params` | identity at zero time; guards | — |

- **Volumetric:** `test_z_mean_matches_effective_coupling` in [`volumetric.rs`](../../crates/highuvlith-core/src/volumetric.rs) shows that the exact transfer-matrix S(z) averages to this page's coupling factor for a non-bleaching stack; `test_apply_peb_models` checks the exact limit of the chemically amplified bake through the volumetric pipeline.
- **Python:** `test_peb_car_exact_limit_and_mass_balance` and `test_peb_gaussian_anisotropic_moments` in `tests/python/test_volumetric.py`.

</details>

## References

1. F. H. Dill, W. P. Hornberger, P. S. Hauge and J. M. Shaw, "Characterization of positive photoresist," *IEEE Trans. Electron Devices* **22**, 445 (1975).
2. C. A. Mack, "Development of positive photoresists," *J. Electrochem. Soc.* **134**, 148 (1987).
3. C. A. Mack, *Fundamental Principles of Optical Lithography* (Wiley, 2007).
4. S. Bhattarai, A. R. Neureuther and P. P. Naulleau, *J. Vac. Sci. Technol. B* **35**(6), 061602 (2017), [doi:10.1116/1.4991054](https://doi.org/10.1116/1.4991054), for the calibrated model; S. Bhattarai, *Study of Line Edge Roughness and Interactions of Secondary Electrons in Photoresists for EUV Lithography*, PhD thesis, University of California at Berkeley, [Technical Report UCB/EECS-2017-125](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2017/EECS-2017-125.html) (2017), section 4.7 and Fig. 4.14, for the deprotection blur: the standard deviation σ of a Gaussian deprotection point-spread function.
5. Fallica et al., *J. Micro/Nanolithogr. MEMS MOEMS* **17**(2), 023505 (2018).
6. Wallow et al., *Proc. SPIE* **6921** (2008).

**Where next:** ← [Thin film](thin-film.md) · [Volumetric exposure](volumetric-exposure.md) → · Related: [The stochastic frontier](../future/stochastic-frontier.md) · [GUI volume viewer](../gui.md#volume-viewer) · [Configuration](../configuration.md#deep)
