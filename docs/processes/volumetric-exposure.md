---
description: "The z-resolved resist path: the separable volumetric latent image I_aer·S(z), split-step Dill bleaching, the anisotropic Gaussian and chemically amplified bakes, and three development tiers — threshold depth map, fast marching and a level-set moving boundary."
---

# Volumetric exposure

**Status:** 🔶 Simplified (✅ bake and fast marching) — separable latent image (aerial image × film intensity), exact bake, three development tiers; first-order fronts and phenomenological rate modifiers · [matrix](../capability-matrix.md#resist-and-development)

<p class="huv-lead">Standing-wave ripple, resist loss at depth, sidewall angle, undercut and T-topping all need the third dimension, which the 2D resist path collapses into one scalar. <code>volumetric.rs</code> adds the z-resolved path (exposure on a <code>Grid3D</code>, a bake, three development tiers) and reuses the thin-film and resist physics. Use it for depth effects and development fronts, not for calibrated profiles: its default resist is illustrative.</p>

<div class="huv-physics" markdown>

<!-- volumetric-latent-xz -> processes/volumetric-exposure.md -->
<figure markdown="span">

![Four x–z latent images of 150 nm lines in 150 nm resist: bare silicon with strong standing-wave bands, a 60 nm anti-reflection layer that suppresses them, and bare silicon after 5 and 20 nm vertical bakes. Below, linewidth against depth, with gaps at the nodes that only the 20 nm bake closes.](../assets/images/sim/volumetric-latent-xz-light.png#gh-light-mode-only)
![Four x–z latent images of 150 nm lines in 150 nm resist: bare silicon with strong standing-wave bands, a 60 nm anti-reflection layer that suppresses them, and bare silicon after 5 and 20 nm vertical bakes. Below, linewidth against depth, with gaps at the nodes that only the 20 nm bake closes.](../assets/images/sim/volumetric-latent-xz-dark.png#gh-dark-mode-only)

<figcaption><strong>Standing waves band the latent image; an ARC weakens the bands, a 20 nm vertical bake all but removes them.</strong> 150 nm lines at 300 nm pitch are exposed at 157.63 nm (NA 0.75, σ 0.7, 24 mJ/cm²) in 150 nm of the default, illustrative resist. The ARC (1.8 + 0.3i) is a test fixture, not a product. (e) has gaps where no linewidth exists. <em>Model: volumetric exposure 🔶 (separable I<sub>aer</sub>·S(z)) · post-exposure bake ✅ · thin-film transfer matrix ✅.</em></figcaption>
</figure>

<!-- huv-table: stack -->
| What is modelled | Grade | Dominant approximation | Details |
|---|---|---|---|
| Volumetric (z-resolved) exposure | 🔶 Simplified | separable I_aer·S(z), paraxial z/n_r, lateral-mean bleaching | [Separable exposure](#separable-exposure-model-no-double-counting) |
| Post-exposure bake (anisotropic Gaussian) | ✅ Implemented | constant lateral D; depth-dependent D_z only | [Post-exposure bake](#post-exposure-bake) |
| Chemically amplified bake (acid/quencher reaction–diffusion) | 🔶 Simplified | no acid loss, constant diffusivities | [Post-exposure bake](#post-exposure-bake) |
| 3D development (fast marching) | ✅ Implemented | static rate field, first-order upwind | [Tier 2](#development-tier-2-fast-marching) |
| 3D development (level set) | ✅ Implemented (🔶 phenomenological rate modifiers) | first-order front; separable rate factors | [Tier 3](#development-tier-3-level-set) |
| Not modelled | — | vector in-film imaging; developer transport; curvature-dependent rates; swelling | [Limits](#limits) |

**Same thing elsewhere:** Python `api.simulate_volumetric(...)` · CLI `highuvlith deep --config examples/volumetric.toml` · TOML `[deep] develop = "level_set"` · GUI [Volume viewer](../gui.md#volume-viewer) · physics → [Pipeline](../pipeline.md)

</div>

## How it works

The z-resolved path reuses the thin-film field and the resist chemistry, so no physics is derived again; it only gains a depth. The aerial image is refocused to each depth and multiplied by S(z), the resist bleaches in dose steps, is baked, and goes to one of three development tiers.

- **Exposure:** separable, the in-air aerial image refocused paraxially to each depth, times the exact thin-film intensity $S(z)$. Nothing is counted twice, and there is no vector in-film imaging.
- **Bake:** exact for its model, a spectral Gaussian per axis or the acid–quencher reaction–diffusion of a chemically amplified resist.
- **Development:** three tiers, a threshold depth map per column, a fast-marching Eikonal front for static rates, and a level set whose rate is re-evaluated at the front.
- **Resist:** the default is illustrative and has low contrast. Every number on this page is a property of the model, not a calibration.

<details markdown="1">
<summary>Flowchart — from the aerial images to the measured profile</summary>

```mermaid
flowchart TD
    AER["Aerial images at<br/>n_defocus_planes"] --> SEP["I(x, y, z) =<br/>I_aer(x, y; d₀ + z/n_r) × S(z)"]
    TMM["Exact thin-film S(z)<br/>(re-sliced per dose step)"] --> SEP
    SEP --> DILL["Split-step Dill<br/>m ×= exp(−C·ΔD·I)"] --> PEB["Bake: none, Gaussian<br/>or chemically amplified"]
    PEB --> RATE["Rate<br/>R = R_bulk(m) · f_inh(d) · g(t)"] --> TIERS["Tier 1 depth map,<br/>tier 2 fast marching or<br/>tier 3 level set"]
    TIERS --> MET["cd_at_z, sidewall angle,<br/>height map"]
```

</details>

### Separable exposure model: no double counting

```math
I(x, y, z) = I_\mathrm{aer}\!\left(x, y;\; d_0 + z/n_r\right)\, \cdot\, S(z)
```

**The aerial image** $I_\mathrm{aer}$ is the in-air image (Hopkins TCC/SOCS), refocused to depth $z$ through the paraxial mapping $\Delta f = z / n_r$, which is added to `base_defocus_nm`; $n_r$ is the real part of the resist index.

**The film intensity** $S(z) = (n_r/n_0) |E(z)|^2$ is the exposing intensity relative to the incident one. $|E(z)|^2$ is `FilmStack::intensity_profile` at unit incident field: standing waves, absorption and every interface reflection, exactly ([Thin film](thin-film.md)). The factor $n_r/n_0$, with $n_0$ the real index of the superstrate, turns field intensity into energy flow, because the absorbed power density is $\alpha n_r |E|^2$ per unit incident $n_0 |E_0|^2$. A travelling wave just inside a lossless entrance then has $S = T = 4 n_0 n_r/(n_0 + n_r)^2$, and the Dill $C$, which is defined against intensity, sees the right dose.

The aerial image carries no film response and $S(z)$ carries no lateral pattern, so nothing is counted twice. The price is that lateral imaging and vertical film response are fully decoupled: there is no vector in-film imaging, and all the orders that the mask diffracts share the same normal-incidence $S(z)$. Figure 1 shows the consequence: bare Si bands the latent image with the λ/2n standing wave (a), and a 60 nm ARC suppresses it (b).

### Standing waves and the bake

**Standing waves stall development without a bake.** In the default stack on bare Si at 157 nm, $|E|^2$ in the resist swings between ≈ 0.07 and ≈ 1.6 of the incident value, and the exposing intensity $S(z)$ between ≈ 0.12 and ≈ 2.6, with period $\lambda/(2 n_r) \approx 48$ nm:

<!-- verify-example -->
```python
import numpy as np
import highuvlith as huv

z = np.linspace(0.0, 150.0, 3001)        # depth in the default 150 nm resist on Si
e2 = np.asarray(huv.FilmStackConfig().intensity_profile(157.0, z))
s = 1.65 * e2                            # default resist index (real part), n_0 = 1
print(f"|E|^2 {e2.min():.2f} to {e2.max():.1f}; S {s.min():.2f} to {s.max():.1f}")
```

???+ success "Output"

    ```text
    |E|^2 0.07 to 1.6; S 0.12 to 2.6
    ```

The nodes dissolve a hundred times slower than the antinodes: with the default Mack resist (n = 3) at 30 mJ/cm², ≈ 0.3–0.8 nm/s against ≈ 70–90 nm/s. With `PebModel::None` every node therefore holds the dissolution front up: after 60 s in a 300 nm film under the GUI's 65/180 nm lines it has come ≈ 110 nm on the default 32 slices, and 164 nm on 64.

A Gaussian bake damps the modulation by $\exp(-2\pi^2\sigma_z^2/P^2)$: ≈ 0.81 for $\sigma_z = 5$ nm and ≈ 0.03 for 20 nm. The residuals measured on Figure 1 (c, d) are 0.80 and 0.05; the difference comes from the edges of a film of finite thickness.

> **The developed window is narrow.** The default resist is illustrative and has low contrast. In the GUI's default F₂ scene of 65/180 nm lines (image contrast ≈ 0.46, clear-field peak ≈ 0.66), with 150 nm of resist, 15 mJ/cm² and a bake of σ = 10/20 nm, the spaces reach the substrate between 20 and 30 s and the lines are gone by 60 s.

### Defocus planes

`expose_volumetric` images the mask at `n_defocus_planes` focus planes, 8 by default and at most `nz`. With fewer planes than slices, the planes are evenly spaced across the resist and each of the `nz` slice centres interpolates linearly between its two bracketing planes, so the imaging cost follows the number of planes, not of slices. A single plane is the mid-thickness image, used everywhere. With `n_defocus_planes >= nz` every slice is imaged exactly at its own centre depth, $d_0 + z_k/n_r$, without interpolation.

All imaging goes through the engine's batched `compute_through_focus`: the exact mask spectrum is computed once, the planes are imaged in parallel, and each focus gets its own cached, focus-exact set of kernels. The result is identical to one `engine.compute(mask, z)` per plane.

### Split-step Dill bleaching

The total dose is applied in `dose_steps` increments $\Delta D = D/\mathrm{steps}$. After each step the resist layer is re-sliced into `nz` sublayers whose extinction follows the **laterally averaged** PAC of each slice:

```math
\bar{m}_k = \langle m(x,y,z_k) \rangle_{xy}, \qquad
\kappa_k = \frac{\alpha(\bar m_k)\,\lambda}{4\pi}, \qquad
\alpha(m) = A m + B
```

The exact $S(z)$ is then recomputed for the re-sliced stack, and every voxel is multiplied by $\exp(-C \Delta D I)$. With ever more steps this converges to the coupled Dill exposure equations [1], $\partial I/\partial z = -\alpha(m) I$ and $\partial m/\partial D = -C I m$, within the lateral-mean approximation. The approximation is there because a one-dimensional transfer matrix cannot carry an extinction that varies laterally.

One step (static absorption) is fine for thin, weakly bleaching resists; use 5–20 for thick or strongly bleaching ones.

### Post-exposure bake

`apply_peb` runs one of three bake models in place, with the sample spacings of the latent grid. `PebModel::None` hands the latent image straight to development.

**The Gaussian bake**, `Gaussian(PebDiffusion)`, is Fickian diffusion of the latent image with separate lateral and vertical lengths, $\sigma = \sqrt{2Dt}$: `lateral_nm` on x and y, `vertical_nm` on z. Each axis gets the exact Gaussian transfer function. The top and the bottom always have zero flux; the lateral edges are periodic, which matches the FFT aerial image, or reflecting. With `vertical_diffusivity_scale` the vertical diffusivity varies with depth, and the bake solves $\partial_t c = \partial_z (D_z \partial_z c)$ exactly in time. The solver, its side lobes and the depth profiles are on [Resist models](resist-models.md#exact-spectral-diffusion-helpers).

**The chemically amplified bake**, `ChemicallyAmplified(CarParams)`, is the standard Mack/PROLITH-class model, with concentrations normalized to the initial PAG. The Dill latent image is read as the remaining PAG, so $h(0) = 1 - m_\mathrm{exposure}$, with $q(0)$ from `quencher_initial` and $m(0) = 1$. After the bake `latent.pac` holds the **protected-site fraction**, which the Mack rate consumes exactly as it consumes PAC, and `apply_peb` returns the full `CarPebResult` (acid, quencher, neutralized total). The equations, the Strang-split time integration and its validation are on [Resist models](resist-models.md#chemically-amplified-resist-car-bake).

### Dissolution-rate law

Tiers 2 and 3 dissolve the resist at

```math
R(\mathbf x, t) = R_\mathrm{bulk}\big(m(\mathbf x)\big)\cdot f_\mathrm{inh}(d)\cdot g(t),
\qquad
f_\mathrm{inh}(d) = 1 - (1 - r_s)\, e^{-d/\delta_\mathrm{inh}}
```

**The bulk rate** $R_\mathrm{bulk}$ is the resist's [Mack or threshold rate](resist-models.md#mack-development-rate) on the (baked) latent image.

**Surface inhibition** $f_\mathrm{inh}$ reduces the rate to $r_s R_\mathrm{bulk}$ at the top surface; the rate recovers over the inhibition depth $\delta_\mathrm{inh}$. The depth $d$ is measured below the **original** top surface (slice $k$ sits at $d = (k + \tfrac12) dz$), so the factor is static and both solvers accept it. $r_s < 1$ models the slow-dissolving skin of DNQ/novolac and chemically amplified resists that produces T-topped and rounded profiles; $r_s = 1$ or $\delta_\mathrm{inh} = 0$ disables it.

**The developer factor** $g$, for the level set only, is one of four:

<!-- huv-table: stack -->

| `DeveloperDepletion` | Factor g | Meaning |
|---|---|---|
| `None` | 1 | fresh developer throughout |
| `Exponential` | e^(−t/τ) | developer ageing, such as the exhaustion of a puddle; τ is `time_constant_s` |
| `Loading` | max(0, 1 − h/h_cap) | developer consumed by the dissolved resist; h is the dissolved volume per unit area over the whole field, h_cap is `capacity_nm` |
| `LocalLoading` | max(0, 1 − h(x, y)/h_cap) | the same with the dissolved thickness of each column, Gaussian-smoothed over `length_nm`: dense open areas deplete their developer faster than isolated openings (micro-loading) |

**Surface inhibition uses the standard exponential inhibition-layer form [2]; the ageing and loading factors are phenomenological first-order models with user-supplied constants, not fitted developer chemistry.** `development_rate_volume` returns the static part, $R_\mathrm{bulk} f_\mathrm{inh}$, as a volume in nm/s.

### Which solver when

If the question involves no lateral etching, undercut or sidewall angle, the depth map is enough. If it does, use fast marching while the rate is static, and the level set when the rate depends on time or history (ageing, loading).

<!-- huv-table: stack -->
| Tier | Captures | Cost (release, 128 × 128 × 32) | Use it for |
|---|---|---|---|
| 1: depth map | contiguous vertical clearing of each column | one pass over the voxels (milliseconds) | LIGA and grayscale depth questions |
| 2: fast marching | lateral etching, undercut, sidewall angle, surface inhibition, standing-wave scallops; any development time from one solve | ≈ 40–50 ms | static rates: the fast default |
| 3: level set | everything tier 2 does, and rates that depend on time or history (developer ageing, global and local loading) | CFL steps × narrow band; 0.11 s for 20 steps of a slow, surface-inhibited 60 s development | developer depletion or loading, or a moving-boundary cross-check |

For static rates both front solvers are first order and agree within grid error. Fast marching is the faster choice and gives the arrival time of every voxel in one solve.

<!-- volumetric-levelset-vs-fmm -> processes/volumetric-exposure.md -->
<figure markdown="span">

![Two cross-sections of a developing resist trench over an exposure map: the level-set and fast-marching development fronts after 3 seconds coincide; with surface inhibition both show a narrowed neck a few nanometres below the top surface (T-top).](../assets/images/sim/volumetric-levelset-vs-fmm-light.png#gh-light-mode-only)
![Two cross-sections of a developing resist trench over an exposure map: the level-set and fast-marching development fronts after 3 seconds coincide; with surface inhibition both show a narrowed neck a few nanometres below the top surface (T-top).](../assets/images/sim/volumetric-levelset-vs-fmm-dark.png#gh-dark-mode-only)

<figcaption><strong>Two solvers, one front: the thin and the thick line coincide.</strong> The moving-boundary level set and the static-rate fast-marching arrival time agree within a grid cell. The trench is exposed uniformly in depth (PAC m = 1 − 0.9·exp(−x²/2·20²), default Mack resist). Surface inhibition necks the opening just below the surface, the T-top. <em>Model: 3D development (fast marching) ✅ · 3D development (level set) ✅ (🔶 first order; phenomenological inhibition constants).</em></figcaption>
</figure>

### Development tier 1: threshold depth map

`develop_depth_map` scans each (x, y) column from the resist top and returns the depth of **contiguous** development: it stops at the first voxel whose PAC is at or above the threshold. There is no lateral etching and no undercut, which is adequate for LIGA-style and grayscale depth questions at the cost of one pass.

### Development tier 2: fast marching

The fast-marching tier solves the arrival-time Eikonal equation for the developer front [3]:

```math
\lvert \nabla T(x,y,z) \rvert = \frac{1}{R(x,y,z)}, \qquad T\big|_\mathrm{top} \approx 0
```

The top voxels are seeded at $t_0 = \tfrac{1}{2} \mathrm{px}_z / R$, half a cell of etching. A min-heap, Dijkstra-like sweep then applies first-order **Godunov upwind** updates on the anisotropic grid: per voxel it solves the sorted quadratic $\sum_a \max\big(0, (T - T_a)/h_a\big)^2 = 1/R^2$, with a one-sided fallback. The developed region after $t$ seconds is $\lbrace T \le t\rbrace$, lateral etching and undercut included. The rate field must be **static**, the standard assumption of isotropic wet etching.

Three entry points share the solver bit for bit: `develop_fast_marching` (mirror lateral edges, the original), `develop_fast_marching_with` (surface inhibition, periodic or reflecting edges) and `fast_marching_times` (any static rate volume).

`height_map_from_times` collapses the arrival times to the remaining height of each column, in whole slices. Undercut cannot survive that projection, so read the 3D times directly for re-entrant profiles. `developed_indicator` returns the developed region as a volume of ones and zeros for `cd_at_z`.

### Development tier 3: level set

`develop_level_set` evolves a level-set function $\varphi$ [4], roughly the signed distance in nm, negative in the developed region:

```math
\varphi_t + R(\mathbf x, t)\,\lvert\nabla\varphi\rvert = 0, \qquad
\varphi(\mathbf x, 0) = \text{depth below the top surface}
```

The rate is re-evaluated at the front in every step. `evolve_level_set` is the same solver for an arbitrary initial $\varphi_0$ and rate volume, such as a front that grows from a seed in the interior.

The `LevelSetResult` holds `phi`, `arrival_times` (directly comparable with those of fast marching), `dissolved_thickness_nm`, `final_rate_factor`, `dev_time_s`, `steps` and `reinitializations`; `height_map()` gives the remaining height. A run that exceeds `max_steps` returns an error rather than a silently truncated development.

<!-- levelset-development -> processes/volumetric-exposure.md -->
<figure markdown="span">

<picture><source media="(prefers-reduced-motion: reduce)" srcset="../assets/images/sim/anim/levelset-development-still-light.png"><img class="huv-no-zoom huv-anim" src="../assets/images/sim/anim/levelset-development-anim-light.png#gh-light-mode-only" alt="Animation: a level-set development front advancing through the baked latent image of 150 nm lines in 150 nm of resist over 30 seconds, the developed region opening from the top and the remaining resist height per column shrinking beside it." data-huv-still="../assets/images/sim/anim/levelset-development-still-light.png"></picture>
<picture><source media="(prefers-reduced-motion: reduce)" srcset="../assets/images/sim/anim/levelset-development-still-dark.png"><img class="huv-no-zoom huv-anim" src="../assets/images/sim/anim/levelset-development-anim-dark.png#gh-dark-mode-only" alt="Animation: a level-set development front advancing through the baked latent image of 150 nm lines in 150 nm of resist over 30 seconds, the developed region opening from the top and the remaining resist height per column shrinking beside it." data-huv-still="../assets/images/sim/anim/levelset-development-still-dark.png"></picture>

<figcaption><strong>Development is a moving front: watch it open the spaces from the top.</strong> 150 nm lines at 300 nm pitch are exposed at 157.63 nm (NA 0.75, σ 0.7, 24 mJ/cm²) in 150 nm of the default resist (illustrative, low contrast) on silicon. The bake is a 20/10 nm Gaussian; development includes surface inhibition (rate ratio 0.3 over 15 nm). <em>Model: volumetric exposure 🔶 (separable I<sub>aer</sub>·S(z)) · anisotropic Gaussian bake ✅ · level-set development ✅ (🔶 first-order front, rate re-evaluated at the front).</em></figcaption>
</figure>

**What the rate factors cover.** Every rate factor implemented here is *separable*: a static spatial field times a time factor. The static case and exponential ageing are therefore also reachable with fast marching and a reparametrized time, and the level set reproduces the static fast-marching fronts within grid error. The loading factors depend on the history of the developed geometry and, for `LocalLoading`, vary laterally; those need the moving boundary. The level-set machinery itself is general and ready for non-separable rates.

<details markdown="1">
<summary>Solver details — upwind gradient, time step, narrow band, extension speeds, the top reservoir, the developer factor</summary>

The scheme follows Sethian [5], with extension velocities after Adalsteinsson and Sethian [6].

- **Upwind gradient:** first-order Godunov, $\lvert\nabla\varphi\rvert \approx \big[\sum_a \max(D^-_a\varphi,\ -D^+_a\varphi,\ 0)^2\big]^{1/2}$. It is monotone, with no speed-up at thin resist walls attacked from both sides.
- **Time step:** forward Euler with $\Delta t = \mathrm{cfl} / \big(v_\mathrm{max}\sqrt{\textstyle\sum_a h_a^{-2}}\big)$ and `cfl` in (0, 1], 0.5 by default. $v_\mathrm{max}$ is the largest speed *at the front*: developed voxels of the band, and resist within one cell of the front. Resist further ahead moves at most at $v_\mathrm{max}$, so fast resist that the front has not reached yet does not shrink the step.
- **Narrow band:** only voxels within `band_cells` of the front are updated. Every `reinit_interval` steps $\varphi$ is rebuilt as a signed distance by unit-speed fast marching from the voxels next to the interface, whose values are kept frozen. Re-estimating them from interpolated crossings each time shifts the front by O(h²·curvature) per reinitialization; freezing removed that drift. The band must be at least `reinit_interval · cfl + 2` cells wide.
- **Extension speeds:** developed voxels near the front move with the rate of the resist across their nearest crossing, set when they develop and refreshed at every reinitialization, not with their own, possibly much faster, rate. The zero level set therefore moves at the rate of the resist being dissolved.
- **Top reservoir:** developer always fills the space above the resist. On the top slice its vertical attack is an independent source beside the in-grid Godunov gradient, and the earlier arrival wins, the way fast marching seeds the top separately. Inside the quadratic sum it would speed up top-edge voxels attacked from above and from the side by a factor √2. The bottom (substrate) is impermeable.
- **Developer factor:** exponential ageing is integrated exactly by stepping in the pseudo-time $\tau(t) = \tau_d (1 - e^{-t/\tau_d})$ and mapping the arrival times back. Loading factors are recomputed from the dissolved thickness after every step and extrapolated to the midpoint of the step (second order, Adams–Bashforth).
- **Buried resist:** the film stack may have layers above and below the resist; `resist_layer` says which layer it is. Layers above it shift the exposure window by their total thickness and attenuate or reflect the field exactly through the transfer matrix, so a top coat costs nothing extra. An index out of range, `nz = 0`, `dose_steps = 0` and `n_defocus_planes = 0` are rejected up front.
- **Memory:** a `Grid3D<f64>` of 512 × 512 × 128 is 268 MB. Fast marching holds the rate, the arrival times and the accepted flags beside it, the level set about five buffers of that size. Prefer 256² laterally and `nz = 64` unless you need more.

</details>

### Metrics

Three functions of [`metrics.rs`](../../crates/highuvlith-core/src/metrics.rs) measure the result. `cd_at_z` returns the CD on the centre row of every slice, top to bottom: the width between the two threshold crossings that straddle the field centre, so it measures whichever feature sits there (the resist line, for the default line/space mask). Apply it to the latent image for latent CDs, or to `developed_indicator(times, t)` at threshold 0.5 for developed CDs. `sidewall_angle_deg` is $\mathrm{atan2}(2d,\ \mathrm{CD}_\mathrm{top} - \mathrm{CD}_\mathrm{bot})$ in the trench convention: 90° is vertical, less is narrowing, more is re-entrant. `aspect_ratio` is depth over width.

> **Latent and developed CD are different quantities.** They measure the same feature, the one that straddles the field centre, and are not expected to agree. The latent CD (`cd_top_nm` and so on in the JSON) is the width of the contour where the PAC equals `develop_threshold`, a dose-to-size proxy that ignores the development time. The developed CD (`developed.cd_*_nm`) is where the development front stands after `dev_time_s`. Use the developed CD for print predictions.

In [`examples/volumetric.toml`](../../examples/volumetric.toml) (300 nm of resist, 24 mJ/cm², 20 s) the PAC dips only to m ≈ 0.46–0.51 at the antinodes of the standing wave. It reaches 0.48 in the top slice and stays above 0.5 in the middle and bottom ones, so the latent CD is 263.8 nm at the top and undefined (n/a) in those two. The developer, at the Mack rates of the partially exposed resist, carries the edge to where m ≈ 0.75–0.91 and leaves a line of 75 / 112.5 / 112.5 nm. The next figure shows how the developed CD and the remaining height of the documented default stack depend on the dose. Its dots are the rows of the table in [Configuration](../configuration.md#deep); its fallback is the 30 mJ/cm² used when a config names no dose.

<!-- config-volumetric-dose-window -> processes/volumetric-exposure.md -->
<figure markdown="span">

![Developed resist-line width at mid-height and at the substrate, and the mean remaining resist height, against dose for the default volumetric stack; the spaces clear just above the open-frame dose-to-clear, the line then narrows with dose and the 30 mJ/cm2 fallback leaves under 10 nm of resist.](../assets/images/sim/config-volumetric-dose-window-light.png#gh-light-mode-only)
![Developed resist-line width at mid-height and at the substrate, and the mean remaining resist height, against dose for the default volumetric stack; the spaces clear just above the open-frame dose-to-clear, the line then narrows with dose and the 30 mJ/cm2 fallback leaves under 10 nm of resist.](../assets/images/sim/config-volumetric-dose-window-dark.png#gh-dark-mode-only)

<figcaption><strong>No single volumetric dose fits: the spaces clear late, then the line thins fast.</strong> The stack is the documented default: F<sub>2</sub>, NA 0.75, 150/300 nm lines, 150 nm resist on silicon, 30 nm bake, 60 s development. The spaces clear only above the open-frame dose-to-clear, 6.6 mJ/cm²; the fallback leaves 9 nm of resist on average. The steps are the 9.4 nm grid. <em>Model: volumetric exposure 🔶 · post-exposure bake ✅ · 3D development (fast marching) ✅; illustrative low-contrast resist; computed, not transcribed.</em></figcaption>
</figure>

## Process regime

| Quantity | Typical |
|---|---|
| Resist thickness | 150 nm to several µm (beyond that, use [LIGA deep X-ray](liga-deep-xray.md)) |
| Slices, `nz` | 32–128, at least 4 per standing-wave period λ/2n |
| `n_defocus_planes` | 8 (default); 1 for thin resist well inside the DOF; `nz` for exact per-slice focus |
| `dose_steps` | 1 (thin or weakly bleaching) to 5–20 (thick or strongly bleaching) |
| Dose | 10–100 mJ/cm² |
| PEB diffusion length | 5–30 nm lateral; vertical often shorter (interfaces, bake-plate gradients) |
| CAR bake | 60–90 s; the default √(2D_h t) ≈ 15.5 nm is illustrative. [Reported values](resist-models.md#car-bake-defaults-and-a-literature-reference-point): quencher ≈ 0.1 of the PAG for a calibrated model, and an estimated EUV deprotection blur ≈ 2–5.5 nm (σ of a Gaussian point-spread function, a rough fit) |
| Development | 10–60 s; Mack R_max ~ 100 nm/s |
| Surface inhibition | r_s ≈ 0.1–0.5, δ_inh ≈ 5–30 nm (illustrative) |
| Aspect ratio | up to ~10 with tier 2 or 3 development |

## What the code provides

Everything lives in [`volumetric.rs`](../../crates/highuvlith-core/src/volumetric.rs).

<!-- huv-table: fields -->

| Item | What it gives |
|---|---|
| `expose_volumetric` | a `VolumetricLatentImage`, the PAC on a `Grid3D<f64>`, from the engine, mask, film stack, resist, wavelength and a `VolumetricExposureConfig` |
| `apply_peb`, `peb_diffuse_3d_anisotropic` | the bakes: any `PebModel`, or the Gaussian one directly; the older isotropic `peb_diffuse_3d` is a wrapper with σ_xy = σ_z and reflecting lateral edges |
| `development_rate_volume` | the static rate, with `SurfaceInhibition` |
| `develop_depth_map` | tier 1 |
| `develop_fast_marching`, `develop_fast_marching_with`, `fast_marching_times` | tier 2; `DevelopmentOptions` holds the inhibition and the lateral edges |
| `height_map_from_times`, `developed_indicator` | height map and developed region from the arrival times |
| `develop_level_set`, `evolve_level_set` | tier 3: a `LevelSetResult` from `LevelSetConfig` and `DeveloperDepletion` |

What consumes each stored field of `VolumetricExposureConfig`:

<!-- huv-table: fields -->

| Field | Used by | Status |
|---|---|---|
| `dose_mj_cm2` | the split-step exposure (ΔD per step) | live |
| `nz` | slice count, re-slicing of the sublayers, depth of the `Grid3D` | live |
| `n_defocus_planes` | number of aerial images and their interpolation; `nz` or more gives one exact plane per slice | live |
| `dose_steps` | number of bleaching updates | live |
| `base_defocus_nm` | focus of the aerial image at the resist top | live |
| `resist_layer` | stack slicing, exposure window, n_r and thickness | live |

The fields of the development; those of the bakes are on [Resist models](resist-models.md#what-the-code-provides):

<!-- huv-table: fields -->

| Field | Used by | Status |
|---|---|---|
| `SurfaceInhibition.surface_rate_ratio` | r_s in f_inh, for both front solvers | live |
| `SurfaceInhibition.depth_nm` | δ_inh in f_inh | live |
| `DevelopmentOptions.surface_inhibition` | the rate volume of both solvers | live |
| `DevelopmentOptions.lateral_boundary` | the lateral edges of both solvers, periodic by default (the older `develop_fast_marching` always mirrors) | live |
| `LevelSetConfig.dev_time_s` | end time | live |
| `LevelSetConfig.cfl` | time step | live |
| `LevelSetConfig.reinit_interval` | steps between reinitializations | live |
| `LevelSetConfig.band_cells` | half-width of the narrow band in cells, at least `reinit_interval · cfl + 2` | live |
| `LevelSetConfig.max_steps` | step budget | live |
| `Exponential.time_constant_s` | τ in g = e^(−t/τ) | live |
| `Loading.capacity_nm`, `LocalLoading.capacity_nm` | h_cap | live |
| `LocalLoading.length_nm` | lateral smoothing σ of the dissolved-thickness map | live |
| rate dependence on the local geometry of the front (curvature, normal); developer transport in trenches | — | planned |

## Use it in Python

`expose_volumetric`, `develop_fast_marching`, `height_map_from_times` and `VolumetricResult` are at the top level of the package; the bakes, the level set and the one-call `simulate_volumetric` are in `highuvlith.api` (bindings in [`py_volumetric.rs`](../../crates/highuvlith-py/src/py_volumetric.rs)). The example runs exposure, bake, fast marching and level set, then the one call. It prints the mean remaining height of the one-call run and in how many slices the centre feature has a developed CD:

<!-- verify-example -->
```python
import highuvlith as huv
from highuvlith.api import (
    develop_level_set, development_rate, peb_car, peb_gaussian, simulate_volumetric,
)

resist = huv.ResistConfig(thickness_nm=150.0)
vol = huv.expose_volumetric(
    source=huv.SourceConfig.f2_laser(sigma=0.7),
    optics=huv.OpticsConfig(numerical_aperture=0.75),
    mask=huv.MaskConfig.line_space(cd_nm=64.0, pitch_nm=128.0),
    film_stack=huv.FilmStackConfig(),  # default: 150 nm resist on Si
    resist=resist,
    grid=huv.GridConfig(size=256, pixel_nm=1.0),
    dose_mj_cm2=30.0, nz=64, n_defocus_planes=8, dose_steps=5,
)
baked = peb_gaussian(vol, 20.0, vertical_nm=10.0)  # exact anisotropic Gaussian
# car = peb_car(vol, quencher=0.15); baked = car.protected  # CAR bake

# Static rate: fast marching.
times = huv.develop_fast_marching(
    baked, resist, pixel_xy_nm=1.0, pixel_z_nm=150.0 / 64,
    surface_rate_ratio=0.3, inhibition_depth_nm=15.0, lateral="periodic",
)
# Moving boundary with developer ageing.
ls = develop_level_set(
    baked, resist, dev_time_s=60.0, surface_rate_ratio=0.3, inhibition_depth_nm=15.0,
    depletion="exponential", depletion_time_constant_s=40.0,
)
height = ls.height_map()
developed_cds = ls.developed().cd_at_z(0.5)  # per slice, top to bottom
rate = development_rate(baked, resist, surface_rate_ratio=0.3, inhibition_depth_nm=15.0)

# One call: exposure -> bake -> development.
res = simulate_volumetric(
    huv.SourceConfig.f2_laser(sigma=0.7), huv.OpticsConfig(numerical_aperture=0.75),
    huv.MaskConfig.line_space(cd_nm=64.0, pitch_nm=128.0), huv.FilmStackConfig(),
    resist, huv.GridConfig(size=128, pixel_nm=2.0),
    peb="car", develop="level_set", dev_time_s=30.0,
    surface_rate_ratio=0.3, inhibition_depth_nm=15.0,
)
cds, heights = res.developed_cd_nm, res.height_map.values
arrivals = res.arrival_times.values
print(f"mean remaining height {heights.mean():.1f} nm")
print(f"developed CD in {sum(cd is not None for cd in cds)} of {len(cds)} slices")
```

???+ success "Output"

    ```text
    mean remaining height 145.3 nm
    developed CD in 0 of 32 slices
    ```

With the illustrative defaults the one-call CAR run (30 mJ/cm², 30 s) has barely begun to develop: 145 nm of 150 nm remain and no slice has a developed CD yet. The number is the model's, not a calibration.

**Developer factor.** `develop_level_set` takes `depletion="none"`, `"exponential"` (with `depletion_time_constant_s`), `"loading"` (with `loading_capacity_nm`) or `"local_loading"` (with `loading_length_nm` as well), and the solver controls `cfl`, `reinit_interval`, `band_cells` and `max_steps`.

**Depth profile of the bake.** `peb_gaussian` accepts one as `vertical_scale`, an array of `nz` values, or as `vertical_surface_ratio` and `vertical_decay_nm`.

**Other volumes.** `huv.VolumetricResult.from_array` wraps any array of shape (nz, ny, nx), with its x, y and z ranges in nm, for the bake and development functions. The PAC volumes of [interference](interference-volumetric.md) and [Talbot](talbot.md) exposures feed the same tiers directly, and [grayscale](grayscale.md) masks of `GrayRect` features run through `expose_volumetric` like any other mask.

## CLI and TOML

[`highuvlith deep`](../cli.md#deep) with `[deep] mode = "volumetric"` runs the chain; [`examples/volumetric.toml`](../../examples/volumetric.toml) is a worked scene (F₂, NA 0.75, 300 nm of resist on Si, 24 mJ/cm²), and [Configuration](../configuration.md#deep) lists every key.

<!-- huv-table: fields -->

| Keys | Meaning |
|---|---|
| `nz`, `n_defocus_planes`, `dose_steps` | the grid in depth and the bleaching steps |
| `dose_mj_cm2`, `develop_threshold` | the dose, and the PAC level of the latent CD |
| `resist_thickness_nm` | default 150 nm; the film stack is resist on Si from the materials database at the source wavelength, the resist chemistry `ResistParams::default()` |
| `peb` | `"gaussian"` (default, with the resist's 30 nm on both axes, as in Python), `"car"` or `"none"` |
| `peb_lateral_nm`, `peb_vertical_nm`, `peb_vertical_surface_ratio`, `peb_vertical_decay_nm` | lengths of the Gaussian bake, and its optional depth profile |
| `car_peb_time_s`, `car_k_amp`, `car_k_quench`, `car_quencher`, `car_acid_diffusivity_nm2_s`, `car_quencher_diffusivity_nm2_s`, `car_vertical_ratio` | the chemically amplified bake; the defaults are those of `CarParams` |
| `develop`, `dev_time_s` | `"threshold"` (default: latent CDs only), `"fmm"` or `"level_set"`; the time is 60 s by default |
| `surface_rate_ratio`, `inhibition_depth_nm` | surface inhibition |
| `lateral_boundary` | `"periodic"` (default) or `"reflecting"`, for the bake and the development |
| `depletion`, `depletion_time_constant_s`, `loading_capacity_nm`, `loading_length_nm` | the developer factor: `"none"`, `"exponential"`, `"loading"` or `"local_loading"`; it requires `develop = "level_set"` |

**What it reports.** The latent CD at the top, middle and bottom, at `develop_threshold`, and its sidewall angle. With `develop = "fmm"` or `"level_set"` also the developed CD of the feature that straddles the field centre, the developed sidewall angle and the mean remaining height; the level set adds the step count, the dissolved thickness and the final developer factor. With `--output foo.png` it writes the x–z developed profile through the centre row (or the mid-depth latent slice when `develop = "threshold"`), otherwise a JSON summary. The GUI's [volume viewer](../gui.md#volume-viewer) renders the same latent image and developed resist.

<details markdown="1">
<summary>Rust</summary>

```rust
use highuvlith_core::metrics::cd_at_z;
use highuvlith_core::resist::{CarParams, DiffusionBoundary, PebDiffusion};
use highuvlith_core::volumetric::{
    apply_peb, develop_fast_marching_with, develop_level_set, developed_indicator,
    expose_volumetric, DeveloperDepletion, DevelopmentOptions, LevelSetConfig, PebModel,
    SurfaceInhibition, VolumetricExposureConfig,
};

let config = VolumetricExposureConfig {
    dose_mj_cm2: 30.0, nz: 64, n_defocus_planes: 8,
    dose_steps: 5, base_defocus_nm: 0.0, resist_layer: 0,
};
let mut latent = expose_volumetric(&engine, &mask, &stack, &resist, 157.63, &config)?;
apply_peb(&mut latent, &PebModel::Gaussian(PebDiffusion::anisotropic(20.0, 10.0)))?;
// or: apply_peb(&mut latent, &PebModel::ChemicallyAmplified(CarParams::default()))?;
let options = DevelopmentOptions {
    surface_inhibition: Some(SurfaceInhibition::new(0.3, 15.0)?),
    lateral_boundary: DiffusionBoundary::Periodic,
};
let times = develop_fast_marching_with(&latent, &resist, pixel_xy, pixel_z, &options)?;
let ls = develop_level_set(&latent, &resist, &options, &LevelSetConfig {
    depletion: DeveloperDepletion::Exponential { time_constant_s: 40.0 },
    ..LevelSetConfig::new(60.0)
})?;
let height = ls.height_map();
let developed_cd = cd_at_z(&developed_indicator(&ls.arrival_times, 60.0), 0.5);
```

</details>

## Limits

- **Exposure:** separable, without vector in-film imaging. The lateral image is refocused paraxially (z/n_r), every diffraction order shares the normal-incidence S(z), and bleaching uses the lateral mean of the PAC in each slice.
- **Fronts:** both solvers are first order in the grid spacing. Near sharp rate contrasts their arrival times can differ by up to the time to cross one cell, and a strongly curved front (a radius of a few cells) lags by a fraction of a cell.
- **Rate modifiers:** phenomenological. Surface inhibition, ageing and loading use user-supplied constants; there is no developer transport (diffusion into narrow trenches), no dependence of the rate on the curvature or orientation of the front, and no swelling.
- **Bake:** constant diffusivities. That of the acid does not depend on the deprotection, and the lateral diffusivity cannot vary with depth.
- **Film optics:** inherited from the stack model, whose oblique-TM in-film intensity is the |U|² approximation ([Thin film](thin-film.md#limits)).

<details markdown="1">
<summary>Validation — 28 core tests, 14 Python tests, 2 CLI tests</summary>

In [`volumetric.rs`](../../crates/highuvlith-core/src/volumetric.rs) unless noted; the fixtures are independent numpy evaluations.

Exposure and bake:

<!-- huv-table: fields -->

| Test | What it pins | Tolerance |
|---|---|---|
| `test_closed_form_beer_lambert_exposure` | an index-matched, non-bleaching resist under a uniform clear mask: m(z) = exp(−C·D·I₀·e^(−αz)) | 0.02 |
| `test_exposing_intensity_includes_resist_index` | vacuum over a resist of n = 1.65 + iκ on an index-matched substrate: m(z) = exp(−C·D·T·e^(−αz)) with T = n_r·\|2/(1 + n_r)\|² = 0.939819; fixtures 0.570343, 0.591635, 0.612255 and 0.649026 at z = 4.69, 79.7, 154.7 and 295.3 nm; an index-matched superstrate gives T = 1 | 2e-3 |
| `test_z_mean_matches_effective_coupling` | the z-mean of the exact S(z) equals the coupling factor of the 2D path | 1e-3 |
| `test_per_plane_imaging_uses_engine_focus` | slices exposed with the engine's own focus-exact images at `base_defocus_nm + z/n_r`, interpolated or one plane per slice | 1e-12 |
| `test_split_step_converges_toward_more_exposure_at_depth` | convergence of the bleaching steps | — |
| `test_dose_monotonicity_and_bounds`, `test_invalid_config_rejected` | monotonicity and guards | — |
| `test_apply_peb_models` | `None` is the identity; a vertical-only Gaussian leaves a z-uniform field unchanged and lateral diffusion conserves the mean; the CAR bake without quencher or diffusion gives m = exp(−k_amp(1 − m_exp)t) | 1e-12 |
| `test_peb_3d_anisotropic_axis_variances` | an interior impulse spreads with σ_z² = 9 and σ_xy² = 64 nm²; the older isotropic entry point gives σ² on every axis | 1e-6 |
| `test_peb_3d_reduces_variance_preserves_bounds` | variance reduction, bounds | — |

Development and metrics:

<!-- huv-table: fields -->

| Test | What it pins | Tolerance |
|---|---|---|
| `test_develop_depth_map_synthetic` | tier 1 returns the contiguous depth | 1e-9 |
| `test_fmm_uniform_rate_front`, `test_fmm_blocked_column_stays_undeveloped` | a planar front at T = z/R; unexposed columns only trickle-develop | — |
| `test_fmm_with_options_reproduces_legacy_solver` | the three fast-marching entry points agree bit for bit | exact |
| `test_surface_inhibition_factor_fixture` | f_inh(0) = r_s, f_inh(δ) = 1 − 0.8/e = 0.705696447… for r_s = 0.2, → 1 at depth | 1e-15 |
| `test_level_set_uniform_rate_planar_front_is_exact` | slice k arrives at (k + ½)·dz/R with periodic and reflecting edges; dissolved thickness Rt | 1e-9 (observed ~4e-16) |
| `test_level_set_matches_fast_marching_for_static_rates` | a Gaussian exposure spot, with and without inhibition: median relative difference of the arrival times < 5 %, 90th percentile < 8 % (1.8–3.8 % and ≤ 5.1 % measured); every voxel classified differently lies within one voxel of the fast-marching front | asserted bounds |
| `test_level_set_spherical_growth_from_a_seed` | front radius r₀ + Rt from a 3-cell seed | max ≤ 1 cell, mean ≤ ½ cell |
| `test_inhibited_planar_front_converges_to_analytic_integral` | t(z) = (δ/R)·ln[(e^(z/δ) − a)/(1 − a)], a = 1 − r_s (fixture 0.6311377 s at 40.25 nm): fast marching 8.5 → 5.2 → 3.0 %, level set 8.0 → 5.5 → 2.8 % at dz = 2, 1 and 0.5 nm | first order |
| `test_surface_inhibition_produces_t_top_in_both_solvers` | r_s = 0.1, δ = 10 nm: the opening necks just below the surface (fast marching 70.4 nm at 6 nm against 73.5 nm at 34 nm; level set 70.5 against 73.7 nm) | one 2 nm pixel |
| `test_exponential_ageing_is_exact_time_reparametrization` | planar arrivals equal −τ·ln(1 − τ_k/τ); slices beyond Rτ(1 − e^(−t/τ)) never develop; aged arrivals equal the time-mapped static ones | 1e-9 |
| `test_global_loading_planar_front_matches_analytic` | arrival −(h_cap/R)·ln(1 − z/h_cap) (0.41 % observed); dissolved thickness within 0.5 nm of h_cap(1 − e^(−Rt/h_cap)) | 1 % |
| `test_local_loading_slows_openings_near_dense_areas` | a 20 nm trench next to a 100 nm opening develops shallower (70 against 80 nm alone; h_cap = σ = 60 nm, 1 s); a 1 nm depletion length decouples them | — |
| `test_periodic_lateral_boundary_is_translation_invariant` | both solvers are invariant under a whole-pixel roll with periodic edges; with mirror edges they are not | 1e-12 |
| `test_level_set_rejects_invalid_configuration`, `test_developed_indicator_matches_height_map` | guards; indicator against height map | 1e-9 |
| `test_cd_at_z_synthetic`, `test_sidewall_angle_conventions` | in `metrics.rs`: the CD per slice; the 90°, 45° and re-entrant conventions | 8 nm for the CD; 1e-9 for the angles |

- **Python:** `tests/python/test_volumetric.py` covers the exposure, its height maps and CDs, the round trip of `from_array`, the planar level-set front and its agreement with fast marching, surface inhibition, developer ageing, the moments of the Gaussian bake, the exact limit and mass balance of the CAR bake, and `simulate_volumetric` end to end.
- **CLI:** `test_parse_volumetric_bake_and_development_keys` and `test_volumetric_bake_and_development_end_to_end` in `commands/deep.rs`.

</details>

<details markdown="1">
<summary>Changes</summary>

**The exposing intensity, 2026-10-01.** Before this date the factor $n_r/n_0$ in $S(z)$ was missing, and every resist with $n_r \ne n_0$ was under-exposed by $1/n_r$ (×0.61 for the default $n_r = 1.65$ in vacuum). `examples/volumetric.toml` moved from 40 to 24 mJ/cm² to keep its profile.

**The CLI's film stack, 2026-10-01.** `highuvlith deep` builds the resist-on-Si stack from the materials database at the source wavelength; before, it reused the fixed 157 nm constants at every wavelength. For `examples/volumetric.toml` this moves the top latent CD from 263.2 to 263.8 nm and the developed edge at the substrate by one 4.7 nm pixel on each side: the bottom CD goes from 103.1 to 112.5 nm, the sidewall from 92.7° to 93.6° and the mean remaining height from 96.4 to 98.1 nm. The CD at the top and in the middle (75.0 and 112.5 nm) stays. See [Thin film](thin-film.md#cli-and-toml).

**The CLI's `[deep]` defaults, 0.2.0.** `peb` defaults to `gaussian` (it was `none`) and the resist to 150 nm (it was 300 nm), matching Python and the core. With standing waves and no bake, development stalled at the first node.

**The isotropic bake.** `peb_diffuse_3d` previously convolved with a sampled Gaussian truncated at 3σ, with clamped (edge-replicated) boundaries; it is now a wrapper over the exact kernel with reflecting lateral edges. The exact kernel differs most for σ ≲ 1.5 pixels and within ~3σ of the field edges.

</details>

## References

1. F. H. Dill, W. P. Hornberger, P. S. Hauge and J. M. Shaw, "Characterization of positive photoresist," *IEEE Trans. Electron Devices* **22**, 445 (1975).
2. C. A. Mack, *Fundamental Principles of Optical Lithography* (Wiley, 2007).
3. J. A. Sethian, "A fast marching level set method for monotonically advancing fronts," *PNAS* **93**, 1591 (1996).
4. S. Osher and J. A. Sethian, "Fronts propagating with curvature-dependent speed: algorithms based on Hamilton–Jacobi formulations," *J. Comput. Phys.* **79**, 12 (1988).
5. J. A. Sethian, *Level Set Methods and Fast Marching Methods*, 2nd ed. (Cambridge University Press, 1999).
6. D. Adalsteinsson and J. A. Sethian, "The fast construction of extension velocities in level set methods," *J. Comput. Phys.* **148**, 2 (1999).

**Where next:** ← [Resist models](resist-models.md) · [LIGA deep X-ray](liga-deep-xray.md) → · Related: [Thin film](thin-film.md) · [Interference & two-photon](interference-volumetric.md) · [Talbot lithography](talbot.md) · [Grayscale](grayscale.md) · [Configuration](../configuration.md#deep)
