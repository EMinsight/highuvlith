---
description: "The thin-film transfer-matrix module: exact 2×2 characteristic-matrix stack optics (reflectance, transmittance, amplitude coefficients at any angle) and the in-film standing wave S(z) that the volumetric resist path consumes."
---

# Thin film

**Status:** ✅ Implemented — exact 2×2 characteristic-matrix stack optics (complex indices, any angle) and the exact in-film intensity; oblique-TM in-film intensity keeps only the tangential field, a documented approximation · [matrix](../capability-matrix.md#materials-and-film-optics)

<p class="huv-lead">Reflections inside the film stack superpose with the incident wave: the standing wave ripples the sidewalls, and the swing curve sets how stable the dose to clear is. highuvlith solves the stack exactly (Macleod's characteristic matrix, absorbing layers, any angle) and hands the intensity S(z) to the volumetric path. Use it for swing curves, anti-reflection coatings and standing waves, not for rough or graded interfaces.</p>

<div class="huv-physics" markdown>

<!-- thinfilm-layer-stack -> processes/thin-film.md -->
<figure markdown="span">

![Stack of superstrate, top coat, resist, BARC and substrate with the incident, reflected and transmitted rays and a forward and a backward wave in each film; beside each film its matrix, above them the stack-top fields U₀ = 1 + r and V₀ = η₀(1 − r), and the standing wave of period λ/2n in the resist.](../assets/images/diagrams/thinfilm-layer-stack-light.svg#gh-light-mode-only)
![Stack of superstrate, top coat, resist, BARC and substrate with the incident, reflected and transmitted rays and a forward and a backward wave in each film; beside each film its matrix, above them the stack-top fields U₀ = 1 + r and V₀ = η₀(1 − r), and the standing wave of period λ/2n in the resist.](../assets/images/diagrams/thinfilm-layer-stack-dark.svg#gh-dark-mode-only)

<figcaption><strong>One matrix per layer gives r, t and the standing wave.</strong> The layer matrices are used twice: their product gives r and t, and their inverses carry the fields at the top to every depth. S(z) ripples where light reflected from below meets the light coming in; the bottom anti-reflective coating (BARC) weakens that reflection. Rays and curve are illustrative, not a solved stack. <em>Schematic, not to scale.</em></figcaption>
</figure>

<!-- huv-table: stack -->
| What is modelled | Grade | Dominant approximation | Details |
|---|---|---|---|
| Thin-film transfer matrix | ✅ Implemented | flat, abrupt interfaces | [Layer matrix](#layer-matrix-and-admittances) |
| In-film intensity S(z) | ✅ Implemented | oblique TM: tangential field only | [The two field methods](#the-two-field-methods) |
| Materials database | 🔶 Simplified | VUV constants are approximate transcriptions | [Process regime](#process-regime) |
| Volumetric (z-resolved) exposure | 🔶 Simplified | separable I_aer·S(z) (consumer of this module) | [Volumetric exposure](volumetric-exposure.md) |
| Not modelled | — | rough or graded interfaces; the longitudinal E-component of oblique TM | [Limits](#limits) |

**Same thing elsewhere:** Python `FilmStackConfig().reflectance(157.63)` · CLI `highuvlith deep --config examples/volumetric.toml` · TOML `[deep] resist_thickness_nm` · GUI [Volume viewer](../gui.md#volume-viewer) · physics → [Pipeline](../pipeline.md)

</div>

## How it works

The stack is solved once per wavelength, angle and polarization: a Snell invariant, one 2×2 matrix per layer, their ordered product, and the amplitude coefficients from the outer admittances [1, 2]. The field method then walks the same matrices downward to give the intensity at every depth.

<details markdown="1">
<summary>Flowchart — from the incident wave to R, T and S(z)</summary>

```mermaid
flowchart TD
    IN["Incident plane wave<br/>λ, θ₀, TE/TM"] --> SNELL["s = n₀ sin θ₀ invariant<br/>q_j = √(n_j² − s²), Im q ≥ 0"]
    SNELL --> LM["Per-layer matrix M_j<br/>(δ_j = k₀ q_j d_j, η_j)"]
    LM --> PROD["M = Π M_j"] --> RT["r, t from admittances<br/>η₀, η_s"]
    RT --> REFL["R = |r|², T = Re η_s |t|² / Re η₀<br/>swing curves, Brewster, TER"]
    RT --> FIELD["U₀ = 1 + r, V₀ = η₀(1 − r)<br/>propagate down ⇒ S(z)"]
```

</details>

<!-- thinfilm-standing-wave-swing -> processes/thin-film.md -->
<figure markdown="span">

![Four thin-film panels: the standing wave through 150 nm of resist on silicon, bare and under an antireflective layer; the swing curve of reflectance against resist thickness; TE and TM reflectance against angle with the TM zero at Brewster's angle; gold reflecting 8 keV X-rays below 10 mrad.](../assets/images/sim/thinfilm-standing-wave-swing-light.png#gh-light-mode-only)
![Four thin-film panels: the standing wave through 150 nm of resist on silicon, bare and under an antireflective layer; the swing curve of reflectance against resist thickness; TE and TM reflectance against angle with the TM zero at Brewster's angle; gold reflecting 8 keV X-rays below 10 mrad.](../assets/images/sim/thinfilm-standing-wave-swing-dark.png#gh-dark-mode-only)

<figcaption><strong>One transfer-matrix stack gives the standing wave, the swing curve and the Brewster zero.</strong> (a) and (b) are at 157.63 nm; the ARC has the constants of a test fixture (1.8 + 0.3i), not of a product. The gold of (d) has Henke constants, δ = 4.77·10⁻⁵ and β = 4.96·10⁻⁶. For oblique TM, not drawn here, the in-film intensity is the documented |U|² approximation. <em>Model: thin-film transfer matrix ✅.</em></figcaption>
</figure>

### Layer matrix and admittances

With the Snell invariant $s = n_0\sin\theta_0$, the normal wave-vector component in medium $j$, of index $n_j = n + ik$ with $k \ge 0$, is in units of $k_0 = 2\pi/\lambda$

```math
q_j = \sqrt{n_j^2 - s^2}
```

on the branch $\operatorname{Im} q_j \ge 0$ (and $\operatorname{Re} q_j \ge 0$ if $\operatorname{Im} q_j = 0$), where the field decays, or propagates forward, into the medium. Writing everything with $q_j$ rather than $\cos\theta_j = \sqrt{1 - (s/n_j)^2}$ keeps the solution valid for absorbing media at any angle, X-ray grazing incidence included.

In the physics convention, with fields $e^{i(kz-\omega t)}$, the tilted admittances and the layer matrices are

```math
\begin{aligned}
\eta_j^{TE} &= q_j,\qquad \eta_j^{TM} = \frac{n_j^2}{q_j} \\[.6em]
M_j &= \begin{pmatrix} \cos\delta_j & -i\sin\delta_j/\eta_j \\ -i\,\eta_j \sin\delta_j & \cos\delta_j \end{pmatrix},\qquad \delta_j = k_0\,q_j\,d_j
\end{aligned}
```

This is the complex conjugate of Macleod's $e^{i(\omega t - kz)}$ form, which needs $N = n - ik$. The stack matrix is the ordered product $M = \prod_j M_j$ from top to bottom, and the amplitude coefficients follow from the admittances $\eta_0$ of the superstrate and $\eta_s$ of the substrate:

```math
\begin{aligned}
r &= \frac{\eta_0 m_{00} + \eta_0\eta_s m_{01} - m_{10} - \eta_s m_{11}}
          {\eta_0 m_{00} + \eta_0\eta_s m_{01} + m_{10} + \eta_s m_{11}} \\[.6em]
t &= \frac{2\eta_0}{\eta_0 m_{00} + \eta_0\eta_s m_{01} + m_{10} + \eta_s m_{11}} \\[.6em]
T &= \frac{\operatorname{Re}\eta_s}{\operatorname{Re}\eta_0}\,|t|^2
\end{aligned}
```

**Angle and polarization.** TM reflectance vanishes at Brewster's angle $\theta_B = \arctan(n_s/n_0)$ for a lossless substrate, panel (c) above. Unpolarized light is the mean of TE and TM, for the reflectance and for the in-film intensity. The TM amplitudes are ratios of tangential E fields, the admittance convention: they differ by a sign from the Fresnel $r_p$, and the reflectance is the same.

### Swing curves and standing waves

Sweeping the resist thickness traces the swing curve [4], panel (b) above, where the default stack and the stack with an ARC are marked at their computed reflectances. The anti-reflective minimum lies at the quarter-wave condition $d = \lambda/(4 n_f)$ with $n_f = \sqrt{n_s}$. Inside the resist, the incident wave and the wave that the substrate reflects interfere with the intensity period

```math
\Lambda_\mathrm{sw} = \frac{\lambda}{2 n_\mathrm{resist}},
```

about 47.6 nm for n = 1.65 at 157 nm, which is the spacing of the minima in panel (a). The 60 nm ARC of that panel has the constants of the interface-continuity test (1.8 + 0.3i), not those of a product BARC. It narrows the swing of $|E|^2$ from 0.07–1.57 on bare silicon to 0.44–0.65 but does not remove the absorption gradient.

**Explore it:** the playground's [standing-wave explorer](../playground/thin-film.md?calc=thinfilm&scenario=barc) is a browser teaching toy at normal incidence, not the engine; its *Add a BARC* scenario flattens the standing wave and the swing curve.

### The two field methods

The module has two calculators of the in-film intensity. Only the first is for new work.

**The exact profile**, `intensity_profile`, propagates the tangential fields: from $U_0 = 1 + r$ and $V_0 = \eta_0(1 - r)$ at the stack top, down through each layer with the inverse layer matrix (its determinant is 1), and with a matrix of partial thickness inside the layer that holds the depth asked for. Above the stack it returns the standing wave of the superstrate, $|e^{-ik_z z} + r e^{ik_z z}|^2$, and below it the Beer–Lambert decay of the substrate, $|U_\mathrm{bottom}|^2 e^{2\operatorname{Im}(k_{z,s}) \Delta z}$. It is exact for TE at any angle and for every polarization at normal incidence. For oblique TM it returns the tangential intensity $|U|^2$, a documented approximation that drops the longitudinal E-component. Use it for quantitative work: volumetric exposure, swing curves, dose coupling.

**The legacy approximation**, `standing_wave`, combines only the reflection coefficient of the stack top with plane-wave propagation in a single layer and ignores the amplitudes inside each layer. It holds at normal incidence, for unpolarized light. It is kept for the MNSL module, whose tests pin these exact numbers.

### Sign convention and the 2026-09-30 correction

`FilmLayer.n` stores the physics convention $n + ik$, in which $k \ge 0$ means loss, for fields $e^{i(kz-\omega t)}$. If you construct stacks directly, always supply $k \ge 0$.

The reflectance path (`FilmStack::solve`) works in that convention with the conjugated matrix above, so `amplitude_coefficients` returns physics-convention amplitudes: $r = (1-n)/(1+n)$ for a bare substrate at normal incidence. The field path (`intensity_profile_polarized`) works in Macleod's convention throughout. There the downward field goes as $e^{-i\delta}$, which needs $N = n - ik$, so it conjugates every index and takes $Q = \bar q$. The two agree on the reflectance only because everything is conjugated consistently.

**Until 2026-09-30 the reflectance path was wrong for absorbing layers.** It inserted the stored $n + ik$ directly into Macleod's matrix, which is derived for $n - ik$. The reflectance survives a complex conjugation only if the matrix is conjugated too, so lossless stacks and bare substrates were unaffected while every absorbing film was not. The numbers are under [Changes](#limits) below.

## Process regime

| Stack element | Typical values (VUV, 157 nm) |
|---|---|
| Superstrate | vacuum, n = 1.0 (`FilmStack::new_vuv`) |
| Resist | 50–400 nm of fluoropolymer, n ≈ 1.65 + 0.015i (default stack: 150 nm) |
| BARC / ARC | 30–80 nm, n ≈ 1.8 + 0.3i (as in the interface-continuity test) |
| Substrate | Si, n ≈ 0.88 + 2.10i at 157 nm: highly reflective, strong standing waves |
| Swing amplitude | tens of percent of the coupled dose without an ARC; a quarter-wave ARC suppresses it |

The optical constants of the 126–160 nm band come from the tabulated VUV entries of the [materials database](../materials.md), which are approximate transcriptions. At EUV, BEUV and X-ray wavelengths use the indices computed from the Henke tables: `henke::Material`, or the database entries `*_euv`, `*_beuv` and `henke:<formula>`. Periodic mirrors with interface roughness have a module of their own, [multilayer mirrors](../materials.md#multilayer-mirrors), whose Parratt recursion [3] agrees with this module's characteristic matrix to ~10⁻¹² when the roughness is zero.

## What the code provides

Everything lives in [`thinfilm.rs`](../../crates/highuvlith-core/src/thinfilm.rs).

<!-- huv-table: fields -->

| Item | What it gives |
|---|---|
| `FilmLayer` | `name`, `thickness_nm` and the complex index `n` (n + ik, k ≥ 0) |
| `FilmStack` | `layers`, `substrate` and `superstrate`; the constructors are `new_vuv` (vacuum superstrate) and `default()` (150 nm of resist on Si at 157 nm) |
| `reflectance`, `reflectance_at_angle` | R = \|r\|² for TE, TM or unpolarized light, at normal incidence or at any angle |
| `transmittance_at_angle` | T, for the same polarizations |
| `amplitude_coefficients` | the complex (r, t) for TE or TM at any angle |
| `intensity_profile`, `intensity_profile_polarized` | the exact \|E(z)\|² at given depths, for a unit incident field |
| `standing_wave` | the legacy approximation, kept for MNSL |

The stored fields, and what consumes each one:

<!-- huv-table: fields -->

| Field | Used by | Status |
|---|---|---|
| `FilmLayer.thickness_nm` | the phase δ_j; the layer lookup in `intensity_profile` | live |
| `FilmLayer.n` | admittances, phases, substrate decay | live |
| `FilmLayer.name` | labels only (serialization, volumetric sublayer naming) | stored (inert) |
| `FilmStack.layers` | matrix product, field propagation | live |
| `FilmStack.substrate` | η_s, decay of the transmitted field | live |
| `FilmStack.superstrate` | η₀, the Snell invariant, the standing wave above the stack | live |

## Use it in Python

`FilmStackConfig` ([`py_config.rs`](../../crates/highuvlith-py/src/py_config.rs)) builds the stack with `add_layer` and `set_substrate` and answers the same queries as the Rust type:

```text
reflectance(wavelength_nm, angle_deg=0.0, polarization="unpolarized")
transmittance(wavelength_nm, angle_deg=0.0, polarization="unpolarized")
amplitude_coefficients(wavelength_nm, angle_deg=0.0, polarization="te")      # (r, t)
intensity_profile(wavelength_nm, z_nm, angle_deg=0.0, polarization="te")     # |E(z)|²
```

Without arguments it is the default stack: 150 nm of resist (1.65 + 0.015i) on Si, with R = 0.258 at 157 nm. [Volumetric exposure](volumetric-exposure.md) takes the same object and evaluates `intensity_profile` internally. The example prints the reflectance of the ARC stack of panel (a):

<!-- verify-example -->
```python
import highuvlith as huv

stack = huv.FilmStackConfig()            # default: 150 nm resist on Si
stack.add_layer("arc", 60.0, 1.8, 0.3)   # name, thickness_nm, n_real, n_imag (k >= 0)
stack.set_substrate(0.88, 2.10)
print(f"R(157.63 nm, normal incidence, unpolarized) = {stack.reflectance(157.63):.4f}")
```

???+ success "Output"

    ```text
    R(157.63 nm, normal incidence, unpolarized) = 0.0423
    ```

## CLI and TOML

There is no `[film_stack]` section in the CLI's TOML today. The volumetric mode of [`highuvlith deep`](../cli.md#deep) builds a resist-on-Si stack at the source wavelength from the materials database, with the thickness from [`[deep] resist_thickness_nm`](../configuration.md#deep):

| Wavelength | Stack the CLI builds |
|---|---|
| VUV tables' range (at 157.63 nm) | `VUV_resist` 1.65 + 0.015i on interpolated `Si` 0.8842 + 2.1042i |
| 0.0413–41.3 nm | the `EUV_resist` stand-in on Henke Si |
| other, such as 193 nm | an error: the database has no resist entry (see the [range policy](../materials.md#range-policy-no-silent-extrapolation)) |

`FilmStack::default()` and the Python `FilmStackConfig()` keep the fixed 157 nm values.

<details markdown="1">
<summary>Rust</summary>

```rust
use highuvlith_core::thinfilm::{FilmLayer, FilmStack};
use highuvlith_core::types::{Complex64, Polarization};

let stack = FilmStack::new_vuv(
    vec![FilmLayer { name: "resist".into(), thickness_nm: 150.0,
                     n: Complex64::new(1.65, 0.015) }],
    Complex64::new(0.88, 2.10), // Si at 157 nm
);
let r = stack.reflectance(157.63, Polarization::Unpolarized);  // ~0.27
let (r_te, t_te) = stack.amplitude_coefficients(157.63, 0.3, Polarization::TE)?;
let t = stack.transmittance_at_angle(157.63, 0.3, Polarization::TM);
let z: Vec<f64> = (0..150).map(|k| k as f64).collect();
let s_z = stack.intensity_profile(157.63, 0.0, Polarization::Unpolarized, &z);
```

EUV/BEUV multilayer mirrors have their own Parratt solver, `highuvlith.api.MultilayerMirror` ([materials](../materials.md)).

</details>

## Limits

- **Interfaces:** flat and abrupt. No roughness or graded indices; periodic mirrors with Névot–Croce roughness are the [multilayer module](../materials.md#multilayer-mirrors).
- **Oblique TM:** inside a film `intensity_profile` returns the tangential intensity $|U|^2$; the longitudinal E-component is dropped. It is exact for TE at any angle and for every polarization at normal incidence.
- **Legacy method:** `standing_wave` ignores the amplitudes inside each layer and exists only to pin MNSL's numbers.
- **Constants:** those of the database. The VUV entries are approximate transcriptions, and an out-of-range lookup raises an error rather than extrapolate ([range policy](../materials.md#range-policy-no-silent-extrapolation)).

<details markdown="1">
<summary>Validation — 17 tests</summary>

In [`thinfilm.rs`](../../crates/highuvlith-core/src/thinfilm.rs), except the last one, which is in the multilayer module.

<!-- huv-table: fields -->

| Test | What it pins | Tolerance |
|---|---|---|
| `test_bare_substrate_reflectance` | Fresnel R = ((n₁ − n₂)/(n₁ + n₂))² = 0.04 for n = 1.5 | 1e-3 |
| `test_quarter_wave_ar`, `test_quarter_wave_is_minimum` | the quarter-wave null, and more reflectance at 1.3 times the thickness | R < 1e-3 |
| `test_brewster_angle` | the TM zero at arctan(n_s) | R < 1e-3 |
| `test_intensity_profile_matches_fresnel_at_bare_interface` | \|1 + r\|² at z = 0 | 1e-9 |
| `test_intensity_profile_beer_lambert_when_index_matched` | e^(−αz) with α = 4πk/λ when all indices match | 0.02 |
| `test_intensity_profile_standing_wave_period` | minima spaced λ/(2n) over a Si reflector | 0.5 nm |
| `test_intensity_profile_continuous_at_interfaces` | continuity of the tangential field across the resist, ARC and Si boundaries | 1e-4 |
| `test_intensity_profile_unpolarized_is_te_tm_mean` | the mean over polarization | 1e-12 |
| `test_standing_wave_not_empty` | a smoke test, by design, for the legacy MNSL method | — |
| `test_absorbing_film_matches_airy_formula` | the complex r of an absorbing film on Si equals the Airy formula: the regression test for the 2026-09-30 correction | 1e-12 |
| `test_default_stack_reflectance_regression` | R = 0.258433 for the default stack | 1e-12 |
| `test_single_absorbing_interface_oblique_fresnel` | the complex r_s and r_p of an absorbing substrate at 40° against the Fresnel formulas | 1e-12 |
| `test_lossless_energy_conservation_oblique` | R + T = 1 for a lossless three-layer stack at 35° (TE, TM, unpolarized); R + T < 1 with absorption | 1e-12 |
| `test_xray_total_external_reflection` | Au at 8 keV: R_s = 0.9116, 0.4156 and 0.0047 at grazing 4, 9.77 and 20 mrad (the critical angle √(2δ) is 9.77 mrad) | 1e-8 |
| `test_thick_absorbing_layer_hides_substrate` | a 2 µm layer with k = 0.8 reflects like the bare interface; TE = TM at normal incidence | 1e-12 |
| `test_parratt_matches_characteristic_matrix` | an independent Parratt recursion reproduces `amplitude_coefficients` for 40-period Mo/Si + Ru (0°, 10°, 25°; TE and TM) | 1e-10 |

</details>

<details markdown="1">
<summary>Changes</summary>

**Reflectance of absorbing layers, 2026-09-30.** The reflectance path used to insert the stored $n + ik$ directly into Macleod's matrix, so the result was wrong for absorbing layers. A 50 nm film with n = 1.65 + 0.3i on Si at 157 nm gave R = 2.75, which is unphysical, instead of the Airy value 0.135; the default 150 nm resist (k = 0.015) on Si gave R = 0.772 instead of 0.258. The legacy `standing_wave` takes its stack-top reflection coefficient from the same path, so MNSL's default near-field substrate factor changes from 0.745 to 1.346. `intensity_profile` already conjugated correctly and is numerically unchanged at normal incidence. The correction is in the [audit log](../capability-matrix.md#audit-log) of the capability matrix.

**The CLI's volumetric stack, 2026-10-01.** `highuvlith deep` used to take the fixed 157 nm constants of `FilmStack::default()` (Si 0.88 + 2.10i) at every wavelength; it now builds the stack from the materials database at the source wavelength. For `examples/volumetric.toml` (157.63 nm) the switch to the interpolated Si index moves the top latent CD from 263.2 to 263.8 nm and the developed CD at the substrate from 103.1 to 112.5 nm, one 4.7 nm pixel on each side. The sidewall goes from 92.7° to 93.6° and the mean remaining height from 96.4 to 98.1 nm; the developed CD at the top and in the middle (75.0 and 112.5 nm) stays.

</details>

## References

1. H. A. Macleod, *Thin-Film Optical Filters*, 4th ed. (CRC Press, 2010).
2. M. Born and E. Wolf, *Principles of Optics*, 7th ed., section 1.6.
3. L. G. Parratt, "Surface studies of solids by total reflection of X-rays," *Phys. Rev.* **95**, 359 (1954).
4. T. A. Brunner, "Optimization of optical properties of resist processes," *Proc. SPIE* **1466**, 297 (1991).

**Where next:** ← [Processes](index.md) · [Resist models](resist-models.md) → · Related: [Volumetric exposure](volumetric-exposure.md) · [Materials](../materials.md) · [Configuration](../configuration.md#deep)
